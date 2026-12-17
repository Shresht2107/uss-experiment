"""Model triage on this Mac: footprint, throughput, sanity signal, Hinglish readiness, cost estimate.

    uv run python scripts/triage_models.py [--models ID ...] [--dtype D] [--allow-large-download]

For each scorer (models.scorers in the config):
  * MLX (main backend, scoring.mlx.dtype): load an unquantized checkpoint converted from the
    original HF repo, peak unified memory in use (mx.get_peak_memory) and the MLX buffer cache on
    top of it (mx.get_cache_memory, capped by scoring.mlx.cache_limit_gb), throughput on ~1,000-token
    prompts at batch 1, 4, 8, 16. The sweep stops early if macOS memory pressure leaves "normal"
    or swap use grows. The sweep is run twice and both runs are reported.
  * Sanity check with MLX: raw vs none on ~50 triples (whole articles). Matching accuracy against
    chance with an exact one-sided test, and history gain.
  * Hinglish readiness with MLX: loss on romanized Hindi vs English (COMI-LINGUA).
  * PyTorch-MPS (reference backend, fp32): throughput at triage.torch_batch_size, twice.
If every scorer that loaded is at chance (exact-test p >= triage.chance_p_value), the fallback
scorers (models.fallback_scorers) are triaged the same way.

The script keeps the Mac awake with `caffeinate -i` for as long as it runs, and refuses to start on
battery power. It never downloads a model repo over 5 GB without --allow-large-download.

Writes results/triage_models_<timestamp>/: one <model>.json per scorer, triage.json, triage_table.md
and the sanity scores. Every number in the triage report comes from here.
"""

import argparse
import gc
import json
import math
import os
import re
import subprocess
import time

import mlx.core as mx
import numpy as np
import pandas as pd
import torch

from uss.data import dev_subset
from uss.jobs import build_jobs
from uss.metrics import summarize, triple_table
from uss.prompts import build_prompt, sample_history
from uss.scoring import make_scorer
from uss.utils import PROJECT_ROOT, RunLog, load_config, set_seed

MAX_DOWNLOAD_GB = 5.0
SWAP_GROWTH_LIMIT_MB = 64      # swap use that grows by more than this during a sweep stops it


# ---------- the machine ----------------------------------------------------------------

def sysctl(name: str) -> str:
    return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()


def memory_pressure() -> int:
    """macOS memory pressure: 1 = normal (green), 2 = warning (yellow), 4 = critical (red)."""
    return int(sysctl("kern.memorystatus_vm_pressure_level"))


def swap_used_mb() -> float:
    """Swap in use, from e.g. 'total = 7168.00M  used = 6066.75M  free = 1101.25M  (encrypted)'."""
    return float(re.search(r"used = ([\d.]+)M", sysctl("vm.swapusage")).group(1))


def power_source() -> str:
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"drawing from '([^']+)'", out)
    return m.group(1) if m else "unknown"


def machine_state() -> dict:
    return {"memory_pressure": memory_pressure(), "swap_used_mb": swap_used_mb(), "power": power_source()}


def gb(n_bytes) -> float:
    return round(n_bytes / 1e9, 2)


# ---------- model access ---------------------------------------------------------------

def check_access(model_id: str) -> dict:
    """Can we download this repo, and how big are its weights? (No token handling here: a gated
    repo needs the user to accept the license and run `hf auth login` themselves.)"""
    from huggingface_hub import HfApi, hf_hub_download
    try:
        hf_hub_download(model_id, "config.json")
        info = HfApi().model_info(model_id, files_metadata=True)
    except Exception as err:
        return {"ok": False, "error": f"{type(err).__name__}: {str(err).splitlines()[0][:160]}"}
    size = sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))
    return {"ok": True, "revision": info.sha, "weights_gb": gb(size)}


# ---------- triage steps ---------------------------------------------------------------

def throughput_prompts(sample, tokenizer, pcfg, n_tokens, n=16):
    """Prompts of about n_tokens: real raw-history prompts whose body is long enough (several
    article bodies joined) and then cut so prefix + target fits in n_tokens."""
    p = dict(pcfg, max_article_tokens=4 * n_tokens, max_total_tokens=n_tokens)
    arts = sample.drop_duplicates("article_id")
    bodies = arts.body.tolist()
    pairs = []
    for i, r in enumerate(arts.head(n).itertuples()):
        items = sample_history(list(zip(r.history_ids, r.history_titles)), pcfg["n_history"],
                               pcfg["history_seed"], r.reader_id)
        pairs.append(build_prompt("raw", items, " ".join(bodies[i:i + 6]), r.gold, p, tokenizer=tokenizer))
    return pairs


def make_batch(encoded, bs):
    return (encoded * math.ceil(bs / len(encoded)))[:bs]


def mlx_sweep(scorer, encoded, batch_sizes, repeats) -> dict:
    """passes/s and peak unified memory at each batch size. Calls _score_batch directly (it ends
    with mx.eval, so timing covers the GPU work) so OOM backoff cannot hide a limit."""
    swap0 = swap_used_mb()
    out = {"swap_baseline_mb": swap0, "batches": {}, "stopped": None}
    for bs in batch_sizes:
        batch = make_batch(encoded, bs)
        mx.reset_peak_memory()
        try:
            scorer._score_batch(batch)                               # warm-up
            t0 = time.perf_counter()
            for _ in range(repeats):
                scorer._score_batch(batch)
            dt = time.perf_counter() - t0
        except Exception as err:
            if not scorer.is_oom(err):
                raise
            scorer.free_cache()
            out["stopped"] = f"out of memory at batch {bs}"
            break
        state = {"memory_pressure": memory_pressure(), "swap_used_mb": swap_used_mb()}
        out["batches"][bs] = {"passes_per_s": round(bs * repeats / dt, 2),
                              "peak_mem_gb": gb(mx.get_peak_memory()), "cache_gb": gb(mx.get_cache_memory()),
                              **state}
        print(f"    batch {bs:2d}: {out['batches'][bs]}")
        if state["memory_pressure"] >= 2:
            out["stopped"] = f"memory pressure {state['memory_pressure']} after batch {bs}"
        elif state["swap_used_mb"] > swap0 + SWAP_GROWTH_LIMIT_MB:
            out["stopped"] = f"swap grew {state['swap_used_mb'] - swap0:.0f} MB after batch {bs}"
        if out["stopped"]:
            print(f"    stopped: {out['stopped']}")
            break
        scorer.free_cache()
    return out


def torch_timing(scorer, encoded, bs, repeats) -> dict:
    """passes/s at one batch size. _score_batch ends with .cpu(), which waits for the GPU."""
    batch = make_batch(encoded, bs)
    scorer._score_batch(batch)                                       # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        scorer._score_batch(batch)
    dt = time.perf_counter() - t0
    return {"batch_size": bs, "passes_per_s": round(bs * repeats / dt, 2),
            # MPS has no peak counter: this is what the Metal driver holds now (includes cache).
            "driver_mem_gb": gb(torch.mps.driver_allocated_memory()) if scorer.device.type == "mps" else None,
            "memory_pressure": memory_pressure(), "swap_used_mb": swap_used_mb()}


def sanity(scorer, sanity_set, pcfg):
    """raw vs none on whole articles: matching accuracy against chance (exact test), history gain."""
    pairs, meta = build_jobs(sanity_set, ["none", "raw"], pcfg, scorer.tokenizer)
    t0 = time.perf_counter()
    meta["s"] = scorer.mean_logprobs(pairs)
    dt = time.perf_counter() - t0
    n_bad = int((~np.isfinite(meta.s)).sum())
    if n_bad:
        return {"error": f"{n_bad} non-finite scores"}, meta
    summ = summarize(triple_table(meta, "raw"))
    summ.update(passes=len(pairs), seconds=round(dt, 1),
                mean_prompt_tokens=float(np.mean([len(scorer.encode(p, t)[0]) for p, t in pairs])))
    return summ, meta


def load_comi_lingua(hcfg, seed):
    """Parallel romanized-Hindi / English sentences from COMI-LINGUA MT_test.csv
    (human annotator 1 columns; schema checked by hand: see README)."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(hcfg["dataset"], "MT_test.csv", repo_type="dataset")
    df = pd.read_csv(path, usecols=["Annotator_1_RH_translation", "Annotator_1_en_translation"]).dropna()
    df = df[(df.iloc[:, 0].str.strip().str.len() > 0) & (df.iloc[:, 1].str.strip().str.len() > 0)]
    df = df.sample(n=hcfg["n_sentences"], random_state=seed)
    return df.Annotator_1_RH_translation.str.strip().tolist(), df.Annotator_1_en_translation.str.strip().tolist()


def hinglish(scorer, rh, en):
    """Token-weighted mean NLL (nats/token) for each language, plus nats/character, which does
    not depend on how finely each tokenizer splits romanized Hindi."""
    prefix = "Text: "   # same neutral context for both languages (some tokenizers add no BOS)
    out = {}
    for name, sents in (("hinglish", rh), ("english", en)):
        res = scorer.score([(prefix, s) for s in sents])
        nll, ntok = -sum(r[0] for r in res), sum(r[1] for r in res)
        out[name] = {"nats_per_token": nll / ntok, "nats_per_char": nll / sum(len(s) for s in sents),
                     "tokens": ntok}
    out["ratio_per_token"] = out["hinglish"]["nats_per_token"] / out["english"]["nats_per_token"]
    out["ratio_per_char"] = out["hinglish"]["nats_per_char"] / out["english"]["nats_per_char"]
    return out


def full_run_passes(sample) -> int:
    """Scoring passes for the full run: for each article with n readers, `none` needs n passes
    and each of raw/shuffled/keyphrase needs n*n (every target headline x every history)."""
    n = sample.groupby("article_id").reader_id.nunique()
    return int(n.sum() + 3 * (n ** 2).sum())


def free():
    gc.collect()
    mx.clear_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ---------- one model ------------------------------------------------------------------

def triage_one(mid, cfg, sample, sanity_set, comi, run, allow_large):
    res = {"model": mid, "loaded": False}
    print(f"\n=== {mid}")
    res["access"] = check_access(mid)
    if not res["access"]["ok"]:
        res["error"] = res["access"]["error"]
        print(f"  not loaded: {res['error']}")
        return res
    if res["access"]["weights_gb"] > MAX_DOWNLOAD_GB and not allow_large:
        res["error"] = (f"NeedsApproval: weights are {res['access']['weights_gb']} GB "
                        f"(> {MAX_DOWNLOAD_GB} GB); rerun with --allow-large-download")
        print(f"  skipped: {res['error']}")
        return res

    sc, tcfg = cfg["scoring"], cfg["triage"]
    free()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    try:
        scorer = make_scorer(mid, sc, backend="mlx", batch_size=1)   # converts the checkpoint once
    except Exception as err:
        res["error"] = f"{type(err).__name__}: {str(err).splitlines()[0][:200]}"
        print(f"  not loaded: {res['error']}")
        return res
    res.update(loaded=True, load_s=round(time.perf_counter() - t0, 1), **scorer.describe(),
               mem_after_load_gb=gb(mx.get_active_memory()))
    peak = gb(mx.get_peak_memory())          # includes conversion on a first run

    # Throughput, twice.
    pairs = throughput_prompts(sample, scorer.tokenizer, cfg["prompt"], tcfg["throughput_prompt_tokens"])
    encoded = [scorer.encode(p, t) for p, t in pairs]
    res["throughput_prompt_tokens"] = {"mean": float(np.mean([len(i) for i, _ in encoded])),
                                       "max": int(max(len(i) for i, _ in encoded))}
    sizes = list(tcfg["throughput_batch_sizes"])
    res["mlx_throughput_runs"] = []
    for k in range(tcfg["benchmark_runs"]):
        print(f"  MLX throughput, run {k + 1}")
        sweep = mlx_sweep(scorer, encoded, sizes, tcfg["throughput_repeats"])
        res["mlx_throughput_runs"].append(sweep)
        sizes = [bs for bs in sizes if bs in sweep["batches"]]      # run 2 never goes past run 1
        peak = max([peak] + [b["peak_mem_gb"] for b in sweep["batches"].values()])
    common = [bs for bs in sizes if all(bs in r["batches"] for r in res["mlx_throughput_runs"])]
    mean_rate = {bs: float(np.mean([r["batches"][bs]["passes_per_s"] for r in res["mlx_throughput_runs"]]))
                 for bs in common}
    res["best_batch"] = max(mean_rate, key=mean_rate.get)
    res["best_passes_per_s_mean"] = round(mean_rate[res["best_batch"]], 2)
    res["best_passes_per_s_runs"] = [r["batches"][res["best_batch"]]["passes_per_s"]
                                     for r in res["mlx_throughput_runs"]]

    # Sanity and Hinglish (MLX, best batch).
    scorer.batch_size = res["best_batch"]
    mx.reset_peak_memory()
    res["sanity"], scores = sanity(scorer, sanity_set, cfg["prompt"])
    scores.to_csv(run.dir / f"{mid.replace('/', '__')}_sanity_scores.csv", index=False)
    print(f"  sanity: {res['sanity']}")
    res["hinglish"] = hinglish(scorer, *comi)
    print(f"  hinglish/english loss ratio (per token): {res['hinglish']['ratio_per_token']:.3f}")
    res["peak_mem_gb"] = max(peak, gb(mx.get_peak_memory()))
    # Peak counts buffers in use only. Freed buffers MLX keeps for reuse (bounded by
    # scoring.mlx.cache_limit_gb) are on top, so the memory MLX holds can reach peak + cache.
    res["cache_after_scoring_gb"] = gb(mx.get_cache_memory())
    res["max_cache_gb"] = max([res["cache_after_scoring_gb"]] + [b["cache_gb"] for r in res["mlx_throughput_runs"]
                                                                 for b in r["batches"].values()])
    res["machine_after_mlx"] = machine_state()
    del scorer
    free()

    # Reference backend timing, twice.
    t = make_scorer(mid, sc, backend="torch", batch_size=tcfg["torch_batch_size"])
    res["torch"] = t.describe()
    res["torch_timing_runs"] = []
    for k in range(tcfg["benchmark_runs"]):
        r = torch_timing(t, encoded, tcfg["torch_batch_size"], tcfg["throughput_repeats"])
        print(f"  torch run {k + 1}: {r}")
        res["torch_timing_runs"].append(r)
    del t
    free()

    res["full_run_passes"] = full_run_passes(sample)
    res["full_run_hours_at_1000_tokens"] = round(res["full_run_passes"] / res["best_passes_per_s_mean"] / 3600, 2)
    if "passes" in res["sanity"]:                    # real prompts are shorter than 1,000 tokens
        rate = res["sanity"]["passes"] / res["sanity"]["seconds"]
        res["full_run_hours_at_sanity_rate"] = round(res["full_run_passes"] / rate / 3600, 2)
    return res


def at_chance(r, p_limit) -> bool:
    return r["loaded"] and r["sanity"].get("p_above_chance", 1.0) >= p_limit


# ---------- table ----------------------------------------------------------------------

def fmt_table(results, sanity_n) -> str:
    cols = ["model", "loaded", "backend", "checkpoint", "peak mem in use (GB)", "max MLX cache (GB)", "best batch",
            "MLX passes/s @1k tok (run 1 / run 2)", "PyTorch-MPS passes/s @1k tok, batch 8 (run 1 / run 2)",
            f"match acc vs chance (raw, {sanity_n} triples), p", "history gain raw−none (nats/tok)",
            "Hinglish/English loss (per token)", "projected full run (h)"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        if not r["loaded"]:
            reason = r["error"].split(":")[0]
            lines.append(f"| {r['model']} | n ({reason}) |" + " |" * (len(cols) - 2))
            continue
        s = r["sanity"]
        sanity_cell = (f"{s['matching_accuracy']:.3f} vs {s['chance']:.3f}, p = {s['p_above_chance']:.2f}"
                       if "matching_accuracy" in s else s.get("error", "?"))
        gain = f"{s['mean_history_gain']:+.3f}" if "mean_history_gain" in s else "?"
        mlx_runs = " / ".join(f"{v:.2f}" for v in r["best_passes_per_s_runs"])
        torch_runs = " / ".join(f"{x['passes_per_s']:.2f}" for x in r["torch_timing_runs"])
        hours = f"{r['full_run_hours_at_1000_tokens']:.2f}"
        if "full_run_hours_at_sanity_rate" in r:
            hours += f" (≈{r['full_run_hours_at_sanity_rate']:.2f} at real prompt length)"
        lines.append(f"| {r['model']} | y | {r['backend']} {r['dtype']} | {r['checkpoint']} | {r['peak_mem_gb']} | {r['max_cache_gb']} | "
                     f"{r['best_batch']} | {mlx_runs} | {torch_runs} | {sanity_cell} | {gain} | "
                     f"{r['hinglish']['ratio_per_token']:.3f} | {hours} |")
    return "\n".join(lines) + "\n"


# ---------- main -----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", help="subset of scorer IDs (default: all in config)")
    ap.add_argument("--allow-large-download", action="store_true",
                    help=f"allow model repos over {MAX_DOWNLOAD_GB} GB (ask the user first)")
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--dtype", default=None, help="MLX dtype for this triage (default: scoring.mlx.dtype)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.dtype:
        cfg["scoring"]["mlx"]["dtype"] = args.dtype     # saved with the run's config.yaml
    set_seed(cfg["seed"])

    if power_source() != "AC Power" and not args.allow_battery:
        raise SystemExit(f"On {power_source()}: plug the Mac in (benchmarks are run on AC power).")
    caffeinate = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])   # ends with us

    if args.models:   # named models may come from either list (e.g. to triage a fallback on its own)
        known = [e["id"] for e in cfg["models"]["scorers"] + cfg["models"]["fallback_scorers"]]
        ids = [m for m in known if m in args.models]
    else:
        ids = [e["id"] for e in cfg["models"]["scorers"]]
    sample = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_dir"] / "triples_sample.parquet")
    sanity_set = dev_subset(sample, cfg["triage"]["sanity_triples"], cfg["seed"])
    comi = load_comi_lingua(cfg["triage"]["hinglish"], cfg["seed"])

    with RunLog("triage_models", cfg) as run:
        run.extra.update(sanity_set={"articles": int(sanity_set.article_id.nunique()), "triples": len(sanity_set)},
                         caffeinate_pid=caffeinate.pid, mlx_tf32=os.environ.get("MLX_ENABLE_TF32"),
                         machine_start=machine_state())
        results = []
        for mid in ids:
            r = triage_one(mid, cfg, sample, sanity_set, comi, run, args.allow_large_download)
            run.save_json(f"{mid.replace('/', '__')}.json", r)
            results.append(r)

        loaded = [r for r in results if r["loaded"]]
        p_lim = cfg["triage"]["chance_p_value"]
        need_fallback = bool(loaded) and all(at_chance(r, p_lim) for r in loaded)
        run.extra["fallback"] = {"needed": need_fallback, "loaded_scorers": [r["model"] for r in loaded],
                                 "rule": f"every loaded scorer has exact-test p >= {p_lim}"}
        print(f"\nfallback needed: {need_fallback}")
        if need_fallback and not args.models:
            for e in cfg["models"]["fallback_scorers"]:
                r = triage_one(e["id"], cfg, sample, sanity_set, comi, run, args.allow_large_download)
                r["fallback"] = True
                run.save_json(f"{e['id'].replace('/', '__')}.json", r)
                results.append(r)

        run.extra["machine_end"] = machine_state()
        run.save_json("triage.json", results)
        table = fmt_table(results, len(sanity_set))
        (run.dir / "triage_table.md").write_text(table)
        print("\n" + table)
        print(json.dumps(run.extra, indent=1, default=str))


if __name__ == "__main__":
    main()
