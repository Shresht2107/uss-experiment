"""Prompt ablation on the dev split (never the test split), for each 1B scorer on MLX.

    uv run python scripts/ablation.py [--models ID ...]

Variants come from `ablation.variants` in the config. Each one overrides prompt settings
(n_history, history_position, keyphrase_header) and picks the condition (raw or keyphrase):

    N5 / N10 / N20   raw history, 5 / 10 / 20 sampled titles, history before the article
    article_first    raw, 20 titles, article before the history
    keyphrase        6 KeyBERT phrases under "Headlines this reader clicked recently:"
    interest         the same 6 phrases under "This reader is interested in:"

For each scorer we score `none` once and every variant on every (target headline, reader history)
pair of the dev split, then report matching accuracy against chance (exact Poisson-binomial p),
mean USS and mean history gain (variant - none). Keyphrases depend only on the reader's history and
the article, so they are extracted once and shared by all scorers (keyphrases.json).

Writes results/ablation_<timestamp>/: scores_<model>.csv (every pass), summary.json, timing.json,
ablation_table.md. Runs under `caffeinate -i` and refuses to start on battery.
"""

import argparse
import gc
import json
import os
import subprocess
import time

import mlx.core as mx
import numpy as np
import pandas as pd

from uss.data import history_titles_for
from uss.jobs import build_jobs
from uss.keyphrases import extract_keyphrases
from uss.metrics import summarize, triple_table
from uss.scoring import make_scorer
from uss.utils import PROJECT_ROOT, RunLog, load_config, set_seed

sysctl = lambda name: subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()


def power_source() -> str:
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return out.split("'")[1] if "'" in out else "unknown"


def keyphrase_table(dev, cfg) -> dict:
    """(reader, article) -> k phrases, for every reader of every dev article."""
    hist = {r.reader_id: list(zip(r.history_ids, r.history_titles)) for r in dev.itertuples()}
    out = {}
    for art, g in dev.groupby("article_id", sort=True):
        body = g.body.iloc[0]
        for k in g.reader_id:
            out[f"{k}|{art}"] = extract_keyphrases(history_titles_for(hist[k], art), body,
                                                   cfg["keyphrases"], cfg["prompt"]["k_keyphrases"])
    return out


def score_model(entry, dev, cfg, kp, run):
    mid = entry["id"]
    scorer = make_scorer(mid, cfg["scoring"], backend="mlx", batch_size=entry.get("batch_size", 4))
    kp_fn = lambda k, art, titles, body: kp[f"{k}|{art}"]
    frames, timing = [], {"describe": scorer.describe(), "batch_size": scorer.batch_size}
    plan = {"none": {"condition": "none"}, **cfg["ablation"]["variants"]}
    for name, v in plan.items():
        pcfg = {**cfg["prompt"], **{k: x for k, x in v.items() if k != "condition"}}
        pairs, meta = build_jobs(dev, [v["condition"]], pcfg, scorer.tokenizer, keyphrase_fn=kp_fn)
        t0 = time.perf_counter()
        meta["s"] = scorer.mean_logprobs(pairs)
        dt = time.perf_counter() - t0
        meta["variant"] = name
        frames.append(meta)
        ntok = [len(scorer.encode(p, t)[0]) for p, t in pairs]
        timing[name] = {"passes": len(pairs), "seconds": round(dt, 1), "passes_per_s": round(len(pairs) / dt, 2),
                        "mean_prompt_tokens": round(float(np.mean(ntok)), 1),
                        "memory_pressure": int(sysctl("kern.memorystatus_vm_pressure_level"))}
        print(f"  {name:13s} {timing[name]}")
    scores = pd.concat(frames, ignore_index=True)
    scores.to_csv(run.dir / f"scores_{mid.replace('/', '__')}.csv", index=False)
    timing["peak_mem_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    del scorer
    gc.collect()
    mx.clear_cache()
    return scores, timing


def summarize_model(scores, variants) -> dict:
    """Per variant: matching accuracy vs chance (p), mean USS, mean history gain (variant - none)."""
    none = scores[scores.variant == "none"].assign(condition="none")
    out = {}
    for name in variants:
        v = scores[scores.variant == name].assign(condition="v")
        if not np.isfinite(v.s).all():
            out[name] = {"error": "non-finite scores"}
            continue
        out[name] = summarize(triple_table(pd.concat([none, v]), "v"))
    return out


def fmt_table(summary, n_triples) -> str:
    lines = [f"| model | variant | match acc vs chance ({n_triples} triples) | matches / expected | p | mean USS | "
             "mean history gain (nats/tok) |", "|---|---|---|---|---|---|---|"]
    for mid, by_var in summary.items():
        for name, s in by_var.items():
            if "error" in s:
                lines.append(f"| {mid} | {name} | {s['error']} | | | | |")
                continue
            lines.append(f"| {mid} | {name} | {s['matching_accuracy']:.3f} vs {s['chance']:.3f} | "
                         f"{s['matches']} / {s['expected_matches']:.1f} | {s['p_above_chance']:.3f} | "
                         f"{s['mean_uss']:+.4f} | {s['mean_history_gain']:+.3f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--variants", nargs="*", help="subset of ablation.variants (default: all)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    if power_source() != "AC Power":
        raise SystemExit(f"On {power_source()}: plug the Mac in.")
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])

    dev = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_dir"] / "split_dev.parquet")
    entries = [e for e in cfg["models"]["scorers"] if not args.models or e["id"] in args.models]
    if args.variants:
        cfg["ablation"]["variants"] = {k: v for k, v in cfg["ablation"]["variants"].items() if k in args.variants}
    with RunLog("ablation", cfg) as run:
        t0 = time.perf_counter()
        kp = keyphrase_table(dev, cfg)
        run.extra.update(dev={"articles": int(dev.article_id.nunique()), "triples": len(dev)},
                         keyphrase_seconds=round(time.perf_counter() - t0, 1), power=power_source(),
                         swap_start=sysctl("vm.swapusage"))
        run.save_json("keyphrases.json", kp)
        summary, timing = {}, {}
        for e in entries:
            print(f"\n=== {e['id']}")
            scores, timing[e["id"]] = score_model(e, dev, cfg, kp, run)
            summary[e["id"]] = summarize_model(scores, cfg["ablation"]["variants"])
            run.save_json("summary.json", summary)
            run.save_json("timing.json", timing)
        run.extra["swap_end"] = sysctl("vm.swapusage")
        table = fmt_table(summary, len(dev))
        (run.dir / "ablation_table.md").write_text(table)
        print("\n" + table)


if __name__ == "__main__":
    main()
