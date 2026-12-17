"""The full experiment on the test split, with the frozen configuration. Resumable.

    uv run python scripts/full_run.py            # start, or resume after a stop
    uv run python scripts/full_run.py --scorers meta-llama/Llama-3.2-3B --conditions none raw \
        --dtype bfloat16 --batch-size 4          # a further scorer, without editing the frozen config

Reads configs/frozen_test_run.yaml (its SHA-256 goes in every run log). For each scorer in
`full_run.scorers` (Qwen first, then Llama) and each condition in `full_run.conditions`, the test
articles are cut into chunks of `full_run.articles_per_chunk` (sorted article IDs), and each chunk's
scores are written to
    results/full_run_test/scores/<model>/<condition>/chunk_<i>.csv
A chunk whose file exists is skipped, so after a stop (power, crash, Ctrl-C) the same command carries
on where it left off. Files are written to a temporary name and renamed, so a chunk is either
complete or absent. Keyphrases are extracted once into results/full_run_test/keyphrases.json.

--scorers / --conditions / --dtype / --batch-size override full_run.scorers, full_run.conditions,
scoring.mlx.dtype and the scorer's batch size for this run only. The frozen config file is unchanged
(its SHA-256 is still recorded) and the overrides are saved in the run log.

Progress, with an ETA for the current scorer, is printed and appended to
results/full_run_test/progress.log. Runs under `caffeinate -i`; refuses to start on battery.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import pandas as pd

from uss.data import history_titles_for
from uss.jobs import build_jobs
from uss.keyphrases import extract_keyphrases
from uss.scoring import make_scorer
from uss.utils import PROJECT_ROOT, RunLog, load_config, set_seed

FROZEN = PROJECT_ROOT / "configs" / "frozen_test_run.yaml"


def power_source() -> str:
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return out.split("'")[1] if "'" in out else "unknown"


def pressure() -> str:
    return subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                          capture_output=True, text=True).stdout.strip()


class Progress:
    def __init__(self, path: Path):
        self.path = path

    def log(self, msg: str):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def keyphrases(test, cfg, path: Path, prog: Progress) -> dict:
    """(reader|article) -> k phrases for every unique reader of every test article. Saved once."""
    if path.exists():
        return json.loads(path.read_text())
    hist = {r.reader_id: list(zip(r.history_ids, r.history_titles)) for r in test.itertuples()}
    out, t0 = {}, time.perf_counter()
    groups = list(test.groupby("article_id", sort=True))
    for i, (art, g) in enumerate(groups):
        for k in dict.fromkeys(g.reader_id):
            out[f"{k}|{art}"] = extract_keyphrases(history_titles_for(hist[k], art), g.body.iloc[0],
                                                   cfg["keyphrases"], cfg["prompt"]["k_keyphrases"])
        if (i + 1) % 50 == 0:
            prog.log(f"keyphrases: {i + 1}/{len(groups)} articles, {time.perf_counter() - t0:.0f} s")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(path)
    prog.log(f"keyphrases: done, {len(out)} reader-article pairs in {time.perf_counter() - t0:.0f} s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(FROZEN))
    ap.add_argument("--scorers", nargs="+", default=None, help="default: full_run.scorers")
    ap.add_argument("--conditions", nargs="+", default=None, help="default: full_run.conditions")
    ap.add_argument("--dtype", default=None, help="MLX dtype (default: scoring.mlx.dtype)")
    ap.add_argument("--batch-size", type=int, default=None, help="default: the scorer's config entry")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg_sha = hashlib.sha256(Path(args.config).read_bytes()).hexdigest()
    set_seed(cfg["seed"])
    if power_source() != "AC Power":
        raise SystemExit(f"On {power_source()}: plug the Mac in.")
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])

    fr = cfg["full_run"]
    overrides = {k: v for k, v in {"scorers": args.scorers, "conditions": args.conditions}.items() if v}
    fr.update(overrides)
    if args.dtype:
        cfg["scoring"]["mlx"]["dtype"] = overrides["dtype"] = args.dtype
    if args.batch_size:
        overrides["batch_size"] = args.batch_size
    out = PROJECT_ROOT / fr["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    prog = Progress(out / "progress.log")
    test = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_dir"] / "split_test.parquet")
    arts = sorted(test.article_id.unique())
    size = fr["articles_per_chunk"]
    chunks = [arts[i:i + size] for i in range(0, len(arts), size)]

    with RunLog("full_run", cfg, results_dir=out) as run:
        run.extra.update(config_file=str(args.config), config_sha256=cfg_sha, overrides=overrides,
                         test={"articles": len(arts), "triples": len(test)}, chunks=len(chunks))
        prog.log(f"start: config sha256 {cfg_sha[:12]}, {len(arts)} articles, {len(test)} triples, "
                 f"{len(chunks)} chunks per scorer and condition, overrides {overrides or 'none'}")
        kp = keyphrases(test, cfg, out / "keyphrases.json", prog) if "keyphrase" in fr["conditions"] else {}
        kp_fn = lambda k, art, titles, body: kp[f"{k}|{art}"]

        for mid in fr["scorers"]:
            entry = next(e for e in cfg["models"]["scorers"] + cfg["models"]["fallback_scorers"] if e["id"] == mid)
            slug = mid.replace("/", "__")
            todo = [(c, i) for c in fr["conditions"] for i in range(len(chunks))
                    if not (out / "scores" / slug / c / f"chunk_{i:03d}.csv").exists()]
            if not todo:
                prog.log(f"{mid}: all chunks done")
                continue
            scorer = make_scorer(mid, cfg["scoring"], backend="mlx",
                                 batch_size=args.batch_size or entry.get("batch_size", 4))
            run.extra.setdefault("scorers", {})[mid] = scorer.describe()
            # Build every remaining job first, so the ETA knows the total.
            jobs = {}
            for c, i in todo:
                part = test[test.article_id.isin(chunks[i])]
                jobs[(c, i)] = build_jobs(part, [c], cfg["prompt"], scorer.tokenizer, keyphrase_fn=kp_fn)
            total = sum(len(p) for p, _ in jobs.values())
            prog.log(f"{mid}: {len(todo)} chunks to score, {total} passes ({scorer.describe()['checkpoint']})")
            done, t0 = 0, time.perf_counter()
            for (c, i), (pairs, meta) in jobs.items():
                meta["s"] = scorer.mean_logprobs(pairs)
                meta["model"] = mid
                d = out / "scores" / slug / c
                d.mkdir(parents=True, exist_ok=True)
                tmp = d / f"chunk_{i:03d}.tmp"
                meta.to_csv(tmp, index=False)
                tmp.rename(d / f"chunk_{i:03d}.csv")
                done += len(pairs)
                rate = done / (time.perf_counter() - t0)
                eta = (total - done) / rate
                prog.log(f"{mid} {c:9s} chunk {i + 1:2d}/{len(chunks)}  {done}/{total} passes  "
                         f"{rate:.2f}/s  ETA {eta / 3600:.2f} h  (memory pressure {pressure()})")
            del scorer
            mx.clear_cache()
        prog.log("all scorers done")


if __name__ == "__main__":
    main()
