"""Dose-response control on the dev split: how does the score respond to more planted reader signal?

    uv run python scripts/dose_response.py [--model ID] [--ks 0 2 5 10 20]

For each k, every reader's history list (the true reader's and every competing reader's) shows the
usual 20 seeded-random history titles plus k of that reader's OTHER gold headlines, appended after
the titles. Every list therefore has exactly 20 + k items, so between readers only the content
differs. The planted headlines follow scripts/leak_check.py:
  * never the target headline or any headline written for the scored article (by anyone);
  * never a headline for a test-split article.
The k headlines are a seeded pick from the same ordering for every k, so the sets are nested
(2 of them are among the 5, the 5 among the 10, ...). k = 5 is the LM leak check, and k = 0 is the
plain raw prompt.

For each k: matching accuracy vs chance (exact p), and mean USS with a 95% article-bootstrap CI.
Writes results/dose_response_<timestamp>/: dose_response.json, scores.csv, targets.csv and
dose_response.png (mean USS against k, with CI band). Runs under `caffeinate -i`.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from leak_check import gold_pool, planted, text_collisions  # noqa: E402

from uss.jobs import build_jobs  # noqa: E402
from uss.metrics import article_bootstrap, summarize, triple_table  # noqa: E402
from uss.scoring import make_scorer  # noqa: E402
from uss.utils import PROJECT_ROOT, RunLog, load_config, set_seed  # noqa: E402

BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def power_source() -> str:
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return out.split("'")[1] if "'" in out else "unknown"


def plot(rows, model, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ks = [r["k"] for r in rows]
    mean = [r["mean_uss"] for r in rows]
    lo = [r["mean_uss_ci95"][0] for r in rows]
    hi = [r["mean_uss_ci95"][1] for r in rows]
    ax.fill_between(ks, lo, hi, color=BLUE, alpha=0.18, linewidth=0, label="95% CI (article bootstrap)")
    ax.plot(ks, mean, color=BLUE, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, label="mean USS")
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_xticks(ks)
    ax.set_xlabel("k = other gold headlines planted per reader (list length 20 + k)", color=INK2, fontsize=9)
    ax.set_ylabel("mean USS (nats/token)", color=INK2, fontsize=9)
    ax.set_title(f"Dose-response on dev ({rows[0]['n_triples']} targets), {model.split('/')[1]}",
                 color=INK, fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 2, 5, 10, 20])
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    if power_source() != "AC Power":
        raise SystemExit(f"On {power_source()}: plug the Mac in.")
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])

    proc = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    dev = pd.read_parquet(proc / "split_dev.parquet")
    pool = gold_pool(proc)
    seed, n_hist = cfg["prompt"]["history_seed"], cfg["prompt"]["n_history"]
    # Every reader must have at least n_history titles left once the scored article is removed,
    # so every list really has n_history titles (plus k planted).
    short = [(t.reader_id, t.article_id) for t in dev.itertuples()
             if sum(nid != t.article_id for nid in t.history_ids) < n_hist]
    assert not short, f"histories shorter than {n_hist}: {short[:5]}"
    entry = next(e for e in cfg["models"]["scorers"] if e["id"] == args.model)
    with RunLog("dose_response", cfg) as run:
        scorer = make_scorer(args.model, cfg["scoring"], backend="mlx", batch_size=entry.get("batch_size", 4))
        run.extra.update(model=scorer.describe(), ks=args.ks, n_history=n_hist,
                         dev={"articles": int(dev.article_id.nunique()), "triples": len(dev)})
        rows, frames, targets = [], [], []
        for k in args.ks:
            def extra(reader, art, k=k):
                items = planted(pool, reader, art, k, seed)
                assert len(items) == k, f"{reader}: only {len(items)} headlines to plant, need {k}"
                return items
            pairs, meta = build_jobs(dev, ["raw"], cfg["prompt"], scorer.tokenizer, extra_items_fn=extra)
            meta["s"] = scorer.mean_logprobs(pairs)
            meta["k"] = k
            tab = triple_table(meta, "raw")
            tab["match"] = tab.match.astype(float)
            tab["k"] = k
            s = summarize(tab)
            s.update(k=k, list_length=n_hist + k,
                     mean_uss_ci95=article_bootstrap(tab, "uss", cfg["seed"]),
                     accuracy_ci95=article_bootstrap(tab, "match", cfg["seed"]),
                     target_text_among_planted=text_collisions(dev, pool, k, seed))
            rows.append(s)
            frames.append(meta)
            targets.append(tab)
            print(f"k={k:2d}  {s['matches']}/{s['expected_matches']:.1f}  p={s['p_above_chance']:.3f}  "
                  f"USS {s['mean_uss']:+.4f} [{s['mean_uss_ci95'][0]:+.4f}, {s['mean_uss_ci95'][1]:+.4f}]")
            run.save_json("dose_response.json", rows)
        pd.concat(frames).to_csv(run.dir / "scores.csv", index=False)
        pd.concat(targets).to_csv(run.dir / "targets.csv", index=False)
        plot(rows, args.model, run.dir / "dose_response.png")


if __name__ == "__main__":
    main()
