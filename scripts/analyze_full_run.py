"""Analysis of the full test-split run: every number and plot that goes into results/test_report.md.

    uv run python scripts/analyze_full_run.py [--allow-incomplete]
    uv run python scripts/analyze_full_run.py --scorers meta-llama/Llama-3.2-3B --conditions none raw

Inputs (latest of each unless given):
    results/full_run_test/scores/<model>/<condition>/chunk_*.csv     LM scores (scripts/full_run.py)
    results/baseline_embed_*/test_all_titles.csv                     embedding baseline on test
    results/leak_check_*/leak_check.json                             positive controls on dev
For each scorer and condition (raw, keyphrase; `none` is the reference for history gain):
  * matching accuracy vs chance, matches / expected, exact Poisson-binomial p (one-sided)
  * mean USS and mean history gain, each with a 95% bootstrap CI resampled by ARTICLE
  * paired raw - keyphrase difference in matching accuracy and in mean USS, article bootstrap CI
The minimum detectable effect (MDE) is the smallest additive lift in matching accuracy over chance
that this test set detects with the same one-sided exact test at alpha 0.05 with 80% power.
Writes results/analyze_full_run_<timestamp>/: analysis.json, tables.md, targets_<model>.csv and
three PNGs (USS histograms, raw vs keyphrase USS, history gain by condition).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from uss.metrics import article_bootstrap, matches_above_chance_p, triple_table  # noqa: E402
from uss.utils import PROJECT_ROOT, RunLog, load_config  # noqa: E402

FROZEN = PROJECT_ROOT / "configs" / "frozen_test_run.yaml"
B = 2000                 # bootstrap resamples
ALPHA, POWER = 0.05, 0.80
# Reference palette (dataviz skill): categorical slots 1-2, text inks, light surface.
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
COND_COLOR = {"raw": BLUE, "keyphrase": ORANGE}


def latest(pattern: str) -> Path:
    found = sorted((PROJECT_ROOT / "results").glob(pattern))
    if not found:
        raise SystemExit(f"no results/{pattern}")
    return found[-1]


def load_scores(scores_dir: Path, mid: str, conditions, n_chunks, allow_incomplete) -> pd.DataFrame:
    frames = []
    for c in conditions:
        files = sorted((scores_dir / mid.replace("/", "__") / c).glob("chunk_*.csv"))
        if len(files) != n_chunks and not allow_incomplete:
            raise SystemExit(f"{mid} {c}: {len(files)}/{n_chunks} chunks; finish the run or pass --allow-incomplete")
        frames += [pd.read_csv(f, dtype={"article_id": str}) for f in files]
    df = pd.concat(frames, ignore_index=True)
    if not np.isfinite(df.s).all():
        raise SystemExit(f"{mid}: non-finite scores")
    return df


# ---------- statistics -------------------------------------------------------------------

def critical_matches(chances) -> int:
    """Smallest k with P(X >= k) <= ALPHA under chance."""
    k = int(np.ceil(np.sum(chances)))
    while matches_above_chance_p(k, chances) > ALPHA:
        k += 1
    return k


def power_at(lift: float, chances, k_crit: int) -> float:
    return matches_above_chance_p(k_crit, np.minimum(1.0, np.asarray(chances) + lift))


def mde(chances) -> dict:
    """Smallest additive lift d in each target's match probability (chance_i + d) that the
    one-sided exact test detects with probability >= POWER. Bisection on d."""
    k = critical_matches(chances)
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power_at(mid, chances, k) < POWER else (lo, mid)
    return {"critical_matches": k, "expected_by_chance": float(np.sum(chances)),
            "lift_accuracy_points": hi, "chance_accuracy": float(np.mean(chances)),
            "detectable_accuracy": float(np.mean(chances)) + hi}


def condition_summary(tab: pd.DataFrame, seed: int) -> dict:
    m = int(tab.match.sum())
    return {"n_targets": len(tab), "articles": int(tab.article_id.nunique()), "matches": m,
            "expected_matches": float(tab.chance.sum()), "matching_accuracy": float(tab.match.mean()),
            "chance": float(tab.chance.mean()),
            "accuracy_ci95": article_bootstrap(tab, "match", seed),
            "p_above_chance": matches_above_chance_p(m, tab.chance.to_numpy()),
            "mean_uss": float(tab.uss.mean()), "mean_uss_ci95": article_bootstrap(tab, "uss", seed),
            "uss_positive_share": float((tab.uss > 0).mean()),
            "mean_history_gain": float(tab.history_gain.mean()),
            "mean_history_gain_ci95": article_bootstrap(tab, "history_gain", seed),
            "history_gain_negative_share": float((tab.history_gain < 0).mean())}


def paired(raw: pd.DataFrame, kp: pd.DataFrame, seed: int) -> dict:
    both = raw.merge(kp, on=["article_id", "target_id"], suffixes=("_raw", "_kp"))
    both["d_match"] = both.match_raw.astype(float) - both.match_kp.astype(float)
    both["d_uss"] = both.uss_raw - both.uss_kp
    return {"n_targets": len(both),
            "accuracy_diff": float(both.d_match.mean()),
            "accuracy_diff_ci95": article_bootstrap(both, "d_match", seed),
            "mean_uss_diff": float(both.d_uss.mean()),
            "mean_uss_diff_ci95": article_bootstrap(both, "d_uss", seed)}, both


# ---------- plots ------------------------------------------------------------------------

def style(ax, title):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_uss_hist(tabs, path):
    models = list(tabs)
    conds = list(tabs[models[0]])
    fig, axes = plt.subplots(len(models), len(conds), figsize=(max(4.5 * len(conds), 8.5), 3.2 * len(models)),
                             squeeze=False, sharex=True)
    allv = np.concatenate([t.uss for m in models for t in tabs[m].values()])
    bins = np.linspace(np.percentile(allv, 0.5), np.percentile(allv, 99.5), 50)
    for r, m in enumerate(models):
        for c, cond in enumerate(conds):
            ax, t = axes[r][c], tabs[m][cond]
            ax.hist(np.clip(t.uss, bins[0], bins[-1]), bins=bins, color=COND_COLOR[cond], edgecolor="white", linewidth=0.5)
            ax.axvline(0, color=INK, linewidth=1.2)
            style(ax, f"{m.split('/')[1]}, {cond}: mean USS {t.uss.mean():+.4f}")
            ax.set_xlabel("USS (nats/token)", color=INK2, fontsize=8)
            ax.set_ylabel("targets", color=INK2, fontsize=8)
    fig.suptitle("USS per target on the test split (0 = true reader's history no better than others')\n"
                 "Values beyond the 0.5th and 99.5th percentiles are counted in the end bins.",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_raw_vs_kp(pairs, path):
    models = list(pairs)
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.4), squeeze=False)
    for i, m in enumerate(models):
        ax, b = axes[0][i], pairs[m]
        lim = np.percentile(np.abs(np.concatenate([b.uss_raw, b.uss_kp])), 99.5)
        ax.scatter(b.uss_kp, b.uss_raw, s=8, color=BLUE, alpha=0.35, linewidths=0)
        ax.plot([-lim, lim], [-lim, lim], color=INK2, linewidth=1, linestyle="--")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        r = np.corrcoef(b.uss_kp, b.uss_raw)[0, 1]
        off = int(((b.uss_kp.abs() > lim) | (b.uss_raw.abs() > lim)).sum())
        style(ax, f"{m.split('/')[1]}: r = {r:.2f}, {len(b)} targets\n({off} outside the axes)")
        ax.set_xlabel("USS, keyphrase", color=INK2, fontsize=8)
        ax.set_ylabel("USS, raw titles", color=INK2, fontsize=8)
    fig.suptitle("Raw-title vs keyphrase USS, same target\n(dashed line: equal)", color=INK, fontsize=10,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_gain(tabs, path):
    models = list(tabs)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    pos, labels = [], []
    for i, m in enumerate(models):
        for j, cond in enumerate(tabs[m]):
            x = i * 3 + j
            vals = tabs[m][cond].history_gain.to_numpy()
            bp = ax.boxplot(vals, positions=[x], widths=0.6, showfliers=False, patch_artist=True,
                            medianprops={"color": INK, "linewidth": 1.5},
                            whiskerprops={"color": INK2}, capprops={"color": INK2},
                            boxprops={"facecolor": COND_COLOR[cond], "edgecolor": "white", "linewidth": 2})
            ax.plot([x], [vals.mean()], marker="D", markersize=6, color="white", markeredgecolor=INK)
            pos.append(x)
            labels.append(f"{m.split('/')[1]}\n{cond}")
    ax.axhline(0, color=INK, linewidth=1.2)
    ax.set_xticks(pos, labels, fontsize=8)
    style(ax, "History gain s(true history) − s(no history), per target (box: quartiles, whiskers 1.5 IQR, ◆ mean)")
    ax.set_ylabel("nats/token", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------- report tables ----------------------------------------------------------------

def ci(c):
    return f"[{c[0]:+.4f}, {c[1]:+.4f}]"


def tables_md(out) -> str:
    lines = ["| method | condition | matches / expected | accuracy vs chance (95% CI) | p | mean USS (95% CI) | "
             "mean history gain, nats/tok (95% CI) |", "|---|---|---|---|---|---|---|"]
    for m, conds in out["lm"].items():
        for c, s in conds.items():
            lines.append(f"| {m} | {c} | {s['matches']} / {s['expected_matches']:.1f} | "
                         f"{s['matching_accuracy']:.3f} vs {s['chance']:.3f} ({s['accuracy_ci95'][0]:.3f}–"
                         f"{s['accuracy_ci95'][1]:.3f}) | {s['p_above_chance']:.3f} | {s['mean_uss']:+.4f} "
                         f"{ci(s['mean_uss_ci95'])} | {s['mean_history_gain']:+.3f} {ci(s['mean_history_gain_ci95'])} |")
    e = out["embedding_baseline"]
    lines.append(f"| MiniLM centroid (no LM) | all history titles | {e['matches']} / {e['expected_matches']:.1f} | "
                 f"{e['matching_accuracy']:.3f} vs {e['chance']:.3f} ({e['accuracy_ci95'][0]:.3f}–"
                 f"{e['accuracy_ci95'][1]:.3f}) | {e['p_above_chance']:.3f} | n/a | n/a |")
    if not out["paired_raw_minus_keyphrase"]:
        return "\n".join(lines) + "\n"
    lines += ["", "| scorer | raw − keyphrase: accuracy (95% CI) | raw − keyphrase: mean USS (95% CI) |", "|---|---|---|"]
    for m, d in out["paired_raw_minus_keyphrase"].items():
        lines.append(f"| {m} | {d['accuracy_diff']:+.4f} {ci(d['accuracy_diff_ci95'])} | "
                     f"{d['mean_uss_diff']:+.4f} {ci(d['mean_uss_diff_ci95'])} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(FROZEN))
    ap.add_argument("--allow-incomplete", action="store_true", help="analyse whatever chunks exist (testing)")
    ap.add_argument("--scorers", nargs="+", default=None, help="default: full_run.scorers")
    ap.add_argument("--conditions", nargs="+", default=None, help="default: full_run.conditions")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fr = cfg["full_run"]
    fr.update({k: v for k, v in {"scorers": args.scorers, "conditions": args.conditions}.items() if v})
    seed = cfg["seed"]
    test = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_dir"] / "split_test.parquet")
    n_chunks = -(-test.article_id.nunique() // fr["articles_per_chunk"])
    scores_dir = PROJECT_ROOT / fr["out_dir"] / "scores"

    with RunLog("analyze_full_run", cfg) as run:
        out = {"bootstrap_resamples": B, "alpha": ALPHA, "power": POWER, "lm": {}, "paired_raw_minus_keyphrase": {},
               "inputs": {"scores": str(scores_dir)}}
        tabs, pairs = {}, {}
        for mid in fr["scorers"]:
            sdir = scores_dir / mid.replace("/", "__")
            if not sdir.exists():
                print(f"{mid}: no scores yet")
                continue
            scores = load_scores(scores_dir, mid, fr["conditions"], n_chunks, args.allow_incomplete)
            missing = set(fr["conditions"]) - set(scores.condition)
            if missing:  # only possible with --allow-incomplete
                print(f"{mid}: skipped, no scores yet for {sorted(missing)}")
                continue
            tabs[mid] = {}
            for cond in [c for c in fr["conditions"] if c != "none"]:
                tab = triple_table(scores[scores.condition.isin(["none", cond])], cond)
                tab["match"] = tab.match.astype(float)
                if not args.allow_incomplete:
                    assert len(tab) == len(test), f"{mid} {cond}: {len(tab)} targets, expected {len(test)}"
                tab["condition"] = cond
                tabs[mid][cond] = tab
                out["lm"].setdefault(mid, {})[cond] = condition_summary(tab, seed)
                print(mid, cond, {k: v for k, v in out["lm"][mid][cond].items() if "ci" not in k})
            pd.concat(tabs[mid].values()).to_csv(run.dir / f"targets_{mid.replace('/', '__')}.csv", index=False)
            if {"raw", "keyphrase"} <= set(tabs[mid]):
                out["paired_raw_minus_keyphrase"][mid], pairs[mid] = paired(tabs[mid]["raw"], tabs[mid]["keyphrase"], seed)
                print(mid, "raw - keyphrase", out["paired_raw_minus_keyphrase"][mid])

        base_dir = latest("baseline_embed_*/test_all_titles.csv").parent
        btab = pd.read_csv(base_dir / "test_all_titles.csv", dtype={"article_id": str})
        btab["match"] = btab.match.astype(float)
        m = int(btab.match.sum())
        out["embedding_baseline"] = {
            "source": str(base_dir), "n_targets": len(btab), "matches": m, "expected_matches": float(btab.chance.sum()),
            "matching_accuracy": float(btab.match.mean()), "chance": float(btab.chance.mean()),
            "accuracy_ci95": article_bootstrap(btab, "match", seed),
            "p_above_chance": matches_above_chance_p(m, btab.chance.to_numpy())}
        chances = 1 / test.article_id.map(test.groupby("article_id").reader_id.nunique()).to_numpy()
        out["mde"] = mde(chances)
        print("MDE", out["mde"])
        # The positive-control run with both checks (later leak-check runs add other LM scorers only).
        leak_dir = max(p.parent for p in (PROJECT_ROOT / "results").glob("leak_check_*/leak_check.json")
                       if "embedding" in json.loads(p.read_text()))
        out["leak_check_dev"] = {"source": str(leak_dir), **json.loads((leak_dir / "leak_check.json").read_text())}

        if tabs:
            plot_uss_hist(tabs, run.dir / "uss_histogram.png")
            if pairs:
                plot_raw_vs_kp(pairs, run.dir / "uss_raw_vs_keyphrase.png")
            plot_gain(tabs, run.dir / "history_gain_by_condition.png")
            (run.dir / "tables.md").write_text(tables_md(out))
        run.save_json("analysis.json", out)


if __name__ == "__main__":
    main()
