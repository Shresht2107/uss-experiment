"""USS, matching accuracy and history gain.

Notation: for a triple (reader u, article d, gold headline y), s(h) is the mean per-token
log-prob of y when the prompt shows history h. h_u is the true reader's history; h_k for k != u
are the histories of the other readers of the same article.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import logsumexp


def uss(s_true: float, s_others) -> float:
    """USS = s(h_u) - log(mean_k exp(s(h_k))).

    Computed with the logsumexp trick: subtract the max m first, so exp never overflows, and
    log mean exp(s) = m + log mean exp(s - m). Written this way, identical histories give
    mean(exp(0)) = 1 and log(1) = 0 exactly, so USS is exactly 0 (no float residue).
    """
    s_others = np.asarray(s_others, dtype=np.float64)
    if s_others.size == 0:
        raise ValueError("USS needs at least one other reader")
    m = s_others.max()
    return float((s_true - m) - math.log(np.mean(np.exp(s_others - m))))


def uss_logsumexp(s_true: float, s_others) -> float:
    """Same quantity via scipy's logsumexp (used in tests as a cross-check)."""
    s_others = np.asarray(s_others, dtype=np.float64)
    return float(s_true - (logsumexp(s_others) - math.log(s_others.size)))


def is_match(s_true: float, s_others) -> bool:
    """True if the true reader's history gives a strictly higher s than every other history."""
    return bool(s_true > np.max(s_others))


def history_gain(s_true: float, s_none: float) -> float:
    return float(s_true - s_none)


def triple_table(scores: pd.DataFrame, condition: str) -> pd.DataFrame:
    """Per-target metrics from a long table of scores.

    `scores` has one row per scoring pass with columns:
        article_id, target_reader (whose gold headline y is scored),
        history_reader (whose history is shown; None/NaN for the `none` condition), condition, s,
        and optionally target_id (needed when a reader wrote two headlines for one article: each is
        its own target, matched against the article's other readers).
    Returns one row per target with uss, match, chance (1 / unique readers), n_readers and, if
    `none` scores are present, history_gain.
    """
    key = "target_id" if "target_id" in scores else "target_reader"
    cond = scores[scores.condition == condition]
    none = scores[scores.condition == "none"].set_index(["article_id", key])["s"]
    rows = []
    for (art, tid), g in cond.groupby(["article_id", key]):
        tgt = g.target_reader.iloc[0]
        true = g.loc[g.history_reader == tgt, "s"]
        others = g.loc[g.history_reader != tgt, "s"].to_numpy()
        if len(true) != 1 or len(others) == 0 or g.history_reader.duplicated().any():
            raise ValueError(f"article {art}, target {tid}: need 1 true and >=1 other history, each once")
        s_true = float(true.iloc[0])
        row = {"article_id": art, "target_id": tid, "target_reader": tgt, "n_readers": len(g),
               "s_true": s_true, "uss": uss(s_true, others), "match": is_match(s_true, others),
               "chance": 1.0 / len(g)}
        if (art, tid) in none.index:
            row["history_gain"] = history_gain(s_true, float(none.loc[(art, tid)]))
        rows.append(row)
    return pd.DataFrame(rows)


def matches_above_chance_p(matches: int, chances) -> float:
    """One-sided exact p-value P(X >= matches) when triple i is a match with probability chances[i].

    X is a sum of independent coin flips with different probabilities (a Poisson-binomial
    variable). We build its exact distribution by adding one triple at a time: after a triple with
    probability p, P(X = j) becomes P_old(j) * (1 - p) + P_old(j - 1) * p.
    """
    dist = np.array([1.0])
    for p in chances:
        dist = np.append(dist * (1 - p), 0.0) + np.append(0.0, dist * p)
    return float(min(1.0, dist[matches:].sum()))


def summarize(table: pd.DataFrame) -> dict:
    n_match = int(table.match.sum())
    out = {"n_triples": len(table), "matches": n_match, "expected_matches": float(table.chance.sum()),
           "matching_accuracy": float(table.match.mean()), "chance": float(table.chance.mean()),
           "p_above_chance": matches_above_chance_p(n_match, table.chance.to_numpy()),
           "mean_uss": float(table.uss.mean()), "uss_positive_share": float((table.uss > 0).mean())}
    if "history_gain" in table:
        out["mean_history_gain"] = float(table.history_gain.mean())
        out["history_gain_negative_share"] = float((table.history_gain < 0).mean())
    return out


def article_bootstrap(tab: pd.DataFrame, col: str, seed: int, n_boot: int = 2000) -> tuple[float, float]:
    """95% percentile CI of the mean of `col` over targets, resampling whole ARTICLES with
    replacement (targets of one article share histories, so they are not independent)."""
    per_art = tab.groupby("article_id")[col].agg(["sum", "count"])
    sums, counts = per_art["sum"].to_numpy(float), per_art["count"].to_numpy(float)
    pick = np.random.default_rng(seed).integers(0, len(sums), (n_boot, len(sums)))
    vals = sums[pick].sum(1) / counts[pick].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
