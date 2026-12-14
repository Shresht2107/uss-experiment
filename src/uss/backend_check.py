"""Checks that the MLX and PyTorch backends agree and that batching does not change scores."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .jobs import build_jobs


def batched_vs_single(scorer, pairs, batch_size: int = 8) -> dict:
    """Max |batched - single| on the summed target log-prob and on s (per token)."""
    old = scorer.batch_size
    scorer.batch_size = batch_size
    batched = scorer.score(pairs)
    scorer.batch_size = 1
    single = scorer.score(pairs)
    scorer.batch_size = old
    assert all(nb == ns for (_, nb), (_, ns) in zip(batched, single))
    d_sum = [abs(b - s) for (b, _), (s, _) in zip(batched, single)]
    d_tok = [abs(b - s) / n for (b, n), (s, _) in zip(batched, single)]
    return {"pairs": len(pairs), "batch_size": batch_size, "max_abs_diff_sum": max(d_sum),
            "max_abs_diff_per_token": max(d_tok)}


def backend_agreement(mlx_scorer, torch_scorer, dev: pd.DataFrame, pcfg: dict) -> dict:
    """Score every (target headline, history) pair of the dev set (raw condition) with both
    backends. Compare s per pair, and whether the winning history is the same for every triple."""
    pairs, meta = build_jobs(dev, ["raw"], pcfg, mlx_scorer.tokenizer)
    meta = meta.assign(s_mlx=mlx_scorer.mean_logprobs(pairs), s_torch=torch_scorer.mean_logprobs(pairs))
    diff = (meta.s_mlx - meta.s_torch).abs()
    win = meta.groupby(["article_id", "target_id"]).apply(
        lambda g: pd.Series({"win_mlx": g.loc[g.s_mlx.idxmax(), "history_reader"],
                             "win_torch": g.loc[g.s_torch.idxmax(), "history_reader"],
                             # gap between best and second-best history, to judge near-ties
                             "margin_mlx": float(np.diff(np.sort(g.s_mlx.to_numpy())[-2:])[0])}),
        include_groups=False)
    same = (win.win_mlx == win.win_torch)
    return {"pairs": len(meta), "triples": len(win), "max_abs_diff_per_token": float(diff.max()),
            "mean_abs_diff_per_token": float(diff.mean()), "same_winner_all": bool(same.all()),
            "same_winner_count": int(same.sum()),
            "disagreements": win[~same].reset_index().to_dict("records"), "_scores": meta}
