"""Slow checks on a real model (Qwen/Qwen3-0.6B-Base, the 20-triple dev set).

Skipped by a plain `pytest`; run them with `pytest -m slow`. Needs data/processed/dev_triples.parquet.

1. MLX and PyTorch-MPS agree at the scoring precision (scoring.mlx.dtype, fp32): max |Δs| < 0.05
   nats/token and the same winning history for every triple.
2. Batched scores equal one-at-a-time scores for each backend in fp32.
"""

import gc

import pandas as pd
import pytest

from uss.backend_check import backend_agreement, batched_vs_single
from uss.jobs import build_jobs
from uss.scoring import load_tokenizer, make_scorer
from uss.utils import PROJECT_ROOT

MODEL = "Qwen/Qwen3-0.6B-Base"
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def dev(cfg):
    path = PROJECT_ROOT / cfg["paths"]["processed_dir"] / "dev_triples.parquet"
    if not path.exists():
        pytest.skip("run scripts/build_triples.py first")
    return pd.read_parquet(path)


def test_backends_agree_at_scoring_precision(cfg, dev):
    dtype = cfg["scoring"]["mlx"]["dtype"]
    m = make_scorer(MODEL, cfg["scoring"], backend="mlx", dtype=dtype, batch_size=8)
    t = make_scorer(MODEL, cfg["scoring"], backend="torch", dtype=dtype, batch_size=8)
    agr = backend_agreement(m, t, dev, cfg["prompt"])
    print(f"\n{dtype}: max |Δs| = {agr['max_abs_diff_per_token']:.2e} nats/token, "
          f"same winner {agr['same_winner_count']}/{agr['triples']}")
    assert agr["max_abs_diff_per_token"] < 0.05
    assert agr["same_winner_all"], agr["disagreements"]
    del m, t
    gc.collect()


@pytest.mark.parametrize("backend", ["mlx", "torch"])
def test_batched_equals_single_fp32(cfg, dev, backend):
    pairs, _ = build_jobs(dev, ["raw"], cfg["prompt"], load_tokenizer(MODEL))
    s = make_scorer(MODEL, cfg["scoring"], backend=backend, dtype="float32", batch_size=8)
    d = batched_vs_single(s, pairs, 8)
    print(f"\n{backend}: {d}")
    assert d["max_abs_diff_per_token"] < 1e-3
    del s
    gc.collect()
