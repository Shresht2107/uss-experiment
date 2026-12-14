"""Backend checks on a real model (default Qwen/Qwen3-0.6B-Base), results saved under results/.

1. Agreement: on the 20-triple dev set (raw condition, every reader's history), MLX vs
   PyTorch-MPS at the scoring precision (scoring.mlx.dtype, fp32). Pass if max |Δs| < 0.05
   nats/token and the winning history is the same for every triple. bf16 and fp16 are also run
   as diagnostics (they failed on 2026-12-06, which is why scoring uses fp32).
2. Batched vs single, fp32, for each backend, on the same dev-set prompts.

    uv run python scripts/check_backends.py [--model Qwen/Qwen3-0.6B-Base]
"""

import argparse
import gc

import pandas as pd

from uss.backend_check import backend_agreement, batched_vs_single
from uss.jobs import build_jobs
from uss.scoring import load_tokenizer, make_scorer
from uss.utils import PROJECT_ROOT, RunLog, load_config

TOL_PER_TOKEN = 0.05


def run_checks(cfg, model_id, run=None) -> dict:
    dev = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_dir"] / "dev_triples.parquet")
    sc = cfg["scoring"]
    out = {"model": model_id, "dev_triples": len(dev), "tolerance_per_token": TOL_PER_TOKEN}

    # The pass criterion is the scoring dtype; the 16-bit runs are diagnostics only.
    main_dtype = sc["mlx"]["dtype"]
    out["criterion_dtype"] = main_dtype
    for dtype in dict.fromkeys([main_dtype, "bfloat16", "float16"]):
        m = make_scorer(model_id, sc, backend="mlx", dtype=dtype, batch_size=8)
        t = make_scorer(model_id, sc, backend="torch", dtype=dtype, batch_size=8)
        agr = backend_agreement(m, t, dev, cfg["prompt"])
        if run is not None:
            agr["_scores"].to_csv(run.dir / f"agreement_scores_{dtype}.csv", index=False)
        agr.pop("_scores")
        agr.update(mlx=m.describe(), torch=t.describe(),
                   within_tolerance=agr["max_abs_diff_per_token"] < TOL_PER_TOKEN,
                   passed=agr["max_abs_diff_per_token"] < TOL_PER_TOKEN and agr["same_winner_all"])
        out[f"agreement_{dtype}"] = agr
        print(f"agreement {dtype}: max {agr['max_abs_diff_per_token']:.5f} "
              f"same winner {agr['same_winner_count']}/{agr['triples']} passed={agr['passed']}")
        del m, t
        gc.collect()

    pairs, _ = build_jobs(dev, ["raw"], cfg["prompt"], load_tokenizer(model_id))
    out["batched_vs_single_fp32"] = {}
    for backend in ("mlx", "torch"):
        s = make_scorer(model_id, sc, backend=backend, dtype="float32", batch_size=8)
        out["batched_vs_single_fp32"][backend] = {**batched_vs_single(s, pairs, 8), **s.describe()}
        del s
        gc.collect()
    out["passed"] = out[f"agreement_{main_dtype}"]["passed"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    args = ap.parse_args()
    cfg = load_config(args.config)
    with RunLog("check_backends", cfg) as run:
        out = run_checks(cfg, args.model, run)
        run.save_json("check_backends.json", out)
        import json
        print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
