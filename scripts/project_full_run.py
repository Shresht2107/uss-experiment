"""Projected time for the full run on the test split, from rates measured in the ablation.

    uv run python scripts/project_full_run.py --ablation results/ablation_<ts> \
        --raw-variant N20 --keyphrase-variant interest --models ID ID

Passes per article with n readers: `none` n; `raw`, `shuffled`, `keyphrase` n*n each (every target
headline x every reader's history). Each condition's passes are divided by the rate (passes/s) the
same scorer reached on that prompt type in the ablation: none -> none, raw and shuffled -> the raw
variant, keyphrase -> the keyphrase variant. KeyBERT time is scaled from the ablation's extraction.
Writes results/project_full_run_<timestamp>/projection.json.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from uss.utils import PROJECT_ROOT, RunLog, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ablation", required=True)
    ap.add_argument("--raw-variant", default="N20")
    ap.add_argument("--keyphrase-variant", default="keyphrase")
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    abl = Path(args.ablation)
    timing = json.loads((abl / "timing.json").read_text())
    info = json.loads((abl / "run_info.json").read_text())
    test = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_dir"] / "split_test.parquet")
    n = test.groupby("article_id").reader_id.nunique()
    passes = {"none": int(n.sum()), "raw": int((n ** 2).sum()), "shuffled": int((n ** 2).sum()),
              "keyphrase": int((n ** 2).sum())}
    source = {"none": "none", "raw": args.raw_variant, "shuffled": args.raw_variant,
              "keyphrase": args.keyphrase_variant}
    dev_pairs = info["dev"]["triples"]          # keyphrase extractions = one per (reader, article) = triples
    kp_hours = info["keyphrase_seconds"] / dev_pairs * len(test) / 3600

    with RunLog("project_full_run", cfg) as run:
        out = {"test_split": {"articles": int(len(n)), "triples": len(test)}, "passes": passes,
               "rates_from": {"ablation": str(abl), **source}, "keyphrase_extraction_hours": round(kp_hours, 2),
               "models": {}}
        for mid in args.models:
            hours = {c: passes[c] / timing[mid][source[c]]["passes_per_s"] / 3600 for c in passes}
            out["models"][mid] = {"hours_by_condition": {c: round(h, 2) for c, h in hours.items()},
                                  "scoring_hours": round(sum(hours.values()), 2)}
        out["total_hours"] = round(kp_hours + sum(m["scoring_hours"] for m in out["models"].values()), 2)
        run.save_json("projection.json", out)
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
