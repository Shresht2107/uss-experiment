"""Split the 500-article sample into a dev split (~200 triples) and a test split. Save both.

    uv run python scripts/make_splits.py

All prompt and scorer choices are made on the dev split; the test split is only scored once, in the
full run, with the choices fixed. The dev split is drawn with the same seeded article order as the
earlier smoke-test set (20 triples) and triage sanity set (48 triples), so both lie inside it and
nothing already looked at is in the test split.

Outputs in data/processed/: split_dev.parquet, split_test.parquet
"""

import argparse
import hashlib

import pandas as pd

from uss.data import dev_subset
from uss.utils import PROJECT_ROOT, RunLog, load_config


def fingerprint(df) -> str:
    return hashlib.sha256(",".join(sorted(df.article_id.unique())).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    proc = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    seed = cfg["seed"]
    sample = pd.read_parquet(proc / "triples_sample.parquet")

    with RunLog("make_splits", cfg) as run:
        dev = dev_subset(sample, cfg["data"]["dev_split_triples"], seed)
        test = sample[~sample.article_id.isin(set(dev.article_id))].reset_index(drop=True)
        seen = {"smoke_test_20": dev_subset(sample, cfg["data"]["dev_triples"], seed),
                "triage_sanity_50": dev_subset(sample, cfg["triage"]["sanity_triples"], seed)}
        for name, df in seen.items():
            assert set(df.article_id) <= set(dev.article_id), f"{name} articles not all in the dev split"
        assert not set(dev.article_id) & set(test.article_id)
        assert len(dev) + len(test) == len(sample)

        log = {}
        for name, df in (("dev", dev), ("test", test)):
            log[name] = {"articles": int(df.article_id.nunique()), "triples": len(df),
                         "readers_per_article_mean": round(float(df.groupby("article_id").size().mean()), 2),
                         # mean over triples of 1 / (unique readers of the article)
                         "chance_per_triple_mean": round(float(
                             (1 / df.article_id.map(df.groupby("article_id").reader_id.nunique())).mean()), 4),
                         "article_ids_sha256": fingerprint(df),
                         # readers who wrote two headlines for the same article (both are targets)
                         "duplicate_reader_article_pairs": int(df.duplicated(["reader_id", "article_id"]).sum()),
                         "unique_reader_article_pairs": int(len(df.drop_duplicates(["reader_id", "article_id"])))}
        log["dev_contains"] = {k: len(v) for k, v in seen.items()}
        allt = pd.read_parquet(proc / "triples_all.parquet")
        log["all_triples_duplicate_reader_article_pairs"] = int(allt.duplicated(["reader_id", "article_id"]).sum())
        dev.to_parquet(proc / "split_dev.parquet", index=False)
        test.to_parquet(proc / "split_test.parquet", index=False)
        run.save_json("splits.json", log)
        print(log)


if __name__ == "__main__":
    main()
