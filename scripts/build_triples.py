"""Build (reader, article, gold headline, history) triples, sample 500 articles, save parquet.

    uv run python scripts/build_triples.py [--config configs/default.yaml]

Outputs in data/processed/:
    triples_all.parquet      every kept triple
    triples_sample.parquet   all triples of `sample_articles` randomly chosen articles (seeded)
    dev_triples.parquet      ~`dev_triples` triples made of whole articles, for smoke tests
"""

import argparse
import hashlib

from uss.data import build_triples, dev_subset, load_news, load_test, sample_articles
from uss.utils import PROJECT_ROOT, RunLog, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    pens = PROJECT_ROOT / cfg["paths"]["pens_dir"]
    out = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    dcfg = cfg["data"]

    with RunLog("build_triples", cfg) as run:
        test, notes = load_test(pens)
        ids = set().union(*test.click_ids, *test.article_ids)
        news = load_news(pens, ids=ids)
        triples, log = build_triples(test, news, dcfg["min_readers_per_article"])
        log["load_notes"] = notes

        sample = sample_articles(triples, dcfg["sample_articles"], cfg["seed"])
        dev = dev_subset(sample, dcfg["dev_triples"], cfg["seed"])
        # Leakage stats for the sample: how often the scored article sits in some reader's history.
        in_own = sum(a in set(h) for a, h in zip(sample.article_id, sample.history_ids))
        log["sample"] = {"articles": int(sample.article_id.nunique()), "triples": len(sample),
                         "readers_per_article_mean": round(float(sample.groupby("article_id").size().mean()), 2),
                         "triples_whose_own_history_contains_the_article": int(in_own)}
        # Fingerprint of the sample, to check another machine (e.g. Kaggle) drew the same articles.
        log["sample"]["article_ids_sha256"] = hashlib.sha256(
            ",".join(sorted(sample.article_id.unique())).encode()).hexdigest()[:16]
        log["dev"] = {"articles": int(dev.article_id.nunique()), "triples": len(dev)}

        triples.to_parquet(out / "triples_all.parquet", index=False)
        sample.to_parquet(out / "triples_sample.parquet", index=False)
        dev.to_parquet(out / "dev_triples.parquet", index=False)
        run.save_json("build_log.json", log)
        for k, v in log.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
