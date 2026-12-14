"""Open every PENS file, print its real schema and example rows, and report dataset stats.

    uv run python scripts/inspect_data.py [--config configs/default.yaml]
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from uss.data import NEWS_FILE, TEST_FILE, load_news, load_test
from uss.utils import PROJECT_ROOT, RunLog, load_config

PAPER = {"readers": 103, "articles": 3940, "readers_per_article": 5}


def show_raw(path: Path, n_rows: int = 3, width: int = 160):
    """Print header, field counts and a few rows exactly as they are in the file."""
    print(f"\n=== {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")
    field_counts, n_lines = Counter(), 0
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        examples = []
        for line in f:
            n_lines += 1
            parts = line.rstrip("\n").split("\t")
            field_counts[len(parts)] += 1
            if len(examples) < n_rows:
                examples.append(parts)
    print(f"columns ({len(header)}): {header}")
    print(f"data rows: {n_lines}; fields per row: {dict(field_counts)}")
    for ex in examples:
        print("  ---")
        for name, val in zip(header, ex):
            print(f"  {name:16s} {val[:width]!r}{' ...' if len(val) > width else ''}")
    return {"columns": header, "rows": n_lines, "fields_per_row": dict(field_counts)}


def dist(x) -> dict:
    x = np.asarray(list(x))
    return {"min": int(x.min()), "median": float(np.median(x)), "mean": round(float(x.mean()), 2),
            "max": int(x.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    pens = PROJECT_ROOT / cfg["paths"]["pens_dir"]
    for f in (TEST_FILE, NEWS_FILE):
        if not (pens / f).exists():
            sys.exit(f"missing {pens / f}: put the PENS files in {pens}")

    with RunLog("inspect_data", cfg) as run:
        stats = {"raw": {f: show_raw(pens / f) for f in (TEST_FILE, NEWS_FILE)}}

        test, notes = load_test(pens)
        stats["load_notes"] = notes
        print(f"\nload notes: {notes}")

        print("\n=== parsed test set (first reader)")
        r0 = test.iloc[0]
        print(f"reader {r0.reader_id}: {len(r0.click_ids)} clicks, {len(r0.article_ids)} articles, "
              f"{len(r0.gold_titles)} titles")
        for aid, y in list(zip(r0.article_ids, r0.gold_titles))[:3]:
            print(f"  {aid}: {y!r}")

        all_ids = set().union(*test.click_ids, *test.article_ids)
        news = load_news(pens, ids=all_ids)
        news_all_count = stats["raw"][NEWS_FILE]["rows"]
        print(f"\nnews rows matching test IDs: {len(news)} (news.tsv has {news_all_count} rows)")
        print(news.head(3).assign(body=lambda d: d.body.str[:80]).to_string())

        # --- core stats
        pairs = [(r.reader_id, a) for r in test.itertuples() for a in r.article_ids]
        per_article = Counter(a for _, a in pairs)
        body_ok = news.set_index("news_id").body.str.strip().str.len() > 0
        test_articles = set(per_article)
        missing_from_news = test_articles - set(news.news_id)
        missing_body = [a for a in test_articles if a in body_ok.index and not body_ok[a]]
        clicks_missing = sum(c not in set(news.news_id) for r in test.itertuples() for c in r.click_ids)

        stats["readers"] = int(test.reader_id.nunique())
        stats["test_articles"] = len(test_articles)
        stats["reader_article_pairs"] = len(pairs)
        stats["articles_per_reader"] = dist(len(a) for a in test.article_ids)
        stats["readers_per_article"] = dist(per_article.values())
        stats["readers_per_article_histogram"] = dict(sorted(Counter(per_article.values()).items()))
        stats["history_length_per_reader"] = dist(len(c) for c in test.click_ids)
        stats["history_unique_length_per_reader"] = dist(len(set(c)) for c in test.click_ids)
        stats["readers_with_history_below_n"] = int(sum(len(c) < cfg["prompt"]["n_history"] for c in test.click_ids))
        stats["test_articles_missing_from_news"] = len(missing_from_news)
        stats["test_articles_missing_body"] = len(missing_body)
        stats["clicks_missing_from_news"] = int(clicks_missing)
        stats["empty_gold_titles"] = int(sum(t == "" for ts in test.gold_titles for t in ts))

        # --- history ordering evidence
        def is_sorted_numeric(ids):
            nums = [int(i[1:]) for i in ids]
            return nums == sorted(nums)
        stats["ordering"] = {
            "timestamp_columns_in_test_file": [c for c in stats["raw"][TEST_FILE]["columns"]
                                               if "time" in c.lower() or "date" in c.lower()],
            "readers_with_repeated_clicks": int(sum(len(c) != len(set(c)) for c in test.click_ids)),
            "mean_repeats_per_reader": round(float(np.mean([len(c) - len(set(c)) for c in test.click_ids])), 2),
            "readers_with_click_list_sorted_by_id": int(sum(is_sorted_numeric(c) for c in test.click_ids)),
        }

        # --- leakage: do histories contain the test articles themselves?
        own = sum(len(set(r.click_ids) & set(r.article_ids)) for r in test.itertuples())
        any_test = sum(len(set(r.click_ids) & test_articles) for r in test.itertuples())
        stats["leakage"] = {"clicked_ids_that_are_own_test_articles": int(own),
                            "clicked_ids_that_are_any_test_article": int(any_test)}

        # --- comparison with the paper
        rpa = stats["readers_per_article"]["mean"]
        stats["paper_check"] = {
            "readers": [stats["readers"], PAPER["readers"]],
            "articles": [stats["test_articles"], PAPER["articles"]],
            "readers_per_article_mean": [rpa, PAPER["readers_per_article"]],
        }

        print("\n=== stats")
        for k, v in stats.items():
            if k != "raw":
                print(f"{k}: {v}")
        run.save_json("stats.json", stats)


if __name__ == "__main__":
    main()
