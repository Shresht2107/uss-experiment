"""PENS loading and triple building.

Built from the real files (see scripts/inspect_data.py), not from assumed names:

personalized_test.tsv  (tab-separated, header row, one row per test reader)
    userid          e.g. "NT1"
    clicknewsID     comma-separated news IDs the reader clicked (no timestamps; may repeat)
    posnewID        comma-separated news IDs the reader wrote headlines for
    rewrite_titles  the reader's headlines, in posnewID order, joined by ";;", wrapped in quotes

news.tsv  (tab-separated, header row)
    News ID, Category, Topic, Headline, News body, Title entity, Entity content

A triple is (reader u, article d, gold headline y written by u for d, u's history).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TEST_FILE = "personalized_test.tsv"
NEWS_FILE = "news.tsv"
TITLE_SEP = ";;"

csv.field_size_limit(sys.maxsize)


def normalize_ws(text: str) -> str:
    """Collapse runs of whitespace (bodies contain "   " gaps and a few stray tabs) to one space."""
    return " ".join(text.split())


def load_test(pens_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    """One row per reader: reader_id, click_ids (list, file order), article_ids, gold_titles.

    Returns (df, notes). notes records any rows that needed repair, so callers can log them.
    A row with more than 4 tab-separated fields has a tab inside rewrite_titles; we join the
    extra fields back with a tab.
    """
    notes = {"rows_with_extra_fields": [], "rows_title_count_mismatch": []}
    rows = []
    with open(Path(pens_dir) / TEST_FILE, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        assert header == ["userid", "clicknewsID", "posnewID", "rewrite_titles"], header
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > 4:
                notes["rows_with_extra_fields"].append(parts[0])
                parts = parts[:3] + ["\t".join(parts[3:])]
            uid, clicks, pos, titles = parts
            titles = titles.strip()
            if len(titles) >= 2 and titles[0] == titles[-1] == '"':
                titles = titles[1:-1].replace('""', '"')
            title_list = [normalize_ws(t) for t in titles.split(TITLE_SEP)]
            pos_list = [p for p in pos.split(",") if p]
            if len(title_list) != len(pos_list):
                notes["rows_title_count_mismatch"].append((uid, len(pos_list), len(title_list)))
            rows.append({"reader_id": uid, "click_ids": [c for c in clicks.split(",") if c],
                         "article_ids": pos_list, "gold_titles": title_list})
    return pd.DataFrame(rows), notes


def load_news(pens_dir: str | Path, ids: set[str] | None = None) -> pd.DataFrame:
    """news_id, category, topic, headline, body. Pass `ids` to keep only those rows."""
    # Fields use CSV quoting ("..." with "" escapes, and some contain tabs inside quotes), so
    # we parse with standard quoting: QUOTE_NONE leaves stray quotes and mis-splits 2 rows.
    df = pd.read_csv(Path(pens_dir) / NEWS_FILE, sep="\t", quoting=csv.QUOTE_MINIMAL,
                     usecols=["News ID", "Category", "Topic", "Headline", "News body"],
                     dtype=str, keep_default_na=False, engine="c")
    df.columns = ["news_id", "category", "topic", "headline", "body"]
    for col in ("headline", "body"):
        df[col] = df[col].map(normalize_ws)
    if ids is not None:
        df = df[df.news_id.isin(ids)]
    return df.reset_index(drop=True)


def explode_triples(test: pd.DataFrame) -> pd.DataFrame:
    """One row per (reader, article, gold headline). Readers whose title count does not match
    their article count are skipped (load_test reports them)."""
    rows = []
    for r in test.itertuples():
        if len(r.article_ids) != len(r.gold_titles):
            continue
        for aid, y in zip(r.article_ids, r.gold_titles):
            rows.append({"reader_id": r.reader_id, "article_id": aid, "gold": y})
    return pd.DataFrame(rows)


def build_triples(test: pd.DataFrame, news: pd.DataFrame, min_readers: int) -> tuple[pd.DataFrame, dict]:
    """Triples with article text and the reader's full history (ids and titles, file order,
    repeats removed). The target article is NOT yet removed from the history: use
    history_titles_for() when building prompts, for the true and the swapped readers alike.

    Drops: empty gold headlines, articles with no body, then articles with < min_readers readers.
    Returns (triples, log of what was dropped).
    """
    log = {}
    trip = explode_triples(test)
    log["triples_initial"] = len(trip)
    trip = trip[trip.gold.str.len() > 0]
    log["triples_after_empty_gold"] = len(trip)

    news_idx = news.set_index("news_id")
    trip = trip[trip.article_id.isin(news_idx.index)]
    log["triples_after_article_in_news"] = len(trip)
    has_body = news_idx.body.str.strip().str.len() > 0
    trip = trip[trip.article_id.map(has_body)]
    log["triples_after_has_body"] = len(trip)

    counts = trip.groupby("article_id").reader_id.nunique()
    keep = counts[counts >= min_readers].index
    log["articles_before_min_readers"] = int(len(counts))
    log["articles_dropped_min_readers"] = int((counts < min_readers).sum())
    trip = trip[trip.article_id.isin(keep)].copy()
    log["articles_kept"] = int(trip.article_id.nunique())
    log["triples_kept"] = len(trip)

    trip["n_readers"] = trip.article_id.map(trip.groupby("article_id").reader_id.nunique())
    trip["body"] = trip.article_id.map(news_idx.body)
    trip["orig_headline"] = trip.article_id.map(news_idx.headline)
    hist = reader_histories(test, news)
    trip["history_ids"] = trip.reader_id.map(lambda u: [nid for nid, _ in hist[u]])
    trip["history_titles"] = trip.reader_id.map(lambda u: [t for _, t in hist[u]])
    return trip.reset_index(drop=True), log


def dedupe_keep_last(ids: list[str]) -> list[str]:
    """Drop repeated IDs, keeping each at its LAST position in file order."""
    last = {x: i for i, x in enumerate(ids)}
    return [x for i, x in enumerate(ids) if last[x] == i]


def reader_histories(test: pd.DataFrame, news: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """reader_id -> [(news_id, headline), ...] in file order, repeats removed (keep last).

    Order: the PENS paper says test annotators browsed headlines "arranged by their first
    exposure time"; it does not say the click list is in click order, and it is most likely display
    order. So prompts show a seeded random sample of titles, not the "most recent" (see README).
    Clicks whose ID is missing from news.tsv are skipped.
    """
    title = news.set_index("news_id").headline
    return {r.reader_id: [(c, title[c]) for c in dedupe_keep_last(r.click_ids) if c in title.index]
            for r in test.itertuples()}


def history_titles_for(history: list[tuple[str, str]], article_id: str) -> list[str]:
    """A reader's history titles with the target article removed.

    Leakage guard: some histories contain test articles themselves (their ORIGINAL headline).
    Showing it while scoring a rewrite of the same article would inflate s for whoever clicked it,
    so the article being scored is always removed from every history first.
    """
    return [t for nid, t in history if nid != article_id]


def sample_articles(triples: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """All triples of n articles drawn at random (seeded). Articles are sorted first so the
    draw does not depend on row order."""
    arts = np.sort(triples.article_id.unique())
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(arts, size=min(n, len(arts)), replace=False))
    return triples[triples.article_id.isin(chosen)].reset_index(drop=True)


def dev_subset(triples: pd.DataFrame, n_triples: int, seed: int) -> pd.DataFrame:
    """About n_triples triples made of WHOLE articles (so every triple has all its other readers),
    filled greedily in a seeded order, skipping articles that would overshoot."""
    arts = np.sort(triples.article_id.unique())
    order = np.random.default_rng(seed).permutation(arts)
    sizes = triples.groupby("article_id").size()
    chosen, total = [], 0
    for a in order:
        if total + sizes[a] <= n_triples:
            chosen.append(a)
            total += sizes[a]
        if total == n_triples:
            break
    return triples[triples.article_id.isin(chosen)].reset_index(drop=True)
