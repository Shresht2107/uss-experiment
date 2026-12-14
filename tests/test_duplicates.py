"""A reader who wrote two headlines for one article: both are targets, their history appears once."""

import pandas as pd

from uss.jobs import build_jobs
from uss.metrics import triple_table


def _triples():
    hist = {"A": ["a1", "a2", "a3"], "B": ["b1", "b2"], "C": ["c1", "c2", "c3"]}
    rows = [("A", "First A headline"), ("B", "B headline"), ("A", "Second A headline"), ("C", "C headline")]
    return pd.DataFrame([{"reader_id": u, "article_id": "X", "gold": y, "body": "Body text.",
                          "history_ids": [f"id_{t}" for t in hist[u]], "history_titles": hist[u]}
                         for u, y in rows])


def test_duplicate_reader_gives_two_targets_and_one_history(cfg):
    pairs, meta = build_jobs(_triples(), ["none", "raw"], cfg["prompt"], tokenizer=None)
    raw = meta[meta.condition == "raw"]
    # 4 targets (every headline row) x 3 unique readers' histories
    assert len(raw) == 12 and raw.groupby("target_id").size().eq(3).all()
    assert sorted(raw.target_id.unique()) == ["A#0", "A#1", "B#0", "C#0"]
    assert (raw.groupby("target_id").history_reader.nunique() == 3).all()      # A's history once
    assert len(meta[meta.condition == "none"]) == 4
    # Both A targets score A's headline, each its own gold.
    golds = {tid: pairs[i][1] for i, tid in zip(raw.index, raw.target_id)}
    assert golds["A#0"] == "First A headline" and golds["A#1"] == "Second A headline"


def test_duplicate_targets_are_matched_against_other_readers(cfg):
    _, meta = build_jobs(_triples(), ["none", "raw"], cfg["prompt"], tokenizer=None)
    # Make A's history best for A#0 only, and B's history best for A#1.
    def s(r):
        if r.condition == "none":
            return -2.0
        if r.target_id == "A#0":
            return -1.0 if r.history_reader == "A" else -1.5
        if r.target_id == "A#1":
            return -1.0 if r.history_reader == "B" else -1.5
        return -1.5
    meta["s"] = meta.apply(s, axis=1)
    tab = triple_table(meta, "raw").set_index("target_id")
    assert len(tab) == 4
    assert (tab.n_readers == 3).all() and (tab.chance == 1 / 3).all()
    assert bool(tab.loc["A#0", "match"]) and not bool(tab.loc["A#1", "match"])
    assert abs(tab.loc["A#0", "history_gain"] - 1.0) < 1e-12
