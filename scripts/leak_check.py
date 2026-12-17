"""Positive controls on the dev split: can each method find reader signal when we plant it?

    uv run python scripts/leak_check.py [--mode embedding|lm|both] [--model ID] [--dtype D] [--batch-size N]

We plant each reader's OTHER gold headlines (headlines they wrote for other articles) into their
profile, for the true reader and every competing reader alike. If a method cannot match readers even
then, a null result in the real experiment says little.

Never planted, for a target (reader u, article d, headline y):
  * y itself, and every headline written for article d, by u or anyone else. The pool for article d
    is built from articles != d only. The code asserts this for every planted headline and counts any
    planted headline whose TEXT equals y (it would have to come from another article).
  * headlines for test-split articles. The pool comes from triples_all minus the test split, so the
    dev check never reads test data.

embedding: the MiniLM profile is the mean of history titles (article d removed) plus ALL the reader's
    pool headlines (articles != d).
lm: an LM scorer (default Qwen3-0.6B-Base; --model for another, --dtype / --batch-size to override the
    config) on the raw prompt (20 sampled titles), with up to 5 pool headlines (seeded pick, articles != d)
    appended to each reader's list.
Writes results/leak_check_<timestamp>/: leak_check.json and per-target CSVs.
"""

import argparse

import numpy as np
import pandas as pd

from uss.metrics import matches_above_chance_p, summarize, triple_table
from uss.utils import PROJECT_ROOT, RunLog, load_config, stable_seed

LM_MODEL = "Qwen/Qwen3-0.6B-Base"
LM_PLANTED = 5


def gold_pool(proc) -> dict:
    """reader -> [(article_id, headline)] over all kept triples except test-split articles."""
    allt = pd.read_parquet(proc / "triples_all.parquet")
    test_arts = set(pd.read_parquet(proc / "split_test.parquet").article_id)
    allt = allt[~allt.article_id.isin(test_arts)]
    return {u: list(zip(g.article_id, g.gold)) for u, g in allt.groupby("reader_id")}


def planted(pool, reader, article, limit, seed):
    """The reader's pool headlines from articles other than `article`; at most `limit` (seeded)."""
    cands = [(a, y) for a, y in pool.get(reader, []) if a != article]
    if limit is not None:
        cands = sorted(cands, key=lambda ay: stable_seed(seed, "leak", reader, ay[0]))[:limit]
    assert all(a != article for a, _ in cands), "planted a headline from the scored article"
    return [y for _, y in cands]


def text_collisions(dev, pool, limit, seed) -> int:
    """Targets whose own headline text appears among their planted headlines (from another article)."""
    return int(sum(t.gold in planted(pool, t.reader_id, t.article_id, limit, seed) for t in dev.itertuples()))


def embedding_check(dev, pool, cfg):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(cfg["keyphrases"]["model"], device="cpu")
    hist = {r.reader_id: list(zip(r.history_ids, r.history_titles)) for r in dev.itertuples()}
    texts = sorted({t for h in hist.values() for _, t in h} | set(dev.gold)
                   | {y for u in hist for _, y in pool.get(u, [])})
    emb = dict(zip(texts, model.encode(texts, batch_size=256, normalize_embeddings=True)))
    rows, n_planted = [], []
    for art, g in dev.groupby("article_id", sort=True):
        readers = list(dict.fromkeys(g.reader_id))
        prof = {}
        for k in readers:
            extra = planted(pool, k, art, None, 0)
            n_planted.append(len(extra))
            v = np.mean([emb[t] for nid, t in hist[k] if nid != art] + [emb[y] for y in extra], axis=0)
            prof[k] = v / np.linalg.norm(v)
        for t in g.itertuples():
            sims = {k: float(prof[k] @ emb[t.gold]) for k in readers}
            others = [v for k, v in sims.items() if k != t.reader_id]
            rows.append({"article_id": art, "target_reader": t.reader_id, "match": sims[t.reader_id] > max(others),
                         "chance": 1 / len(readers)})
    tab = pd.DataFrame(rows)
    m = int(tab.match.sum())
    return tab, {"n_triples": len(tab), "matches": m, "expected_matches": float(tab.chance.sum()),
                 "matching_accuracy": float(tab.match.mean()), "chance": float(tab.chance.mean()),
                 "p_above_chance": matches_above_chance_p(m, tab.chance.to_numpy()),
                 "planted_per_profile_mean": float(np.mean(n_planted)),
                 "target_text_among_planted": text_collisions(dev, pool, None, 0)}


def lm_check(dev, pool, cfg, model_id=LM_MODEL, dtype=None, batch_size=None):
    from uss.jobs import build_jobs
    from uss.scoring import make_scorer
    seed = cfg["prompt"]["history_seed"]
    entry = next(e for e in cfg["models"]["scorers"] + cfg["models"]["fallback_scorers"] if e["id"] == model_id)
    scorer = make_scorer(model_id, cfg["scoring"], backend="mlx", dtype=dtype,
                         batch_size=batch_size or entry.get("batch_size", 4))
    extra = lambda k, art: planted(pool, k, art, LM_PLANTED, seed)
    pairs, meta = build_jobs(dev, ["raw"], cfg["prompt"], scorer.tokenizer, extra_items_fn=extra)
    meta["s"] = scorer.mean_logprobs(pairs)
    tab = triple_table(meta, "raw")
    out = summarize(tab)
    out.update(model=scorer.describe(), planted_per_reader_max=LM_PLANTED,
               planted_per_list_mean=float(np.mean([len(extra(k, a)) for a, g in dev.groupby("article_id")
                                                    for k in dict.fromkeys(g.reader_id)])),
               target_text_among_planted=text_collisions(dev, pool, LM_PLANTED, seed))
    return meta, tab, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", choices=["embedding", "lm", "both"], default="both")
    ap.add_argument("--model", default=LM_MODEL, help="LM scorer for --mode lm/both")
    ap.add_argument("--dtype", default=None, help="MLX dtype (default: scoring.mlx.dtype)")
    ap.add_argument("--batch-size", type=int, default=None, help="default: the scorer's config entry")
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    dev = pd.read_parquet(proc / "split_dev.parquet")
    pool = gold_pool(proc)
    with RunLog("leak_check", cfg) as run:
        out = {"dev": {"articles": int(dev.article_id.nunique()), "triples": len(dev)},
               "pool": "gold headlines from triples_all minus test-split articles; never article d"}
        if args.mode in ("embedding", "both"):
            tab, out["embedding"] = embedding_check(dev, pool, cfg)
            tab.to_csv(run.dir / "embedding_targets.csv", index=False)
            print("embedding:", out["embedding"])
        if args.mode in ("lm", "both"):
            meta, tab, out["lm"] = lm_check(dev, pool, cfg, args.model, args.dtype, args.batch_size)
            meta.to_csv(run.dir / "lm_scores.csv", index=False)
            tab.to_csv(run.dir / "lm_targets.csv", index=False)
            print("lm:", out["lm"])
        run.save_json("leak_check.json", out)


if __name__ == "__main__":
    main()
