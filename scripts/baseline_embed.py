"""Model-free baseline: match each gold headline to the reader whose history looks most like it.

    uv run python scripts/baseline_embed.py

For each triple (reader u, article d, gold headline y): embed y and every history title with
all-MiniLM-L6-v2 (unit-length vectors). A reader's profile is the mean of their history title
embeddings, with article d removed (same leakage guard as the prompts). The triple is a match if
u's profile has a strictly higher cosine similarity to y than every other reader of d.
Chance and the p-value are computed exactly as for the LM scorers (Poisson-binomial test).

Two profiles: all history titles, and the same N sampled titles the prompts show.
Evaluated on the triage sanity set (48 triples) and the dev split (200 triples) by default;
`--sets test` runs it on the test split (with --config configs/frozen_test_run.yaml).
Writes results/baseline_embed_<timestamp>/.
"""

import argparse

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from uss.data import dev_subset
from uss.metrics import matches_above_chance_p
from uss.prompts import sample_history
from uss.utils import PROJECT_ROOT, RunLog, load_config


def evaluate(triples, model, n_history, seed):
    """Per-triple table: cosine of y to the true reader's profile and to each other reader's."""
    hist = {r.reader_id: list(zip(r.history_ids, r.history_titles)) for r in triples.itertuples()}
    titles = sorted({t for h in hist.values() for _, t in h} | set(triples.gold))
    emb = dict(zip(titles, model.encode(titles, batch_size=256, normalize_embeddings=True)))

    def profile(reader, article):
        h = [x for x in hist[reader] if x[0] != article]          # leakage guard
        if n_history:
            chosen = sample_history(h, n_history, seed, reader)
        else:
            chosen = [t for _, t in h]
        v = np.mean([emb[t] for t in chosen], axis=0)
        return v / np.linalg.norm(v)

    rows = []
    for art, g in triples.groupby("article_id", sort=True):
        readers = list(dict.fromkeys(g.reader_id))      # unique: a reader may have 2 headlines
        prof = {k: profile(k, art) for k in readers}
        for t in g.itertuples():                        # every (reader, headline) row is a target
            sims = {k: float(prof[k] @ emb[t.gold]) for k in readers}
            others = [v for k, v in sims.items() if k != t.reader_id]
            rows.append({"article_id": art, "target_reader": t.reader_id, "n_readers": len(readers),
                         "sim_true": sims[t.reader_id], "sim_best_other": max(others),
                         "match": sims[t.reader_id] > max(others), "chance": 1 / len(readers)})
    return pd.DataFrame(rows)


def summary(tab):
    m = int(tab.match.sum())
    return {"n_triples": len(tab), "articles": int(tab.article_id.nunique()), "matches": m,
            "expected_matches": round(float(tab.chance.sum()), 2),
            "matching_accuracy": round(float(tab.match.mean()), 4), "chance": round(float(tab.chance.mean()), 4),
            "p_above_chance": round(matches_above_chance_p(m, tab.chance.to_numpy()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--sets", nargs="+", default=["sanity_48", "dev_200"],
                    choices=["sanity_48", "dev_200", "test"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sample = pd.read_parquet(proc / "triples_sample.parquet")
    sets = {"sanity_48": lambda: dev_subset(sample, cfg["triage"]["sanity_triples"], cfg["seed"]),
            "dev_200": lambda: pd.read_parquet(proc / "split_dev.parquet"),
            "test": lambda: pd.read_parquet(proc / "split_test.parquet")}
    sets = {k: sets[k]() for k in args.sets}
    model = SentenceTransformer(cfg["keyphrases"]["model"], device="cpu")
    pcfg = cfg["prompt"]

    with RunLog("baseline_embed", cfg) as run:
        out = {}
        for set_name, triples in sets.items():
            for prof_name, n in (("all_titles", 0), (f"sampled_{pcfg['n_history']}", pcfg["n_history"])):
                tab = evaluate(triples, model, n, pcfg["history_seed"])
                tab.to_csv(run.dir / f"{set_name}_{prof_name}.csv", index=False)
                out[f"{set_name}/{prof_name}"] = summary(tab)
                print(set_name, prof_name, out[f"{set_name}/{prof_name}"])
        run.save_json("baseline.json", out)


if __name__ == "__main__":
    main()
