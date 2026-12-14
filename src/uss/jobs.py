"""Turn triples into scoring jobs: for each article, every target headline x every reader history.

Targets are triple rows, so a reader who wrote two headlines for one article (PENS has 45 such
pairs) gives two targets. Competing histories come from the article's UNIQUE readers, so each
reader's history appears once per target. Each target gets a target_id "<reader>#<j>", where j
counts that reader's headlines for the article (0 for the first).
"""

from __future__ import annotations

import pandas as pd

from .data import history_titles_for
from .prompts import build_prompt, sample_history, shuffled


def build_jobs(triples: pd.DataFrame, conditions, pcfg: dict, tokenizer, seed: int | None = None,
               keyphrase_fn=None, extra_items_fn=None) -> tuple[list[tuple[str, str]], pd.DataFrame]:
    """Return (pairs, meta). meta has article_id, target_id, target_reader, history_reader (None for
    `none`), condition, one row per pair. The scored article is removed from every history first,
    then pcfg["n_history"] titles are sampled (seed: pcfg["history_seed"] unless given).

    extra_items_fn(reader, article) -> titles appended to that reader's raw/shuffled list (used only
    by the leak check, scripts/leak_check.py).
    """
    seed = pcfg["history_seed"] if seed is None else seed
    hist = {r.reader_id: list(zip(r.history_ids, r.history_titles)) for r in triples.itertuples()}
    pairs, meta = [], []
    for art, g in triples.groupby("article_id", sort=True):
        body = g.body.iloc[0]
        readers = list(dict.fromkeys(g.reader_id))          # unique, in file order
        seen: dict[str, int] = {}
        for tgt in g.itertuples():
            j = seen[tgt.reader_id] = seen.get(tgt.reader_id, -1) + 1
            tid = f"{tgt.reader_id}#{j}"
            for cond in conditions:
                if cond == "none":
                    pairs.append(build_prompt("none", [], body, tgt.gold, pcfg, tokenizer=tokenizer))
                    meta.append((art, tid, tgt.reader_id, None, "none"))
                    continue
                for k in readers:
                    titles = sample_history([h for h in hist[k] if h[0] != art], pcfg["n_history"], seed, k)
                    if cond == "shuffled":
                        items = shuffled(titles, seed, k)
                    elif cond == "keyphrase":
                        items = keyphrase_fn(k, art, history_titles_for(hist[k], art), body)
                    else:
                        items = titles
                    if extra_items_fn is not None and cond in ("raw", "shuffled"):
                        items = list(items) + list(extra_items_fn(k, art))
                    pairs.append(build_prompt(cond, items, body, tgt.gold, pcfg, tokenizer=tokenizer))
                    meta.append((art, tid, tgt.reader_id, k, cond))
    cols = ["article_id", "target_id", "target_reader", "history_reader", "condition"]
    return pairs, pd.DataFrame(meta, columns=cols)
