"""Keyphrase cue: k phrases from a reader's history, ranked by similarity to the article.

We hand KeyBERT the history titles as the "document" (so candidate phrases come only from what
the reader clicked) but pass the ARTICLE's embedding as the document embedding, so candidates
are ranked by how close they are to the article rather than to the history as a whole.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=2)
def _models(model_name: str):
    from keybert import KeyBERT
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(model_name, device="cpu")
    return st, KeyBERT(model=st)


def extract_keyphrases(history_titles: list[str], article: str, kcfg: dict, k: int) -> list[str]:
    st, kb = _models(kcfg["model"])
    history_doc = "\n".join(history_titles)
    article_emb = st.encode([article])
    pairs = kb.extract_keywords(
        history_doc,
        doc_embeddings=article_emb,
        keyphrase_ngram_range=tuple(kcfg["ngram_range"]),
        stop_words=kcfg["stop_words"],
        use_mmr=kcfg["use_mmr"],
        diversity=kcfg["diversity"],
        top_n=k,
    )
    return [phrase for phrase, _ in pairs]
