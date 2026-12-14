"""Prompt construction for each history condition.

A prompt is split into (prefix, target): the target is the gold headline y, and the prefix
is everything before it. Only the target is scored (see scoring.py).

History titles are kept in file order, which is most likely the order the headlines were shown,
not the order they were clicked (PENS test clicks have no timestamps; see README). So the N titles
shown are a seeded random sample of the history, not the "N most recent".
"""

from __future__ import annotations

import random

from .utils import stable_seed

CONDITIONS = ["none", "raw", "shuffled", "keyphrase", "hinglish"]

# What each condition tests. `shuffled` is NOT a control for history content: it shows the same N
# titles as `raw` in another order, so raw vs shuffled measures sensitivity to order only.
CONDITION_LABELS = {
    "none": "no history",
    "raw": "N sampled history titles, in file order",
    "shuffled": "order-sensitivity check: the same N titles as raw, shuffled",
    "keyphrase": "k KeyBERT phrases from the history, ranked by similarity to the article",
    "hinglish": "raw titles in romanized Hinglish (stub)",
}


def sample_history(history: list[tuple[str, str]], n: int, seed: int, reader_id: str) -> list[str]:
    """n titles drawn at random from a reader's history [(news_id, title), ...], returned in file order.

    Each clicked item gets a fixed random rank from (seed, reader, news_id) and we keep the n lowest.
    The draw is the same across runs, and removing one item (the leakage guard removes the article
    being scored) only lets the next-ranked title in: the other n-1 titles stay the same.
    """
    if n <= 0:
        return []
    ranked = sorted(range(len(history)), key=lambda i: stable_seed(seed, reader_id, history[i][0]))
    keep = sorted(ranked[:n])
    return [history[i][1] for i in keep]


def shuffled(titles: list[str], seed: int, reader_id: str) -> list[str]:
    """Same titles in a random order that is fixed per (seed, reader)."""
    out = list(titles)
    random.Random(stable_seed(seed, reader_id)).shuffle(out)
    return out


def truncate_body(body: str, tokenizer, max_tokens: int) -> str:
    """Cut `body` to its first `max_tokens` tokens, keeping the original characters
    (we cut the string at a token offset instead of decoding, so whitespace is untouched)."""
    if max_tokens <= 0:
        return ""
    enc = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    if len(offsets) <= max_tokens:
        return body
    return body[: offsets[max_tokens - 1][1]]


def render(condition: str, items: list[str], body: str, pcfg: dict) -> str:
    """The prefix text for one prompt (already-truncated body).

    pcfg["history_position"] is "before" (default: history block, then article) or "after".
    """
    history = []
    if condition != "none":
        header = pcfg["keyphrase_header"] if condition == "keyphrase" else pcfg["history_header"]
        history = [header] + [pcfg["item_format"].format(item=it) for it in items]
    article = [pcfg["article_format"].format(body=body)]
    after = pcfg.get("history_position", "before") == "after"
    lines = article + history if after else history + article
    return "\n".join(lines) + "\n" + pcfg["target_lead"]


def build_prompt(condition: str, items: list[str], body: str, target: str, pcfg: dict,
                 tokenizer=None) -> tuple[str, str]:
    """Return (prefix, target).

    `items` is what the history block shows: titles for raw/shuffled/hinglish, keyphrases for
    keyphrase, ignored for none. With a tokenizer, the body is cut to max_article_tokens and then
    further, if needed, so that prefix + target fits in max_total_tokens. The history and the
    target are never cut. Without a tokenizer the body is used as given (handy for tests).
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if condition == "hinglish":
        raise NotImplementedError("hinglish condition: see hinglish.py (TODO)")
    if tokenizer is None:
        return render(condition, items, body, pcfg), target

    budget = pcfg["max_article_tokens"]
    while True:
        cut = truncate_body(body, tokenizer, budget)
        prefix = render(condition, items, cut, pcfg)
        n_tokens = len(tokenizer(prefix + target)["input_ids"])
        excess = n_tokens - pcfg["max_total_tokens"]
        if excess <= 0:
            return prefix, target
        if budget == 0:
            raise ValueError(f"prompt has {n_tokens} tokens even with an empty body "
                             f"(max_total_tokens={pcfg['max_total_tokens']})")
        budget = max(0, min(budget, len(tokenizer(cut, add_special_tokens=False)["input_ids"])) - excess)
