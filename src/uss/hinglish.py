"""Hinglish condition: the history titles rewritten as romanized Hinglish.

STUB ONLY. TODO (later session):
  - pick a rewriting method (e.g. the instruct generator in configs/default.yaml, or a
    dedicated English->Hinglish model) and validate a sample by hand;
  - cache rewrites to data/processed/ so every scorer sees identical text;
  - check triage's Hinglish/English loss ratio first: a scorer that cannot model romanized
    Hinglish will make this condition look like "less personalization" for the wrong reason.
"""

from __future__ import annotations


def to_hinglish(titles: list[str]) -> list[str]:
    raise NotImplementedError("TODO: Hinglish rewriting is not implemented yet")
