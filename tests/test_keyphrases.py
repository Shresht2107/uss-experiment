from pathlib import Path

import pandas as pd
import pytest

from uss.keyphrases import extract_keyphrases
from uss.utils import PROJECT_ROOT

DEV = PROJECT_ROOT / "data" / "processed" / "dev_triples.parquet"


@pytest.mark.skipif(not DEV.exists(), reason="dev set not built yet (needs PENS)")
def test_keybert_returns_k_for_dev_history(cfg):
    row = pd.read_parquet(DEV).iloc[0]
    k = cfg["prompt"]["k_keyphrases"]
    phrases = extract_keyphrases(list(row["history_titles"]), row["body"], cfg["keyphrases"], k)
    assert len(phrases) == k and all(isinstance(p, str) and p for p in phrases)


def test_keybert_returns_k_for_toy_history(cfg):
    history = ["NFL playoff picture after week 12", "Fed raises interest rates again",
               "Best pumpkin pie recipes", "Patriots beat Jets in overtime",
               "Stock market falls on rate fears", "New iPhone review"]
    phrases = extract_keyphrases(history, "The Federal Reserve signalled more rate hikes.",
                                 cfg["keyphrases"], 6)
    assert len(phrases) == 6
