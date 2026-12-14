import math

import numpy as np

import pandas as pd
import pytest

from uss.metrics import is_match, summarize, triple_table, uss, uss_logsumexp


def test_uss_identical_histories_is_exactly_zero():
    for s in [-2.3456789, -0.1, -11.75]:
        assert uss(s, [s, s, s, s]) == 0.0


def test_uss_matches_scipy_logsumexp():
    s_true, others = -1.2, [-2.0, -1.7, -3.4]
    expected = s_true - math.log(sum(math.exp(o) for o in others) / len(others))
    assert uss(s_true, others) == pytest.approx(expected, abs=1e-12)
    assert uss_logsumexp(s_true, others) == pytest.approx(expected, abs=1e-12)


def test_uss_is_stable_for_very_negative_scores():
    assert math.isfinite(uss(-1000.0, [-1001.0, -1002.0]))


def test_triple_table():
    rows = []
    for tgt in ["a", "b", "c"]:
        for h in ["a", "b", "c"]:
            rows.append(dict(article_id=1, target_reader=tgt, history_reader=h, condition="raw",
                             s=-1.0 if h == tgt else -2.0))
        rows.append(dict(article_id=1, target_reader=tgt, history_reader=None, condition="none", s=-1.5))
    t = triple_table(pd.DataFrame(rows), "raw")
    summ = summarize(t)
    assert summ["matching_accuracy"] == 1.0
    assert summ["chance"] == pytest.approx(1 / 3)
    assert summ["mean_history_gain"] == pytest.approx(0.5)
    assert summ["mean_uss"] == pytest.approx(1.0)
    assert not is_match(-1.0, [-1.0, -2.0])   # ties are not matches


def test_chance_p_value_matches_binomial_when_probabilities_equal():
    """With equal probabilities the Poisson-binomial is a plain binomial."""
    from scipy.stats import binom
    from uss.metrics import matches_above_chance_p
    for k in (0, 3, 7, 12):
        assert abs(matches_above_chance_p(k, [0.2] * 30) - binom.sf(k - 1, 30, 0.2)) < 1e-12


def test_chance_p_value_brute_force():
    """Mixed probabilities: compare with enumerating all 2^n outcomes."""
    import itertools
    from uss.metrics import matches_above_chance_p
    ps = [0.5, 0.25, 0.2, 1 / 3, 0.1]
    for k in range(len(ps) + 1):
        brute = sum(np.prod([p if x else 1 - p for p, x in zip(ps, xs)])
                    for xs in itertools.product([0, 1], repeat=len(ps)) if sum(xs) >= k)
        assert abs(matches_above_chance_p(k, ps) - brute) < 1e-12
