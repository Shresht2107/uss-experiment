"""Scoring tests in fp32. Model-level tests run on BOTH backends with a tiny Qwen3 (tiny_any);
tokenizer-level tests use tiny-gpt2 (tiny_scorer)."""

import numpy as np
import torch

from uss.backend_check import batched_vs_single

PAIRS = [
    ("Article: short one.\nHeadline written for this reader: ", "Cats win"),
    ("Headlines this reader clicked recently:\n- A\n- B title here\nArticle: a much longer body " * 3
     + "\nHeadline written for this reader: ", "A longer gold headline about dogs"),
    ("Article: x\nHeadline written for this reader: ", "Y"),
    ("Some medium length prefix with several words in it.\nHeadline written for this reader: ", "Medium headline"),
    ("Article: another body, with punctuation!\nHeadline written for this reader: ", "Stocks fall 3%"),
]


def test_batched_matches_one_at_a_time(tiny_any):
    r = batched_vs_single(tiny_any, PAIRS, batch_size=4)
    assert r["max_abs_diff_sum"] < 1e-3, r


def test_padding_does_not_change_short_sequence(tiny_any):
    """A short pair batched with a much longer one (lots of padding) scores the same as alone."""
    short, long_ = PAIRS[2], PAIRS[1]
    alone = tiny_any.score([short])[0][0]
    tiny_any.batch_size = 2
    together = tiny_any.score([long_, short])[1][0]
    tiny_any.batch_size = 4
    assert abs(alone - together) < 1e-4


def _manual(scorer, prefix, target):
    """log p(target | prefix) recomputed from the FULL model forward, target positions only."""
    ids, n_target = scorer.encode(prefix, target)
    if scorer.backend == "torch":
        with torch.no_grad():
            logp = scorer.model(torch.tensor([ids])).logits[0].float().log_softmax(-1).numpy()
    else:
        import mlx.core as mx
        logits = scorer.model(mx.array([ids]))[0].astype(mx.float32)
        logp = np.array(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
    return sum(logp[i - 1, ids[i]] for i in range(len(ids) - n_target, len(ids))), n_target


def test_score_equals_manual_target_logprob(tiny_any):
    for prefix, target in PAIRS:
        manual, n_target = _manual(tiny_any, prefix, target)
        (s, n), = tiny_any.score([(prefix, target)])
        assert n == n_target
        assert abs(s - manual) < 1e-4


def test_backends_agree_on_tiny_model(tiny_qwen_torch, tiny_mlx):
    a, b = tiny_qwen_torch.score(PAIRS), tiny_mlx.score(PAIRS)
    for (sa, na), (sb, nb) in zip(a, b):
        assert na == nb and abs(sa - sb) < 1e-3


def test_prefix_tokens_never_counted(tiny_scorer):
    tok = tiny_scorer.tokenizer
    target = "Cats win"
    for prefix in ["Article: a\nHeadline written for this reader: ",
                   "Article: a much much longer prefix " * 10 + "\nHeadline written for this reader: "]:
        ids, n_target = tiny_scorer.encode(prefix, target)
        offsets = tok(prefix + target, return_offsets_mapping=True)["offset_mapping"]
        # every counted token ends inside the target; every uncounted token ends in the prefix
        for k, (_, end) in enumerate(offsets):
            assert (end > len(prefix)) == (k >= len(ids) - n_target)
        assert n_target == len(tok(" " + target)["input_ids"])


def test_boundary_straddling_token_is_target(tiny_scorer):
    # GPT-2 merges the space before "Cats" into one token " Cats"; it starts in the prefix but
    # must be counted as target.
    ids, n_target = tiny_scorer.encode("Headline written for this reader: ", "Cats")
    assert n_target == 1
    assert tiny_scorer.tokenizer.decode(ids[-1:]) == " Cats"


def test_oom_backoff(tiny_any, monkeypatch):
    real = tiny_any._score_batch

    def flaky(batch):
        if len(batch) > 2:
            raise RuntimeError("out of memory (simulated)")
        return real(batch)

    monkeypatch.setattr(tiny_any, "_score_batch", flaky)
    tiny_any.batch_size = 4
    out = tiny_any.score(PAIRS)
    assert tiny_any.batch_size == 2 and len(out) == len(PAIRS)
    tiny_any.batch_size = 4
