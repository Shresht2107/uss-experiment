import pytest

from uss.prompts import build_prompt, render, sample_history, shuffled, truncate_body

TITLES = ["Old title", "Middle title", "New title"]
BODY = "The body of the article."
Y = "My headline"


def test_none_template(cfg):
    prefix, target = build_prompt("none", TITLES, BODY, Y, cfg["prompt"])
    assert prefix + target == (
        "Article: The body of the article.\n"
        "Headline written for this reader: My headline"
    )
    assert target == Y


@pytest.mark.parametrize("condition", ["raw", "shuffled"])
def test_history_template(cfg, condition):
    prefix, target = build_prompt(condition, TITLES, BODY, Y, cfg["prompt"])
    assert prefix + target == (
        "Headlines this reader clicked recently:\n"
        "- Old title\n"
        "- Middle title\n"
        "- New title\n"
        "Article: The body of the article.\n"
        "Headline written for this reader: My headline"
    )


def test_keyphrase_template(cfg):
    prefix, _ = build_prompt("keyphrase", ["fed rates", "stock market"], BODY, Y, cfg["prompt"])
    assert prefix == (
        "Headlines this reader clicked recently:\n"
        "- fed rates\n"
        "- stock market\n"
        "Article: The body of the article.\n"
        "Headline written for this reader: "
    )


def test_hinglish_is_stub(cfg):
    with pytest.raises(NotImplementedError):
        build_prompt("hinglish", TITLES, BODY, Y, cfg["prompt"])


def test_sample_history_and_shuffle():
    history = [(f"N{i}", f"t{i}") for i in range(30)]
    picked = sample_history(history, 20, seed=13, reader_id="U1")
    titles = [t for _, t in history]
    assert len(picked) == 20 and len(set(picked)) == 20
    assert picked == [t for t in titles if t in picked]                  # file order kept
    assert picked != titles[10:]                                         # not just "the last 20"
    assert picked == sample_history(history, 20, seed=13, reader_id="U1")    # deterministic
    assert picked != sample_history(history, 20, seed=13, reader_id="U2")    # differs per reader
    assert sample_history(history, 50, 13, "U1") == titles                   # short history: all
    # Removing one sampled item changes at most one title of the sample.
    gone = history.index(next(h for h in history if h[1] == picked[0]))
    again = sample_history(history[:gone] + history[gone + 1:], 20, 13, "U1")
    assert len(set(picked) & set(again)) == 19
    sh = shuffled(picked, seed=13, reader_id="U1")
    assert sorted(sh) == sorted(picked) and sh != picked
    assert sh == shuffled(picked, seed=13, reader_id="U1")


def test_history_after_article(cfg):
    pcfg = dict(cfg["prompt"], history_position="after")
    assert render("raw", ["A", "B"], "Body.", pcfg) == (
        "Article: Body.\nHeadlines this reader clicked recently:\n- A\n- B\n"
        "Headline written for this reader: ")


def test_truncation_only_cuts_body(cfg, tiny_scorer):
    tok = tiny_scorer.tokenizer
    body = " ".join(f"word{i}" for i in range(2000))
    pcfg = dict(cfg["prompt"], max_article_tokens=400, max_total_tokens=300)
    prefix, target = build_prompt("raw", TITLES, body, Y, pcfg, tokenizer=tok)
    assert target == Y
    assert prefix.startswith("Headlines this reader clicked recently:\n- Old title\n- Middle title\n- New title\nArticle: word0 word1")
    assert prefix.endswith("\nHeadline written for this reader: ")
    assert len(tok(prefix + target)["input_ids"]) <= 300
    cut = truncate_body(body, tok, 400)
    assert body.startswith(cut) and len(tok(cut)["input_ids"]) == 400
