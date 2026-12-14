from uss.data import dedupe_keep_last, history_titles_for, normalize_ws


def test_dedupe_keeps_last_occurrence():
    assert dedupe_keep_last(["a", "b", "a", "c"]) == ["b", "a", "c"]


def test_target_article_removed_from_history():
    hist = [("N1", "t1"), ("N2", "t2"), ("N3", "t3")]
    assert history_titles_for(hist, "N2") == ["t1", "t3"]
    assert history_titles_for(hist, "N9") == ["t1", "t2", "t3"]


def test_normalize_ws():
    assert normalize_ws(" a\t b   c \n") == "a b c"
