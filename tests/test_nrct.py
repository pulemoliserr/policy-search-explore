"""Tests for the passage-size rules in parsers/nrct.py (no PDF needed)."""
from parsers.nrct import MAX_WORDS, MIN_WORDS, group_definitions, merge_short


def words(n, tag="w"):
    return " ".join(f"{tag}{i}" for i in range(n))


def test_short_piece_joins_previous():
    out = merge_short([(["29.1"], words(190), [22]), (["29.4"], words(26, "x"), [23])])
    assert len(out) == 1
    assert out[0][0] == ["29.1", "29.4"] and out[0][2] == [22, 23]


def test_short_first_piece_joins_next():
    out = merge_short([([""], words(41, "info"), [24]), (["32.1"], words(187), [24])])
    assert len(out) == 1 and out[0][1].startswith("info0")


def test_no_merge_over_max_words():
    big = MAX_WORDS - 10
    out = merge_short([(["a"], words(big), [1]), (["b"], words(30), [1]), (["c"], words(big), [1])])
    assert len(out) == 3


def test_short_section_on_its_own_stays():
    out = merge_short([([""], words(14), [15])])
    assert len(out) == 1 and len(out[0][1].split()) == 14 < MIN_WORDS


def test_definitions_grouped_in_order_up_to_limit():
    defs = [("A", words(60), [31]), ("B", words(60), [31]), ("C", words(60), [32]), ("D", words(200), [32])]
    groups = group_definitions(defs)
    assert [g[0] for g in groups] == [["A", "B"], ["C"], ["D"]]
    assert groups[0][1].startswith("“A” ") and "“B” " in groups[0][1]
    assert groups[0][2] == [31, 31]
