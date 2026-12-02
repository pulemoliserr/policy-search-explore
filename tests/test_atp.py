"""Tests for the short-passage rule in parsers/atp.py (no PDF needed)."""
from core.schema import make_passage
from parsers.atp import merge_short_text


def P(n, words, section="A.3", kind="text", sub=None, page=10):
    extra = {"subsection": sub} if sub else {}
    return make_passage("atp", n, section=section, section_path=section, page_start=page,
                        text=" ".join(f"w{i}" for i in range(words)), content_type=kind, **extra)


def test_short_text_joins_previous_in_same_section():
    out = merge_short_text([P(1, 231, "A.4"), P(2, 30, "A.4", sub="Rail replacement buses", page=11)])
    assert len(out) == 1
    assert out[0].word_count() == 261 and out[0].subsection is None and out[0].page_end == 11


def test_short_text_joins_next_contact_not_table_row():
    out = merge_short_text([P(1, 20, kind="table_row"), P(2, 46, sub="Senior Railcard"),
                            P(3, 26, kind="contact", sub="Senior Railcard")])
    assert [p.content_type for p in out] == ["table_row", "contact"]
    assert out[1].word_count() == 72 and out[1].subsection == "Senior Railcard"


def test_no_merge_across_sections_or_over_300_words():
    out = merge_short_text([P(1, 280, "A.4"), P(2, 30, "A.4"), P(3, 100, "A.5")])
    assert len(out) == 3


def test_chunk_ids_renumbered():
    out = merge_short_text([P(1, 200), P(2, 10), P(3, 200, "A.4")])
    assert [p.chunk_id for p in out] == ["atp-001", "atp-002"]
