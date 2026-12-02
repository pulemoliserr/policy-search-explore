"""Checks that the retrieval metrics are computed correctly, on made-up results."""
import pytest

import tools.evaluate_retrieval as ev
from tools.evaluate_retrieval import as_passages, score_question, split_list, summarise

Q = {"expected_docs": ["nrct"], "expected_sections": ["Condition 32", "Condition 33"]}


def p(cid, doc, section, path=None, sub=None):
    d = {"chunk_id": cid, "doc_id": doc, "section": section, "section_path": path or section}
    if sub:
        d["subsection"] = sub
    return d


def test_split_list():
    assert split_list("Condition 32; Condition 33") == ["Condition 32", "Condition 33"]
    assert split_list("atp") == ["atp"]


def test_hit_at_rank_three_gives_one_third():
    top = [p("atp-001", "atp", "A.1"), p("nrct-001", "nrct", "Condition 9"), p("nrct-050", "nrct", "Condition 33")]
    s = score_question(Q, top)
    assert s["doc_hit"] and s["section_hit"]
    assert s["section_rank"] == 3 and abs(s["rr"] - 1 / 3) < 1e-9


def test_right_document_wrong_section():
    s = score_question(Q, [p("nrct-001", "nrct", "Condition 9")])
    assert s["doc_hit"] and not s["section_hit"] and s["rr"] == 0


def test_section_path_and_subsection_count():
    q = {"expected_docs": ["atp"], "expected_sections": ["A.2"]}
    assert score_question(q, [p("atp-020", "atp", "A.2.4", path="Part A > A.2 > A.2.4")])["section_hit"]
    q = {"expected_docs": ["mra"], "expected_sections": ["At unstaffed stations"]}
    assert score_question(q, [p("mra-030", "mra", "Assistance", sub="At unstaffed stations")])["section_hit"]


def test_same_section_name_in_another_document_does_not_count():
    q = {"expected_docs": ["mra"], "expected_sections": ["A.1"]}
    assert not score_question(q, [p("atp-001", "atp", "A.1")])["section_hit"]


def test_summary_and_chunk_id_results():
    rows = [{"doc_hit": True, "section_hit": True, "rr": 1.0}, {"doc_hit": False, "section_hit": False, "rr": 0.0}]
    assert summarise(rows) == {"questions": 2, "doc_hit@5": 0.5, "section_hit@5": 0.5, "mrr@5": 0.5}
    known = {"atp-001": p("atp-001", "atp", "A.1")}
    assert as_passages(["atp-001", {"chunk_id": "atp-001"}], known)[1]["section"] == "A.1"


def test_csv_with_bom_is_read(tmp_path):
    header = "question,expected_doc_ids,expected_section,answerable,notes\n"
    (tmp_path / "x.csv").write_bytes(b"\xef\xbb\xbf" + (header + "Q1?,nrct,Condition 6,yes,\n").encode())
    qs = ev.load_questions(tmp_path)
    assert [q["question"] for q in qs] == ["Q1?"]


def test_csv_without_question_column_fails_loudly(tmp_path):
    (tmp_path / "bad.csv").write_text("vraag,expected_doc_ids\nQ1?,nrct\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.csv"):
        ev.load_questions(tmp_path)
