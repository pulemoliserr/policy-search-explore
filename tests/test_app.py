"""Tests for the search screen (app.py), with retrieve() replaced: no Ollama or index needed."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import app  # noqa: E402
from core import retrieve as search_index  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")

RESULTS = [
    {"chunk_id": "fleet-005", "doc_id": "fleet", "doc_title": "Fleet Accessibility Information",
     "section": "Great Northern Class 717", "section_path": "Great Northern > Class 717",
     "page_start": 1, "page_end": 1, "content_type": "table_row",
     "text": "Great Northern Class 717 ... Scooter/mobility aid acceptance: Yes.", "score": 0.81},
    {"chunk_id": "atp-040", "doc_id": "atp", "doc_title": "Accessible Travel Policy",
     "section": "A.5", "section_path": "A > A.5", "page_start": 23, "page_end": 24,
     "content_type": "text", "text": "Scooters must not be driven faster than 3 mph.", "score": 0.74},
]


def run(monkeypatch, question, fake):
    monkeypatch.setattr(search_index, "retrieve", fake)
    at = AppTest.from_file(APP).run()
    if question is not None:
        at.text_input(key="question").input(question).run()
    return at


def test_page_label():
    assert app.page_label({"page_start": 6, "page_end": 6}) == "p. 6"
    assert app.page_label({"page_start": 23, "page_end": 24}) == "pp. 23–24"


def test_source_line_names_section_page_and_type():
    assert app.source_line(RESULTS[0]) == "Section: Great Northern Class 717 · p. 1 · Table row"
    assert app.source_line(RESULTS[1]) == "Section: A.5 · pp. 23–24"


def test_no_search_before_a_question(monkeypatch):
    calls = []
    at = run(monkeypatch, None, lambda q, k=5: calls.append(q) or RESULTS)
    assert calls == [] and not at.exception


def test_question_shows_passages_with_sources(monkeypatch):
    calls = []
    at = run(monkeypatch, "Scooters on a Class 717?", lambda q, k=5: calls.append((q, k)) or RESULTS)
    assert calls == [("Scooters on a Class 717?", 5)]
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "1 · Fleet Accessibility Information" in text and "2 · Accessible Travel Policy" in text
    assert "Section: A.5 · pp. 23–24" in text
    assert not at.exception


def test_example_button_fills_the_question(monkeypatch):
    calls = []
    at = run(monkeypatch, None, lambda q, k=5: calls.append(q) or RESULTS)
    at.button(key="example-1").click().run()
    assert at.text_input(key="question").value == app.EXAMPLES[1]
    assert calls == [app.EXAMPLES[1]]


def test_missing_index_shows_the_fix(monkeypatch):
    def fail(q, k=5):
        raise search_index.IndexNotFoundError("No index")
    at = run(monkeypatch, "Refunds?", fail)
    assert "not been built" in at.error[0].value
    assert "build_index.py" in at.info[0].value
    assert not at.exception


def test_ollama_not_running_shows_the_fix(monkeypatch):
    def fail(q, k=5):
        raise ConnectionError("Failed to connect to Ollama")
    at = run(monkeypatch, "Refunds?", fail)
    assert "Ollama" in at.error[0].value
    assert "ollama serve" in at.info[0].value
