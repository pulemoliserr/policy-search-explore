"""Tests for core/retrieve.py with a small in-memory index and fake embeddings.

No Ollama needed: embed() is replaced by a function that returns fixed vectors.
"""
import uuid

import pytest

chromadb = pytest.importorskip("chromadb")

from core import retrieve as r  # noqa: E402

PASSAGES = [
    # id, vector, document as stored in the index, metadata
    ("nrct-070", [1.0, 0.0, 0.0],
     "Part F > Condition 30: If your train is cancelled you can get a refund.",
     {"doc_id": "nrct", "doc_title": "National Rail Conditions of Travel", "section": "Condition 30",
      "section_path": "Part F > Condition 30", "page_start": 22, "page_end": 23, "content_type": "text"}),
    ("mra-033", [0.0, 1.0, 0.0],
     "Scooters up to 700 mm wide and 1200 mm long can be carried.",
     {"doc_id": "mra", "doc_title": "Making Rail Accessible", "section": "Wheelchairs/powerchairs and mobility scooters",
      "section_path": "Wheelchairs/powerchairs and mobility scooters", "page_start": 15, "page_end": 15,
      "content_type": "text"}),
    ("fleet-005", [0.0, 0.0, 1.0],
     "Great Northern Class 717 ... Boarding ramp: Yes.",
     {"doc_id": "fleet", "doc_title": "Fleet Accessibility Information", "section": "Great Northern Class 717",
      "section_path": "Great Northern > Class 717", "page_start": 1, "page_end": 1, "content_type": "table_row"}),
]


@pytest.fixture
def collection():
    client = chromadb.EphemeralClient()
    col = client.create_collection(f"test-{uuid.uuid4().hex[:8]}", metadata={"hnsw:space": "cosine"})
    col.add(ids=[p[0] for p in PASSAGES], embeddings=[p[1] for p in PASSAGES],
            documents=[p[2] for p in PASSAGES], metadatas=[p[3] for p in PASSAGES])
    return col


def fake_embed(vector):
    return lambda question: vector


def test_best_match_first_with_all_fields(collection):
    results = r.retrieve("My train was cancelled", k=3, collection=collection,
                         embed=fake_embed([0.9, 0.1, 0.0]))
    assert [x["chunk_id"] for x in results][:2] == ["nrct-070", "mra-033"]
    top = results[0]
    assert set(top) == {"chunk_id", *r.FIELDS, "text", "score"}
    assert top["section"] == "Condition 30" and top["page_start"] == 22 and top["page_end"] == 23
    assert results[0]["score"] > results[1]["score"]
    assert 0.9 < top["score"] <= 1.0


def test_section_path_prefix_removed_from_text(collection):
    top = r.retrieve("cancelled", k=1, collection=collection, embed=fake_embed([1.0, 0.0, 0.0]))[0]
    assert top["text"] == "If your train is cancelled you can get a refund."


def test_text_kept_when_no_prefix(collection):
    top = r.retrieve("scooter", k=1, collection=collection, embed=fake_embed([0.0, 1.0, 0.0]))[0]
    assert top["text"].startswith("Scooters up to 700 mm")


def test_k_and_document_filter(collection):
    assert len(r.retrieve("q", k=2, collection=collection, embed=fake_embed([1, 1, 1]))) == 2
    only_fleet = r.retrieve("q", k=5, where={"doc_id": "fleet"}, collection=collection,
                            embed=fake_embed([1.0, 0.0, 0.0]))
    assert [x["doc_id"] for x in only_fleet] == ["fleet"]


def test_empty_question_and_bad_k(collection):
    with pytest.raises(ValueError):
        r.retrieve("   ", collection=collection, embed=fake_embed([1, 0, 0]))
    with pytest.raises(ValueError):
        r.retrieve("q", k=0, collection=collection, embed=fake_embed([1, 0, 0]))


def test_query_prefix(monkeypatch):
    seen = {}

    class FakeOllama:
        @staticmethod
        def embed(model, input):
            seen.update(model=model, input=input)
            return {"embeddings": [[0.1, 0.2]]}

    monkeypatch.setitem(__import__("sys").modules, "ollama", FakeOllama)
    assert r.embed_query("Can I get a refund?") == [0.1, 0.2]
    assert seen == {"model": "nomic-embed-text", "input": "search_query: Can I get a refund?"}


def test_missing_index_gives_clear_error(tmp_path):
    r.get_collection.cache_clear()
    with pytest.raises(r.IndexNotFoundError, match="build_index"):
        r.get_collection(tmp_path / "no-index")
    with pytest.raises(r.IndexNotFoundError, match="build_index"):
        r.get_collection(tmp_path)  # folder exists but has no collection
