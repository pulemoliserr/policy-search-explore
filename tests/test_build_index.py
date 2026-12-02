"""Tests for tools/build_index.py.

Small synthetic passage files and fake embeddings (no Ollama needed); the index
itself is a real ChromaDB index written to a temporary folder, and the last tests
search it with core.retrieve.retrieve().
"""
import json
import sqlite3
import sys

import pytest

chromadb = pytest.importorskip("chromadb")

from core import retrieve as r  # noqa: E402
from core.schema import CHUNKS_DIR, make_passage, save_jsonl  # noqa: E402
from tools import build_index as b  # noqa: E402

KEYWORDS = ("refund", "scooter", "ramp", "ticket")


def keyword_vector(text: str) -> list[float]:
    """A tiny deterministic 'embedding': one dimension per keyword, plus a constant."""
    text = text.lower()
    return [1.0 if k in text else 0.0 for k in KEYWORDS] + [0.1]


def fake_embed(texts):
    return [keyword_vector(t) for t in texts]


def passages_for(doc_id, texts, **extra):
    return [make_passage(doc_id, i, section=f"Section {i}", section_path=f"Part A > Section {i}",
                         page_start=i, text=t, **extra) for i, t in enumerate(texts, 1)]


@pytest.fixture
def chunks(tmp_path):
    """One small JSONL file per registered document."""
    folder = tmp_path / "chunks"
    save_jsonl(passages_for("nrct", ["If your train is cancelled you can get a refund.",
                                     "You must buy a ticket before you travel."],
                            subsection="30.1"), folder / "nrct.jsonl")
    save_jsonl(passages_for("atp", ["Staff will help you board."]), folder / "atp.jsonl")
    save_jsonl(passages_for("mra", ["Mobility scooters up to 700 mm wide can be carried."]),
               folder / "mra.jsonl")
    save_jsonl(passages_for("fleet", ["Class 700 has a boarding ramp."],
                            operators=["thameslink", "great_northern"], train_class="700"),
               folder / "fleet.jsonl")
    return folder


def open_index(path):
    return chromadb.PersistentClient(path=str(path)).get_collection(b.COLLECTION)


def vector_folders_by_collection(path):
    """{collection name: id of its vector segment}, read from ChromaDB's own database."""
    con = sqlite3.connect(str(path / "chroma.sqlite3"))
    try:
        rows = con.execute("SELECT c.name, s.id FROM segments s JOIN collections c "
                           "ON s.collection = c.id WHERE s.scope = 'VECTOR'").fetchall()
    finally:
        con.close()
    return dict(rows)


def test_builds_index_with_traceable_entries(chunks, tmp_path):
    index = tmp_path / "index"
    summary = b.build_index(chunks, index, embed=fake_embed)
    assert summary["passages"] == 5
    assert summary["per_doc"] == {"nrct": 2, "atp": 1, "mra": 1, "fleet": 1}
    assert summary["dim"] == len(KEYWORDS) + 1

    col = open_index(index)
    assert col.count() == 5
    assert col.metadata["hnsw:space"] == "cosine"
    assert col.metadata["embed_model"] == "nomic-embed-text"
    assert col.metadata["embed_dim"] == len(KEYWORDS) + 1

    # Every entry's id and metadata lead back to the passage in the JSONL file.
    got = col.get(include=["documents", "metadatas"])
    entries = dict(zip(got["ids"], zip(got["documents"], got["metadatas"])))
    for path in chunks.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            src = json.loads(line)
            document, meta = entries[src["chunk_id"]]
            assert document == f"{src['section_path']}: {src['text']}"
            for field in ("doc_id", "doc_title", "version_id", "version_date", "section",
                          "section_path", "page_start", "page_end", "content_type"):
                assert meta[field] == src[field]
    assert entries["nrct-001"][1]["subsection"] == "30.1"
    assert entries["fleet-001"][1]["operators"] == "thameslink, great_northern"
    assert entries["fleet-001"][1]["train_class"] == "700"
    assert "subsection" not in entries["atp-001"][1]  # optional fields left out when empty


def test_running_twice_gives_the_same_index(chunks, tmp_path):
    index = tmp_path / "index"
    b.build_index(chunks, index, embed=fake_embed)
    first = open_index(index).get()["ids"]
    summary = b.build_index(chunks, index, embed=fake_embed)
    col = open_index(index)
    assert summary["replaced"] is True
    assert col.count() == 5
    assert sorted(col.get()["ids"]) == sorted(first)
    names = [c.name for c in chromadb.PersistentClient(path=str(index)).list_collections()]
    assert names == [b.COLLECTION]  # no staging collection left behind


def test_rebuilds_do_not_leave_old_index_folders(chunks, tmp_path):
    """ChromaDB keeps a deleted collection's folder; build_index removes it after the swap."""
    index = tmp_path / "index"
    for _ in range(3):
        b.build_index(chunks, index, embed=fake_embed)
    assert len(b.segment_folders(index)) == 1
    assert (index / "chroma.sqlite3").is_file()
    col = open_index(index)
    assert col.count() == 5
    assert col.query(query_embeddings=[keyword_vector("refund")], n_results=1)["ids"] == [["nrct-001"]]


def test_cleanup_never_removes_the_active_collections_folder(chunks, tmp_path):
    index = tmp_path / "index"
    for _ in range(2):
        b.build_index(chunks, index, embed=fake_embed)
        in_use = b.segments_in_use(index)
        folders = b.segment_folders(index)
        assert folders and folders <= in_use  # every folder left is one ChromaDB uses
        assert open_index(index).count() == 5


def test_cleanup_keeps_unrelated_data(chunks, tmp_path):
    index = tmp_path / "index"
    b.build_index(chunks, index, embed=fake_embed)

    # A folder named like a UUID that is not ChromaDB's ...
    stranger = index / "11111111-2222-3333-4444-555555555555"
    stranger.mkdir()
    (stranger / "notes.txt").write_text("keep me", encoding="utf-8")
    # ... a symbolic link named like a UUID, pointing outside the index ...
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "header.bin").write_bytes(b"x")
    link = index / "66666666-7777-8888-9999-000000000000"
    link.symlink_to(outside, target_is_directory=True)
    # ... and a second collection with its own data.
    other = chromadb.PersistentClient(path=str(index)).create_collection("other-notes")
    other.add(ids=["n1"], embeddings=[[1.0, 0.0, 0.0, 0.0, 0.0]], documents=["note"])
    before = vector_folders_by_collection(index)
    assert (index / before["other-notes"]).is_dir()  # the other collection has a folder to protect

    b.build_index(chunks, index, embed=fake_embed)

    after = vector_folders_by_collection(index)
    assert (index / before["other-notes"]).is_dir()            # other collection's folder kept
    assert after["other-notes"] == before["other-notes"]
    assert not (index / before[b.COLLECTION]).exists()          # replaced passages folder removed
    assert (index / after[b.COLLECTION]).is_dir()               # active passages folder present
    assert (stranger / "notes.txt").read_text(encoding="utf-8") == "keep me"
    assert link.is_symlink() and (outside / "header.bin").is_file()
    client = chromadb.PersistentClient(path=str(index))
    assert client.get_collection("other-notes").get()["ids"] == ["n1"]
    assert client.get_collection(b.COLLECTION).count() == 5


def test_cleanup_skipped_when_chromadb_database_cannot_be_read(chunks, tmp_path, monkeypatch):
    index = tmp_path / "index"
    b.build_index(chunks, index, embed=fake_embed)
    monkeypatch.setattr(b, "segments_in_use", lambda index_dir: None)
    summary = b.build_index(chunks, index, embed=fake_embed)
    assert summary["removed_folders"] == 0
    assert len(b.segment_folders(index)) == 2  # old folder kept rather than guessing
    assert open_index(index).count() == 5


def test_interrupted_swap_is_reported_and_fixed_by_rerunning(chunks, tmp_path):
    """Simulate a run killed after deleting 'passages' and before renaming the new collection."""
    index = tmp_path / "index"
    b.build_index(chunks, index, embed=fake_embed)
    client = chromadb.PersistentClient(path=str(index))
    client.get_collection(b.COLLECTION).modify(name=b.STAGING)

    r.get_collection.cache_clear()
    with pytest.raises(r.IndexNotFoundError, match="build_index"):
        r.get_collection(index)

    b.build_index(chunks, index, embed=fake_embed)  # recovery: run it again
    names = [c.name for c in chromadb.PersistentClient(path=str(index)).list_collections()]
    assert names == [b.COLLECTION]
    assert open_index(index).count() == 5


def test_rebuild_drops_passages_removed_from_the_files(chunks, tmp_path):
    index = tmp_path / "index"
    b.build_index(chunks, index, embed=fake_embed)
    save_jsonl(passages_for("nrct", ["Only one passage now."]), chunks / "nrct.jsonl")
    b.build_index(chunks, index, embed=fake_embed)
    ids = open_index(index).get()["ids"]
    assert "nrct-002" not in ids and len(ids) == 4


@pytest.mark.parametrize("break_input, message", [
    (lambda d: (d / "atp.jsonl").unlink(), "atp.jsonl: file missing"),
    (lambda d: (d / "atp.jsonl").write_text("", encoding="utf-8"), "atp.jsonl: no passages"),
    (lambda d: (d / "atp.jsonl").write_text("{not json\n", encoding="utf-8"), "atp.jsonl line 1"),
    (lambda d: (d / "atp.jsonl").write_text(
        (d / "nrct.jsonl").read_text(encoding="utf-8"), encoding="utf-8"), "does not match the file name"),
])
def test_invalid_input_is_refused_and_existing_index_kept(chunks, tmp_path, break_input, message):
    index = tmp_path / "index"
    b.build_index(chunks, index, embed=fake_embed)
    break_input(chunks)
    with pytest.raises(b.IndexBuildError, match=message):
        b.build_index(chunks, index, embed=fake_embed)
    assert open_index(index).count() == 5


def test_invalid_passage_fields_are_reported(chunks):
    row = json.loads((chunks / "mra.jsonl").read_text(encoding="utf-8"))
    row["page_end"] = 0
    (chunks / "mra.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(b.IndexBuildError, match=r"mra.jsonl line 1 \(mra-001\): page_end"):
        b.load_passages(chunks)


def test_duplicate_chunk_ids_are_refused(chunks):
    line = (chunks / "mra.jsonl").read_text(encoding="utf-8")
    (chunks / "mra.jsonl").write_text(line + line, encoding="utf-8")
    with pytest.raises(b.IndexBuildError, match="duplicate chunk_id"):
        b.load_passages(chunks)


def test_empty_input_folder_is_refused(tmp_path):
    with pytest.raises(b.IndexBuildError, match="file missing"):
        b.build_index(tmp_path / "empty", tmp_path / "index", embed=fake_embed)
    assert not (tmp_path / "index").exists()  # nothing written


def test_embedding_failure_keeps_existing_index(chunks, tmp_path):
    index = tmp_path / "index"
    b.build_index(chunks, index, embed=fake_embed)

    def broken(texts):
        raise b.IndexBuildError("Ollama is not running")

    with pytest.raises(b.IndexBuildError, match="Ollama"):
        b.build_index(chunks, index, embed=broken)
    with pytest.raises(b.IndexBuildError, match="dimensions"):
        b.build_index(chunks, index, embed=lambda texts: [[1.0]] + [[1.0, 0.0]] * (len(texts) - 1))
    assert open_index(index).count() == 5


def test_document_prefix_and_model(monkeypatch):
    seen = []

    class FakeOllama:
        @staticmethod
        def embed(model, input):
            seen.append((model, input))
            return {"embeddings": [[0.1, 0.2] for _ in input]}

    monkeypatch.setitem(sys.modules, "ollama", FakeOllama)
    assert b.embed_documents(["Part F > Condition 30: text"]) == [[0.1, 0.2]]
    assert seen == [("nomic-embed-text", ["search_document: Part F > Condition 30: text"])]
    assert b.EMBED_MODEL == r.EMBED_MODEL  # same model for passages and questions


def test_ollama_not_running_gives_clear_error(monkeypatch):
    class DownOllama:
        @staticmethod
        def embed(model, input):
            raise ConnectionError("Failed to connect to Ollama")

    monkeypatch.setitem(sys.modules, "ollama", DownOllama)
    with pytest.raises(b.IndexBuildError, match="ollama pull nomic-embed-text"):
        b.embed_documents(["text"])


def test_retrieve_finds_passages_in_the_built_index(chunks, tmp_path):
    """End to end: build with build_index(), search with core.retrieve.retrieve()."""
    index = tmp_path / "index"
    b.build_index(chunks, index, embed=fake_embed)
    r.get_collection.cache_clear()
    col = r.get_collection(index)

    results = r.retrieve("Can I get a refund?", k=3, collection=col,
                         embed=lambda q: keyword_vector(q))
    top = results[0]
    assert top["chunk_id"] == "nrct-001"
    assert top["doc_title"] == "National Rail Conditions of Travel"
    assert top["section"] == "Section 1" and top["page_start"] == 1
    assert top["text"] == "If your train is cancelled you can get a refund."  # prefix removed
    assert top["score"] > results[1]["score"]

    only_mra = r.retrieve("scooter", k=5, where={"doc_id": "mra"}, collection=col,
                          embed=lambda q: keyword_vector(q))
    assert [x["chunk_id"] for x in only_mra] == ["mra-001"]


def test_real_passage_files_are_valid():
    """The committed data/chunks files load without errors (no Ollama, no index)."""
    passages = b.load_passages(CHUNKS_DIR)
    assert {p.doc_id for p in passages} == {"nrct", "atp", "mra", "fleet"}
    assert len({p.chunk_id for p in passages}) == len(passages)
