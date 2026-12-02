"""Build the passage index that core/retrieve.py searches.

Run from the repo root (Ollama must be running with nomic-embed-text):

    python tools/build_index.py              # build or rebuild data/index
    python tools/build_index.py --dry-run    # only check the passage files, no Ollama needed

What it does:
1. Reads data/chunks/<doc_id>.jsonl for every document in documents.yaml and
   checks every passage with the shared format (core/schema.py).
2. Embeds each passage with nomic-embed-text in Ollama. The embedded text is
   "search_document: <section_path>: <text>"; questions are embedded by
   core/retrieve.py with "search_query: ", as nomic-embed-text expects.
3. Writes a ChromaDB collection "passages" (cosine distance) in data/index.
   The id of each entry is the passage's chunk_id, and its metadata keeps the
   source: doc_id, doc_title, version, section, section_path, pages, content_type
   (and subsection, operators, train_class when the passage has them).

Every run rebuilds the whole collection from the JSONL files, so running it twice
gives the same index, never duplicates, and passages removed from the files
disappear from the index.

Replacing the old index: the new collection is built next to the old one, as
"passages-building". If a file is missing or invalid, Ollama fails, or the new
collection is incomplete, the script stops and the existing index is left as it
was. Only then is the old "passages" deleted and the new one renamed to
"passages". These two steps are not atomic: if the script is killed between them
(a fraction of a second), there is no "passages" collection and retrieve() says
the index is missing. Recovery: run this script again; it removes the leftover
"passages-building" and rebuilds. Do not search while the index is being rebuilt.

ChromaDB keeps a deleted collection's vector folder on disk, so after the swap
the script removes those folders. It only removes a folder that existed before
the run, is not a symbolic link, is not used by any collection according to
ChromaDB's own database, and holds only ChromaDB's vector files.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
import sys
import uuid
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.retrieve import COLLECTION, EMBED_MODEL, INDEX_DIR  # noqa: E402
from core.schema import CHUNKS_DIR, Passage, load_documents  # noqa: E402

DOCUMENT_PREFIX = "search_document: "  # nomic-embed-text: passages use this prefix
STAGING = f"{COLLECTION}-building"     # new collection is built here, then renamed
EMBED_BATCH = 32


class IndexBuildError(RuntimeError):
    pass


# ---------- passages ----------

def load_passages(chunks_dir: Path = CHUNKS_DIR) -> list[Passage]:
    """Read and check the JSONL file of every registered document.

    Raises IndexBuildError, naming file and line, when a file is missing or
    empty, a line is not a valid passage, or a chunk_id appears twice.
    """
    chunks_dir = Path(chunks_dir)
    passages: list[Passage] = []
    errors: list[str] = []
    seen: dict[str, str] = {}

    for doc_id in sorted(load_documents()):
        path = chunks_dir / f"{doc_id}.jsonl"
        if not path.is_file():
            errors.append(f"{path.name}: file missing (run python -m parsers.{doc_id})")
            continue
        count = 0
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                where = f"{path.name} line {line_no}"
                try:
                    p = Passage(**json.loads(line))
                except (json.JSONDecodeError, TypeError) as e:
                    errors.append(f"{where}: not a valid passage ({e})")
                    continue
                problems = p.problems()
                if p.doc_id != doc_id:
                    problems.append(f"doc_id '{p.doc_id}' does not match the file name")
                if p.chunk_id in seen:
                    problems.append(f"duplicate chunk_id, also in {seen[p.chunk_id]}")
                if problems:
                    errors.append(f"{where} ({p.chunk_id}): " + "; ".join(problems))
                    continue
                seen[p.chunk_id] = where
                passages.append(p)
                count += 1
        if count == 0 and not any(e.startswith(path.name) for e in errors):
            errors.append(f"{path.name}: no passages (run python -m parsers.{doc_id})")

    if errors:
        raise IndexBuildError("Cannot build the index, fix these first:\n  " + "\n  ".join(errors))
    if not passages:
        raise IndexBuildError(f"No passages found in {chunks_dir}")
    return passages


def index_document(p: Passage) -> str:
    """The text stored and embedded for a passage: section path first, then the text.

    core/retrieve.py removes the "section_path: " prefix again when it returns results.
    """
    return f"{p.section_path}: {p.text}"


def index_metadata(p: Passage) -> dict:
    """Metadata that traces an index entry back to its source passage.

    ChromaDB accepts only str/int/float/bool values, so optional fields are left
    out when empty and the operators list is stored as "a, b".
    """
    meta = {k: v for k, v in p.to_dict().items() if k not in ("chunk_id", "text")}
    if "operators" in meta:
        meta["operators"] = ", ".join(meta["operators"])
    return meta


# ---------- embeddings ----------

def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed passage texts with nomic-embed-text in Ollama (adds the document prefix)."""
    import ollama

    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = [DOCUMENT_PREFIX + t for t in texts[start:start + EMBED_BATCH]]
        try:
            response = ollama.embed(model=EMBED_MODEL, input=batch)
        except Exception as e:  # connection refused, model not pulled, ...
            raise IndexBuildError(
                f"Ollama could not embed the passages with {EMBED_MODEL}: {e}\n"
                f"Is Ollama running, and has the model been downloaded? "
                f"Run: ollama pull {EMBED_MODEL}") from e
        vectors.extend(list(v) for v in response["embeddings"])
        print(f"  embedded {len(vectors)}/{len(texts)}", flush=True)
    return vectors


def check_vectors(vectors: list[list[float]], expected: int) -> int:
    """All vectors present, same length, finite numbers. Returns the dimension."""
    if len(vectors) != expected:
        raise IndexBuildError(f"Expected {expected} embeddings, got {len(vectors)}")
    dims = {len(v) for v in vectors}
    if len(dims) != 1 or 0 in dims:
        raise IndexBuildError(f"Embeddings have different or empty dimensions: {sorted(dims)}")
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for v in vectors for x in v):
        raise IndexBuildError("Embeddings contain values that are not finite numbers")
    return dims.pop()


# ---------- index ----------

HNSW_FILES = {"header.bin", "data_level0.bin", "length.bin", "link_lists.bin",
              "index_metadata.pickle"}  # what ChromaDB writes in a vector folder


def segment_folders(index_dir: Path) -> set[str]:
    """Folders ChromaDB creates for vector data: one per collection, named by a UUID.

    Symbolic links are never included, even when their name is a UUID.
    """
    names = set()
    for child in Path(index_dir).iterdir():
        if child.is_dir() and not child.is_symlink():
            try:
                uuid.UUID(child.name)
            except ValueError:
                continue
            names.add(child.name)
    return names


def segments_in_use(index_dir: Path) -> set[str] | None:
    """Segment ids ChromaDB records for all its collections (each vector folder is
    named after one). None if its database cannot be read, e.g. a changed format."""
    db = Path(index_dir) / "chroma.sqlite3"
    try:
        con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
        try:
            return {row[0] for row in con.execute("SELECT id FROM segments")}
        finally:
            con.close()
    except (sqlite3.Error, OSError):
        return None


def remove_unused_folders(index_dir: Path, candidates: set[str]) -> int:
    """Remove vector folders of deleted collections. Returns how many were removed.

    A folder is removed only if it is one of the candidates (folders that existed
    before this run), ChromaDB's database does not list it as used by any
    collection, and it contains nothing but ChromaDB's vector files. If the
    database cannot be read, nothing is removed.
    """
    in_use = segments_in_use(index_dir)
    if in_use is None:
        print("  note: could not read ChromaDB's segment list; old folders were not removed")
        return 0
    removed = 0
    for name in sorted(candidates - in_use):
        folder = Path(index_dir) / name
        if folder.is_symlink() or not folder.is_dir():
            continue
        contents = list(folder.iterdir())
        if any(not f.is_file() or f.is_symlink() or f.name not in HNSW_FILES for f in contents):
            print(f"  note: kept folder {name}: it holds files that are not ChromaDB's")
            continue
        try:
            shutil.rmtree(folder)
            removed += 1
        except OSError as e:
            print(f"  note: could not remove old index folder {name}: {e}")
    return removed


def build_index(chunks_dir: Path = CHUNKS_DIR, index_dir: Path = INDEX_DIR, *,
                embed: Callable[[list[str]], list[list[float]]] = embed_documents) -> dict:
    """Rebuild the passage collection from the JSONL files. Returns a summary.

    embed can be replaced in tests.
    """
    passages = load_passages(chunks_dir)
    documents = [index_document(p) for p in passages]
    print(f"Embedding {len(passages)} passages with {EMBED_MODEL} ...", flush=True)
    vectors = embed(documents)
    dim = check_vectors(vectors, len(passages))

    import chromadb

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    old_folders = segment_folders(index_dir)  # before the new collection exists
    client = chromadb.PersistentClient(path=str(index_dir))
    names = {c.name for c in client.list_collections()}
    if STAGING in names:  # left over from an interrupted run
        client.delete_collection(STAGING)

    staging = client.create_collection(STAGING, metadata={
        "hnsw:space": "cosine",
        "embed_model": EMBED_MODEL,
        "embed_dim": dim,
        "document_prefix": DOCUMENT_PREFIX,
    })
    batch = max(1, min(client.get_max_batch_size(), 1000))
    for start in range(0, len(passages), batch):
        end = start + batch
        staging.add(
            ids=[p.chunk_id for p in passages[start:end]],
            embeddings=vectors[start:end],
            documents=documents[start:end],
            metadatas=[index_metadata(p) for p in passages[start:end]],
        )
    if staging.count() != len(passages):
        client.delete_collection(STAGING)
        raise IndexBuildError(
            f"Index has {staging.count()} entries, expected {len(passages)}; existing index kept")

    # The new collection is complete: replace the old one.
    replaced = COLLECTION in names
    if replaced:
        client.delete_collection(COLLECTION)
    staging.modify(name=COLLECTION)

    # ChromaDB leaves deleted collections' vector folders on disk: remove those.
    removed = remove_unused_folders(index_dir, old_folders)

    per_doc: dict[str, int] = {}
    for p in passages:
        per_doc[p.doc_id] = per_doc.get(p.doc_id, 0) + 1
    return {"passages": len(passages), "per_doc": per_doc, "dim": dim,
            "model": EMBED_MODEL, "path": index_dir, "collection": COLLECTION,
            "replaced": replaced, "removed_folders": removed}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the passage index in data/index.")
    ap.add_argument("--dry-run", action="store_true",
                    help="only read and check the passage files; no Ollama, no index written")
    args = ap.parse_args()

    try:
        if args.dry_run:
            passages = load_passages()
            per_doc: dict[str, int] = {}
            for p in passages:
                per_doc[p.doc_id] = per_doc.get(p.doc_id, 0) + 1
            print(f"OK: {len(passages)} valid passages "
                  f"({', '.join(f'{d} {n}' for d, n in sorted(per_doc.items()))}). "
                  f"Nothing written (dry run).")
            return
        s = build_index()
    except IndexBuildError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    counts = ", ".join(f"{d} {n}" for d, n in sorted(s["per_doc"].items()))
    try:
        location = s["path"].relative_to(ROOT)
    except ValueError:
        location = s["path"]
    print(f"{'Rebuilt' if s['replaced'] else 'Built'} index: {s['passages']} passages ({counts})")
    print(f"  location:   {location} (collection '{s['collection']}', cosine)")
    print(f"  embeddings: {s['model']}, {s['dim']} dimensions")
    if s["removed_folders"]:
        print(f"  removed {s['removed_folders']} folder(s) of the replaced index")
    print('Check it: python -m core.retrieve "What happens if my train is cancelled?"')


if __name__ == "__main__":
    main()
