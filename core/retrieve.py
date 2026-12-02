"""Search the passage index: the 5 passages closest to a question, with their sources.

    from core.retrieve import retrieve
    results = retrieve("Can I get a refund on an unused ticket?")

Each result is a dict:
    chunk_id, doc_id, doc_title, section, section_path,
    page_start, page_end, content_type, text, score
best match first. score is the cosine similarity (1 - distance), higher is better.

Needs the index built by tools/build_index.py (ChromaDB in data/index,
collection "passages", cosine space) and Ollama running with nomic-embed-text.

Command line:
    python -m core.retrieve "What happens if my train is cancelled?"
    python -m core.retrieve "Can I take a scooter on the train?" --doc mra -k 3
"""
from __future__ import annotations

import argparse
import textwrap
from functools import lru_cache
from pathlib import Path
from typing import Callable

from core.schema import ROOT

INDEX_DIR = ROOT / "data" / "index"
COLLECTION = "passages"
EMBED_MODEL = "nomic-embed-text"
QUERY_PREFIX = "search_query: "  # nomic-embed-text: questions use this prefix, passages "search_document: "
K = 5

# Metadata copied from the index into every result (text and score are added separately).
FIELDS = ("doc_id", "doc_title", "section", "section_path",
          "page_start", "page_end", "content_type")


class IndexNotFoundError(RuntimeError):
    pass


def embed_query(question: str) -> list[float]:
    """Embed a question with nomic-embed-text in Ollama."""
    import ollama

    response = ollama.embed(model=EMBED_MODEL, input=QUERY_PREFIX + question)
    return list(response["embeddings"][0])


@lru_cache(maxsize=None)
def get_collection(path: Path = INDEX_DIR):
    """Open the passage collection; a clear error if the index has not been built."""
    import chromadb

    if not Path(path).is_dir():
        raise IndexNotFoundError(
            f"No index at {path}. Build it first: python tools/build_index.py")
    client = chromadb.PersistentClient(path=str(path))
    try:
        return client.get_collection(COLLECTION)
    except Exception as e:  # chromadb raises different errors across versions
        raise IndexNotFoundError(
            f"Collection '{COLLECTION}' not found in {path}. "
            f"Build it first: python tools/build_index.py") from e


def _passage_text(document: str, section_path: str | None) -> str:
    """The passage text, without the section path if the index stored 'path: text'."""
    document = document or ""
    if section_path and document.startswith(section_path + ": "):
        return document[len(section_path) + 2:]
    return document


def retrieve(question: str, k: int = K, where: dict | None = None, *,
             collection=None,
             embed: Callable[[str], list[float]] = embed_query) -> list[dict]:
    """Return the k passages closest to the question, best first.

    where: optional ChromaDB metadata filter, e.g. {"doc_id": "nrct"}.
    collection and embed can be replaced in tests.
    """
    if not question or not question.strip():
        raise ValueError("question is empty")
    if k < 1:
        raise ValueError("k must be at least 1")

    col = collection if collection is not None else get_collection()
    res = col.query(
        query_embeddings=[embed(question.strip())],
        n_results=k,
        where=where or None,
        include=["documents", "metadatas", "distances"],
    )

    results = []
    for chunk_id, document, meta, distance in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        meta = meta or {}
        item = {"chunk_id": chunk_id}
        item.update({f: meta.get(f) for f in FIELDS})
        for f in ("page_start", "page_end"):
            if item[f] is not None:
                item[f] = int(item[f])
        item["text"] = _passage_text(document, meta.get("section_path"))
        item["score"] = round(1 - float(distance), 4)
        results.append(item)
    return results


def format_result(rank: int, r: dict, width: int = 100) -> str:
    pages = (f"p. {r['page_start']}" if r["page_start"] == r["page_end"]
             else f"pp. {r['page_start']}–{r['page_end']}")
    head = f"{rank}. [{r['score']:.3f}] {r['chunk_id']} · {r['doc_title']} · {r['section']} · {pages}"
    body = textwrap.shorten(r["text"], width=width * 2, placeholder=" …")
    return head + "\n" + textwrap.indent(textwrap.fill(body, width=width), "   ")


def main() -> None:
    ap = argparse.ArgumentParser(description="Search the passage index.")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=K, help="number of passages (default 5)")
    ap.add_argument("--doc", help="only this document: nrct, atp, mra or fleet")
    args = ap.parse_args()

    results = retrieve(args.question, k=args.k, where={"doc_id": args.doc} if args.doc else None)
    print(f"Question: {args.question}\n")
    for i, r in enumerate(results, 1):
        print(format_result(i, r) + "\n")


if __name__ == "__main__":
    main()
