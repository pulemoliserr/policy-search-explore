"""Shared passage format for all four documents.

Every parser builds Passage objects with make_passage() and saves them with
save_jsonl(). Do not change this file without agreeing it with the team:
every parser depends on it.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REGISTER = ROOT / "documents.yaml"
CHUNKS_DIR = ROOT / "data" / "chunks"

DOC_IDS = {"nrct", "atp", "mra", "fleet"}
CONTENT_TYPES = {"text", "table_row", "contact"}
VERSION_DATE = re.compile(r"^\d{4}-\d{2}$")  # YYYY-MM
INVISIBLE = {"\u00ad", "\u200b", "\u200c", "\u200d", "\ufeff"}  # soft hyphen, zero-width characters


def clean_text(text: str) -> str:
    """Remove invisible characters that PDFs leave in extracted text, then normalise whitespace.

    PDF text often contains control characters (for example "\\x07" before a
    link icon) or zero-width characters. They are invisible but end up in the
    passages and the embeddings, so make_passage() removes them.
    """
    kept = "".join(
        " " if ch in "\t\n\r" else ch
        for ch in text
        if ch in "\t\n\r" or (unicodedata.category(ch) != "Cc" and ch not in INVISIBLE)
    )
    return " ".join(kept.split())


def has_invisible(text: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" or ch in INVISIBLE for ch in text)


@dataclass
class Passage:
    # Required fields
    chunk_id: str        # e.g. "nrct-030"
    doc_id: str          # nrct | atp | mra | fleet
    doc_title: str       # e.g. "National Rail Conditions of Travel"
    version_id: str      # doc_id + "-" + version_date, e.g. "atp-2026-04"
    version_date: str    # YYYY-MM, taken from the document itself
    section: str         # the document's own numbering, e.g. "Condition 30.2", "A.1"
    section_path: str    # e.g. "Part F > Condition 30"
    page_start: int
    page_end: int
    content_type: str    # text | table_row | contact
    text: str
    # Optional fields: leave as None when not used (never "n/a")
    subsection: str | None = None
    operators: list[str] | None = None
    train_class: str | None = None

    def problems(self) -> list[str]:
        """Return a list of everything wrong with this passage (empty = valid)."""
        p = []
        for name in ("chunk_id", "doc_id", "doc_title", "version_id", "version_date",
                     "section", "section_path", "content_type", "text"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                p.append(f"{name} is empty")
        for name in ("text", "section", "section_path", "subsection"):
            value = getattr(self, name)
            if isinstance(value, str) and has_invisible(value):
                p.append(f"{name} contains invisible control characters (use clean_text())")
        if self.doc_id not in DOC_IDS:
            p.append(f"doc_id '{self.doc_id}' is not one of {sorted(DOC_IDS)}")
        if not VERSION_DATE.match(self.version_date or ""):
            p.append(f"version_date '{self.version_date}' is not YYYY-MM")
        if self.version_id != f"{self.doc_id}-{self.version_date}":
            p.append(f"version_id '{self.version_id}' should be '{self.doc_id}-{self.version_date}'")
        if not self.chunk_id.startswith(f"{self.doc_id}-"):
            p.append(f"chunk_id '{self.chunk_id}' should start with '{self.doc_id}-'")
        if not isinstance(self.page_start, int) or self.page_start < 1:
            p.append("page_start must be a page number from 1")
        if not isinstance(self.page_end, int) or self.page_end < self.page_start:
            p.append("page_end must be >= page_start")
        if self.content_type not in CONTENT_TYPES:
            p.append(f"content_type '{self.content_type}' is not one of {sorted(CONTENT_TYPES)}")
        if self.operators is not None and (
            not isinstance(self.operators, list) or not all(isinstance(o, str) for o in self.operators)
        ):
            p.append("operators must be a list of strings")
        for name in ("subsection", "train_class"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                p.append(f"{name} must be text or None")
        return p

    def validate(self) -> None:
        problems = self.problems()
        if problems:
            raise ValueError(f"Passage {self.chunk_id!r} is invalid: " + "; ".join(problems))

    def to_dict(self) -> dict:
        """Dictionary for the JSONL file; optional fields left out when empty."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def word_count(self) -> int:
        return len(self.text.split())


def load_documents(path: Path = REGISTER) -> dict[str, dict]:
    """Read documents.yaml and return {doc_id: entry}."""
    with open(path, encoding="utf-8") as f:
        entries = yaml.safe_load(f)["documents"]
    return {e["doc_id"]: e for e in entries}


def make_passage(doc_id: str, number: int, *, section: str, section_path: str,
                 page_start: int, text: str, page_end: int | None = None,
                 content_type: str = "text", **optional) -> Passage:
    """Build a Passage; title and version come from documents.yaml.

    number is the passage's position in the document (1, 2, 3 ...),
    giving chunk ids like "nrct-001". Optional fields: subsection,
    operators, train_class.
    """
    doc = load_documents()[doc_id]
    return Passage(
        chunk_id=f"{doc_id}-{number:03d}",
        doc_id=doc_id,
        doc_title=doc["doc_title"],
        version_id=doc["version_id"],
        version_date=str(doc["version_date"]),
        section=clean_text(section),
        section_path=clean_text(section_path),
        page_start=page_start,
        page_end=page_end if page_end is not None else page_start,
        content_type=content_type,
        text=clean_text(text),  # invisible characters removed, whitespace normalised
        **{k: clean_text(v) if isinstance(v, str) else v for k, v in optional.items()},
    )


def save_jsonl(passages: list[Passage], path: Path | None = None) -> Path:
    """Validate all passages and write data/chunks/<doc_id>.jsonl."""
    if not passages:
        raise ValueError("No passages to save")
    doc_ids = {p.doc_id for p in passages}
    if len(doc_ids) != 1:
        raise ValueError(f"One file per document; found {sorted(doc_ids)}")
    errors = [f"{p.chunk_id}: {'; '.join(p.problems())}" for p in passages if p.problems()]
    seen, dupes = set(), set()
    for p in passages:
        (dupes if p.chunk_id in seen else seen).add(p.chunk_id)
    if dupes:
        errors.append(f"duplicate chunk_ids: {sorted(dupes)}")
    if errors:
        raise ValueError("Cannot save, fix these first:\n" + "\n".join(errors))
    path = path or CHUNKS_DIR / f"{passages[0].doc_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
    print(f"Saved {len(passages)} passages to {path}")
    return path


def load_jsonl(path: Path) -> list[Passage]:
    with open(path, encoding="utf-8") as f:
        return [Passage(**json.loads(line)) for line in f if line.strip()]
