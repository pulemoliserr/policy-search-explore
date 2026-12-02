"""Template for a document parser.

Copy this file to parsers/<doc_id>.py (nrct, atp, mra or fleet), set DOC_ID,
and write parse(). Run it from the repo root with:

    python -m parsers.<doc_id>

It writes data/chunks/<doc_id>.jsonl. Rules (see README):
- split along the document's own structure, never across a heading
- target 100-200 words per passage, maximum ~300
- tables: one sentence per row (content_type="table_row")
- section numbers exactly as printed in the document
"""
from __future__ import annotations

import fitz  # PyMuPDF

from core.schema import ROOT, Passage, load_documents, make_passage, save_jsonl

DOC_ID = "CHANGE_ME"  # nrct | atp | mra | fleet


def parse(pdf_path) -> list[Passage]:
    passages: list[Passage] = []
    pdf = fitz.open(pdf_path)
    for page in pdf:
        page_number = page.number + 1
        text = page.get_text()
        # TODO: find headings / Conditions / table rows and build passages, e.g.
        # passages.append(make_passage(
        #     DOC_ID, len(passages) + 1,
        #     section="Condition 30", section_path="Part F > Condition 30",
        #     page_start=page_number, text=passage_text))
    return passages


def main() -> None:
    pdf_path = ROOT / load_documents()[DOC_ID]["file"]
    save_jsonl(parse(pdf_path))


if __name__ == "__main__":
    main()
