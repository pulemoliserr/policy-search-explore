"""Parser for the Making Rail Accessible booklet (doc_id "mra").

Run from the repo root with ``python -m parsers.mra``.

A text passage left under 50 words is merged with its neighbour under the same
heading (previous first, else next; never a table row), up to 300 words. A
merge with a contact block stays a contact passage. A heading whose whole text
is under 50 words stays one short passage: we never merge across a heading.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher

import pymupdf

from core.schema import ROOT, Passage, clean_text, load_documents, make_passage, save_jsonl

DOC_ID = "mra"
SKIP_PAGES = {1, 2}
TARGET_WORDS = 160
MAX_WORDS = 260
MIN_WORDS = 40
SHORT_TEXT_WORDS = 50   # a final text passage under this joins a neighbour under the same heading
MERGE_MAX_WORDS = 300   # ... as long as the merged passage stays within the agreed maximum

PHONE = re.compile(
    r"\b0\d{4}\s?\d{3}\s?\d{3,4}\b|\b0\d{3,4}\s?\d{3}\s?\d{3,4}\b|\b0\d{4}\s?\d{6}\b"
)
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PASSENGER_ASSIST_URL = re.compile(
    r"^nationalrail\.co\.uk/stations_destinations/\s*plan-assistance\.aspx$", re.I
)
CONTACT_LABEL = re.compile(
    r"^(?:telephone|tel|email|e-mail|ngt text|textphone|freephone|post)\s*:?$", re.I
)
SOCIAL_HANDLES = re.compile(r"(?:@[A-Za-z0-9_]{1,15}\s*)+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"(])")
BRANDS = {"Southern", "Thameslink", "Great Northern", "Gatwick Express"}
IGNORED_SUBHEADINGS = {"Contactless only"}
CONTEXT_TITLES = {
    "assistance what is available and how to get it":
        "Assistance: what is available and how to get it",
    "what to expect our commitment to passengers at every stage of the journey":
        "What to expect: our commitment to passengers at every stage of the journey",
    "if things don t go as planned": "If things don't go as planned",
    "where to get more information and how to get in touch":
        "Where to get more information and how to get in touch",
}


@dataclass
class Item:
    kind: str
    text: str
    page: int
    top: float
    bold: bool = False
    size: float = 0
    rows: list[tuple[str, str]] = field(default_factory=list)


def repair_pdf_text(text: str) -> str:
    """Repair apostrophes misread as replacement characters and discard stray bullets."""
    text = re.sub(r"(?<=\w)\ufffd(?=\w)", "'", text)
    text = re.sub(r"\ufffd([^\ufffd\r\n]{1,100})\ufffd", r'"\1"', text)
    text = re.sub(r"(?<=\s)\ufffd(?=\s)", " - ", text)
    return " ".join(text.replace("\ufffd", " ").split())


def cell_text(page, cell) -> str:
    if not cell:
        return ""
    return repair_pdf_text(page.get_textbox(pymupdf.Rect(cell)))


def read_items(pdf) -> list[Item]:
    items: list[Item] = []
    for page in pdf:
        page_number = page.number + 1
        if page_number in SKIP_PAGES:
            continue

        tables = []
        for table in page.find_tables().tables:
            rect = pymupdf.Rect(table.bbox)
            rows = []
            for row in table.rows:
                cells = [cell_text(page, cell) for cell in row.cells]
                if len(cells) >= 2:
                    rows.append((cells[0], cells[1]))
            if len(rows) > 1:
                tables.append((rect, rows[1:]))
                items.append(Item("table", "", page_number, rect.y0, rows=rows[1:]))

        for block in page.get_text("dict")["blocks"]:
            if not block.get("lines"):
                continue
            x0, y0, x1, y1 = block["bbox"]
            rect = pymupdf.Rect(x0, y0, x1, y1)
            if any(rect.intersects(table_rect) for table_rect, _ in tables):
                continue

            lines = []
            spans = []
            for line in block["lines"]:
                nonempty = [span for span in line["spans"] if span["text"].strip()]
                if nonempty:
                    lines.append("".join(span["text"] for span in nonempty))
                    spans.extend(nonempty)
            text = repair_pdf_text(" ".join(lines))
            if not text or (text.isdigit() and y0 > page.rect.height - 40):
                continue
            normalized = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
            bold = bool(spans) and all(
                "bold" in span["font"].lower() or span["flags"] & 16 for span in spans
            )
            size = max((span["size"] for span in spans), default=0)
            has_bold_span = any(
                "bold" in span["font"].lower() or span["flags"] & 16 for span in spans
            )
            if size >= 20 and has_bold_span:
                items.append(
                    Item("context", CONTEXT_TITLES.get(normalized, text),
                         page_number, y0, bold, size)
                )
                continue
            if re.match(r"^\d{4} \d{2} ci ", normalized):
                continue

            is_label = bool(CONTACT_LABEL.fullmatch(text))
            has_contact = bool(PHONE.search(text) or EMAIL.search(text))
            is_subheading = (
                bold
                and len(text.split()) <= 12
                and not text.endswith((".", ":", ","))
                and not is_label
                and not has_contact
                and text not in BRANDS
                and text not in IGNORED_SUBHEADINGS
                and not re.search(r"www\.|https?://|\.com\b|\.co\.uk\b", text, re.I)
            )
            items.append(
                Item("contact" if has_contact or is_label else "heading" if is_subheading else "text",
                     text, page_number, y0, bold, size)
            )

    return sorted(items, key=lambda item: (item.page, item.top))


def split_long(text: str) -> list[str]:
    sentences = SENTENCE_END.split(text)
    parts: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence]).split()) > TARGET_WORDS:
            parts.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        parts.append(" ".join(current))
    if any(len(part.split()) > MAX_WORDS for part in parts):
        words = text.split()
        return [" ".join(words[i:i + TARGET_WORDS]) for i in range(0, len(words), TARGET_WORDS)]
    return parts


def _mostly_same_text(left: str, right: str) -> bool:
    left_words = re.findall(r"[a-z0-9]+", left.lower())
    right_words = re.findall(r"[a-z0-9]+", right.lower())
    return (
        min(len(left_words), len(right_words)) >= 20
        and SequenceMatcher(None, left_words, right_words).ratio() >= 0.8
    )


def _similar_sentences(left: str, right: str) -> bool:
    left_words = re.findall(r"[a-z0-9]+", left.lower())
    right_words = re.findall(r"[a-z0-9]+", right.lower())
    return (
        min(len(left_words), len(right_words)) >= 12
        and SequenceMatcher(None, left_words, right_words).ratio() >= 0.75
    )


def merge_similar_sections(passages: list[Passage]) -> list[Passage]:
    """Merge same-topic sections only when their passage text is mostly identical."""
    merged: list[Passage] = []
    for passage in passages:
        main_section = passage.section_path.split(" > ", 1)[0]
        previous = next(
            (candidate for candidate in reversed(merged)
             if candidate.section != passage.section
             and candidate.section_path.split(" > ", 1)[0] == main_section
             and _mostly_same_text(candidate.text, passage.text)),
            None,
        )
        if previous:
            previous_sentences = SENTENCE_END.split(previous.text)
            new_sentences = SENTENCE_END.split(passage.text)
            unique = [
                sentence for sentence in new_sentences
                if not any(_similar_sentences(sentence, existing)
                           for existing in previous_sentences)
            ]
            combined_text = clean_text(" ".join([previous.text, *unique]))
            if len(combined_text.split()) > MAX_WORDS:
                merged.append(passage)
                continue
            previous.text = combined_text
            previous.page_end = max(previous.page_end, passage.page_end)
            continue
        merged.append(passage)
    return merged


def merge_social_handles(passages: list[Passage]) -> list[Passage]:
    """Attach a handle-only social row to the preceding same-page contact passage."""
    merged: list[Passage] = []
    for passage in passages:
        if (SOCIAL_HANDLES.fullmatch(passage.text)
                and passage.content_type == "text"
                and merged
                and merged[-1].content_type == "contact"
                and merged[-1].page_end == passage.page_start):
            previous = merged[-1]
            previous.text = clean_text(
                f"{previous.text} X (formerly known as Twitter): {passage.text}"
            )
            previous.page_end = max(previous.page_end, passage.page_end)
            continue
        merged.append(passage)
    return merged


def parse(pdf_path) -> list[Passage]:
    passages: list[Passage] = []
    main_section = "Introduction"
    section = "Introduction"
    buffer: list[tuple[str, int]] = []
    pending_contact_label = ""

    def add(text: str, page_start: int, page_end: int, content_type: str = "text") -> None:
        section_path = main_section if section == main_section else f"{main_section} > {section}"
        passages.append(
            make_passage(
                DOC_ID, len(passages) + 1, section=section, section_path=section_path,
                page_start=page_start, page_end=page_end, text=text, content_type=content_type,
            )
        )

    def flush() -> None:
        nonlocal buffer
        groups: list[list[tuple[str, int]]] = []
        current: list[tuple[str, int]] = []
        for paragraph, page in buffer:
            pieces = split_long(paragraph) if len(paragraph.split()) > MAX_WORDS else [paragraph]
            for piece in pieces:
                if current and sum(len(text.split()) for text, _ in current) + len(piece.split()) > MAX_WORDS:
                    groups.append(current)
                    current = []
                current.append((piece, page))
                if sum(len(text.split()) for text, _ in current) >= TARGET_WORDS:
                    groups.append(current)
                    current = []
        if current:
            if (groups and sum(len(text.split()) for text, _ in current) < MIN_WORDS
                    and sum(len(text.split()) for text, _ in groups[-1] + current) <= MAX_WORDS):
                groups[-1].extend(current)
            else:
                groups.append(current)
        for group in groups:
            add(" ".join(text for text, _ in group), group[0][1], group[-1][1])
        buffer = []

    current_page = 0
    with pymupdf.open(pdf_path) as pdf:
        for item in read_items(pdf):
            if item.page != current_page:
                current_page = item.page
                pending_contact_label = ""

            if item.kind == "context":
                flush()
                main_section = section = item.text
            elif item.kind == "heading":
                flush()
                section = item.text
            elif item.kind == "table":
                table_intro = ""
                intro_page = item.page
                if (section == "For those who are blind or visually impaired"
                        and buffer and buffer[-1][0].endswith(":")):
                    table_intro, intro_page = buffer.pop()
                flush()
                for index, (ticket_type, discount) in enumerate(item.rows):
                    text = f"{section}: {ticket_type}: {discount}."
                    if index == 0 and table_intro:
                        text = f"{table_intro} {text}"
                    add(text, min(intro_page, item.page), item.page, "table_row")
            elif item.kind == "contact":
                if CONTACT_LABEL.fullmatch(item.text):
                    flush()
                    pending_contact_label = item.text
                elif len(item.text.split()) > 45:
                    for sentence in SENTENCE_END.split(item.text):
                        if PHONE.search(sentence) or EMAIL.search(sentence):
                            flush()
                            text = f"{pending_contact_label} {sentence}".strip()
                            add(text, item.page, item.page, "contact")
                            pending_contact_label = ""
                        else:
                            buffer.append((sentence, item.page))
                else:
                    flush()
                    text = f"{pending_contact_label} {item.text}".strip()
                    add(text, item.page, item.page, "contact")
                    pending_contact_label = ""
            else:
                if pending_contact_label:
                    flush()
                    add(f"{pending_contact_label} {item.text}", item.page, item.page, "contact")
                    pending_contact_label = ""
                    continue
                pending_contact_label = ""
                if PASSENGER_ASSIST_URL.fullmatch(item.text):
                    flush()
                    if (passages and passages[-1].content_type == "contact"
                            and passages[-1].section == "National Freephone Passenger Assist"
                            and passages[-1].page_end == item.page):
                        website = re.sub(r"/\s+", "/", item.text)
                        passages[-1].text = clean_text(
                            f"{passages[-1].text} Website: {website}"
                        )
                        continue
                buffer.append((item.text, item.page))

    flush()
    return merge_short_text(merge_similar_sections(merge_social_handles(passages)))


def merge_short_text(passages: list[Passage]) -> list[Passage]:
    """Merge a text passage under SHORT_TEXT_WORDS with its neighbour under the same heading.

    Previous neighbour first, then the next one; table rows are never merged and the result
    stays within MERGE_MAX_WORDS. A merge with a contact block keeps content_type "contact".
    Chunk ids are renumbered afterwards so they stay consecutive.
    """
    ps = list(passages)
    i = 0
    while i < len(ps):
        p = ps[i]
        merged = False
        if p.content_type == "text" and p.word_count() < SHORT_TEXT_WORDS:
            for j in (i - 1, i + 1):
                if not 0 <= j < len(ps):
                    continue
                q = ps[j]
                if (q.content_type == "table_row" or q.section != p.section
                        or q.word_count() + p.word_count() > MERGE_MAX_WORDS):
                    continue
                first, second = (q, p) if j < i else (p, q)
                kind = "contact" if "contact" in (first.content_type, second.content_type) else "text"
                ps[min(i, j)] = replace(first, text=clean_text(f"{first.text} {second.text}"),
                                        page_start=min(first.page_start, second.page_start),
                                        page_end=max(first.page_end, second.page_end),
                                        content_type=kind, subsection=q.subsection)
                del ps[max(i, j)]
                i = min(i, j)
                merged = True
                break
        if not merged:
            i += 1
    return [replace(p, chunk_id=f"{DOC_ID}-{n:03d}") for n, p in enumerate(ps, 1)]


def main() -> None:
    pdf_path = ROOT / load_documents()[DOC_ID]["file"]
    passages = parse(pdf_path)
    save_jsonl(passages)
    counts = {kind: sum(p.content_type == kind for p in passages)
              for kind in ("text", "table_row", "contact")}
    word_counts = sorted(p.word_count() for p in passages if p.content_type == "text")
    print(f"{counts} · text passages: min {word_counts[0]}, "
          f"median {word_counts[len(word_counts) // 2]}, max {word_counts[-1]} words")


if __name__ == "__main__":
    main()
