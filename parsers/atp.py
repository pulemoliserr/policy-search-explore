"""Parser for the Accessible Travel Policy (doc_id "atp").

Run from the repo root:  python -m parsers.atp
Writes data/chunks/atp.jsonl.

How the document is split (agreed in the data-preparation review, 9 November):
- Pages 1-2 (cover, contents) are skipped; page numbers in the footer are ignored.
- Headings are found by font size and numbering:
    level 1  "A. Commitments to providing assistance"   30 pt
    level 2  "A.1 Booking and providing assistance"     22 pt
    level 3  "A.2.4 Information points, help points…"   bold, body size, numbered
  A passage never runs across a heading.
- Paragraphs under a heading are packed into passages of about 160 words
  (never more than MAX_WORDS; one very long paragraph is split at sentences).
- A text passage left under 50 words is merged with its neighbour in the same
  section (previous first, else next; never a table row), up to 300 words.
- Bold, body-size, un-numbered lines ("Assistance dogs", "Help Points") are
  sub-headings: they stay in the text and the passage they start (or continue)
  is labelled with them in the optional field `subsection`. They do not start
  a new passage: splitting there made passages too small and lowered recall@5.
- The two discount tables (pp. 20-21) become one passage per row, written as a
  sentence (content_type "table_row").
- Contact blocks (telephone and text numbers, e-mail addresses) become a "contact"
  passage, together with the sub-heading or line that introduces them, so numbers
  are always quoted exactly. Web addresses stay in the normal text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

try:                      # PyMuPDF >= 1.24 prefers "import pymupdf"; older versions only have "fitz"
    import pymupdf as fitz
except ImportError:       # pragma: no cover
    import fitz

from core.schema import ROOT, Passage, clean_text, load_documents, make_passage, save_jsonl

DOC_ID = "atp"
SKIP_PAGES = {1, 2}           # cover and contents
TARGET_WORDS = 160            # chosen in the chunking test (best recall@5 and MRR, see README of the review)
MAX_WORDS = 260
MIN_WORDS = 40                # a smaller leftover is merged into the passage before it (same section)
SHORT_TEXT_WORDS = 50         # a final text passage under this is merged with a neighbour in the same section
MERGE_MAX_WORDS = 300         # ... as long as the merged passage stays within the agreed maximum

NUMBERED = re.compile(r"^([AB](?:\.\d+){1,2})\s+(.*)$")         # A.1 Booking…, A.2.4 Information…
PART = re.compile(r"^([AB])\.\s+(.*)$")                          # A. Commitments…
CONTACT = re.compile(r"\S+@\S+|\b0\d{3}\s?\d{3}\s?\d{3,4}\b|\b(?:Telephone|Tel|Email|E-mail|Text|Textphone|"
                     r"Minicom|Freephone)\s*:", re.I)
BRANDS = {"Southern", "Thameslink", "Great Northern", "Gatwick Express"}   # labels in the introduction, not sub-headings
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"(•])")


# ---------------------------------------------------------------- reading the PDF
@dataclass
class Line:
    text: str
    size: float
    bold: bool
    page: int
    block: int          # PyMuPDF block number on the page: lines of one block form one paragraph
    top: float
    x0: float


def read_lines(pdf) -> list[Line]:
    lines: list[Line] = []
    for page in pdf:
        number = page.number + 1
        if number in SKIP_PAGES:
            continue
        for b_no, block in enumerate(page.get_text("dict")["blocks"]):
            for line in block.get("lines", []):
                if line.get("dir", (1, 0)) != (1, 0):          # rotated decoration
                    continue
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join("".join(s["text"] for s in spans).replace("\t", " ").split())
                if re.fullmatch(r"\d{1,3}", text) and line["bbox"][1] > 760:   # page number in the footer
                    continue
                size = round(max(s["size"] for s in spans), 1)
                bold = all("bold" in s["font"].lower() or s["flags"] & 16 for s in spans)
                lines.append(Line(text, size, bold, number, b_no, line["bbox"][1], line["bbox"][0]))
    return lines


def table_areas(pdf) -> dict[int, list]:
    """PyMuPDF finds the tables, but garbles this PDF's text inside them, so only their areas and
    column edges are used; the cell text is read from the normal text lines."""
    areas = {}
    for page in pdf:
        found = page.find_tables().tables
        if found:
            areas[page.number + 1] = [(fitz.Rect(t.bbox), [c[0] for c in t.rows[0].cells if c]) for t in found]
    return areas


# ---------------------------------------------------------------- the document as a sequence of items
@dataclass
class Item:
    kind: str            # heading | subheading | text | contact | table
    text: str
    page: int
    level: int = 0       # headings: 1 part, 2 section, 3 sub-section
    number: str = ""     # headings: "A", "A.1", "A.2.4"
    rows: list = field(default_factory=list)   # tables: [(cell 1, cell 2), ...], first row = header


def heading_level(line: Line, body: float) -> int:
    if line.size >= body * 1.9 and PART.match(line.text):
        return 1
    if line.size >= body * 1.4 and NUMBERED.match(line.text):
        return 2
    if line.bold and NUMBERED.match(line.text):
        return 3
    return 0


def to_items(lines: list[Line], tables: dict[int, list]) -> list[Item]:
    body = max(set(l.size for l in lines), key=lambda s: sum(len(x.text) for x in lines if x.size == s))
    items: list[Item] = []
    i = 0
    done_tables = set()
    while i < len(lines):
        line = lines[i]
        # tables: collect every line inside the table area once
        area = next(((k, rect, cols) for k, (rect, cols) in enumerate(tables.get(line.page, []))
                     if rect.y0 - 2 <= line.top <= rect.y1), None)
        if area:
            key = (line.page, area[0])
            if key not in done_tables:
                done_tables.add(key)
                rect, cols = area[1], area[2]
                inside = [l for l in lines if l.page == line.page and rect.y0 - 2 <= l.top <= rect.y1]
                rows: dict[int, list[str]] = {}
                for l in inside:
                    col = max(c for c, edge in enumerate(cols) if l.x0 >= edge - 2)
                    rows.setdefault(round(l.top), ["", ""])[min(col, 1)] = l.text
                items.append(Item("table", "", line.page, rows=[tuple(r) for _, r in sorted(rows.items())]))
            i += 1
            continue
        level = heading_level(line, body)
        if level:
            # a heading can wrap onto the next line(s) of the same block
            text, j = line.text, i + 1
            while (j < len(lines) and lines[j].block == line.block and lines[j].page == line.page
                   and lines[j].size == line.size and lines[j].bold):
                text += " " + lines[j].text
                j += 1
            m = PART.match(text) if level == 1 else NUMBERED.match(text)
            items.append(Item("heading", text, line.page, level, m.group(1)))
            i = j
            continue
        # one PyMuPDF block = one paragraph (or one sub-heading, or one contact line)
        j = i
        block_lines = []
        while j < len(lines) and lines[j].block == line.block and lines[j].page == line.page:
            block_lines.append(lines[j])
            j += 1
        text = " ".join(l.text for l in block_lines)
        is_bold = all(l.bold for l in block_lines)
        if CONTACT.search(text) and len(text.split()) <= 25:
            kind = "contact"
        elif is_bold and len(text.split()) <= 12 and not text.rstrip().endswith((".", ":", ",")) \
                and text[:1].isupper() and not text.startswith("Ticket Type") and text not in BRANDS \
                and not re.search(r"www\.|\.com|\.co\.uk", text):
            kind = "subheading"
        else:
            kind = "text"
        items.append(Item(kind, text, line.page))
        i = j
    return items


# ---------------------------------------------------------------- passages
def word_count(text: str) -> int:
    return len(text.split())


def split_long(paragraph: str) -> list[str]:
    """Split one paragraph that is longer than MAX_WORDS at sentence ends."""
    parts, current = [], []
    for sentence in SENTENCE_END.split(paragraph):
        if current and word_count(" ".join(current + [sentence])) > TARGET_WORDS:
            parts.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        parts.append(" ".join(current))
    return parts


def parse(pdf_path) -> list[Passage]:
    pdf = fitz.open(pdf_path)
    items = to_items(read_lines(pdf), table_areas(pdf))

    passages: list[Passage] = []
    path: dict[int, str] = {}          # level -> heading text
    numbers: dict[int, str] = {}       # level -> "A.1"
    subsection: str | None = None
    buffer: list[tuple[str, int, str | None]] = []    # (paragraph, page, subsection it was under)

    def where():
        deepest = max(numbers) if numbers else 1
        return numbers.get(deepest, ""), " > ".join(path[k] for k in sorted(path))

    def add(text, page_start, page_end, content_type="text", sub=None):
        section, section_path = where()
        optional = {"subsection": sub} if sub else {}
        passages.append(make_passage(DOC_ID, len(passages) + 1, section=section, section_path=section_path,
                                     page_start=page_start, page_end=page_end, text=text,
                                     content_type=content_type, **optional))

    def flush():
        """Pack the buffered paragraphs of the current heading into ~TARGET_WORDS passages."""
        nonlocal buffer
        groups, current = [], []
        for para, page, sub in buffer:
            pieces = split_long(para) if word_count(para) > MAX_WORDS else [para]
            for piece in pieces:
                size = sum(word_count(p) for p, _, _ in current)
                if current and size + word_count(piece) > MAX_WORDS:
                    groups.append(current)
                    current = []
                current.append((piece, page, sub))
                if sum(word_count(p) for p, _, _ in current) >= TARGET_WORDS:
                    groups.append(current)
                    current = []
        if current:
            small = sum(word_count(p) for p, _, _ in current) < MIN_WORDS
            fits = groups and sum(word_count(p) for p, _, _ in groups[-1] + current) <= MAX_WORDS
            if small and fits:
                groups[-1].extend(current)
            else:
                groups.append(current)
        for group in groups:
            add(" ".join(p for p, _, _ in group), group[0][1], group[-1][1], sub=group[0][2])
        buffer = []

    contact_open = False               # the last passage is a contact block that the next contact line extends
    contact_intro = ("", "")           # (section, sentence) introducing the contact blocks of a section
    for item in items:
        if item.kind != "contact":
            contact_open = False
        if item.kind == "heading":
            flush()
            for level in [k for k in path if k >= item.level]:
                path.pop(level)
                numbers.pop(level, None)
            path[item.level] = item.text
            numbers[item.level] = item.number
            subsection = None
        elif item.kind == "subheading":
            subsection = item.text
            buffer.append((item.text, item.page, subsection))
        elif item.kind == "text":
            buffer.append((item.text, item.page, subsection))
        elif item.kind == "contact":
            if contact_open:
                passages[-1].text = f"{passages[-1].text} {item.text}"
                passages[-1].page_end = item.page
                continue
            # the sub-heading and/or the line introducing the contact block move into it as context
            context = []
            while buffer and (buffer[-1][0] == buffer[-1][2] or
                              (buffer[-1][0].rstrip().endswith(":") and word_count(buffer[-1][0]) <= 40)):
                context.insert(0, buffer.pop()[0])
            # a short sentence just before (e.g. "Our dedicated assistance team are 24 hours a day…") says what
            # the numbers are for: copy it in, and reuse it for the next contact block of the same section
            if buffer and word_count(buffer[-1][0]) <= 25 and not context[:1] == [buffer[-1][0]]:
                contact_intro = (where()[0], buffer[-1][0])
            if not any(c.rstrip().endswith(":") for c in context) and contact_intro[0] == where()[0]:
                context.insert(0, contact_intro[1])
            flush()
            label = " ".join(context) or subsection or where()[1].split(" > ")[-1]
            sep = " " if label.rstrip().endswith(":") else ": "
            add(f"{label}{sep}{item.text}", item.page, item.page, "contact", sub=subsection)
            contact_open = True
        elif item.kind == "table":
            flush()
            header, *rows = item.rows
            who = subsection or where()[1].split(" > ")[-1]
            for first, second in rows:
                add(f"{who}: {first}, {second} ({header[1].lower()}).", item.page, item.page, "table_row",
                    sub=subsection)
    flush()
    return merge_short_text(passages)


def merge_short_text(passages: list[Passage]) -> list[Passage]:
    """Merge a text passage under SHORT_TEXT_WORDS with its neighbour in the same section.

    The previous passage is tried first, then the next one; table rows are never merged and the
    result stays within MERGE_MAX_WORDS. A merge with a contact block keeps content_type
    "contact" (the text becomes its context, as for the other contact blocks). Chunk ids are
    renumbered afterwards so they stay consecutive.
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
                                        content_type=kind,
                                        subsection=q.subsection)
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
    counts = {t: sum(p.content_type == t for p in passages) for t in ("text", "table_row", "contact")}
    words = sorted(p.word_count() for p in passages if p.content_type == "text")
    print(f"{counts} · text passages: min {words[0]}, median {words[len(words) // 2]}, max {words[-1]} words")


if __name__ == "__main__":
    main()
