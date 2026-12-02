"""Parser for the National Rail Conditions of Travel (23 November 2025).

Run from the repository root:

    python -m parsers.nrct

How the document is split (see the data-preparation decision):
- Parts A and B (pages 3-4): paragraphs packed into passages of up to ~200 words.
- Parts C-H: one passage per numbered Condition. Long Conditions are split at
  clause boundaries (6.1, 6.2 ...), never across a Condition. A single clause
  longer than ~250 words is split at sentence boundaries with a one-sentence
  overlap. INFORMATION panels stay with the clause they belong to.
- A piece under ~50 words is merged with its neighbour in the same Part,
  Condition or section (previous first, else next), up to ~300 words. A
  section that is short as a whole (e.g. Condition 17, one sentence) stays
  one short passage: we never merge across a heading.
- Tables (23.4, 29.4, 30.4, 33.3): one table_row passage per row, using the
  PDF wording, read with PyMuPDF's find_tables().
- Item lists (23.5, 23.6): one passage per clause, items separated by "; ".
- Appendix A (list of operators) is skipped, as agreed.
- Appendix B: definitions grouped in alphabetical order into passages of up
  to ~150 words; each keeps its quoted term, so it can still be found by name.
- Appendix C: one passage per numbered section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf

from core.schema import ROOT, Passage, load_documents, make_passage, save_jsonl

DOC_ID = "nrct"

SKIP_PAGES = {1, 2, 30}          # cover, contents, Appendix A (list of operators)
PAGE_FOOTER_Y = 790              # "Page N" sits below this line
TARGET_WORDS = 200               # pack units up to this size
MAX_WORDS = 300                  # never go above this
SPLIT_WORDS = 250                # split a single clause longer than this at sentences
MIN_WORDS = 50                   # merge pieces shorter than this with a neighbour
DEFINITION_GROUP_WORDS = 150     # Appendix B: definitions per passage, up to this size
DEFINITION_COLUMN_X = 200        # Appendix B: terms left of this x, meanings right of it

PART = re.compile(r"^Part ([A-H]):\s*(.+)$")
APPENDIX = re.compile(r"^Appendix ([A-C]):\s*(.*)$")
CONDITION = re.compile(r"^(\d{1,2})\.$")
CLAUSE = re.compile(r"^(\d{1,2}\.\d{1,2})$")
SUB_CLAUSE = re.compile(r"^(\d{1,2}\.\d{1,2}(?:\.\d{1,2})+)$")
SKIP_LINE = re.compile(r"^(Conditions|Copyright Rail Settlement Plan.*|2025|1 Words in capital letters.*)$")


# ---------------------------------------------------------------- reading ---

@dataclass
class Line:
    text: str
    page: int
    x0: float
    y0: float
    y1: float


@dataclass
class Table:
    page: int
    header: list[str]
    rows: list[tuple[str, str]]


def clip_text(page, rect) -> str:
    return " ".join(page.get_text("text", clip=rect).split())


def read_table(page, table) -> Table:
    """Read a two-column table cell by cell (cell text keeps its spacing)."""
    def cells(row):
        texts = [clip_text(page, pymupdf.Rect(c)) for c in row.cells if c is not None]
        return [t for t in texts if t]
    header = cells(table.rows[0])
    rows = []
    for row in table.rows[1:]:
        values = cells(row)
        if len(values) >= 2:
            rows.append((values[0], " ".join(values[1:])))
        elif len(values) == 1 and rows:            # continuation of the previous row
            label, value = rows[-1]
            rows[-1] = (label, f"{value} {values[0]}")
    return Table(page.number + 1, header, rows)


def read_page(page) -> list:
    """Lines and tables of one page, in reading order."""
    page_no = page.number + 1
    tables = [] if page_no >= 31 else list(page.find_tables().tables)
    boxes = [pymupdf.Rect(t.bbox) for t in tables]
    items: list = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            x0, y0, x1, y1 = line["bbox"]
            if y0 > PAGE_FOOTER_Y:
                continue
            if any(box.contains(pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)) for box in boxes):
                continue
            # drop small superscript footnote markers ("Train Companies¹");
            # some normal-size text is also flagged superscript, so check the size
            text = "".join(s["text"] for s in line["spans"] if not (s["flags"] & 1 and s["size"] < 9))
            text = " ".join(text.split())
            if text and not SKIP_LINE.match(text):
                items.append(Line(text, page_no, x0, y0, y1))
    # Reading order: top to bottom; lines on the same row (a clause number and
    # its text, a term and its meaning) left to right.
    items.sort(key=lambda l: (l.y0, l.x0))
    rows: list[list[Line]] = []
    for line in items:
        if rows and abs(line.y0 - rows[-1][0].y0) < 3:
            rows[-1].append(line)
        else:
            rows.append([line])
    ordered: list = [l for row in rows for l in sorted(row, key=lambda l: l.x0)]
    # put each table where it sits on the page
    for table, box in sorted(zip(tables, boxes), key=lambda tb: tb[1].y0):
        index = next((k for k, l in enumerate(ordered) if isinstance(l, Line) and l.y0 > box.y0), len(ordered))
        ordered.insert(index, read_table(page, table))
    return ordered


# -------------------------------------------------------------- structure ---

@dataclass
class Unit:
    """A clause (or paragraph) with its text, pages and any table it holds."""
    label: str                      # e.g. "29.4", or "" for a paragraph
    lines: list[Line] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)

    @property
    def pages(self) -> list[int]:
        return [l.page for l in self.lines] + [t.page for t in self.tables]

    def text(self) -> str:
        out = ""
        previous = None
        for line in self.lines:
            gap = previous is not None and (line.page != previous.page or line.y0 - previous.y1 > 4)
            if out.endswith("-") and line.text[:1].islower() and not gap:
                out += line.text                      # broken URL or word
            elif out:
                out += " " + line.text
            else:
                out = line.text
            previous = line
        out = re.sub(r"•\s*", "• ", out)
        out = re.sub(r"\bITEM\b\s*", "", out) if "ITEM" in out else out
        return " ".join(out.split())


@dataclass
class Section:
    kind: str                       # "part", "condition", "appendix_c", "definition"
    part: str                       # e.g. "Part F", "Appendix C"
    part_title: str
    number: str = ""                # Condition or Appendix C number
    title: str = ""
    units: list[Unit] = field(default_factory=list)


def paragraphs(lines: list[Line]) -> list[Unit]:
    """Group lines into paragraphs using vertical gaps and bullets."""
    units: list[Unit] = []
    for line in lines:
        prev = units[-1].lines[-1] if units and units[-1].lines else None
        new = (prev is None or line.page != prev.page or line.y0 - prev.y1 > 4
               or line.text.startswith("•") or line.text.startswith("INFORMATION:"))
        if prev is not None and prev.text == "•":
            new = False
        if new:
            units.append(Unit(""))
        units[-1].lines.append(line)
    return units


def item_list(lines: list[Line]) -> str:
    """23.5 / 23.6: intro sentence plus items separated by '; '."""
    groups: list[list[Line]] = []
    for line in lines:
        if line.text == "ITEM":
            groups.append([])
            continue
        # a new item starts unless the line continues the previous one
        # (starts lower-case after a line without a full stop)
        continues = (groups and groups[-1] and line.text[:1].islower()
                     and not groups[-1][-1].text.endswith("."))
        if not groups or (groups[-1] and not continues):
            groups.append([])
        groups[-1].append(line)
    groups = [g for g in groups if g]
    intro = " ".join(l.text for l in groups[0])
    items = [" ".join(l.text for l in g).rstrip(".") for g in groups[1:]]
    return f"{intro} " + "; ".join(items) + "."


def build_sections(items: list) -> list[Section]:
    sections: list[Section] = []
    part, part_title = "Part A", ""
    pending_title = False
    i = 0
    while i < len(items):
        item = items[i]
        if isinstance(item, Table):
            sections[-1].units[-1].tables.append(item)
            i += 1
            continue
        text = item.text
        m_part, m_app = PART.match(text), APPENDIX.match(text)
        if m_part:
            part, part_title = f"Part {m_part.group(1)}", m_part.group(2)
            sections.append(Section("part", part, part_title))
            i += 1
            continue
        if m_app:
            part = f"Appendix {m_app.group(1)}"
            part_title = m_app.group(2)
            if not part_title:                            # title on the next line(s)
                title_lines = []
                while i + 1 < len(items) and isinstance(items[i + 1], Line) and items[i + 1].y0 - items[i].y1 < 4:
                    i += 1
                    title_lines.append(items[i].text)
                part_title = " ".join(title_lines)
            kind = "definition" if part == "Appendix B" else "part"
            sections.append(Section(kind, part, part_title))
            i += 1
            continue
        if CONDITION.match(text) and i + 1 < len(items) and isinstance(items[i + 1], Line):
            kind = "appendix_c" if part == "Appendix C" else "condition"
            sections.append(Section(kind, part, part_title, CONDITION.match(text).group(1), items[i + 1].text.rstrip(".")))
            pending_title = True
            i += 2
            continue
        section = sections[-1]
        if section.kind == "condition" and CLAUSE.match(text):
            section.units.append(Unit(CLAUSE.match(text).group(1)))
        elif section.kind == "condition" and SUB_CLAUSE.match(text):
            if not section.units:
                section.units.append(Unit(""))
            section.units[-1].lines.append(Line(text, item.page, item.x0, item.y0, item.y1))
        else:
            # a title that runs onto a second line
            if pending_title and section.units == [] and section.kind != "part" and item.y0 - items[i - 1].y1 < 4 and not text.startswith("•"):
                section.title += " " + text
                i += 1
                continue
            if not section.units:
                section.units.append(Unit(""))
            section.units[-1].lines.append(item)
        pending_title = False
        i += 1
    return sections


# ------------------------------------------------------------- passages ---

def split_sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.;:])\s+(?=[A-Z•\d])", text)


def split_long(text: str) -> list[str]:
    """Split text over SPLIT_WORDS at sentence boundaries, one sentence of overlap."""
    if len(text.split()) <= SPLIT_WORDS:
        return [text]
    pieces, current = [], []
    for sentence in split_sentences(text):
        if current and len(" ".join(current + [sentence]).split()) > TARGET_WORDS:
            pieces.append(" ".join(current))
            current = [current[-1]]
        current.append(sentence)
    pieces.append(" ".join(current))
    return pieces


def pack(units: list[tuple[str, str, list[int]]]) -> list[tuple[list[str], str, list[int]]]:
    """Pack (label, text, pages) units into passages of up to TARGET_WORDS."""
    passages: list[tuple[list[str], str, list[int]]] = []
    for label, text, pages in units:
        for piece in split_long(text):
            words = len(piece.split())
            if passages and len(passages[-1][1].split()) + words <= TARGET_WORDS:
                labels, body, pgs = passages[-1]
                passages[-1] = (labels + [label], f"{body} {piece}", pgs + pages)
            else:
                passages.append(([label], piece, pages))
    return merge_short(passages)


def merge_short(passages: list[tuple[list[str], str, list[int]]]) -> list[tuple[list[str], str, list[int]]]:
    """Merge a passage under MIN_WORDS with its previous (else next) neighbour, up to MAX_WORDS.

    Works on the passages of one section only, so it never merges across a heading.
    """
    out = list(passages)
    i = 0
    while i < len(out):
        labels, text, pages = out[i]
        words = len(text.split())
        if words < MIN_WORDS and len(out) > 1:
            if i > 0 and len(out[i - 1][1].split()) + words <= MAX_WORDS:
                prev_labels, prev_text, prev_pages = out[i - 1]
                out[i - 1] = (prev_labels + labels, f"{prev_text} {text}", prev_pages + pages)
                del out[i]
                continue
            if i + 1 < len(out) and len(out[i + 1][1].split()) + words <= MAX_WORDS:
                next_labels, next_text, next_pages = out[i + 1]
                out[i + 1] = (labels + next_labels, f"{text} {next_text}", pages + next_pages)
                del out[i]
                continue
        i += 1
    return out


def group_definitions(defs: list[tuple[str, str, list[int]]]) -> list[tuple[list[str], str, list[int]]]:
    """Appendix B: pack quoted definitions, in order, into passages of up to DEFINITION_GROUP_WORDS."""
    groups: list[tuple[list[str], str, list[int]]] = []
    for term, meaning, pages in defs:
        text = f"“{term}” {meaning}"
        if groups and len(groups[-1][1].split()) + len(text.split()) <= DEFINITION_GROUP_WORDS:
            terms, body, pgs = groups[-1]
            groups[-1] = (terms + [term], f"{body} {text}", pgs + pages)
        else:
            groups.append(([term], text, list(pages)))
    return groups


def clause_range(labels: list[str]) -> str | None:
    labels = [l for l in dict.fromkeys(labels) if l]
    if not labels:
        return None
    return labels[0] if len(labels) == 1 else f"{labels[0]}–{labels[-1]}"


def parse(pdf_path) -> list[Passage]:
    pdf = pymupdf.open(pdf_path)
    items: list = []
    for page in pdf:
        if page.number + 1 not in SKIP_PAGES:
            items.extend(read_page(page))
    sections = build_sections(items)

    passages: list[Passage] = []

    def add(section, section_path, pages, text, content_type="text", subsection=None):
        kwargs = {"subsection": subsection} if subsection else {}
        passages.append(make_passage(
            DOC_ID, len(passages) + 1, section=section, section_path=section_path,
            page_start=min(pages), page_end=max(pages), text=text,
            content_type=content_type, **kwargs))

    for s in sections:
        if s.kind == "part":
            path = f"{s.part}: {s.part_title}"
            units = [("", u.text(), u.pages) for u in paragraphs([l for u in s.units for l in u.lines])]
            for labels, text, pages in pack(units):
                add(s.part, path, pages, text)

        elif s.kind in ("condition", "appendix_c"):
            if s.kind == "condition":
                section_name = f"Condition {s.number}"
                path = f"{s.part}: {s.part_title} > Condition {s.number}: {s.title}"
            else:
                section_name = f"Appendix C, {s.number}"
                path = f"Appendix C: {s.part_title} > {s.number}. {s.title}"
            units = []
            for u in s.units:
                if any(l.text == "ITEM" for l in u.lines) and not u.tables:
                    body = item_list(u.lines)
                else:
                    body = u.text()
                if u.label:
                    body = f"{u.label} {body}"
                units.append((u.label, body, u.pages or [s.units[0].pages[0]]))
            for labels, text, pages in pack(units):
                add(section_name, path, pages, text, subsection=clause_range(labels))
            # table rows, PDF wording, one passage each
            for u in s.units:
                for table in u.tables:
                    left, right = [h[:1].upper() + h[1:].lower() for h in (table.header + ["", ""])[:2]]
                    for label, value in table.rows:
                        text = (f"Condition {u.label} ({s.title}) table. "
                                f"{left}: {label.rstrip('.')}. {right}: {value}")
                        if not text.endswith("."):
                            text += "."
                        add(section_name, path, [table.page], text, "table_row", u.label)

        elif s.kind == "definition":
            defs = definitions([l for u in s.units for l in u.lines])
            for terms, text, pages in group_definitions(defs):
                add("Appendix B", "Appendix B: Definitions", pages, text,
                    subsection=clause_range(terms))
    return passages


def definitions(lines: list[Line]) -> list[tuple[str, str, list[int]]]:
    """Appendix B: terms in the left column, meanings in the right column."""
    entries: list[list] = []          # [term, meaning, pages]
    for line in lines:
        if line.x0 < DEFINITION_COLUMN_X:
            if line.text.startswith("“"):
                entries.append([line.text, "", [line.page]])
            elif entries:
                entries[-1][0] += " " + line.text
        elif entries:
            entries[-1][1] += " " + line.text
            entries[-1][2].append(line.page)
    out = []
    for term, meaning, pages in entries:
        term = term.strip().strip("“”\" ")
        meaning = re.sub(r"(\w)- (\w)", r"\1-\2", " ".join(meaning.split()))
        out.append((term, meaning, pages))
    return out


def main() -> None:
    pdf_path = ROOT / load_documents()[DOC_ID]["file"]
    passages = parse(pdf_path)
    save_jsonl(passages)


if __name__ == "__main__":
    main()
