"""Structural quality report for the passage files in data/chunks.

Run from the repo root:

    python tools/chunk_report.py

Checks every document registered in documents.yaml for:
- a missing JSONL file, unreadable lines, and missing required metadata;
- every rule in Passage.problems() from core/schema.py;
- metadata that does not match documents.yaml (doc_title, version_id, version_date);
- empty passage text;
- duplicate chunk IDs;
- page numbers that are invalid or beyond the physical page count of the source PDF;
- passage length (warnings only): text passages under 100 or over 200 words, and any
  passage over about 300 words. Contact and table_row passages are exempt from the
  100-200 target but not from the 300-word limit.

Writes quality_report.md, quality_issues.csv and quality_summary.csv to reports/.

This is a structural check only. It does not prove that the text was extracted
accurately, that the documents are fully covered, or that retrieval will work well.
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import MISSING, fields
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.schema import CHUNKS_DIR, Passage, load_documents  # noqa: E402

MIN_WORDS = 100         # text passages below this: warning
TARGET_MAX_WORDS = 200  # text passages above this: warning
MAX_WORDS = 300         # any passage above this: warning (approximate limit)
REQUIRED = [f.name for f in fields(Passage) if f.default is MISSING]  # fields without a default
KNOWN_FIELDS = {f.name for f in fields(Passage)}

REPORTS_DIR = ROOT / "reports"
REPORT_MD = REPORTS_DIR / "quality_report.md"
ISSUES_CSV = REPORTS_DIR / "quality_issues.csv"
SUMMARY_CSV = REPORTS_DIR / "quality_summary.csv"

ISSUE_COLUMNS = ["file", "line", "chunk_id", "severity", "check", "message"]
SUMMARY_COLUMNS = ["doc_id", "file", "status", "records", "text", "contact", "table_row", "total_words",
                   "min_words", "mean_words", "max_words", "errors", "warnings"]


def pdf_page_count(path: Path) -> int | None:
    if not path.is_file():
        return None
    with pymupdf.open(path) as doc:
        return doc.page_count


def schema_check(problem: str) -> str:
    """Name the check for one message from Passage.problems()."""
    if problem.startswith("text is empty"):
        return "empty_text"
    if problem.endswith(" is empty"):
        return "missing_metadata"
    if problem.startswith(("page_start", "page_end")):
        return "page_number"
    return "schema"


def check_document(doc_id: str, entry: dict) -> tuple[dict, list[dict]]:
    filename = f"{doc_id}.jsonl"
    path = CHUNKS_DIR / filename
    issues: list[dict] = []

    def issue(severity, check, message, line="", chunk_id=""):
        issues.append({"file": filename, "line": line, "chunk_id": chunk_id,
                       "severity": severity, "check": check, "message": message})

    summary = {"doc_id": doc_id, "file": filename, "records": 0, "text": 0, "contact": 0,
               "table_row": 0, "total_words": 0, "min_words": "", "mean_words": "", "max_words": ""}

    pdf_path = ROOT / entry.get("file", "")
    page_count = pdf_page_count(pdf_path) if entry.get("file") else None
    if page_count is None:
        issue("error", "missing_pdf", f"Source PDF not found: {entry.get('file', '(no file in documents.yaml)')}; "
                                      "page bounds not checked.")

    if not path.is_file():
        issue("error", "missing_output", "Registered document has no JSONL output yet.")
        return summary, issues

    words: list[int] = []
    first_line: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as e:
                issue("error", "invalid_json", f"Line is not valid JSON: {e.msg}.", line_no)
                continue
            if not isinstance(row, dict):
                issue("error", "invalid_json", "Line is not a JSON object.", line_no)
                continue

            chunk_id = row.get("chunk_id", "") if isinstance(row.get("chunk_id"), str) else ""
            summary["records"] += 1
            ctype = row.get("content_type")
            if ctype in ("text", "contact", "table_row"):
                summary[ctype] += 1
            text = row.get("text") if isinstance(row.get("text"), str) else ""
            n_words = len(text.split())
            words.append(n_words)

            # Required metadata and unknown fields
            missing = [name for name in REQUIRED if name not in row]
            if missing:
                issue("error", "missing_metadata", f"Missing required field(s): {', '.join(missing)}.",
                      line_no, chunk_id)
            unknown = sorted(set(row) - KNOWN_FIELDS)
            if unknown:
                issue("error", "schema", f"Unknown field(s) not in the Passage format: {', '.join(unknown)}.",
                      line_no, chunk_id)

            # The project's own Passage validation rules
            if not missing and not unknown:
                try:
                    problems = Passage(**row).problems()
                except Exception as e:  # e.g. a wrong type that breaks a comparison
                    problems = [f"could not be validated ({type(e).__name__}: {e})"]
                for problem in problems:
                    issue("error", schema_check(problem), problem[0].upper() + problem[1:] + ".",
                          line_no, chunk_id)
            elif "text" in row and not text.strip():
                issue("error", "empty_text", "Text is empty.", line_no, chunk_id)

            # Consistency with documents.yaml and the file name
            if row.get("doc_id") != doc_id:
                issue("error", "register_mismatch",
                      f"doc_id '{row.get('doc_id')}' does not match file {filename}.", line_no, chunk_id)
            for key in ("doc_title", "version_id", "version_date"):
                if key in row and str(row[key]) != str(entry.get(key)):
                    issue("error", "register_mismatch",
                          f"{key} '{row[key]}' does not match documents.yaml ('{entry.get(key)}').",
                          line_no, chunk_id)

            # Duplicate chunk IDs
            if chunk_id:
                if chunk_id in first_line:
                    issue("error", "duplicate_chunk_id",
                          f"chunk_id also used on line {first_line[chunk_id]}.", line_no, chunk_id)
                else:
                    first_line[chunk_id] = line_no

            # Page bounds against the physical PDF page count
            if page_count is not None:
                for key in ("page_start", "page_end"):
                    value = row.get(key)
                    if isinstance(value, int) and not isinstance(value, bool) and value > page_count:
                        issue("error", "page_bounds",
                              f"{key} {value} is beyond the PDF's {page_count} physical pages.",
                              line_no, chunk_id)

            # Length (warnings only). Long-passage rules kept from the old scripts/quality_report.py:
            # any content type over ~300 words; text passages over the 200-word target.
            if text.strip():
                if n_words > MAX_WORDS:
                    issue("warning", "passage_length",
                          f"{n_words} words: exceeds the approximate {MAX_WORDS}-word limit; review splitting.",
                          line_no, chunk_id)
                elif ctype == "text" and n_words > TARGET_MAX_WORDS:
                    issue("warning", "passage_length",
                          f"{n_words} words: outside the {MIN_WORDS}-{TARGET_MAX_WORDS} target; "
                          "review context before changing.", line_no, chunk_id)
                elif ctype == "text" and n_words < MIN_WORDS:
                    issue("warning", "passage_length",
                          f"{n_words} words: under the {MIN_WORDS}-word minimum target; "
                          "review context before changing.", line_no, chunk_id)

    if words:
        summary["total_words"] = sum(words)
        summary["min_words"] = min(words)
        summary["mean_words"] = f"{sum(words) / len(words):.1f}"
        summary["max_words"] = max(words)
    return summary, issues


def status(summary: dict, errors: int, warnings: int, issues: list[dict]) -> str:
    if any(i["check"] == "missing_output" for i in issues):
        return "missing"
    if errors:
        return "error"
    if warnings:
        return "review"
    return "ok"


def write_outputs(summaries: list[dict], all_issues: list[dict]) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(ISSUES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ISSUE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_issues)

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)

    lines = [
        "# Passage quality report",
        "",
        "Structural checks only: this does not prove extraction accuracy, complete document coverage, "
        "or retrieval quality.",
        "",
        "| Document | Status | Records | Errors | Warnings |",
        "|---|---|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(f"| {s['doc_id']} | {s['status']} | {s['records']} | {s['errors']} | {s['warnings']} |")
    lines += [
        "",
        "Errors require correction or completion. Length warnings require review, not automatic rewriting.",
        f"Text passages outside the {MIN_WORDS}-{TARGET_MAX_WORDS} word target are flagged; "
        f"any passage over about {MAX_WORDS} words is flagged.",
        f"Short contact and table-row passages are exempt from the {MIN_WORDS}-word minimum target.",
        "Page bounds refer to physical PDF pages, not printed labels. See quality_issues.csv for locations.",
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    register = load_documents()
    summaries, all_issues = [], []
    for doc_id in sorted(register):
        summary, issues = check_document(doc_id, register[doc_id])
        errors = sum(i["severity"] == "error" for i in issues)
        warnings = sum(i["severity"] == "warning" for i in issues)
        summary.update(status=status(summary, errors, warnings, issues), errors=errors, warnings=warnings)
        summaries.append(summary)
        all_issues.extend(issues)

    write_outputs(summaries, all_issues)

    print("Structural check only: not proof of extraction accuracy or retrieval quality.\n")
    print(f"{'doc':<6} {'status':<8} {'records':>7} {'errors':>6} {'warnings':>8}")
    for s in summaries:
        print(f"{s['doc_id']:<6} {s['status']:<8} {s['records']:>7} {s['errors']:>6} {s['warnings']:>8}")
    print(f"\nWrote reports/{REPORT_MD.name}, reports/{ISSUES_CSV.name}, reports/{SUMMARY_CSV.name}")
    return 1 if any(s["errors"] for s in summaries) else 0


if __name__ == "__main__":
    sys.exit(main())
