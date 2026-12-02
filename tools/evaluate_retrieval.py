"""Retrieval evaluation: run every test question through retrieve() and score the top 5.

Run from the repo root:

    python tools/evaluate_retrieval.py                                  # mock retriever (BM25 keyword search)
    python tools/evaluate_retrieval.py --retriever core.retrieval:retrieve   # the real retrieve()

The real retriever is given as "module:function". It is called as
retrieve(question, k=5) with no filter, so the search has to find the right
document by itself. It may return passage dicts, Passage objects or chunk_ids;
anything with a chunk_id works.

Metrics, per document and overall (answerable questions only):
- doc hit@5: share of questions where at least one of the top 5 passages comes
  from an expected document (expected_doc_ids).
- section hit@5: share of questions where at least one of the top 5 passages is
  in an expected section (expected_section). A passage matches when its section,
  a part of its section_path, or its subsection equals the expected section.
  Several expected sections are separated by ";": any one of them counts.
- MRR@5: mean of 1 / rank of the first passage in an expected section
  (0 when none is in the top 5).

Questions marked answerable=no have no right section; they are listed in the
report but left out of the metrics (refusal is judged later, on the answers).

Writes three files to reports/, named after the retriever:
- retrieval_<name>.md          summary table and the list of missed questions
- retrieval_<name>_summary.csv metrics per document
- retrieval_<name>_results.csv one row per question with the top 5 chunk_ids
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.schema import CHUNKS_DIR, load_documents, load_jsonl  # noqa: E402

QUESTIONS_DIR = ROOT / "tests" / "questions"
REPORTS_DIR = ROOT / "reports"
K = 5


# ---------- test questions ----------

def split_list(value: str) -> list[str]:
    """'Condition 32; Condition 33' -> ['Condition 32', 'Condition 33']."""
    return [v.strip() for v in re.split(r"[;|]", value or "") if v.strip()]


def load_questions(folder: Path = QUESTIONS_DIR) -> list[dict]:
    """Read every tests/questions/<doc_id>.csv except the template."""
    questions = []
    for path in sorted(folder.glob("*.csv")):
        if path.name.startswith("_"):
            continue
        # utf-8-sig: a byte order mark at the start of the file is ignored
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if "question" not in (reader.fieldnames or []):
                raise ValueError(f"{path.name}: no 'question' column (found {reader.fieldnames})")
            for line, row in enumerate(reader, start=2):
                if not (row.get("question") or "").strip():
                    continue
                questions.append({
                    "id": f"{path.stem}-{len([q for q in questions if q['file'] == path.stem]) + 1:02d}",
                    "file": path.stem,
                    "line": line,
                    "question": row["question"].strip(),
                    "expected_docs": split_list(row.get("expected_doc_ids", "")),
                    "expected_sections": split_list(row.get("expected_section", "")),
                    "answerable": (row.get("answerable") or "yes").strip().lower() != "no",
                })
    return questions


# ---------- matching ----------

def norm(text: str) -> str:
    """Compare sections without caring about case, spacing or the kind of dash."""
    text = re.sub(r"[‐-―]", "-", text or "")
    return " ".join(text.lower().split())


def passage_sections(p: dict) -> set[str]:
    """Every label a passage can be cited under: section, each section_path part, subsection."""
    labels = {p.get("section", "")} | set((p.get("section_path") or "").split(" > "))
    if p.get("subsection"):
        labels.add(p["subsection"])
    return {norm(x) for x in labels if x}


def first_rank(top: list[dict], test) -> int | None:
    for rank, p in enumerate(top, start=1):
        if test(p):
            return rank
    return None


def score_question(q: dict, top: list[dict]) -> dict:
    docs = set(q["expected_docs"])
    sections = {norm(s) for s in q["expected_sections"]}
    doc_rank = first_rank(top, lambda p: p.get("doc_id") in docs)
    section_rank = first_rank(
        top, lambda p: p.get("doc_id") in docs and bool(passage_sections(p) & sections))
    return {
        "doc_hit": doc_rank is not None,
        "section_hit": section_rank is not None,
        "section_rank": section_rank,
        "rr": 1 / section_rank if section_rank else 0.0,
    }


# ---------- retrievers ----------

def load_passages() -> dict[str, dict]:
    """All passages from data/chunks, keyed by chunk_id."""
    passages = {}
    for doc_id in load_documents():
        path = CHUNKS_DIR / f"{doc_id}.jsonl"
        if path.is_file():
            for p in load_jsonl(path):
                passages[p.chunk_id] = p.to_dict()
    return passages


TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def make_mock_retriever(passages: dict[str, dict]):
    """Stand-in for retrieve() until the ChromaDB index exists: BM25 keyword search.

    Searches section_path + text, the same text the index will embed.
    Uses no extra library, so requirements.txt stays unchanged.
    """
    ids = list(passages)
    docs = [tokens(passages[i]["section_path"] + " " + passages[i]["text"]) for i in ids]
    df = Counter(t for d in docs for t in set(d))
    n, avg = len(docs), sum(map(len, docs)) / len(docs)
    idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    tfs = [Counter(d) for d in docs]
    k1, b = 1.5, 0.75

    def retrieve(question: str, k: int = K, where: dict | None = None) -> list[dict]:
        q = tokens(question)
        scores = []
        for i, (tf, d) in enumerate(zip(tfs, docs)):
            if where and any(passages[ids[i]].get(f) != v for f, v in where.items()):
                continue
            s = sum(idf.get(t, 0) * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
                    for t in q if t in tf)
            scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [passages[ids[i]] for _, i in scores[:k]]

    return retrieve


def load_retriever(spec: str):
    """'package.module:function' -> the function."""
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name or "retrieve")


def as_passages(results, passages: dict[str, dict]) -> list[dict]:
    """Accept dicts, Passage objects or chunk_ids from retrieve(); fill in metadata by chunk_id."""
    out = []
    for r in list(results)[:K]:
        if isinstance(r, str):
            cid = r
        elif isinstance(r, dict):
            cid = r.get("chunk_id") or (r.get("metadata") or {}).get("chunk_id")
        else:
            cid = getattr(r, "chunk_id", None)
        if not cid:
            raise ValueError(f"retrieve() returned an item without a chunk_id: {r!r}")
        out.append(passages.get(cid, {"chunk_id": cid}))
    return out


# ---------- running and reporting ----------

def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "questions": n,
        "doc_hit@5": sum(r["doc_hit"] for r in rows) / n if n else None,
        "section_hit@5": sum(r["section_hit"] for r in rows) / n if n else None,
        "mrr@5": sum(r["rr"] for r in rows) / n if n else None,
    }


def evaluate(retrieve, questions: list[dict], passages: dict[str, dict]) -> list[dict]:
    rows = []
    for q in questions:
        top = as_passages(retrieve(q["question"], k=K), passages)
        row = {**q, "top": top}
        row.update(score_question(q, top) if q["answerable"] else
                   {"doc_hit": None, "section_hit": None, "section_rank": None, "rr": None})
        rows.append(row)
    return rows


def pct(x) -> str:
    return "–" if x is None else f"{x:.0%}"


def write_reports(rows: list[dict], name: str, label: str) -> list[Path]:
    REPORTS_DIR.mkdir(exist_ok=True)
    scored = [r for r in rows if r["answerable"]]
    by_doc = defaultdict(list)
    for r in scored:
        by_doc[r["file"]].append(r)
    table = [(d, summarise(by_doc[d])) for d in sorted(by_doc)] + [("all", summarise(scored))]

    summary_csv = REPORTS_DIR / f"retrieval_{name}_summary.csv"
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["doc_id", "questions", "doc_hit@5", "section_hit@5", "mrr@5"])
        for d, s in table:
            w.writerow([d, s["questions"], f"{s['doc_hit@5']:.3f}", f"{s['section_hit@5']:.3f}",
                        f"{s['mrr@5']:.3f}"])

    results_csv = REPORTS_DIR / f"retrieval_{name}_results.csv"
    with open(results_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question_id", "file", "question", "answerable", "expected_doc_ids",
                    "expected_section", "doc_hit", "section_hit", "section_rank"]
                   + [f"top{i}" for i in range(1, K + 1)])
        for r in rows:
            top = [f"{p['chunk_id']} ({p.get('section', '?')})" for p in r["top"]]
            w.writerow([r["id"], r["file"], r["question"], "yes" if r["answerable"] else "no",
                        "; ".join(r["expected_docs"]), "; ".join(r["expected_sections"]),
                        r["doc_hit"], r["section_hit"], r["section_rank"] or ""]
                       + top + [""] * (K - len(top)))

    missed = [r for r in scored if not r["section_hit"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    md = [f"# Retrieval evaluation: {label}", "",
          f"Run {datetime.now():%Y-%m-%d %H:%M}. {len(rows)} test questions from tests/questions/, "
          f"{len(scored)} answerable. Each question is run through retrieve(question, k={K}) with no filter.", "",
          "| Document | Questions | Doc hit@5 | Section hit@5 | MRR@5 |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for d, s in table:
        name_cell = "**All**" if d == "all" else d
        md.append(f"| {name_cell} | {s['questions']} | {pct(s['doc_hit@5'])} | {pct(s['section_hit@5'])} "
                  f"| {s['mrr@5']:.2f} |")
    md += ["", "Doc hit@5: a passage from the right document is in the top 5. Section hit@5: a passage "
           "from the right section is in the top 5 (any of several listed sections counts). "
           "MRR@5: mean of 1 / rank of the first right-section passage, 0 if none in the top 5.", "",
           f"## Missed questions ({len(missed)})", ""]
    if missed:
        md += ["Right section not in the top 5.", "",
               "| Question | Expected | Right document found? | Top 5 returned |", "| --- | --- | --- | --- |"]
        for r in missed:
            got = ", ".join(f"{p['chunk_id']} ({p.get('section', '?')})" for p in r["top"])
            exp = f"{'; '.join(r['expected_docs'])} · {'; '.join(r['expected_sections'])}"
            md.append(f"| {r['id']}: {r['question']} | {exp} | {'yes' if r['doc_hit'] else 'no'} | {got} |")
    else:
        md.append("None.")
    if unanswerable:
        md += ["", f"## Unanswerable questions ({len(unanswerable)}), not scored here", ""]
        md += [f"- {r['id']}: {r['question']}" for r in unanswerable]
    report_md = REPORTS_DIR / f"retrieval_{name}.md"
    report_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return [report_md, summary_csv, results_csv]


def check_questions(questions: list[dict], passages: dict[str, dict]) -> list[str]:
    """Warn about test questions that can never be scored as a hit."""
    known_docs = set(load_documents())
    sections = defaultdict(set)
    for p in passages.values():
        sections[p["doc_id"]] |= passage_sections(p)
    warnings = []
    for q in questions:
        if not q["answerable"]:
            continue
        for d in q["expected_docs"]:
            if d not in known_docs:
                warnings.append(f"{q['file']}.csv line {q['line']}: unknown doc_id '{d}'")
        for s in q["expected_sections"]:
            if not any(norm(s) in sections[d] for d in q["expected_docs"]):
                warnings.append(f"{q['file']}.csv line {q['line']}: section '{s}' not found in any passage")
        if not q["expected_docs"] or not q["expected_sections"]:
            warnings.append(f"{q['file']}.csv line {q['line']}: expected_doc_ids or expected_section is empty")
    return warnings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--retriever", default="mock",
                    help='"mock" (BM25 stand-in) or "module:function", e.g. core.retrieval:retrieve')
    args = ap.parse_args()

    passages = load_passages()
    questions = load_questions()
    for w in check_questions(questions, passages):
        print("WARNING", w)

    if args.retriever == "mock":
        retrieve, name, label = make_mock_retriever(passages), "mock", "mock retriever (BM25 keyword search)"
    else:
        retrieve = load_retriever(args.retriever)
        name = re.sub(r"[^a-z0-9]+", "_", args.retriever.lower()).strip("_")
        label = f"retrieve() from {args.retriever}"

    rows = evaluate(retrieve, questions, passages)
    for path in write_reports(rows, name, label):
        print("Wrote", path.relative_to(ROOT))
    s = summarise([r for r in rows if r["answerable"]])
    print(f"{s['questions']} questions · doc hit@5 {pct(s['doc_hit@5'])} · "
          f"section hit@5 {pct(s['section_hit@5'])} · MRR@5 {s['mrr@5']:.2f}")


if __name__ == "__main__":
    main()
