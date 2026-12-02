# On-Premise Chatbot

A chatbot for Thameslink frontline staff that answers questions from four policy documents and cites its sources. Everything runs locally, with no cloud AI services.

Current step: split the four documents into passages in one shared format.

## Setup

1. Install Python 3.11.
2. Clone the repo and install the libraries:
   ```bash
   git clone https://github.com/gulsahc/on-premise-chatbot.git
   cd on-premise-chatbot
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Check that everything works: `pytest`

## Folder structure

```text
documents.yaml        # the four source documents: id, title, version (do not edit without asking)
core/schema.py        # shared passage format, used by every parser (do not edit without asking)
parsers/_template.py  # copy this to start your parser
parsers/<doc_id>.py   # one parser per document: nrct.py, atp.py, mra.py, fleet.py
data/pdfs/            # the four source PDFs
data/chunks/          # parser output: <doc_id>.jsonl (generated, committed for review)
tests/questions/      # test questions, one CSV per document: <doc_id>.csv
tools/chunk_report.py # quality report: python tools/chunk_report.py
tools/build_index.py  # builds the search index from data/chunks: python tools/build_index.py
data/index/           # the search index (generated, not committed)
core/retrieve.py      # search: the 5 passages closest to a question
reports/              # quality report output (generated, committed for review)
```

## Rules for everyone

- **Plain Python files only, no notebooks.** The pipeline imports and runs `.py` files; notebooks cannot be part of it.
- **You create one code file: `parsers/<your doc_id>.py`.** Start from `parsers/_template.py`.
- **Do not edit shared files** (`core/schema.py`, `documents.yaml`, `requirements.txt`). Need a change or a new library? Ask Visham.
- **Test questions** go in `tests/questions/<your doc_id>.csv`, using the columns in `_template.csv`.
- **Run your parser from the repo root:** `python -m parsers.<doc_id>`. It must finish without errors and write `data/chunks/<doc_id>.jsonl`.

## How to write a parser

Build every passage with `make_passage()` and save the list with `save_jsonl()`. Both come from `core/schema.py` and check the format for you.

```python
from core.schema import make_passage, save_jsonl

passages.append(make_passage(
    "nrct", len(passages) + 1,
    section="Condition 30",                  # the document's own numbering
    section_path="Part F > Condition 30",    # heading path
    page_start=22, page_end=23,
    text=passage_text,
))
save_jsonl(passages)   # writes data/chunks/nrct.jsonl
```

Agreed chunking rules:

- Split along the document's own structure; never across a heading.
- Target 100–200 words per passage, maximum about 300. Split long sections at paragraphs or sub-clauses.
- Tables: one sentence per row, `content_type="table_row"`.
- Phone numbers and emails: `content_type="contact"`.
- Optional fields (`subsection`, `operators`, `train_class`): pass them only when they apply.

### Text cleaning (done for you)

PDF text often contains characters you cannot see: control characters such as `\x07` (left behind by link icons), soft hyphens and zero-width spaces. They end up in passages and in search, so the shared format removes them:

- `make_passage()` cleans `text`, `section`, `section_path` and the optional text fields with `clean_text()`: invisible characters are removed and whitespace is normalised.
- `save_jsonl()` refuses to save a passage that still contains such characters. This catches text a parser adds **after** `make_passage()`, for example `passages[-1].text += ...`. In that case, wrap the added text in `clean_text()` (import it from `core.schema`).

This was added after reviewing the Accessible Travel Policy parser, where two contact passages contained `\x07` before “Website:”.

## Build the index

Search does not read the JSONL files directly: it searches an index of embeddings in `data/index/`. Build it once, and again whenever a file in `data/chunks/` changes.

Prerequisites:

1. The libraries from `requirements.txt` (`pip install -r requirements.txt`, includes `chromadb` and `ollama`).
2. [Ollama](https://ollama.com/download) installed and running (open the app, or run `ollama serve`).
3. The embedding model, downloaded once: `ollama pull nomic-embed-text`
4. One passage file per document in `data/chunks/` (`nrct`, `atp`, `mra`, `fleet`).

From the repo root:

```bash
python tools/build_index.py --dry-run   # optional: check the passage files only (no Ollama needed)
python tools/build_index.py             # build or rebuild the index
```

Output of a real run (Ollama 0.40.17, numbers depend on the current passage files). Embedding takes a few minutes on a laptop:

```text
Embedding 281 passages with nomic-embed-text ...
  embedded 32/281
  ...
Rebuilt index: 281 passages (atp 81, fleet 6, mra 71, nrct 123)
  location:   data/index (collection 'passages', cosine)
  embeddings: nomic-embed-text, 768 dimensions
  removed 1 folder(s) of the replaced index
```

The first build says `Built index` instead of `Rebuilt index` and has no `removed` line.

The index is a ChromaDB folder at `data/index/` with one collection, `passages`. Each entry's id is the passage's `chunk_id`, and its metadata keeps the source (document, version, section, section path, pages, content type), so every search result can be traced back to the PDF. The folder is generated, so it is in `.gitignore`: everyone builds their own.

Check that it worked: `python -m core.retrieve "What happens if my train is cancelled?"` should print 5 passages with their sources (document, section, pages). Then measure it on the test questions with `python tools/evaluate_retrieval.py --retriever core.retrieve:retrieve` (see below).

Good to know:

- Every run rebuilds the whole index from the JSONL files, so running it twice never creates duplicates, and passages removed from a file also disappear from the index.
- The script checks all files first. If a file is missing, empty or invalid, or Ollama is not running, it stops with an error that names the problem, and the existing index is left unchanged.
- Passages are embedded as `search_document: <section_path>: <text>`. If you change the embedding model, change `EMBED_MODEL` in `core/retrieve.py` and rebuild: the index and the questions must use the same model.
- ChromaDB keeps a deleted collection's folder on disk. After a rebuild the script removes the old folder, so `data/index/` holds one UUID-named folder and `chroma.sqlite3`. It only removes a folder that existed before the run, is not a symbolic link, is not used by any collection according to ChromaDB's own database, and contains only ChromaDB's vector files. Anything else in `data/index/` is left alone.

**Limitation: replacing the index is not atomic.** The new index is built as a separate collection (`passages-building`) and only then swapped in: the script deletes the old `passages` collection and renames the new one. If the script is killed in the moment between those two steps (Ctrl+C, crash, power loss), there is no `passages` collection, and search fails with `Collection 'passages' not found … Build it first`. Nothing is corrupted: to recover, run `python tools/build_index.py` again. It removes the leftover `passages-building` and builds the index from the JSONL files. For the same reason, do not search while a rebuild is running, and do not run two builds at once. If the index folder is damaged in some other way, delete `data/index/` (it is generated) and rebuild.

## Search the passages

`retrieve()` returns the 5 passages closest to a question, best first, with their source:

```python
from core.retrieve import retrieve
results = retrieve("What happens if my train is cancelled?")
# each result: chunk_id, doc_id, doc_title, section, section_path,
#              page_start, page_end, content_type, text, score
```

From the command line (`--doc` limits the search to one document):

```bash
python -m core.retrieve "Can I take a mobility scooter on the train?"
python -m core.retrieve "Can I get a refund?" --doc nrct -k 3
```

It needs Ollama running with `nomic-embed-text` (`ollama pull nomic-embed-text`) and the index in `data/index/`, built with `python tools/build_index.py`. Questions are embedded with the prefix `search_query: `; the index stores passages with `search_document: `, as nomic-embed-text expects.

Measure the search on all test questions:

```bash
python tools/evaluate_retrieval.py --retriever core.retrieve:retrieve
```

Result with the index built from the current passage files (nomic-embed-text through Ollama, 24 Nov 2026): 34 answerable questions, doc hit@5 100%, section hit@5 85%, MRR@5 0.67. Five questions missed the expected section: atp-02, fleet-05, nrct-05, nrct-06 and nrct-07. The full report is written to `reports/retrieval_core_retrieve_retrieve.md`.

## Working with Git

1. Create your own branch: `git checkout -b parser-<doc_id>` (e.g. `parser-nrct`).
2. Commit often: `git add parsers/<doc_id>.py data/chunks/<doc_id>.jsonl tests/questions/<doc_id>.csv`, then `git commit -m "..."`.
3. Push: `git push -u origin parser-<doc_id>`.
4. Open a pull request on GitHub when your parser runs. Someone else reviews it before it is merged into `main`.

Questions about Git or branches: ask in the group and we will go through it together.
