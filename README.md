# Policy search: exploration copy

My personal copy of Team 4's on-premise chatbot repository, used to explore the
search screen I built for the live demo. The team repository is
[gulsahc/on-premise-chatbot](https://github.com/gulsahc/on-premise-chatbot); its
own README is in [README_team.md](README_team.md).

Snapshot: team branch `search-screen` at `a998107` (main after PR #21, plus my
search screen from PR #22), with `streamlit` added to `requirements.txt` as in
PR #24. 258 passages from four policy documents.

## Two ways to run the screen

| | Search | Runs on |
| --- | --- | --- |
| `app.py` | Meaning-based: nomic-embed-text in Ollama + local ChromaDB index (as in the team demo) | Your own computer only |
| `explore/streamlit_app.py` | Keyword search (BM25) over the same passages | Streamlit Community Cloud, or your computer without Ollama |

The screen is identical; only the search behind it differs, so results can differ.

### Hosted preview (Streamlit Community Cloud)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. **Create app** → **Deploy a public app from GitHub**, then choose:
   - Repository: this repository
   - Branch: `main`
   - Main file path: `explore/streamlit_app.py`
3. **Advanced settings** → Python version **3.11**. No secrets are needed.
4. Deploy. Streamlit installs `explore/requirements.txt` (streamlit and pyyaml only).

### On your own computer

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run explore/streamlit_app.py   # keyword preview, no Ollama needed

# the real thing, as in the demo:
ollama pull nomic-embed-text             # Ollama installed and running
python tools/build_index.py              # builds data/index (about a minute)
streamlit run app.py
```

Tests: `python -m pytest` (63 tests).

## What the screen does and does not do

- Shows the 5 passages closest to a question, each with document, section and page.
- Does **not** write answers yet: cited answers from a local language model are the next sprint.
- For questions no document answers, it still shows 5 related passages; saying
  "this is not in the documents" belongs to the answer step.
