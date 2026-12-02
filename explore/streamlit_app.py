"""Hosted preview of the search screen, for exploring it on Streamlit Community Cloud.

The team's app.py searches with Ollama and a local ChromaDB index, which a cloud
host cannot run. This entry point runs the same app.py, but replaces retrieve()
with the keyword search (BM25) from tools/evaluate_retrieval.py over the 258
passages in data/chunks. The screen is the same; the results can differ from the
real, meaning-based search used in the team demo.

Locally, from the repo root:  streamlit run explore/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from core import retrieve as search_index  # noqa: E402
from tools.evaluate_retrieval import load_passages, make_mock_retriever  # noqa: E402


@st.cache_resource
def keyword_search():
    """Build the keyword index once per server, not on every question."""
    return make_mock_retriever(load_passages())


def keyword_retrieve(question, k=search_index.K, where=None):
    return [dict(p, score=0.0) for p in keyword_search()(question, k)]


search_index.retrieve = keyword_retrieve

import app  # noqa: E402

app.main()
st.sidebar.info(
    "**Preview with keyword search.** The team demo uses meaning-based search "
    "(nomic-embed-text in Ollama) on a local index, which cannot run here, "
    "so results can differ. Passages: 258, as of 28 Nov 2026."
)
