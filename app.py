"""Search screen for frontline staff: type a question, see the 5 closest passages with their sources.

Run from the repo root:

    streamlit run app.py

Needs the same setup as core/retrieve.py: Ollama running with nomic-embed-text,
and the index built with python tools/build_index.py.

This screen only searches. It shows the passages that an answer will be written
from later, each with its document, section and page, so staff can check the source.
"""
from __future__ import annotations

import streamlit as st

from core import retrieve as search_index

# Shown as buttons under the search box. Change these to the agreed demo questions.
EXAMPLES = [
    "What are the size limits for a mobility scooter, and are scooters accepted on Great Northern Class 717?",
    "What happens if my train is cancelled?",
    "A passenger needs help at an unstaffed station. What can they do?",
]

CONTENT_LABELS = {"table_row": "Table row", "contact": "Contact details"}


def page_label(result: dict) -> str:
    """'p. 6' for one page, 'pp. 23–24' for a range."""
    start, end = result.get("page_start"), result.get("page_end")
    if start is None:
        return "page unknown"
    if end is None or end == start:
        return f"p. {start}"
    return f"pp. {start}–{end}"


def source_line(result: dict) -> str:
    """Section and page, plus the passage type when it is not plain text."""
    parts = [f"Section: {result.get('section') or 'unknown'}", page_label(result)]
    label = CONTENT_LABELS.get(result.get("content_type"))
    if label:
        parts.append(label)
    return " · ".join(parts)


def explain_error(error: Exception) -> tuple[str, str]:
    """A short message for staff, and the fix for whoever runs the demo."""
    if isinstance(error, search_index.IndexNotFoundError):
        return ("The search index has not been built on this computer.",
                "Build it from the repo root: `python tools/build_index.py`")
    text = str(error).lower()
    if "connect" in text or isinstance(error, ConnectionError):
        return ("The search service (Ollama) is not running.",
                "Start the Ollama app, or run `ollama serve`, then search again.")
    if "not found" in text and "model" in text:
        return ("The embedding model is not installed.",
                f"Download it once: `ollama pull {search_index.EMBED_MODEL}`")
    return ("The search failed.", f"Error: `{error}`")


def use_example(question: str) -> None:
    st.session_state.question = question


def show_result(rank: int, result: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**{rank} · {result.get('doc_title') or result.get('doc_id')}**")
        st.caption(source_line(result))
        st.write(result.get("text", ""))


def main() -> None:
    st.set_page_config(page_title="Policy search", page_icon="🚆", layout="centered")
    st.title("Policy search")
    st.caption("Searches the four GTR and National Rail policy documents on this computer. "
               "Shows the 5 closest passages with document, section and page.")

    question = st.text_input("Your question", key="question",
                             placeholder="e.g. Can a passenger take a mobility scooter on a Class 717?")
    st.caption("Examples")
    for i, example in enumerate(EXAMPLES):
        st.button(example, key=f"example-{i}", on_click=use_example, args=(example,))

    question = (question or "").strip()
    if not question:
        return

    try:
        with st.spinner("Searching …"):
            results = search_index.retrieve(question, k=search_index.K)
    except Exception as error:  # show every failure on screen instead of a stack trace
        message, fix = explain_error(error)
        st.error(message)
        st.info(fix)
        return

    if not results:
        st.warning("No passages found. Check that the index contains all four documents.")
        return
    st.subheader(f"{len(results)} closest passages")
    for rank, result in enumerate(results, start=1):
        show_result(rank, result)


if __name__ == "__main__":
    main()
