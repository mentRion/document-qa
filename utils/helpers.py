"""Small helpers shared by the Streamlit pages."""
import html

import streamlit as st

from vector_store import search_chunks

STARTER_QUESTIONS = [
    ("lightbulb", "Summarize the main points of these documents."),
    ("edit", "What key dates, numbers, or names are mentioned?"),
    ("notes", "Are there any risks, obligations, or open issues?"),
]


def esc(value) -> str:
    return html.escape(str(value))


@st.cache_resource(show_spinner="Loading embedding model…")
def warm_up():
    """Run one tiny search once so the first question is not slow."""
    try:
        search_chunks("warm up", top_k=1)
    except Exception:
        pass
    return True


def ask_with_retry(question: str, attempts: int = 2) -> dict:
    """Run the RAG pipeline, retrying once on an error or empty answer."""
    from rag import answer_question

    last_error = "Unknown error."
    for _ in range(attempts):
        try:
            result = answer_question(question)
            if result["answer"].strip():
                return result
            last_error = "The model returned an empty answer."
        except Exception as exc:
            last_error = str(exc)
    raise RuntimeError(last_error)
