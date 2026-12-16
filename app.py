"""Document Q&A — Streamlit entry point.

Run with:  streamlit run app.py

Pages:
- Chat: ask questions about indexed PDFs and see cited answers.
- Upload: add PDFs to the index and manage the library.

Shared styles and helpers live in ui.py. Embeddings and answers run on
Cloudflare Workers AI (vector_store.py, rag.py). The index is saved in
data/store.json.
"""
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

import ui

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

ui.apply_styles()

navigation = st.navigation(
    {
        "Pages": [
            st.Page("pages/chat.py", title="Chat", icon=":material/chat:", default=True),
            st.Page(
                "pages/upload.py",
                title="Upload",
                icon=":material/upload_file:",
            ),
        ]
    }
)
navigation.run()
