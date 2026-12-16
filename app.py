"""Document Q&A — Streamlit entry point.

Run with:  streamlit run app.py

Layout (Streamlit template structure):
- .streamlit/config.toml  theme and client settings
- pages/                 Chat and Upload pages
- components/            styles, citations, sidebar
- utils/                 shared helpers

Embeddings and answers run on Cloudflare Workers AI (vector_store.py,
rag.py). The index is saved in data/store.json.
"""
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from components.styles import apply_styles

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

apply_styles()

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
