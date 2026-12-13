"""Main application entry point for Document QA.

Layout:
- Header: title and one-line explanation.
- Add PDFs: open by default when the index is empty, tucked into an
  expander once documents exist so the conversation takes centre stage.
- Conversation: starter questions, chat history, cited answers.
- Sidebar: the document library with per-document removal.

Embeddings run locally (sentence-transformers, vector_store.py). Answers
are written by Cloudflare Workers AI (rag.py) using only the
retrieved excerpts, and are shown with page citations.
"""
import html
from collections import defaultdict
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Load .env before importing local modules that read env vars at import.
# Pinned to the folder this script lives in, so it is found no matter
# which directory Streamlit was launched from.
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

from pdf_processor import extract_pages, chunk_pages
from vector_store import (
    add_chunks,
    clear_collection,
    delete_document,
    list_documents,
    collection,
    search_chunks,
    
)

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling
# Dark palette: blue-black page (#12171C), raised surfaces (#1A2128),
# soft ink (#E6EAEE), pale-blue accent (#8DB2EA), and highlighter yellow
# (#FFE27A) reserved for anything that points back to a source page.
# ---------------------------------------------------------------------------
STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');

:root {
  color-scheme: dark;
  --bg: #12171C;
  --surface: #1A2128;
  --surface-2: #202931;
  --ink: #E6EAEE;
  --muted: #98A5B1;
  --line: #2B353E;
  --accent: #8DB2EA;
  --mark: #FFE27A;
  --on-mark: #16202A;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  font-family: 'IBM Plex Sans', system-ui, -apple-system, sans-serif;
  color: var(--ink);
}
.stApp { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container {
  max-width: 820px;
  padding-top: 2.5rem;
  padding-bottom: 7rem;
}

/* Header */
.app-title {
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 600;
  font-size: 2.6rem;
  line-height: 1.1;
  letter-spacing: -0.02em;
  margin: 0 0 .4rem 0;
}
.app-sub {
  color: var(--muted);
  font-size: 1.02rem;
  line-height: 1.55;
  max-width: 34rem;
  margin: 0 0 1.6rem 0;
}

/* Sections */
.section-title {
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 600;
  font-size: 1.5rem;
  letter-spacing: -0.01em;
  margin: 2rem 0 .6rem 0;
}

/* Expander (upload) */
[data-testid="stExpander"] {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
}
[data-testid="stExpander"] summary { font-weight: 500; }

/* File uploader drop zone */
[data-testid="stFileUploaderDropzone"] {
  background: var(--surface-2);
  border: 1.5px dashed #4B6485;
  border-radius: 10px;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); }

/* Buttons */
.stButton > button {
  border-radius: 8px;
  font-weight: 500;
  border: 1px solid var(--line);
  transition: border-color .15s ease, background-color .15s ease;
}
.stButton > button:hover { border-color: var(--accent); color: var(--accent); }
.stButton > button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

/* Chat */
[data-testid="stChatMessage"] {
  background: transparent;
  border: none;
  padding: .7rem 0;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: .8rem 1rem;
  margin-top: 1.2rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
  border-left: 3px solid var(--accent);
  padding-left: 1rem;
  border-radius: 0;
}
[data-testid="stChatMessage"] p { line-height: 1.65; }
[data-testid="stChatInput"] { border-radius: 12px; }

/* Source chips */
.chips { display: flex; flex-wrap: wrap; gap: .4rem; margin: .8rem 0 .2rem 0; }
.chip {
  display: inline-flex;
  align-items: baseline;
  gap: .45rem;
  max-width: 100%;
  padding: .2rem .65rem;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--surface);
  font-size: .82rem;
  color: var(--muted);
}
.chip b {
  background: var(--mark);
  padding: 0 .35rem;
  border-radius: 4px;
  color: var(--on-mark);
  font-weight: 600;
  white-space: nowrap;
}
.chip span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* Retrieved passages */
.passage {
  border-left: 3px solid var(--mark);
  padding: .1rem 0 .1rem .9rem;
  margin: 1rem 0;
}
.passage-head {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  font-size: .82rem;
  color: var(--muted);
  margin-bottom: .3rem;
}
.passage-head b { color: var(--ink); font-weight: 600; }
.passage-text {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.04rem;
  line-height: 1.65;
}

/* Empty state */
.empty {
  background: var(--surface);
  border: 1px dashed var(--line);
  border-radius: 12px;
  padding: 1.1rem 1.25rem;
  color: var(--muted);
  line-height: 1.55;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--surface);
  border-right: 1px solid var(--line);
}
.side-title {
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 600;
  font-size: 1.3rem;
  margin: 0 0 .2rem 0;
}
.side-stats { color: var(--muted); font-size: .85rem; margin-bottom: 1rem; }
.doc-name {
  font-size: .9rem;
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.doc-meta { font-size: .78rem; color: var(--muted); }

@media (prefers-reduced-motion: reduce) {
  .stButton > button { transition: none; }
}

/* ---- Message style: teal question bubble, bordered answer panel ---- */
:root {
  --teal: #4CC2B8;
  --teal-deep: #0E6A6B;
  --teal-soft: #17383A;
}
[data-testid="stChatMessage"] {
  background: transparent;
  padding: .6rem 0;
  gap: .9rem;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
  font-size: 1rem;
  line-height: 1.7;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--teal-deep);
  border: none;
  color: #fff;
  border-radius: 8px;
  padding: .8rem 1.1rem;
  margin-top: 1.4rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p {
  color: #fff;
  font-weight: 500;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
  background: var(--surface);
  border: 1px solid var(--line);
  border-left: 1px solid var(--line);
  border-radius: 8px;
  padding: 1.1rem 1.3rem;
}

/* Sources: one chip per document with its pages */
.cites { margin-top: .9rem; padding-top: .8rem; border-top: 1px solid var(--line); }
.cites .label { color: var(--muted); font-size: .82rem; margin-bottom: .4rem; }
.cite {
  display: inline-flex;
  align-items: baseline;
  gap: .45rem;
  margin: 0 .4rem .4rem 0;
  padding: .25rem .65rem;
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 6px;
  font-size: .84rem;
}
.cite .file { font-weight: 600; word-break: break-all; }
.cite .pages { color: var(--teal); font-weight: 500; }

/* Retrieved excerpts */
.evidence-head { font-weight: 600; font-size: .92rem; margin-top: .4rem; }
.evidence-meta { color: var(--muted); font-size: .8rem; margin-bottom: .3rem; }
.evidence-text {
  font-family: 'Newsreader', Georgia, serif;
  font-size: .95rem;
  line-height: 1.65;
  padding: .6rem .9rem;
  border-left: 3px solid var(--teal-soft);
  margin-bottom: 1rem;
}
[data-testid="stChatMessage"] [data-testid="stExpander"] {
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 6px;
}
</style>
"""
st.markdown(STYLES, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
STARTER_QUESTIONS = [
    "Summarize the main points of these documents.",
    "What key dates, numbers, or names are mentioned?",
    "Are there any risks, obligations, or open issues?",
]


@st.cache_resource(show_spinner="Loading embedding model…")
def warm_up():
    """Load the embedding model once so the first question isn't slow."""
    try:
        from vector_store import search_chunks
        search_chunks("warm up", top_k=1)
    except Exception:
        pass
    return True


def ask_with_retry(question: str, attempts: int = 2) -> dict:
    """Run the RAG pipeline, retrying once on an error or empty answer."""
    from rag import answer_question  # rename if your file is rag.py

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


def esc(value) -> str:
    return html.escape(str(value))


def render_sources(sources):
    """Group cited pages per file: one chip per document."""
    if not sources:
        return
    pages_by_file = defaultdict(set)
    for source in sources:
        pages_by_file[source["file"]].add(source["page"])

    def sort_key(p):
        try:
            return (0, int(p))
        except (TypeError, ValueError):
            return (1, str(p))

    chips = []
    for file, pages in pages_by_file.items():
        label = ", ".join(esc(p) for p in sorted(pages, key=sort_key))
        noun = "page" if len(pages) == 1 else "pages"
        chips.append(
            f'<span class="cite"><span class="file">{esc(file)}</span>'
            f'<span class="pages">{noun} {label}</span></span>'
        )
    st.markdown(
        '<div class="cites"><div class="label">Sources</div>'
        + "".join(chips)
        + "</div>",
        unsafe_allow_html=True,
    )


def render_evidence(evidence, expanded=False):
    if not evidence:
        return
    with st.expander(f"Retrieved excerpts ({len(evidence)})", expanded=expanded):
        for index, item in enumerate(evidence, start=1):
            metadata = item["metadata"]
            text = " ".join(str(item["text"]).split())
            st.markdown(
                f'<div class="evidence-head">{index}. {esc(metadata["source"])}'
                f' — page {esc(metadata["page"])}</div>'
                f'<div class="evidence-meta">Cosine distance '
                f'{item["distance"]:.4f} (lower is closer)</div>'
                f'<div class="evidence-text">{esc(text)}</div>',
                unsafe_allow_html=True,
            )


def render_sources_and_evidence(message):
    render_sources(message.get("sources"))
    render_evidence(message.get("evidence"), expanded=bool(message.get("expanded")))


# One-shot confirmation messages (set before st.rerun, shown on next run).
flash = st.session_state.pop("flash", None)
if flash:
    st.toast(flash, icon="✅")

documents = list_documents()
chunk_count = collection.count()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    '<h1 class="app-title">Document Q&amp;A</h1>'
    '<p class="app-sub">Ask a question and get the passages in your PDFs '
    "that answer it best, each with its page number.</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Add PDFs: open when empty, collapsed once there is something to ask about
# ---------------------------------------------------------------------------
with st.expander(
    "Add PDFs" if documents else "Add your first PDFs",
    expanded=not documents,
):
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
        label_visibility="collapsed",
        help="Only PDFs with selectable text can be indexed. "
             "Scanned image PDFs need OCR first.",
    )

    if st.button(
        "Index PDFs",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    ):
        total_chunks = 0
        warnings = []
        progress = st.progress(0.0, text="Starting…")

        for position, uploaded_file in enumerate(uploaded_files):
            progress.progress(
                position / len(uploaded_files),
                text=f"Reading {uploaded_file.name}…",
            )
            try:
                pages = extract_pages(
                    uploaded_file.getvalue(),
                    uploaded_file.name,
                )
            except Exception as exc:  # unreadable/corrupt PDF
                warnings.append(f"{uploaded_file.name}: could not be read ({exc})")
                continue

            if not pages:
                warnings.append(
                    f"{uploaded_file.name}: no selectable text found. "
                    "This is likely a scanned PDF and needs OCR."
                )
                continue

            progress.progress(
                (position + 0.5) / len(uploaded_files),
                text=f"Indexing {uploaded_file.name}…",
            )
            total_chunks += add_chunks(chunk_pages(pages))

        progress.empty()

        for warning in warnings:
            st.warning(warning)

        if total_chunks:
            st.session_state["flash"] = f"Indexed {total_chunks} passages."
            st.rerun()
        elif not warnings:
            st.warning("Nothing was indexed.")

# ---------------------------------------------------------------------------
# Sidebar: document library
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<p class="side-title">Library</p>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="side-stats">{len(documents)} '
        f'{"document" if len(documents) == 1 else "documents"}, '
        f"{chunk_count} indexed passages</p>",
        unsafe_allow_html=True,
    )

    if not documents:
        st.markdown(
            '<div class="empty">Nothing indexed yet. Add a PDF on the main '
            "page to get started.</div>",
            unsafe_allow_html=True,
        )
    else:
        for document in documents:
            col_label, col_remove = st.columns([5, 1], vertical_alignment="center")
            col_label.markdown(
                f'<div class="doc-name" title="{esc(document["source"])}">'
                f'{esc(document["source"])}</div>'
                f'<div class="doc-meta">{document["chunks"]} passages</div>',
                unsafe_allow_html=True,
            )
            if col_remove.button(
                "✕",
                key=f"remove_{document['source']}",
                help=f"Remove {document['source']}",
            ):
                removed = delete_document(document["source"])
                st.session_state["flash"] = (
                    f"Removed {document['source']} ({removed} passages)."
                )
                st.rerun()

        st.divider()

        if st.session_state.get("confirm_clear"):
            st.warning("Remove every document from the index?")
            keep_col, clear_col = st.columns(2)
            if clear_col.button("Remove all", type="primary", use_container_width=True):
                removed = clear_collection()
                st.session_state["confirm_clear"] = False
                st.session_state["flash"] = f"Removed {removed} passages. The index is empty."
                st.rerun()
            if keep_col.button("Cancel", use_container_width=True):
                st.session_state["confirm_clear"] = False
                st.rerun()
        elif st.button("Remove all documents", use_container_width=True):
            st.session_state["confirm_clear"] = True
            st.rerun()

    if st.session_state.get("messages"):
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.caption(
        "To reset everything at once, stop the app and delete the contents "
        "of `data/chroma/`."
    )

# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------
if chunk_count > 0:
    warm_up()

st.markdown('<h2 class="section-title">Ask a question</h2>', unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

question = st.chat_input(
    "Ask about your documents…" if documents else "Add a PDF to start asking questions",
    disabled=chunk_count == 0,
)
if not question:
    question = st.session_state.pop("pending_question", None)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources_and_evidence(message)

if chunk_count == 0:
    st.markdown(
        '<div class="empty">Add a PDF above, then ask your first question here. '
        "Answers include page citations so you can check them against the "
        "source.</div>",
        unsafe_allow_html=True,
    )
elif not st.session_state.messages and not question:
    st.caption("Try one of these:")
    for index, starter in enumerate(STARTER_QUESTIONS):
        if st.button(starter, key=f"starter_{index}", use_container_width=True):
            st.session_state["pending_question"] = starter
            st.rerun()

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Reading the relevant pages…"):
                result = ask_with_retry(question)
        except Exception as exc:
            result = {
                "answer": (
                    f"Couldn't generate an answer: {exc}\n\n"
                    "Check your Cloudflare settings in .env, then ask again."
                ),
                "sources": [],
                "evidence": [],
            }

        st.markdown(result["answer"])
        render_sources_and_evidence(result)

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "evidence": result["evidence"],
        "expanded": result.get("expanded", False),
    })