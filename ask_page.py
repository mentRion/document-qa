"""Document Q&A — ask-only interface (redesigned).

Ask questions about documents already indexed in the vector store
(data/chroma/). Answers are grounded in retrieved excerpts and cite pages.
Embeddings (sentence-transformers) and generation (local Ollama) run on
this machine. rag.py is imported lazily so an Ollama/import problem can
never blank the page.
"""
import html
from collections import defaultdict

import streamlit as st
from dotenv import load_dotenv

# Load .env before importing local modules that read env vars at import.
load_dotenv()

from vector_store import (
    add_chunks,
    collection,
    clear_collection,
    delete_document,
    list_documents,
    search_chunks,
    
)

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
# Dark palette: night #0F1B1E, surface #16262A, rule #283C40,
# ink #E6EEEE, slate #93A9AD, teal accent #4CC2B8 (deep teal #0E6A6B).
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

:root {
  --ink: #E6EEEE;
  --teal: #4CC2B8;
  --teal-deep: #0E6A6B;
  --teal-soft: #17383A;
  --mist: #0F1B1E;
  --surface: #16262A;
  --rule: #283C40;
  --slate: #93A9AD;
}

html { color-scheme: dark; }
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--mist);
  color: var(--ink);
  font-family: 'Inter', system-ui, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container {
  max-width: 760px;
  padding-top: 2.5rem;
  padding-bottom: 7rem;
}

/* Masthead */
.masthead h1 {
  font-family: 'Fraunces', Georgia, serif;
  font-weight: 600;
  font-size: 2.4rem;
  line-height: 1.15;
  letter-spacing: -0.01em;
  margin: 0 0 .5rem 0;
  padding: 0;
  color: var(--ink);
}
.masthead p {
  color: var(--slate);
  font-size: 1rem;
  line-height: 1.6;
  max-width: 60ch;
  margin: 0;
}

/* Library: the indexed documents */
.library {
  margin: 1.6rem 0 1.2rem 0;
  padding: 1rem 1.2rem;
  background: var(--surface);
  border: 1px solid var(--rule);
  border-left: 4px solid var(--teal);
  border-radius: 6px;
}
.library .title {
  font-weight: 600;
  font-size: .95rem;
  margin-bottom: .55rem;
}
.doc-pill {
  display: inline-block;
  margin: 0 .4rem .4rem 0;
  padding: .25rem .65rem;
  background: var(--teal-soft);
  color: var(--teal);
  border-radius: 999px;
  font-size: .85rem;
  font-weight: 500;
  word-break: break-all;
}
.library .hint { color: var(--slate); font-size: .88rem; margin-top: .2rem; }

/* Empty state */
.empty {
  padding: 1.4rem 1.4rem;
  background: var(--surface);
  border: 1px dashed var(--rule);
  border-radius: 6px;
  color: var(--slate);
  line-height: 1.6;
}
.empty code { color: var(--teal); }

/* Suggested questions */
.section-label {
  color: var(--slate);
  font-size: .88rem;
  font-weight: 500;
  margin: 1.4rem 0 .5rem 0;
}
.stButton > button {
  width: 100%;
  text-align: left;
  justify-content: flex-start;
  background: var(--surface);
  color: var(--ink);
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: .7rem .9rem;
  font-size: .92rem;
  font-weight: 400;
  line-height: 1.4;
  transition: border-color .15s ease, background .15s ease;
}
.stButton > button:hover {
  border-color: var(--teal);
  background: var(--surface);
  color: var(--teal);
}
.stButton > button:focus-visible {
  outline: 2px solid var(--teal);
  outline-offset: 2px;
}

/* Chat */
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
/* user question: right-weighted pill; assistant: white answer panel */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--teal-deep);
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
  border: 1px solid var(--rule);
  border-radius: 8px;
  padding: 1.1rem 1.3rem;
}

/* Citations */
.cites { margin-top: .9rem; padding-top: .8rem; border-top: 1px solid var(--rule); }
.cites .label { color: var(--slate); font-size: .82rem; margin-bottom: .4rem; }
.cite {
  display: inline-flex;
  align-items: baseline;
  gap: .45rem;
  margin: 0 .4rem .4rem 0;
  padding: .25rem .65rem;
  background: var(--mist);
  border: 1px solid var(--rule);
  border-radius: 6px;
  font-size: .84rem;
}
.cite .file { font-weight: 600; word-break: break-all; }
.cite .pages { color: var(--teal); font-weight: 500; }

/* Evidence expander */
[data-testid="stExpander"] {
  border: 1px solid var(--rule);
  border-radius: 6px;
  background: var(--mist);
}
.evidence-head { font-weight: 600; font-size: .92rem; margin-top: .4rem; }
.evidence-meta { color: var(--slate); font-size: .8rem; margin-bottom: .3rem; }
.evidence-text {
  font-family: 'Fraunces', Georgia, serif;
  font-size: .95rem;
  line-height: 1.65;
  padding: .6rem .9rem;
  border-left: 3px solid var(--teal-soft);
  margin-bottom: 1rem;
}

/* Input */
[data-testid="stChatInput"] {
  border: 1px solid var(--rule);
  border-radius: 8px;
  background: var(--surface);
}
[data-testid="stChatInput"]:focus-within { border-color: var(--teal); }
[data-testid="stBottom"] > div { background: var(--mist); }
[data-testid="stChatInput"] textarea { color: var(--ink); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color: var(--ink); }
.stSpinner, .stSpinner p { color: var(--slate); }
.stMarkdown a { color: var(--teal); }

@media (max-width: 640px) {
  .masthead h1 { font-size: 1.9rem; }
  .block-container { padding-top: 1.5rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
SUGGESTIONS = [
    "What are the main findings of this document?",
    "Summarize the key conclusions in a few sentences.",
    "What risks or limitations does it describe?",
    "What does it recommend?",
]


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


def render_evidence(evidence):
    if not evidence:
        return
    with st.expander(f"Retrieved excerpts ({len(evidence)})"):
        for index, item in enumerate(evidence, start=1):
            metadata = item["metadata"]
            st.markdown(
                f'<div class="evidence-head">{index}. {esc(metadata["source"])}'
                f' — page {esc(metadata["page"])}</div>'
                f'<div class="evidence-meta">Cosine distance '
                f'{item["distance"]:.4f} (lower is closer)</div>'
                f'<div class="evidence-text">{esc(item["text"])}</div>',
                unsafe_allow_html=True,
            )


def render_sources_and_evidence(message):
    render_sources(message.get("sources"))
    render_evidence(message.get("evidence"))


# ---------------------------------------------------------------------------
# Masthead
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="masthead">
  <h1>Ask your documents</h1>
  <p>Get answers drawn directly from your indexed files, with the page
  number for every source so you can check the original.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

has_documents = collection.count() > 0
indexed = list_documents() if has_documents else []

# ---------------------------------------------------------------------------
# Library panel / empty state
# ---------------------------------------------------------------------------
if has_documents:
    pills = "".join(f'<span class="doc-pill">{esc(d["source"])}</span>' for d in indexed)
    st.markdown(
        f"""
<div class="library">
  <div class="title">Ready to answer questions about</div>
  {pills}
  <div class="hint">Answers use only these documents. If the answer isn't in
  them, you'll be told so.</div>
</div>
""",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
<div class="empty">
  <strong>No documents are indexed yet.</strong><br>
  Add a document with the upload app (<code>app_upload_backup.py</code>),
  then come back here to ask your first question.
</div>
""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Suggested questions (only before the first question)
# ---------------------------------------------------------------------------
if has_documents and not st.session_state.messages:
    st.markdown('<div class="section-label">Try asking</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, text in enumerate(SUGGESTIONS):
        if cols[i % 2].button(text, key=f"suggestion_{i}"):
            st.session_state.pending_question = text
            st.rerun()

# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources_and_evidence(message)

if st.session_state.messages:
    if st.button("Clear conversation", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
typed = st.chat_input(
    "Ask a question about your documents…",
    disabled=not has_documents,
)
question = typed or st.session_state.pending_question
st.session_state.pending_question = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            # Imported here, not at startup, so an Ollama/import
            # problem can never blank the page.
            from rag import answer_question

            with st.spinner("Reading the relevant pages…"):
                result = answer_question(question)
        except Exception as exc:
            result = {
                "answer": (
                    f"Couldn't generate an answer: {exc}\n\n"
                    "Check that Ollama is running, then ask again."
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
    })