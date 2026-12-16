"""Dark theme styles for the app."""
import streamlit as st

STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

:root {
  color-scheme: dark;
  --bg: #212121;
  --surface: #262626;
  --surface-2: #2F2F2F;
  --ink: #ECECEC;
  --muted: #B4B4B4;
  --faint: #8E8E8E;
  --line: #3A3A3A;
  --accent: #5AA0FF;
  --mark: #FFE27A;
  --on-mark: #16202A;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
  color: var(--ink);
}
.stApp { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stBottom"] > div { background: var(--bg); }

.block-container {
  max-width: 820px;
  padding-top: 2rem;
  padding-bottom: 7rem;
}

/* Header */
.app-title {
  font-weight: 600;
  font-size: 2rem;
  line-height: 1.15;
  letter-spacing: -0.02em;
  margin: 0 0 .4rem 0;
}
.app-sub {
  color: var(--muted);
  font-size: 1rem;
  line-height: 1.55;
  max-width: 34rem;
  margin: 0 0 1.4rem 0;
}

/* Hero: greeting + suggestions */
.hero { padding-top: 7vh; }
.hero h2 {
  font-size: 1.75rem;
  font-weight: 600;
  line-height: 1.25;
  letter-spacing: -0.01em;
  margin: 0 0 1.2rem 0;
  padding: 0;
  color: var(--ink);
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
  border: 1.5px dashed #555;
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

/* Suggestions: plain rows with an icon, no boxes */
[class*="st-key-starter_"] button {
  width: 100%;
  justify-content: flex-start;
  text-align: left;
  background: transparent;
  color: var(--muted);
  border: none;
  border-radius: 10px;
  padding: .7rem .5rem;
  font-size: 1.05rem;
  font-weight: 400;
  gap: .8rem;
}
[class*="st-key-starter_"] { width: 100%; }
[class*="st-key-starter_"] button {
  justify-content: flex-start !important;
}
[class*="st-key-starter_"] button > div,
[class*="st-key-starter_"] button [data-testid="stMarkdownContainer"],
[class*="st-key-starter_"] button p {
  justify-content: flex-start !important;
  text-align: left !important;
  margin: 0;
}
[class*="st-key-starter_"] button:hover {
  background: var(--surface-2);
  color: var(--ink);
  border: none;
}

/* Chat: no avatars; question = right-aligned bubble; answer = plain text */
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] { display: none; }
[data-testid="stChatMessage"] {
  background: transparent;
  border: none;
  padding: .5rem 0;
  gap: 0;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
  font-size: 1rem;
  line-height: 1.7;
  color: var(--ink);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--surface-2);
  border-radius: 18px;
  padding: .7rem 1.1rem;
  margin: 1.2rem 0 .4rem auto;
  width: fit-content;
  max-width: 80%;
}
[data-testid="stChatInput"] { border-radius: 12px; }

/* Sources: one chip per document with its pages */
.cites { margin-top: .9rem; padding-top: .8rem; border-top: 1px solid var(--line); }
.cites .label { color: var(--faint); font-size: .82rem; margin-bottom: .4rem; }
.cite {
  display: inline-flex;
  align-items: baseline;
  gap: .45rem;
  margin: 0 .4rem .4rem 0;
  padding: .25rem .7rem;
  background: var(--surface-2);
  border-radius: 999px;
  font-size: .84rem;
}
.cite .file { font-weight: 500; word-break: break-all; }
.cite .pages { color: var(--muted); }

/* Retrieved excerpts */
[data-testid="stChatMessage"] [data-testid="stExpander"] {
  background: transparent;
  border: 1px solid var(--line);
  border-radius: 12px;
}
[data-testid="stChatMessage"] [data-testid="stExpander"] summary,
[data-testid="stChatMessage"] [data-testid="stExpander"] summary p { color: var(--muted); }
.evidence-head { font-weight: 600; font-size: .92rem; margin-top: .4rem; }
.evidence-meta { color: var(--faint); font-size: .8rem; margin-bottom: .3rem; }
.evidence-text {
  font-size: .92rem;
  line-height: 1.65;
  color: var(--muted);
  padding: .5rem .9rem;
  border-left: 3px solid var(--line);
  margin-bottom: 1rem;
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
  background: #1A1A1A;
  border-right: 1px solid var(--line);
}
.side-title { font-weight: 600; font-size: 1.2rem; margin: 0 0 .2rem 0; }
.side-stats { color: var(--muted); font-size: .85rem; margin-bottom: 1rem; }
.doc-name {
  font-size: .9rem;
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.doc-meta { font-size: .78rem; color: var(--muted); }

.stSpinner, .stSpinner p { color: var(--muted); }

@media (max-width: 640px) {
  .hero { padding-top: 4vh; }
  .hero h2 { font-size: 1.45rem; }
  .app-title { font-size: 1.7rem; }
}
@media (prefers-reduced-motion: reduce) {
  .stButton > button { transition: none; }
}
</style>
"""


def apply_styles():
    st.markdown(STYLES, unsafe_allow_html=True)
