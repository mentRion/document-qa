"""Chat page: ask questions about indexed PDFs."""
import streamlit as st

from components.citations import render_sources_and_evidence
from components.sidebar import render_library_sidebar, show_flash
from utils.helpers import STARTER_QUESTIONS, ask_with_retry, warm_up

show_flash()
documents, chunk_count = render_library_sidebar(show_clear_conversation=True)

st.markdown(
    '<h1 class="app-title">Document Q&amp;A</h1>'
    '<p class="app-sub">Ask a question and get the passages in your PDFs '
    "that answer it best, each with its page number.</p>",
    unsafe_allow_html=True,
)

if chunk_count > 0:
    warm_up()

if "messages" not in st.session_state:
    st.session_state.messages = []

question = st.chat_input(
    "Ask about your documents…"
    if documents
    else "Add a PDF to start asking questions",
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
        '<div class="hero"><h2>I\u2019m your document assistant\u2014how can I help?</h2></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="empty">Add a PDF on the Upload page, then ask your first '
        "question here. Answers include page citations so you can check them "
        "against the source.</div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/upload.py", label="Go to Upload", icon=":material/upload_file:")
elif not st.session_state.messages and not question:
    st.markdown(
        '<div class="hero"><h2>I\u2019m your document assistant\u2014how can I help?</h2></div>',
        unsafe_allow_html=True,
    )
    for index, (icon, starter) in enumerate(STARTER_QUESTIONS):
        if st.button(
            starter,
            key=f"starter_{index}",
            icon=f":material/{icon}:",
            use_container_width=True,
        ):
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
