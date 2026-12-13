"""Main application entry point for Document QA."""
import os

import streamlit as st
from dotenv import load_dotenv

# Load .env BEFORE importing vector_store/rag, which read
# OPENAI_API_KEY at import time. Imports below must stay after this.
load_dotenv()

from pdf_processor import extract_pages, chunk_pages
from vector_store import add_chunks, collection, clear_collection, delete_document, list_documents
from rag import answer_question

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Document Q&A")
st.caption(
    "Ask questions about your PDFs. Answers are grounded in "
    "retrieved document excerpts and include page citations."
)

if not os.getenv("OPENAI_API_KEY"):
    st.error("Set OPENAI_API_KEY in your .env file before starting the app.")
    st.stop()


with st.sidebar:
    st.header("Upload documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Index uploaded PDFs", type="primary"):
        if not uploaded_files:
            st.warning("Upload at least one PDF.")
        else:
            total_chunks = 0

            with st.spinner("Extracting, chunking, and indexing PDFs..."):
                for uploaded_file in uploaded_files:
                    pdf_bytes = uploaded_file.getvalue()
                    pages = extract_pages(
                        pdf_bytes,
                        uploaded_file.name,
                    )

                    if not pages:
                        st.warning(
                            f"No selectable text found in {uploaded_file.name}. "
                            "It may be scanned and require OCR."
                        )
                        continue

                    chunks = chunk_pages(pages)
                    total_chunks += add_chunks(chunks)

            st.success(f"Indexed {total_chunks} chunks.")

    st.divider()
    st.metric("Chunks in vector store", collection.count())

    st.subheader("Indexed documents")
    documents = list_documents()
    if not documents:
        st.caption("No documents indexed yet.")
    else:
        for document in documents:
            col_label, col_remove = st.columns([3, 1])
            col_label.caption(f"{document['source']} — {document['chunks']} chunks")
            if col_remove.button("Remove", key=f"remove_{document['source']}"):
                removed = delete_document(document["source"])
                st.success(f"Removed {removed} chunks from {document['source']}.")
                st.rerun()
        if st.button("Remove all documents"):
            removed = clear_collection()
            st.success(f"Removed {removed} chunks. The index is empty.")
            st.rerun()

    st.caption(
        "MVP note: this local demo uses one persistent collection. "
        "Do not use it for multiple users without adding user/document isolation."
    )


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            st.markdown("**Sources**")
            for source in message["sources"]:
                st.markdown(
                    f"- `{source['file']}` — page {source['page']}"
                )

        if message.get("evidence"):
            with st.expander("View retrieved evidence"):
                for index, item in enumerate(message["evidence"], start=1):
                    metadata = item["metadata"]
                    st.markdown(
                        f"**{index}. {metadata['source']} — "
                        f"page {metadata['page']}**"
                    )
                    st.caption(
                        f"Cosine distance: {item['distance']:.4f}"
                    )
                    st.write(item["text"])


question = st.chat_input("Ask a question about your uploaded PDFs...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if collection.count() == 0:
            result = {
                "answer": "I don't know based on the uploaded documents. Please index a PDF first.",
                "sources": [],
                "evidence": [],
            }
        else:
            with st.spinner("Searching your documents..."):
                result = answer_question(question)

        st.markdown(result["answer"])

        if result["sources"]:
            st.markdown("**Sources**")
            for source in result["sources"]:
                st.markdown(
                    f"- `{source['file']}` — page {source['page']}"
                )

        if result["evidence"]:
            with st.expander("View retrieved evidence"):
                for index, item in enumerate(result["evidence"], start=1):
                    metadata = item["metadata"]
                    st.markdown(
                        f"**{index}. {metadata['source']} — "
                        f"page {metadata['page']}**"
                    )
                    st.caption(
                        f"Cosine distance: {item['distance']:.4f}"
                    )
                    st.write(item["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "evidence": result["evidence"],
    })