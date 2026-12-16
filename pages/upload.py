"""Upload page: add PDFs and manage the document library."""
import streamlit as st

from components.sidebar import render_library_sidebar, show_flash
from pdf_processor import chunk_pages, extract_pages
from vector_store import add_chunks

show_flash()
documents, chunk_count = render_library_sidebar(key_prefix="upload_page")

st.markdown(
    '<h1 class="app-title">Upload PDFs</h1>'
    '<p class="app-sub">Add PDFs to the index. Only PDFs with selectable '
    "text can be indexed; scanned image PDFs need OCR first.</p>",
    unsafe_allow_html=True,
)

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

st.markdown(
    f'<p class="side-stats">{len(documents)} '
    f'{"document" if len(documents) == 1 else "documents"}, '
    f"{chunk_count} indexed passages. Manage them in the Library sidebar.</p>",
    unsafe_allow_html=True,
)

st.page_link("pages/chat.py", label="Go to Chat", icon=":material/chat:")
