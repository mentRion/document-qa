"""Sidebar: document library controls and one-shot flash toast."""
import streamlit as st

from utils.helpers import esc
from vector_store import (
    clear_collection,
    count_chunks,
    delete_document,
    list_documents,
)


def show_flash():
    """Show a one-shot toast saved in session_state before st.rerun."""
    flash = st.session_state.pop("flash", None)
    if flash:
        st.toast(flash, icon="✅")


def render_library_sidebar(key_prefix="side", show_clear_conversation=False):
    """Render the document library controls in the sidebar."""
    documents = list_documents()
    chunk_count = count_chunks()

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
                '<div class="empty">Nothing indexed yet. Add a PDF on the '
                "Upload page to get started.</div>",
                unsafe_allow_html=True,
            )
        else:
            for document in documents:
                col_label, col_remove = st.columns(
                    [5, 1], vertical_alignment="center"
                )
                col_label.markdown(
                    f'<div class="doc-name" title="{esc(document["source"])}">'
                    f'{esc(document["source"])}</div>'
                    f'<div class="doc-meta">{document["chunks"]} passages</div>',
                    unsafe_allow_html=True,
                )
                if col_remove.button(
                    "✕",
                    key=f"{key_prefix}_remove_{document['source']}",
                    help=f"Remove {document['source']}",
                ):
                    removed = delete_document(document["source"])
                    st.session_state["flash"] = (
                        f"Removed {document['source']} ({removed} passages)."
                    )
                    st.rerun()

            st.divider()

            confirm_key = f"{key_prefix}_confirm_clear"
            if st.session_state.get(confirm_key):
                st.warning("Remove every document from the index?")
                keep_col, clear_col = st.columns(2)
                if clear_col.button(
                    "Remove all",
                    type="primary",
                    use_container_width=True,
                    key=f"{key_prefix}_confirm_remove_all",
                ):
                    removed = clear_collection()
                    st.session_state[confirm_key] = False
                    st.session_state["flash"] = (
                        f"Removed {removed} passages. The index is empty."
                    )
                    st.rerun()
                if keep_col.button(
                    "Cancel",
                    use_container_width=True,
                    key=f"{key_prefix}_cancel_remove_all",
                ):
                    st.session_state[confirm_key] = False
                    st.rerun()
            elif st.button(
                "Remove all documents",
                use_container_width=True,
                key=f"{key_prefix}_remove_all",
            ):
                st.session_state[confirm_key] = True
                st.rerun()

        if show_clear_conversation and st.session_state.get("messages"):
            if st.button(
                "Clear conversation",
                use_container_width=True,
                key=f"{key_prefix}_clear_conversation",
            ):
                st.session_state.messages = []
                st.rerun()

        st.caption(
            "To reset everything at once, stop the app and delete "
            "`data/store.json`."
        )

    return documents, chunk_count
