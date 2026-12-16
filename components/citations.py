"""Render answer sources and retrieved excerpts."""
from collections import defaultdict

import streamlit as st

from utils.helpers import esc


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
