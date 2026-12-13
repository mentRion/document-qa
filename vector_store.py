"""Vector store (Chroma) persistence and retrieval.

Embeddings are generated locally with sentence-transformers, so indexing
and retrieval need no API key. Answers are generated separately by
Cloudflare Workers AI in rag_pipeline.py, which only sees the excerpts
returned from here.
"""
import os
import threading
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from pdf_processor import make_document_id

load_dotenv()


# Stored next to this file (not the launch directory), so the same index is
# found no matter where Streamlit is started. Override with CHROMA_PATH.
DB_PATH = Path(
    os.getenv("CHROMA_PATH")
    or Path(__file__).resolve().parent / "data" / "chroma"
)
COLLECTION_NAME = "document_chunks"

# Local embedding model; downloads once on first use, then runs offline.
# Override via EMBEDDING_MODEL in .env, e.g.
# sentence-transformers/all-MiniLM-L6-v2 (384 dims, fast, good default)
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
EMBED_BATCH_SIZE = 64

_embedding_model = None
_model_lock = threading.Lock()


def get_embedding_model() -> SentenceTransformer:
    """Load the embedding model lazily, once per process (thread-safe)."""
    global _embedding_model
    if _embedding_model is None:
        with _model_lock:
            if _embedding_model is None:
                _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def embed_texts(texts):
    embeddings = get_embedding_model().encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return embeddings.tolist()


chroma_client = chromadb.PersistentClient(path=str(DB_PATH))
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def _batch_size() -> int:
    """Largest write Chroma accepts in one call (varies by version)."""
    try:
        return int(chroma_client.get_max_batch_size())
    except Exception:
        return 5000


# list_documents() runs on every Streamlit rerun, so cache it and drop the
# cache whenever the index changes.
_documents_cache = None


def _invalidate_cache():
    global _documents_cache
    _documents_cache = None


def add_chunks(chunks: list[dict]) -> int:
    """Embed and persist chunks with their source metadata."""
    if not chunks:
        return 0

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)
    metadatas = [chunk["metadata"] for chunk in chunks]
    ids = [
        make_document_id(
            metadata["source"],
            metadata["page"],
            index,
        )
        for index, metadata in enumerate(metadatas)
    ]

    # Write in batches so large PDFs don't exceed Chroma's per-call limit.
    step = _batch_size()
    for start in range(0, len(ids), step):
        end = start + step
        collection.upsert(
            ids=ids[start:end],
            documents=texts[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end],
        )

    _invalidate_cache()
    return len(chunks)


def search_chunks(question: str, top_k: int = 5) -> list[dict]:
    """Retrieve the most relevant chunks for a question, best match first."""
    question = (question or "").strip()
    total = collection.count()
    if not question or total == 0:
        return []

    question_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [
        {
            "text": document,
            "metadata": metadata,
            "distance": distance,
        }
        for document, metadata, distance
        in zip(documents, metadatas, distances)
    ]


def list_documents() -> list[dict]:
    """List indexed documents as {source, chunks}, sorted by filename."""
    global _documents_cache
    if _documents_cache is not None:
        return _documents_cache

    total = collection.count()
    if total == 0:
        _documents_cache = []
        return _documents_cache

    # Read metadata in pages so a large index never loads in one go.
    counts: dict[str, int] = {}
    page_size = 2000
    for offset in range(0, total, page_size):
        result = collection.get(
            include=["metadatas"],
            limit=page_size,
            offset=offset,
        )
        for metadata in result.get("metadatas") or []:
            source = (metadata or {}).get("source", "Unknown")
            counts[source] = counts.get(source, 0) + 1

    _documents_cache = [
        {"source": source, "chunks": count}
        for source, count in sorted(counts.items())
    ]
    return _documents_cache


def _delete_ids(ids: list[str]) -> int:
    step = _batch_size()
    for start in range(0, len(ids), step):
        collection.delete(ids=ids[start:start + step])
    _invalidate_cache()
    return len(ids)


def delete_document(source: str) -> int:
    """Remove all chunks indexed from one uploaded PDF. Returns chunks removed."""
    result = collection.get(where={"source": source}, include=[])
    ids = result.get("ids") or []
    return _delete_ids(ids) if ids else 0


def clear_collection() -> int:
    """Remove all indexed chunks. Deletes in place (same collection object)
    so references imported elsewhere, e.g. in app.py, stay valid.
    Returns number of chunks removed."""
    if collection.count() == 0:
        return 0

    ids = collection.get(include=[]).get("ids") or []
    return _delete_ids(ids) if ids else 0