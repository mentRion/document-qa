"""Vector store for the Vercel deployment.

Embeddings are generated on Cloudflare Workers AI (CF_EMBEDDING_MODEL).
All chunks plus their vectors are kept as one JSON snapshot:

- In Vercel Blob when BLOB_READ_WRITE_TOKEN is set.
- In a local file (data/store.json) otherwise, so local development
  works without any extra setup.

This module uses only the Python standard library plus the packages
listed in requirements.txt. Cloudflare and Vercel Blob are called over
plain HTTPS.
"""
import json
import math
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from pdf_processor import make_document_id

load_dotenv()

# --- Cloudflare Workers AI embeddings ---------------------------------------
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID")
CF_API_TOKEN = os.getenv("CF_API_TOKEN")
CF_EMBEDDING_MODEL = os.getenv(
    "CF_EMBEDDING_MODEL",
    "@cf/baai/bge-base-en-v1.5",
)
CF_EMBED_BATCH_SIZE = int(os.getenv("CF_EMBED_BATCH_SIZE", "32"))

# --- Storage ----------------------------------------------------------------
# BLOB_ACCESS must match the Blob store: "public" or "private".
BLOB_ACCESS = os.getenv("BLOB_ACCESS", "public")
BLOB_PREFIX = os.getenv("BLOB_PREFIX", "document-qa/index-")
BLOB_API_URL = os.getenv("BLOB_API_URL", "https://vercel.com/api/blob")
LOCAL_STORE_PATH = Path(
    os.getenv("STORE_PATH")
    or Path(__file__).resolve().parent / "data" / "store.json"
)

_store_lock = threading.Lock()


def _http_request(url, *, method="GET", headers=None, data=None, timeout=120):
    """Send one HTTP request and return (status_code, body_bytes)."""
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers or {},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


# --- Cloudflare Workers AI embeddings ---------------------------------------
def _embed_url() -> str:
    return (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CF_ACCOUNT_ID}/ai/run/{CF_EMBEDDING_MODEL}"
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return one embedding vector per text, in the same order."""
    if not CF_ACCOUNT_ID or not CF_API_TOKEN:
        raise RuntimeError(
            "Set CF_ACCOUNT_ID and CF_API_TOKEN in the environment."
        )

    embeddings: list[list[float]] = []
    for start in range(0, len(texts), CF_EMBED_BATCH_SIZE):
        batch = texts[start:start + CF_EMBED_BATCH_SIZE]
        try:
            status, raw = _http_request(
                _embed_url(),
                method="POST",
                headers={
                    "Authorization": f"Bearer {CF_API_TOKEN}",
                    "Content-Type": "application/json",
                },
                data=json.dumps({"text": batch}).encode("utf-8"),
                timeout=120,
            )
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(
                f"Could not reach Cloudflare Workers AI: {exc}"
            ) from exc

        try:
            data = json.loads(raw.decode("utf-8"))
        except ValueError:
            raise RuntimeError(
                f"Cloudflare returned non-JSON (HTTP {status})."
            )

        if not (200 <= status < 300) or data.get("success") is False:
            raise RuntimeError(
                f"Cloudflare embedding error (HTTP {status}): "
                f"{json.dumps(data.get('errors', data))[:300]}"
            )

        vectors = (data.get("result") or {}).get("data")
        if not isinstance(vectors, list) or len(vectors) != len(batch):
            raise RuntimeError("Unexpected embedding response from Cloudflare.")
        embeddings.extend(vectors)

    return embeddings


# --- Persistence ------------------------------------------------------------
def _use_blob() -> bool:
    """True when the app runs with a Vercel Blob token."""
    return bool(os.getenv("BLOB_READ_WRITE_TOKEN"))


def _blob_request(method, path="", params=None, body=None, headers=None):
    """Call the Vercel Blob HTTP API and return the response bytes."""
    url = BLOB_API_URL.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)

    request_headers = {
        "Authorization": f"Bearer {os.getenv('BLOB_READ_WRITE_TOKEN', '')}",
        "x-api-version": "12",
    }
    if headers:
        request_headers.update(headers)

    status, raw = _http_request(
        url,
        method=method,
        headers=request_headers,
        data=body,
        timeout=60,
    )
    if not (200 <= status < 300):
        raise RuntimeError(
            f"Vercel Blob error (HTTP {status}): "
            f"{raw.decode('utf-8', 'replace')[:300]}"
        )
    return raw


def _blob_list_snapshots() -> list[dict]:
    """List all snapshot blobs under BLOB_PREFIX."""
    snapshots: list[dict] = []
    cursor = None
    while True:
        params = {"limit": "1000", "prefix": BLOB_PREFIX}
        if cursor:
            params["cursor"] = cursor
        raw = _blob_request("GET", params=params)
        data = json.loads(raw.decode("utf-8"))
        snapshots.extend(data.get("blobs") or [])
        if not data.get("hasMore"):
            break
        cursor = data.get("cursor")
        if not cursor:
            break
    return snapshots


def _load_chunks() -> list[dict]:
    if _use_blob():
        try:
            snapshots = _blob_list_snapshots()
        except Exception:
            snapshots = []
        if not snapshots:
            return []
        # Each save writes a new snapshot, so the newest one is current.
        latest = max(
            snapshots,
            key=lambda item: item.get("uploadedAt") or "",
        )
        status, raw = _http_request(
            latest["url"],
            headers={
                "Authorization": f"Bearer {os.getenv('BLOB_READ_WRITE_TOKEN', '')}",
            },
            timeout=60,
        )
        if not (200 <= status < 300):
            raise RuntimeError(
                f"Could not download the index snapshot (HTTP {status})."
            )
        data = json.loads(raw.decode("utf-8"))
        return data.get("chunks") or []

    if not LOCAL_STORE_PATH.exists():
        return []
    data = json.loads(LOCAL_STORE_PATH.read_text(encoding="utf-8"))
    return data.get("chunks") or []


def _save_chunks(chunks: list[dict]) -> None:
    payload = json.dumps(
        {"chunks": chunks},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    if _use_blob():
        try:
            old_snapshots = _blob_list_snapshots()
        except Exception:
            old_snapshots = []

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        pathname = f"{BLOB_PREFIX}{stamp}-{uuid.uuid4().hex[:8]}.json"
        _blob_request(
            "PUT",
            params={"pathname": pathname},
            body=payload,
            headers={
                "Content-Type": "application/json",
                "x-vercel-blob-access": BLOB_ACCESS,
                "x-add-random-suffix": "0",
                "x-allow-overwrite": "0",
                "x-content-type": "application/json",
            },
        )
        old_urls = [
            item["url"] for item in old_snapshots if item.get("url")
        ]
        if old_urls:
            _blob_request(
                "POST",
                "/delete",
                body=json.dumps({"urls": old_urls}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
        return

    LOCAL_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_STORE_PATH.write_bytes(payload)


def _cosine_distance(a, b) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    return 1.0 - dot / math.sqrt(norm_a * norm_b)


# --- Public API (same names the rest of the app uses) -----------------------
def add_chunks(chunks: list[dict]) -> int:
    """Embed and persist chunks with their source metadata."""
    if not chunks:
        return 0

    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    embeddings = embed_texts(texts)

    new_records = [
        {
            "id": make_document_id(
                metadata["source"],
                metadata["page"],
                index,
            ),
            "text": text,
            "metadata": metadata,
            "embedding": embedding,
        }
        for index, (text, metadata, embedding)
        in enumerate(zip(texts, metadatas, embeddings))
    ]

    with _store_lock:
        existing = _load_chunks()
        # Re-indexing a file replaces its previous chunks.
        sources = {metadata["source"] for metadata in metadatas}
        kept = [
            chunk for chunk in existing
            if (chunk.get("metadata") or {}).get("source") not in sources
        ]
        _save_chunks(kept + new_records)

    return len(chunks)


def search_chunks(question: str, top_k: int = 5) -> list[dict]:
    """Retrieve the most relevant chunks for a question, best match first."""
    question = (question or "").strip()
    if not question:
        return []

    chunks = _load_chunks()
    if not chunks:
        return []

    question_embedding = embed_texts([question])[0]
    scored = [
        {
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "distance": _cosine_distance(
                question_embedding, chunk["embedding"]
            ),
        }
        for chunk in chunks
    ]
    scored.sort(key=lambda item: item["distance"])
    return scored[:top_k]


def list_documents() -> list[dict]:
    """List indexed documents as {source, chunks}, sorted by filename."""
    counts: dict[str, int] = {}
    for chunk in _load_chunks():
        metadata = chunk.get("metadata") or {}
        source = metadata.get("source", "Unknown")
        counts[source] = counts.get(source, 0) + 1

    return [
        {"source": source, "chunks": count}
        for source, count in sorted(counts.items())
    ]


def count_chunks() -> int:
    return len(_load_chunks())


def delete_document(source: str) -> int:
    """Remove all chunks indexed from one uploaded PDF. Returns chunks removed."""
    with _store_lock:
        chunks = _load_chunks()
        kept = [
            chunk for chunk in chunks
            if (chunk.get("metadata") or {}).get("source") != source
        ]
        removed = len(chunks) - len(kept)
        if removed:
            _save_chunks(kept)
    return removed


def clear_collection() -> int:
    """Remove all indexed chunks. Returns number of chunks removed."""
    with _store_lock:
        chunks = _load_chunks()
        if not chunks:
            return 0
        _save_chunks([])
    return len(chunks)
