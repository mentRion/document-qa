"""WSGI entry point for the Vercel deployment.

Vercel detects the WSGI callable ``app`` in this file and runs it as one
Python Function. Static files live in public/ and are served by Vercel
(and by this app when you run it locally).

Routes:
    GET    /api/documents             list indexed documents
    POST   /api/documents             upload + index one PDF (multipart "file")
    DELETE /api/documents/<source>    remove one document
    DELETE /api/documents             remove all documents
    POST   /api/ask                   answer a question from indexed documents

This file uses only the Python standard library and the packages listed
in requirements.txt.

Run locally:  python app.py   (http://localhost:5000)
"""
import json
import os
import sys
from email.parser import BytesParser
from email.policy import default as email_policy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from pdf_processor import chunk_pages, extract_pages
from vector_store import (
    add_chunks,
    clear_collection,
    count_chunks,
    delete_document,
    list_documents,
)

TOP_K = int(os.getenv("TOP_K", "4"))

# Vercel limits function request bodies to 4.5 MB. Leave room for the
# multipart wrapper so the PDF itself stays under the platform limit.
MAX_UPLOAD_BYTES = 4 * 1024 * 1024

STATIC_DIR = ROOT / "public"
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def _json_response(start_response, payload, status="200 OK"):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    start_response(status, [
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ])
    return [body]


def _file_response(start_response, file_path, status="200 OK"):
    body = file_path.read_bytes()
    content_type = STATIC_TYPES.get(
        file_path.suffix.lower(), "application/octet-stream"
    )
    start_response(status, [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
    ])
    return [body]


def _library_payload() -> dict:
    return {
        "documents": list_documents(),
        "chunks": count_chunks(),
    }


def _parse_pdf_upload(content_type: str, body: bytes):
    """Return (filename, pdf_bytes) for the multipart field named "file"."""
    raw = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n"
    ).encode("utf-8") + body
    message = BytesParser(policy=email_policy).parsebytes(raw)
    if not message.is_multipart():
        return None, None

    for part in message.iter_parts():
        if part.get_param("name", header="content-disposition") != "file":
            continue
        filename = part.get_filename()
        if not filename:
            return None, None
        return filename, part.get_payload(decode=True) or b""
    return None, None


def _handle_documents(method, environ, start_response, path):
    if method == "GET":
        return _json_response(start_response, _library_payload())

    if method == "DELETE":
        if path == "/api/documents":
            removed = clear_collection()
        else:
            source = path[len("/api/documents/"):]
            removed = delete_document(source)
        payload = _library_payload()
        payload["removed"] = removed
        return _json_response(start_response, payload)

    if method == "POST":
        content_type = environ.get("CONTENT_TYPE", "")
        filename, file_bytes = _parse_pdf_upload(content_type, body_bytes(environ))
        if not filename:
            return _json_response(
                start_response,
                {"error": "No file was uploaded."},
                "400 Bad Request",
            )
        if not filename.lower().endswith(".pdf"):
            return _json_response(
                start_response,
                {"error": "Only PDF files are supported."},
                "400 Bad Request",
            )

        try:
            pages = extract_pages(file_bytes, filename)
        except Exception as exc:
            return _json_response(
                start_response,
                {"error": f"Could not read the PDF ({exc})."},
                "422 Unprocessable Entity",
            )

        if not pages:
            return _json_response(
                start_response,
                {"error": "No selectable text found. This is likely a scanned "
                          "PDF and needs OCR."},
                "422 Unprocessable Entity",
            )

        try:
            indexed = add_chunks(chunk_pages(pages))
        except Exception as exc:
            return _json_response(
                start_response,
                {"error": f"Indexing failed: {exc}"},
                "502 Bad Gateway",
            )

        payload = _library_payload()
        payload["indexed"] = indexed
        return _json_response(start_response, payload)

    return _json_response(
        start_response,
        {"error": "Method not allowed."},
        "405 Method Not Allowed",
    )


def _handle_ask(environ, start_response):
    try:
        raw = body_bytes(environ)
        body = json.loads(raw.decode("utf-8")) if raw else {}
    except (ValueError, UnicodeDecodeError):
        body = {}
    if not isinstance(body, dict):
        body = {}

    question = (body.get("question") or "").strip()
    if not question:
        return _json_response(
            start_response,
            {"error": "Question is empty."},
            "400 Bad Request",
        )

    from rag import answer_question

    last_error = "Unknown error."
    for _ in range(2):  # retry once on error or empty answer
        try:
            result = answer_question(question, top_k=TOP_K)
            if result["answer"].strip():
                return _json_response(start_response, {
                    "answer": result["answer"],
                    "sources": result.get("sources") or [],
                    "evidence": result.get("evidence") or [],
                })
            last_error = "The model returned an empty answer."
        except Exception as exc:
            last_error = str(exc)

    return _json_response(
        start_response,
        {"error": last_error},
        "502 Bad Gateway",
    )


def body_bytes(environ) -> bytes:
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError:
        length = 0
    if length <= 0:
        return b""
    return environ["wsgi.input"].read(length)


def app(environ, start_response):
    method = environ.get("REQUEST_METHOD", "GET").upper()
    path = environ.get("PATH_INFO", "/") or "/"

    try:
        # Reject oversized uploads before reading the body.
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            length = 0
        if method == "POST" and path == "/api/documents" \
                and length > MAX_UPLOAD_BYTES:
            return _json_response(
                start_response,
                {"error": "The PDF is too large. Vercel limits request bodies "
                          "to 4.5 MB, so keep each PDF under about 4 MB."},
                "413 Payload Too Large",
            )

        if path == "/api/documents" or path.startswith("/api/documents/"):
            return _handle_documents(method, environ, start_response, path)

        if path == "/api/ask":
            if method != "POST":
                return _json_response(
                    start_response,
                    {"error": "Method not allowed."},
                    "405 Method Not Allowed",
                )
            return _handle_ask(environ, start_response)

        if method not in ("GET", "HEAD"):
            return _json_response(
                start_response,
                {"error": "Method not allowed."},
                "405 Method Not Allowed",
            )

        # Static files for local development. On Vercel the CDN serves
        # public/ and only /api/* reaches this function.
        relative = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (STATIC_DIR / relative).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) \
                or not target.is_file():
            body = b"Not found"
            start_response("404 Not Found", [
                ("Content-Type", "text/plain; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ])
            return [body]
        return _file_response(start_response, target)

    except Exception as exc:
        return _json_response(
            start_response,
            {"error": f"Server error: {exc}"},
            "500 Internal Server Error",
        )


if __name__ == "__main__":
    from wsgiref.simple_server import make_server

    with make_server("127.0.0.1", 5000, app) as server:
        print("Serving on http://127.0.0.1:5000")
        server.serve_forever()
