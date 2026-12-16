# Document Q&A (Streamlit)

Upload PDFs, ask questions, and get answers grounded in the retrieved
passages with page citations.

- **UI:** Streamlit multipage app (`app.py` entry, `pages/` for Chat and Upload)
- **Embeddings:** Cloudflare Workers AI (`CF_EMBEDDING_MODEL`)
- **Answers:** Cloudflare Workers AI (`CF_LLM_MODEL`)
- **Storage:** local JSON index at `data/store.json`

The code uses only the packages listed in `requirements.txt` and the
Python standard library. `requirements.txt` is unchanged.

## Project layout

```
app.py                  Streamlit entry point (page config + navigation)
ui.py                   shared styles, citation helpers, library sidebar
pages/
  chat.py               ask questions about indexed PDFs
  upload.py             upload PDFs and manage the library
.streamlit/config.toml  Streamlit theme and client settings
rag.py                  retrieval + prompt + Cloudflare answer generation
vector_store.py         Cloudflare embeddings + local JSON store
pdf_processor.py        PDF text extraction and chunking
requirements.txt        project dependencies (unchanged)
```

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in CF_ACCOUNT_ID and CF_API_TOKEN
streamlit run app.py
```

Open http://localhost:8501. Vectors are saved in `data/store.json`.
