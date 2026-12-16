# Document Q&A (Vercel)

Upload PDFs, ask questions, and get answers grounded in the retrieved
passages with page citations.

- **UI:** static single-page app in `public/`
- **API:** one WSGI app in `app.py` (standard library `http.server` /
  WSGI), run as a Vercel Function
- **Embeddings:** Cloudflare Workers AI (`CF_EMBEDDING_MODEL`)
- **Answers:** Cloudflare Workers AI (`CF_LLM_MODEL`)
- **Storage:** Vercel Blob when deployed (local `data/store.json` in dev)

The code uses only the packages listed in `requirements.txt` and the
Python standard library. `requirements.txt` is unchanged.

## Project layout

```
app.py              WSGI API + static files for local dev
public/             index.html, styles.css, app.js
rag.py              retrieval + prompt + Cloudflare answer generation
vector_store.py     Cloudflare embeddings + Blob/local JSON store
pdf_processor.py    PDF text extraction and chunking
vercel.json         Vercel function config (maxDuration 60s)
requirements.txt    project dependencies (unchanged)
```

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in CF_ACCOUNT_ID and CF_API_TOKEN
python app.py
```

Open http://localhost:5000. Without a Blob store, vectors are saved in
`data/store.json`.

## Deploy to Vercel

1. Push the repo to GitHub and import it at https://vercel.com/new
   (or run `vercel` from the project folder).
2. In **Project Settings → Environment Variables**, add:
   - `CF_ACCOUNT_ID`
   - `CF_API_TOKEN`
   - `CF_EMBEDDING_MODEL` (default `@cf/baai/bge-base-en-v1.5`)
   - `CF_LLM_MODEL` (default `@cf/openai/gpt-oss-20b`)
   - `MAX_COSINE_DISTANCE`, `TOP_K`
3. In the project's **Storage** tab, create a **Blob** store and connect
   it to the project. Vercel adds `BLOB_READ_WRITE_TOKEN` automatically.
   Set `BLOB_ACCESS` to `public` or `private` to match the store type
   (default `public`).
4. Deploy. Vercel detects the WSGI app in `app.py` and serves `public/`
   from the CDN. Requests to `/api/*` go to the function.

## Limits on Vercel

- Request body limit is **4.5 MB**, so each PDF must be under about 4 MB.
- Function duration is set to **60 s** in `vercel.json`. Large PDFs can
  hit this limit while embedding; keep PDFs small or raise the plan limit.
