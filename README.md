# RAG-Based Academic Chatbot (NIT Kurukshetra)

An AI assistant for the **National Institute of Technology Kurukshetra** website. It answers questions
from official documents with citations, finds official PDFs and pages, keeps itself up to date when new
documents are published, and can be embedded on any page of the college website with one script tag.

Built with **FastAPI** (API), **Streamlit** (full-page app), a vanilla-JS **website widget**,
**Pydantic v2** (configuration and validation), **hybrid retrieval** (dense + keyword search with a
cross-encoder reranker), **Groq**-hosted LLMs with tool calling, multi-layer **guardrails** and
**SQLite**.

Deploying it or adding it to the website: see **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**.
Why each tool and model was chosen: see **[docs/TOOL_SELECTION.md](docs/TOOL_SELECTION.md)**.

## Key capabilities

- **Grounded answers.** Every answer comes from numbered official passages, which are listed as
  sources. Answers resting only on Senate/Board meeting records carry a "confirm with current
  regulations" note.
- **Intent routing (`retrieval/intent.py`).** A fast, deterministic router decides whether the user
  wants a **file**, a **web page**, an **answer**, or a **calculation**. It also handles mixed requests
  ("when do exams start? also send the calendar") and Hinglish ("calendar ki pdf bhejo").
  - Pure file or page requests skip the LLM and return verified links in well under a second.
  - When no file matches, the assistant says so and links the official page that hosts it.
- **Always current (`ingestion/refresh.py`).** A scheduled job re-crawls the website and detects new or
  changed documents. It then re-indexes **incrementally**, embedding only what changed, and publishes a
  "What's new" feed. The API hot-reloads the new index without a restart and keeps serving the old index
  if the new one is broken.
- **Guardrails (`guardrails/`):**
  - prompt-injection and jailbreak defence;
  - PII protection: Aadhaar, PAN and card numbers are blocked; phone numbers and e-mail addresses are
    masked before inference and storage;
  - topic enforcement: questions stay on NIT Kurukshetra;
  - architecture-probe blocking and an output-leakage scan, so the model, pipeline and stack are never
    revealed;
  - a **grounded-links** check: an answer may only link to official URLs that appeared in that
    question's evidence.
- **Feedback and reports.** 👍/👎 with reasons, and 🚩 "report a problem" on every answer. Admins review
  them through the admin API.
- **Privacy.** Every conversation belongs to one signed identity: campus SSO in the app, or an anonymous
  per-browser identity in the widget. Users can export or delete their data, and old data is purged
  after `RETENTION_DAYS`.

## Project structure

```text
.
├── backend/
│   ├── main.py                # FastAPI app: chat (streaming), history, feedback, reports, admin, widget
│   ├── store.py               # SQLite store (owner-scoped), migrations, DB-backed rate limits
│   ├── identity.py, deps.py   # Signed identities, rate limits, admin auth
│   ├── observability.py       # Request IDs, security headers, JSON logs, body-size limit
│   ├── index_watcher.py       # Hot-reloads a rebuilt index
│   └── maintenance.py         # backup / purge / export-reports / erase-owner CLI
├── widget/                    # Embeddable website widget (assistant-widget.js/.css, demo.html)
├── app.py, component.py       # Streamlit app: history (left), chat, FAQ + What's new (right)
├── frontend_api.py            # All frontend -> API calls
├── frontend_auth.py           # Campus SSO (OIDC) or guest identity
├── pipeline/rag_pipeline.py   # Orchestration: guardrails -> intent -> lookup/retrieval -> LLM -> checks
├── retrieval/                 # Embeddings, FAISS, BM25, fusion, reranker, intent router
├── generation/                # Groq client (tool loop, fallback model), prompts
├── guardrails/                # Injection, PII, policy, links, GuardrailManager
├── tools/                     # Document search, downloads, navigation, live site search, calculators
├── ingestion/                 # Crawler (change detection), extraction, OCR, chunking, refresh job
├── schemas/                   # Pydantic models for API, documents, tools, feedback
├── ingest.py                  # Full ingestion: crawl -> extract -> OCR -> chunk -> index
├── build_vector_db.py         # Incremental index build (--full to re-embed everything)
├── Dockerfile, docker-compose.yml, .dockerignore
├── .github/workflows/ci.yml   # Lint + tests + widget syntax check
├── requirements-prod.txt      # Runtime dependencies (API, app, refresh job)
├── requirements-ocr.txt       # OCR for scanned PDFs (refresh job)
├── requirements.txt           # Everything, incl. optional fine-tuning and test tools
├── finetuning/, evaluation/   # Optional research scripts
└── tests/                     # Pytest suite (offline: fakes for LLM, search and models)
```

Runtime data, which git ignores: `data/` (downloaded files), `processed/` (extracted text, feeds),
`vector_db/` (index), and `storage/app.db` (conversations, feedback, reports).

## Setup (development, Windows)

```powershell
Copy-Item .env.example .env              # then set GROQ_API_KEY
py -3.12 -m pip install -r requirements.txt
py -3.12 ingest.py --crawl               # crawl + extract + OCR + chunk + index (first run)
```

Run the API and the app in two terminals:

```powershell
py -3.12 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
py -3.12 -m streamlit run app.py
```

`BACKEND_URL` in `.env` must match the API's port (default `http://127.0.0.1:8000`). In development the
OpenAPI docs are at `http://127.0.0.1:8000/docs`; production hides them. The website widget demo is at
`http://127.0.0.1:8000/widget/demo.html`.

## Using the assistant

- **Full-page app:**
  - conversation history on the left;
  - streamed answers with sources, download buttons and page links;
  - an animated progress card that shows what the assistant is doing and what it understood (file,
    page, answer or calculation);
  - FAQ and "What's new" on the right, and the query box at the bottom.
- **Website widget.** A floating button on the college website opens the same assistant, with typing
  animation, stage indicator, FAQ chips, "What's new", history, feedback and problem reports. It adapts
  to dark mode, reduced motion and phones.

  Embed it with:
  ```html
  <script src="https://assistant.nitkkr.ac.in/widget/assistant-widget.js" defer></script>
  ```
  and add the website's origin to `CORS_ORIGINS`.

## Keeping the knowledge current

```powershell
py -3.12 -m ingestion.refresh            # crawl; if anything changed: extract, OCR, chunk, re-index
py -3.12 -m ingestion.refresh --loop --interval-hours 12
```

The API notices the new index within a minute. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for
scheduling (Docker service or Windows Task Scheduler) and for the content gaps worth fixing, such as
adding the consolidated academic regulations.

## Operations

| Setting | Purpose |
|---|---|
| `APP_ENV=production` | Enforces strong secrets and explicit CORS origins; hides `/docs` |
| `FRONTEND_SIGNING_SECRET` | Signs user identities (required in production) |
| `CORS_ORIGINS` | Exact origins allowed to call the API: the app and every page embedding the widget |
| `ADMIN_TOKEN` | Enables `/api/admin/*` (reports, feedback summary, index reload); send as `X-Admin-Token` |
| `RATE_LIMIT_PER_MINUTE`, `OWNER_RATE_LIMIT_PER_MINUTE`, `CHAT_IP_RATE_LIMIT_PER_MINUTE` | Abuse limits (HTTP 429) |
| `RETENTION_DAYS` | Age after which conversations, feedback and reports are deleted |
| `TRUST_PROXY_HEADERS` | Use `X-Forwarded-For` for client IPs; only behind a proxy that sets it |

```powershell
py -3.12 -m backend.maintenance backup --dest backups\app.db
py -3.12 -m backend.maintenance export-reports --out reports.csv
```

Health endpoints: `/health/live`, `/health/ready`, `/health`.

## Tests

```powershell
py -3.12 -m pytest -q -p no:cacheprovider tests/
```

The suite runs offline. Fakes stand in for the LLM, web search and models, and each test uses a
temporary database, so it never touches `storage/app.db`. CI runs the same suite on every push.
