# Tool selection: why each component was chosen

Each row gives the current choice, whether it stays, and when it should change. Choices were
made for a single-institute deployment of a few hundred PDFs and about 1,000 web pages, running on
one machine with one GPU. Revisit them when the scale or the users change.

Status key: **Keep** = retained, **Keep, revisit** = retained but has a known trigger to change,
**Changed** = replaced or fixed in this iteration.

## Ingestion

| Task | Choice | Status | Why | Change when |
|---|---|---|---|---|
| Crawling `nitkkr.ac.in` | Custom polite crawler (`ingestion/website_crawler.py`), incremental | Keep | The site is small and needs an allow-list and politeness rules, which generic crawlers make harder to enforce. | Site grows past a few thousand pages, or JavaScript-rendered pages matter. |
| Text-layer PDF extraction | PyMuPDF (`fitz`) | Keep | Fastest and most faithful text extraction for born-digital PDFs. | Layout-heavy forms need reading order from a layout model (Docling, Unstructured). |
| Table extraction | PyMuPDF `find_tables()`, rendered as compact markdown tables | Keep | Same library and pass as the text extraction, so no second PDF parser is needed. It detects the ruled tables used in fee and calendar documents. | Tables are borderless or merged-cell heavy: benchmark Docling's table model. |
| Scanned pages (OCR) | EasyOCR on GPU, English with Hindi fallback (`ingestion/ocr_pages.py`) | Keep, revisit | Runs on the available 6 GB GPU and handles Devanagari fallback. | OCR quality is measured worse than PaddleOCR on a sample; or no GPU is available (Tesseract is the CPU fallback). |
| Chunking | Table-aware semantic chunker (`ingestion/chunk_data.py`) with metadata | Keep | Generic recursive splitters break tables and drop the section and page metadata that citations need. | Documents need hierarchical retrieval (parent/child chunks). |
| PII / quality filtering at ingest | `ingestion/privacy.py`, `ingestion/text_quality.py` | Keep | Removes personal data and garbled OCR text before indexing. | Regulatory requirements change. |

## Retrieval

| Task | Choice | Status | Why | Change when |
|---|---|---|---|---|
| Embeddings | `BAAI/bge-m3` | **Changed (config fix)** | Multilingual (English and Hindi), 8k-token window, strong on academic text. `.env.example` previously pointed at `all-mpnet-base-v2`, an English-only model, which would have silently mixed embedding spaces with the index. | Index is rebuilt with a new model: never mix models in one index. |
| Vector store | FAISS (file-based `IndexFlat`-style search) | Keep, revisit | In-process, no server, exact search is fast at this size (a few tens of thousands of vectors). | Need metadata filtering at scale, several replicas, or live writes without rebuilding: move to **pgvector** (if PostgreSQL is adopted) or **Qdrant**. |
| Keyword search | BM25 (`rank-bm25`) | Keep | Catches exact codes and names (course codes, circular numbers) that dense search misses. | Corpus grows large enough that a search engine is needed: OpenSearch or Postgres full-text. |
| Fusion | Reciprocal Rank Fusion | Keep | Parameter-free and robust across score scales. | - |
| Reranking | `BAAI/bge-reranker-v2-m3` cross-encoder | Keep | Multilingual, outputs a calibrated 0..1 probability used by `CONFIDENCE_THRESHOLD`. | Latency becomes a problem: try a smaller reranker or cache rerank results. |
| Live official-web search | Tavily restricted to `nitkkr.ac.in`, with the site's own RSS search as keyless fallback | Keep | Domain-restricted, so answers stay within official sources. | Tavily cost or quota becomes a concern. |

## Generation and safety

| Task | Choice | Status | Why | Change when |
|---|---|---|---|---|
| LLM | Groq `openai/gpt-oss-120b` at `reasoning_effort=low`; on a rate limit or outage it switches to `gpt-oss-20b` immediately instead of waiting | Keep, tuned | Low latency with tool calling and streaming. Measured on this corpus, "medium" effort used about 1.8x the completion tokens without a better judge score. The final tool round sends a tool-free transcript, because reasoning models otherwise try to call a tool the API then rejects. | Data-residency rules require an on-premise model. |
| Intent routing | Deterministic weighted rules (`retrieval/intent.py`), English and Hinglish | **Changed (new)** | Runs before retrieval in microseconds, is explainable (signals are logged) and stable across model versions. File and page requests skip the LLM entirely. | Real query logs show many misroutes: train a small classifier on them. |
| Link safety | Official domains only, and only URLs present in the request's evidence (`guardrails/links.py`) | **Changed** | Models invent plausible links on the real domain (e.g. a non-existent `/hostel/` page); a domain check alone cannot catch that. | - |
| Index freshness | Crawler change detection + incremental re-embedding + hot reload (`ingestion/refresh.py`, `backend/index_watcher.py`) | **Changed (new)** | New uploads become searchable within one refresh cycle, the API never restarts, and a broken build never replaces a working index. | Updates must be visible within minutes: have the CMS call a webhook that triggers a refresh. |
| Prompt-injection screening | Regex and encoding checks plus `llama-prompt-guard-2-86m` | Keep | Cheap first pass, with a model second opinion. | - |
| Topic and safety classification | `gpt-oss-safeguard-20b` for ambiguous queries | Keep | Only invoked for ambiguous cases, which controls cost. | - |
| Citations | Numbered passages, invalid citation numbers stripped | Keep | Every claim traces to a source the user can open. | - |

## Application

| Task | Choice | Status | Why | Change when |
|---|---|---|---|---|
| API | FastAPI with Pydantic v2 schemas | Keep | Typed request and response models, OpenAPI docs, streaming responses. | - |
| Frontend | Streamlit full-page app (chat, history, FAQ, feedback UI) plus the website widget for public pages | Keep, revisit | Streamlit keeps the full-page tool in Python. The public, mobile-first experience is the widget, which does not depend on Streamlit's limits. | The full-page app needs more than about 100 concurrent users: serve it from a React frontend that calls the same API. |
| Conversation, feedback and report storage | SQLite in WAL mode (`backend/store.py`) | **Changed (new)** | Zero-ops, transactional, and it survives restarts. All access goes through one module. | Several backend instances or concurrent writers: move the store to PostgreSQL. Only `backend/store.py` changes. |
| Rate limiting | Fixed-window counters in the shared SQLite database (`backend/store.py`, `backend/deps.py`): per identity, per IP for anonymous endpoints, plus a per-IP ceiling on chat | **Changed** | Limits hold across worker processes on one host, and minting new anonymous identities cannot bypass the chat limit. | Several hosts: Redis, or limits at the reverse proxy. |
| Website integration | Embeddable vanilla-JS widget (`widget/`) in a Shadow DOM, served by the API | **Changed (new)** | One script tag works on any CMS (the site runs WordPress). No framework or build step, no CSS clashes with the host page, and a strict-CSP-friendly design (no inline scripts or style attributes). | The site wants a native React component: wrap the same API. |
| Identity | HMAC-signed owner IDs: campus SSO (Streamlit OIDC) in the app, anonymous signed sessions in the widget | **Changed (new)** | Conversations are private per user without storing names or e-mail addresses (SSO subjects are hashed). | Staff features need roles: add role claims from the identity provider. |
| Admin review | Token-protected `/api/admin/*` endpoints | **Changed (new)** | Reports and feedback need a review path. | Real staff accounts: use SSO and role-based access. |
| Feedback capture | Thumbs up/down with reasons; structured problem reports; PII scrubbing | **Changed (new)** | Thumbs-down alone does not say what is wrong. Reasons and categories make reports actionable. | Feedback volume justifies an issue tracker integration (for example GitHub Issues or Jira). |
| Evaluation | Scripts in `evaluation/` (retrieval and answer checks) | Keep | Measures the pipeline on a labelled dataset. | Add user-feedback metrics to the regular evaluation run. |

## Not yet decided (benchmark before choosing)

- OCR: EasyOCR vs PaddleOCR vs Tesseract on a sample of 50 scanned pages from the archive.
- Layout-aware extraction: PyMuPDF `find_tables()` vs Docling on the fee and calendar tables.
- Vector store: FAISS vs pgvector once the store moves to PostgreSQL.

These are open because the current corpus has not been measured against them in this iteration.
