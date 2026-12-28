# Running the assistant for free on the academic website

This is the recommended stack when the project runs on a zero-cost budget, and why. All picks
have no credit card requirement unless marked. The limits were current in early December 2026 —
before signing up for any service, check its current pricing page.

## The stack at a glance

| Layer | Pick | Why | Free-tier limit |
|---|---|---|---|
| LLM | **Groq** (`openai/gpt-oss-120b`, fallback `gpt-oss-20b`) | Free tier with no card, fast streaming, OpenAI-compatible tool calling (already wired in). | Published by third parties for `gpt-oss-120b`: 30 req/min, 1 000 req/day, **8 000 tokens/min, 200 000 tokens/day**. Check the official console limits page. |
| Embeddings + Reranker | **bge-m3** + **bge-reranker-v2-m3**, local (already in the project) | Multilingual (English + Hindi), good quality, runs on CPU. No API bill. | Only disk and RAM. |
| Vector DB | **FAISS**, local file (already in the project) | 49 000 chunks fit in ~200 MB; no network hop; no managed-service tier to outgrow. | None. |
| API host | A **campus machine** (recommended), or Render / Fly.io | The API keeps two ~1 GB models in memory, so it needs a long-running host with roughly 4 GB RAM. | Render free: 750 instance-hours/month, sleeps when idle, up to ~1 min to wake, and Render says free tiers are not for production. Fly.io's free terms are reported inconsistently (a card may be needed after 7 days): check its pricing page. |
| App host | **Streamlit Community Cloud** (optional) | Free, built for Streamlit; public apps embed in an `<iframe>` with `?embed=true`. | Sleeps after a period without traffic; memory limit reported as 1–2.7 GB; apps are hosted in the US. The website widget does not need this app. |
| Widget | Static JS served by the API | A one-line `<script>` tag embeds it in any page on `nitkkr.ac.in`. | — |
| Metrics (Prometheus) | **Grafana Cloud free** | Scrapes `/metrics` straight from the API. | Reported as 10 000 active series, 50 GB logs and traces, 14-day retention, 3 users, no card. |
| Error tracking | **Sentry** Developer (optional) | Stack traces for unhandled errors. Enabled only when `SENTRY_DSN` is set. | Reported as 1 user, ~5 000 errors and 10 000 performance events per month. |
| CI | **GitHub Actions** | Already configured in `.github/workflows/ci.yml`. | Free on public repositories; private repositories get a monthly minutes quota. |

**The LLM free tier is the binding constraint, and it is tight.** Measured on this project, one
answer sends about 4 300 prompt tokens (up to 6 evidence passages, system prompt, tool schemas) and
reserves up to 1 700 completion tokens, so each answer costs roughly 5 000–6 000 tokens. At
8 000 tokens/minute and 200 000 tokens/day, `gpt-oss-120b` serves about **1 answer per minute
and ~35 answers per day**; the `gpt-oss-20b` fallback adds a similar amount. That is enough for a
demo or a pilot, not for the whole college website. Options, cheapest first:

1. The built-in answer cache (`ANSWER_CACHE_TTL_SECONDS`) serves repeated questions without an
   LLM call; on a college site many students ask the same things.
2. File and page requests ("send the calendar PDF") already skip the LLM entirely.
3. A paid Groq Developer account (pay per token, no minimum) lifts the limits roughly tenfold.

## Where the models run

The embedding (bge-m3) and reranker (bge-reranker-v2-m3) models take ~2 GB of RAM together.
Small free VMs cannot hold them. So:

- **Simplest free path** — the API, Streamlit app and refresh job run on **one small campus
  machine** (any desktop with 8 GB RAM and a stable network drop) with the free tooling listed
  above. The college's existing reverse proxy exposes it on `https://assistant.nitkkr.ac.in`.
  This is the setup `docker-compose.yml` is written for.
- **If no campus machine is available** — rent a `shared-cpu-2x` on Fly.io (2 GB RAM, ~$5/month)
  or a Render Standard (2 GB, $7/month). Still cheap, but not strictly free.

The host cost is the only thing between the project and a free launch. Everything else in the
table is genuinely free for traffic the size of one college.

## Day-zero setup on a campus machine

```powershell
# 1. Install Docker Desktop (or Docker Engine on Linux).
# 2. Clone the repo and copy the environment template.
git clone https://github.com/vivekchauhan-afk/rag-based-academic-chatbot.git
cd rag-based-academic-chatbot
Copy-Item .env.example .env

# 3. Edit .env (follow the comments). For free observability, add:
#   SENTRY_DSN=https://xxxxx@o1234567.ingest.sentry.io/1234567
#   (leave empty to disable)

# 4. One-time ingestion (needs ~3 GB temporarily; Hugging Face model downloads are cached).
py -3.12 ingest.py --crawl

# 5. Launch. docker-compose.yml already runs the API, the Streamlit app and the 12-hour refresh.
docker compose up -d --build
```

Then point a TLS reverse proxy (campus nginx or Caddy) at port 8000 for the API and 8501 for the
app. The embeddable widget script is at `https://<your-host>/widget/assistant-widget.js`.

## Wiring the metrics

Grafana Cloud's free plan can scrape your `/metrics` endpoint over the public Internet:

1. Create a free account at **grafana.com/products/cloud/**.
2. In *Connections → Add new connection → Prometheus*, choose *Scrape from an external endpoint*.
3. Point it at `https://assistant.nitkkr.ac.in/metrics` on a 60-second interval.
4. Build a dashboard from the panels below (the metric
   prefix is `assistant_`).

What's already instrumented:
- `assistant_http_requests_total{method, path, status}` — RPS and error rate.
- `assistant_http_request_duration_seconds` — p50/p95/p99 latency by route.
- `assistant_llm_duration_seconds` — end-to-end answer time (model + retrieval + guardrails).
- `assistant_pipeline_intent_total{intent}` — share of download/navigate/answer/calculator.
- `assistant_pipeline_confidence` — histogram of reranker confidence of returned answers.
- `assistant_guardrail_blocks_total{category}` — counts of PII/injection/off-topic refusals.
- `assistant_knowledge_base_ready` and `assistant_knowledge_base_chunks` — index health.
- `assistant_answer_cache{kind="hits"|"misses"|"entries"}` — how many LLM calls the cache saves.

## Wiring Sentry

1. Create a free Sentry account and a project of type *FastAPI*.
2. Copy the DSN into `.env` as `SENTRY_DSN=...`.
3. Restart the backend. Unhandled errors, 5xx responses and slow endpoints will appear
   automatically; the integration never captures request bodies, so question text stays private.

## Hard limits to watch

- Groq free tier: roughly 35 LLM answers/day per model (see above). Watch
  `assistant_llm_duration_seconds` and HTTP 429s from Groq in the logs; move to the paid Developer
  tier before opening the widget to the whole college.
- Streamlit Community Cloud sleeps the app after 12 h of silence; first visitor after idle waits
  ~30 s. The widget on nitkkr.ac.in doesn't use the Streamlit app, so it's unaffected.
- Render free spins down after 15 min and takes up to 1 min to wake. Use it only for a staging
  deployment; production should be a campus machine or a paid host (see "Where the models run").
- Grafana Cloud free keeps 14 days of history. For longer retention, export important charts to
  PNG monthly.

## What the project already implements for production

- Signed per-user identities with HMAC, owner-scoped SQLite, hot index reload, retention purge,
  rate limits by IP and owner, request IDs, JSON logs, security headers, input/context/output
  guardrails (PII, injection, topic, leakage, official-links-only).
- Offline test suite (200+ tests) with fakes for the LLM and models, pyflakes lint and a widget
  syntax check in the GitHub Actions workflow.
- Backup/export CLI (`python -m backend.maintenance backup|export-reports|erase-owner`).
- A 36-question curated gold set (each answer checked against the cited official document), a
  14-case behaviour suite, and automated retrieval/answer evaluations.
