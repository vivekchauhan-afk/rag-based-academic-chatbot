# Running the assistant for free on the academic website

This is the recommended stack when the project runs on a zero-cost budget, and why. All picks
have no credit card requirement unless marked. The limits were current in early December 2026 —
before signing up for any service, check its current pricing page.

## The stack at a glance

| Layer | Pick | Why | Free-tier limit |
|---|---|---|---|
| LLM | **Groq** (`openai/gpt-oss-120b`) | Only free LLM API that returns 5 000+ tokens/sec, so streaming feels instant on dial-up campus Wi-Fi. | 30 req/min, 1 000 req/day, 200 000 tokens/day per model |
| Embeddings + Reranker | **bge-m3** + **bge-reranker-v2-m3**, local (already in the project) | Multilingual (English + Hindi), good quality, runs on CPU. No API bill. | Only disk and RAM. |
| Vector DB | **FAISS**, local file (already in the project) | 46 000 chunks fit in ~160 MB; no network hop; no managed-service tier to outgrow. | None. |
| API host | **Fly.io** free plan or **Render** Hobby | Only platforms that run a long-lived FastAPI process with the embedding and reranker loaded. Render spins down after idle; Fly.io keeps one VM up but needs a card after 7 days. | Fly.io: 2 shared-CPU VMs, 256 MB each — enough for the API only, not the models. Render: 750 instance-hours/month, cold-start ~1 min, 5 GB egress/month. |
| App host | **Streamlit Community Cloud** | Free, built for Streamlit, embeds in an `<iframe>` with `?embed=true`. | 2.7 GB RAM/app, sleeps after 12 h of inactivity. |
| Widget | Static JS served by the API | A one-line `<script>` tag embeds it in any page on `nitkkr.ac.in`. | — |
| Metrics (Prometheus) | **Grafana Cloud free** | Scrapes `/metrics` straight from the API. 10 k active series, 50 GB logs, 14-day retention. | No card. |
| Error tracking | **Sentry** Developer | Breadcrumbs + stack traces for 5 000 errors + 10 000 perf events per month. Optional via `SENTRY_DSN`. | Card not needed for free. |
| CI | **GitHub Actions** | Already configured in `.github/workflows/ci.yml`. | 2 000 minutes/month on public repos. |

For an academic site at a single institute the LLM free tier is the binding constraint: 1 000
requests/day on `gpt-oss-120b` is roughly one answer every 90 seconds. The project uses the
smaller `gpt-oss-20b` as fallback, which has its own 200 000 tokens/day. A paid Groq Developer
account unlocks ~10× these limits for whatever the campus actually spends.

## Where the models run

The embedding (bge-m3) and reranker (bge-reranker-v2-m3) models take ~2 GB of RAM together.
Neither Fly.io's 256 MB free VM nor Render's smallest tier can hold them. So:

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
4. Import the FastAPI starter dashboard (dashboard id `20519`, or build your own; the metric
   prefix is `assistant_`).

What's already instrumented:
- `assistant_http_requests_total{method, path, status}` — RPS and error rate.
- `assistant_http_request_duration_seconds` — p50/p95/p99 latency by route.
- `assistant_llm_duration_seconds` — end-to-end answer time (model + retrieval + guardrails).
- `assistant_pipeline_intent_total{intent}` — share of download/navigate/answer/calculator.
- `assistant_pipeline_confidence` — histogram of reranker confidence of returned answers.
- `assistant_guardrail_blocks_total{category}` — counts of PII/injection/off-topic refusals.
- `assistant_knowledge_base_ready` and `assistant_knowledge_base_chunks` — index health.

## Wiring Sentry

1. Create a free Sentry account and a project of type *FastAPI*.
2. Copy the DSN into `.env` as `SENTRY_DSN=...`.
3. Restart the backend. Unhandled errors, 5xx responses and slow endpoints will appear
   automatically; the integration never captures request bodies, so question text stays private.

## Hard limits to watch

- Groq free tier: at ~1 000 answers/day you'll hit the ceiling. Budget for the paid Developer
  tier before go-live if daily active users exceed ~100.
- Streamlit Community Cloud sleeps the app after 12 h of silence; first visitor after idle waits
  ~30 s. The widget on nitkkr.ac.in doesn't use the Streamlit app, so it's unaffected.
- Render free spins down after 15 min and takes up to 1 min to wake. Use it only for a staging
  deployment; production should be Fly.io free, a paid Render tier, or a campus machine.
- Grafana Cloud free keeps 14 days of history. For longer retention, export important charts to
  PNG monthly.

## What the project already implements for production

- Signed per-user identities with HMAC, owner-scoped SQLite, hot index reload, retention purge,
  rate limits by IP and owner, request IDs, JSON logs, security headers, input/context/output
  guardrails (PII, injection, topic, leakage, official-links-only).
- Offline test suite (188 tests) with fakes for the LLM and models, pyflakes lint and a widget
  syntax check in the GitHub Actions workflow.
- Backup/export CLI (`python -m backend.maintenance backup|export-reports|erase-owner`).
- A 51-question curated gold set and automated retrieval/answer evaluations.
