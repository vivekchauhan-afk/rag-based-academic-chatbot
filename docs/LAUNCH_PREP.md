# Launch preparation (2026-12-07)

This file records what was done to move the project toward a production launch and what still
needs to happen on the operations side.

## What this pass changed

### 1. Work committed
The entire backend, guardrails, widget, refresh job, Docker setup, CI workflow and test suite
were committed on the **`production-readiness`** branch (not pushed; `origin` is a GitHub remote
belonging to the user). One accident is no longer enough to lose them.

### 2. Crawler covers the documents students ask about
- `ingestion/website_crawler.py` now crawls a list of priority pages first on every run and
  outside the breadth-first page budget (`PRIORITY_PATHS`): fee structure, academic calendars,
  Program Regulations, Handbook of Information, hostel pages, Scheme & Syllabi, ordinances.
  A plain BFS from the home page never reached these within 500 pages.
- The crawler also carries over the previous `navigation.json` and `html_pages.json` entries for
  pages that were not fetched in a run, so a transient DNS or TLS outage no longer erases the
  navigation layer. (One such outage was seen mid-development.)
- Two tests pin both behaviours: `tests/test_ingestion.py::test_crawler_visits_priority_pages_*`
  and `tests/test_ingestion.py::test_crawler_outage_keeps_previous_navigation_and_pages`.

### 3. Content refresh
A full crawl was run. 135 new PDFs were downloaded, including:
- Program (B.Tech and M.Tech) Regulations
- Academic Calendar for AY 2026-27 and the revised AY 2025-26 calendar
- Handbook of Information 2025-26
- Full fee structure PDFs for B.Tech 2023-27 / 2024-28 / 2025-29, B.Arch, M.Tech, MBA, MCA, M.Sc,
  PhD and the DASA/CIWG/MEA/ICCR categories
- Hostel rules and 2025-batch hostel charges

Extraction, OCR, chunking and re-indexing were started after the crawl. The old index is backed
up in the scratchpad before the new one replaces it, so a bad build can be rolled back.

### 4. Production secrets generated
`FRONTEND_SIGNING_SECRET` (64 chars) and `ADMIN_TOKEN` (43 chars) were generated with
`secrets.token_urlsafe` and written into the local `.env`. `CORS_ORIGINS` was extended with the
college and assistant hosts. `settings.validate_production()` passes.

**Before go-live:** copy `.env` to the production host and keep it out of source control; the
Streamlit frontend needs the same `FRONTEND_SIGNING_SECRET` as the API.

### 5. Curated evaluation set
`evaluation/gold_curated.json` holds 36 student questions. Each answer was checked by hand against
the official document named in its `source` and `url` fields (Handbook 2025-26, Program
Regulations, the revised 2026-27 calendar, the 2026-30 B.Tech fee structure, hostel charges and
rules). An earlier 51-question version was written partly from general knowledge and described
as grounded; several of its answers were wrong (grade scale, minimum CGPA), so it was replaced.

The layer-by-layer diagnosis, the fixes it led to and the before/after numbers are in
[MODEL_DIAGNOSIS.md](MODEL_DIAGNOSIS.md). Evaluation commands:

```powershell
py -3.12 -m evaluation.eval_stages     --label vX --gold evaluation/gold_curated.json   # where evidence is lost (no LLM)
py -3.12 -m evaluation.eval_stages     --label vX_auto                                   # regression check, 835 auto questions
py -3.12 -m evaluation.eval_generation --label vX --config openai/gpt-oss-120b:low       # LLM given the right evidence
py -3.12 -m evaluation.eval_answers    --label vX --gold evaluation/gold_curated.json --n 36
py -3.12 -m evaluation.eval_behaviour  --label vX                                        # refusals, downloads, navigation
```

The LLM-based evaluations use the Groq free tier (about 35 full answers per model per day), so
run them sparingly; `eval_generation` resumes where a daily limit stopped it.

## What still needs to happen outside the code

- **Push the branch and open a PR** so CI runs the test suite on a clean machine:
  `git push -u origin production-readiness`.
- **Measure latency on the real server.** `520 ms` p50 on GPU in development. On CPU the
  embedding and reranker models can take several seconds per request, and one shared lock
  serialises them. Either deploy on a GPU host, or build the Docker image with
  `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124`.
- **Confirm Groq tier.** Each question can trigger 3-5 Groq calls (prompt guard, optional topic
  classifier, main answer with tools, optional fallback). The free tier will throttle this.
- **Set `HF_TOKEN`** in the production environment so model downloads at first container start
  aren't rate-limited.
- **Schedule the refresh job** and verify the first `What's new` feed looks right.
- **Daily database backup** of `storage/app.db` via `backend.maintenance backup`.
- **Reach out to the Academic office** for any consolidated regulations or fee structures that
  are not published online — the crawler can only find what the website links.
