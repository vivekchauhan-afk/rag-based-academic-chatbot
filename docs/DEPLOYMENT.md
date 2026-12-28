# Deploying the NIT Kurukshetra AI Assistant

This guide is for the team that hosts the assistant and adds it to the college website. It covers
first-time setup, putting it on the website, keeping its knowledge current, day-to-day operations, and
the checks to make before going live.

## What runs

| Service | Port | Purpose |
|---|---|---|
| API (`backend.main`) | 8000 | Answers questions, stores conversations/feedback/reports, serves the website widget at `/widget/` |
| Streamlit app (`app.py`) | 8501 | Optional full-page assistant (chat history, FAQ, document finder, calculators) |
| Refresh job (`ingestion.refresh`) | – | Re-crawls the official website on a schedule and updates the knowledge base when documents change |

State lives in three folders, which must be persistent:

- `processed/`: crawled and extracted content, the "What's new" feed
- `vector_db/`: the search index; rebuilt by the refresh job, hot-reloaded by the API
- `storage/app.db`: conversations, feedback and problem reports (SQLite, WAL mode)

## 1. First-time setup

1. Copy `.env.example` to `.env` and set at least:
   - `APP_ENV=production`
   - `GROQ_API_KEY`: use a **paid Groq tier**. The free tier starts rate-limiting after a few questions a
     minute, and answers then slow down to 20–30 s.
   - `FRONTEND_SIGNING_SECRET`: 32+ random characters
     (`python -c "import secrets; print(secrets.token_urlsafe(48))"`)
   - `CORS_ORIGINS`: every origin that will show the assistant, e.g.
     `["https://nitkkr.ac.in","https://www.nitkkr.ac.in","https://assistant.nitkkr.ac.in"]`
   - `TRUST_PROXY_HEADERS=true` (only when running behind the reverse proxy from section 2)
   - `ADMIN_TOKEN`: 32+ random characters, or leave empty to disable the admin API

   In production the API refuses to start if the signing secret is weak, the admin token is short, or
   `CORS_ORIGINS` contains `*`.
2. **Docker only:** the containers run as user ID 10001. Create the data folders and give them to that
   user once:
   ```
   mkdir -p data processed vector_db storage
   sudo chown -R 10001:10001 data processed vector_db storage
   ```
   Otherwise Docker creates missing folders owned by root, and the API stops at start-up with "The
   database folder ... is not writable".
3. Build the knowledge base once. This takes about 15 minutes on a GPU and much longer on a CPU.
   ```
   python ingest.py --crawl                                     # Python on the host
   docker compose run --rm refresher python ingest.py --crawl   # Docker
   ```
   It crawls the website, extracts PDFs and pages (with OCR for scanned PDFs), chunks the text and
   builds `vector_db/`. Later refreshes are incremental and only embed what changed.

   To skip the long build, copy `data/`, `processed/` and `vector_db/` from a machine that has already
   built them. They store file names and official URLs, not machine paths, so an index built on Windows
   works on a Linux server. Copy all three folders: a rebuild indexes only the documents in `data/`.
4. Start the services.
   - **Docker** (Linux server): `docker compose up -d --build`. The first start downloads the
     embedding and reranker models (about 4.5 GB) into the `model-cache` volume.
   - **Windows server without Docker**:
     ```
     py -3.12 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-server-header
     py -3.12 -m streamlit run app.py --server.port 8501
     ```
     `BACKEND_URL` in `.env` must point at the API's port. A local `.env` that says
     `http://127.0.0.1:8001` needs the API started with `--port 8001`.

Check `https://<host>/health/ready`: it returns `200 {"status":"ready"}` when the assistant can answer.

## 2. Reverse proxy and TLS

Put the services behind a TLS reverse proxy on one host name, e.g. `assistant.nitkkr.ac.in`. nginx
example:

```nginx
server {
    listen 443 ssl http2;
    server_name assistant.nitkkr.ac.in;
    ssl_certificate     /etc/ssl/assistant.crt;
    ssl_certificate_key /etc/ssl/assistant.key;

    # API, website widget and health checks
    location ~ ^/(api|widget|health)(/|$) {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $remote_addr;   # overwrite, so clients cannot spoof their IP
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Request-ID $request_id;
        proxy_buffering off;                             # answers stream word by word
        proxy_read_timeout 120s;
        client_max_body_size 32k;
    }

    # Full-page assistant (Streamlit needs WebSockets)
    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_read_timeout 86400s;
    }
}
```

`X-Forwarded-For` must be **set** to `$remote_addr`, not appended to, because rate limits use its first
entry when `TRUST_PROXY_HEADERS=true`.

## 3. Adding the assistant to the college website

Add one line before `</body>` on every page that should show the assistant (on WordPress: the theme
footer, or a header/footer snippet plugin):

```html
<script src="https://assistant.nitkkr.ac.in/widget/assistant-widget.js" defer></script>
```

A floating button appears in the bottom-right corner, and the chat opens in a panel (full screen on
phones). The widget loads its stylesheet and talks to the API on the host it was loaded from. It runs
inside a Shadow DOM, so the website's CSS and the widget's CSS don't affect each other.

Options, as attributes on the script tag:

| Attribute | Effect |
|---|---|
| `data-api="https://…"` | API origin, if different from where the script is hosted |
| `data-title="…"` | Header title |
| `data-target="#assistant"` | Render inside that element (for a dedicated "Ask us" page) instead of floating |
| `data-open="true"` | Open the panel when the page loads |

The page can also control it from JavaScript:

```js
NITKKRAssistant.open();
NITKKRAssistant.ask("Download the latest academic calendar");
NITKKRAssistant.close();
```

Requirements on the website side:

- The website's origin must be in `CORS_ORIGINS`, or the browser blocks the widget's requests.
- If the site sends a Content-Security-Policy, allow the assistant host in `script-src`, `style-src`
  and `connect-src`. The widget uses no inline scripts and no inline style attributes.
- See `widget/demo.html` (served at `https://assistant.nitkkr.ac.in/widget/demo.html`) for a working
  page.

Visitors get an anonymous identity that is stored in their browser and signed by the API. Their
history stays private to that browser. They can delete single conversations or all of their data from
the history drawer.

## 4. Keeping the knowledge current

The refresh job crawls the official website. If it finds new or changed documents, it runs extract →
OCR → chunk → **incremental** re-index, and publishes them to the "What's new" feed that the widget and
the app show. The API picks up the new index within `INDEX_RELOAD_INTERVAL_SECONDS` (default 60 s)
without a restart. If a new index is broken, the API keeps serving the previous one.

- **Docker**: the `refresher` service runs every 12 hours (`--interval-hours` in `docker-compose.yml`).
- **Windows Task Scheduler**: run nightly at 02:00:
  ```
  schtasks /Create /TN "NITKKR Assistant Refresh" /SC DAILY /ST 02:00 ^
    /TR "cmd /c cd /d C:\academic && py -3.12 -m ingestion.refresh >> processed\refresh.log 2>&1"
  ```
- **Manually**:
  - `py -3.12 -m ingestion.refresh`
    - `--force` rebuilds even when nothing changed.
    - `--skip-crawl` uses the files already on disk.
  - `POST /api/admin/reload-index` loads a rebuilt index immediately.
- After changing `EMBEDDING_MODEL`, rebuild everything with `py -3.12 build_vector_db.py --full`.

Only one refresh runs at a time; a lock file in `processed/` prevents overlaps.

A document counts as changed only when its content changes: the crawler compares each file's SHA-1
with the version it already has. A file that the website serves again unchanged is not re-indexed or
listed in "What's new". The first refresh on data from an older crawl records these fingerprints and
may run one incremental rebuild.

### Content gaps to fix (important)

Answers can only be as good as the documents. Today:

- About 71% of the indexed text comes from **Senate and Board of Governors agendas and minutes**. These
  record proposals and decisions, not the current consolidated rules. Retrieval prefers current
  documents (Handbook, regulations, fee structures, calendars) over them.
  - Example: asked for the minimum attendance, the assistant reports thresholds from different meetings
    (75% in 2011, a 65%/50% scheme in 2017).
  - Answers based only on such records now carry a note telling the student to confirm with the
    current regulations.
- The Handbook 2025-26, the B.Tech/M.Tech regulations, fee structures, hostel charges and academic
  calendars are indexed. Some are **scans**, and OCR damages the row labels of their fee tables.
- Rules that are not published on the website cannot be answered.

To fix this, publish these documents on the official website as text PDFs. Alternatively, copy them
into `data/pdfs/` and run `py -3.12 ingest.py`.

## 5. Operations

**Health checks**

| Endpoint | Use |
|---|---|
| `/health/live` | Process is up (container restarts) |
| `/health/ready` | Can answer: the index is loaded and the database is usable; 503 otherwise (load balancer) |
| `/health` | Public status: counts and the date the knowledge base was last updated |

**Reviewing feedback and problem reports.** Send the `X-Admin-Token` header:

```
curl -H "X-Admin-Token: $ADMIN_TOKEN" "https://assistant.nitkkr.ac.in/api/admin/reports?status=open"
curl -X PATCH -H "X-Admin-Token: $ADMIN_TOKEN" -H "Content-Type: application/json" \
     -d '{"status":"resolved"}' https://assistant.nitkkr.ac.in/api/admin/reports/42
curl -H "X-Admin-Token: $ADMIN_TOKEN" https://assistant.nitkkr.ac.in/api/admin/feedback/summary
```

Reports with the categories "outdated", "wrong answer" or "broken link" usually point to a document
that should be updated on the website.

**Maintenance commands**

| Command | What it does |
|---|---|
| `python -m backend.maintenance backup --dest backups/app.db` | Consistent online backup of the database. Schedule it daily. |
| `python -m backend.maintenance export-reports --out reports.csv` | Reports as CSV, without user identifiers |
| `python -m backend.maintenance purge [--days N]` | Delete data older than `RETENTION_DAYS`; also runs at startup |
| `python -m backend.maintenance erase-owner --owner-id <id>` | Data-erasure request for one identity |

With Docker, run them in the API container and write files under `storage/`, the folder that is
mounted from the host (the rest of the container is read-only for its user):
`docker compose exec backend python -m backend.maintenance backup --dest storage/backups/app.db`

**Logs.** `LOG_JSON=true` writes one JSON object per line, for log collectors. Every line carries the
request ID, which is also returned in the `X-Request-ID` response header. Question text and personal
data are never written to logs.

**Scaling.** Each API process loads the embedding and reranker models (about 4–5 GB of RAM, or VRAM on
a GPU). Run more API containers behind the proxy rather than more workers per container. Rate limits and
data live in the shared database, so all API processes must use the same `storage/` volume on one
host. For several hosts, move the database to PostgreSQL.

## 6. Go-live checklist

- [ ] `APP_ENV=production`, with a strong `FRONTEND_SIGNING_SECRET` and an `ADMIN_TOKEN` (or the
      admin API disabled)
- [ ] `CORS_ORIGINS` lists exactly the college origins; HTTPS only
- [ ] TLS reverse proxy in front; ports 8000 and 8501 not reachable from outside
- [ ] Docker: `data/`, `processed/`, `vector_db/` and `storage/` owned by user ID 10001
- [ ] `TRUST_PROXY_HEADERS=true` only together with the proxy setting `X-Forwarded-For $remote_addr`
- [ ] Paid Groq tier (free-tier rate limits make answers slow)
- [ ] Refresh job scheduled; `/health` shows a recent `last_updated`
- [ ] Daily database backup scheduled
- [ ] Campus sign-in, if wanted, for the full-page app: `AUTH_MODE=oidc` and `.streamlit/secrets.toml`
      from the example. This needs `streamlit[auth]`, which the Docker image already includes.
- [ ] The content gaps in section 4 reviewed with the academic office
