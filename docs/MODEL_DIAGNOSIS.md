# Where the assistant was failing, and why (2026-12-07)

The first answer-level evaluation scored 72% on 36 real student questions, with fees at 0%. This
document traces each failure to the layer that caused it, records what was changed at that layer,
and gives the measurement behind every decision. All numbers come from files in `processed/eval/`.

## How each layer was measured

| Layer | Tool | Question it answers |
|---|---|---|
| Data, chunking, recall, rerank, selection | `evaluation/eval_stages.py` | For each question, where along the pipeline did the evidence get lost? |
| LLM and reasoning effort | `evaluation/eval_generation.py` | With the right evidence handed over, which model answers best? |
| Whole pipeline | `evaluation/eval_answers.py` | End-to-end accuracy, judged against checked answers; records which model answered |
| Refusals, downloads, navigation | `evaluation/eval_behaviour.py` | Does it refuse, greet and return the right official file or page? |

Gold sets:
- `evaluation/gold_curated.json`: 36 questions, each answer checked by hand against the official
  document it cites. This is the set that drives decisions.
- The 835 auto-generated questions: written by an LLM from raw chunks. A random sample showed 40–50%
  are not questions a student would ask ("What occurs on PC according to the academic calendar?",
  "What is mentioned in Document 1?", textbook definitions). `is_noisy_question()` flags 316 of them;
  results are reported on the remaining 519. Use this set to catch regressions, not to tune.

## Findings by layer

### 1. Data: what is in the index

| Problem | Evidence | Change |
|---|---|---|
| The privacy filter deleted fee rows | A 6-digit total ("500000") looked like a roll number next to two capitalised words, so "Tuition Fee … 62500 … 500000" was dropped. 181 fee rows across 27 fee PDFs were lost, including every "Total Fee Hosteller" row. | Rows that name a fee item and carry several amounts are exempt, unless they contain contact details. All 181 restored lines were checked; none is personal data. |
| Almost no website pages were indexed | 483 of 508 page fetches in the 2026-12-07 crawl failed on DNS errors during a network outage. Only 27 HTML pages were in the knowledge base. | Re-crawled with `--html-only`: 648 pages (624 new), index now 49,270 chunks. Retrieval on the checked set is unchanged (`stages_curated_v6.json`: 27/36 OK, evidence reaches the LLM 92%, right document 97%). |
| The crawler downloaded student records | The recovery crawl pulled 3,600+ PDFs, about 1,560 of them results or datesheets, plus roll sheets. | The crawler never downloads files named like results, roll sheets, merit or mark lists (`PRIVATE_FILE_RE`). New PDFs are in `data/pdfs_quarantine/` (not indexed) for manual triage. |
| Some answers are only in hard formats | The detailed odd-semester calendar is a day-by-month grid; the LLM misread a date from it (25 instead of 24 August). The revised list-format calendar states the same dates plainly. | Gold rows point at the list calendar. Retrieval already prefers it. |

### 2. Chunking

| Problem | Evidence | Change |
|---|---|---|
| Table captions were lost | The caption above a fee table ("…Income Greater than 5 Lakhs") became its own tiny chunk and was deduplicated away, because identical captions exist in other fee PDFs. The three income-group tables then looked the same. | Each table chunk now starts with the caption printed above the table. |
| Tables were split too finely | One fee page became about 5 chunks, so the LLM got a piece without the asked-about row or the totals. | Small-to-big: when a table piece is selected, the LLM receives the whole table on that page (up to ~900 tokens). |

### 3. Retrieval: embeddings, BM25, fusion

The embedding model (bge-m3) was **not** the problem. Measured on the checked set, dense recall@60
is 85% against 64% for BM25. The failures were in the query and in what competes with the evidence:

| Problem | Evidence | Change |
|---|---|---|
| The institute's name swamped the query | With "…at NIT Kurukshetra", the Handbook grade table was not in the top 5,000 dense hits (similarity 0.47, while 5,000 generic "National Institute of Technology, Kurukshetra" chunks scored ≥0.50). Without the name it ranked first (0.61). | `strip_institute_name()` removes the name from search queries. |
| Meeting records crowded out current rules | 75% of the index at that time (about 71% since the website pages were added) is BoG/Senate agendas and minutes (2006 onward). For "grade points" or "MCA intake" hundreds of old proposals outrank the 2025-26 Handbook. | (a) Authority prior: standing documents (Handbook, Regulations, fee structures, calendars, hostel rules) are preferred and meeting records demoted, except when the question is about meetings. (b) A standing-document tier: 8 candidate slots go to the best standing-document hits from a deeper search. |
| The "newer edition" prior had no effect | It measured recency across 2000–2026, so 2025 and 2026 differed by 0.002. | Edition recency now covers the last 3 years (2026 = 1, 2025 = 0.67, 2024 = 0.33). |
| Priors lifted irrelevant pages | On the auto set the authority bonus pushed a fee structure above the right page for "What is the flexure formula used for?". | Positive priors shrink for passages the cross-encoder scores below 0.2 relevance: they reorder relevant passages and never rescue irrelevant ones. |

### 4. Reranker

bge-reranker-v2-m3 was compared with Qwen3-Reranker-0.6B on the same candidates:

| Set | Metric | bge-reranker-v2-m3 | Qwen3-Reranker-0.6B |
|---|---|---|---|
| Checked (36) | evidence in top 6 | 79% | 85% |
| Auto, clean (519) | evidence ranked 1st | **57.0%** | 48.9% |
| Auto (835) | run time | **816 s** | 1,582 s |

**Kept bge-reranker-v2-m3.** Qwen3's edge on 36 questions was one question; on 519 it was clearly
worse and twice as slow, which matters on a CPU server.

### 5. LLM and reasoning effort

Oracle test: each model gets the same correct evidence and the production prompt (`generation_oracle_v1.json`).

| Model (reasoning) | Judge accuracy | Fully correct | Key facts present | Latency p50 |
|---|---|---|---|---|
| gpt-oss-120b (low), current | 83.3% | 75.0% | 0.53 | 0.91 s |
| gpt-oss-120b (medium) | 83.3% | 77.8% | 0.60 | 1.08 s |
| gpt-oss-20b (low), current fallback | 77.8% | 66.7% | 0.55 | 0.62 s |
| qwen3.8-27b | 84.7% | 80.6% | 0.74 | 0.56 s |

- **Medium reasoning buys nothing** here: same accuracy, twice the completion tokens, which matters
  under the 8,000 tokens/minute free-tier limit. Low stays.
- **qwen3.8-27b reads evidence slightly better but cannot be the agent.** It misspelled tool names
  ("check_attenance_eligibility", "check_attelligence_eligibility") with a single simple tool. It
  also has a 1,000 output-tokens/minute limit. gpt-oss-120b stays primary. The client now supports
  Qwen3 (reasoning hidden), so it can be revisited when its tool calling improves.
- The 20b fallback is clearly weaker. During the first eval about 1 in 3 answers came from it
  because the 120b was rate-limited; the eval now records which model answered.

### 6. Prompt and output

| Problem | Evidence | Change |
|---|---|---|
| Hinglish questions answered in Devanagari | 2 of 3 romanized Hinglish questions ("exam dene ke liye kitni attendance chahiye?") got Devanagari answers. | The prompt now asks for the user's language *and script*. |

### 7. Intent routing and downloads

| Problem | Evidence | Change |
|---|---|---|
| "Download the B.Tech fee structure" returned MBA fee PDFs | The clause splitter cut at the "." in "B.Tech", so the file search received "Download the B". Separately, "tech" matched "Technology" in every title, and the official file is spelled "B.Teh". | A full stop splits only before whitespace; degree names ("B.Tech", "B. Tech", "BTech", "B.Teh", M.Tech, M.Sc, Ph.D, MBA, MCA) are folded to one token. The behaviour suite now checks that the first link is the requested file, not merely an official one. |

### 8. Startup without network

| Problem | Evidence | Change |
|---|---|---|
| A restart during a network blip disabled retrieval | During the eval a DNS failure made the reranker's Hub update check fail, and the pipeline served in degraded mode (no knowledge base) although every model file was cached. `local_files_only=True` alone did not help in sentence-transformers 5.4. | `config.load_hf_model()` loads cached models from their local snapshot folder and downloads only when a model is missing. Verified with the network blocked; vectors match the index (cosine 1.000). The answer eval now refuses to run when the knowledge base is not loaded. |

### 9. The evaluation itself

Several "failures" were measurement errors, fixed before drawing conclusions:
- "62,500" did not match "62500", and "11 December" did not match "11-12-2026". The matcher now
  normalises digit grouping, numeric dates, leading zeros, weekdays and Hinglish function words.
- Five calendar gold rows pointed at the grid calendar while their answers came from the list calendar.
- A Groq rate-limit error was graded as a wrong answer. Infrastructure errors are now retried and
  excluded from accuracy.

## Results

Retrieval, checked set (36), from `stages_curated_*.json`:

| Configuration | Evidence reaches the LLM | Right document reaches the LLM | Evidence ranked 1st |
|---|---|---|---|
| Before (no priors, no tier) | 19 / 36 OK stages, 81% answer terms | 78% | 24% |
| After all changes (v5) | 27 / 36 OK stages, **92%** answer terms | **97%** | **67%** |

Auto set (519 clean questions): v5 matches the old baseline (298 vs 298 OK; 58.2% vs 58.8%), so
the gains on real questions did not cost the generic set.

End-to-end answers (`answers_curated_v5.json`, judge gpt-oss-20b, web search off):

| Run | Graded | Judge accuracy | Fully correct |
|---|---|---|---|
| First evaluation (before these changes) | 36 | 72.2% | 63.9% |
| First evaluation, same 21 questions as below | 21 | 69.0% | 61.9% |
| After all changes | 21 of 36 | **90.5%** | **85.7%** |

The like-for-like comparison is the second and third rows. Of the 21 graded answers, 18 were fully
correct. The other three:
- Two partial: the minimum CGPA for the B.Tech and M.Tech degrees was right, but the condition on
  course grades was left out.
- One wrong: the marks distribution of a theory course was given as 40/60 instead of 50/50.

15 questions are ungraded: network outages and then the Groq free-tier daily limit
(200,000 tokens per model per day) stopped them. They are not counted as wrong. To finish them:
`py -3.12 -m evaluation.eval_answers --label curated_v5 --resume --gold evaluation/gold_curated.json --n 36 --sleep 30 --judge-model openai/gpt-oss-20b`.


## What still limits the assistant

1. **The checked gold set is small (36).** One question is 3 points. Grow it to 100+ real questions
   (placements, scholarships, departments, contacts, library, exams), each checked against its
   document, before tuning further.
2. **Groq free tier.** About 35 answers/day on gpt-oss-120b; beyond that the weaker 20b answers.
   The answer cache helps with repeats; a paid tier is the real fix for college-wide use.
3. **OCR quality of scanned PDFs.** Fee tables read "Tuition FpP (per spm)" and "62~00". Values
   mostly survive, labels often do not. Re-OCR of key documents (fee structures, Handbook) with a
   stronger engine is worth trying.
4. **Quarantined PDFs** (`data/pdfs_quarantine/`) include useful syllabi, notices and timetables
   next to result sheets. They need a manual triage before any are indexed.
