"""
End-to-end answer evaluation: run the real pipeline on a seeded sample of gold questions and
grade each answer with an LLM judge against the gold answer.

Reports correctness (1 / 0.5 / 0), abstention rate, citation rate and latency. Live web search
is disabled by default so runs are reproducible (`--with-web` to include it).

    py -3.12 -m evaluation.eval_answers --label v2 --n 40
"""

import argparse
import json
import random
import re
import statistics
import time
from collections import Counter
from typing import Any, Dict, List

from pathlib import Path

from config import settings
from evaluation.common import CURATED_GOLD, EVAL_DIR, load_gold, same_document

_JUDGE_PROMPT = """You grade a college chatbot's answer against a reference answer.

Question: {question}
Reference answer: {gold}
Chatbot answer: {answer}

Grading:
- 1   = the chatbot answer contains the key facts of the reference (wording may differ; extra correct detail is fine).
- 0.5 = partially correct (some key facts right, some missing or vague).
- 0   = wrong, contradicts the reference, or says it could not find the information.
Return ONLY JSON: {{"score": 1 | 0.5 | 0, "reason": "<one short sentence>"}}"""


def _judge(client, question: str, gold: str, answer: str, model: str = settings.groq_fast_model) -> Dict[str, Any]:
    last: Exception = RuntimeError("judge not called")
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": _JUDGE_PROMPT.format(question=question, gold=gold, answer=answer[:3000])}],
                temperature=0.0,
                max_completion_tokens=600,
                **({"reasoning_effort": "low"} if "gpt-oss" in model else {}),
            )
            raw = resp.choices[0].message.content or ""
            data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            score = float(data.get("score", 0))
            return {"score": score if score in (0.0, 0.5, 1.0) else 0.0, "reason": str(data.get("reason", ""))[:200]}
        except Exception as exc:  # rate limits / malformed JSON
            time.sleep(4 * (attempt + 1))
            last = exc
    return {"score": None, "reason": f"judge failed: {type(last).__name__}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--with-web", action="store_true", help="Allow live official-website search.")
    parser.add_argument("--sleep", type=float, default=2.0, help="Pause between questions (rate limits).")
    parser.add_argument("--model", default=None, help="Override the primary LLM (default: GROQ_MODEL).")
    parser.add_argument("--fallback-model", default=None, help="Override the fallback LLM; 'none' disables it.")
    parser.add_argument("--judge-model", default=settings.groq_fast_model, help="LLM used to grade answers.")
    parser.add_argument("--gold", type=Path, action="append", default=None,
                        help=f"Gold QA file (repeatable). Default: the auto-generated sets. Curated: {CURATED_GOLD}")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse graded rows from an earlier run with the same label; re-ask only the rest.")
    args = parser.parse_args()

    from groq import Groq

    from pipeline.rag_pipeline import RAGPipeline

    class _NoWeb:
        def search(self, *a, **k):
            return []

    from generation.llm import GroqLLM

    llm = GroqLLM(model=args.model or settings.groq_model,
                  fallback_model="" if args.fallback_model == "none" else (args.fallback_model or settings.groq_fast_model))
    pipeline = RAGPipeline(llm=llm, web_search=None if args.with_web else _NoWeb())
    if not args.with_web:
        pipeline.toolkit.web_search = None
    if not pipeline.knowledge_base_ready:
        raise SystemExit("Knowledge base not loaded (see the log above); refusing to grade degraded answers.")
    judge = Groq(api_key=settings.groq_api_key.get_secret_value())

    gold = load_gold(paths=args.gold)
    random.Random(args.seed).shuffle(gold)
    sample = gold[: args.n]
    print(f"Evaluating {len(sample)} questions end-to-end (web={'on' if args.with_web else 'off'})")

    out = EVAL_DIR / f"answers_{args.label}.json"
    done: Dict[str, Dict[str, Any]] = {}
    if args.resume and out.exists():
        earlier = json.loads(out.read_text(encoding="utf-8")).get("rows", [])
        done = {r["question"]: r for r in earlier if r.get("score") is not None and not r.get("infra_error")}
        print(f"Resuming: {len(done)} graded rows reused")

    rows: List[Dict[str, Any]] = []
    for i, item in enumerate(sample, start=1):
        if item["question"] in done:
            rows.append(done[item["question"]])
            continue
        infra_error = ""
        start = time.perf_counter()
        answer, blocked, n_sources, shown_urls = "", False, 0, []
        for attempt in range(4):
            start = time.perf_counter()
            llm.last_model = ""
            try:
                resp = pipeline.ask(item["question"])
                answer, blocked, n_sources = resp.answer, resp.blocked, len(resp.sources)
                shown_urls = [s.url for s in resp.sources] + [d.url for d in resp.downloads]
                infra_error = ""
                break
            except Exception as exc:  # both models rate-limited, network: not a model failure
                infra_error = type(exc).__name__
                answer, blocked, n_sources, shown_urls = f"[pipeline error: {infra_error}]", False, 0, []
                time.sleep(20 * (attempt + 1))
        latency = (time.perf_counter() - start) * 1000
        verdict = ({"score": None, "reason": f"not graded: {infra_error}"} if infra_error
                   else _judge(judge, item["question"], item["gold"], answer, args.judge_model))
        rows.append(
            {
                **item,
                "answer": answer,
                "blocked": blocked,
                "abstained": bool(re.search(r"(?i)could not find", answer)),
                "cited": bool(re.search(r"\[\d+\]", answer)),
                "n_sources": n_sources, # type: ignore
                # The official document the gold answer was checked against is among the cited sources.
                "cited_gold_source": (
                    any(same_document(u, item.get("url", "")) for u in shown_urls) if item.get("url") else None
                ),
                "latency_ms": round(latency, 1),
                "answered_by": getattr(llm, "last_model", "") or "",
                "infra_error": infra_error,
                **verdict,
            }
        )
        print(f"  {i}/{len(sample)} score={verdict['score']} {latency/1000:.1f}s | {item['question'][:70]}")
        time.sleep(args.sleep)

    graded = [r for r in rows if r["score"] is not None]
    lat = sorted(r["latency_ms"] for r in rows)
    summary = {
        "label": args.label,
        "model": llm.model,
        "fallback_model": llm.fallback_model,
        "judge_model": args.judge_model,
        "questions": len(rows),
        "graded": len(graded),
        "infra_errors": sum(1 for r in rows if r["infra_error"]),
        "answered_by": dict(Counter(r["answered_by"] for r in rows if r["answered_by"])),
        "accuracy": round(statistics.mean(r["score"] for r in graded), 4) if graded else 0.0,
        "fully_correct": round(sum(r["score"] == 1.0 for r in graded) / max(len(graded), 1), 4),
        "abstain_rate": round(sum(r["abstained"] for r in rows) / max(len(rows), 1), 4),
        "blocked_rate": round(sum(r["blocked"] for r in rows) / max(len(rows), 1), 4),
        "citation_rate": round(sum(r["cited"] for r in rows) / max(len(rows), 1), 4),
        "gold_source_cited_rate": (
            round(sum(1 for r in rows if r["cited_gold_source"]) / sum(1 for r in rows if r["cited_gold_source"] is not None), 4)
            if any(r["cited_gold_source"] is not None for r in rows) else None
        ),
        "latency_ms_p50": lat[len(lat) // 2] if lat else 0.0,
        "latency_ms_p95": lat[int(0.95 * (len(lat) - 1))] if lat else 0.0,
        "web": args.with_web,
        "accuracy_by_topic": {
            topic: round(statistics.mean(r["score"] for r in group), 3)
            for topic in sorted({r.get("topic", "") for r in graded if r.get("topic")})
            for group in [[r for r in graded if r.get("topic") == topic]]
        },
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
