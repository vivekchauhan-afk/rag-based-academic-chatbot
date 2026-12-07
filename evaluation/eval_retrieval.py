"""
Retrieval evaluation over the gold QA sets (no LLM calls).

Metric: *answer-evidence hit@k* — a question counts as a hit at rank k when one of the top-k
passages returned by the production search tool contains at least `--threshold` of the gold
answer's key terms. It is a proxy for "the right evidence reached the LLM", computed against
exactly what `search_academic_docs` returns, so it measures the real retrieval stack.

Usage:
    py -3.12 -m evaluation.eval_retrieval --label baseline
    py -3.12 -m evaluation.eval_retrieval --label v2 --limit 300
"""

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from evaluation.common import CURATED_GOLD, EVAL_DIR, answer_key_terms, evidence_coverage, load_gold, same_document


class _NoLLM:
    """Placeholder LLM: retrieval evaluation never calls the model."""

    def __getattr__(self, name: str) -> Any:  # pragma: no cover - defensive
        raise RuntimeError("LLM must not be called during retrieval evaluation")


def _passages(pipeline, question: str, top_k: int) -> List[Dict[str, Any]]:
    payload, *_ = pipeline.toolkit.search_academic_docs({"query": question, "top_k": top_k})
    data = json.loads(payload)
    return [{"text": p.get("text", ""), "url": p.get("url", "")} for p in data.get("passages", [])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="Name for this run (results file suffix).")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions.")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=0.6, help="Key-term coverage needed for a hit.")
    parser.add_argument("--gold", type=Path, action="append", default=None,
                        help=f"Gold QA file (repeatable). Default: the auto-generated sets. Curated: {CURATED_GOLD}")
    args = parser.parse_args()

    from pipeline.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline(llm=_NoLLM())  # type: ignore[arg-type]
    if not pipeline.knowledge_base_ready:
        raise SystemExit("Knowledge base is not built; run the ingestion + index build first.")

    gold = load_gold(args.limit, paths=args.gold)
    print(f"Evaluating {len(gold)} answerable gold questions (top_k={args.top_k}, threshold={args.threshold})")

    rows: List[Dict[str, Any]] = []
    latencies: List[float] = []
    for i, item in enumerate(gold, start=1):
        start = time.perf_counter()
        passages = _passages(pipeline, item["question"], args.top_k)
        latencies.append((time.perf_counter() - start) * 1000)

        key_terms = answer_key_terms(item["question"], item["gold"])
        coverages = [evidence_coverage(key_terms, p["text"]) for p in passages]
        # Judge-free check for rows that name their source: did the right official document come back?
        source_rank = next((r for r, p in enumerate(passages, start=1) if same_document(p["url"], item.get("url", ""))), None)
        first_hit = next((r for r, c in enumerate(coverages, start=1) if c >= args.threshold), None)
        rows.append(
            {
                "question": item["question"],
                "gold": item["gold"],
                "set": item["set"],
                "topic": item.get("topic", ""),
                "first_hit_rank": first_hit,
                "has_source": bool(item.get("url")),
                "source_rank": source_rank,
                "best_coverage": max(coverages) if coverages else 0.0,
                "n_passages": len(passages),
            }
        )
        if i % 100 == 0:
            print(f"  {i}/{len(gold)}")

    n = len(rows)

    def hit_at(k: int) -> float:
        return sum(1 for r in rows if r["first_hit_rank"] and r["first_hit_rank"] <= k) / max(n, 1)

    summary = {
        "label": args.label,
        "questions": n,
        "hit@1": round(hit_at(1), 4),
        "hit@3": round(hit_at(3), 4),
        f"hit@{args.top_k}": round(hit_at(args.top_k), 4),
        "mrr": round(sum(1 / r["first_hit_rank"] for r in rows if r["first_hit_rank"]) / max(n, 1), 4),
        "mean_best_coverage": round(statistics.mean(r["best_coverage"] for r in rows), 4) if rows else 0.0,
        "empty_results": sum(1 for r in rows if r["n_passages"] == 0),
        "latency_ms_p50": round(statistics.median(latencies), 1) if latencies else 0.0,
        "latency_ms_p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1) if latencies else 0.0,
        "threshold": args.threshold,
        # Share of rows with a known source document whose document appeared in the top-k passages.
        "source_hit@k": (
            round(sum(1 for r in rows if r["has_source"] and r["source_rank"]) / sum(1 for r in rows if r["has_source"]), 4)
            if any(r["has_source"] for r in rows) else None
        ),
        "hit@k_by_topic": {
            topic: round(sum(1 for r in group if r["first_hit_rank"]) / len(group), 3)
            for topic in sorted({r["topic"] for r in rows if r["topic"]})
            for group in [[r for r in rows if r["topic"] == topic]]
        },
    }

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"retrieval_{args.label}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
