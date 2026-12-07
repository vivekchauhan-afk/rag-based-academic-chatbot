"""
Stage-by-stage retrieval diagnosis: for every gold question, find the layer that lost the answer.

For each question the *evidence chunks* are the indexed chunks holding >= `--threshold` of the gold
answer's key terms (restricted to the official source document when the gold row names one).
Then the evidence is traced through every layer of the production stack:

    data        no indexed chunk holds the answer (not crawled, or lost in extraction/OCR/privacy)
    chunking    the answer is in the document but split across two adjacent chunks
    recall      neither dense (bge-m3/FAISS) nor BM25 surfaced it into the fused candidate list
    rerank      it was a candidate, but the cross-encoder (+ priors) ranked it below the top-k
    selection   it was in the reranked top-k but the context builder dropped it (per-file cap)
    ok          the LLM received the evidence

The script makes no LLM calls. Per-retriever recall@k shows which retriever carries which questions,
and `--priors off` repeats the run without the metadata priors (ablation).

    py -3.12 -m evaluation.eval_stages --label v3 --gold evaluation/gold_curated.json
    py -3.12 -m evaluation.eval_stages --label v3_auto
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from evaluation.common import (
    CURATED_GOLD,
    EVAL_DIR,
    answer_key_terms,
    content_tokens,
    is_noisy_question,
    load_gold,
    same_document,
)
from evaluation.eval_retrieval import _NoLLM

STAGES = ["data", "chunking", "recall", "rerank", "selection", "ok"]
_DEPTH = 200


def _first_rank(order: List[int], targets: Set[int]) -> Optional[int]:
    return next((r for r, idx in enumerate(order, start=1) if idx in targets), None)


def _at(ranks: List[Optional[int]], k: int) -> float:
    return round(sum(1 for r in ranks if r and r <= k) / max(len(ranks), 1), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--gold", type=Path, action="append", default=None,
                        help=f"Gold QA file (repeatable). Default: the auto-generated sets. Curated: {CURATED_GOLD}")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--priors", choices=["on", "off"], default="on", help="Ablate the metadata priors.")
    parser.add_argument("--tier", choices=["on", "off"], default="on", help="Ablate the standing-document tier.")
    parser.add_argument("--reranker", default="", help="Swap the cross-encoder, e.g. Qwen/Qwen3-Reranker-0.6B.")
    args = parser.parse_args()

    import retrieval.hybrid_retriever as hr_module
    from pipeline.rag_pipeline import RAGPipeline
    from retrieval.query_analysis import analyze_query, strip_institute_name

    if args.priors == "off":
        for name in ("_YEAR_PRIOR", "_CATEGORY_PRIOR", "_RECENCY_PRIOR", "_STANDING_RRF", "_MEETING_RRF"):
            setattr(hr_module, name, 0.0)
        hr_module.HybridRetriever.rerank_prior = lambda self, chunk, intent, category=None: 0.0

    if args.tier == "off":
        hr_module._STANDING_SLOTS = 0

    pipe = RAGPipeline(llm=_NoLLM())  # type: ignore[arg-type]
    if not pipe.knowledge_base_ready:
        raise SystemExit("Knowledge base is not built.")
    kit = pipe.toolkit
    hybrid, meta = kit.hybrid_retriever, kit.metadata
    if args.reranker:
        from evaluation.rerankers import load_scorer

        kit.reranker.model = None  # release the production cross-encoder before loading the candidate
        kit.reranker.model = load_scorer(args.reranker)

    # Inverted index over the text the LLM sees, for exact evidence lookup across the whole corpus.
    postings: Dict[str, List[int]] = defaultdict(list)
    for idx, chunk in enumerate(meta):
        for tok in set(content_tokens(chunk.get("text", ""))):
            postings[tok].append(idx)

    gold = load_gold(args.limit, paths=args.gold)
    print(f"Tracing {len(gold)} questions through data -> chunking -> recall -> rerank -> selection "
          f"(priors {args.priors}, tier {args.tier})", flush=True)

    rows: List[Dict[str, Any]] = []
    for n, item in enumerate(gold, start=1):
        q, url = item["question"], item.get("url", "")
        terms = answer_key_terms(q, item["gold"])
        hits: Counter = Counter()
        for t in set(terms):
            for idx in postings.get(t, ()):
                hits[idx] += 1
        scope = [i for i in hits if same_document(meta[i].get("url", ""), url)] if url else list(hits)
        cover = {i: hits[i] / max(len(terms), 1) for i in scope}
        evidence = {i for i, c in cover.items() if c >= args.threshold}
        best_cover = max(cover.values(), default=0.0)

        # An answer split across two consecutive chunks of the same page/document.
        split = False
        if not evidence:
            for i in scope:
                j = i + 1
                if j < len(meta) and meta[j].get("source") == meta[i].get("source"):
                    joint = set(content_tokens(meta[i].get("text", "") + " " + meta[j].get("text", "")))
                    if sum(1 for t in terms if t in joint) / max(len(terms), 1) >= args.threshold:
                        split = True
                        break

        sq = strip_institute_name(q)  # as the production search tool does
        intent = analyze_query(sq)
        dense = kit.hybrid_retriever.faiss_retriever.search(sq, _DEPTH)
        sparse = kit.hybrid_retriever.bm25_retriever.search(hybrid.expand_query(sq), _DEPTH)
        candidates = hybrid.retrieve(sq, intent=intent)
        reranked = kit.reranker.rerank(sq, candidates, meta,
                                       prior_fn=lambda c: hybrid.rerank_prior(c, intent, None))
        id_to_idx = {c.get("id"): i for i, c in enumerate(meta)}
        reranked_idx = [id_to_idx.get(d.get("id"), -1) for d in reranked]
        selected = kit.context_builder.select(reranked, max_chunks=args.top_k)
        selected_idx = [id_to_idx.get(d.get("id"), -1) for d in selected]

        r_dense, r_sparse = _first_rank(dense, evidence), _first_rank(sparse, evidence)
        r_cand, r_rerank = _first_rank(candidates, evidence), _first_rank(reranked_idx, evidence)
        in_selected = bool(evidence & set(selected_idx))
        # The same facts from another document (e.g. a sibling edition of the same calendar).
        # Scored on what the LLM receives: table pieces expanded to the whole table (small-to-big).
        delivered = [kit.expand_table(d) for d in selected]
        answer_selected = any(
            sum(1 for t in terms if t in set(content_tokens(d.get("text", "")))) / max(len(terms), 1) >= args.threshold
            for d in delivered
        )
        doc_in_selected = bool(url) and any(same_document(meta[i].get("url", ""), url) for i in selected_idx if i >= 0)

        if not evidence:
            stage = "chunking" if split else "data"
        elif not r_cand:
            stage = "recall"
        elif not (r_rerank and r_rerank <= args.top_k):
            stage = "rerank"
        elif not in_selected:
            stage = "selection"
        else:
            stage = "ok"

        rows.append({
            "question": q, "topic": item.get("topic", ""), "set": item["set"], "stage": stage,
            "key_terms": terms, "best_coverage": round(best_cover, 3), "n_evidence": len(evidence),
            "dense_rank": r_dense, "bm25_rank": r_sparse, "candidate_rank": r_cand, "rerank_rank": r_rerank,
            "fusion_order_hit@k": bool(r_cand and r_cand <= args.top_k),
            "evidence_selected": in_selected, "answer_selected": answer_selected,
            "source_doc_selected": doc_in_selected if url else None,
            "top_sources": [meta[i].get("title", "") for i in selected_idx[:3] if i >= 0],
        })
        if n % 50 == 0:
            print(f"  {n}/{len(gold)}", flush=True)

    total = len(rows)
    traceable = [r for r in rows if r["n_evidence"]]
    summary = {
        "label": args.label,
        "priors": args.priors,
        "reranker": args.reranker or "default",
        "tier": args.tier,
        "questions": total,
        "stage_counts": {s: sum(1 for r in rows if r["stage"] == s) for s in STAGES},
        "evidence_in_corpus": round(len(traceable) / max(total, 1), 4),
        # Recall per layer, over questions whose evidence exists in the index.
        "dense@10": _at([r["dense_rank"] for r in traceable], 10),
        "dense@60": _at([r["dense_rank"] for r in traceable], 60),
        "dense@200": _at([r["dense_rank"] for r in traceable], 200),
        "bm25@10": _at([r["bm25_rank"] for r in traceable], 10),
        "bm25@60": _at([r["bm25_rank"] for r in traceable], 60),
        "bm25@200": _at([r["bm25_rank"] for r in traceable], 200),
        "in_candidates": _at([r["candidate_rank"] for r in traceable], 40),
        "fusion_only@k": round(sum(r["fusion_order_hit@k"] for r in traceable) / max(len(traceable), 1), 4),
        "rerank@1": _at([r["rerank_rank"] for r in traceable], 1),
        f"rerank@{args.top_k}": _at([r["rerank_rank"] for r in traceable], args.top_k),
        "selected": round(sum(r["evidence_selected"] for r in traceable) / max(len(traceable), 1), 4),
        # Share of all questions whose answer terms reached the LLM from any document.
        "answer_reached_llm": round(sum(r["answer_selected"] for r in rows) / max(total, 1), 4),
        "source_doc_selected": (
            round(sum(1 for r in rows if r["source_doc_selected"]) / sum(1 for r in rows if r["source_doc_selected"] is not None), 4)
            if any(r["source_doc_selected"] is not None for r in rows) else None
        ),
        "stage_by_topic": {
            t: dict(Counter(r["stage"] for r in rows if r["topic"] == t))
            for t in sorted({r["topic"] for r in rows if r["topic"]})
        },
        "median_best_coverage": round(statistics.median(r["best_coverage"] for r in rows), 3) if rows else 0.0,
    }
    clean = [r for r in rows if not is_noisy_question(r["question"])]
    if len(clean) < total:
        # Without auto-generated questions no student would ask ("what occurs on PC ...").
        summary["clean_subset"] = {
            "questions": len(clean),
            "stage_counts": {s: sum(1 for r in clean if r["stage"] == s) for s in STAGES},
            "answer_reached_llm": round(sum(r["answer_selected"] for r in clean) / max(len(clean), 1), 4),
        }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"stages_{args.label}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
