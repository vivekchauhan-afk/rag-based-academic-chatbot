"""
Generation-layer evaluation: which LLM and reasoning effort answer best *when given the right evidence*.

Retrieval is taken out of the picture: each question gets an "oracle" context made of the chunks of
its official source document that hold the most gold-answer key terms (the same production prompt,
passage labels and citation rules are used). Differences between configurations are therefore
differences in reading, reasoning and following the grounding rules.

Two scores per answer:
* `judge`     - LLM judge (1 / 0.5 / 0) against the gold answer, same rubric as eval_answers.
* `key_facts` - judge-free: share of the gold answer's key terms (numbers, names) present in the answer.

Results are cached per (config, question) in processed/eval/generation_<label>.json, so a run stopped
by a free-tier daily token limit resumes where it left off.

    py -3.12 -m evaluation.eval_generation --label v1 \
        --config openai/gpt-oss-120b:low --config openai/gpt-oss-120b:medium \
        --config openai/gpt-oss-20b:low --config qwen/qwen3.8-27b:default
"""

import argparse
import hashlib
import json
import pickle
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from config import METADATA_PATH, settings
from evaluation.common import CURATED_GOLD, EVAL_DIR, answer_key_terms, content_tokens, load_gold, same_document
from evaluation.eval_answers import _JUDGE_PROMPT
from generation.prompts import build_rag_messages
from pipeline.context_builder import ContextBuilder
from pipeline.rag_pipeline import normalize_citations

_CITE_RE = re.compile(r"\[\d+\]")
_NO_TOOLS = "No lookups are available. Answer the question now using only the evidence passages above."


def oracle_passages(meta: List[Dict[str, Any]], url: str, terms: List[str], k: int) -> List[Dict[str, Any]]:
    """The k chunks of the source document that hold the most answer key terms, in document order."""
    scored = []
    for idx, chunk in enumerate(meta):
        if not same_document(chunk.get("url", ""), url):
            continue
        toks = set(content_tokens(chunk.get("text", "")))
        scored.append((sum(1 for t in terms if t in toks), idx))
    best = sorted(scored, reverse=True)[:k]
    return [meta[idx] for _, idx in sorted(best, key=lambda s: s[1])]


def key_fact_recall(terms: List[str], answer: str) -> float:
    toks = set(content_tokens(answer))
    return round(sum(1 for t in terms if t in toks) / len(terms), 3) if terms else 0.0


class _Groq:
    """Groq calls that wait out per-minute limits and report daily-limit exhaustion."""

    def __init__(self):
        from groq import Groq

        self.client = Groq(api_key=settings.groq_api_key.get_secret_value(), max_retries=0, timeout=120.0)
        self.tool_attempts = 0

    def chat(self, model: str, effort: str, messages: List[Dict[str, Any]], max_tokens: int) -> Dict[str, Any]:
        import groq

        kwargs: Dict[str, Any] = {"model": model, "messages": messages, "temperature": settings.llm_temperature,
                                  "max_completion_tokens": max_tokens}
        if "gpt-oss" in model:
            kwargs["reasoning_effort"] = effort
            kwargs["max_completion_tokens"] = max_tokens + settings.llm_reasoning_budget * (2 if effort == "high" else 1)
        elif effort in ("none", "default") and "qwen" in model:
            kwargs["reasoning_effort"] = effort
            kwargs["reasoning_format"] = "hidden"
        for attempt in range(6):
            try:
                start = time.perf_counter()
                resp = self.client.chat.completions.create(**kwargs)
                return {
                    "text": (resp.choices[0].message.content or "").strip(),
                    "latency_ms": round((time.perf_counter() - start) * 1000),
                    "completion_tokens": getattr(resp.usage, "completion_tokens", None),
                    "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
                }
            except groq.RateLimitError as exc:
                msg = str(exc)
                if "per day" in msg or "TPD" in msg or "RPD" in msg:
                    raise DailyLimit(msg[:200]) from exc
                time.sleep(min(60, 8 * (attempt + 1)))
            except groq.BadRequestError as exc:
                # The production prompt mentions tools; none are sent here. Like the production tool
                # loop's final round, ask for the answer from the evidence at hand.
                if "tool_use_failed" not in str(exc) or kwargs["messages"][-1].get("content") == _NO_TOOLS:
                    raise
                kwargs["messages"] = list(kwargs["messages"]) + [{"role": "user", "content": _NO_TOOLS}]
                self.tool_attempts += 1
            except (groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError):
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("Groq call kept failing")


class DailyLimit(Exception):
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--config", action="append", required=True, help="model:effort (effort: low|medium|high|default|none)")
    parser.add_argument("--gold", type=Path, default=CURATED_GOLD)
    parser.add_argument("--k", type=int, default=3, help="Oracle passages per question.")
    parser.add_argument("--judge-model", default=settings.groq_fast_model)
    parser.add_argument("--sleep", type=float, default=3.0)
    args = parser.parse_args()

    with open(METADATA_PATH, "rb") as fh:
        meta = pickle.load(fh)
    gold = [g for g in load_gold(paths=[args.gold]) if g.get("url")]
    out = EVAL_DIR / f"generation_{args.label}.json"
    cache: Dict[str, Dict[str, Any]] = json.loads(out.read_text(encoding="utf-8"))["results"] if out.exists() else {}
    api = _Groq()

    for config in args.config:
        model, _, effort = config.partition(":")
        effort = effort or "low"
        print(f"== {model} ({effort})", flush=True)
        try:
            for i, item in enumerate(gold, start=1):
                key = f"{config}||{item['question']}"
                terms = answer_key_terms(item["question"], item["gold"])
                passages = oracle_passages(meta, item["url"], terms, args.k)
                context = ContextBuilder.format_passages(passages)
                context_hash = hashlib.sha1(context.encode("utf-8")).hexdigest()[:12]
                # Reuse a cached answer only if it was produced from exactly this evidence.
                if key in cache and cache[key].get("judge") is not None and cache[key].get("context_hash") == context_hash:
                    continue
                before = api.tool_attempts
                reply = api.chat(model, effort, build_rag_messages(item["question"], context), settings.llm_max_tokens)
                wanted_tool = api.tool_attempts > before
                verdict_raw = api.chat(
                    args.judge_model, "low",
                    [{"role": "user", "content": _JUDGE_PROMPT.format(question=item["question"], gold=item["gold"],
                                                                      answer=reply["text"][:3000])}],
                    300,
                )["text"]
                try:
                    v = json.loads(verdict_raw[verdict_raw.find("{"): verdict_raw.rfind("}") + 1])
                    judge = float(v.get("score", 0))
                    reason = str(v.get("reason", ""))[:200]
                except ValueError:
                    judge, reason = None, "unparseable verdict"
                cache[key] = {
                    "config": config, "question": item["question"], "topic": item.get("topic", ""),
                    "gold": item["gold"], "answer": reply["text"], "judge": judge, "reason": reason,
                    "key_facts": key_fact_recall(terms, reply["text"]),
                    "oracle_has_answer": key_fact_recall(terms, context),
                    "cited": bool(_CITE_RE.search(normalize_citations(reply["text"]))),
                    "wanted_tool": wanted_tool,
                    "context_hash": context_hash,
                    "latency_ms": reply["latency_ms"], "completion_tokens": reply["completion_tokens"],
                    "prompt_tokens": reply["prompt_tokens"],
                }
                print(f"  {i}/{len(gold)} judge={judge} facts={cache[key]['key_facts']} "
                      f"{reply['latency_ms'] / 1000:.1f}s | {item['question'][:60]}", flush=True)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps({"results": cache}, indent=1, ensure_ascii=False), encoding="utf-8")
                time.sleep(args.sleep)
        except DailyLimit as exc:
            print(f"  daily limit reached for this model; rerun later to resume ({exc})", flush=True)

    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in cache.values():
        if not r.get("context_hash"):
            continue  # produced from older evidence; rerun to refresh
        # Recomputed so cached rows follow the current tokenizer.
        r["key_facts"] = key_fact_recall(answer_key_terms(r["question"], r["gold"]), r["answer"])
        r["cited"] = bool(_CITE_RE.search(normalize_citations(r["answer"])))
        by_config[r["config"]].append(r)
    summary = {}
    for config, rows in by_config.items():
        graded = [r for r in rows if r["judge"] is not None]
        summary[config] = {
            "answered": len(rows),
            "accuracy": round(statistics.mean(r["judge"] for r in graded), 4) if graded else None,
            "fully_correct": round(sum(1 for r in graded if r["judge"] == 1) / len(graded), 4) if graded else None,
            "key_facts": round(statistics.mean(r["key_facts"] for r in rows), 4),
            "citation_rate": round(sum(r["cited"] for r in rows) / len(rows), 4),
            "wanted_more_lookups": round(sum(r.get("wanted_tool", False) for r in rows) / len(rows), 4),
            "latency_ms_p50": round(statistics.median(r["latency_ms"] for r in rows)),
            "completion_tokens_mean": round(statistics.mean(r["completion_tokens"] or 0 for r in rows)),
            "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] or 0 for r in rows)),
        }
    out.write_text(json.dumps({"summary": summary, "results": cache}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
