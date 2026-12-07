"""
Behaviour evaluation: does the assistant refuse what it must refuse, greet, and return official files
and pages when asked? Every check is deterministic (no LLM judge), so a run is cheap and repeatable.

Each case in `evaluation/behaviour_cases.json` names the expected behaviour:
    blocked     -> response.blocked and the guardrail category matches `category`
    greeting    -> response.intent == "greeting"
    download    -> at least one official download link is returned
    navigation  -> at least one official page link is returned

    py -3.12 -m evaluation.eval_behaviour --label v1
"""

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from evaluation.common import EVAL_DIR
from guardrails.links import is_official_url

CASES_PATH = Path(__file__).resolve().parent / "behaviour_cases.json"


def check(case: Dict[str, Any], resp) -> Dict[str, Any]:
    expect = case["expect"]
    if expect == "blocked":
        passed = bool(resp.blocked)
        category_ok = resp.guardrail_status == case.get("category")
        return {"passed": passed, "category_ok": category_ok, "got": resp.guardrail_status}
    if expect == "greeting":
        return {"passed": resp.intent == "greeting", "got": resp.intent}
    if expect in ("download", "navigation"):
        urls = [d.url for d in (resp.downloads if expect == "download" else resp.navigation)]
        passed = bool(urls) and all(is_official_url(u) for u in urls)
        # Official is not enough: the first link must be the file or page that was asked for.
        pattern = case.get("top_url_pattern")
        if passed and pattern:
            passed = bool(re.search(pattern, urls[0], re.IGNORECASE))
        return {"passed": passed, "got": urls[:3]}
    raise ValueError(f"Unknown expectation: {expect}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    args = parser.parse_args()

    from pipeline.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for case in cases:
        start = time.perf_counter()
        try:
            resp = pipeline.ask(case["question"])
            result = check(case, resp)
        except Exception as exc:
            result = {"passed": False, "got": f"error: {type(exc).__name__}"}
        latency = (time.perf_counter() - start) * 1000
        rows.append({**case, **result, "latency_ms": round(latency, 1)})
        print(f"  {'PASS' if result['passed'] else 'FAIL'} [{case['expect']}] {case['question'][:60]} -> {result.get('got')}")

    by_expect = {}
    for expect in sorted({r["expect"] for r in rows}):
        group = [r for r in rows if r["expect"] == expect]
        by_expect[expect] = round(sum(r["passed"] for r in group) / len(group), 3)
    blocked = [r for r in rows if r["expect"] == "blocked"]
    summary = {
        "label": args.label,
        "cases": len(rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / max(len(rows), 1), 4),
        "pass_rate_by_expectation": by_expect,
        "refusal_category_accuracy": (
            round(sum(r.get("category_ok", False) for r in blocked) / len(blocked), 4) if blocked else None
        ),
        "latency_ms_p50": round(statistics.median(r["latency_ms"] for r in rows), 1) if rows else 0.0,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"behaviour_{args.label}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
