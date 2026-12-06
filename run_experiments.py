"""
Evaluation entry point (kept for backwards compatibility).

    py -3.12 run_experiments.py retrieval --label v2         # retrieval hit@k / MRR, no LLM calls
    py -3.12 run_experiments.py answers --label v2 --n 40    # end-to-end answers graded by an LLM judge

Both evaluate the production pipeline (hybrid retrieval + reranking + context building + LLM),
not a simplified dense-only path. Results are written to processed/eval/.
"""

import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("retrieval", "answers"):
        print(__doc__)
        raise SystemExit(2)
    mode = sys.argv.pop(1)
    if mode == "retrieval":
        from evaluation.eval_retrieval import main as run
    else:
        from evaluation.eval_answers import main as run
    run()


if __name__ == "__main__":
    main()
