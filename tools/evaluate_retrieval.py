"""Evaluate rankings against frozen qrels using deterministic retrieval metrics.

Input JSONL format per line:
{"query_id":"Q1","relevant_ids":["chunk-1"],"retrieved_ids":["chunk-1","chunk-2"]}
Use an empty relevant_ids list for unanswerable questions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlas.evaluation.retrieval_metrics import evaluate_retrieval


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    qrels = {str(row["query_id"]): row.get("relevant_ids", []) for row in rows}
    rankings = {str(row["query_id"]): row.get("retrieved_ids", []) for row in rows}
    result = evaluate_retrieval(qrels, rankings, args.k).to_dict()
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
