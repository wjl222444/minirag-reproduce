"""Turn judge records into per-mode error/abstention examples for analysis.

Majority voting is applied across the repeated randomized judge calls. The
outputs are CSV files suitable for manual inspection of what MiniRAG gets
wrong, especially on 'Multi' and 'Null' questions.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VALID_MODES = {"mini", "naive", "light"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def majority(values: list[int]) -> int | str | None:
    if not values:
        return None
    counts = Counter(values)
    ranked = counts.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return "tie"
    return ranked[0][0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judgment-file", required=True)
    parser.add_argument("--response-dir", default="outputs/responses")
    parser.add_argument("--out-dir", default="outputs/analysis")
    parser.add_argument("--run-name", default=None, help="working-dir name; inferred from judgment filename if omitted")
    args = parser.parse_args()

    judgment_path = Path(args.judgment_file)
    records = load_jsonl(judgment_path)
    if not records:
        raise SystemExit(f"No judgment records found in {judgment_path}")
    run_name = args.run_name or judgment_path.name.split("__")[0]
    response_dir = Path(args.response_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # qid -> mode -> {repeat: score}
    scores: dict[str, dict[str, dict[int, int]]] = defaultdict(lambda: defaultdict(dict))
    types: dict[str, str] = {}
    for rec in records:
        if rec.get("scores") is None:
            continue
        qid = str(rec["question_id"])
        types[qid] = rec.get("type", "")
        for mode, score in rec["scores"].items():
            scores[qid][mode][int(rec["repeat"])] = int(score)

    responses: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in sorted(VALID_MODES):
        path = response_dir / f"{run_name}__{mode}.jsonl"
        if path.exists():
            responses[mode] = {str(r["question_id"]): r for r in load_jsonl(path)}

    for mode in sorted(VALID_MODES):
        rows: list[dict[str, Any]] = []
        for qid in sorted(scores, key=int):
            per_repeat = scores[qid].get(mode, {})
            if not per_repeat:
                continue
            vals = list(per_repeat.values())
            maj = majority(vals)
            resp = responses.get(mode, {}).get(qid, {})
            rows.append(
                {
                    "mode": mode,
                    "question_id": qid,
                    "type": types.get(qid, ""),
                    "majority_score": maj,
                    "scores_by_repeat": ";".join(
                        f"r{r}={per_repeat[r]}" for r in sorted(per_repeat)
                    ),
                    "question": resp.get("question", ""),
                    "gold_answer": resp.get("gold_answer", ""),
                    "evidence": resp.get("evidence", ""),
                    "response": resp.get("response", ""),
                    "latency_s": resp.get("latency_s", ""),
                }
            )
        fieldnames = list(rows[0].keys()) if rows else []
        for label, keep in (
            ("errors", lambda r: r["majority_score"] == -1),
            ("abstentions", lambda r: r["majority_score"] == 0),
        ):
            selected = [r for r in rows if keep(r)]
            path = out_dir / f"{run_name}__{mode}__{label}.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(selected)
            by_type = Counter(r["type"] for r in selected)
            print(f"[{mode}] {label}: {len(selected)} rows -> {path} ({dict(by_type)})")


if __name__ == "__main__":
    main()
