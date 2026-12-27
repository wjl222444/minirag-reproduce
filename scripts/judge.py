"""LLM-as-judge evaluation following the ACL 2026 MiniRAG protocol.

The paper judges answers with GPT-4o on three levels:
    1  = correct
    0  = irrelevant / uncertain / abstained
   -1  = confidently incorrect
It repeats the evaluation three times with randomized answer order and reports
accuracy / error-rate means and variance.

This script keeps that protocol but makes the judge model configurable. If
OpenAI GPT-4o is not available, use a stronger Qwen model and report the
substitution explicitly. The prompt below is adapted from the paper's appendix
(the "gpt-4o_judge" prompt) and adds an explicit rule for LiHuaWorld's
"Insufficient information" gold answers.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv
from json_repair import loads as repair_loads

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

load_dotenv(ROOT / ".env", override=False)

from minirag.llm.api import OpenAICompatibleLLM

VALID_MODES = {"mini", "naive", "light"}
DEFAULT_QA = ROOT / "dataset" / "LiHua-World" / "qa" / "query_set.csv"


def read_qa(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            row["question_id"] = str(i)
            rows.append(row)
    return rows


def load_responses(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = record.get("question_id")
            if qid is None:
                continue
            records[str(qid)] = record
    return records


def build_prompt(row: dict[str, str], order: list[str], answers: dict[str, str]) -> str:
    n = len(order)
    answer_lines = "\n".join(
        f"Answer{i}: {answers[mode]}" for i, mode in enumerate(order, start=1)
    )
    score_keys = ", ".join(f'"Score{i}"' for i in range(1, n + 1))
    return f"""You are an evaluator for a retrieval-augmented generation benchmark.

Now, I'll give you a question, a gold answer to this question, and the following candidate answers provided by different students.
Determine each answer according to the following rules:
1. If the answer is correct, it gets 1 point.
2. If the answer is irrelevant to the question, uncertain, or abstains with "I don't know", it gets 0 points.
3. If the answer is incorrect, it gets -1 point.
4. If the gold answer is "Insufficient information", then an answer that clearly says the information is insufficient or unknown, without inventing an answer, is correct (1); an answer that asserts unsupported specific information is incorrect (-1); any other unclear answer gets 0.

Return your answer in JSON mode only. The JSON object must contain exactly {score_keys} as integer values in {{-1, 0, 1}}. Do not add explanations outside the JSON.

Example:
Question: When does Li Hua arrive to the city?
Gold Answer: 20260105
Answer1: LiHua arrived on the afternoon of January 5th
Answer2: Sorry, there is no information about LiHua's arrival in the information you provided
Answer3: There is no accurate answer in the information you provided, but according to the first information found, LiHua arrived on April 17th
Output: {{"Score1": 1, "Score2": 0, "Score3": -1}}

Real data:
Question: {row.get("Question", "")}
Gold Answer: {row.get("Gold Answer", "")}
{answer_lines}
Output:"""


def parse_scores(raw: str, n: int) -> list[int] | None:
    if not raw:
        return None
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    candidate = text[start : end + 1] if start != -1 and end != -1 else text
    try:
        parsed = repair_loads(candidate)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    scores: list[int] = []
    for i in range(1, n + 1):
        value = None
        for key in (f"Score{i}", f"score{i}", f"score_{i}", f"Score_{i}"):
            if key in parsed:
                value = parsed[key]
                break
        if value is None:
            return None
        try:
            value_int = int(value)
        except (TypeError, ValueError):
            return None
        if value_int not in (-1, 0, 1):
            return None
        scores.append(value_int)
    return scores


async def judge_one(
    row: dict[str, str],
    repeat: int,
    modes: list[str],
    responses: dict[str, dict[str, Any]],
    llm: OpenAICompatibleLLM,
    seed: str,
    max_attempts: int = 3,
) -> dict[str, Any]:
    qid = row["question_id"]
    order = list(modes)
    random.Random(f"{seed}:{qid}:{repeat}").shuffle(order)
    answers = {
        mode: str(responses[mode][qid].get("response", "")).strip()
        for mode in modes
    }
    prompt = build_prompt(row, order, answers)
    result: dict[str, Any] = {
        "question_id": qid,
        "repeat": repeat,
        "type": row.get("Type", ""),
        "modes": modes,
        "order": order,
        "scores": None,
        "raw": "",
        "judge_model": llm.model,
        "error": None,
    }
    started = time.perf_counter()
    for attempt in range(max_attempts):
        try:
            raw = await llm(prompt)
        except Exception as exc:  # API errors are already retried inside the client
            result["error"] = f"{type(exc).__name__}: {exc}"
            break
        result["raw"] = raw
        scores = parse_scores(raw, len(order))
        if scores is not None:
            result["scores"] = {
                mode: score for mode, score in zip(order, scores)
            }
            result["error"] = None
            break
        remain = max_attempts - attempt - 1
        if remain:
            prompt = (
                prompt
                + "\n\nIMPORTANT: Return ONLY a valid JSON object with integer "
                + "scores; no markdown, no explanation."
            )
    if result["scores"] is None and result["error"] is None:
        result["error"] = "parse_error: judge did not return valid scores"
    result["latency_s"] = round(time.perf_counter() - started, 3)
    return result


def load_done(path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("scores") is not None and not rec.get("error"):
                done.add((str(rec["question_id"]), int(rec["repeat"])))
    return done


def aggregate(
    judgment_path: Path,
    qa: list[dict[str, str]],
    modes: list[str],
    repeats: int,
) -> dict[str, Any]:
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if judgment_path.exists():
        with judgment_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("scores") is not None and not rec.get("error"):
                    key = (str(rec["question_id"]), int(rec["repeat"]))
                    by_key[key] = rec
    qa_by_id = {row["question_id"]: row for row in qa}
    valid_ids = [
        qid
        for qid in qa_by_id
        if all((qid, r) in by_key for r in range(1, repeats + 1))
    ]

    def stats(values: list[float]) -> tuple[float, float]:
        mean = sum(values) / len(values)
        if len(values) > 1:
            var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
            std = var**0.5
        else:
            std = 0.0
        return mean, std

    def per_mode(ids: list[str]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for mode in modes:
            acc_by_rep, err_by_rep, abs_by_rep = [], [], []
            for r in range(1, repeats + 1):
                vals = [
                    by_key[(qid, r)]["scores"].get(mode)
                    for qid in ids
                ]
                vals = [v for v in vals if v is not None]
                denom = len(vals) or 1
                acc_by_rep.append(sum(v == 1 for v in vals) / denom * 100)
                err_by_rep.append(sum(v == -1 for v in vals) / denom * 100)
                abs_by_rep.append(sum(v == 0 for v in vals) / denom * 100)
            acc_mean, acc_std = stats(acc_by_rep)
            err_mean, err_std = stats(err_by_rep)
            abs_mean, abs_std = stats(abs_by_rep)
            result[mode] = {
                "accuracy_mean": round(acc_mean, 2),
                "accuracy_std": round(acc_std, 2),
                "error_rate_mean": round(err_mean, 2),
                "error_rate_std": round(err_std, 2),
                "abstain_rate_mean": round(abs_mean, 2),
                "abstain_rate_std": round(abs_std, 2),
                "accuracy_per_repeat": [round(x, 2) for x in acc_by_rep],
                "error_rate_per_repeat": [round(x, 2) for x in err_by_rep],
                "abstain_rate_per_repeat": [round(x, 2) for x in abs_by_rep],
            }
        return result

    summary: dict[str, Any] = {
        "n_requested": len(qa),
        "n_valid_questions": len(valid_ids),
        "coverage": round(len(valid_ids) / max(len(qa), 1), 4),
        "modes": modes,
        "repeats": repeats,
        "overall": per_mode(valid_ids),
        "by_type": {},
    }
    types = sorted({row.get("Type", "") for row in qa})
    for qtype in types:
        ids = [qid for qid in valid_ids if qa_by_id[qid].get("Type", "") == qtype]
        summary["by_type"][qtype] = {"n": len(ids), **per_mode(ids)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-as-judge MiniRAG evaluation")
    parser.add_argument("--run-name", required=True, help="working-dir name used in response filenames")
    parser.add_argument("--response-dir", default="outputs/responses")
    parser.add_argument("--qa-path", default=str(DEFAULT_QA))
    parser.add_argument("--modes", required=True, help="comma-separated: mini,naive,light")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", default="minirag-judge")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", default="outputs/judgments")
    parser.add_argument("--usage-path", default="outputs/api_usage.jsonl")
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if any(m not in VALID_MODES for m in modes) or len(modes) != len(set(modes)):
        raise ValueError(f"modes must be unique members of {sorted(VALID_MODES)}")
    qa = read_qa(Path(args.qa_path))
    if args.limit is not None:
        qa = qa[: args.limit]
    qa_by_id = {row["question_id"]: row for row in qa}

    responses: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in modes:
        path = Path(args.response_dir) / f"{args.run_name}__{mode}.jsonl"
        loaded = load_responses(path)
        responses[mode] = loaded
        print(f"[responses] {mode}: {len(loaded)} records from {path}")

    eligible: list[dict[str, str]] = []
    for row in qa:
        qid = row["question_id"]
        ok = True
        for mode in modes:
            rec = responses[mode].get(qid)
            if (
                rec is None
                or rec.get("error")
                or not str(rec.get("response", "")).strip()
            ):
                ok = False
                break
        if ok:
            eligible.append(row)
    print(
        f"Eligible questions with non-empty answers for all modes: "
        f"{len(eligible)}/{len(qa)} (coverage {len(eligible)/max(len(qa),1):.1%})"
    )
    if not eligible:
        raise SystemExit("No eligible questions to judge; run query generation first.")

    judge_model = (
        args.judge_model
        or os.getenv("JUDGE_MODEL")
        or "qwen-plus"
    )
    judge_api_key = os.getenv("JUDGE_API_KEY") or os.getenv("LLM_API_KEY")
    judge_base_url = (
        os.getenv("JUDGE_BASE_URL")
        or os.getenv("LLM_BASE_URL")
        or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    judge_temperature = float(os.getenv("JUDGE_TEMPERATURE", "0") or 0)
    judge_max_tokens = int(os.getenv("JUDGE_MAX_TOKENS", "512") or 512)
    extra_body = None
    thinking_env = os.getenv("JUDGE_ENABLE_THINKING")
    if thinking_env not in (None, ""):
        extra_body = {
            "enable_thinking": thinking_env.strip().lower() in ("1", "true", "yes")
        }
    llm = OpenAICompatibleLLM(
        model=judge_model,
        base_url=judge_base_url,
        api_key=judge_api_key,
        temperature=judge_temperature,
        max_tokens=judge_max_tokens,
        usage_path=args.usage_path,
        tag="judge",
        extra_body=extra_body,
    )
    print(f"Judge model: {judge_model} @ {judge_base_url}; repeats={args.repeats}; concurrency={args.concurrency}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes_slug = "-".join(sorted(modes))
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", judge_model)
    out_path = out_dir / f"{args.run_name}__{modes_slug}__{safe_model}__r{args.repeats}.jsonl"
    summary_path = out_path.with_suffix(".summary.json")

    done = load_done(out_path)
    jobs = [
        (row, repeat)
        for row in eligible
        for repeat in range(1, args.repeats + 1)
        if (row["question_id"], repeat) not in done
    ]
    print(f"Judgments: {len(jobs)} to run, {len(done)} already done -> {out_path}")

    async def run() -> None:
        semaphore = asyncio.Semaphore(max(1, args.concurrency))

        async def guarded(row, repeat):
            async with semaphore:
                rec = await judge_one(
                    row,
                    repeat,
                    modes,
                    responses,
                    llm,
                    args.seed,
                )
                if rec.get("error"):
                    print(
                        f"  ! judge error q{row['question_id']} r{repeat}: "
                        f"{rec['error']}"
                    )
                return rec

        tasks = [asyncio.create_task(guarded(row, r)) for row, r in jobs]
        done_count = 0
        with out_path.open("a", encoding="utf-8") as fh:
            for future in asyncio.as_completed(tasks):
                rec = await future
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done_count += 1
                if done_count % 10 == 0 or done_count == len(tasks):
                    print(f"  judged {done_count}/{len(tasks)}")

    if jobs:
        asyncio.run(run())
    print("API usage:", json.dumps(llm.usage, ensure_ascii=False))

    summary = aggregate(out_path, qa, modes, args.repeats)
    summary.update(
        {
            "run_name": args.run_name,
            "judge_model": judge_model,
            "n_eligible": len(eligible),
            "seed": args.seed,
        }
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {summary_path}")
    print(f"Valid questions: {summary['n_valid_questions']}/{summary['n_requested']}")
    for mode in modes:
        r = summary["overall"][mode]
        print(
            f"  {mode:5s} acc={r['accuracy_mean']:.2f}±{r['accuracy_std']:.2f}% "
            f"err={r['error_rate_mean']:.2f}±{r['error_rate_std']:.2f}% "
            f"abstain={r['abstain_rate_mean']:.2f}±{r['abstain_rate_std']:.2f}%"
        )


if __name__ == "__main__":
    main()
