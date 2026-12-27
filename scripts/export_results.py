"""Export measured artifacts and a compact results page into `results/`."""

from __future__ import annotations

import json
import math
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RES = ROOT / "results"
MODES = ["mini", "naive", "light"]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_one(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"{pattern} not found in {folder}")
    return matches[0]


def majority(values: list[int]):
    counts = Counter(values)
    ranked = counts.most_common()
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def pct(num: int, den: int) -> float:
    return round(100 * num / den, 2) if den else 0.0


def main() -> None:
    RES.mkdir(exist_ok=True)
    (RES / "error_cases").mkdir(exist_ok=True)
    (RES / "topk_pilot").mkdir(exist_ok=True)

    main_summary_path = find_one(OUT / "judgments", "*.summary.json")
    main_summary = load_json(main_summary_path)
    shutil.copy2(main_summary_path, RES / "main_summary.json")

    # Latency
    latency = {}
    for mode in MODES:
        rows = load_jsonl(OUT / "responses" / f"LiHuaWorld_qwen35flash__{mode}.jsonl")
        vals = sorted(float(r["latency_s"]) for r in rows)
        p95 = vals[max(0, math.ceil(0.95 * len(vals)) - 1)]
        latency[mode] = {
            "n": len(rows),
            "errors": sum(1 for r in rows if r.get("error")),
            "empty": sum(1 for r in rows if not str(r.get("response", "")).strip()),
            "mean_latency_s": round(statistics.mean(vals), 2),
            "median_latency_s": round(statistics.median(vals), 2),
            "p95_latency_s": round(p95, 2),
            "max_latency_s": round(max(vals), 2),
        }
    (RES / "latency_summary.json").write_text(json.dumps(latency, indent=2), encoding="utf-8")

    # Majority-vote robustness and pairwise comparisons.
    judgments_path = find_one(OUT / "judgments", "*.jsonl")
    judgments = load_jsonl(judgments_path)
    by_qid: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for rec in judgments:
        if rec.get("scores"):
            qid = str(rec["question_id"])
            for mode, score in rec["scores"].items():
                by_qid[qid][mode].append(int(score))
    majority_scores: dict[str, dict[str, int | None]] = {m: {} for m in MODES}
    for qid, per_mode in by_qid.items():
        for mode, values in per_mode.items():
            majority_scores[mode][qid] = majority(values)
    qa_by_id = {}
    for line in (ROOT / "dataset" / "LiHua-World" / "qa" / "query_set.csv").read_text(
        encoding="utf-8-sig"
    ).splitlines()[1:]:
        # Avoid a CSV dependency here; question ids are row indices.
        qa_by_id[str(len(qa_by_id))] = line
    # Use response files for type labels.
    types = {}
    for mode in MODES:
        for r in load_jsonl(OUT / "responses" / f"LiHuaWorld_qwen35flash__{mode}.jsonl"):
            types[str(r["question_id"])] = r.get("type", "")

    maj_summary = {
        "overall": {},
        "by_type": {},
        "pairwise": {},
        "notes": "Majority vote across the three randomized judge repeats; ties are counted separately.",
    }
    for mode in MODES:
        c = Counter(majority_scores[mode].values())
        n = len(majority_scores[mode])
        maj_summary["overall"][mode] = {
            "n": n,
            "accuracy_pct": pct(c[1], n),
            "error_rate_pct": pct(c[-1], n),
            "abstain_pct": pct(c[0], n),
            "ties": c[None],
        }
    for qtype in ["Single", "Multi", "Null"]:
        qids = [q for q in types if types[q] == qtype]
        maj_summary["by_type"][qtype] = {"n": len(qids)}
        for mode in MODES:
            c = Counter(majority_scores[mode].get(q, None) for q in qids)
            maj_summary["by_type"][qtype][mode] = {
                "accuracy_pct": pct(c[1], len(qids)),
                "error_rate_pct": pct(c[-1], len(qids)),
                "abstain_pct": pct(c[0], len(qids)),
                "ties": c[None],
            }
    for other in ["naive", "light"]:
        both = mini_only = other_only = both_not_correct = 0
        for qid, scores in majority_scores["mini"].items():
            a = scores
            b = majority_scores[other].get(qid)
            if a is None or b is None:
                continue
            if a == 1 and b == 1:
                both += 1
            elif a == 1:
                mini_only += 1
            elif b == 1:
                other_only += 1
            else:
                both_not_correct += 1
        maj_summary["pairwise"][f"mini_vs_{other}"] = {
            "both_correct": both,
            "mini_only_correct": mini_only,
            f"{other}_only_correct": other_only,
            "both_not_correct": both_not_correct,
            "ties_excluded": True,
        }
    (RES / "majority_summary.json").write_text(json.dumps(maj_summary, indent=2), encoding="utf-8")

    # Copy error/abstention examples.
    for path in sorted((OUT / "analysis").glob("*.csv")):
        shutil.copy2(path, RES / "error_cases" / path.name)

    # Top-k pilot: first 20 Multi questions, three judge repeats at each setting.
    topk60_summary = load_json(find_one(OUT / "judgments_topk60_20", "*.summary.json"))
    topk5_summary = load_json(find_one(OUT / "judgments_topk5_20", "*.summary.json"))
    for label, folder in (("topk60_20", "judgments_topk60_20"), ("topk5_20", "judgments_topk5_20")):
        shutil.copy2(
            find_one(OUT / folder, "*.jsonl"),
            RES / "topk_pilot" / f"{label}_judgments.jsonl",
        )
        (RES / "topk_pilot" / f"{label}_summary.json").write_text(
            json.dumps(load_json(find_one(OUT / folder, "*.summary.json")), indent=2),
            encoding="utf-8",
        )
    for stale in ("topk5_first10.json", "topk60_judgments.jsonl", "topk60_summary.json"):
        p = RES / "topk_pilot" / stale
        if p.exists():
            p.unlink()

    # Usage totals.
    def usage_total(path: Path) -> dict:
        rows = load_jsonl(path)
        return {
            "calls": len(rows),
            "prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in rows),
            "completion_tokens": sum(int(r.get("completion_tokens", 0)) for r in rows),
            "total_tokens": sum(int(r.get("total_tokens", 0)) for r in rows),
            "avg_latency_s": round(statistics.mean(float(r.get("latency_s", 0)) for r in rows), 2) if rows else 0,
        }
    usage = {
        "index": usage_total(OUT / "full_index_usage.jsonl"),
        "query_all_including_one_aborted_pilot": usage_total(OUT / "final_query_usage.jsonl"),
        "judge_full": usage_total(OUT / "final_judge_usage.jsonl"),
        "index_storage_mb": round(sum(p.stat().st_size for p in (OUT / "LiHuaWorld_qwen35flash").iterdir() if p.is_file()) / 1024 / 1024, 2),
    }
    (RES / "usage_summary.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")

    # Markdown table page.
    def acc_err(row):
        return f"{row['accuracy_mean']:.2f} ± {row['accuracy_std']:.2f}% | {row['error_rate_mean']:.2f} ± {row['error_rate_std']:.2f}% | {row['abstain_rate_mean']:.2f} ± {row['abstain_rate_std']:.2f}%"

    lines = [
        "# MiniRAG adapted reproduction — measured results",
        "",
        "These are single-run, adapted-reproduction measurements, not a claim of exact",
        "replication of the paper's Qwen2.5-3B cell. The exact Qwen2.5-3B-Instruct",
        "checkpoint returned HTTP 403 on the available Model Studio account.",
        "",
        "## Main evaluation (N=637, top_k=5, qwen3.5-flash, judge=qwen-plus, 3 repeats)",
        "",
        "| Method | Accuracy (mean ± std) | Error rate (mean ± std) | Abstain (mean ± std) | Mean latency |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        row = main_summary["overall"][mode]
        lines.append(
            f"| {mode} | {row['accuracy_mean']:.2f} ± {row['accuracy_std']:.2f}% | "
            f"{row['error_rate_mean']:.2f} ± {row['error_rate_std']:.2f}% | "
            f"{row['abstain_rate_mean']:.2f} ± {row['abstain_rate_std']:.2f}% | "
            f"{latency[mode]['mean_latency_s']:.1f} s |"
        )
    lines += [
        "",
        "Paper reference (ACL 2026 Table 1, LiHuaWorld, Qwen2.5-3B-Instruct):",
        "MiniRAG 46.78 ± 4.55% acc, 24.33 ± 3.77% err; LightRAG 41.76 ± 3.77% acc,",
        "30.77 ± 2.83% err. The paper uses a different model, and its exact light",
        "baseline is not the repository's built-in `light` query path.",
        "",
        "## By question type (mean over 3 judge repeats)",
        "",
        "| Type | n | Method | Accuracy | Error | Abstain |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for qtype in ["Single", "Multi", "Null"]:
        block = main_summary["by_type"][qtype]
        for mode in MODES:
            row = block[mode]
            lines.append(
                f"| {qtype} | {block['n']} | {mode} | {row['accuracy_mean']:.2f}% | "
                f"{row['error_rate_mean']:.2f}% | {row['abstain_rate_mean']:.2f}% |"
            )
    lines += [
        "",
        "## top_k pilot (first 20 Multi questions, 3 judge repeats)",
        "",
        "| Method | top_k=60 acc / err (mean ± std) | top_k=5 acc / err (mean ± std) |",
        "|---|---:|---:|",
    ]
    for mode in MODES:
        a = topk60_summary["overall"][mode]
        b = topk5_summary["overall"][mode]
        lines.append(
            f"| {mode} | {a['accuracy_mean']:.2f} ± {a['accuracy_std']:.2f}% / "
            f"{a['error_rate_mean']:.2f} ± {a['error_rate_std']:.2f}% | "
            f"{b['accuracy_mean']:.2f} ± {b['accuracy_std']:.2f}% / "
            f"{b['error_rate_mean']:.2f} ± {b['error_rate_std']:.2f}% |"
        )
    lines += [
        "",
        "## Efficiency",
        "",
        f"- Index: {usage['index']['calls']} API calls, {usage['index']['total_tokens']:,} tokens, "
        f"{usage['index_storage_mb']:.2f} MB storage; graph 2,433 nodes / 5,023 edges.",
        f"- Query: {usage['query_all_including_one_aborted_pilot']['calls']} API calls, "
        f"{usage['query_all_including_one_aborted_pilot']['total_tokens']:,} tokens "
        "(includes a small aborted top_k=5 pilot).",
        f"- Judge: {usage['judge_full']['calls']} API calls, {usage['judge_full']['total_tokens']:,} tokens.",
        "- Query latencies (concurrency 8): " + "; ".join(
            f"{m}: mean {latency[m]['mean_latency_s']:.1f}s, p95 {latency[m]['p95_latency_s']:.1f}s" for m in MODES
        ) + ".",
        "",
        "## Majority-vote robustness",
        "",
        f"- MiniRAG: acc {maj_summary['overall']['mini']['accuracy_pct']:.2f}%, "
        f"err {maj_summary['overall']['mini']['error_rate_pct']:.2f}%, "
        f"abstain {maj_summary['overall']['mini']['abstain_pct']:.2f}%.",
        f"- Light: acc {maj_summary['overall']['light']['accuracy_pct']:.2f}%, "
        f"err {maj_summary['overall']['light']['error_rate_pct']:.2f}%, "
        f"abstain {maj_summary['overall']['light']['abstain_pct']:.2f}%.",
        f"- Pairwise MiniRAG vs Light (ties excluded): both correct {maj_summary['pairwise']['mini_vs_light']['both_correct']}, "
        f"MiniRAG only {maj_summary['pairwise']['mini_vs_light']['mini_only_correct']}, "
        f"Light only {maj_summary['pairwise']['mini_vs_light']['light_only_correct']}, "
        f"both not correct {maj_summary['pairwise']['mini_vs_light']['both_not_correct']}.",
    ]
    sig_path = RES / "significance.json"
    if sig_path.exists():
        sig = load_json(sig_path)
        lines += [
            "",
            "See `significance.json` for Wilson 95% intervals and exact two-sided McNemar tests.",
            f"- MiniRAG accuracy 95% CI: {sig['wilson_95ci']['mini']['ci_low_pct']:.2f}–{sig['wilson_95ci']['mini']['ci_high_pct']:.2f}%.",
            f"- MiniRAG vs Light exact McNemar p = {sig['mcnemar']['mini_vs_light']['overall']['exact_mcnemar_p']:.2e} "
            f"({sig['mcnemar']['mini_vs_light']['overall']['a_only_correct']} vs {sig['mcnemar']['mini_vs_light']['overall']['b_only_correct']} discordant).",
        ]
    lines += [
        "",
        "Majority-vote details, latency, usage, and per-question error CSVs are in",
        "the adjacent JSON files and `error_cases/`.",
    ]
    (RES / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", RES / "RESULTS.md")
    print(json.dumps(usage, indent=2))


if __name__ == "__main__":
    main()
