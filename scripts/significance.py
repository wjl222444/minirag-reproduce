"""Supplementary significance checks for the adapted MiniRAG evaluation.

Uses the majority verdict across the three judge repeats for each question.
Compares accuracy (correct vs not correct) with exact two-sided McNemar tests
and reports Wilson 95% intervals for overall majority-vote accuracy.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RES = ROOT / "results"
MODES = ["mini", "naive", "light"]


def majority(values):
    counts = Counter(values)
    ranked = counts.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def wilson(x: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (round(100 * (centre - half), 2), round(100 * (centre + half), 2))


def main() -> None:
    jf = sorted((OUT / "judgments").glob("*.jsonl"))[0]
    recs = [json.loads(line) for line in jf.read_text(encoding="utf-8").splitlines() if line.strip()]
    raw = defaultdict(lambda: defaultdict(list))
    for rec in recs:
        if rec.get("scores"):
            for mode, score in rec["scores"].items():
                raw[str(rec["question_id"])][mode].append(int(score))
    maj = {m: {} for m in MODES}
    for qid, per_mode in raw.items():
        for mode, vals in per_mode.items():
            maj[mode][qid] = majority(vals)
    types = {}
    for mode in MODES:
        for line in (OUT / "responses" / f"LiHuaWorld_qwen35flash__{mode}.jsonl").read_text(
            encoding="utf-8"
        ).splitlines():
            r = json.loads(line)
            types[str(r["question_id"])] = r.get("type", "")
    qids = sorted(types)
    result: dict = {
        "method": "majority verdict across 3 randomized judge repeats",
        "accuracy_definition": "judge majority score == 1 vs not 1; ties excluded from pairwise tests",
        "wilson_95ci": {},
        "mcnemar": {},
    }
    for mode in MODES:
        vals = [maj[mode][q] for q in qids]
        x = sum(v == 1 for v in vals)
        n = len(vals)
        result["wilson_95ci"][mode] = {
            "correct": x,
            "n": n,
            "accuracy_pct": round(100 * x / n, 2),
            "ci_low_pct": wilson(x, n)[0],
            "ci_high_pct": wilson(x, n)[1],
            "ties": sum(v is None for v in vals),
        }

    def pair(a: str, b: str, subset: list[str]) -> dict:
        both_ok = a_only = b_only = both_bad = 0
        for q in subset:
            av, bv = maj[a].get(q), maj[b].get(q)
            if av is None or bv is None:
                continue
            aok, bok = av == 1, bv == 1
            if aok and bok:
                both_ok += 1
            elif aok and not bok:
                a_only += 1
            elif not aok and bok:
                b_only += 1
            else:
                both_bad += 1
        n_disc = a_only + b_only
        p = float(binomtest(a_only, n_disc, 0.5).pvalue) if n_disc else 1.0
        return {
            "a_only_correct": a_only,
            "b_only_correct": b_only,
            "both_correct": both_ok,
            "both_not_correct": both_bad,
            "n_discordant": n_disc,
            "exact_mcnemar_p": p,
        }

    overall_qids = [q for q in qids if maj["mini"].get(q) is not None]
    for other in ["naive", "light"]:
        result["mcnemar"][f"mini_vs_{other}"] = {"overall": pair("mini", other, qids)}
        for qtype in ["Single", "Multi", "Null"]:
            subset = [q for q in qids if types[q] == qtype]
            result["mcnemar"][f"mini_vs_{other}"][qtype] = pair("mini", other, subset)
    (RES / "significance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
