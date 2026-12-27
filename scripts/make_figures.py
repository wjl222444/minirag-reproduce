"""Create compact figures for the README/report from measured results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(exist_ok=True)

COLORS = {"mini": "#4C78A8", "naive": "#F58518", "light": "#54A24B"}
LABELS = {"mini": "MiniRAG", "naive": "Naive", "light": "Light (repo)"}
MODES = ["mini", "naive", "light"]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG / name)


def main() -> None:
    summary = load(RES / "main_summary.json")

    # Overall metrics.
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(MODES))
    width = 0.26
    for j, (metric, label, color) in enumerate(
        [
            ("accuracy_mean", "Accuracy", "#4C78A8"),
            ("error_rate_mean", "Error rate", "#E45756"),
            ("abstain_rate_mean", "Abstain", "#B0B0B0"),
        ]
    ):
        vals = [summary["overall"][m][metric] for m in MODES]
        bars = ax.bar(x + (j - 1) * width, vals, width, label=label, color=color)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in MODES])
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 76)
    ax.set_title("Adapted MiniRAG evaluation — overall (N=637, top_k=5, 3 judge repeats)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "overall_metrics.png")

    # Accuracy by question type.
    types = ["Single", "Multi", "Null"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(types))
    width = 0.24
    for j, mode in enumerate(MODES):
        vals = [summary["by_type"][t][mode]["accuracy_mean"] for t in types]
        bars = ax.bar(
            x + (j - 1) * width,
            vals,
            width,
            label=LABELS[mode],
            color=COLORS[mode],
        )
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(types)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy by question type (n = 506 / 66 / 65)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "accuracy_by_type.png")

    # top_k pilot.
    topk60 = load(RES / "topk_pilot" / "topk60_20_summary.json")
    topk5 = load(RES / "topk_pilot" / "topk5_20_summary.json")
    settings = [("top_k=5", topk5), ("top_k=60", topk60)]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(settings))
    width = 0.24
    for j, mode in enumerate(MODES):
        vals = [s["overall"][mode]["accuracy_mean"] for _, s in settings]
        errs = [s["overall"][mode]["accuracy_std"] for _, s in settings]
        bars = ax.bar(
            x + (j - 1) * width,
            vals,
            width,
            yerr=errs,
            capsize=3,
            label=LABELS[mode],
            color=COLORS[mode],
        )
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 3, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in settings])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 85)
    ax.set_title("top_k pilot — 20 Multi questions, 3 judge repeats")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "topk_pilot.png")


if __name__ == "__main__":
    main()
