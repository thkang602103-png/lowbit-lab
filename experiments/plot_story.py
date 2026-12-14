"""연구 스토리 요약 그래프 — 선택한 CSV들을 한 그림에."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def load_csv(path):
    steps, losses = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            losses.append(float(row["eval_loss"]))
    return steps, losses


def plot_series(series: list[tuple[str, str]], out_name: str, title: str):
    """series: [(csv_file_stem, legend_label), ...]"""
    plt.figure(figsize=(10, 6))
    for stem, label in series:
        path = RESULTS / f"{stem}.csv"
        if not path.exists():
            print(f"skip (없음): {path}")
            continue
        steps, losses = load_csv(path)
        plt.plot(steps, losses, marker="o", markersize=3, label=f"{label} ({losses[-1]:.3f})")
    plt.xlabel("step")
    plt.ylabel("eval loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    out = RESULTS / out_name
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved: {out}")


def main():
    # 스토리 1: ternary의 여정 — 최악에서 챔피언까지
    plot_series(
        [
            ("exp01_fp32", "fp32"),
            ("exp01_ternary_1.58bit", "ternary hard (기본)"),
            ("exp03_ternary_anneal", "ternary + annealing"),
            ("exp05_ternary_anneal_std", "ternary + annealing + std"),
        ],
        "story_ternary_journey.png",
        "ternary(1.58bit)의 여정: 기법 누적에 따른 성능 개선",
    )

    # 스토리 2: exp06 장기전 (있으면)
    plot_series(
        [
            ("exp06_fp32_long", "fp32"),
            ("exp06_w2_anneal_long", "w2 + annealing"),
            ("exp06_ternary_anneal_std_long", "ternary + annealing + std"),
        ],
        "story_exp06_long.png",
        "장기 학습(5000 step): 저비트 격차는 닫히는가",
    )


if __name__ == "__main__":
    main()
