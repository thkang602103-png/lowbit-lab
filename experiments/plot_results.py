"""실험 결과 CSV들을 모아 손실 곡선 그래프를 그린다.

사용: python experiments/plot_results.py exp01
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def load_csv(path):
    steps, losses = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            losses.append(float(row["eval_loss"]))
    return steps, losses


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else "exp01"
    files = sorted(RESULTS.glob(f"{prefix}_*.csv"))
    files = [f for f in files if f.stem != f"{prefix}_summary"]
    if not files:
        print(f"{prefix}_*.csv 파일이 없습니다")
        return

    plt.figure(figsize=(10, 6))
    for f in files:
        name = f.stem[len(prefix) + 1 :]
        steps, losses = load_csv(f)
        plt.plot(steps, losses, marker="o", markersize=3, label=f"{name} ({losses[-1]:.3f})")

    plt.xlabel("step")
    plt.ylabel("eval loss")
    plt.title(f"{prefix}: eval loss curves")
    plt.legend()
    plt.grid(alpha=0.3)
    out = RESULTS / f"{prefix}_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
