"""exp26 분석: 경계 변수 후보별 붕괴 테스트.
후보 변수: ratio 단독 / ratio×L / ratio×√(dL) / ratio×√d
어떤 변수로 그렸을 때 모든 config의 폭발확률 곡선이 하나로 붕괴하는가?
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
rows = [r for r in csv.DictReader(open(ROOT / "results" / "exp26_boundary.csv"))]

# config별 폭발 확률 테이블
data = {}
for r in rows:
    key = (r["cfg"], float(r["target_ratio"]))
    data.setdefault(key, []).append(int(r["exploded"]))

cfgs = sorted(set(r["cfg"] for r in rows))
info = {}
for r in rows:
    info[r["cfg"]] = (int(r["d"]), int(r["layers"]))

trans = {
    "ratio":      lambda ratio, d, L: ratio,
    "ratio×L":    lambda ratio, d, L: ratio * L,
    "ratio×√(dL)": lambda ratio, d, L: ratio * (d * L) ** 0.5,
    "ratio×√d":   lambda ratio, d, L: ratio * d ** 0.5,
}

fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, (name, f) in zip(axes, trans.items()):
    for cfg in cfgs:
        d, L = info[cfg]
        pts = sorted([(ratio, sum(v) / len(v)) for (c, ratio), v in data.items() if c == cfg])
        xs = [f(ratio, d, L) for ratio, _ in pts]
        ys = [p for _, p in pts]
        ax.plot(xs, ys, "o-", label=cfg, alpha=0.8)
    ax.set_xscale("log")
    ax.set_title(f"x = {name}")
    ax.set_ylabel("explosion prob")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig(ROOT / "results" / "exp26_collapse.png", dpi=110)
print("saved exp26_collapse.png")

# 텍스트 요약: config별 경계 ratio
print("\nconfig별 경계 (마지막 안정 ratio → 첫 폭발 ratio):")
for cfg in cfgs:
    pts = sorted([(ratio, sum(v) / len(v)) for (c, ratio), v in data.items() if c == cfg])
    stable = [r for r, p in pts if p == 0]
    expl = [r for r, p in pts if p == 1]
    mixed = [r for r, p in pts if 0 < p < 1]
    d, L = info[cfg]
    print(f"{cfg:9s} d{d:5d} L{L:2d}: 안정≤{max(stable) if stable else '-'} 혼합{mixed or '-'} 폭발≥{min(expl) if expl else '-'}")
