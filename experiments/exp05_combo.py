"""실험 05: 기법 조합 — 검증된 개입들을 합치면 fp32에 얼마나 근접하는가.

현재까지 검증된 기법:
  A. annealing      : ternary +0.33 (대), w2 +0.12 (중)
  B. std 스케일      : ternary +0.05 (소)
  C. stochastic     : ternary +0.16 (중, 단 hard 조건에서만 검증됨)
  D. per-row 스케일  : binary +0.09 (중)

미검증 조합 질문:
  Q1: annealing은 binary에도 효과가 있는가? (ternary/w2에서만 확인됨)
  Q2: annealing + std는 합산되는가?
  Q3: annealing + stochastic은 합산되는가, 아니면 같은 메커니즘이라 상쇄되는가?
      (둘 다 "초기 노이즈 완화" 계열이라면 중복일 수 있음)
  Q4: 전부 합치면?
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import run_lm_experiment

TERNARY = {"weight_bits": 2, "weight_scheme": "ternary"}
BINARY = {"weight_bits": 1, "weight_scheme": "binary"}

CONFIGS = [
    {"name": "binary_anneal",          "quant": {**BINARY},                                        "anneal": True},
    {"name": "ternary_anneal_std",     "quant": {**TERNARY, "scale_mode": "std"},                  "anneal": True},
    {"name": "ternary_anneal_stoch",   "quant": {**TERNARY, "stochastic": True},                   "anneal": True},
    {"name": "ternary_full_combo",     "quant": {**TERNARY, "scale_mode": "std", "stochastic": True}, "anneal": True},
]


def main():
    results = run_lm_experiment("exp05", CONFIGS)
    print("\n참고 기준선:")
    print("  fp32 baseline        1.5482")
    print("  w2_anneal (챔피언)   1.6005")
    print("  ternary_anneal only  1.6293")
    print("  binary_hard per-row  1.7223")


if __name__ == "__main__":
    main()
