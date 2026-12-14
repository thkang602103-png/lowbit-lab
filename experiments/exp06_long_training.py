"""실험 06: 장기 학습 — 저비트 격차는 학습이 길어지면 닫히는가?

배경: BitNet b1.58 논문의 핵심 주장은 "충분히 크고 오래 학습하면 1.58bit도
     FP16과 동급"이라는 것. 우리의 2000스텝 실험은 짧다 — 격차 +0.059가
     영원한 것인지, 학습이 길어지면 닫히는지가 이번 질문.

설계: 2000 → 5000스텝. 나머지 조건은 전부 동일하게 유지 (통제).
     annealing 구간도 1000스텝 그대로 (상대 비율이 아닌 절대 길이 유지).

조건:
  fp32_long            : 베이스라인
  w2_anneal_long       : 현재 공동 챔피언
  ternary_anneal_std_long : 현재 공동 챔피언
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import run_lm_experiment

CONFIGS = [
    {"name": "fp32_long",               "quant": None,                                                        "anneal": False},
    {"name": "w2_anneal_long",          "quant": {"weight_bits": 2},                                          "anneal": True},
    {"name": "ternary_anneal_std_long", "quant": {"weight_bits": 2, "weight_scheme": "ternary", "scale_mode": "std"}, "anneal": True},
]


def main():
    results = run_lm_experiment("exp06", CONFIGS, steps=5000)
    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== 장기전 분석 ==========")
    if "fp32_long" in res and "ternary_anneal_std_long" in res:
        gap = res["ternary_anneal_std_long"] - res["fp32_long"]
        print(f"ternary(1.58bit) vs fp32 격차 @5000step: {gap:+.4f}")
        print(f"참고: @2000step에서는 +0.059였음")


if __name__ == "__main__":
    main()
