"""실험 10: 플립 SNR 이론 검증 — 업데이트를 키우면 순수 세계가 좋아지는가.

배경 이론: 격자 세계에서 가중치 변화는 전적으로 플립 이벤트.
  스텝당 drift = δ, 분산 = δ·(격자간격) → SNR = √(δ/격자간격).
  FP 세계와 달리 업데이트가 클수록 플립 효율이 좋다는 예측.

검증 예측:
  P1: lr 6e-3가 3e-3보다 좋다 (batch256 조건에서)
  P2: 단 너무 크면 lm_head(FP 영역)가 불안정 — 어디서 꺾이는지도 관측 포인트

조건 (전부 batch256, wd0.1, stochastic 투영):
  lr3   : 통제 (exp09 wd0_batch256 재현)
  lr6   : 2배
  lr12  : 4배 — 파괴 실험 겸함
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp09_pure_world_tuning import run_once
from exp01_bitwidth_sweep import load_data
import csv
from pathlib import Path as P


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("lr3",  3e-3),
        ("lr6",  6e-3),
        ("lr12", 12e-3),
    ]

    results = []
    for name, lr in configs:
        r = run_once(f"exp10_{name}", lr, 0.1, 256, train_data, val_data, vocab_size)
        results.append(r)

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        print(f"{r['name']:16s} {r['final_eval_loss']:.4f}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== 플립 SNR 이론 검증 ==========")
    if "lr6" in res and "lr3" in res:
        diff = res["lr3"] - res["lr6"]
        print(f"P1: lr6 ({res['lr6']:.4f}) < lr3 ({res['lr3']:.4f})? "
              f"{'지지 — 이론 생존' if diff > 0.03 else '기각/불명확'} (차이 {diff:+.4f})")
    print(f"참고: 챔피언(fp32 latent) 1.6129 / fp32 순수 baseline 1.5482")


if __name__ == "__main__":
    main()
