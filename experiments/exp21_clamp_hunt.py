"""실험 21: 잔여 30% 격차 사냥 — r_clamp 누수 검증.

배경: exp20에서 acc4_stoch은 fp32 대비 +0.074 격차 (총 격차의 30% 잔여).
     계측 증거: 잔차가 클램프 경계(±1.0)에 자주 도달 — 경계 압력 증발 의심.
긴장 구조: r_clamp 확대 = 누수 감소 but 고정소수점 해상도 희생.

조건 (4.8M 모델, 5.4M 토큰 — exp20 환경 그대로):
  clamp2_acc4 : r_clamp 2.0 (눈금 0.25) — 통제 clamp1(1.4976, 눈금 0.125)과 비교
  clamp4_acc4 : r_clamp 4.0 (눈금 0.5) — 용량-해상도 트레이드오프의 곡률 측정
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed
from quantlib.ef import EFState
from exp01_bitwidth_sweep import eval_loss, DEVICE, STEPS, EVAL_EVERY
from exp20_scaleup import BigGPT, load_big_data, get_batch_big, BATCH, LR, WD


def run_once(name, r_clamp, train_data, val_data, vocab_size):
    set_seed(42)
    model = BigGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)

    ef = EFState(model)
    ef.project(acc_bits=None)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    print(f"=== {name} (r_clamp={r_clamp}) ===", flush=True)
    final = None
    for step in range(1, STEPS + 1):
        x, y = get_batch_big(train_data, BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ef.project(acc_bits=4, r_clamp=r_clamp, r_stochastic=True)

        if torch.isnan(loss):
            print(f"step {step}: 발산", flush=True)
            return {"name": name, "final": float("inf")}
        if step % EVAL_EVERY == 0 or step == STEPS:
            final = eval_loss(model, val_data)
            print(f"step {step} | eval {final:.4f}", flush=True)
    print(f"final: {final:.4f}", flush=True)
    return {"name": name, "final": final}


def main():
    train_data, val_data, vocab_size = load_big_data()
    results = []
    for name, rc in [("clamp2_acc4", 2.0), ("clamp4_acc4", 4.0)]:
        results.append(run_once(name, rc, train_data, val_data, vocab_size))

    print("========== r_clamp 사냥 결과 ==========")
    print(f"{'clamp1_acc4 (통제, exp20)':28s} 1.4976")
    for r in results:
        print(f"{r['name']:28s} {r['final']:.4f}")
    print("판정: clamp 확대로 개선되면 누수 확인, 악화되면 해상도 비용이 지배")
    print("참조: fp32 1.4232 / pure_sr 1.6715")


if __name__ == "__main__":
    main()
