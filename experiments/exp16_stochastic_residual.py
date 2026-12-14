"""실험 16: 확률적 잔차 — 오차 피드백의 누수 수리.

배경: exp15에서 EF(fp32acc)는 대성공(1.6463, SR 대비 -0.11)이나
     acc 4bit는 SR보다 나빴다(1.8618 vs 1.7568). 원인 분석:
     잔차 r의 결정적 양자화가 작은 압력을 매 스텝 증발시키는 누수.

가설: r의 양자화에 확률적 반올림을 쓰면 누수가 사라진다.
     EF의 기억력(결정론적 청산 구조) + SR의 무편향성 — 하이브리드.
     예측: acc4_stoch가 acc4_det를 큰 폭으로 이김. 나아가 acc8 수준 접근 기대.

조건 (batch256, lr6e-3, wd0.1 — exp15와 동일):
  acc4_det   : exp15 재현 통제 (기대값 ~1.86)
  acc4_stoch : 시금석
  acc8_stoch : 8bit에서도 SR-r이 돕는가 (det은 1.7251이었음)
  acc2_stoch : 극한 — 2bit 잔차도 SR이면 버티는가
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed
from quantlib.ef import EFState
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, DEVICE, ROOT,
)
import csv

LR = 6e-3
WD = 0.1
BATCH = 256


def run_once(name, acc_bits, r_stoch, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)

    ef = EFState(model)
    ef.project(acc_bits=None)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    print(f"\n=== {name} (acc={acc_bits}bit, r_stoch={r_stoch}) ===")
    log = []
    for step in range(1, STEPS + 1):
        x, y = get_batch(train_data, batch_size=BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ef.project(acc_bits=acc_bits, r_stochastic=r_stoch)

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"step {step}: 발산 — 중단")
            log.append({"step": step, "train_loss": float("inf"), "eval_loss": float("inf")})
            break

        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    final = log[-1]["eval_loss"]
    out = ROOT / "results" / f"exp16_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)
    return {"name": name, "final_eval_loss": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("acc4_det",   4, False),
        ("acc4_stoch", 4, True),
        ("acc8_stoch", 8, True),
        ("acc2_stoch", 2, True),
    ]

    results = [run_once(n, a, s, train_data, val_data, vocab_size) for n, a, s in configs]

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        print(f"{r['name']:12s} {r['final_eval_loss']:.4f}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== 가설 검증 ==========")
    print("참조: acc4_det(exp15) 1.8618 / acc8_det(exp15) 1.7251 / fp32acc 1.6463 / pure_sr 1.7568")
    if "acc4_stoch" in res:
        diff = res["acc4_det"] - res["acc4_stoch"]
        print(f"stoch-r 효과 (4bit): {diff:+.4f} — {'누수 가설 지지!' if diff > 0.05 else ('무효/불명확' if abs(diff) < 0.05 else '오히려 악화')}")


if __name__ == "__main__":
    main()
