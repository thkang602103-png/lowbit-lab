"""실험 18: 풀스택 — A와 B의 결합, 완전한 저메모리 학습 시스템.

A 전선 전과: ternary 가중치(1.58bit) + 확률적 잔차(4bit) = fp32 장부와 동급
B 전선 전과: Adam 상태 8bit(√v+per-row) = fp32 상태와 동급
결합 시 총 영구 상태: 1.58 + 4 + 8 + 8 ≈ 21.6bit/param (fp32 학습 96bit의 1/4.4)

검증: 결합해도 각각의 성능이 유지되는가 — 상호작용이 있는가가 관건.
비교 기준: exp17 acc4_stoch(Adam fp32 상태) 평균 1.6181
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed
from quantlib.ef import EFState
from quantlib.optim import QAdam
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, DEVICE, ROOT,
)

LR = 6e-3
WD = 0.1
BATCH = 256


def run_once(name, state_bits, seed, train_data, val_data, vocab_size):
    set_seed(seed)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)

    ef = EFState(model)
    ef.project(acc_bits=None)
    opt = QAdam(model.parameters(), lr=LR, weight_decay=WD,
                state_bits=state_bits, stochastic=True)

    print(f"\n=== {name} (seed={seed}) ===", flush=True)
    final = None
    for step in range(1, STEPS + 1):
        x, y = get_batch(train_data, batch_size=BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ef.project(acc_bits=4, r_stochastic=True)
        if torch.isnan(loss):
            print(f"step {step}: 발산", flush=True)
            return {"name": name, "seed": seed, "final": float("inf")}
        if step % EVAL_EVERY == 0 or step == STEPS:
            final = eval_loss(model, val_data)
    print(f"final: {final:.4f}", flush=True)
    return {"name": name, "seed": seed, "final": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()
    results = []
    for seed in [42, 123]:
        results.append(run_once("fullstack", 8, seed, train_data, val_data, vocab_size))

    print("\n========== 풀스택 결과 ==========")
    for r in results:
        print(f"{r['name']} seed{r['seed']}: {r['final']:.4f}")
    mean = sum(r["final"] for r in results) / len(results)
    print(f"평균: {mean:.4f}")
    print(f"비교: EF+fp32상태 1.6181 / fp32 latent 챔피언 1.6129")
    print(f"메모리: 풀스택 ~21.6bit/param vs fp32 학습 96bit — 약 4.4배 압축")


if __name__ == "__main__":
    main()
