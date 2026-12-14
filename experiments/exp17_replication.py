"""실험 17: 복제 검증 — acc4_stoch > fp32acc는 진짜인가.

exp16의 최대 이상 현상: 4bit 확률적 잔차(1.6239)가 무결점 fp32 잔차(1.6463)를 이김.
해석 후보: (a) 노이즈-정규화 스위트스팟 (b) 단일 seed 우연.
seed 2개 추가로 핵심 대조를 복제 — 연구 전체의 헤드라인이 걸린 검증.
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

LR = 6e-3
WD = 0.1
BATCH = 256


def run_once(name, acc_bits, r_stoch, seed, train_data, val_data, vocab_size):
    set_seed(seed)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)

    ef = EFState(model)
    ef.project(acc_bits=None)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    print(f"\n=== {name} (seed={seed}) ===", flush=True)
    final = None
    for step in range(1, STEPS + 1):
        x, y = get_batch(train_data, batch_size=BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ef.project(acc_bits=acc_bits, r_stochastic=r_stoch)
        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            final = el
            if step % 1000 == 0:
                print(f"step {step} | eval {el:.4f}", flush=True)
    print(f"final: {final:.4f}", flush=True)
    return {"name": name, "seed": seed, "final": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()
    results = []
    for seed in [123, 456]:
        results.append(run_once("fp32acc", None, False, seed, train_data, val_data, vocab_size))
        results.append(run_once("acc4_stoch", 4, True, seed, train_data, val_data, vocab_size))

    print("\n========== 복제 결과 ==========")
    print("조건            seed42    seed123   seed456   평균")
    agg = {}
    for r in results:
        agg.setdefault(r["name"], {})[r["seed"]] = r["final"]
    baseline = {"fp32acc": 1.6463, "acc4_stoch": 1.6239}
    for name in ["fp32acc", "acc4_stoch"]:
        seeds = agg.get(name, {})
        vals = [baseline[name]] + [seeds.get(s, float("nan")) for s in [123, 456]]
        mean = sum(vals) / len(vals)
        print(f"{name:12s}    {vals[0]:.4f}    {vals[1]:.4f}    {vals[2]:.4f}    {mean:.4f}")


if __name__ == "__main__":
    main()
