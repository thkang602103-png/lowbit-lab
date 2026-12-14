"""실험 04: 스케일 모드 — 분산 보존 가설 검증.

배경 이론: 가우시안 가중치에서 absmean = 0.798σ.
  양자화 값이 ±scale로 고정되면 양자화 후 분산 = scale² = 0.64σ² → 분산 36% 축소.
  초기화는 원래 분산 기준으로 설계되어 있으므로, 신호가 층을 지나며 시든다.
  scale = std로 잡으면 분산이 보존되어 학습이 잘 될 것이다.

조건 (전부 hard, α=1 — annealing과 변수 분리):
  binary_absmean   : XNOR-Net 원형 스케일
  binary_std       : 분산 보존 스케일
  ternary_absmean  : BitNet 원형 스케일
  ternary_std      : 분산 보존 스케일

예측:
  P1: binary_std < binary_absmean (분산 보존 효과가 가장 깨끗하게 나타남)
  P2: ternary_std < ternary_absmean
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, LR, WEIGHT_DECAY, DEVICE, ROOT,
)


def run_once(name, quant_kwargs, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), **quant_kwargs)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    print(f"\n=== {name} ===")
    log = []
    for step in range(1, STEPS + 1):
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    final = log[-1]["eval_loss"]

    import csv
    out = ROOT / "results" / f"exp04_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)

    return {"name": name, "final_eval_loss": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("binary_absmean",  {"weight_bits": 1, "weight_scheme": "binary", "scale_mode": "absmean"}),
        ("binary_std",      {"weight_bits": 1, "weight_scheme": "binary", "scale_mode": "std"}),
        ("ternary_absmean", {"weight_bits": 2, "weight_scheme": "ternary", "scale_mode": "absmean"}),
        ("ternary_std",     {"weight_bits": 2, "weight_scheme": "ternary", "scale_mode": "std"}),
    ]

    results = [run_once(n, k, train_data, val_data, vocab_size) for n, k in configs]

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        print(f"{r['name']:20s} {r['final_eval_loss']:.4f}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== 가설 검증 ==========")
    b_diff = res["binary_absmean"] - res["binary_std"]
    t_diff = res["ternary_absmean"] - res["ternary_std"]
    print(f"P1 binary:  std 효과 {b_diff:+.4f} ({'지지' if b_diff > 0.03 else '기각/불명확'})")
    print(f"P2 ternary: std 효과 {t_diff:+.4f} ({'지지' if t_diff > 0.03 else '기각/불명확'})")
    print("(판정 기준 0.03 = 이 벤치마크의 GPU 비결정성 노이즈 바닥)")
    print(f"\n참고: fp32 = 1.5482 / annealing 적용 전 ternary_hard = 1.9619")


if __name__ == "__main__":
    main()
