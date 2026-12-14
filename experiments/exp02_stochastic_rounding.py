"""실험 02: 확률적 반올림 vs 결정적 반올림 — ternary 붕괴의 원인 검증.

배경: exp01에서 ternary(1.58bit)가 binary(1bit)보다 나쁜 이상 현상 관찰.

가설: ternary의 열화 원인은 round-to-nearest의 "0 사각지대".
     |w/scale| < 0.5인 가중치가 전부 0으로 뭉개져 정보가 죽는다.
     확률적 반올림은 기대값을 보존하므로 ternary를 회복시킬 것이다.

검증 가능한 예측:
  P1: stochastic ternary는 deterministic ternary보다 유의하게 좋다
  P2: stochastic w2도 deterministic w2보다 좋다 (같은 메커니즘이면)
  P3: binary는 sign 기반이라 stochastic의 영향이 없다 (통제 조건 역할)

측정 추가: 학습 종료 시점에 양자화된 가중치가 실제로 몇 %가 0인지(sparsity)를 기록.
가설이 맞다면 deterministic ternary의 sparsity가 stochastic보다 훨씬 높아야 함.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, QuantLinear
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, LR, WEIGHT_DECAY, DEVICE, ROOT,
)


@torch.no_grad()
def measure_quantized_sparsity(model) -> float:
    """양자화 후 실제로 0이 되는 가중치의 비율을 측정."""
    zeros, total = 0, 0
    for m in model.modules():
        if isinstance(m, QuantLinear):
            wq = m.quantize_weight(m.weight)
            zeros += (wq == 0).sum().item()
            total += wq.numel()
    return zeros / total if total else 0.0


def run_once(name, quant_kwargs, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    if quant_kwargs:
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

    sparsity = measure_quantized_sparsity(model)
    final = log[-1]["eval_loss"]
    print(f"--> final eval_loss {final:.4f} | 양자화 후 0 비율 {sparsity*100:.1f}%")

    import csv
    out = ROOT / "results" / f"exp02_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)

    return {"name": name, "final_eval_loss": final, "sparsity": sparsity}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("w2_deterministic",  {"weight_bits": 2, "stochastic": False}),
        ("w2_stochastic",     {"weight_bits": 2, "stochastic": True}),
        ("ternary_deterministic", {"weight_bits": 2, "weight_scheme": "ternary", "stochastic": False}),
        ("ternary_stochastic",    {"weight_bits": 2, "weight_scheme": "ternary", "stochastic": True}),
    ]

    results = [run_once(n, k, train_data, val_data, vocab_size) for n, k in configs]

    print("\n========== 결과 (eval loss / 양자화 후 0 비율) ==========")
    for r in results:
        print(f"{r['name']:24s} loss {r['final_eval_loss']:.4f} | zeros {r['sparsity']*100:.1f}%")

    print("\n========== 가설 검증 ==========")
    res = {r["name"]: r for r in results}
    t_d = res["ternary_deterministic"]["final_eval_loss"]
    t_s = res["ternary_stochastic"]["final_eval_loss"]
    w_d = res["w2_deterministic"]["final_eval_loss"]
    w_s = res["w2_stochastic"]["final_eval_loss"]
    print(f"P1: stochastic ternary ({t_s:.4f}) < deterministic ternary ({t_d:.4f})? "
          f"{'지지' if t_s < t_d - 0.02 else '기각/불명확'} (차이 {t_d - t_s:+.4f})")
    print(f"P2: stochastic w2 ({w_s:.4f}) < deterministic w2 ({w_d:.4f})? "
          f"{'지지' if w_s < w_d - 0.02 else '기각/불명확'} (차이 {w_d - w_s:+.4f})")
    print(f"sparsity: det_ternary {res['ternary_deterministic']['sparsity']*100:.1f}% vs "
          f"stoch_ternary {res['ternary_stochastic']['sparsity']*100:.1f}%")


if __name__ == "__main__":
    main()
