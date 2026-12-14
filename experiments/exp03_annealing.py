"""실험 03: 정밀도 커리큘럼(annealing) — 첫 번째 성능 기법.

아이디어: 학습 초기에는 양자화를 끄고(α=0), 스텝이 지나며 점진적으로 강하게(α→1).
         w_eff = w + α·(quantize(w) - w)

가설: 초반의 자유로운 탐색으로 좋은 유역(basin)을 먼저 찾은 뒤 저비트 제약을
     서서히 걸면, 처음부터 저비트인 것보다 좋은 최종 손실에 도달한다.
     특히 붕괴가 컸던 ternary에서 효과가 클 것.

반대 가설(이것도 가능): 처음부터 저비트 노이즈 속에서 학습된 네트워크가 오히려
     노이즈에 강건하게 적응한다. 중간에 제약을 거는 게 오히려 충격이다.
     → 어느 쪽이든 측정하면 답이 나온다.

조건 (전부 2000스텝, 동일 seed):
  w2_hard        : α=1 처음부터 (exp01 챔피언 재현 통제)
  w2_anneal      : α를 0→1로 1000스텝에 걸쳐 선형 증가
  ternary_hard   : α=1 처음부터
  ternary_anneal : α를 0→1로 1000스텝에 걸쳐 선형 증가
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, set_alpha
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, LR, WEIGHT_DECAY, DEVICE, ROOT,
)

ANNEAL_STEPS = 1000


def run_once(name, quant_kwargs, anneal, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    if quant_kwargs:
        convert_to_quant(model, exclude_names=frozenset({"lm_head"}), **quant_kwargs)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    print(f"\n=== {name} ===")
    log = []
    for step in range(1, STEPS + 1):
        if anneal:
            set_alpha(model, min(1.0, step / ANNEAL_STEPS))
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            alpha_now = min(1.0, step / ANNEAL_STEPS) if anneal else 1.0
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el, "alpha": alpha_now})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f} | a={alpha_now:.2f}")

    final = log[-1]["eval_loss"]

    import csv
    out = ROOT / "results" / f"exp03_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss", "alpha"])
        writer.writeheader()
        writer.writerows(log)

    return {"name": name, "final_eval_loss": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("w2_hard",         {"weight_bits": 2}, False),
        ("w2_anneal",       {"weight_bits": 2}, True),
        ("ternary_hard",    {"weight_bits": 2, "weight_scheme": "ternary"}, False),
        ("ternary_anneal",  {"weight_bits": 2, "weight_scheme": "ternary"}, True),
    ]

    results = [run_once(n, k, a, train_data, val_data, vocab_size) for n, k, a in configs]

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        print(f"{r['name']:20s} {r['final_eval_loss']:.4f}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== 기법 효과 ==========")
    print(f"w2:      annealing 효과 {res['w2_hard'] - res['w2_anneal']:+.4f} "
          f"({'개선!' if res['w2_anneal'] < res['w2_hard'] else '악화'})")
    print(f"ternary: annealing 효과 {res['ternary_hard'] - res['ternary_anneal']:+.4f} "
          f"({'개선!' if res['ternary_anneal'] < res['ternary_hard'] else '악화'})")
    print(f"\n참고: fp32 베이스라인 = 1.5482, exp01 w2 챔피언 = 1.6904")


if __name__ == "__main__":
    main()
