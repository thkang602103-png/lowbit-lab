"""실험 14: Lion 상태 정밀도 사다리 — B 전선의 최종 결전.

배경: exp12/13에서 Adam 상태는 8bit까지만 생존, 4bit는 모든 수술(√v, unsigned,
     det-v)에도 발산. 원인은 재양자화 피드백 루프 + m/√v 비율 의존 구조.

이론적 예측 (실험 전 기록):
  Lion은 sign() 업데이트 — 부호만 맞으면 크기 오차는 무관.
  sign은 완벽한 디노이저이므로 Lion의 비트-성능 곡선은 Adam보다 평탄할 것.
  특히 4bit에서 Adam(inf) vs Lion(생존?)이 갈림길.

조건 (latent 4bit + forward 챔피언 고정, lr=1e-3 — sign 업데이트라 Adam보다 낮춤):
  lion_fp32 : 통제 — Lion이 이 태스크에서 기본적으로 되는가
  lion_8bit : bitsandbytes 영역
  lion_4bit : Adam이 전멸한 지점 — 예측의 시금석
  lion_2bit : 파괴 실험
참조값: qadam_fp32 1.6862 / qadam_8bit 1.6878 / sgd 2.6443 (exp12)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, set_alpha
from quantlib.optim import QLion
from quantlib.storage import project_latent_uniform_
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, WEIGHT_DECAY, DEVICE, ROOT,
)
import csv

CHAMPION_FORWARD = {"weight_bits": 2, "weight_scheme": "ternary", "scale_mode": "std"}
ANNEAL_STEPS = 1000
LATENT_BITS = 4
LION_LR = 1e-3


def run_once(name, train_data, val_data, vocab_size, state_bits):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), **CHAMPION_FORWARD)
    model = model.to(DEVICE)

    opt = QLion(model.parameters(), lr=LION_LR, weight_decay=WEIGHT_DECAY,
                state_bits=state_bits, stochastic=True)

    print(f"\n=== {name} ===")
    log = []
    diverged_at = None
    for step in range(1, STEPS + 1):
        set_alpha(model, min(1.0, step / ANNEAL_STEPS))
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        project_latent_uniform_(model, LATENT_BITS, stochastic=True)

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"step {step}: 발산 — 중단")
            log.append({"step": step, "train_loss": float("inf"), "eval_loss": float("inf")})
            diverged_at = step
            break

        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    final = log[-1]["eval_loss"]
    out = ROOT / "results" / f"exp14_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)
    return {"name": name, "final_eval_loss": final, "diverged_at": diverged_at}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("lion_fp32", None),
        ("lion_8bit", 8),
        ("lion_4bit", 4),
        ("lion_2bit", 2),
    ]

    results = [run_once(n, train_data, val_data, vocab_size, b) for n, b in configs]

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        dv = f" (step {r['diverged_at']} 발산)" if r["diverged_at"] else ""
        print(f"{r['name']:12s} {r['final_eval_loss']:.4f}{dv}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== Adam vs Lion 내성 비교 ==========")
    print(f"{'bits':>5} {'Adam':>10} {'Lion':>10}")
    print(f"{'fp32':>5} {'1.6862':>10} {res.get('lion_fp32', float('nan')):>10.4f}")
    print(f"{'8bit':>5} {'1.6878':>10} {res.get('lion_8bit', float('nan')):>10.4f}")
    print(f"{'4bit':>5} {'inf':>10} {res.get('lion_4bit', float('nan')):>10.4f}")
    print(f"{'2bit':>5} {'inf':>10} {res.get('lion_2bit', float('nan')):>10.4f}")


if __name__ == "__main__":
    main()
