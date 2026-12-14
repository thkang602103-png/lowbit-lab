"""실험 08: 순수 저비트 저장 — 최종 보스 직접 돌파.

설정: 가중치는 ternary 격자 {-1, 0, +1}·scale 위에서만 존재한다.
     FP32 latent도, forward 양자화 장치도, annealing도 없다.
     매 optimizer step 후 가중치를 격자로 재투영할 뿐.

설계상 주의점:
  1. scale은 초기화 시점에 계산해 동결. 재계산하면 격자 자기참조로 수축 나선
     (on-grid 가중치에서 scale을 재측정하면 scale이 매번 줄어드는 죽음의 나선)
  2. forward는 weight_bits=None — 양자화가 필요 없다. 가중치가 태생적으로 격자 값
  3. annealing 불가 — 비교할 FP 카피가 존재하지 않는 세계이므로.
     이 실험은 "챔피언 레시피가 latent FP32를 얼마나 전제했는가"도 겸해서 답한다

예측:
  det:   업데이트 증발로 사실상 학습 정지 (exp07의 det 붕괴와 같은 메커니즘)
  stoch: 확률적 반올림이 기대값을 보존 — 학습은 되지만 노이즈가 클 것.
         격자 간격이 scale/2로 크므로 exp07의 uniform 2bit보다 험난할 것
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, QuantLinear
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, LR, WEIGHT_DECAY, DEVICE, ROOT,
)
import csv


@torch.no_grad()
def freeze_scales(model):
    """각 QuantLinear의 초기 scale을 계산해 저장해둔다 (std 기준, per-row)."""
    for m in model.modules():
        if isinstance(m, QuantLinear):
            m._frozen_scale = m.weight.std(dim=-1, keepdim=True).clamp(min=1e-8)


@torch.no_grad()
def project_ternary_frozen_(model, stochastic: bool):
    """동결된 scale 기준으로 가중치를 ternary 격자 {-1,0,+1}·scale에 재투영."""
    for m in model.modules():
        if not isinstance(m, QuantLinear):
            continue
        w = m.weight
        scale = m._frozen_scale
        x_scaled = w / scale
        if stochastic:
            floor = torch.floor(x_scaled)
            prob = (x_scaled - floor).clamp(0.0, 1.0)
            x_q = floor + torch.bernoulli(prob)
        else:
            x_q = torch.round(x_scaled)
        x_q = x_q.clamp(-1.0, 1.0)
        w.copy_(x_q * scale)


def run_once(name, stochastic, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    # weight_bits=None: forward 양자화 없음. QuantLinear 껍데기만 사용
    # (투영 대상 식별용). 가중치는 투영에 의해 격자 위에 태어나고 격자 위에 죽는다
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)
    freeze_scales(model)
    # 순수 세계에서는 가중치가 격자 위에서 태어난다 — 초기화도 투영
    project_ternary_frozen_(model, stochastic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    print(f"\n=== {name} (순수 ternary 저장, stochastic={stochastic}) ===")
    log = []
    for step in range(1, STEPS + 1):
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        project_ternary_frozen_(model, stochastic=stochastic)

        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    final = log[-1]["eval_loss"]
    out = ROOT / "results" / f"exp08_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)
    return {"name": name, "final_eval_loss": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    results = [
        run_once("pure_ternary_det", False, train_data, val_data, vocab_size),
        run_once("pure_ternary_stoch", True, train_data, val_data, vocab_size),
    ]

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        print(f"{r['name']:22s} {r['final_eval_loss']:.4f}")
    print("\n참고 기준선:")
    print("  fp32 baseline           1.5482")
    print("  latent fp32 챔피언      1.6129 (ternary+anneal+std forward)")
    print("  latent 4bit stoch       1.6811")
    print("  무학습 기준 loss         4.1744 (ln 65, 균등분포)")


if __name__ == "__main__":
    main()
