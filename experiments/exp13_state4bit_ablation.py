"""실험 13: 4bit 옵티마이저 상태 돌파 — ablation.

배경: exp12에서 states_4bit는 발산(inf), states_8bit는 성공(+0.005).
     4bit 발산의 원인 후보 두 가지를 분리 검증한다.

후보 1 — signed 낭비: sqrt(v)는 비음수인데 signed 격자(-7~7)를 쓰면
        양수 쪽 8레벨만 활용. unsigned(0~15)면 공짜 +1bit.
후보 2 — 분모 노이즈: v는 업데이트의 분모. SR이 주입하는 노이즈가
        m(분자)에서는 기대값 보존으로 상쇄되지만, 1/√v에서는 증폭.
        → v만 deterministic rounding이 나을 수 있다는 가설.

조건 (latent 4bit + forward 챔피언 레시피 고정, 변수는 상태 양자화 방식뿐):
  4bit_signed       : exp12 재현 통제 (발산 기대)
  4bit_unsigned     : unsigned만 적용
  4bit_unsigned_detv: unsigned + v만 deterministic
  2bit_unsigned_detv: 극한 돌파 시도
  8bit_unsigned     : 8bit 챔피언에 unsigned 적용 — 개선/불변 확인
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, set_alpha
from quantlib.optim import QAdam
from quantlib.storage import project_latent_uniform_
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, LR, WEIGHT_DECAY, DEVICE, ROOT,
)
import csv

CHAMPION_FORWARD = {"weight_bits": 2, "weight_scheme": "ternary", "scale_mode": "std"}
ANNEAL_STEPS = 1000
LATENT_BITS = 4


def run_once(name, train_data, val_data, vocab_size, **adam_kw):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), **CHAMPION_FORWARD)
    model = model.to(DEVICE)

    opt = QAdam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
                stochastic=True, **adam_kw)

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
    out = ROOT / "results" / f"exp13_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)
    return {"name": name, "final_eval_loss": final, "diverged_at": diverged_at}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("4bit_signed",        dict(state_bits=4, v_unsigned=False, v_deterministic=False)),
        ("4bit_unsigned",      dict(state_bits=4, v_unsigned=True,  v_deterministic=False)),
        ("4bit_unsigned_detv", dict(state_bits=4, v_unsigned=True,  v_deterministic=True)),
        ("2bit_unsigned_detv", dict(state_bits=2, v_unsigned=True,  v_deterministic=True)),
        ("8bit_unsigned",      dict(state_bits=8, v_unsigned=True,  v_deterministic=False)),
    ]

    results = [run_once(n, train_data, val_data, vocab_size, **kw) for n, kw in configs]

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        dv = f" (step {r['diverged_at']} 발산)" if r["diverged_at"] else ""
        print(f"{r['name']:20s} {r['final_eval_loss']:.4f}{dv}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== ablation 판정 ==========")
    import math
    if math.isfinite(res.get("4bit_unsigned", float("inf"))) != math.isfinite(res.get("4bit_signed", float("inf"))):
        print("unsigned 효과: 4bit 생사를 가름 — sqrt(v) signed 낭비가 주범이었음")
    elif math.isfinite(res.get("4bit_unsigned", float("inf"))):
        print("unsigned 단독으로 4bit 생존")
    if math.isfinite(res.get("4bit_unsigned_detv", float("inf"))) and not math.isfinite(res.get("4bit_unsigned", float("inf"))):
        print("det-v가 생사를 가름 — 분모 노이즈 가설 지지")
    elif math.isfinite(res.get("4bit_unsigned", float("inf"))) and math.isfinite(res.get("4bit_unsigned_detv", float("inf"))):
        diff = res["4bit_unsigned_detv"] - res["4bit_unsigned"]
        print(f"det-v vs stoch-v 차이: {diff:+.4f} ({'det-v 우세 — 분모 노이즈 가설 지지' if diff < -0.02 else ('stoch-v 우세' if diff > 0.02 else '무차이 — 분모 노이즈 가설 기각')})")


if __name__ == "__main__":
    main()
