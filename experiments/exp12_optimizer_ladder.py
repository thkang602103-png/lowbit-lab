"""실험 12: 옵티마이저 상태 정밀도 사다리 — 메모리 전쟁의 두 번째 전선.

배경: exp07에서 가중치 latent를 4bit로 찢는 데 성공 (1.6811, 챔피언 대비 +0.07).
     그러나 Adam 상태(m,v)는 fp32 8바이트/파라미터 — 4bit 가중치(0.5B)의 16배.
     저비트 학습의 실전 메모리는 옵티마이저가 지배한다.

연구 질문: Adam의 m/v 상태를 몇 bit까지 찢어도 학습이 성립하는가?

설계: 시스템 전체는 챔피언 레시피로 고정
  - forward: ternary + annealing + std
  - latent 저장: 4bit uniform stochastic 투영 (exp07 성공 구성)
  - 변수는 오직 옵티마이저 상태 정밀도

조건:
  states_fp32   : 통제 — exp07 latent4_stoch 재현 기대값 1.68 부근
  states_8bit   : 알려진 수준 확인 (bitsandbytes 영역)
  states_4bit   : 미개척 — SR이 버티는가
  states_2bit   : 파괴 실험
  sgd_zero      : 상태 0바이트 하한선. lr은 대략적 추정(3e-2) — 참고용

메모리 회계 (파라미터당 영구 상태, 스케일 무시):
  fp32 Adam: 가중치 0.5B(4bit) + 상태 8B = 8.5B
  8bit 성공 시: 0.5B + 2B = 2.5B  (fp32 학습 대비 ~6배 압축)
  4bit 성공 시: 0.5B + 1B = 1.5B  (fp32 학습 대비 ~10배 압축)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, set_alpha
from quantlib.optim import QAdam, PlainSGD
from quantlib.storage import project_latent_uniform_
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, LR, WEIGHT_DECAY, DEVICE, ROOT,
)
import csv

CHAMPION_FORWARD = {"weight_bits": 2, "weight_scheme": "ternary", "scale_mode": "std"}
ANNEAL_STEPS = 1000
LATENT_BITS = 4


def run_once(name, opt_kind, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), **CHAMPION_FORWARD)
    model = model.to(DEVICE)

    if opt_kind == "sgd":
        opt = PlainSGD(model.parameters(), lr=3e-2)
    else:
        state_bits = {"fp32": None, "8bit": 8, "4bit": 4, "2bit": 2}[opt_kind]
        opt = QAdam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
                    state_bits=state_bits, stochastic=True)

    print(f"\n=== {name} (optimizer: {opt_kind}) ===")
    log = []
    for step in range(1, STEPS + 1):
        set_alpha(model, min(1.0, step / ANNEAL_STEPS))
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        project_latent_uniform_(model, LATENT_BITS, stochastic=True)

        if torch.isnan(loss) or torch.isinf(loss):
            # 발산도 측정 결과다 — 크래시 대신 기록하고 이 조건은 중단
            print(f"step {step}: 발산 — 이 조건은 여기서 중단")
            log.append({"step": step, "train_loss": float("inf"), "eval_loss": float("inf")})
            break

        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    final = log[-1]["eval_loss"]
    out = ROOT / "results" / f"exp12_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)
    return {"name": name, "final_eval_loss": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("states_fp32", "fp32"),
        ("states_8bit", "8bit"),
        ("states_4bit", "4bit"),
        ("states_2bit", "2bit"),
        ("sgd_zero_state", "sgd"),
    ]

    results = [run_once(n, k, train_data, val_data, vocab_size) for n, k in configs]

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        print(f"{r['name']:16s} {r['final_eval_loss']:.4f}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== 메모리 효율 판정 ==========")
    ctrl = res.get("states_fp32")
    if ctrl:
        for name, mem in [("states_8bit", "2.5B/param"), ("states_4bit", "1.5B/param")]:
            if name in res:
                gap = res[name] - ctrl
                verdict = "실전 채택 가능" if gap < 0.03 else ("애매" if gap < 0.1 else "손실 큼")
                print(f"{name}: 통제 대비 {gap:+.4f} — {mem} ({verdict})")


if __name__ == "__main__":
    main()
