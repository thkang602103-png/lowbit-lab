"""실험 15: 오차 피드백 vs 확률적 반올림 — 순수 저비트 세계의 노이즈 정면공략.

배경: exp08-11에서 순수 ternary 세계는 1.78에 정체. 같은 forward 구조가
     fp32 latent로는 1.61에 도달 — 격차의 100%는 학습 dynamics 노이즈.
     SR은 매번 동전을 던지는 무기억 무작위성. EF(델타-시그마)는 반올림 오차를
     빚으로 기억해 청산하는 결정론 — 노이즈가 아니라 정확한 가계부.

이론적 예측 (실험 전 기록):
  P1: EF(fp32acc)가 SR보다 좋다 — 랜덤워크 노이즈가 없으므로
  P2: r은 ±0.5 격자로 자동 bounded — 따라서 acc 4bit로도 충분
      (넓은 범위가 아니라 격자 내 해상도만 필요하기 때문)
  P3: 둘 다 맞다면 "ternary 1.58bit + r 4bit ≈ 5.6bit/param" 세계가
      fp32 latent(32bit) 세계에 근접 — 순수 저장의 실용화

조건 (전부 batch256, lr6e-3, wd0.1 — exp10 챔피언 pure-world 설정):
  pure_sr    : SR 투영 — exp10 lr6 재현 통제 (기대값 ~1.78)
  ef_fp32acc : EF + 잔차 fp32 — EF 성능 상한
  ef_acc8    : EF + r 8bit
  ef_acc4    : EF + r 4bit — 예측의 시금석
  ef_acc2    : EF + r 2bit — 파괴 실험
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
from exp08_pure_ternary import freeze_scales, project_ternary_frozen_
import csv

LR = 6e-3
WD = 0.1
BATCH = 256


def run_once(name, mode, acc_bits, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)

    if mode == "sr":
        freeze_scales(model)
        project_ternary_frozen_(model, stochastic=False)  # 초기 격자화
        ef = None
    else:
        ef = EFState(model)
        ef.project(acc_bits=None)  # 초기 격자화 (r=0에서 round와 동일)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    label = f"acc={'fp32' if acc_bits is None else str(acc_bits)+'bit'}"
    print(f"\n=== {name} ({mode}, {label}) ===")
    log = []
    for step in range(1, STEPS + 1):
        x, y = get_batch(train_data, batch_size=BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if mode == "sr":
            project_ternary_frozen_(model, stochastic=True)
        else:
            ef.project(acc_bits=acc_bits)

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"step {step}: 발산 — 중단")
            log.append({"step": step, "train_loss": float("inf"), "eval_loss": float("inf")})
            break

        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    final = log[-1]["eval_loss"]
    out = ROOT / "results" / f"exp15_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)
    return {"name": name, "final_eval_loss": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("pure_sr",    "sr", None),
        ("ef_fp32acc", "ef", None),
        ("ef_acc8",    "ef", 8),
        ("ef_acc4",    "ef", 4),
        ("ef_acc2",    "ef", 2),
    ]

    results = [run_once(n, m, a, train_data, val_data, vocab_size) for n, m, a in configs]

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        print(f"{r['name']:12s} {r['final_eval_loss']:.4f}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== 예측 검증 ==========")
    if "ef_fp32acc" in res and "pure_sr" in res:
        diff = res["pure_sr"] - res["ef_fp32acc"]
        print(f"P1 (EF > SR): {diff:+.4f} — {'지지' if diff > 0.03 else '기각/불명확'}")
    if "ef_acc4" in res and "ef_fp32acc" in res:
        diff = res["ef_acc4"] - res["ef_fp32acc"]
        print(f"P2 (acc4 ≈ acc fp32): 격차 {diff:+.4f} — {'지지 — 4bit로 충분' if abs(diff) < 0.04 else '기각'}")
    print(f"참조: fp32 latent 챔피언 1.6129 / 순수 fp32 1.5482")
    print(f"메모리 회계: ternary(1.58bit) + r(4bit) ≈ 5.6bit/param vs fp32 latent 32bit")


if __name__ == "__main__":
    main()
