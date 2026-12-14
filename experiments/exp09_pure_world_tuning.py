"""실험 09: 순수 격자 세계의 생존 조건 — weight decay/LR/배치 가설 검증.

배경: exp08에서 순수 ternary 저장 + stochastic 투영으로 학습이 성립함을 확인 (1.8981).
     챔피언(1.61)과의 격차를 메우는 것이 이번 목표.

가설 H1 (주력): weight decay는 격자 세계에서 체계적인 살인자다.
  매 스텝 w ← w·(1-lr·wd)의 수축력이 0 방향 플립을 누적시켜
  그래디언트 신호를 상쇄한다. wd=0이면 크게 개선될 것.
  (FP 세계 정규화 이득과 격자 세계 독성의 트레이드오프 — 흥미로운 긴장)

가설 H2: SR 노이즈는 업데이트 크기에 비례. LR을 절반으로 줄이면
  스텝당 노이즈가 줄어 같은 스텝에서는 느려도 최종 도달점은 나아질 수 있다.

가설 H3: 배치를 키우면 그래디언트 노이즈가 줄어 SR의 랜덤워크가
  더 일관된 방향으로 drift한다. (단 계산량 증가 — 통제 주의)

통제: exp08 pure_ternary_stoch = 1.8981 (wd=0.1, lr=3e-3, batch=64)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, DEVICE, ROOT,
)
from exp08_pure_ternary import freeze_scales, project_ternary_frozen_
import csv


def run_once(name, lr, wd, batch_size, train_data, val_data, vocab_size, steps=STEPS):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)
    freeze_scales(model)
    project_ternary_frozen_(model, stochastic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    print(f"\n=== {name} (lr={lr}, wd={wd}, batch={batch_size}) ===")
    log = []
    for step in range(1, steps + 1):
        x, y = get_batch(train_data, batch_size=batch_size)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        project_ternary_frozen_(model, stochastic=True)

        if step % EVAL_EVERY == 0 or step == steps:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    final = log[-1]["eval_loss"]
    out = ROOT / "results" / f"exp09_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)
    return {"name": name, "final_eval_loss": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        # 이름, lr, wd, batch — 통제 조건(lr 3e-3, wd 0.1, batch 64) 대비 변수 하나씩
        ("wd0",           3e-3,   0.0, 64),   # H1 검증
        ("wd0_lr_half",   1.5e-3, 0.0, 64),   # H1+H2
        ("wd0_batch256",  3e-3,   0.0, 256),  # H1+H3
    ]

    results = [run_once(n, lr, wd, bs, train_data, val_data, vocab_size) for n, lr, wd, bs in configs]

    print("\n========== 결과 (final eval loss) ==========")
    print(f"{'통제: exp08 wd0.1 기준':30s} 1.8981")
    for r in results:
        print(f"{r['name']:30s} {r['final_eval_loss']:.4f}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== 가설 검증 ==========")
    if "wd0" in res:
        print(f"H1 (weight decay 독성): wd0 {res['wd0']:.4f} vs wd0.1 1.8981 → "
              f"{'지지' if res['wd0'] < 1.8981 - 0.03 else '기각/불명확'} (차이 {1.8981 - res['wd0']:+.4f})")


if __name__ == "__main__":
    main()
