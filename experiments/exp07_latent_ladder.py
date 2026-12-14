"""실험 07: latent 정밀도 사다리 — 몰래 공책을 몇 bit까지 찢을 수 있는가.

배경: 지금까지의 모든 저비트 학습은 latent weight가 FP32라는 전제 위에 있었다.
     이 실험은 optimizer step 후 latent를 저비트 격자로 투영해서,
     저장소 정밀도가 학습 dynamics에 미치는 영향을 측정한다.

핵심 예측 (메커니즘 기반):
  Adam의 업데이트 크기는 대략 lr 스케일(~3e-3). latent를 b비트로 자르면
  격자 간격은 max|w|/(2^(b-1)-1). 업데이트가 격자 간격보다 작아지는 지점에서
  결정적 반올림은 업데이트를 증발시켜 학습이 멈춘다.
  → 결정적 반올림은 어딘가에서 급격히 붕괴하고, 확률적 반올림은 더 버틴다.

forward는 전부 챔피언 레시피(ternary + annealing + std)로 동일 — 변수는 저장소뿐.

조건:
  latent_fp32     : 투영 없음 (통제 = exp05 챔피언 재현)
  latent8_det     : 8bit 저장, 결정적
  latent4_det     : 4bit 저장, 결정적
  latent4_stoch   : 4bit 저장, 확률적
  latent2_det     : 2bit 저장, 결정적 — 격자 간격이 커서 증발 예상
  latent2_stoch   : 2bit 저장, 확률적 — 최후의 보루

메모리 관점 해석: latent4가 성립하면 가중치 메모리 1/8, latent2면 1/16.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, set_alpha
from quantlib.storage import project_latent_uniform_
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, LR, WEIGHT_DECAY, DEVICE, ROOT,
)
import csv

CHAMPION_FORWARD = {"weight_bits": 2, "weight_scheme": "ternary", "scale_mode": "std"}
ANNEAL_STEPS = 1000


def run_once(name, latent_bits, latent_stoch, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), **CHAMPION_FORWARD)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    desc = "fp32" if latent_bits is None else f"{latent_bits}bit/{'stoch' if latent_stoch else 'det'}"
    print(f"\n=== {name} (forward: ternary+anneal+std, storage: {desc}) ===")
    log = []
    for step in range(1, STEPS + 1):
        set_alpha(model, min(1.0, step / ANNEAL_STEPS))
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        # --- 핵심: 저장소 정밀도 제약. optimizer step 직후 latent를 격자로 투영 ---
        if latent_bits is not None:
            project_latent_uniform_(model, latent_bits, stochastic=latent_stoch)

        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    final = log[-1]["eval_loss"]
    out = ROOT / "results" / f"exp07_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)
    return {"name": name, "final_eval_loss": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    configs = [
        ("latent_fp32",     None, False),
        ("latent8_det",     8,    False),
        ("latent4_det",     4,    False),
        ("latent4_stoch",   4,    True),
        ("latent2_det",     2,    False),
        ("latent2_stoch",   2,    True),
    ]

    results = []
    for name, bits, stoch in configs:
        results.append(run_once(name, bits, stoch, train_data, val_data, vocab_size))

    print("\n========== 결과 (final eval loss) ==========")
    for r in results:
        print(f"{r['name']:16s} {r['final_eval_loss']:.4f}")

    res = {r["name"]: r["final_eval_loss"] for r in results}
    print("\n========== 분석 ==========")
    print(f"참고: fp32 베이스라인 1.5482 / 챔피언(latent 무제한) exp05 재현값 위 latent_fp32 행 참조")
    if "latent4_det" in res and "latent4_stoch" in res:
        diff = res["latent4_det"] - res["latent4_stoch"]
        print(f"4bit에서 stochastic 효과: {diff:+.4f} ({'stochastic 승' if diff > 0.03 else '차이 없음/반전'})")
    if "latent2_det" in res and "latent2_stoch" in res:
        diff = res["latent2_det"] - res["latent2_stoch"]
        print(f"2bit에서 stochastic 효과: {diff:+.4f} ({'stochastic 승' if diff > 0.03 else '차이 없음/반전'})")


if __name__ == "__main__":
    main()
