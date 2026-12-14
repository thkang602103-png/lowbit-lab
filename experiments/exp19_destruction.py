"""실험 19: 파괴 검증 배터리 — EF 서사가 진짜인가.

사용자 의심 (정당한 과학적 의심): 저비트 잔차가 잘 되는 게 혹시 양자화가
작동 안 해서가 아닌가? 또는 '기억'이 아니라 '노이즈'가 본질 아닌가?
계측 검사로 양자화 실재는 확인됨. 이제 기능적 파괴 테스트.

조건 (batch256, lr6e-3, wd0.1, seed42 — exp15/16과 동일):
  acc1_stoch    : 잔차 1bit — 정보가 너무 없어 망가져야 정상
  garbage_fresh : r을 매 스텝 새 균일노이즈[-1,1]로 교체 — 장부 파괴.
                  기억이 본질이면 참패해야 함. 단 노이즈 크기가 격자보다 커서
                  SR과도 다른 파괴적 조건
  garbage_frozen: r을 초기에 한 번만 랜덤 설정 후 영구 동결 —
                  분포는 유지하되 갱신(=기억)만 파괴. 편향 왜곡 기대

판정 기준 (사전 기록):
  acc1_stoch >= 1.75 또는 garbage가 1.62 근처면 → 서사 붕괴, 재해석 필요
  acc1_stoch < 1.70 이고 garbage들이 나쁘면 → 서사 생존
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, QuantLinear
from quantlib.ef import EFState
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, DEVICE, ROOT,
)

LR = 6e-3
WD = 0.1
BATCH = 256


@torch.no_grad()
def garbage_project(model, mode, frozen=None):
    """장부 파괴 투영. fresh: 매번 새 노이즈 / frozen: 초기 고정 노이즈."""
    for m in model.modules():
        if not isinstance(m, QuantLinear):
            continue
        w = m.weight
        scale = m._frozen_scale
        u = w / scale
        if mode == "fresh":
            r = torch.rand_like(u) * 2 - 1  # uniform[-1, 1]
        else:
            r = frozen[m]
        q = torch.round(u + r).clamp(-1.0, 1.0)
        w.copy_(q * scale)


def run_once(name, mode, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)

    ef = None
    frozen = None
    if mode == "acc1":
        ef = EFState(model)
        ef.project(acc_bits=None)
    else:
        # garbage 모드는 EFState의 scale 로직을 재사용하되 r은 쓰레기로
        for m in model.modules():
            if isinstance(m, QuantLinear):
                m._frozen_scale = m.weight.detach().std(dim=-1, keepdim=True).clamp(min=1e-8).clone()
        # 초기 격자화 (r=0과 동일)
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, QuantLinear):
                    q = torch.round(m.weight / m._frozen_scale).clamp(-1.0, 1.0)
                    m.weight.copy_(q * m._frozen_scale)
        if mode == "frozen":
            frozen = {m: (torch.rand_like(m.weight) * 2 - 1)
                      for m in model.modules() if isinstance(m, QuantLinear)}

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    print(f"\n=== {name} ({mode}) ===", flush=True)
    final = None
    for step in range(1, STEPS + 1):
        x, y = get_batch(train_data, batch_size=BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if mode == "acc1":
            ef.project(acc_bits=1, r_stochastic=True)
        else:
            garbage_project(model, mode, frozen)

        if torch.isnan(loss):
            print(f"step {step}: 발산", flush=True)
            return {"name": name, "final": float("inf")}
        if step % EVAL_EVERY == 0 or step == STEPS:
            final = eval_loss(model, val_data)
    print(f"final: {final:.4f}", flush=True)
    return {"name": name, "final": final}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()
    results = []
    for name, mode in [("acc1_stoch", "acc1"), ("garbage_fresh", "fresh"), ("garbage_frozen", "frozen")]:
        results.append(run_once(name, mode, train_data, val_data, vocab_size))

    print("\n========== 파괴 테스트 결과 ==========")
    for r in results:
        print(f"{r['name']:16s} {r['final']:.4f}")
    print("\n참조: acc4_stoch 1.6239 / acc2_stoch 1.7103 / pure_sr 1.7568 / fp32acc 1.6463")
    print("판정: acc1이 1.7 미만이고 garbage가 멀쩡하면 → 기억 서사 붕괴, 노이즈 서사로 재해석")


if __name__ == "__main__":
    main()
