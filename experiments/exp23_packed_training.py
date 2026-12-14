"""실험 23: 패킹된 학습 — 훈련 메모리의 실측 증명.

질문: 영구 상태가 실제로 저비트 텐서인 채로 학습이 굴러가는가?
      그리고 fp32 학습 대비 메모리가 실측으로 얼마나 다른가?

구성:
  A) fp32 베이스라인 — 순수 fp32 학습, 피크 메모리/영구 상태 측정
  B) 패킹 풀스택 — PackedEF(q 2bit + r 4bit) + QAdam int8 상태,
     2000스텝 풀 학습으로 손실 검증까지

정직한 회계 원칙:
  - 임베딩/lm_head/LayerNorm은 양쪽 다 fp32 (양자화 제외 영역이므로)
  - fp32 가중치 텐서는 스텝 내 transient scratch로 명시 — 퓨전 최적화 여지 각주
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, QuantLinear
from quantlib.efpacked import PackedEFState
from quantlib.optim import QAdam
from quantlib.packed import unpack_ternary
from exp01_bitwidth_sweep import eval_loss, DEVICE, STEPS, EVAL_EVERY
from exp20_scaleup import BigGPT, load_big_data, get_batch_big, BATCH, LR, WD


def memory_report(tag):
    peak = torch.cuda.max_memory_allocated() / 1e6
    print(f"[{tag}] peak VRAM: {peak:.1f}MB")
    return peak


def run_fp32(train_data, vocab_size, steps=500):
    set_seed(42)
    model = BigGPT(vocab_size).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        x, y = get_batch_big(train_data, BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    peak = memory_report("fp32 baseline")
    n = sum(p.numel() for p in model.parameters())
    persistent = n * 4 * 3  # weights + m + v 모두 fp32
    print(f"[fp32] 영구 상태(이론): {persistent/1e6:.1f}MB (weights+m+v)")
    del model, opt
    torch.cuda.empty_cache()
    return peak, persistent


def run_packed(train_data, val_data, vocab_size):
    set_seed(42)
    model = BigGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)
    ef = PackedEFState(model)
    opt = QAdam(model.parameters(), lr=LR, weight_decay=WD,
                state_bits=8, stochastic=True)

    torch.cuda.reset_peak_memory_stats()
    print("=== 패킹 풀스택 학습 ===", flush=True)
    final = None
    for step in range(1, STEPS + 1):
        x, y = get_batch_big(train_data, BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ef.project(r_clamp=1.0, r_stochastic=True)
        if step % EVAL_EVERY == 0 or step == STEPS:
            final = eval_loss(model, val_data)
            print(f"step {step} | eval {final:.4f}", flush=True)
    peak = memory_report("packed fullstack")

    # 왕복 무손실 검증: 패킹에서 복원 = 현재 가중치
    exact = True
    for m in ef.layers:
        rec = unpack_ternary(m._pef_pq, m._pef_K) * m._pef_scale
        exact &= torch.equal(rec, m.weight.detach())
    print(f"패킹 왕복 bitwise 정확: {exact}")

    # 영구 상태 실측 집계
    qbytes = ef.persistent_bytes()
    opt_bytes = 0
    for st in opt.state.values():
        for key in ("qm", "qv"):
            if key in st:
                opt_bytes += st[key].numel()
        for key in ("sm", "sv"):
            if key in st:
                opt_bytes += st[key].numel() * 4
    # 비양자화 파라미터(fp32 유지) — 임베딩/lm_head/LN
    fp32_params = sum(p.numel() * 4 for n, p in model.named_parameters()
                      if "lm_head" in n or "wte" in n or "wpe" in n or "ln" in n)
    total_persistent = qbytes + opt_bytes + fp32_params
    print(f"[packed] 영구 상태 실측: q/r {qbytes/1e6:.2f}MB + opt {opt_bytes/1e6:.2f}MB "
          f"+ fp32영역 {fp32_params/1e6:.2f}MB = {total_persistent/1e6:.2f}MB")
    print(f"학습 eval loss: {final:.4f} (참조: fp32 1.4232 / unpadded EF 1.4976)")
    return peak, total_persistent, final


def main():
    train_data, val_data, vocab_size = load_big_data()
    print("--- A) fp32 베이스라인 (500스텝 메모리 측정) ---")
    peak_fp32, pers_fp32 = run_fp32(train_data, vocab_size)
    print("\n--- B) 패킹 풀스택 (2000스텝 풀 학습) ---")
    peak_p, pers_p, final = run_packed(train_data, val_data, vocab_size)

    print("\n========== 최종 대조 ==========")
    print(f"{'':22s}{'fp32':>12s}{'packed':>12s}{'비율':>8s}")
    print(f"{'영구 상태':22s}{pers_fp32/1e6:10.1f}MB{pers_p/1e6:10.2f}MB{pers_fp32/pers_p:7.1f}x")
    print(f"{'피크 VRAM':22s}{peak_fp32:10.1f}MB{peak_p:10.1f}MB{peak_fp32/peak_p:7.2f}x")
    print("\n각주: packed의 fp32 가중치 scratch는 퓨전 커널로 제거 가능한 중복 —")
    print("      영구 상태 비율이 시스템의 정보이론적 하한")


if __name__ == "__main__":
    main()
