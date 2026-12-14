"""실험 22: 실물 증명 — 학습에서 패킹 저장까지, 완전한 사슬.

증명 사슬:
  1. 4.8M 모델을 풀스택 레시피로 학습 (ternary 격자 + EF acc4 stoch + Adam 8bit)
  2. 최종 가중치를 2bit로 실제 패킹 — 저장 바이트 실측
  3. 패킹에서 복원한 가중치가 원본과 bitwise 동일함을 검증 — '저장=모델' 증명
  4. 커널 추론 스팟체크 + 샘플 텍스트 생성
  5. fp32 대비 실제 메모리 바이트 회계
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, QuantLinear
from quantlib.ef import EFState
from quantlib.optim import QAdam
from quantlib.packed import pack_ternary, unpack_ternary, ternary_matmul
from exp01_bitwidth_sweep import eval_loss, DEVICE, STEPS, EVAL_EVERY
from exp20_scaleup import BigGPT, load_big_data, get_batch_big, BATCH, LR, WD


def main():
    train_data, val_data, vocab_size = load_big_data()

    # ---- 1. 풀스택 학습 ----
    set_seed(42)
    model = BigGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)
    ef = EFState(model)
    ef.project(acc_bits=None)
    opt = QAdam(model.parameters(), lr=LR, weight_decay=WD,
                state_bits=8, stochastic=True)

    print("=== 풀스택 학습 시작 ===", flush=True)
    final = None
    for step in range(1, STEPS + 1):
        x, y = get_batch_big(train_data, BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ef.project(acc_bits=4, r_stochastic=True)
        if step % EVAL_EVERY == 0 or step == STEPS:
            final = eval_loss(model, val_data)
            print(f"step {step} | eval {final:.4f}", flush=True)

    # ---- 2. 패킹 저장 + 3. bitwise 복원 검증 ----
    print("\n=== 패킹 저장 검증 ===", flush=True)
    total_fp32_bytes = 0
    total_packed_bytes = 0
    all_exact = True
    packed_store = {}
    for name, m in model.named_modules():
        if not isinstance(m, QuantLinear):
            continue
        scale = m._ef_scale
        q = torch.round(m.weight.detach() / scale).clamp(-1, 1)
        # 격자 정합성: 복원이 원본과 bitwise 동일한가
        rec = unpack_ternary(pack_ternary(q), q.shape[1]) * scale
        exact = torch.equal(rec, m.weight.detach())
        all_exact &= exact
        packed_store[name] = (pack_ternary(q), scale)
        total_fp32_bytes += m.weight.numel() * 4
        total_packed_bytes += packed_store[name][0].numel() + scale.numel() * 4
    print(f"bitwise 복원 정확: {all_exact}")
    print(f"가중치 저장: fp32 {total_fp32_bytes/1e6:.1f}MB → packed {total_packed_bytes/1e6:.2f}MB "
          f"({total_fp32_bytes/total_packed_bytes:.1f}x 압축)")

    # ---- 4. 커널 추론 스팟체크 ----
    name0 = [n for n, m in model.named_modules() if isinstance(m, QuantLinear)][0]
    m0 = dict(model.named_modules())[name0]
    pw, sc = packed_store[name0]
    xt = torch.randn(8, m0.weight.shape[1], device=DEVICE)
    ref = xt @ m0.weight.detach().t()
    got = ternary_matmul(xt, pw, sc.squeeze())
    print(f"커널 추론 오차: {(ref-got).abs().max().item():.2e}")

    # ---- 5. 샘플 생성 ----
    text = (Path("data/shakespeare_complete.txt").read_text(encoding="utf-8", errors="ignore"))
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    model.eval()
    prompt = torch.tensor([[stoi.get(c, 0) for c in "To be, or not to be"]], device=DEVICE)
    out = prompt.clone()
    with torch.no_grad():
        for _ in range(200):
            idx = out[:, -128:]
            logits, _ = model(idx)
            probs = torch.softmax(logits[0, -1] / 0.8, dim=-1)
            nxt = torch.multinomial(probs, 1)
            out = torch.cat([out, nxt.view(1, 1)], dim=1)
    sample = "".join(itos[i] for i in out[0].tolist())
    print(f"\n=== 생성 샘플 (ternary 2bit 패킹 모델) ===\n{sample[:400]}")

    # ---- 6. 최종 회계 ----
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== 최종 회계 ===")
    print(f"학습 eval loss: {final:.4f} (fp32 통제 1.4232 / pure_sr 1.6715)")
    print(f"모델 파라미터: {n_params/1e6:.2f}M")
    print(f"가중치 영구 저장: {total_packed_bytes/1e6:.2f}MB (fp32의 1/{total_fp32_bytes/total_packed_bytes:.0f})")


if __name__ == "__main__":
    main()
