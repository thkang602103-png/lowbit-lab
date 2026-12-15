"""프로덕션 학습 루프 — 저비트 풀스택으로 진짜 LM을 학습한다.

- 데이터: data/fineweb.bin (uint16, memory-mapped) — 마지막 1%는 val
- bf16 autocast forward/backward, fp32 마스터/옵티마이저
- PackedEFState(2bit 가중치+4bit 잔차) + QAdam(8bit 상태)
- 주기적 val loss / 생성 샘플 / 패킹 체크포인트 / tok-per-sec 측정
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantlib import convert_to_quant, set_seed
from quantlib.efpacked import PackedEFState
from quantlib.optim import QAdam
from modeling.gpt import GPT

DEVICE = torch.device("cuda")
ROOT = Path(__file__).resolve().parent.parent


class TokenData:
    """uint16 bin을 memmap으로 — train/val 분할, 랜덤 윈도우 배치."""

    def __init__(self, bin_path, seq_len):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        n = len(self.data)
        self.split = int(n * 0.99)

    def batch(self, batch_size, split="train"):
        lo = 0 if split == "train" else self.split
        hi = self.split if split == "train" else len(self.data)
        ix = torch.randint(lo, hi - self.seq_len - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(self.data[i:i + self.seq_len].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1:i + self.seq_len + 1].astype(np.int64)) for i in ix])
        return x.to(DEVICE), y.to(DEVICE)


def evaluate(model, data, batch_size, n_batches=10):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = data.batch(batch_size, "val")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            tot += loss.item()
    model.train()
    return tot / n_batches


def save_packed_checkpoint(model, ef, opt, step, cfg, path):
    """패킹 상태 전체 저장 (수정 완료판)."""
    return _save_fixed(model, ef, opt, step, cfg, path)
    ckpt = {"step": step, "config": cfg, "model_fp32exempt": {}, "quant": {}}
    for name, m in model.named_modules():
        if hasattr(m, "_pef_q"):
            ckpt["quant"][name] = {
                "q": m._pef_q.cpu(), "r": m._pef_r.cpu(), "scale": m._pef_scale.cpu(),
                "shape": list(m.weight.shape),
            }
    for name, p in model.named_parameters():
        if p.ndim < 2 or "lm_head" in name:  # fp32 exempt: embeddings/ln/lm_head
            ckpt["model_fp32exempt"][name] = p.detach().cpu()
    ckpt["opt_state"] = opt.state_dict()
    torch.save(ckpt, path)


def train(
    run_name="pilot",
    vocab_size=32000,
    d=768, n_layer=12,
    seq_len=256,
    batch_size=32,
    steps=10000,
    lr=None,               # None이면 법칙 기반 안전값: 3/d
    warmup=300,
    eval_every=500,
    bin_path=None,
    seed=42,
    log_csv=None,
):
    cfg = dict(d=d, n_layer=n_layer, seq_len=seq_len, batch_size=batch_size,
               steps=steps, vocab_size=vocab_size, seed=seed)
    lr = lr if lr else 3.0 / d   # exp26 법칙: 경계 lr×d≈10 → 안전 마진 3배
    cfg["lr"] = lr
    bin_path = bin_path or ROOT / "data" / "fineweb.bin"
    log_csv = log_csv or ROOT / "results" / f"{run_name}_log.csv"
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    set_seed(seed)
    data = TokenData(bin_path, seq_len)
    model = GPT(vocab_size, d, n_layer, block_size=seq_len)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)
    ef = PackedEFState(model)
    n_params = sum(p.numel() for p in model.parameters())
    opt = QAdam(model.parameters(), lr=lr, weight_decay=0.1, state_bits=8, stochastic=True)
    print(f"[{run_name}] {n_params/1e6:.1f}M params | lr {lr:.2e} | batch {batch_size}x{seq_len}", flush=True)

    tok_per_step = batch_size * seq_len
    t0 = time.time()
    tokens_seen = 0
    with open(log_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "val_loss", "tok_per_s", "elapsed_s"])

        for step in range(1, steps + 1):
            # cosine decay with warmup (fp32 관행이 격자 세계에서도 통하는지는 실전 데이터가 답할 것)
            if step < warmup:
                cur_lr = lr * step / warmup
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * prog)))
            for g in opt.param_groups:
                g["lr"] = cur_lr

            x, y = data.batch(batch_size)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ef.project(r_clamp=1.0, r_stochastic=True)
            tokens_seen += tok_per_step
            lv = loss.item()
            if step > warmup and (lv != lv or lv > 15.0):
                print(f"step {step}: 폭발 감지(loss {lv:.1f}) — 자동 중단", flush=True)
                writer.writerow([step, f"{lv:.4f}", "EXPLODED", 0, int(time.time()-t0)])
                return model

            if step % eval_every == 0 or step == steps:
                vl = evaluate(model, data, batch_size)
                el = time.time() - t0
                tps = tokens_seen / el
                print(f"[{time.strftime('%H:%M:%S')}] step {step} | train {loss.item():.3f} | val {vl:.3f} | {tps/1e3:.1f}k tok/s", flush=True)
                writer.writerow([step, f"{loss.item():.4f}", f"{vl:.4f}", int(tps), int(el)])
                f.flush()
                save_packed_checkpoint(model, ef, opt, step, cfg, ckpt_dir / f"{run_name}_latest.pt")

    # 마지막 생성 샘플
    model.eval()
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(ROOT / "data" / "tokenizer.json"))
        prompt = torch.tensor([tok.encode("The").ids], device=DEVICE)
        out = model.generate(prompt, 100)
        print("샘플:", tok.decode(out[0].tolist())[:300], flush=True)
    except Exception as e:
        print("샘플 생성 스킵:", e, flush=True)
    return model


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="pilot")
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--n_layer", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bin", default=None)
    args = ap.parse_args()
    train(run_name=args.run_name, d=args.d, n_layer=args.n_layer,
          batch_size=args.batch_size, steps=args.steps, lr=args.lr, bin_path=args.bin)


def load_packed_checkpoint(model, ef, opt, path):
    """패킹 체크포인트 복원 — 저장된 int8/니블/2bit 상태를 그대로 되돌린다."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mods = dict(model.named_modules())
    for name, blob in ckpt["quant"].items():
        m = mods[name]
        m._pef_q = blob["q"].to(DEVICE)
        m._pef_r = blob["r"].to(DEVICE)
        m._pef_scale = blob["scale"].to(DEVICE)
        # 가중치 scratch도 격자 값으로 재구성 (bitwise 일치해야 함)
        from quantlib.packed import unpack_ternary
        q_int = unpack_ternary(m._pef_q, m.weight.numel()).view(m.weight.shape).float() - 1.0
        m.weight.data.copy_(q_int * m._pef_scale)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, t in ckpt["model_fp32exempt"].items():
            params[name].copy_(t.to(DEVICE))
    opt.load_state_dict(ckpt["opt_state"])
    return ckpt["step"], ckpt["config"]


# === 수정판 (2024-12-15): 속성명 오류(_pef_q→_pef_pq) + 임베딩 누락 수정 ===
# 아래 정의가 위의 것을 덮어쓴다 (python last-wins)

def _save_fixed(model, ef, opt, step, cfg, path):
    """패킹 상태 전체 저장 — 수정판: 실제 속성명 사용 + 비양자화 파라미터 전부."""
    ckpt = {"step": step, "config": cfg, "fp32": {}, "quant": {}}
    name_of = {m: n for n, m in model.named_modules()}
    for m in ef.layers:
        ckpt["quant"][name_of[m]] = {
            "pq": m._pef_pq.cpu(), "pr": m._pef_pr.cpu(),
            "scale": m._pef_scale.cpu(), "K": m._pef_K,
            "shape": list(m.weight.shape),
        }
    # 양자화 레이어의 weight를 제외한 모든 파라미터 (임베딩/LN/lm_head) 저장
    quant_weights = {m.weight for m in ef.layers}
    for name, p in model.named_parameters():
        if p not in quant_weights:
            ckpt["fp32"][name] = p.detach().cpu()
    ckpt["opt_state"] = opt.state_dict()
    torch.save(ckpt, path)


def _load_fixed_impl(model, ef, opt, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mods = dict(model.named_modules())
    from quantlib.packed import unpack_ternary
    for name, blob in ckpt["quant"].items():
        m = mods[name]
        m._pef_pq = blob["pq"].to(DEVICE)
        m._pef_pr = blob["pr"].to(DEVICE)
        m._pef_scale = blob["scale"].to(DEVICE)
        m._pef_K = blob["K"]
        q_int = unpack_ternary(m._pef_pq, m._pef_K)
        m.weight.data.copy_(q_int * m._pef_scale)
    with torch.no_grad():
        params = dict(model.named_parameters())
        for name, t in ckpt["fp32"].items():
            params[name].copy_(t.to(DEVICE))
    opt.load_state_dict(ckpt["opt_state"])
    return ckpt["step"], ckpt["config"]
