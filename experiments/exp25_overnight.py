"""실험 25 (야간): 격자-상대 학습률 법칙 정식화 + 장기전.

Phase A: 크기 x lr 스윕 — 법칙 검증: 붕괴 경계가 lr/scale로 결정되는가?
  sizes: S(128d/4L) M(512d/6L) L(1024d/10L) XL(2048d/14L=705M)
  lrs:   6e-3, 3e-3, 1.5e-3, 6e-4, 2e-4
  seeds: 42, 123 / batch 8 / 300 스텝 / 풀스택 packed
  폭발 조기 중단: loss > 50 이면 중단 (시간 절약)
Phase B: fp32 통제 — XL, lr 1.5e-3, 300스텝 (페이징 감수)
Phase C: 장기전 — packed XL, lr 1.5e-3, 2000스텝 궤적

모든 결과는 results/exp25_overnight.csv 에 즉시 append — 크래시해도 누적 보존.
"""
import csv
import gc
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantlib import convert_to_quant, set_seed
from quantlib.efpacked import PackedEFState
from quantlib.optim import QAdam
from exp20_scaleup import load_big_data, get_batch_big

DEVICE = torch.device("cuda")
BLOCK_SIZE = 128
BATCH = 8
WD = 0.1
CSV_PATH = Path("results/exp25_overnight.csv")

SMOKE = os.environ.get("SMOKE") == "1"

SIZES = {
    "S":  (128, 4),
    "M":  (512, 6),
    "L":  (1024, 10),
    "XL": (2048, 14),
}
LRS = [6e-4, 1.5e-3, 3e-3, 6e-3, 1.2e-2, 2.4e-2]  # 붕괴 경계 탐지용 확장
SEEDS = [42, 123]
SWEEP_STEPS = 300
LONGRUN_STEPS = 2000
EXPLODE_THRESH = 50.0

if SMOKE:
    SIZES = {"S": (128, 4)}
    LRS = [1.5e-3]
    SEEDS = [42]
    SWEEP_STEPS = 20
    LONGRUN_STEPS = 0


def make_gpt(d, n_layer, vocab_size):
    n_head = max(1, d // 64)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)

        def forward(self, x):
            B, T, C = x.shape
            q, k, v = self.qkv(x).split(d, dim=2)
            q = q.view(B, T, n_head, C // n_head).transpose(1, 2)
            k = k.view(B, T, n_head, C // n_head).transpose(1, 2)
            v = v.view(B, T, n_head, C // n_head).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(d, 4 * d, bias=False)
            self.proj = nn.Linear(4 * d, d, bias=False)

        def forward(self, x):
            return self.proj(F.gelu(self.fc(x)))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.attn = Attn()
            self.ln2 = nn.LayerNorm(d)
            self.mlp = MLP()

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            return x + self.mlp(self.ln2(x))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(vocab_size, d)
            self.wpe = nn.Embedding(BLOCK_SIZE, d)
            self.blocks = nn.ModuleList(Block() for _ in range(n_layer))
            self.ln_f = nn.LayerNorm(d)
            self.lm_head = nn.Linear(d, vocab_size, bias=False)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
            for block in self.blocks:
                x = block(x)
            logits = self.lm_head(self.ln_f(x))
            if targets is None:
                return logits, None
            return logits, F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    return GPT()


def mean_scale(model):
    vals = []
    for m in model.modules():
        for attr in ("_ef_scale", "_pef_scale"):
            if hasattr(m, attr):
                vals.append(getattr(m, attr).mean().item())
    return sum(vals) / max(len(vals), 1)


def log_row(row):
    exists = CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def stamp():
    return datetime.now().strftime("%H:%M:%S")


def train_run(mode, size_name, lr, seed, steps, train_data, vocab_size):
    d, n_layer = SIZES[size_name]
    row = {"mode": mode, "seed": seed, "size": size_name, "d": d, "layers": n_layer,
           "lr": lr, "scale": "", "ratio": "", "steps_target": steps}
    t0 = time.time()
    try:
        set_seed(seed)
        model = make_gpt(d, n_layer, vocab_size)
        n_params = sum(p.numel() for p in model.parameters())
        row["params_m"] = round(n_params / 1e6, 1)
        if mode in ("packed", "longrun"):
            convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
        model = model.to(DEVICE)
        if mode in ("packed", "longrun"):
            ef = PackedEFState(model)
            opt = QAdam(model.parameters(), lr=lr, weight_decay=WD, state_bits=8, stochastic=True)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
        scale = mean_scale(model) if mode in ("packed", "longrun") else 0.0
        row["scale"] = f"{scale:.5f}"
        row["ratio"] = f"{lr / scale:.3f}" if scale else ""

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        losses = []
        exploded = False
        for step in range(1, steps + 1):
            x, y = get_batch_big(train_data, BATCH)
            _, loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if mode in ("packed", "longrun"):
                ef.project(r_clamp=1.0, r_stochastic=True)
            lv = loss.item()
            losses.append(lv)
            if step % 100 == 0 or (mode == "longrun" and step % 200 == 0):
                print(f"[{stamp()}] {mode}/{size_name}/lr{lr}/s{seed} step {step}: loss {lv:.3f}", flush=True)
            if lv != lv or lv > EXPLODE_THRESH:  # NaN or explosion
                print(f"[{stamp()}] {mode}/{size_name}/lr{lr}/s{seed} step {step}: 폭발({lv:.1f}) — 중단", flush=True)
                exploded = True
                break

        row["steps_done"] = len(losses)
        row["exploded"] = int(exploded)
        row["final"] = f"{losses[-1]:.4f}"
        row["loss100"] = f"{losses[99]:.4f}" if len(losses) >= 100 else ""
        row["loss300"] = f"{losses[299]:.4f}" if len(losses) >= 300 else ""
        row["peak_gb"] = f"{torch.cuda.max_memory_allocated() / 1e9:.2f}"
        row["elapsed_s"] = round(time.time() - t0, 1)
        del model, opt
        if mode in ("packed", "longrun"):
            del ef
    except torch.cuda.OutOfMemoryError:
        row["steps_done"] = 0
        row["exploded"] = ""
        row["final"] = "OOM"
        row["loss100"] = row["loss300"] = ""
        row["peak_gb"] = ""
        row["elapsed_s"] = round(time.time() - t0, 1)
        print(f"[{stamp()}] {mode}/{size_name}/lr{lr}/s{seed}: OOM", flush=True)
    except Exception as e:
        row["steps_done"] = -1
        row["final"] = f"ERR:{type(e).__name__}"
        print(f"[{stamp()}] {mode}/{size_name}/lr{lr}/s{seed}: 오류 {e}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    log_row(row)
    return row


def main():
    print(f"[{stamp()}] === exp25 야간 실험 시작 ===", flush=True)
    train_data, val_data, vocab_size = load_big_data()

    # Phase A: 크기 x lr 스윕
    for seed in SEEDS:
        for size_name in SIZES:
            for lr in LRS:
                print(f"[{stamp()}] --- packed {size_name} lr={lr} seed={seed} ---", flush=True)
                train_run("packed", size_name, lr, seed, SWEEP_STEPS, train_data, vocab_size)

    if not SMOKE:
        # Phase B: fp32 통제 (XL, 안정 lr)
        print(f"[{stamp()}] --- fp32 통제 XL lr=1.5e-3 ---", flush=True)
        train_run("fp32", "XL", 1.5e-3, 42, SWEEP_STEPS, train_data, vocab_size)

        # Phase C: 장기전
        print(f"[{stamp()}] --- 장기전 packed XL lr=1.5e-3 x {LONGRUN_STEPS}스텝 ---", flush=True)
        train_run("longrun", "XL", 1.5e-3, 42, LONGRUN_STEPS, train_data, vocab_size)

    # 자기 분석: 붕괴 여부를 ratio 순으로
    print(f"\n[{stamp()}] === 분석: ratio(lr/scale) vs 결과 ===", flush=True)
    if CSV_PATH.exists():
        with open(CSV_PATH) as f:
            rows = [r for r in csv.DictReader(f) if r["mode"] == "packed"]
        rows.sort(key=lambda r: (r["size"], float(r["ratio"] or 0)))
        for r in rows:
            print(f"{r['size']:3s} s{r['seed']} ratio {float(r['ratio'] or 0):6.2f} | "
                  f"{'폭발' if r['exploded'] == '1' else '안정'} final {r['final']}", flush=True)
    print(f"[{stamp()}] === 야간 실험 완료 ===", flush=True)


if __name__ == "__main__":
    main()
