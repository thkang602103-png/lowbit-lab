"""실험 24: 경계 시연 — fp32로는 안 열리는 모델이 packed로 열리는가.

12GB 카드에서 ~800M 파라미터 모델:
  fp32 AdamW 학습: ~12.9GB 상태만으로 OOM 예상
  packed 풀스택:   ~8.7GB — 들어가야 함

측정: 각 시스템이 몇 백 스텝을 실제로 돌리는가 + 손실이 내려가는가 + 피크 메모리.
품질 벤치마크가 아니라 능력(capability) 증명 — 스텝은 300으로 제한.
"""
import sys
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
BATCH = 8          # 작은 배치 — 활성화가 아니라 상태가 지배하는 체제
STEPS = 300
LR = 6e-3
WD = 0.1

# 목표: ~800M 파라미터
N_EMBD = 2048
N_HEAD = 16
N_LAYER = 14


class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_head = N_HEAD
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD, bias=False)
        self.proj = nn.Linear(N_EMBD, N_EMBD, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(N_EMBD, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(N_EMBD, 4 * N_EMBD, bias=False)
        self.proj = nn.Linear(4 * N_EMBD, N_EMBD, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GiantGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, N_EMBD)
        self.wpe = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYER))
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def try_run(mode, train_data, vocab_size):
    print(f"\n=== {mode} 시도 ({N_EMBD}d x {N_LAYER}L) ===", flush=True)
    try:
        set_seed(42)
        model = GiantGPT(vocab_size)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"파라미터: {n_params/1e6:.0f}M", flush=True)
        if mode == "packed":
            convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
        model = model.to(DEVICE)

        if mode == "packed":
            ef = PackedEFState(model)
            opt = QAdam(model.parameters(), lr=1.5e-3, weight_decay=WD,
                        state_bits=8, stochastic=True)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

        torch.cuda.reset_peak_memory_stats()
        losses = []
        for step in range(1, STEPS + 1):
            x, y = get_batch_big(train_data, BATCH)
            _, loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if mode == "packed":
                ef.project(r_clamp=1.0, r_stochastic=True)
            losses.append(loss.item())
            if step % 100 == 0:
                peak = torch.cuda.max_memory_allocated() / 1e9
                print(f"step {step} | loss {loss.item():.4f} | peak {peak:.2f}GB", flush=True)
            if torch.isnan(loss):
                print(f"step {step}: 발산", flush=True)
                break

        peak = torch.cuda.max_memory_allocated() / 1e9
        verdict = "성공 — 학습 진행" if len(losses) == STEPS else "부분 진행"
        print(f"[{mode}] {verdict} | 최종 loss {losses[-1]:.4f} (초기 {losses[0]:.4f}) | peak {peak:.2f}GB", flush=True)
        del model, opt
        if mode == "packed":
            del ef
        torch.cuda.empty_cache()
        return {"mode": mode, "ran": True, "final": losses[-1], "first": losses[0], "peak": peak}

    except torch.cuda.OutOfMemoryError:
        print(f"[{mode}] CUDA OOM — 이 모델은 이 시스템으로 학습 불가", flush=True)
        torch.cuda.empty_cache()
        return {"mode": mode, "ran": False, "peak": 0}


def main():
    train_data, val_data, vocab_size = load_big_data()
    results = []
    print("fp32 기존 측정: 완주했으나 peak 14.13GB — 물리 VRAM 초과, 페이징 기어감")
    results.append(try_run("packed", train_data, vocab_size))

    print("\n========== 경계 시연 결과 ==========")
    for r in results:
        if r["ran"]:
            print(f"{r['mode']:8s}: 학습됨 — loss {r['first']:.2f} → {r['final']:.2f} | peak {r['peak']:.2f}GB")
        else:
            print(f"{r['mode']:8s}: CUDA OOM — 학습 불가")


if __name__ == "__main__":
    main()
