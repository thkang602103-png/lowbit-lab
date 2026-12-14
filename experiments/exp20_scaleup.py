"""실험 20: 스케일업 검증 — 법칙들은 6배 큰 세계에서도 서는가.

설계 원칙: 데이터도 함께 키운다 — 안 그러면 fp32가 과적합으로 무너져 비교 무의미.
  모델: N_EMBD 128→256, N_LAYER 4→6 → 0.82M → ~4.8M (약 6배)
  데이터: tinyshakespeare(1.1MB) → 셰익스피어 전집(5.5MB, 같은 도메인 약 5배)

검증 질문 (사전 기록):
  Q1: acc4_stoch이 pure_sr를 큰 폭으로 이기는가 — EF 법칙의 스케일 불변성
      (0.82M에서는 +0.13이었음. 6배에서도 유사한 폭이면 법칙 생존)
  Q2: acc4_stoch이 fp32 통제에 얼마나 근접하는가 — 순수 저비트의 스케일 한계

조건 (batch256, lr6e-3, wd0.1 — 검증된 순수 세계 레시피 그대로):
  fp32       : 통제 — 양자화 없는 순수 fp32 학습
  pure_sr    : 순수 ternary + SR 투영
  acc4_stoch : 순수 ternary + EF, 잔차 4bit 확률적 반올림
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
import urllib.request

from quantlib import convert_to_quant, set_seed
from quantlib.ef import EFState
from exp01_bitwidth_sweep import eval_loss, DEVICE, ROOT, STEPS, EVAL_EVERY
from exp08_pure_ternary import freeze_scales, project_ternary_frozen_

# ---- 스케일업 모델 설정 ----
N_EMBD = 256
N_HEAD = 8
N_LAYER = 6
BLOCK_SIZE = 128
LR = 6e-3
WD = 0.1
BATCH = 256

CORPUS_URL = "https://www.gutenberg.org/files/100/100-0.txt"


def load_big_data():
    path = ROOT / "data" / "shakespeare_complete.txt"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        print("셰익스피어 전집 다운로드 중...")
        urllib.request.urlretrieve(CORPUS_URL, path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    print(f"코퍼스 크기: {len(text)/1e6:.1f}M chars")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def get_batch_big(data, batch_size):
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (batch_size,))
    x = torch.stack([data[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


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


class BigGPT(nn.Module):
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


def run_once(name, mode, train_data, val_data, vocab_size):
    set_seed(42)
    model = BigGPT(vocab_size)
    n_params = sum(p.numel() for p in model.parameters())
    if mode != "fp32":
        convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)

    ef = None
    if mode == "sr":
        freeze_scales(model)
        project_ternary_frozen_(model, stochastic=False)
    elif mode == "ef":
        ef = EFState(model)
        ef.project(acc_bits=None)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    print(f"\n=== {name} ({mode}, {n_params/1e6:.2f}M params) ===", flush=True)
    final = None
    best = float("inf")
    for step in range(1, STEPS + 1):
        x, y = get_batch_big(train_data, BATCH)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if mode == "sr":
            project_ternary_frozen_(model, stochastic=True)
        elif mode == "ef":
            ef.project(acc_bits=4, r_stochastic=True)

        if torch.isnan(loss):
            print(f"step {step}: 발산", flush=True)
            return {"name": name, "final": float("inf"), "best": float("inf")}
        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            final = el
            best = min(best, el)
            print(f"step {step} | eval {el:.4f}", flush=True)
    print(f"final: {final:.4f} / best: {best:.4f}", flush=True)
    return {"name": name, "final": final, "best": best}


def main():
    train_data, val_data, vocab_size = load_big_data()
    results = []
    for name, mode in [("fp32", "fp32"), ("pure_sr", "sr"), ("acc4_stoch", "ef")]:
        results.append(run_once(name, mode, train_data, val_data, vocab_size))

    print("\n========== 스케일업(6x) 결과 ==========")
    for r in results:
        print(f"{r['name']:12s} final {r['final']:.4f} / best {r['best']:.4f}")
    res = {r["name"]: r for r in results}
    print("\n========== 법칙 검증 ==========")
    if "acc4_stoch" in res and "pure_sr" in res:
        diff = res["pure_sr"]["final"] - res["acc4_stoch"]["final"]
        print(f"Q1 EF 우위: {diff:+.4f} (0.82M에서는 +0.13) — {'스케일 불변 생존' if diff > 0.05 else '축소/소멸 — 스케일 의존'}")
    if "fp32" in res and "acc4_stoch" in res:
        gap = res["acc4_stoch"]["final"] - res["fp32"]["final"]
        print(f"Q2 fp32 대비 격차: {gap:+.4f}")
    print("참고: fp32의 best-final 격차가 크면 과적합 체제 — 데이터 확장 한계 각주")


if __name__ == "__main__":
    main()
