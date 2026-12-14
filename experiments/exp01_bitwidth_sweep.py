"""실험 01: 가중치 bitwidth 스윕 — 저비트 학습의 손실 지형도.

연구 질문: 소형 트랜스포머의 가중치를 몇 bit까지 줄여도 학습이 성립하는가?

설계:
  - 벤치마크: 문자 단위 tiny-GPT, TinyShakespeare next-token 예측
  - 변수: 가중치 bitwidth만. 활성화/그래디언트/옵티마이저는 전부 FP32 유지 (변수 분리)
  - 조건: fp32, 8, 4, 2 bit (uniform), 1.58bit (ternary), 1bit (binary)
  - 통제: 동일 seed, 동일 스텝 수, 동일 하이퍼파라미터
  - 측정: eval loss 곡선. 벽시계 시간도 기록하되 해석은 하지 않음
         (fake quantization은 순수 FP보다 느린 게 정상 — 속도는 커널 문제, 학습 dynamics가 연구 대상)

주의: lm_head는 문헌 관례에 따라 양자화에서 제외.
      임베딩 출력은 정보 밀도가 높아 저비트화가 어렵다고 알려져 있음 — 이것 자체가 후속 실험 주제.
"""
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantlib import convert_to_quant, set_seed

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- 하이퍼파라미터 (모든 조건 공통, 통제 변수) ----
N_EMBD = 128
N_HEAD = 4
N_LAYER = 4
BLOCK_SIZE = 128
BATCH_SIZE = 64
STEPS = 2000
EVAL_EVERY = 250
EVAL_ITERS = 50
LR = 3e-3
WEIGHT_DECAY = 0.1

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


# ---- 데이터 ----
def load_data():
    data_path = ROOT / "data" / "tinyshakespeare.txt"
    data_path.parent.mkdir(exist_ok=True)
    if not data_path.exists():
        print("TinyShakespeare 다운로드 중...")
        urllib.request.urlretrieve(SHAKESPEARE_URL, data_path)
    text = data_path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars), stoi, itos


def get_batch(data: torch.Tensor, batch_size: int = BATCH_SIZE):
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (batch_size,))
    x = torch.stack([data[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


# ---- 모델: nanoGPT 축소판. 모든 행렬곱이 nn.Linear라 저비트 변환이 깔끔함 ----
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        assert N_EMBD % N_HEAD == 0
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


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int):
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


# ---- 학습 ----
@torch.no_grad()
def eval_loss(model, val_data):
    model.eval()
    losses = []
    for _ in range(EVAL_ITERS):
        x, y = get_batch(val_data, batch_size=BATCH_SIZE)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def run_once(name, quant_kwargs, train_data, val_data, vocab_size):
    set_seed(42)
    model = TinyGPT(vocab_size)
    n_params = sum(p.numel() for p in model.parameters())
    if quant_kwargs:
        convert_to_quant(model, exclude_names=frozenset({"lm_head"}), **quant_kwargs)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    print(f"\n=== {name} (params: {n_params/1e6:.2f}M) ===")
    t0 = time.time()
    log = []
    for step in range(1, STEPS + 1):
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0 or step == STEPS:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    total_time = time.time() - t0
    final = log[-1]["eval_loss"]

    import csv
    out = ROOT / "results" / f"exp01_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)

    return {"name": name, "final_eval_loss": final, "time": total_time, "log": log}


def main():
    print(f"device: {DEVICE} | gpu: {torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else '-'}")
    train_data, val_data, vocab_size, _, _ = load_data()
    print(f"vocab_size={vocab_size}, train tokens={len(train_data)/1e6:.2f}M")

    configs = [
        ("fp32", {}),
        ("w8", {"weight_bits": 8}),
        ("w4", {"weight_bits": 4}),
        ("w2", {"weight_bits": 2}),
        ("ternary_1.58bit", {"weight_bits": 2, "weight_scheme": "ternary"}),
        ("binary_1bit", {"weight_bits": 1, "weight_scheme": "binary"}),
    ]

    results = []
    for name, kwargs in configs:
        results.append(run_once(name, kwargs, train_data, val_data, vocab_size))

    print("\n========== 최종 결과 (eval loss, 낮을수록 좋음) ==========")
    base = results[0]["final_eval_loss"]
    for r in results:
        delta = r["final_eval_loss"] - base
        print(
            f"{r['name']:18s} loss {r['final_eval_loss']:.4f} "
            f"(fp32 대비 {'baseline' if delta == 0 else f'+{delta:.4f}'}) | {r['time']:.0f}s"
        )

    import json
    summary = [
        {"name": r["name"], "final_eval_loss": r["final_eval_loss"], "time": r["time"]}
        for r in results
    ]
    with open(ROOT / "results" / "exp01_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
