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
from quantlib.optim import QAdam, QMuon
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


def measure_vitals(model, ef, prev_pq, opt=None):
    """패킹 상태 생체신호 — 폭발의 범행 현장 카메라 (shakedown3b가 3연 폭발했으나
    fp32 계기판엔 살인범이 안 잡혀서 추가. 범인은 패킹 상태에 있다는 가설).

    과부하 가설의 측정 형태:
      edge:  잔차 눈금이 장부 끝(-8/+7)에 못 박힌 비율 — 장부 포화. 압력이 장부 용량을 넘으면
             빚이 clamp로 소각되며 추적 실패 → 과부하의 직접 증거
      rload: 장부 충전률 (mean|n| / 8) — 평소 얼마나 찼는가
      flip:  직전 평가 이후 격자값이 뒤집힌 비율 — 격자 맥동 (exp26의 flip 포화 직접 측정)
      q0:    0인 가중치 비율 — ternary 분포 붕괴 감시
      ln_mean/ln_min, lmh_max, wte_max: fp32 면제영역 압력계 (3b 부검값과 비교용)
    레이어당 언팩 임시 텐서는 수 MB라 학습 VRAM에 영향 없음.
    """
    from quantlib.packed import unpack_ternary, unpack_int4
    edge_n = tot_n = q_zero = q_tot = flips = 0
    abs_sum = 0.0
    new_prev = []
    with torch.no_grad():
        if ef is not None:
            for i, m in enumerate(ef.layers):
                n = unpack_int4(m._pef_pr, m._pef_K)
                edge_n += ((n <= -8) | (n >= 7)).sum().item()
                abs_sum += n.abs().sum().item()
                tot_n += n.numel()
                q = unpack_ternary(m._pef_pq, m._pef_K)
                q_zero += (q == 0).sum().item()
                q_tot += q.numel()
                if prev_pq is not None:
                    qp = unpack_ternary(prev_pq[i], m._pef_K)
                    flips += (q != qp).sum().item()
                new_prev.append(m._pef_pq.clone())

        ln_means = [p.mean().item() for n, p in model.named_parameters()
                    if "ln" in n and n.endswith("weight") and p.ndim == 1]
        params = dict(model.named_parameters())
        quant_ok = tot_n > 0
        vit = {
            "edge": edge_n / tot_n if quant_ok else float("nan"),
            "rload": (abs_sum / tot_n) / 8.0 if quant_ok else float("nan"),
            "flip": (flips / q_tot) if prev_pq is not None and q_tot else float("nan"),
            "q0": q_zero / q_tot if quant_ok else float("nan"),
            "ln_mean": sum(ln_means) / len(ln_means),
            "ln_min": min(ln_means),
            "lmh_max": params["lm_head.weight"].abs().max().item(),
            "wte_max": params["wte.weight"].abs().max().item(),
            "vfloor": float("nan"),
            "vfloor_lmh": float("nan"),
        }
        # v바닥 감시 — qv=0 좌표 비율. 점화 순간 포착용: 폭발 전에 바닥이 먼저 넓어지는가?
        if opt is not None:
            name_of = {p: n for n, p in model.named_parameters()}
            vf_sum = vf_cnt = 0
            for p, st in opt.state.items():
                if "qv" in st:
                    vf_sum += (st["qv"] == 0).sum().item()
                    vf_cnt += st["qv"].numel()
                    if name_of.get(p) == "lm_head.weight":
                        vit["vfloor_lmh"] = (st["qv"] == 0).float().mean().item()
            if vf_cnt:
                vit["vfloor"] = vf_sum / vf_cnt
    return vit, new_prev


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
    control_fp32=False,
    grad_accum=1,
    use_compile=False,
    bf16_scratch=True,
    use_ckpt=False,
    use_muon=False,
    muon_lr=0.02,
):
    cfg = dict(d=d, n_layer=n_layer, seq_len=seq_len, batch_size=batch_size,
               steps=steps, vocab_size=vocab_size, seed=seed, grad_accum=grad_accum)
    lr = lr if lr else 3.0 / d   # exp26 법칙: 경계 lr×d≈10 → 안전 마진 3배
    cfg["lr"] = lr
    bin_path = bin_path or ROOT / "data" / "fineweb.bin"
    log_csv = log_csv or ROOT / "results" / f"{run_name}_log.csv"
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    set_seed(seed)
    data = TokenData(bin_path, seq_len)
    model = GPT(vocab_size, d, n_layer, block_size=seq_len)
    if control_fp32:
        # fp32 통제군 — 양자화 없음. LETO의 품질 비용을 재는 기준선.
        # 같은 시드라서 초기 가중치·배치 순서까지 실험군과 일치.
        ef = None
    else:
        convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)
    if bf16_scratch and not control_fp32:
        # 가중치 scratch를 bf16으로 — 순전파는 어차피 autocast bf16이라 품질 기여 제로,
        # 가중치+그래디언트 메모리가 절반. 진짜 상태는 격자+장부에 있으므로
        # scratch 정밀도 손실은 장부(SR 노이즈 0.125눈금)보다 30배 작은 ulp 노이즈.
        # 트레이드: weight decay같은 초미세 변화는 bf16 반올림에 일부 손실 — 곡선 A/B로 판정.
        from quantlib.layers import QuantLinear as _QL
        for m in model.modules():
            if isinstance(m, _QL):
                m.weight = torch.nn.Parameter(m.weight.detach().to(torch.bfloat16), requires_grad=True)
    if use_compile:
        # torch.compile — eager의 elementwise 커널 남발을 융합해 tensor core 점유율을 올린다.
        # 옵티마이저/패킹 경로는 그래프 밖이라 영향 없음 (compile은 forward/backward만).
        model = torch.compile(model)
    if use_ckpt:
        model.use_ckpt = True   # activation checkpointing — 재계산 30% 비용으로 활성화 메모리 절약
    if not control_fp32:
        ef = PackedEFState(model)
    n_params = sum(p.numel() for p in model.parameters())
    # weight decay 파라미터 그룹 분리 (GPT-2 관행): 2D+ 가중치만 decay, 1D(LN/bias)는 제외.
    # shakedown1/2/3b는 LN에도 wd 0.1이 적용돼 gamma가 매 스텝 ×(1-lr·wd)로 기계적 붕괴 —
    # 순수 decay만으로 step 45k면 gamma ~0.0001. LN 붕괴 → lm_head 팽창 압력의 구조적 원인.
    decay_params, nodecay_params = [], []
    muon_params = []
    for name, p in model.named_parameters():
        # Muon은 hidden 2D 행렬만 — 직교화는 행렬 업데이트에만 의미가 있다.
        # 임베딩/헤드/LN은 Adam 계열에 남김 (modded-nanogpt·Kimi 관행과 동일).
        if use_muon and name.startswith("blocks.") and p.ndim >= 2:
            muon_params.append(p)
        elif p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    opt = QAdam(
        [{"params": decay_params, "weight_decay": 0.1},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr, state_bits=None if control_fp32 else 8, stochastic=True,
    )
    # 복수 옵티마이저 운용 — 스케줄 형태는 공유하고 피크 lr만 각자.
    opts, base_lrs = [opt], [lr]
    if use_muon:
        muon_opt = QMuon(
            [{"params": muon_params, "weight_decay": 0.1}],
            lr=muon_lr, state_bits=None if control_fp32 else 8, stochastic=True,
        )
        opts.append(muon_opt)
        base_lrs.append(muon_lr)
    cfg["wd_split"] = "ndim>=2:0.1, 1D(LN/bias):0.0"
    cfg["v_floor_quantum"] = 0.5
    cfg["control_fp32"] = control_fp32
    cfg["bf16_scratch"] = bf16_scratch and not control_fp32
    cfg["use_ckpt"] = use_ckpt
    cfg["use_muon"] = use_muon
    cfg["muon_lr"] = muon_lr
    n_dec = sum(p.numel() for p in decay_params)
    print(f"[{run_name}] {n_params/1e6:.1f}M params | lr {lr:.2e} | batch {batch_size}x{seq_len}"
          f" | wd 0.1: {n_dec/1e6:.1f}M, wd 0.0: {(n_params-n_dec)/1e3:.0f}K", flush=True)

    tok_per_step = batch_size * seq_len
    t0 = time.time()
    tokens_seen = 0
    def _save_ckpt(step, path):
        if ef is not None:
            save_packed_checkpoint(model, ef, opt, step, cfg, path)
        else:
            # fp32 통제군: 패킹 상태가 없으니 파라미터+옵티마이저만
            torch.save({"step": step, "config": cfg,
                        "fp32": {n: p.detach().cpu() for n, p in model.named_parameters()},
                        "opt_state": opt.state_dict()}, path)

    prev_pq = None
    with open(log_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "val_loss", "tok_per_s", "elapsed_s",
                         "edge", "rload", "flip", "q0", "ln_mean", "ln_min", "lmh_max", "wte_max",
                         "vfloor", "vfloor_lmh"])

        for step in range(1, steps + 1):
            # cosine decay with warmup (fp32 관행이 격자 세계에서도 통하는지는 실전 데이터가 답할 것)
            if step < warmup:
                cur_lr = lr * step / warmup
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * prog)))
            lr_factor = cur_lr / lr   # 스케줄 형태는 옵티마이저 공유, 피크만 각자
            for o, blr in zip(opts, base_lrs):
                for g in o.param_groups:
                    g["lr"] = blr * lr_factor

            # 그래디언트 누적 — 물리 배치는 메모리에 맞추고 유효 배치는 grad_accum배.
            # 마이크로 배치 평균의 합은 큰 배치의 평균과 정확히 동일 (mean 손실이라 선형).
            for o in opts:
                o.zero_grad()
            lv = 0.0
            for _micro in range(grad_accum):
                x, y = data.batch(batch_size)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                (loss / grad_accum).backward()
                lv += loss.item() / grad_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            if ef is not None:
                ef.project(r_clamp=1.0, r_stochastic=True)
            tokens_seen += tok_per_step * grad_accum
            if step > warmup and (lv != lv or lv > 15.0):
                print(f"step {step}: 폭발 감지(loss {lv:.1f}) — 자동 중단", flush=True)
                writer.writerow([step, f"{lv:.4f}", "EXPLODED", 0, int(time.time()-t0)])
                f.flush()
                # 사망 현장 통째 보존 — 죽은 직후의 패킹 상태를 부검할 수 있어야
                # '범인을 못 찍은 채 세 번 죽는' 일이 반복되지 않는다
                try:
                    _save_ckpt(step, ckpt_dir / f"{run_name}_died.pt")
                    print("사망 현장 체크포인트 저장 완료", flush=True)
                except Exception as e:
                    print("사망 체크포인트 저장 실패:", e, flush=True)
                return model

            if step % eval_every == 0 or step == steps:
                vl = evaluate(model, data, batch_size)
                el = time.time() - t0
                tps = tokens_seen / el
                vit, prev_pq = measure_vitals(model, ef, prev_pq, opt)
                print(f"[{time.strftime('%H:%M:%S')}] step {step} | train {lv:.3f} | val {vl:.3f} | {tps/1e3:.1f}k tok/s"
                      f" | edge {vit['edge']*100:.2f}% flip {vit['flip']*100:.2f}% lmh {vit['lmh_max']:.1f} vf {vit['vfloor_lmh']*100:.1f}%", flush=True)
                writer.writerow([step, f"{lv:.4f}", f"{vl:.4f}", int(tps), int(el),
                                 f"{vit['edge']:.5f}", f"{vit['rload']:.4f}", f"{vit['flip']:.5f}", f"{vit['q0']:.4f}",
                                 f"{vit['ln_mean']:.4f}", f"{vit['ln_min']:.4f}", f"{vit['lmh_max']:.3f}", f"{vit['wte_max']:.3f}",
                                 f"{vit['vfloor']:.5f}", f"{vit['vfloor_lmh']:.5f}"])
                f.flush()
                _save_ckpt(step, ckpt_dir / f"{run_name}_latest.pt")

    # 마지막 생성 샘플
    model.eval()
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(ROOT / "data" / "tokenizer.json"))
        prompt = torch.tensor([tok.encode("The").ids], device=DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16):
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
    ap.add_argument("--control_fp32", action="store_true")
    args = ap.parse_args()
    train(run_name=args.run_name, d=args.d, n_layer=args.n_layer,
          batch_size=args.batch_size, steps=args.steps, lr=args.lr, bin_path=args.bin, control_fp32=args.control_fp32)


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
