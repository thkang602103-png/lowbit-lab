"""실험 26: 폭발 경계 법칙 완결 — 깊이인가 너비인가.

exp25의 한계: (d,L)이 같이 커지는 설계라 공변 — 경계 변수 분리 불가.
이번엔 공변을 깬다:
  iso-width:  d=512 고정, L ∈ {2,4,8,14}
  iso-depth:  L=6 고정,  d ∈ {256,512,1024}
ratio를 직접 지정 (scale 측정 후 lr = ratio × scale로 환산) — 법칙 검증에 최적화.
3 seeds × 200 steps, 폭발 조기중단. 결과는 즉시 CSV append.
"""
import csv
import gc
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed
from quantlib.efpacked import PackedEFState
from quantlib.optim import QAdam
from exp20_scaleup import load_big_data, get_batch_big
from exp25_overnight import make_gpt, mean_scale

DEVICE = torch.device("cuda")
BATCH = 8
WD = 0.1
STEPS = 200
EXPLODE_THRESH = 50.0
CSV_PATH = Path(__file__).resolve().parent.parent / "results" / "exp26_boundary.csv"

ISO_WIDTH = {"W512L2": (512, 2), "W512L4": (512, 4), "W512L8": (512, 8), "W512L14": (512, 14)}
ISO_DEPTH = {"D256L6": (256, 6), "D512L6": (512, 6), "D1024L6": (1024, 6)}
CONFIGS = {**ISO_WIDTH, **ISO_DEPTH}
RATIOS = [0.3, 0.5, 0.8, 1.2, 2.0]
SEEDS = [42, 123, 456]


def stamp():
    return datetime.now().strftime("%H:%M:%S")


def log_row(row):
    exists = CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def probe(cfg_name, target_ratio, seed, train_data, vocab_size):
    d, n_layer = CONFIGS[cfg_name]
    row = {"cfg": cfg_name, "d": d, "layers": n_layer, "target_ratio": target_ratio, "seed": seed}
    t0 = time.time()
    try:
        set_seed(seed)
        model = make_gpt(d, n_layer, vocab_size)
        convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
        model = model.to(DEVICE)
        ef = PackedEFState(model)
        scale = mean_scale(model)
        lr = target_ratio * scale
        row["scale"] = f"{scale:.5f}"
        row["lr"] = f"{lr:.6f}"
        opt = QAdam(model.parameters(), lr=lr, weight_decay=WD, state_bits=8, stochastic=True)

        exploded = False
        explode_step = ""
        losses = []
        for step in range(1, STEPS + 1):
            x, y = get_batch_big(train_data, BATCH)
            _, loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ef.project(r_clamp=1.0, r_stochastic=True)
            lv = loss.item()
            losses.append(lv)
            if lv != lv or lv > EXPLODE_THRESH:
                exploded = True
                explode_step = step
                break

        row["exploded"] = int(exploded)
        row["explode_step"] = explode_step
        row["final"] = f"{losses[-1]:.3f}"
        row["elapsed_s"] = round(time.time() - t0, 1)
        status = f"폭발@{explode_step}" if exploded else f"안정({losses[-1]:.2f})"
        print(f"[{stamp()}] {cfg_name} ratio{target_ratio} s{seed}: {status}", flush=True)
        del model, opt, ef
    except Exception as e:
        row["exploded"] = ""
        row["explode_step"] = ""
        row["final"] = f"ERR:{type(e).__name__}"
        row["elapsed_s"] = round(time.time() - t0, 1)
        print(f"[{stamp()}] {cfg_name} ratio{target_ratio} s{seed}: 오류 {e}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    log_row(row)


def main():
    print(f"[{stamp()}] === exp26 경계 법칙 분리 실험 ===", flush=True)
    train_data, val_data, vocab_size = load_big_data()
    for cfg_name in CONFIGS:
        for ratio in RATIOS:
            for seed in SEEDS:
                probe(cfg_name, ratio, seed, train_data, vocab_size)
    print(f"[{stamp()}] === 완료 ===", flush=True)


if __name__ == "__main__":
    main()
