"""실험 공통 하네스. 모든 성능 실험이 공유하는 표준 runner.

실험 파일은 조건 리스트만 정의하고 이 harness에 넘긴다.
"""
import csv
from pathlib import Path

import torch

from quantlib import convert_to_quant, set_seed, set_alpha
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, LR, WEIGHT_DECAY, DEVICE, ROOT,
)


def run_lm_experiment(
    exp_name: str,
    configs: list[dict],
    steps: int = STEPS,
    anneal_steps: int = 1000,
    seed: int = 42,
) -> list[dict]:
    """tiny-GPT bitwidth 실험 표준 runner.

    configs: [{"name": str, "quant": dict, "anneal": bool}, ...]
    반환: [{"name", "final_eval_loss", "log"}, ...]
    """
    train_data, val_data, vocab_size, _, _ = load_data()
    results = []

    for cfg in configs:
        name = cfg["name"]
        set_seed(seed)
        model = TinyGPT(vocab_size)
        if cfg.get("quant"):
            convert_to_quant(model, exclude_names=frozenset({"lm_head"}), **cfg["quant"])
        model = model.to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        print(f"\n=== {name} ===")
        log = []
        for step in range(1, steps + 1):
            if cfg.get("anneal"):
                set_alpha(model, min(1.0, step / anneal_steps))
            x, y = get_batch(train_data)
            _, loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % EVAL_EVERY == 0 or step == steps:
                el = eval_loss(model, val_data)
                log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
                print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

        final = log[-1]["eval_loss"]
        out = ROOT / "results" / f"{exp_name}_{name}.csv"
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
            writer.writeheader()
            writer.writerows(log)
        results.append({"name": name, "final_eval_loss": final, "log": log})

    print(f"\n========== {exp_name} 결과 (final eval loss) ==========")
    for r in results:
        print(f"{r['name']:28s} {r['final_eval_loss']:.4f}")
    return results
