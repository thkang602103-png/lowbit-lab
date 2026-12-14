"""프로브: FP32 학습에서 레이어별 scale(per-row std)이 얼마나 변하는가.

목적: 순수 저비트 세계에서 scale을 동결한 것이 실제로 얼마나 큰 핸디캡인지
     정량화. 변화가 작으면(수 %) 스케일 학습 아키텍처는 우선순위가 낮고,
      크면(수십 %) v2 redesign의 근거가 된다.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import set_seed
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, STEPS, LR, WEIGHT_DECAY, DEVICE,
)


def row_stats(model):
    """각 Linear 레이어의 per-row std 평균을 수집."""
    stats = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            stats[name] = m.weight.std(dim=-1).mean().item()
    return stats


def main():
    train_data, val_data, vocab_size, _, _ = load_data()
    set_seed(42)
    model = TinyGPT(vocab_size).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    before = row_stats(model)
    for step in range(1, STEPS + 1):
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = row_stats(model)

    print(f"{'layer':36s} {'init':>8s} {'final':>8s} {'변화율':>8s}")
    ratios = []
    for name in before:
        b, a = before[name], after[name]
        ratio = a / b
        ratios.append(ratio)
        print(f"{name:36s} {b:8.4f} {a:8.4f} {ratio*100-100:+7.1f}%")
    print(f"\n평균 변화율: {(sum(ratios)/len(ratios))*100-100:+.1f}%")
    print(f"최대 변화율: {(max(ratios))*100-100:+.1f}% / 최소: {(min(ratios))*100-100:+.1f}%")
    print("\n해석 기준: ±10% 이내면 scale 동결은 무시할 만한 핸디캡.")
    print("그 이상이면 learnable scale 아키텍처가 의미 있는 개선일 가능성.")


if __name__ == "__main__":
    main()
