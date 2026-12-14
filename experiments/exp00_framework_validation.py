"""실험 00: 프레임워크 검증.

가설: weight_bits=None (양자화 없음)과 weight_bits=8은 FP32 베이스라인과
거의 같은 학습 곡선을 보여야 한다. 이게 성립하지 않으면 프레임워크에 버그가 있는 것.

과학적으로 중요한 이유: 이후 모든 저비트 실험의 결과 해석은
"8bit에서는 손실이 없다"는 사실에 기대게 되므로, 여기가 틀리면 전부 틀린다.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from quantlib import convert_to_quant, train_model, set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = Path(__file__).resolve().parent.parent / "results"


def make_mlp() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, 10),
    )


def get_loaders(batch_size: int = 256):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    data_dir = Path(__file__).resolve().parent.parent / "data"
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=tf)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False, num_workers=0)
    return train_loader, test_loader


def run_once(name: str, quant_kwargs: dict, epochs: int = 5):
    set_seed(42)
    train_loader, test_loader = get_loaders()
    model = make_mlp()
    if quant_kwargs:
        convert_to_quant(model, **quant_kwargs)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    print(f"\n=== {name} ===")
    history = train_model(
        model, train_loader, test_loader, opt, DEVICE,
        epochs=epochs, log_path=RESULTS / f"exp00_{name}.csv",
    )
    return history


def main():
    print(f"device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    runs = {
        "fp32_baseline": {},
        "w8_uniform": {"weight_bits": 8},
    }
    finals = {}
    for name, kwargs in runs.items():
        history = run_once(name, kwargs)
        last = history[-1]
        finals[name] = last

    print("\n=== 최종 비교 ===")
    for name, last in finals.items():
        print(f"{name:15s} eval_loss {last['eval_loss']:.4f} | eval_acc {last['eval_acc']:.4f}")

    gap = abs(finals["fp32_baseline"]["eval_acc"] - finals["w8_uniform"]["eval_acc"])
    print(f"\n8bit vs fp32 정확도 차이: {gap*100:.2f}%p")
    if gap < 0.005:
        print("PASS: 프레임워크 검증 성공 — 8bit에서 성능 손실이 무시할 만한 수준")
    else:
        print("FAIL: 8bit에서 유의미한 성능 차이 — 프레임워크를 의심해야 함")


if __name__ == "__main__":
    main()
