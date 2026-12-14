"""학습 루프와 로깅 유틸. 모든 실험이 공유하는 표준 파이프라인."""
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(dim=-1) == y).float().mean().item()


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += F.cross_entropy(logits, y).item() * len(x)
        total_acc += accuracy(logits, y) * len(x)
        n += len(x)
    model.train()
    return {"loss": total_loss / n, "acc": total_acc / n}


def train_model(
    model,
    train_loader,
    eval_loader,
    optimizer,
    device,
    epochs: int,
    log_path: str | Path | None = None,
    eval_every: int = 1,
    verbose: bool = True,
) -> list[dict]:
    """표준 분류 학습 루프. step 단위가 아닌 epoch 단위로 평가/로깅한다.

    반환값: epoch별 기록 dict의 리스트. log_path가 있으면 CSV로도 저장.
    """
    history = []
    fieldnames = ["epoch", "train_loss", "eval_loss", "eval_acc", "epoch_time", "elapsed"]
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
            n += len(x)

        row = {
            "epoch": epoch,
            "train_loss": total_loss / n,
            "epoch_time": time.time() - t0,
            "elapsed": time.time() - t_start,
        }
        if epoch % eval_every == 0 or epoch == epochs:
            ev = evaluate(model, eval_loader, device)
            row["eval_loss"] = ev["loss"]
            row["eval_acc"] = ev["acc"]
            if verbose:
                print(
                    f"epoch {epoch:3d} | train_loss {row['train_loss']:.4f} | "
                    f"eval_loss {ev['loss']:.4f} | eval_acc {ev['acc']:.4f} | "
                    f"{row['epoch_time']:.1f}s"
                )
        history.append(row)

    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted({k for row in history for k in row})
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(history)

    return history


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
