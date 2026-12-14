"""실험 11: learnable scale — 순수 격자 세계의 핸디캡 제거.

배경 측정(probe_scale_drift): FP32 학습에서 가중치 scale은 평균 +147% 성장.
     그런데 exp08-10의 순수 세계는 scale을 초깃값에 동결 — 네트워크가 필요한
     크기를 표현할 수 없는 구조적 핸디캡이었음.

설계:
  - 저장 상태: q ∈ {-1,0,+1} (1.58bit/weight) + 행별 scale (fp, 행당 1개 = 사실상 공짜)
  - scale의 기울기: ∂L/∂scale = Σ(∂L/∂w·q) — autograd에 이미 있는 텐서로 직접 계산
  - scale은 자체 optimizer(작은 Adam)로 연속 업데이트. q는 SR 투영으로 플립 업데이트
  - w는 여전히 scale·q의 구체화된 텐서. 매 스텝 투영 후 정확히 scale·q 상태 유지

예측: frozen scale 대비 큰 폭 개선. 1.78 → 1.6x 진입을 기대.
통제: exp10 lr6 frozen = 1.7803 (batch256, lr6e-3)

초기화 세부사항: 초기 scale은 현재와 동일하게 per-row std.
"""
import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from quantlib import convert_to_quant, set_seed, QuantLinear
from exp01_bitwidth_sweep import (
    TinyGPT, load_data, get_batch, eval_loss,
    STEPS, EVAL_EVERY, DEVICE, ROOT,
)
import csv


class ScaleState:
    """레이어별 learnable scale 상태와 업데이트 로직을 모아둔 컨테이너."""

    def __init__(self, model, lr_scale):
        self.layers = []
        scales = []
        for m in model.modules():
            if isinstance(m, QuantLinear):
                s = m.weight.detach().std(dim=-1, keepdim=True).clamp(min=1e-8).clone()
                # nn.Parameter가 아닌 plain tensor — model.parameters()에 잡히면
                # 메인 AdamW가 중복 업데이트하므로 반드시 분리한다
                m._scale = s
                scales.append(s)
                self.layers.append(m)
        # scale 전용 소형 Adam — 메모리는 행당 3 fp (scale+m+v), 가중치 대비 무시 가능
        self.opt = torch.optim.Adam(scales, lr=lr_scale)

    @torch.no_grad()
    def update_scale(self):
        """∂L/∂scale = Σ(∂L/∂w·q) 를 계산해 scale optimizer에 먹인다."""
        for m in self.layers:
            w = m.weight
            q = w / m._scale  # 투영 직후라 정확히 정수 격자
            m._scale.grad = (w.grad * q).sum(dim=-1, keepdim=True)
        self.opt.step()
        # scale은 양수여야 함 — 음수/소실 방지
        for m in self.layers:
            m._scale.data.clamp_(min=1e-8)

    @torch.no_grad()
    def project(self, stochastic: bool = True):
        """q를 SR로 재투영하고 w를 scale·q로 재구체화."""
        for m in self.layers:
            w = m.weight
            scale = m._scale.data
            x_scaled = w / scale
            if stochastic:
                floor = torch.floor(x_scaled)
                prob = (x_scaled - floor).clamp(0.0, 1.0)
                x_q = floor + torch.bernoulli(prob)
            else:
                x_q = torch.round(x_scaled)
            x_q = x_q.clamp(-1.0, 1.0)
            w.copy_(x_q * scale)


def run_once(name, lr, wd, batch_size, lr_scale, train_data, val_data, vocab_size, steps=STEPS):
    set_seed(42)
    model = TinyGPT(vocab_size)
    convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(DEVICE)
    ss = ScaleState(model, lr_scale=lr_scale)
    # 초기화도 격자 위에서 시작
    ss.project(stochastic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    print(f"\n=== {name} (lr={lr}, lr_scale={lr_scale}, batch={batch_size}) ===")
    log = []
    for step in range(1, steps + 1):
        x, y = get_batch(train_data, batch_size=batch_size)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        ss.update_scale()   # q가 아직 정확한 정수일 때 scale 기울기 계산 + scale 갱신
        opt.step()          # w 업데이트 (scratch)
        ss.project()        # q 재투영 → w = scale·q로 복원

        if step % EVAL_EVERY == 0 or step == steps:
            el = eval_loss(model, val_data)
            log.append({"step": step, "train_loss": loss.item(), "eval_loss": el})
            print(f"step {step:5d} | train {loss.item():.4f} | eval {el:.4f}")

    final = log[-1]["eval_loss"]
    out = ROOT / "results" / f"exp11_{name}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()
        writer.writerows(log)

    # scale 성장 측정 — 핸디캡 제거가 실제로 일어났는지 확인하는 진단
    growths = []
    for m in ss.layers:
        growths.append(m._scale.data.mean().item())
    return {"name": name, "final_eval_loss": final, "mean_scale": sum(growths)/len(growths)}


def main():
    train_data, val_data, vocab_size, _, _ = load_data()

    # 통제조건과의 비교를 위해 최적이었던 lr6e-3, batch256 사용
    r = run_once("adaptive_scale", 6e-3, 0.1, 256, lr_scale=6e-3,
                 train_data=train_data, val_data=val_data, vocab_size=vocab_size)

    print("\n========== 결과 ==========")
    print(f"exp11 adaptive_scale   {r['final_eval_loss']:.4f}")
    print(f"통제: exp10 frozen lr6 1.7803")
    print(f"챔피언(fp32 latent)    1.6129")
    diff = 1.7803 - r["final_eval_loss"]
    print(f"\nlearnable scale 효과: {diff:+.4f} ({'핸디캡 확인 — 대승' if diff > 0.03 else '불명확/기각'})")
    print(f"진단: 최종 평균 scale = {r['mean_scale']:.4f} (초기값 약 0.03~0.05 — 성장했는지 확인)")


if __name__ == "__main__":
    main()
