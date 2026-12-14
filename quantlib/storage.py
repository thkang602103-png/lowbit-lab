"""저장소 양자화 — latent weight 자체의 정밀도를 제한하는 실험 도구.

표준 QAT는 latent weight를 FP32로 유지한다. 이 모듈은 optimizer step 후에
latent를 저비트 격자로 투영(projection)해서, "저장소가 저비트라면"이라는
제약을 시뮬레이션한다.

메모리 절감은 시뮬레이션하지 않는다(여전히 float으로 저장) — 연구 대상은
정보 dynamics이고, 알고리즘이 성립하면 비트 패킹은 기계적인 후속 작업이다.
"""
import torch

from .layers import QuantLinear


@torch.no_grad()
def project_latent_uniform_(model, bits: int, stochastic: bool = False):
    """모델 내 모든 QuantLinear의 latent weight를 uniform 격자로 투영 (in-place).

    투영 후 가중치는 정확히 scale·정수 꼴이 되어 b비트로 표현 가능한 상태가 된다.
    stochastic=True면 확률적 반올림 — 작은 업데이트가 확률적으로 보존되어
    기대값이 올바른 방향을 유지한다 (결정적이면 작은 업데이트는 증발).
    """
    qmax = 2 ** (bits - 1) - 1
    for m in model.modules():
        if not isinstance(m, QuantLinear):
            continue
        w = m.weight
        reduce_dims = [d for d in range(w.ndim) if d != 0]
        scale = (w.abs().amax(dim=reduce_dims, keepdim=True) / qmax).clamp(min=1e-8)
        x_scaled = w / scale
        if stochastic:
            floor = torch.floor(x_scaled)
            prob = (x_scaled - floor).clamp(0.0, 1.0)
            prob = torch.nan_to_num(prob, nan=0.0)
            x_q = floor + torch.bernoulli(prob)
        else:
            x_q = torch.round(x_scaled)
        x_q = x_q.clamp(-qmax, qmax)
        w.copy_(x_q * scale)
