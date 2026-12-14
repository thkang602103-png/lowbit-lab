"""양자화 프리미티브 — 저비트 학습 연구의 핵심 빌딩블록.

모든 함수는 "fake quantization"을 수행한다:
순전파에서 값은 양자화되지만 저장/연산 dtype은 float이며,
역전파는 STE(Straight-Through Estimator)로 기울기를 통과시킨다.
"""
import torch


def ste_round(x: torch.Tensor) -> torch.Tensor:
    """기울기가 통과하는 round. forward 값은 round(x), backward 기울기는 1."""
    return x + (torch.round(x) - x).detach()


def stochastic_round(x: torch.Tensor) -> torch.Tensor:
    """확률적 반올림 (STE 적용).

    올림/내림 확률을 소수부에 비례하게 두어 기대값이 x와 일치하게 한다.
    저비트에서 round-to-nearest가 죽이는 정보를 보존하는 핵심 후보 기법.
    """
    floor = torch.floor(x)
    prob = (x - floor).clamp(0.0, 1.0)
    sr = floor + torch.bernoulli(prob)
    return x + (sr - x).detach()


def quantize_uniform(
    x: torch.Tensor,
    bits: int,
    per_channel: bool = False,
    channel_dim: int = 0,
    stochastic: bool = False,
) -> torch.Tensor:
    """대칭 uniform 양자화. 정수 레벨 범위는 [-qmax, qmax], qmax = 2^(b-1) - 1.

    per_channel=True면 channel_dim 기준으로 채널별 scale을 따로 계산한다.
    (가중치 텐서에서 표준적인 방법 — 채널마다 크기 분포가 다르기 때문)
    """
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        reduce_dims = [d for d in range(x.ndim) if d != channel_dim]
        scale = x.abs().amax(dim=reduce_dims, keepdim=True) / qmax
    else:
        scale = x.abs().max() / qmax
    scale = scale.clamp(min=1e-8)

    x_scaled = x / scale
    rounder = stochastic_round if stochastic else ste_round
    x_q = rounder(x_scaled).clamp(-qmax, qmax)
    return x_q * scale


def _compute_scale(x: torch.Tensor, mode: str, per_row: bool) -> torch.Tensor:
    """스케일 계산 방식.

    absmean: BitNet식 평균 절댓값. 가우시안 가중치에서 0.798σ이 되어 분산을 축소시킴.
    std:     표준편차. 양자화 값이 ±scale로 고정될 때 원본 분산을 보존하는 스케일.
    """
    dim = -1 if per_row else None
    keepdim = per_row
    if mode == "absmean":
        scale = x.abs().mean(dim=dim, keepdim=keepdim)
    elif mode == "std":
        scale = x.std(dim=dim, keepdim=keepdim)
    else:
        raise ValueError(f"unknown scale mode: {mode}")
    return scale.clamp(min=1e-8)


def quantize_ternary(
    x: torch.Tensor, stochastic: bool = False, scale_mode: str = "absmean"
) -> torch.Tensor:
    """BitNet b1.58 스타일 삼진 양자화: 가중치가 {-1, 0, +1} * scale.

    roundclip(w/scale, -1, 1)을 적용.
    '1.58bit'라고 부르는 이유: log2(3) ≈ 1.58.
    scale_mode: 'absmean'(BitNet 원형) 또는 'std'(분산 보존).
    """
    scale = _compute_scale(x, scale_mode, per_row=True)
    x_scaled = x / scale
    rounder = stochastic_round if stochastic else ste_round
    x_q = rounder(x_scaled).clamp(-1.0, 1.0)
    return x_q * scale


def quantize_binary(x: torch.Tensor, scale_mode: str = "absmean") -> torch.Tensor:
    """이진 양자화: 가중치가 {-scale, +scale}.

    XNOR-Net 계열. sign 함수에 STE를 적용하되 x=0에서 죽지 않도록
    부호를 +/-1로 강제한다.
    scale_mode: 'absmean'(XNOR 원형) 또는 'std'(분산 보존).
    """
    scale = _compute_scale(x, scale_mode, per_row=True)
    sign = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return scale * (x + (sign - x).detach())
