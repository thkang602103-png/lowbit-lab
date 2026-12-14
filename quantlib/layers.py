"""양자화 가능한 레이어들. nn.Linear의 드롭인 대체품."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import quantize_uniform, quantize_ternary, quantize_binary


class QuantLinear(nn.Linear):
    """가중치/활성화 양자화를 설정으로 켜고 끌 수 있는 Linear 레이어.

    weight_bits=None이면 완전 FP 원본과 동일하게 동작해야 한다 (프레임워크 검증 조건).
    weight_scheme: 'uniform' | 'ternary' | 'binary'
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        weight_scheme: str = "uniform",
        stochastic: bool = False,
        scale_mode: str = "absmean",
    ):
        super().__init__(in_features, out_features, bias)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.weight_scheme = weight_scheme
        self.stochastic = stochastic
        self.scale_mode = scale_mode
        # 양자화 강도. 1=완전 양자화, 0=원본 그대로. annealing 실험용.
        # STE 특성상 기울기는 alpha와 무관하게 항상 1이며, 순전파 값만 변한다.
        self.alpha = 1.0

    def quantize_weight(self, w: torch.Tensor) -> torch.Tensor:
        if self.weight_bits is None:
            return w
        if self.weight_scheme == "ternary":
            wq = quantize_ternary(w, stochastic=self.stochastic, scale_mode=self.scale_mode)
        elif self.weight_scheme == "binary":
            wq = quantize_binary(w, scale_mode=self.scale_mode)
        else:
            wq = quantize_uniform(
                w, self.weight_bits, per_channel=True, channel_dim=0, stochastic=self.stochastic
            )
        if self.alpha < 1.0:
            wq = w + self.alpha * (wq - w)
        return wq

    def quantize_activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits is None:
            return x
        return quantize_uniform(x, self.act_bits, per_channel=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quantize_activation(x)
        w = self.quantize_weight(self.weight)
        return F.linear(x, w, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"w_bits={self.weight_bits}, act_bits={self.act_bits}, "
            f"scheme={self.weight_scheme}, stochastic={self.stochastic}, "
            f"alpha={self.alpha:.2f}"
        )


def set_alpha(model: nn.Module, alpha: float):
    """모델 내 모든 QuantLinear의 양자화 강도 alpha를 설정한다."""
    for m in model.modules():
        if isinstance(m, QuantLinear):
            m.alpha = alpha


def convert_to_quant(
    model: nn.Module,
    exclude_names: frozenset[str] | None = None,
    _prefix: str = "",
    **quant_kwargs,
) -> nn.Module:
    """모델 안의 모든 nn.Linear를 QuantLinear로 재귀적으로 교체한다.

    기존 Parameter 객체를 그대로 재사용하므로, 반드시 optimizer 생성 전에 호출할 것.
    exclude_names에 포함된 full name(예: 'lm_head')을 가진 레이어는 변환하지 않는다.
    임베딩/출력 헤드처럼 양자화에 민감한 레이어를 고정밀로 유지할 때 사용.
    """
    exclude_names = exclude_names or frozenset()
    for name, child in model.named_children():
        full_name = f"{_prefix}{name}"
        if (
            isinstance(child, nn.Linear)
            and not isinstance(child, QuantLinear)
            and full_name not in exclude_names
        ):
            q = QuantLinear(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                **quant_kwargs,
            )
            q.weight = child.weight
            if child.bias is not None:
                q.bias = child.bias
            q = q.to(child.weight.device)
            setattr(model, name, q)
        else:
            convert_to_quant(
                child, exclude_names, _prefix=f"{full_name}.", **quant_kwargs
            )
    return model


def count_quantizable_params(model: nn.Module) -> tuple[int, int]:
    """(양자화 대상 파라미터 수, 전체 파라미터 수)를 반환."""
    quant_params = sum(
        m.weight.numel() for m in model.modules() if isinstance(m, QuantLinear)
    )
    total_params = sum(p.numel() for p in model.parameters())
    return quant_params, total_params
