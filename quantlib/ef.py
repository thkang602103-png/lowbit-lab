"""오차 피드백(Error Feedback) 투영 — 델타-시그마식 저비트 업데이트.

SR(확률적 반올림)이 무기억 무작위성이라면, EF는 기억하는 결정론이다.
반올림 오차를 잔차 r로 보관하고 다음 스텝 업데이트에 합산해 청산한다.

핵심 성질: r은 ±0.5 격자 간격으로 자동 bounded (self-correcting).
  따라서 accumulator는 넓은 범위가 아니라 한 격자 안의 해상도만 필요.
  4bit면 1/16 격자 해상도 — fp32 latent(사실상 무한정 해상도+범위)와는
  근본적으로 다른, 훨씬 싼 정밀도 요구사항.

저장 회계: q(ternary 1.58bit) + r(acc_bits) vs fp32 latent 32bit.
"""
import torch

from .layers import QuantLinear


class EFState:
    """레이어별 잔차 r과 동결 scale을 관리하는 컨테이너."""

    def __init__(self, model):
        self.layers = []
        for m in model.modules():
            if isinstance(m, QuantLinear):
                scale = m.weight.detach().std(dim=-1, keepdim=True).clamp(min=1e-8).clone()
                m._ef_scale = scale
                m._ef_r = torch.zeros_like(m.weight)
                self.layers.append(m)

    @torch.no_grad()
    def project(self, acc_bits=None, r_clamp=1.0, r_stochastic=False):
        """매 optimizer step 후 호출. 결정론적 EF 투영.

        절차 (grid 단위로 정규화해서 사고):
          u = 현재 scratch w / scale   (격자 + 이번 업데이트가 섞인 상태)
          v = u + r                    (빚 합산 — 이게 EF의 핵심)
          q = round(v)                 (결정론! 무작위성 없음)
          r = v - q                    (미청산 빚 보관)
          w = scale·q 로 재구체화
        acc_bits가 있으면 r 자체도 저비트 고정소수로 양자화.
        """
        for m in self.layers:
            w = m.weight
            scale = m._ef_scale
            r = m._ef_r

            u = w / scale
            v = u + r
            q = torch.round(v).clamp(-1.0, 1.0)
            r_new = v - q
            # 격자 포화(±1)를 넘어서는 압력도 빚에 남되, 발산 방지로 제한
            r_new.clamp_(-r_clamp, r_clamp)

            if acc_bits is not None:
                # r은 [-r_clamp, r_clamp] 범위. 이 안의 해상도만 필요 — 고정소수점 논리
                levels = 2 ** acc_bits
                step = 2 * r_clamp / levels
                if r_stochastic:
                    # 확률적 잔차 반올림 — 결정적 반올림의 압력 증발(누수) 방지.
                    # 기억은 하되(EF) 편향은 없앤다(SR) — 하이브리드
                    floor_r = torch.floor(r_new / step)
                    prob = (r_new / step - floor_r).clamp(0.0, 1.0)
                    prob = torch.nan_to_num(prob, nan=0.0)
                    r_new = (floor_r + torch.bernoulli(prob)) * step
                else:
                    r_new = torch.round(r_new / step) * step

            m._ef_r.copy_(r_new)
            w.copy_(q * scale)
