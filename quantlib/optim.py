"""저비트 상태 옵티마이저 — 옵티마이저 메모리 전쟁의 무기들.

QAdam: Adam의 m, v 버퍼를 저비트 격자로 유지한다.
  매 스텝 fp32 scratch에서 갱신 후 격자로 재투영 — latent weight 실험과
  정확히 같은 논리. stochastic rounding으로 작은 변화의 기대값을 보존.

메모리 회계 (파라미터당):
  fp32 Adam: m 4B + v 4B = 8B
  8bit:      m 1B + v 1B + 스케일(무시 가능) ≈ 2B
  4bit:      ≈ 1B
"""
import torch
from torch.optim.optimizer import Optimizer


def _stochastic_round(x: torch.Tensor) -> torch.Tensor:
    floor = torch.floor(x)
    prob = (x - floor).clamp(0.0, 1.0)
    # NaN 방어 — clamp는 NaN을 통과시키므로 명시적 처리 (방어 없으면 bernoulli assert)
    prob = torch.nan_to_num(prob, nan=0.0)
    return floor + torch.bernoulli(prob)


class QAdam(Optimizer):
    """m, v 상태를 비트수 제한 격자에 저장하는 Adam.

    state_bits=None이면 순수 fp32 Adam과 동일 (통제용).
    스케일은 텐서당 1개의 fp32 — 파라미터 수십만 개당 1개라 회계에서 무시.
    """

    def __init__(self, params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, state_bits=None, stochastic=True,
                 v_unsigned=True, v_deterministic=False, v_floor_quantum=0.5):
        """
        v_unsigned: sqrt(v)는 비음수이므로 unsigned 격자 사용 (공짜 +1bit 해상도)
        v_deterministic: True면 v만 deterministic rounding — v는 나눗셈의 분모라
            SR 노이즈가 증폭된다는 가설 검증용 (m은 stochastic 유지)
        v_floor_quantum: sqrt(v) 복원 하한 (격자 눈금 단위). qv=0의 진짜 뜻은
            '값이 0'이 아니라 '반 눈금 미만'인데 0으로 복원하면 분모가 eps(1e-8)까지
            내려가 m/(sqrt(v)+eps)가 수만~수억 배로 폭주 — Adam의 업데이트 크기 상한을
            위반하는 유일한 경로 (shakedown3b/3c의 lm_head 열폭주: 148스텝에 400배는
            정상 Adam으론 불가능). 반 눈금으로 복원하면 이 경로를 구조적으로 봉인.
            None이면 복원 하한 없음 (통제용).
        """
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        state_bits=state_bits, stochastic=stochastic,
                        v_unsigned=v_unsigned, v_deterministic=v_deterministic,
                        v_floor_quantum=v_floor_quantum)
        super().__init__(params, defaults)

    def _quantize_state(self, x: torch.Tensor, bits: int, stochastic: bool,
                        unsigned: bool = False):
        """fp32 텐서를 저비트 격자로 투영하고 (q, scale) 반환.

        스케일은 per-row(dim 0 유지) — absmax outlier 하나가 텐서 전체의
        해상도를 짓누르는 것을 막는다 (bitsandbytes 블록 스케일링과 같은 논리).
        1D 텐서(bias/LN)는 per-tensor로 폴백.

        unsigned=True면 [0, 2^bits - 1] 레벨 — sqrt(v)처럼 비음수가 보장되는
        값에 쓰면 signed 대비 레벨이 2배 (공짜 +1bit).
        """
        if unsigned:
            qmax = 2 ** bits - 1
        else:
            qmax = 2 ** (bits - 1) - 1
        if x.ndim >= 2:
            reduce_dims = tuple(d for d in range(x.ndim) if d != 0)
            scale = (x.abs().amax(dim=reduce_dims, keepdim=True) / qmax).clamp(min=1e-12)
        else:
            scale = (x.abs().max() / qmax).clamp(min=1e-12)
        xs = x / scale
        q = _stochastic_round(xs) if stochastic else torch.round(xs)
        q = q.clamp(0 if unsigned else -qmax, qmax)
        return q, scale

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            bits = group["state_bits"]
            stochastic = group["stochastic"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0:
                    # AdamW와 동일한 decoupled weight decay — 통제 실험과의 일관성 확보
                    p.mul_(1 - lr * wd)

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    if bits is None:
                        state["m"] = torch.zeros_like(p)
                        state["v"] = torch.zeros_like(p)
                    else:
                        # 저비트 상태는 정수 dtype으로 실제 저장 — fp32 껍데기 없음
                        # qm: signed int8 / qv: unsigned uint8 (v_unsigned 기준)
                        state["qm"] = torch.zeros_like(p, dtype=torch.int8)
                        state["sm"] = torch.zeros(1, device=p.device)
                        state["qv"] = torch.zeros_like(p, dtype=torch.uint8)
                        state["sv"] = torch.zeros(1, device=p.device)

                state["step"] += 1
                t = state["step"]

                if bits is None:
                    m, v = state["m"], state["v"]
                else:
                    # 격자에서 복원 — fp32는 어디까지나 transient scratch
                    m = state["qm"] * state["sm"]
                    # v는 sqrt(v) 형태로 저장되어 있음 — 제곱해 복원 (동적 범위 압축 + 음수 방지)
                    sqv = state["qv"] * state["sv"]
                    vfq = group["v_floor_quantum"]
                    if vfq is not None:
                        # qv=0을 0이 아니라 반 눈금으로 복원 — 분모의 eps 붕괴 봉인
                        sqv = torch.maximum(sqv, vfq * state["sv"])
                    v = sqv ** 2

                m.mul_(beta1).add_(g, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

                mhat = m / (1 - beta1 ** t)
                vhat = v / (1 - beta2 ** t)
                p.addcdiv_(mhat, vhat.sqrt().add_(eps), value=-lr)

                if bits is not None:
                    # 업데이트된 상태를 다시 격자로 — SR이 작은 변화의 기대값을 보존
                    # per-row 스케일은 형태가 가변적이라 copy_ 대신 재할당
                    qm, sm = self._quantize_state(m, bits, stochastic)
                    # v는 저장 전에 sqrt로 변환 — 저비트에서 v=0 붕괴와 발산을 막는 핵심 장치
                    # unsigned 격자로 레벨 2배 확보, v_deterministic이면 분모 노이즈 제거
                    v_stoch = stochastic and not group["v_deterministic"]
                    qv, sv = self._quantize_state(v.sqrt(), bits, v_stoch,
                                                  unsigned=group["v_unsigned"])
                    state["qm"] = qm.to(torch.int8)
                    state["sm"] = sm
                    state["qv"] = qv.to(torch.uint8)
                    state["sv"] = sv

        return None


def zeroth_power_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7):
    """Newton-Schulz 반복으로 행렬을 근사 직교화 — Muon의 심장.

    modded-nanogpt의 정준 구현. G를 U V^T (polar factor)에 가깝게 변형한다.
    bf16에서 안정적으로 돌아가도록 계수가 설계돼 있고, wide 형태로 전치해
    A = X X^T를 작은 쪽으로 만드는 것이 비용의 열쇠 (tall이면 16배 비쌈).
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def quantize_state_tensor(x: torch.Tensor, bits: int, stochastic: bool,
                          unsigned: bool = False):
    """per-row absmax 스케일 저비트 양자화 — QAdam/QMuon 공용 기계.

    QAdam._quantize_state와 동일한 수학. 재사용을 위해 모듈 레벨로 분리.
    """
    qmax = (2 ** bits - 1) if unsigned else (2 ** (bits - 1) - 1)
    if x.ndim >= 2:
        reduce_dims = tuple(d for d in range(x.ndim) if d != 0)
        scale = (x.abs().amax(dim=reduce_dims, keepdim=True) / qmax).clamp(min=1e-12)
    else:
        scale = (x.abs().max() / qmax).clamp(min=1e-12)
    xs = x / scale
    q = _stochastic_round(xs) if stochastic else torch.round(xs)
    q = q.clamp(0 if unsigned else -qmax, qmax)
    return q, scale


class QMuon(Optimizer):
    """Muon (Momentum orthogonalized by Newton-Schulz) + 저비트 상태 옵션.

    왜 Muon인가 — arXiv 2509.23106: AdamW는 second-moment 분모 때문에 선형 양자화에서
    오차가 무한대로 발산함이 증명됐다 (우리의 v바닥 폭발 부검과 정확히 같은 메커니즘).
    SGD-momentum/Muon은 오차가 유계. 상태도 모멘텀 하나뿐이라 양자화 회계가 절반.

    state_bits=None이면 fp32 레퍼런스 Muon (통제용).
    int8이면 모멘텀만 격자 저장 — 파라미터당 1바이트+스케일.

    적용 대상은 hidden 2D 행렬만이어야 한다 (임베딩/헤드/1D는 Adam 계열로) —
    직교화는 행렬의 업데이트에만 의미가 있기 때문 (modded-nanogpt 관행).
    """

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5,
                 weight_decay=0.0, state_bits=None, stochastic=True):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        weight_decay=weight_decay, state_bits=state_bits,
                        stochastic=stochastic)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            bits = group["state_bits"]
            stochastic = group["stochastic"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    if bits is None:
                        state["m"] = torch.zeros_like(p, dtype=torch.float32)
                    else:
                        state["qm"] = torch.zeros_like(p, dtype=torch.int8)
                        state["sm"] = torch.zeros(1, device=p.device)

                if bits is None:
                    m = state["m"]
                else:
                    # 격자에서 복원 — fp32는 transient scratch (QAdam과 같은 회계 원칙)
                    m = state["qm"].float() * state["sm"]

                m.lerp_(g, 1 - beta)  # m = beta·m + (1-beta)·g

                # nesterov: 현재 그래디언트와 모멘텀의 보간을 업데이트 원료로
                u = torch.lerp(g, m, beta) if nesterov else m.clone()
                o = zeroth_power_via_newtonschulz5(u, steps=ns_steps)
                # 직교화된 행렬의 스펙트럴 노름은 1 — modded-nanogpt 정준 스케일링으로
                # 행/열 비율에 따른 업데이트 크기 왜곡을 보정
                o = o * max(1.0, p.size(0) / p.size(1)) ** 0.5

                if wd != 0:
                    p.mul_(1 - lr * wd)
                p.add_(o.to(p.dtype), alpha=-lr)

                if bits is not None:
                    q, s = quantize_state_tensor(m, bits, stochastic)
                    state["qm"] = q.to(torch.int8)
                    state["sm"] = s
        return None


class PlainSGD(Optimizer):
    """상태 제로 옵티마이저 — 메모리 하한선 존재 증명용."""

    def __init__(self, params, lr=3e-3, weight_decay=0.0):
        defaults = dict(lr=lr, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.add_(p.grad, alpha=-group["lr"])
        return None


class QLion(Optimizer):
    """Lion (EvoLved Sign Momentum) + 저비트 상태 옵션.

    Lion은 sign() 업데이트라 크기 정보가 불필요 — 부호만 맞으면 된다.
    이론적 예측: Adam보다 훨씬 낮은 상태 정밀도를 견딘다.
    버퍼도 m 하나뿐이라 애초에 메모리가 Adam의 절반.

    state_bits=None이면 fp32 Lion (통제).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0,
                 state_bits=None, stochastic=True):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay,
                        state_bits=state_bits, stochastic=stochastic)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            bits = group["state_bits"]
            stochastic = group["stochastic"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    if bits is None:
                        state["m"] = torch.zeros_like(p)
                    else:
                        state["qm"] = torch.zeros_like(p)
                        state["sm"] = torch.zeros(1, device=p.device)

                if bits is None:
                    m = state["m"]
                else:
                    m = state["qm"] * state["sm"]

                # Lion 업데이트: sign(β1·m + (1-β1)·g), 그 후 m을 β2로 재갱신
                c = beta1 * m + (1 - beta1) * g
                if wd != 0:
                    p.mul_(1 - lr * wd)
                p.add_(torch.sign(c), alpha=-lr)
                m.mul_(beta2).add_(g, alpha=1 - beta2)

                if bits is not None:
                    qmax = 2 ** (bits - 1) - 1
                    if m.ndim >= 2:
                        rd = tuple(d for d in range(m.ndim) if d != 0)
                        scale = (m.abs().amax(dim=rd, keepdim=True) / qmax).clamp(min=1e-12)
                    else:
                        scale = (m.abs().max() / qmax).clamp(min=1e-12)
                    xs = m / scale
                    if stochastic:
                        q = _stochastic_round(xs)
                    else:
                        q = torch.round(xs)
                    state["qm"] = q.clamp(-qmax, qmax)
                    state["sm"] = scale
        return None
