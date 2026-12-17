"""패킹된 오차 피드백 상태 — 학습 루프의 영구 상태를 실제 저비트로.

EFState와 수학적으로 동일하되, 영구 저장이 전부 패킹:
  가중치 q: 2bit ternary 패킹 (pack_ternary)
  잔차 r:   4bit 니블 패킹 정수 눈금 (pack_int4) — 범위 [-8,7] 비대칭 클램프
            (+8 경계 1눈금 희생 — 포화부에서만, 명시적 트레이드)
  scale:    fp32 per-row (행당 1개 — 무시 가능하지만 회계엔 포함)

fp32 가중치 텐서는 스텝 내 transient scratch — 매 스텝 끝에 격자로 돌아오므로
패킹 바이트가 곧 학습 상태라는 게 왕복 무손실로 증명 가능.
"""
import torch

from .layers import QuantLinear
from .packed import pack_ternary, unpack_ternary, pack_int4, unpack_int4

try:
    from .fused import ef_project_fused
    _FUSED_OK = True
except Exception:
    _FUSED_OK = False

ACC_LEVELS = 16  # acc4 고정


class PackedEFState:
    def __init__(self, model):
        self.layers = []
        for m in model.modules():
            if isinstance(m, QuantLinear):
                scale = m.weight.detach().float().std(dim=-1, keepdim=True).clamp(min=1e-8).clone()
                with torch.no_grad():
                    q = torch.round(m.weight / scale).clamp(-1.0, 1.0)
                    m.weight.copy_(q * scale)
                M, K = q.shape
                m._pef_scale = scale
                m._pef_pq = pack_ternary(q)
                m._pef_pr = pack_int4(torch.zeros(M, K, dtype=torch.int8, device=q.device))
                m._pef_K = K
                self.layers.append(m)

    @torch.no_grad()
    def project(self, r_clamp=1.0, r_stochastic=True):
        """optimizer step 후 호출 — 수학은 EFState와 동일, 저장만 패킹."""
        if _FUSED_OK:
            # 융합 Triton 커널 — bitwise 검증 완료 (레퍼런스와 deterministic 일치).
            # 시드 카운터: 같은 난수열이 스텝마다 반복되면 SR이 좌표 편향으로
            # 변질되므로 매 호출 증가 — philox라 스트림 품질은 torch와 동급.
            PackedEFState._seed = getattr(PackedEFState, "_seed", 0) + 1
            for m in self.layers:
                ef_project_fused(m.weight, m._pef_pq, m._pef_pr, m._pef_scale,
                                 r_clamp=r_clamp, stochastic=r_stochastic,
                                 seed=PackedEFState._seed)
            return
        step = 2 * r_clamp / ACC_LEVELS
        for m in self.layers:
            w = m.weight
            scale = m._pef_scale
            K = m._pef_K

            # 잔차 복원 (fp32 transient)
            n = unpack_int4(m._pef_pr, K).to(torch.float32)
            r = n * step

            u = w / scale
            v = u + r
            q = torch.round(v).clamp(-1.0, 1.0)
            r_new = (v - q).clamp(-r_clamp, r_clamp)

            scaled = r_new / step
            if r_stochastic:
                floor_r = torch.floor(scaled)
                prob = (scaled - floor_r).clamp(0.0, 1.0)
                prob = torch.nan_to_num(prob, nan=0.0)
                n_new = floor_r + torch.bernoulli(prob)
            else:
                n_new = torch.round(scaled)
            n_new = n_new.clamp(-8, 7).to(torch.int8)

            m._pef_pr = pack_int4(n_new)
            m._pef_pq = pack_ternary(q)
            w.copy_(q * scale)

    def persistent_bytes(self):
        """영구 저장의 실제 바이트 합계 — 회계가 아니라 실측."""
        total = 0
        for m in self.layers:
            total += m._pef_pq.numel()          # uint8
            total += m._pef_pr.numel()          # uint8 (니블 패킹)
            total += m._pef_scale.numel() * 4   # fp32 scale
        return total
