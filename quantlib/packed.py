"""패킹된 ternary matmul — 시뮬레이션에서 실제 하드웨어로.

패킹 포맷: trit ∈ {-1,0,+1} → code = trit+1 ∈ {0,1,2}, 2bit씩 4개를 1바이트에.
  byte = c0 | c1<<2 | c2<<4 | c3<<6  (k번째 값은 byte[k//4]의 (k%4)*2 비트)
  fp32 저장 대비 16배 압축 (정보이론적 한계 1.58bit 대비 21% 낭비 — 단순성과 트레이드)

커널 트릭: 위치별 분해. k ≡ sub (mod 4) 위치끼리 모으면
  Y = Σ_sub W_sub @ X_sub — 언팩 인터리빙 없이 정확한 matmul.
"""
import torch
import triton
import triton.language as tl


def pack_ternary(q: torch.Tensor) -> torch.Tensor:
    """int 텐서(값 ∈ {-1,0,1}) [M, K] → uint8 [M, K//4]. K는 4의 배수여야 함."""
    M, K = q.shape
    assert K % 4 == 0, "K must be divisible by 4"
    assert q.abs().max() <= 1, "values must be in {-1,0,1}"
    c = (q + 1).to(torch.uint8).view(M, K // 4, 4)
    packed = (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6))
    return packed.contiguous()


def unpack_ternary(packed: torch.Tensor, K: int) -> torch.Tensor:
    """uint8 [M, K//4] → float32 [M, K] (값 ∈ {-1,0,1}). 참조/검증용."""
    M = packed.shape[0]
    c = torch.zeros(M, K // 4, 4, dtype=torch.uint8, device=packed.device)
    for sub in range(4):
        c[..., sub] = (packed >> (2 * sub)) & 3
    return (c.view(M, K).to(torch.float32) - 1.0)


@triton.jit
def _ternary_matmul_kernel(
    x_ptr, wp_ptr, scale_ptr, y_ptr,
    M, N, K,
    stride_xn, stride_xk,
    stride_wpm, stride_wpk,
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Y[N, M] = X[N, K] @ (scale·W)[M, K]^T — W는 2bit 패킹 ternary.

    x는 [N, K] row-major, wp는 [M, K//4] uint8, y는 [N, M].
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    K4 = K // 4
    for k4_start in range(0, K4, BLOCK_K // 4):
        offs_k4 = k4_start + tl.arange(0, BLOCK_K // 4)
        k4_mask = offs_k4 < K4

        # 패킹된 바이트 로드 [BLOCK_M, BLOCK_K//4]
        wp_ptrs = wp_ptr + offs_m[:, None] * stride_wpm + offs_k4[None, :] * stride_wpk
        packed = tl.load(wp_ptrs, mask=m_mask[:, None] & k4_mask[None, :], other=0)

        # 4개 sub-위치로 분해해 정확한 부분 matmul
        for sub in tl.static_range(4):
            # fp16 텐서코어 경로 — trit은 fp16으로 정확히 표현되므로 무손실
            wsub = (((packed >> (2 * sub)) & 3).to(tl.float32) - 1.0).to(tl.float16)
            offs_kx = (k4_start + tl.arange(0, BLOCK_K // 4)) * 4 + sub
            x_ptrs = x_ptr + offs_n[None, :] * stride_xn + offs_kx[:, None] * stride_xk
            xsub = tl.load(x_ptrs, mask=(offs_kx[:, None] < K) & n_mask[None, :], other=0.0)
            acc += tl.dot(wsub, xsub.to(tl.float16), out_dtype=tl.float32)

    # per-row 스케일 적용 후 저장
    scale = tl.load(scale_ptr + offs_m, mask=m_mask, other=0.0)
    acc = acc * scale[:, None]
    y_ptrs = y_ptr + offs_n[None, :] * stride_ym + offs_m[:, None] * stride_yn
    tl.store(y_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def ternary_matmul(x: torch.Tensor, packed_w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x [N, K] @ (scale·W)[M, K]^T → [N, M]. 패킹 커널 진입점."""
    N, K = x.shape
    M = packed_w.shape[0]
    y = torch.empty(N, M, device=x.device, dtype=torch.float32)

    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _ternary_matmul_kernel[grid](
        x, packed_w, scale, y,
        M, N, K,
        x.stride(0), x.stride(1),
        packed_w.stride(0), packed_w.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return y


def pack_int4(n: torch.Tensor) -> torch.Tensor:
    """int8 텐서(값 ∈ [-8, 7]) → uint8 니블 패킹. 마지막 차원을 2개씩 묶음.

    인코딩: n + 8 ∈ [0, 15] 를 하위/상위 니블에.
    """
    assert n.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    shape = n.shape
    K = shape[-1]
    pad = K % 2
    if pad:
        n = torch.nn.functional.pad(n, (0, 1))
    c = (n + 8).to(torch.uint8).view(*shape[:-1], -1, 2)
    packed = (c[..., 0] | (c[..., 1] << 4)).contiguous()
    return packed


def unpack_int4(packed: torch.Tensor, K: int) -> torch.Tensor:
    """uint8 니블 패킹 → int8 [..., K]. 패딩 제거."""
    lo = (packed & 0x0F)
    hi = (packed >> 4)
    n = torch.stack([lo, hi], dim=-1).view(*packed.shape[:-1], -1)[..., :K]
    return n.to(torch.int8) - 8
