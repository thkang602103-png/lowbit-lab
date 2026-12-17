"""융합 커널 — ef.project의 15~25회 메모리 왕복을 1회로.

배경: PackedEFState.project는 좌표마다 독립인 elementwise 수학인데
PyTorch eager로 쓰면 연산마다 커널이 떠서 행렬 전체를 읽고쓰기 반복.
행렬곱은 cuBLAS라 빠른데 정작 양자화 갱신이 이삿짐 왕복으로 지배하는 비용 — 
스케일이 고정 per-row라 리덕션이 없어 단일 커널로 완전 융합 가능.

수학은 PackedEFState.project와 정확히 동일:
  r = n * step ; v = w/scale + r ; q = clamp(round(v), -1, 1)
  r_new = clamp(v - q, -1, 1) ; scaled = r_new / step
  n_new = floor(scaled) + bernoulli(scaled - floor(scaled))  (stochastic)
  출력: 패킹 q (2bit), 패킹 n (4bit), w = q * scale
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _ef_project_kernel(
    w_ptr, pq_ptr, pr_ptr, scale_ptr,
    K, stride_wm, stride_wk,
    stride_pqm, stride_pqk,   # pq: [M, K//4] uint8
    stride_prm, stride_prk,   # pr: [M, K//2] uint8
    step_val, r_clamp, seed,
    STOCHASTIC: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """한 프로그램이 한 행의 BLOCK_K(4의 배수) 연속 좌표를 처리."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K

    scale = tl.load(scale_ptr + pid_m)

    # --- 패킹 잔차 언팩 (nibble) ---
    # byte 하나에 좌표 2개: lo=하위니블, hi=상위니블. k번째는 byte[k//2]의 (k%2)*4 비트.
    offs_kb = offs_k // 2
    pr_ptrs = pr_ptr + pid_m * stride_prm + offs_kb * stride_prk
    packed_r = tl.load(pr_ptrs, mask=k_mask, other=0)
    shift_r = (offs_k % 2) * 4
    n = ((packed_r >> shift_r) & 0x0F).to(tl.int32) - 8   # [-8, 7] 복원 (니블은 0~15, -8 오프셋)

    # --- 패킹 가중치는 읽을 필요 없음: q는 w/scale + r에서 다시 계산 ---
    # (현재 w는 q*scale과 정확히 일치한다는 불변조건 — project의 수학과 동일)
    w_ptrs = w_ptr + pid_m * stride_wm + offs_k * stride_wk
    w = tl.load(w_ptrs, mask=k_mask, other=0.0)

    u = w / scale
    v = u + n.to(tl.float32) * step_val
    q = tl.extra.cuda.libdevice.rint(v)  # torch.round와 동일한 half-to-even
    q = tl.minimum(tl.maximum(q, -1.0), 1.0)
    r_new = v - q
    r_new = tl.minimum(tl.maximum(r_new, -r_clamp), r_clamp)
    scaled = r_new / step_val

    if STOCHASTIC:
        floor_r = tl.math.floor(scaled)
        prob = scaled - floor_r
        prob = tl.minimum(tl.maximum(prob, 0.0), 1.0)
        # philox RNG — 좌표마다 독립 난수
        rand = tl.rand(seed, offs_k + pid_m * K)
        n_new = floor_r + (rand < prob).to(tl.float32)
    else:
        n_new = tl.extra.cuda.libdevice.rint(scaled)  # half-to-even
    n_new = tl.minimum(tl.maximum(n_new, -8.0), 7.0)
    n_i = n_new.to(tl.int32)

    # --- 재패킹: ternary q (2bit × 4연속) ---
    # 같은 바이트의 4좌표를 한 프로그램이 다 처리하므로(BLOCK_K 4배수) reshape-합산 가능
    c = (q.to(tl.int32) + 1)  # {-1,0,1} → {0,1,2}
    c4 = tl.reshape(c, (BLOCK_K // 4, 4))
    sh4 = tl.arange(0, 4) * 2
    pq_byte = tl.sum(c4 << sh4[None, :], axis=1)   # 비트가 안 겹치므로 합=OR
    offs_pq = pid_k * (BLOCK_K // 4) + tl.arange(0, BLOCK_K // 4)
    pq_ptrs = pq_ptr + pid_m * stride_pqm + offs_pq * stride_pqk
    pq_mask = offs_pq < (K // 4)
    tl.store(pq_ptrs, pq_byte.to(tl.uint8), mask=pq_mask)

    # --- 재패킹: 잔차 n (4bit × 2연속) ---
    cn = n_i + 8  # [-8,7] → [0,15]
    c2 = tl.reshape(cn, (BLOCK_K // 2, 2))
    sh2 = tl.arange(0, 2) * 4
    pr_byte = tl.sum(c2 << sh2[None, :], axis=1)
    offs_pr = pid_k * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    pr_ptrs2 = pr_ptr + pid_m * stride_prm + offs_pr * stride_prk
    pr_mask = offs_pr < (K // 2)
    tl.store(pr_ptrs2, pr_byte.to(tl.uint8), mask=pr_mask)

    # --- w 갱신 ---
    w_new = q * scale
    tl.store(w_ptrs, w_new, mask=k_mask)


def ef_project_fused(w, pq, pr, scale, r_clamp=1.0, stochastic=True, seed=0):
    """레퍼런스 PackedEFState.project 단일 레이어 버전의 융합 커널.

    w: [M, K] fp32 (in-place 갱신), pq: [M, K//4] uint8, pr: [M, K//2] uint8,
    scale: [M, 1] fp32.
    """
    M, K = w.shape
    ACC_LEVELS = 16
    step_val = 2 * r_clamp / ACC_LEVELS
    BLOCK_K = 128  # 4의 배수 — 패킹 바이트 정렬
    assert K % 4 == 0
    grid = (M, triton.cdiv(K, BLOCK_K))
    _ef_project_kernel[grid](
        w, pq, pr, scale,
        K, w.stride(0), w.stride(1),
        pq.stride(0), pq.stride(1),
        pr.stride(0), pr.stride(1),
        step_val, r_clamp, seed,
        STOCHASTIC=stochastic,
        BLOCK_K=BLOCK_K,
    )
