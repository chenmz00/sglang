"""Fused DeepSeek-V4 final mHC mixer."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mhc_head_kernel(
    x_ptr,
    fn_ptr,
    scale_ptr,
    base_ptr,
    y_ptr,
    hidden_size: tl.constexpr,
    HC_MULT: tl.constexpr,
    K_TOTAL: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    norm_eps: tl.constexpr,
    hc_eps: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * K_TOTAL
    mix_index = tl.arange(0, HC_MULT)
    sumsq = tl.zeros((), dtype=tl.float32)
    mixes = tl.zeros((HC_MULT,), dtype=tl.float32)

    for k_start in tl.range(0, K_TOTAL, BLOCK_K):
        k = k_start + tl.arange(0, BLOCK_K)
        k_mask = k < K_TOTAL
        x_tile = tl.load(x_row + k, mask=k_mask, other=0.0).to(tl.float32)
        sumsq += tl.sum(x_tile * x_tile, axis=0)
        fn_offsets = mix_index[:, None] * K_TOTAL + k[None, :]
        fn_tile = tl.load(fn_ptr + fn_offsets, mask=k_mask[None, :], other=0.0)
        mixes += tl.sum(fn_tile * x_tile[None, :], axis=1)

    inv_rms = tl.rsqrt(sumsq / K_TOTAL + norm_eps)
    scale = tl.load(scale_ptr).to(tl.float32)
    base = tl.load(base_ptr + mix_index).to(tl.float32)
    weights = tl.sigmoid(mixes * inv_rms * scale + base) + hc_eps
    y_row = y_ptr + row * hidden_size

    for d_start in tl.range(0, hidden_size, BLOCK_D):
        d = d_start + tl.arange(0, BLOCK_D)
        d_mask = d < hidden_size
        x_offsets = mix_index[:, None] * hidden_size + d[None, :]
        x_block = tl.load(
            x_row + x_offsets, mask=d_mask[None, :], other=0.0
        ).to(tl.float32)
        output = tl.sum(weights[:, None] * x_block, axis=0)
        tl.store(y_row + d, output, mask=d_mask)


def fused_mhc_head(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    """Collapse ``[tokens, hc, hidden]`` without FP32 activation tensors."""
    if not x.is_cuda or x.ndim != 3 or not x.is_contiguous():
        raise ValueError("fused_mhc_head requires a contiguous CUDA 3D tensor")
    if hc_fn.dtype != torch.float32 or not hc_fn.is_contiguous():
        raise ValueError("fused_mhc_head requires contiguous FP32 hc_fn")
    tokens, hc_mult, hidden_size = x.shape
    if hc_mult != triton.next_power_of_2(hc_mult):
        raise ValueError("fused_mhc_head currently requires power-of-two hc_mult")
    if hc_fn.shape != (hc_mult, hc_mult * hidden_size):
        raise ValueError("fused_mhc_head hc_fn shape mismatch")
    if hc_scale.numel() != 1 or hc_base.shape != (hc_mult,):
        raise ValueError("fused_mhc_head scale/base shape mismatch")

    output = torch.empty((tokens, hidden_size), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return output
    _mhc_head_kernel[(tokens,)](
        x,
        hc_fn,
        hc_scale,
        hc_base,
        output,
        hidden_size=hidden_size,
        HC_MULT=hc_mult,
        K_TOTAL=hc_mult * hidden_size,
        BLOCK_K=512,
        BLOCK_D=512,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        num_warps=4,
    )
    return output
