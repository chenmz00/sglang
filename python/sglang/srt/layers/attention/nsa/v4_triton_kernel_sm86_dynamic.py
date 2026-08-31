# SPDX-License-Identifier: Apache-2.0
"""Dynamic tiled Tensor Core path for the SM86 BF16 V4 decode fallback.

Every stage reads ``total_len``
from GPU length tensors and only processes live KV rows.  Workspace capacity
is derived from the original index tensors, exactly like the production
fallback's bounds; it is not a compute dimension.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .v4_triton_kernel import (
    DEEPSEEK_V4_MLA_HEAD_DIM as HEAD_DIM,
    FP8_DS_BF16_TOKEN_ELEMS as TOKEN_ELEMS,
    LOG2E,
)


PACK_ROWS = 8
# Execution micro-tiles only. They do not impose a KV-capacity limit; the
# launch grid comes from the production index-table shapes below.
QK_BLOCK_H = 16
QK_BLOCK_N = 32
PV_BLOCK_H = 16
PV_BLOCK_N = 512
PV_BLOCK_D = 32
SOFTMAX_BLOCK_N = 1024


@dataclass
class SM86DynamicMQAWorkspace:
    """Graph-stable storage whose capacity matches the source index tables."""

    packed_k: torch.Tensor
    valid_rows: torch.Tensor
    logits: torch.Tensor
    probabilities: torch.Tensor

    @property
    def capacity(self) -> int:
        return self.packed_k.shape[0]

    @classmethod
    def allocate(
        cls,
        q: torch.Tensor,
        swa_indices: torch.Tensor,
        extra_indices: torch.Tensor | None,
    ) -> "SM86DynamicMQAWorkspace":
        num_tokens, num_heads, head_dim = q.shape
        if num_tokens != 1:
            raise ValueError("dynamic Tensor Core path requires batch/decode=1")
        if head_dim != HEAD_DIM:
            raise ValueError(f"expected head_dim={HEAD_DIM}, got {head_dim}")
        capacity = swa_indices.shape[-1]
        if extra_indices is not None:
            capacity += extra_indices.shape[-1]
        if capacity < 1:
            raise ValueError("index capacity must be positive")
        return cls(
            packed_k=torch.empty(
                (capacity, head_dim), dtype=torch.bfloat16, device=q.device
            ),
            valid_rows=torch.empty(
                capacity, dtype=torch.int8, device=q.device
            ),
            logits=torch.empty(
                (num_heads, capacity), dtype=torch.float32, device=q.device
            ),
            probabilities=torch.empty(
                (num_heads, capacity), dtype=torch.bfloat16, device=q.device
            ),
        )


@triton.jit
def _pack_selected_k_dynamic_kernel(
    swa_cache_bf16_ptr,
    swa_indices_ptr,
    swa_lens_ptr,
    extra_cache_bf16_ptr,
    extra_indices_ptr,
    extra_lens_ptr,
    packed_k_ptr,
    valid_rows_ptr,
    swa_index_topk: tl.constexpr,
    extra_index_topk: tl.constexpr,
    swa_num_blocks: tl.constexpr,
    extra_num_blocks: tl.constexpr,
    swa_block_size: tl.constexpr,
    extra_block_size: tl.constexpr,
    swa_stride_block_elems: tl.constexpr,
    extra_stride_block_elems: tl.constexpr,
    stride_swa_idx_k: tl.constexpr,
    stride_extra_idx_k: tl.constexpr,
    stride_packed_row: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TOKEN_ELEMS_CONST: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    row_start = tl.program_id(0) * BLOCK_ROWS
    swa_len = tl.load(swa_lens_ptr)
    extra_len = tl.load(extra_lens_ptr) if HAS_EXTRA else 0
    total_len = extra_len + swa_len
    if row_start >= total_len:
        return

    rows = row_start + tl.arange(0, BLOCK_ROWS)
    offs_d = tl.arange(0, BLOCK_D)
    use_extra = HAS_EXTRA & (rows < extra_len)
    use_swa = (rows >= extra_len) & (rows < total_len)

    extra_cols = rows
    swa_cols = rows - extra_len
    extra_idx = tl.load(
        extra_indices_ptr + extra_cols * stride_extra_idx_k,
        mask=HAS_EXTRA & (extra_cols < extra_index_topk),
        other=-1,
    )
    swa_idx = tl.load(
        swa_indices_ptr + swa_cols * stride_swa_idx_k,
        mask=(swa_cols >= 0) & (swa_cols < swa_index_topk),
        other=-1,
    )
    idx = tl.where(use_extra, extra_idx, swa_idx)

    extra_block = idx // extra_block_size
    extra_pos = idx - extra_block * extra_block_size
    swa_block = idx // swa_block_size
    swa_pos = idx - swa_block * swa_block_size
    valid_extra = use_extra & (idx >= 0) & (extra_block < extra_num_blocks)
    valid_swa = use_swa & (idx >= 0) & (swa_block < swa_num_blocks)
    valid = valid_extra | valid_swa

    extra_base = (
        extra_block * extra_stride_block_elems
        + extra_pos * TOKEN_ELEMS_CONST
    )
    swa_base = swa_block * swa_stride_block_elems + swa_pos * TOKEN_ELEMS_CONST
    token_base = tl.where(use_extra, extra_base, swa_base)
    source_ptr = tl.where(
        use_extra[:, None], extra_cache_bf16_ptr, swa_cache_bf16_ptr
    )
    values = tl.load(
        source_ptr + token_base[:, None] + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    tl.store(
        packed_k_ptr + rows[:, None] * stride_packed_row + offs_d[None, :],
        values,
        mask=(rows < total_len)[:, None],
    )
    tl.store(
        valid_rows_ptr + rows,
        valid.to(tl.int8),
        mask=rows < total_len,
    )


@triton.jit
def _qk_dynamic_tensorcore_kernel(
    q_ptr,
    packed_k_ptr,
    valid_rows_ptr,
    swa_lens_ptr,
    extra_lens_ptr,
    logits_ptr,
    num_heads: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_packed_row: tl.constexpr,
    stride_logits_h: tl.constexpr,
    sm_scale_log2: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    head_start = tl.program_id(0) * BLOCK_H
    kv_start = tl.program_id(1) * BLOCK_N
    swa_len = tl.load(swa_lens_ptr)
    extra_len = tl.load(extra_lens_ptr) if HAS_EXTRA else 0
    total_len = extra_len + swa_len
    if kv_start >= total_len:
        return

    heads = head_start + tl.arange(0, BLOCK_H)
    offs_n = kv_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_h = heads < num_heads
    mask_n = offs_n < total_len
    valid_n = tl.load(valid_rows_ptr + offs_n, mask=mask_n, other=0).to(tl.int1)

    q = tl.load(
        q_ptr + heads[:, None] * stride_qh + offs_d[None, :] * stride_qd,
        mask=mask_h[:, None],
        other=0.0,
    )
    k = tl.load(
        packed_k_ptr
        + offs_n[:, None] * stride_packed_row
        + offs_d[None, :],
        mask=mask_n[:, None],
        other=0.0,
    )
    scores_log2 = tl.dot(q, tl.trans(k)) * sm_scale_log2
    scores_log2 = tl.where(valid_n[None, :], scores_log2, -float("inf"))
    tl.store(
        logits_ptr + heads[:, None] * stride_logits_h + offs_n[None, :],
        scores_log2,
        mask=mask_h[:, None] & mask_n[None, :],
    )


@triton.jit
def _softmax_dynamic_kernel(
    logits_ptr,
    valid_rows_ptr,
    swa_lens_ptr,
    extra_lens_ptr,
    sink_ptr,
    probabilities_ptr,
    stride_logits_h: tl.constexpr,
    stride_probabilities_h: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_SINK: tl.constexpr,
    LOG2E_CONST: tl.constexpr,
):
    head = tl.program_id(0)
    swa_len = tl.load(swa_lens_ptr)
    extra_len = tl.load(extra_lens_ptr) if HAS_EXTRA else 0
    total_len = swa_len + extra_len
    loop_end = tl.cdiv(total_len, BLOCK_N) * BLOCK_N

    if HAS_SINK:
        sink_log2 = tl.load(sink_ptr + head) * LOG2E_CONST
        row_max = sink_log2
        denominator = 1.0
    else:
        row_max = -float("inf")
        denominator = 0.0

    for start in range(0, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        in_range = offs_n < total_len
        if HAS_SINK:
            # QK already wrote -inf for invalid rows. The production path
            # always has a finite sink, so no second validity load is needed.
            valid = in_range
        else:
            valid = in_range & tl.load(
                valid_rows_ptr + offs_n, mask=in_range, other=0
            ).to(tl.int1)
        scores = tl.load(
            logits_ptr + head * stride_logits_h + offs_n,
            mask=valid,
            other=-float("inf"),
        )
        tile_max = tl.max(scores, axis=0)
        new_max = tl.maximum(row_max, tile_max)
        denominator *= tl.exp2(row_max - new_max)
        weights = tl.exp2(scores - new_max)
        denominator += tl.sum(tl.where(valid, weights, 0.0), axis=0)
        row_max = new_max

    inverse_denominator = 1.0 / tl.maximum(denominator, 1.0e-20)
    for start in range(0, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        in_range = offs_n < total_len
        if HAS_SINK:
            valid = in_range
        else:
            valid = in_range & tl.load(
                valid_rows_ptr + offs_n, mask=in_range, other=0
            ).to(tl.int1)
        scores = tl.load(
            logits_ptr + head * stride_logits_h + offs_n,
            mask=valid,
            other=-float("inf"),
        )
        probabilities = tl.where(
            valid, tl.exp2(scores - row_max) * inverse_denominator, 0.0
        )
        tl.store(
            probabilities_ptr + head * stride_probabilities_h + offs_n,
            probabilities.to(tl.bfloat16),
            mask=in_range,
        )


@triton.jit
def _pv_dynamic_tensorcore_kernel(
    probabilities_ptr,
    packed_k_ptr,
    swa_lens_ptr,
    extra_lens_ptr,
    out_ptr,
    num_heads: tl.constexpr,
    stride_probabilities_h: tl.constexpr,
    stride_packed_row: tl.constexpr,
    stride_out_h: tl.constexpr,
    stride_out_d: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEAD_DIM_CONST: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    heads = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_h = heads < num_heads
    mask_d = offs_d < HEAD_DIM_CONST
    swa_len = tl.load(swa_lens_ptr)
    extra_len = tl.load(extra_lens_ptr) if HAS_EXTRA else 0
    total_len = swa_len + extra_len
    loop_end = tl.cdiv(total_len, BLOCK_N) * BLOCK_N

    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
    for start in range(0, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < total_len
        probabilities = tl.load(
            probabilities_ptr
            + heads[:, None] * stride_probabilities_h
            + offs_n[None, :],
            mask=mask_h[:, None] & mask_n[None, :],
            other=0.0,
        )
        k = tl.load(
            packed_k_ptr
            + offs_n[:, None] * stride_packed_row
            + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc += tl.dot(probabilities, k)

    tl.store(
        out_ptr + heads[:, None] * stride_out_h + offs_d[None, :] * stride_out_d,
        acc.to(tl.bfloat16),
        mask=mask_h[:, None] & mask_d[None, :],
    )


def _prepare_inputs(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    extra_cache: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    extra_lens: torch.Tensor | None,
):
    if swa_indices.ndim == 3:
        swa_indices = swa_indices.squeeze(1)
    if extra_indices is not None and extra_indices.ndim == 3:
        extra_indices = extra_indices.squeeze(1)

    num_tokens, num_heads, head_dim = q.shape
    if head_dim != HEAD_DIM:
        raise ValueError(f"expected head_dim={HEAD_DIM}, got {head_dim}")
    has_extra = bool(
        extra_cache is not None
        and extra_indices is not None
        and extra_lens is not None
    )
    if not has_extra:
        extra_cache = swa_cache
        extra_indices = swa_indices[:, :1]
        extra_lens = swa_lens

    assert extra_cache is not None
    assert extra_indices is not None
    assert extra_lens is not None
    return (
        num_tokens,
        num_heads,
        has_extra,
        swa_cache.view(torch.bfloat16),
        swa_indices,
        extra_cache.view(torch.bfloat16),
        extra_indices,
        extra_lens,
    )


def decode_sparse_attention_bf16_dynamic(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    out: torch.Tensor,
    extra_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lens: torch.Tensor | None = None,
    *,
    workspace: SM86DynamicMQAWorkspace,
) -> None:
    """Run a graph-safe dynamic-length Tensor Core attention pipeline."""
    (
        num_tokens,
        num_heads,
        has_extra,
        swa_cache_bf16,
        swa_indices,
        extra_cache_bf16,
        extra_indices,
        extra_lens,
    ) = _prepare_inputs(
        q,
        swa_cache,
        swa_indices,
        swa_lens,
        extra_cache,
        extra_indices,
        extra_lens,
    )
    if num_tokens == 0:
        return
    if num_tokens != 1:
        raise ValueError("dynamic Tensor Core path requires batch/decode=1")

    index_capacity = swa_indices.shape[-1]
    if has_extra:
        index_capacity += extra_indices.shape[-1]
    if workspace.capacity != index_capacity:
        raise ValueError(
            f"workspace capacity={workspace.capacity} does not match "
            f"the source index capacity={index_capacity}"
        )
    expected_stats = (num_heads, workspace.capacity)
    if workspace.packed_k.shape != (workspace.capacity, HEAD_DIM):
        raise ValueError("workspace.packed_k has an invalid shape")
    if workspace.valid_rows.shape != (workspace.capacity,):
        raise ValueError("workspace.valid_rows has an invalid shape")
    if workspace.logits.shape != expected_stats:
        raise ValueError(f"workspace.logits must have shape {expected_stats}")
    if workspace.probabilities.shape != expected_stats:
        raise ValueError(
            f"workspace.probabilities must have shape {expected_stats}"
        )

    _pack_selected_k_dynamic_kernel[
        (triton.cdiv(workspace.capacity, PACK_ROWS),)
    ](
        swa_cache_bf16,
        swa_indices,
        swa_lens,
        extra_cache_bf16,
        extra_indices,
        extra_lens,
        workspace.packed_k,
        workspace.valid_rows,
        swa_index_topk=swa_indices.shape[-1],
        extra_index_topk=extra_indices.shape[-1] if has_extra else 0,
        swa_num_blocks=swa_cache_bf16.shape[0],
        extra_num_blocks=extra_cache_bf16.shape[0],
        swa_block_size=swa_cache_bf16.shape[1],
        extra_block_size=extra_cache_bf16.shape[1],
        swa_stride_block_elems=swa_cache_bf16.stride(0),
        extra_stride_block_elems=extra_cache_bf16.stride(0),
        stride_swa_idx_k=swa_indices.stride(1),
        stride_extra_idx_k=extra_indices.stride(1),
        stride_packed_row=workspace.packed_k.stride(0),
        BLOCK_ROWS=PACK_ROWS,
        BLOCK_D=HEAD_DIM,
        TOKEN_ELEMS_CONST=TOKEN_ELEMS,
        HAS_EXTRA=has_extra,
        num_stages=1,
        num_warps=8,
    )

    qk_grid = (
        triton.cdiv(num_heads, QK_BLOCK_H),
        triton.cdiv(workspace.capacity, QK_BLOCK_N),
    )
    _qk_dynamic_tensorcore_kernel[qk_grid](
        q,
        workspace.packed_k,
        workspace.valid_rows,
        swa_lens,
        extra_lens,
        workspace.logits,
        num_heads=num_heads,
        stride_qh=q.stride(1),
        stride_qd=q.stride(2),
        stride_packed_row=workspace.packed_k.stride(0),
        stride_logits_h=workspace.logits.stride(0),
        sm_scale_log2=scale * LOG2E,
        BLOCK_H=QK_BLOCK_H,
        BLOCK_N=QK_BLOCK_N,
        BLOCK_D=HEAD_DIM,
        HAS_EXTRA=has_extra,
        num_stages=1,
        num_warps=8,
    )

    _softmax_dynamic_kernel[(num_heads,)](
        workspace.logits,
        workspace.valid_rows,
        swa_lens,
        extra_lens,
        attn_sink if attn_sink is not None else q,
        workspace.probabilities,
        stride_logits_h=workspace.logits.stride(0),
        stride_probabilities_h=workspace.probabilities.stride(0),
        BLOCK_N=SOFTMAX_BLOCK_N,
        HAS_EXTRA=has_extra,
        HAS_SINK=attn_sink is not None,
        LOG2E_CONST=LOG2E,
        num_stages=1,
        num_warps=4,
    )

    pv_grid = (
        triton.cdiv(num_heads, PV_BLOCK_H),
        triton.cdiv(HEAD_DIM, PV_BLOCK_D),
    )
    _pv_dynamic_tensorcore_kernel[pv_grid](
        workspace.probabilities,
        workspace.packed_k,
        swa_lens,
        extra_lens,
        out,
        num_heads=num_heads,
        stride_probabilities_h=workspace.probabilities.stride(0),
        stride_packed_row=workspace.packed_k.stride(0),
        stride_out_h=out.stride(1),
        stride_out_d=out.stride(2),
        BLOCK_H=PV_BLOCK_H,
        BLOCK_N=PV_BLOCK_N,
        BLOCK_D=PV_BLOCK_D,
        HEAD_DIM_CONST=HEAD_DIM,
        HAS_EXTRA=has_extra,
        num_stages=1,
        num_warps=4,
    )
