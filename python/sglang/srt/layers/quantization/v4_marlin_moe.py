# SPDX-License-Identifier: Apache-2.0
"""Prepared-weight Marlin backend for DeepSeek V4 MXFP4 MoE.

The preparation API is deliberately out-of-place and stream ordered.  A
layerwise loader can therefore target either resident weight buffer without
introducing events or synchronization in this module.  The compute API keeps
all shape-dependent storage in a per-CUDA-stream cache; steady-state forward
contains no allocator, transpose, concat, or routing conversion traffic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.jit_kernel.gptq_marlin_repack import mxfp4_marlin_repack
from sglang.jit_kernel.moe_wna16_marlin import moe_wna16_marlin_gemm

V4_FP4_GROUP_SIZE = 32
_MARLIN_TILE = 16
_MAX_THREAD_N = 256
_MOE_BLOCK_SIZES = (8, 16, 32, 48, 64)


@dataclass
class V4MarlinPreparedWeights:
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    hidden_size: int
    intermediate_size: int
    num_experts: int


@dataclass
class V4MarlinSplitContext:
    hidden_states: torch.Tensor
    prepared: V4MarlinPreparedWeights
    workspace: object
    routing_weights: torch.Tensor
    m: int
    k: int
    n: int
    topk: int
    routed_rows: int
    routed_scaling_factor: float
    w13_consumed: torch.cuda.Event
    activation_ready: torch.cuda.Event


@dataclass
class V4MarlinWarmupResult:
    """Persistent state and consumption fences produced by startup warmup."""

    w13_consumed: torch.cuda.Event
    w2_consumed: torch.cuda.Event
    workspace_nbytes: int


@triton.jit
def _swizzle_e8m0_scales_kernel(
    src,
    dst,
    total,
    per_expert,
    n,
    k_groups,
    SRC_IS_E8M0: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    expert = offsets // per_expert
    out_index = offsets - expert * per_expert

    # mxfp4_marlin_process_scales first applies the Marlin 8x8 transpose
    # permutation, then swaps the middle two elements of every group of four.
    marlin_index = (out_index // 4) * 4
    lane4 = out_index % 4
    marlin_index += tl.where(lane4 == 1, 2, tl.where(lane4 == 2, 1, lane4))
    tile = marlin_index // 64
    lane64 = marlin_index - tile * 64
    transposed_index = tile * 64 + (lane64 % 8) * 8 + lane64 // 8

    group = transposed_index // n
    col = transposed_index - group * n
    src_index = expert * per_expert + col * k_groups + group
    value = tl.load(src + src_index, mask=mask, other=0)
    if SRC_IS_E8M0:
        bits = value.to(tl.uint8)
    else:
        # V4 scales are exact powers of two.  Rounding is intentional and
        # matches torch's float -> float8_e8m0fnu conversion.
        exponent = tl.floor(tl.log2(value.to(tl.float32)) + 0.5) + 127.0
        exponent = tl.where(value > 0, exponent, 0.0)
        bits = tl.maximum(0.0, tl.minimum(255.0, exponent)).to(tl.uint8)
    tl.store(dst + offsets, bits, mask=mask)


def _swizzle_e8m0_scales(
    src: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    experts = src.shape[0]
    expected = (experts, size_n, size_k // V4_FP4_GROUP_SIZE)
    if tuple(src.shape) != expected:
        raise ValueError(f"expected scales {expected}, got {tuple(src.shape)}")
    output_shape = (experts, size_k // V4_FP4_GROUP_SIZE, size_n)
    if out is None:
        out = torch.empty(output_shape, dtype=torch.float8_e8m0fnu, device=src.device)
    elif tuple(out.shape) != output_shape or out.dtype != torch.float8_e8m0fnu:
        raise ValueError(
            f"scale out must be float8_e8m0fnu {output_shape}, got "
            f"{out.dtype} {tuple(out.shape)}"
        )

    src_is_bits = src.dtype in (torch.int8, torch.uint8, torch.float8_e8m0fnu)
    src_arg = src.view(torch.uint8) if src_is_bits else src
    total = out.numel()
    _swizzle_e8m0_scales_kernel[(triton.cdiv(total, 256),)](
        src_arg,
        out.view(torch.uint8),
        total,
        (size_k // V4_FP4_GROUP_SIZE) * size_n,
        size_n,
        size_k // V4_FP4_GROUP_SIZE,
        SRC_IS_E8M0=src_is_bits,
        BLOCK=256,
    )
    return out


def _prepared_shapes(num_experts: int, hidden_size: int, intermediate_size: int):
    return (
        (num_experts, hidden_size // _MARLIN_TILE, 4 * intermediate_size),
        (num_experts, hidden_size // V4_FP4_GROUP_SIZE, 2 * intermediate_size),
        (num_experts, intermediate_size // _MARLIN_TILE, 2 * hidden_size),
        (num_experts, intermediate_size // V4_FP4_GROUP_SIZE, hidden_size),
    )


def get_v4_mxfp4_marlin_storage_nbytes(
    *, num_experts: int, hidden_size: int, intermediate_size: int
) -> int:
    """Return the bytes required for one prepared V4 MXFP4 layer image.

    Keeping this calculation next to ``allocate_v4_mxfp4_marlin`` lets the
    lazy layerwise-prefill path reserve KV-cache budget without allocating the
    prepared tensors during server startup.
    """
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    if hidden_size % 64 or intermediate_size % 64:
        raise ValueError(
            "Marlin requires hidden/intermediate multiples of 64, got "
            f"{hidden_size}/{intermediate_size}"
        )

    w13, w13_scale, w2, w2_scale = _prepared_shapes(
        num_experts, hidden_size, intermediate_size
    )
    return (
        math.prod(w13) * torch.tensor([], dtype=torch.int32).element_size()
        + math.prod(w13_scale)
        * torch.tensor([], dtype=torch.float8_e8m0fnu).element_size()
        + math.prod(w2) * torch.tensor([], dtype=torch.int32).element_size()
        + math.prod(w2_scale)
        * torch.tensor([], dtype=torch.float8_e8m0fnu).element_size()
    )


def allocate_v4_mxfp4_marlin(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
) -> V4MarlinPreparedWeights:
    """Allocate stable caller-owned Marlin storage without reading raw weights."""
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    if hidden_size % 64 or intermediate_size % 64:
        raise ValueError(
            "Marlin requires hidden/intermediate multiples of 64, got "
            f"{hidden_size}/{intermediate_size}"
        )
    shapes = _prepared_shapes(num_experts, hidden_size, intermediate_size)
    return V4MarlinPreparedWeights(
        w13=torch.empty(shapes[0], dtype=torch.int32, device=device),
        w13_scale=torch.empty(shapes[1], dtype=torch.float8_e8m0fnu, device=device),
        w2=torch.empty(shapes[2], dtype=torch.int32, device=device),
        w2_scale=torch.empty(shapes[3], dtype=torch.float8_e8m0fnu, device=device),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
    )


def prepare_v4_mxfp4_marlin(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    out: Optional[V4MarlinPreparedWeights] = None,
) -> V4MarlinPreparedWeights:
    """Prepare native DSV4 weights on the current CUDA stream.

    ``out`` is optional for ordinary model loading and required by the
    layerwise double-buffer manager to keep storage addresses stable.
    """
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("V4 expert weights must be rank 3")
    experts = w13.shape[0]
    hidden_size = w13.shape[2] * 2
    intermediate_size = w2.shape[2] * 2
    if tuple(w13.shape) != (experts, 2 * intermediate_size, hidden_size // 2):
        raise ValueError(f"inconsistent w13 shape {tuple(w13.shape)}")
    if tuple(w2.shape) != (experts, hidden_size, intermediate_size // 2):
        raise ValueError(f"inconsistent w2 shape {tuple(w2.shape)}")
    if hidden_size % 64 or intermediate_size % 64:
        raise ValueError(
            f"Marlin requires hidden/intermediate multiples of 64, got "
            f"{hidden_size}/{intermediate_size}"
        )

    if out is None:
        out = allocate_v4_mxfp4_marlin(
            num_experts=experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            device=w13.device,
        )
    else:
        shapes = _prepared_shapes(experts, hidden_size, intermediate_size)
        actual = (out.w13.shape, out.w13_scale.shape, out.w2.shape, out.w2_scale.shape)
        if tuple(map(tuple, actual)) != shapes:
            raise ValueError(f"prepared output shapes {actual} do not match {shapes}")
        if (
            out.hidden_size != hidden_size
            or out.intermediate_size != intermediate_size
            or out.num_experts != experts
        ):
            raise ValueError(
                "prepared output metadata does not match raw weights: "
                f"got E/K/N={out.num_experts}/{out.hidden_size}/"
                f"{out.intermediate_size}, expected "
                f"{experts}/{hidden_size}/{intermediate_size}"
            )

    # Grid-y owns experts, so each matrix is prepared in one stream-ordered
    # launch instead of issuing hundreds of per-expert Python calls.
    mxfp4_marlin_repack(w13, hidden_size, 2 * intermediate_size, out.w13)
    mxfp4_marlin_repack(w2, intermediate_size, hidden_size, out.w2)
    _swizzle_e8m0_scales(
        w13_scale, size_k=hidden_size, size_n=2 * intermediate_size, out=out.w13_scale
    )
    _swizzle_e8m0_scales(
        w2_scale, size_k=intermediate_size, size_n=hidden_size, out=out.w2_scale
    )
    return out


@triton.jit(do_not_specialize=["total"])
def _sanitize_topk_kernel(
    ids_in, weights_in, ids_out, weights_out, total, experts, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    ids = tl.load(ids_in + offsets, mask=mask, other=-1).to(tl.int32)
    weights = tl.load(weights_in + offsets, mask=mask, other=0.0).to(tl.float32)
    valid = (ids >= 0) & (ids < experts)
    tl.store(ids_out + offsets, tl.where(valid, ids, 0), mask=mask)
    tl.store(weights_out + offsets, tl.where(valid, weights, 0.0), mask=mask)


@triton.jit(do_not_specialize=["total"])
def _swiglu_kernel(
    inp, out, total, n, limit, HAS_LIMIT: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    row = offsets // n
    col = offsets - row * n
    gate = tl.load(inp + row * (2 * n) + col, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(inp + row * (2 * n) + n + col, mask=mask, other=0.0).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, limit)
        up = tl.maximum(-limit, tl.minimum(up, limit))
    value = gate * tl.sigmoid(gate) * up
    tl.store(out + offsets, value, mask=mask)


@triton.jit(do_not_specialize=["m"])
def _topk_reduce_kernel(
    inp, out, m, k, routed_scale, TOPK: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (row < m) & (cols < k)
    acc = tl.zeros((BLOCK,), tl.float32)
    for topk_index in range(TOPK):
        acc += tl.load(
            inp + (row * TOPK + topk_index) * k + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    tl.store(out + row * k + cols, acc * routed_scale, mask=mask)


def _select_block_size(m: int, topk: int, experts: int) -> int:
    average = m * topk / max(experts, 1)
    for block in _MOE_BLOCK_SIZES:
        if average / block < 0.9:
            return block
    return 64


@dataclass
class _V4MarlinWorkspace:
    capacity_m: int
    block_size: int
    ids: torch.Tensor
    weights: torch.Tensor
    sorted_ids: torch.Tensor
    expert_ids: torch.Tensor
    num_tokens_post_pad: torch.Tensor
    cumsum: torch.Tensor
    locks: torch.Tensor
    intermediate13: torch.Tensor
    intermediate2: torch.Tensor
    c_tmp: torch.Tensor
    output: torch.Tensor
    empty: torch.Tensor


_WORKSPACES: dict[tuple, _V4MarlinWorkspace] = {}


def _routing_capacity(m: int, topk: int, experts: int, block: int) -> int:
    tokens = m * topk
    if tokens < experts + 1:
        return tokens * block
    return tokens + (experts + 1) * (block - 1)


def _get_workspace(
    hidden_states: torch.Tensor,
    weights: V4MarlinPreparedWeights,
    topk: int,
    capacity_m_hint: Optional[int] = None,
) -> _V4MarlinWorkspace:
    m = hidden_states.shape[0]
    if capacity_m_hint is not None and capacity_m_hint < m:
        raise ValueError(
            f"workspace capacity hint {capacity_m_hint} is smaller than M={m}"
        )
    block = _select_block_size(m, topk, weights.num_experts)
    stream_id = torch.cuda.current_stream(hidden_states.device).cuda_stream
    key = (
        hidden_states.device.index,
        stream_id,
        hidden_states.dtype,
        weights.hidden_size,
        weights.intermediate_size,
        weights.num_experts,
        topk,
    )
    cached = _WORKSPACES.get(key)
    required_capacity = m if capacity_m_hint is None else capacity_m_hint
    if cached is not None and cached.capacity_m >= required_capacity:
        # Capacity is independent of runtime M.  The routing block remains a
        # runtime choice so short and long prefills share one resident image
        # without giving up the block size appropriate for their actual M.
        cached.block_size = block
        return cached

    # Startup knows the scheduler's exact hard maximum. Honor that hint instead
    # of rounding 6144 to 8192 and retaining unreachable activation rows.
    capacity_m = max(
        1,
        triton.next_power_of_2(m)
        if capacity_m_hint is None
        else capacity_m_hint,
    )
    device = hidden_states.device
    k = weights.hidden_size
    n = weights.intermediate_size
    routed_by_block = {
        candidate: _routing_capacity(
            capacity_m, topk, weights.num_experts, candidate
        )
        for candidate in _MOE_BLOCK_SIZES
    }
    # One capacity allocation supports every runtime routing block.  Padding
    # storage is largest for block 64, while expert-id storage is generally
    # largest for the smaller blocks.
    routed = max(routed_by_block.values())
    route_blocks = max(
        triton.cdiv(routed_for_block, candidate)
        for candidate, routed_for_block in routed_by_block.items()
    )
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    # The same max-capacity sorted_ids tensor is passed for every runtime
    # block.  Marlin derives its minimum lock count from that tensor's full
    # length, so provision the kernel's global upper bound.  This is only
    # 4 * SM int32 values (1.3 KiB on RTX 3090).
    locks_size = max(1, sms * 4)
    c_tmp_size = 1
    for candidate, routed_for_block in routed_by_block.items():
        c_tmp_first = min(
            2 * n * routed_for_block,
            sms * 4 * candidate * _MAX_THREAD_N,
        )
        c_tmp_second = min(
            k * routed_for_block,
            sms * 4 * candidate * _MAX_THREAD_N,
        )
        if candidate == 8:
            c_tmp_first *= 2
            c_tmp_second *= 2
        c_tmp_size = max(c_tmp_size, c_tmp_first, c_tmp_second)
    routed_rows = capacity_m * topk

    cached = _V4MarlinWorkspace(
        capacity_m=capacity_m,
        block_size=block,
        ids=torch.empty((capacity_m, topk), dtype=torch.int32, device=device),
        weights=torch.empty((capacity_m, topk), dtype=torch.float32, device=device),
        sorted_ids=torch.empty(routed, dtype=torch.int32, device=device),
        expert_ids=torch.empty(route_blocks, dtype=torch.int32, device=device),
        num_tokens_post_pad=torch.empty(1, dtype=torch.int32, device=device),
        cumsum=torch.empty(weights.num_experts + 2, dtype=torch.int32, device=device),
        locks=torch.zeros(locks_size, dtype=torch.int32, device=device),
        intermediate13=torch.empty(
            routed_rows * max(2 * n, k), dtype=hidden_states.dtype, device=device
        ),
        intermediate2=torch.empty(
            (routed_rows, n), dtype=hidden_states.dtype, device=device
        ),
        c_tmp=torch.empty(c_tmp_size, dtype=torch.float32, device=device),
        output=torch.empty((capacity_m, k), dtype=hidden_states.dtype, device=device),
        empty=torch.empty(0, dtype=hidden_states.dtype, device=device),
    )
    _WORKSPACES[key] = cached
    return cached


def apply_v4_marlin_moe(
    *,
    hidden_states: torch.Tensor,
    prepared: V4MarlinPreparedWeights,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scaling_factor: float = 1.0,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    """Execute DSV4 MXFP4 MoE with deterministic non-atomic Marlin GEMMs."""
    if hidden_states.dtype != torch.bfloat16:
        raise TypeError(
            f"V4 Marlin requires BF16 activations, got {hidden_states.dtype}"
        )
    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()
    m, k = hidden_states.shape
    if k != prepared.hidden_size:
        raise ValueError(f"hidden size {k} != prepared {prepared.hidden_size}")
    if m == 0 or prepared.num_experts == 0:
        return torch.zeros_like(hidden_states)
    topk = topk_ids.shape[1]
    workspace = _get_workspace(hidden_states, prepared, topk)
    n = prepared.intermediate_size
    routed_rows = m * topk

    ids = workspace.ids[:m]
    routing_weights = workspace.weights[:m]
    _sanitize_topk_kernel[(triton.cdiv(routed_rows, 256),)](
        topk_ids,
        topk_weights,
        ids,
        routing_weights,
        routed_rows,
        prepared.num_experts,
        BLOCK=256,
    )

    from sgl_kernel import moe_align_block_size
    from sgl_kernel.scalar_type import scalar_types

    moe_align_block_size(
        ids,
        prepared.num_experts + 1,
        workspace.block_size,
        workspace.sorted_ids,
        workspace.expert_ids,
        workspace.num_tokens_post_pad,
        workspace.cumsum,
        True,
    )

    intermediate1 = workspace.intermediate13[: routed_rows * 2 * n].view(
        routed_rows, 2 * n
    )
    intermediate3 = workspace.intermediate13[: routed_rows * k].view(routed_rows, k)
    intermediate2 = workspace.intermediate2[:routed_rows]
    fp4_type = scalar_types.float4_e2m1f

    moe_wna16_marlin_gemm(
        hidden_states,
        intermediate1,
        prepared.w13,
        workspace.empty,
        prepared.w13_scale,
        workspace.empty,
        workspace.empty,
        workspace.empty,
        workspace.empty,
        workspace.locks,
        workspace.sorted_ids,
        workspace.expert_ids,
        workspace.num_tokens_post_pad,
        routing_weights,
        moe_block_size=workspace.block_size,
        top_k=topk,
        mul_topk_weights=False,
        is_ep=False,
        b_q_type=fp4_type,
        size_m=m,
        size_n=2 * n,
        size_k=k,
        use_atomic_add=False,
        use_fp32_reduce=True,
        c_tmp_or_none=workspace.c_tmp,
        empty_tensor_or_none=workspace.empty,
        initialize_output=True,
    )

    _swiglu_kernel[(triton.cdiv(routed_rows * n, 256),)](
        intermediate1,
        intermediate2,
        routed_rows * n,
        n,
        0.0 if swiglu_limit is None else swiglu_limit,
        HAS_LIMIT=swiglu_limit is not None,
        BLOCK=256,
    )

    moe_wna16_marlin_gemm(
        intermediate2,
        intermediate3,
        prepared.w2,
        workspace.empty,
        prepared.w2_scale,
        workspace.empty,
        workspace.empty,
        workspace.empty,
        workspace.empty,
        workspace.locks,
        workspace.sorted_ids,
        workspace.expert_ids,
        workspace.num_tokens_post_pad,
        routing_weights,
        moe_block_size=workspace.block_size,
        top_k=1,
        mul_topk_weights=True,
        is_ep=False,
        b_q_type=fp4_type,
        size_m=routed_rows,
        size_n=k,
        size_k=n,
        use_atomic_add=False,
        use_fp32_reduce=True,
        c_tmp_or_none=workspace.c_tmp,
        empty_tensor_or_none=workspace.empty,
        initialize_output=True,
    )

    output = workspace.output[:m]
    _topk_reduce_kernel[(m, triton.cdiv(k, 256))](
        intermediate3,
        output,
        m,
        k,
        routed_scaling_factor,
        TOPK=topk,
        BLOCK=256,
    )
    return output


def begin_v4_marlin_moe(
    *,
    hidden_states: torch.Tensor,
    prepared: V4MarlinPreparedWeights,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scaling_factor: float = 1.0,
    swiglu_limit: Optional[float] = None,
    w13_ready: Optional[torch.cuda.Event] = None,
    workspace_capacity: Optional[int] = None,
) -> V4MarlinSplitContext:
    """Run routing, w13 and SwiGLU, publishing the last w13 reader."""
    if hidden_states.dtype != torch.bfloat16:
        raise TypeError(f"V4 Marlin requires BF16 activations, got {hidden_states.dtype}")
    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()
    m, k = hidden_states.shape
    if m <= 0 or k != prepared.hidden_size:
        raise ValueError("invalid split-phase V4 Marlin activation shape")
    if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError("topk ids/weights must have the same rank-two shape")
    stream = torch.cuda.current_stream(hidden_states.device)
    if w13_ready is not None:
        stream.wait_event(w13_ready)
    topk = topk_ids.shape[1]
    workspace = _get_workspace(
        hidden_states,
        prepared,
        topk,
        capacity_m_hint=workspace_capacity,
    )
    n = prepared.intermediate_size
    routed_rows = m * topk
    ids = workspace.ids[:m]
    routing_weights = workspace.weights[:m]
    _sanitize_topk_kernel[(triton.cdiv(routed_rows, 256),)](
        topk_ids,
        topk_weights,
        ids,
        routing_weights,
        routed_rows,
        prepared.num_experts,
        BLOCK=256,
    )
    from sgl_kernel import moe_align_block_size
    from sgl_kernel.scalar_type import scalar_types

    moe_align_block_size(
        ids,
        prepared.num_experts + 1,
        workspace.block_size,
        workspace.sorted_ids,
        workspace.expert_ids,
        workspace.num_tokens_post_pad,
        workspace.cumsum,
        True,
    )
    intermediate1 = workspace.intermediate13[: routed_rows * 2 * n].view(
        routed_rows, 2 * n
    )
    intermediate2 = workspace.intermediate2[:routed_rows]
    moe_wna16_marlin_gemm(
        hidden_states,
        intermediate1,
        prepared.w13,
        workspace.empty,
        prepared.w13_scale,
        workspace.empty,
        workspace.empty,
        workspace.empty,
        workspace.empty,
        workspace.locks,
        workspace.sorted_ids,
        workspace.expert_ids,
        workspace.num_tokens_post_pad,
        routing_weights,
        moe_block_size=workspace.block_size,
        top_k=topk,
        mul_topk_weights=False,
        is_ep=False,
        b_q_type=scalar_types.float4_e2m1f,
        size_m=m,
        size_n=2 * n,
        size_k=k,
        use_atomic_add=False,
        use_fp32_reduce=True,
        c_tmp_or_none=workspace.c_tmp,
        empty_tensor_or_none=workspace.empty,
        initialize_output=True,
    )
    w13_consumed = torch.cuda.Event()
    w13_consumed.record(stream)
    _swiglu_kernel[(triton.cdiv(routed_rows * n, 256),)](
        intermediate1,
        intermediate2,
        routed_rows * n,
        n,
        0.0 if swiglu_limit is None else swiglu_limit,
        HAS_LIMIT=swiglu_limit is not None,
        BLOCK=256,
    )
    activation_ready = torch.cuda.Event()
    activation_ready.record(stream)
    return V4MarlinSplitContext(
        hidden_states=hidden_states,
        prepared=prepared,
        workspace=workspace,
        routing_weights=routing_weights,
        m=m,
        k=k,
        n=n,
        topk=topk,
        routed_rows=routed_rows,
        routed_scaling_factor=routed_scaling_factor,
        w13_consumed=w13_consumed,
        activation_ready=activation_ready,
    )


def finish_v4_marlin_moe(
    context: V4MarlinSplitContext,
    *,
    w2_ready: Optional[torch.cuda.Event] = None,
) -> tuple[torch.Tensor, torch.cuda.Event]:
    """Run w2 and top-k reduction, publishing the last w2 reader."""
    from sgl_kernel.scalar_type import scalar_types

    workspace = context.workspace
    stream = torch.cuda.current_stream(context.hidden_states.device)
    stream.wait_event(context.activation_ready)
    if w2_ready is not None:
        stream.wait_event(w2_ready)
    intermediate2 = workspace.intermediate2[: context.routed_rows]
    intermediate3 = workspace.intermediate13[
        : context.routed_rows * context.k
    ].view(context.routed_rows, context.k)
    moe_wna16_marlin_gemm(
        intermediate2,
        intermediate3,
        context.prepared.w2,
        workspace.empty,
        context.prepared.w2_scale,
        workspace.empty,
        workspace.empty,
        workspace.empty,
        workspace.empty,
        workspace.locks,
        workspace.sorted_ids,
        workspace.expert_ids,
        workspace.num_tokens_post_pad,
        context.routing_weights,
        moe_block_size=workspace.block_size,
        top_k=1,
        mul_topk_weights=True,
        is_ep=False,
        b_q_type=scalar_types.float4_e2m1f,
        size_m=context.routed_rows,
        size_n=context.k,
        size_k=context.n,
        use_atomic_add=False,
        use_fp32_reduce=True,
        c_tmp_or_none=workspace.c_tmp,
        empty_tensor_or_none=workspace.empty,
        initialize_output=True,
    )
    w2_consumed = torch.cuda.Event()
    w2_consumed.record(stream)
    output = workspace.output[: context.m]
    _topk_reduce_kernel[(context.m, triton.cdiv(context.k, 256))](
        intermediate3,
        output,
        context.m,
        context.k,
        context.routed_scaling_factor,
        TOPK=context.topk,
        BLOCK=256,
    )
    return output, w2_consumed


def warmup_v4_marlin_moe(
    *,
    prepared: V4MarlinPreparedWeights,
    num_tokens: int,
    topk: int,
    routed_scaling_factor: float = 1.0,
    swiglu_limit: Optional[float] = None,
    w13_ready: Optional[torch.cuda.Event] = None,
    w2_ready: Optional[torch.cuda.Event] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> V4MarlinWarmupResult:
    """Compile and launch the complete split Marlin path at model startup.

    Triton and CUDA driver initialization is lazy even after their Python/JIT
    modules have been loaded.  A real launch is therefore required to move
    compilation out of the first threshold-qualified request.  The warmup is
    deliberately shaped like the configured prefill chunk so the per-stream
    workspace remains resident and is visible to KV-cache profiling.
    """
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    if topk <= 0 or topk > prepared.num_experts:
        raise ValueError(
            f"topk must be in [1, {prepared.num_experts}], got {topk}"
        )

    device = prepared.w13.device
    target_stream = stream or torch.cuda.current_stream(device)
    # Explicitly disable a possible outer inference_mode while allocating the
    # persistent workspace.  Inference tensors cannot later be zeroed by the
    # normal request path (moe_wna16_marlin_gemm uses c.zero_()/c_tmp.zero_()).
    with (
        torch.inference_mode(False),
        torch.no_grad(),
        torch.cuda.stream(target_stream),
    ):
        hidden_states = torch.zeros(
            (num_tokens, prepared.hidden_size),
            dtype=torch.bfloat16,
            device=device,
        )
        # Route across all experts so the startup launch exercises the same
        # alignment and multi-expert Marlin dispatch as a real prefill.
        topk_ids = (
            torch.arange(num_tokens * topk, dtype=torch.int32, device=device)
            .remainder_(prepared.num_experts)
            .view(num_tokens, topk)
        )
        topk_weights = torch.full(
            (num_tokens, topk),
            1.0 / topk,
            dtype=torch.float32,
            device=device,
        )
        context = begin_v4_marlin_moe(
            hidden_states=hidden_states,
            prepared=prepared,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routed_scaling_factor=routed_scaling_factor,
            swiglu_limit=swiglu_limit,
            w13_ready=w13_ready,
            workspace_capacity=num_tokens,
        )
        output, w2_consumed = finish_v4_marlin_moe(
            context,
            w2_ready=w2_ready,
        )

    # Synchronizing here is intentional: startup must finish NVCC/driver JIT
    # and make the allocator footprint stable before KV-cache sizing begins.
    target_stream.synchronize()
    workspace_nbytes = sum(
        value.numel() * value.element_size()
        for value in vars(context.workspace).values()
        if isinstance(value, torch.Tensor)
    )
    result = V4MarlinWarmupResult(
        w13_consumed=context.w13_consumed,
        w2_consumed=w2_consumed,
        workspace_nbytes=workspace_nbytes,
    )
    del output, context, hidden_states, topk_ids, topk_weights
    # Release only the synthetic inputs.  _WORKSPACES owns one growable
    # per-stream capacity allocation, so it remains allocated, accepts every
    # runtime M up to num_tokens, and reduces the subsequent KV pool.
    torch.cuda.empty_cache()
    return result
