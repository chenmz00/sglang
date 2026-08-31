from __future__ import annotations

from types import SimpleNamespace

import torch


_PREFILL_SCRATCH: dict[tuple[int, int, int, int, int], torch.Tensor] = {}


def _get_prefill_scratch(
    device: torch.device, groups: int, n: int, k: int
) -> torch.Tensor:
    index = 0 if device.index is None else device.index
    # Dequantization is asynchronous.  A single global scratch tensor lets a
    # second prefill stream overwrite the first stream's result before its
    # einsum consumes it.  Keep one fixed-size scratch per stream instead; the
    # storage is still shared by all layers on that stream and no full BF16
    # weight copy is retained.
    stream_id = torch.cuda.current_stream(device).cuda_stream
    key = (index, stream_id, groups, n, k)
    scratch = _PREFILL_SCRATCH.get(key)
    if scratch is None:
        scratch = torch.empty(
            (groups, n, k), dtype=torch.bfloat16, device=device
        )
        _PREFILL_SCRATCH[key] = scratch
    return scratch


def prepare_grouped_fp8_marlin_wo_a(layer: torch.nn.Module, groups: int) -> None:
    """Keep raw FP8 for prefill and add one grouped Marlin decode layout."""

    if getattr(layer, "_grouped_wo_a_ready", False):
        return
    raw_weight = layer.weight.data
    if layer.weight_scale_inv.dtype == torch.float8_e8m0fnu:
        # The normal SGLang loader already widens checkpoint E8M0 into the
        # FP32 BlockQuantScaleParameter.  Keep direct/test loaders equivalent;
        # Triton cannot receive an E8M0 pointer type on Ampere.
        layer.weight_scale_inv = torch.nn.Parameter(
            layer.weight_scale_inv.float(), requires_grad=False
        )
    raw_scale = layer.weight_scale_inv.data
    total_n, k = raw_weight.shape
    if total_n % groups:
        raise ValueError("wo_a output rows must be divisible by attention groups")
    n = total_n // groups
    if n % 128 or k % 128:
        raise ValueError("grouped wo_a requires N and K divisible by 128")
    if raw_weight.dtype != torch.float8_e4m3fn:
        raise TypeError(f"grouped wo_a requires FP8 weight, got {raw_weight.dtype}")

    from sglang.srt.layers.quantization.marlin_utils_fp8 import (
        prepare_fp8_layer_for_marlin,
    )
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    n_blocks = n // 128
    parts = []
    for group in range(groups):
        holder = SimpleNamespace(
            output_size_per_partition=n,
            input_size_per_partition=k,
            weight_block_size=(128, 128),
            orig_dtype=torch.bfloat16,
            weight=torch.nn.Parameter(
                raw_weight[group * n : (group + 1) * n].clone(),
                requires_grad=False,
            ),
            weight_scale_inv=torch.nn.Parameter(
                raw_scale[
                    group * n_blocks : (group + 1) * n_blocks
                ].clone(),
                requires_grad=False,
            ),
            bias=None,
        )
        prepare_fp8_layer_for_marlin(holder, size_k_first=False)
        parts.append(holder)

    layer.register_buffer(
        "_grouped_wo_a_weight",
        torch.stack([part.weight.data for part in parts]),
        persistent=False,
    )
    layer.register_buffer(
        "_grouped_wo_a_scale",
        torch.stack([part.weight_scale.data for part in parts]),
        persistent=False,
    )
    layer.register_buffer(
        "_grouped_wo_a_workspace",
        marlin_make_workspace(raw_weight.device, 4),
        persistent=False,
    )
    layer.register_buffer(
        "_grouped_wo_a_empty",
        torch.empty(0, dtype=torch.bfloat16, device=raw_weight.device),
        persistent=False,
    )
    layer._grouped_wo_a_groups = groups
    layer._grouped_wo_a_n = n
    layer._grouped_wo_a_k = k
    layer._grouped_wo_a_cache = {}
    layer._grouped_wo_a_ready = True

    # The generic loader runs after the model's post_load_weights.  This layer
    # now owns both layouts, so prevent Fp8LinearMethod from replacing raw FP8
    # with an ordinary dense Marlin layout.
    layer.quant_method = None
    _get_prefill_scratch(raw_weight.device, groups, n, k)
    _get_grouped_metadata(layer, 1)


def _get_grouped_metadata(layer: torch.nn.Module, tokens: int):
    cached = layer._grouped_wo_a_cache.get(tokens)
    if cached is not None:
        return cached

    groups = layer._grouped_wo_a_groups
    device = layer._grouped_wo_a_weight.device
    ids = torch.arange(groups, device=device, dtype=torch.int64).repeat(tokens)
    ids = ids.view(tokens * groups, 1)
    from sglang.srt.layers.moe.fused_moe_triton.moe_align_block_size import (
        moe_align_block_size,
    )

    sorted_ids, expert_ids, padded = moe_align_block_size(ids, 8, groups)
    cached = (
        sorted_ids,
        expert_ids,
        padded,
        torch.ones((tokens * groups, 1), dtype=torch.float32, device=device),
        torch.empty(
            (tokens * groups, layer._grouped_wo_a_n),
            dtype=torch.bfloat16,
            device=device,
        ),
    )
    layer._grouped_wo_a_cache[tokens] = cached
    return cached


def grouped_fp8_marlin_wo_a(
    layer: torch.nn.Module, activation: torch.Tensor
) -> torch.Tensor:
    """Run [T,G,K] x G*[N,K] as one fixed-expert Marlin launch."""

    tokens, groups, k = activation.shape
    if groups != layer._grouped_wo_a_groups or k != layer._grouped_wo_a_k:
        raise ValueError("grouped wo_a activation shape mismatch")
    sorted_ids, expert_ids, padded, topk_weights, output = _get_grouped_metadata(
        layer, tokens
    )

    from sglang.jit_kernel.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.srt.layers.quantization.utils import scalar_types

    result = moe_wna16_marlin_gemm(
        activation.reshape(tokens * groups, k),
        output,
        layer._grouped_wo_a_weight,
        None,
        layer._grouped_wo_a_scale,
        None,
        None,
        None,
        None,
        layer._grouped_wo_a_workspace,
        sorted_ids,
        expert_ids,
        padded,
        topk_weights,
        moe_block_size=8,
        top_k=1,
        mul_topk_weights=False,
        is_ep=False,
        b_q_type=scalar_types.float8_e4m3fn,
        size_m=tokens * groups,
        size_n=layer._grouped_wo_a_n,
        size_k=k,
        is_k_full=True,
        use_atomic_add=False,
        use_fp32_reduce=tokens != 1,
        is_zp_float=False,
        empty_tensor_or_none=layer._grouped_wo_a_empty,
    )
    return result.view(tokens, groups, layer._grouped_wo_a_n)


def dequant_grouped_fp8_wo_a_for_prefill(layer: torch.nn.Module) -> torch.Tensor:
    """Dequantize one layer into its CUDA-stream-local BF16 scratch."""

    groups = layer._grouped_wo_a_groups
    n = layer._grouped_wo_a_n
    k = layer._grouped_wo_a_k
    output = _get_prefill_scratch(layer.weight.device, groups, n, k)
    from sglang.jit_kernel.deepseek_v4_decode_sm86 import dequant_fp8_wo_a

    return dequant_fp8_wo_a(layer.weight, layer.weight_scale_inv, output)


def warmup_grouped_fp8_marlin_wo_a(layer: torch.nn.Module) -> None:
    """Compile dequant and grouped Marlin kernels on their real layouts."""

    from sglang.jit_kernel.moe_wna16_marlin import _jit_moe_wna16_marlin_module

    _jit_moe_wna16_marlin_module(torch.bfloat16)
    dequant_grouped_fp8_wo_a_for_prefill(layer)
    activation = torch.zeros(
        (1, layer._grouped_wo_a_groups, layer._grouped_wo_a_k),
        dtype=torch.bfloat16,
        device=layer.weight.device,
    )
    grouped_fp8_marlin_wo_a(layer, activation)
