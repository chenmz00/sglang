from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.jit_kernel.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_decode_sm86_module() -> Module:
    return load_jit(
        "dsv4_decode_sm86",
        cuda_files=["deepseek_v4/decode_sm86.cuh"],
        cuda_wrappers=[
            ("mhc_pre_m1", "DSV4MHCPreM1SM86::run"),
            ("hash_router_m1", "DSV4HashRouterM1SM86::run"),
            ("dequant_fp8_wo_a", "DSV4DequantFP8WoASM86::run"),
        ],
        extra_cuda_cflags=["-use_fast_math"],
    )


def compile_decode_sm86_jit() -> None:
    """Compile both shape-generic SM86 decode kernels during model init."""

    _jit_decode_sm86_module()


def mhc_pre_m1(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    partial: torch.Tensor,
    layer_input: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    *,
    rms_eps: float,
    mix_eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _jit_decode_sm86_module().mhc_pre_m1(
        residual,
        fn,
        hc_scale,
        hc_base,
        partial,
        layer_input,
        post,
        comb,
        rms_eps,
        mix_eps,
        sinkhorn_iters,
    )
    return layer_input, post, comb


def hash_router_m1(
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    tid2eid: torch.Tensor,
    input_id: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _jit_decode_sm86_module().hash_router_m1(
        hidden,
        gate_weight,
        tid2eid,
        input_id,
        topk_weights,
        topk_ids,
    )
    return topk_weights, topk_ids


def dequant_fp8_wo_a(
    weight: torch.Tensor, scale: torch.Tensor, output: torch.Tensor
) -> torch.Tensor:
    _jit_decode_sm86_module().dequant_fp8_wo_a(weight, scale, output)
    return output
