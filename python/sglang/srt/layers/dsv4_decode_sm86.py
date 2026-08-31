from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_cuda


def use_dsv4_sm86_decode_kernels() -> bool:
    return is_cuda() and torch.cuda.get_device_capability() == (8, 6)


@triton.jit
def _combine_mhc_post_kernel(
    routed,
    shared,
    residual,
    post,
    comb,
    out,
    hidden,
    routed_scale,
    stride_token,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < hidden
    base = token * hidden + offsets
    layer = tl.load(shared + base, mask=mask, other=0.0).to(tl.float32)
    layer += routed_scale * tl.load(routed + base, mask=mask, other=0.0).to(
        tl.float32
    )

    residual_base = token * stride_token
    for output_head in tl.static_range(HC):
        value = tl.load(post + token * HC + output_head).to(tl.float32) * layer
        for input_head in tl.static_range(HC):
            coefficient = tl.load(
                comb + token * HC * HC + input_head * HC + output_head
            ).to(tl.float32)
            source = tl.load(
                residual + residual_base + input_head * hidden + offsets,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            value += coefficient * source
        tl.store(
            out + residual_base + output_head * hidden + offsets,
            value,
            mask=mask,
        )


def combine_routed_shared_mhc_post(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    *,
    routed_scale: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """Fuse the KT routed/shared join with the following DSV4 MHC post."""

    tokens, hidden = routed.shape
    hc = residual.shape[1]
    _combine_mhc_post_kernel[(tokens, triton.cdiv(hidden, 256))](
        routed,
        shared,
        residual,
        post,
        comb,
        out,
        hidden,
        routed_scale,
        residual.stride(0),
        HC=hc,
        BLOCK=256,
        num_warps=8,
    )
    return out


def warmup_combine_routed_shared_mhc_post(
    *, device: torch.device, hidden: int, hc: int = 4
) -> None:
    """Compile the real BS=1 Triton variant before the service becomes ready."""

    routed = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
    shared = torch.zeros_like(routed)
    residual = torch.zeros((1, hc, hidden), dtype=torch.bfloat16, device=device)
    post = torch.zeros((1, hc), dtype=torch.float32, device=device)
    comb = torch.zeros((1, hc, hc), dtype=torch.float32, device=device)
    out = torch.empty_like(residual)
    combine_routed_shared_mhc_post(
        routed,
        shared,
        residual,
        post,
        comb,
        routed_scale=1.5,
        out=out,
    )
