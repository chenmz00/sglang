from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.jit_kernel.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_mxfp4_direct_marlin_module() -> Module:
    return load_jit(
        # v8 consumes one expert-major unified-W13 packed34 image and emits
        # Marlin weights plus swizzled E8M0 scales in a single CUDA kernel.
        "mxfp4_persistent_packed34_17_fused_scale_v8",
        cuda_files=["gemm/marlin/mxfp4_direct_registered.cuh"],
        cuda_wrappers=[
            (
                "repack_packed_fused_scale",
                "mxfp4_repack_packed_fused_scale",
            ),
        ],
    )


def load_mxfp4_direct_marlin_kernel() -> None:
    """Compile/load the persistent-pinned MXFP4 module during model startup."""
    _jit_mxfp4_direct_marlin_module()


def repack_packed_fused_scale(
    *,
    stage_first: torch.Tensor,
    stage_second: torch.Tensor,
    out_weight: torch.Tensor,
    out_scale: torch.Tensor,
    component: int,
    hidden_size: int,
    intermediate_size: int,
) -> None:
    """Ingest packed weights and scales into final Marlin storage."""
    _jit_mxfp4_direct_marlin_module().repack_packed_fused_scale(
        stage_first,
        stage_second,
        out_weight,
        out_scale.view(torch.uint8),
        component,
        hidden_size,
        intermediate_size,
    )
