# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon-specific W4A16 runtime dispatch."""

from __future__ import annotations

import torch

from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
    triton_w4a16_gemm as vllm_triton_w4a16_gemm,
)
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_fl.quantization.wna16.linear import FLTritonWNA16LinearKernel


def _hygon_triton_w4a16_gemm_impl(
    a: torch.Tensor,
    b_q: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    group_size: int,
    zp_bias: int = 8,
) -> torch.Tensor:
    return vllm_triton_w4a16_gemm(
        a,
        b_q,
        scales,
        qzeros,
        group_size,
        zp_bias,
    )


def _hygon_triton_w4a16_gemm_fake(
    a: torch.Tensor,
    b_q: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    group_size: int,
    zp_bias: int = 8,
) -> torch.Tensor:
    del scales, qzeros, group_size, zp_bias
    return a.new_empty((a.shape[0], b_q.shape[1] * 8))


direct_register_custom_op(
    op_name="hygon_triton_w4a16_gemm",
    op_func=_hygon_triton_w4a16_gemm_impl,
    mutates_args=[],
    fake_impl=_hygon_triton_w4a16_gemm_fake,
)


def hygon_triton_w4a16_gemm(
    a: torch.Tensor,
    b_q: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    group_size: int,
    zp_bias: int = 8,
) -> torch.Tensor:
    return torch.ops.vllm.hygon_triton_w4a16_gemm(
        a,
        b_q,
        scales,
        qzeros,
        group_size,
        zp_bias,
    )


class HygonTritonWNA16LinearKernel(FLTritonWNA16LinearKernel):
    """Hygon W4A16 kernel with a runtime-visible GEMM boundary."""

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        config = self.config
        w_q, w_s, w_zp, _ = self._get_weight_params(layer)

        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        output_shape = x.shape[:-1] + (
            config.partition_weight_shape[1],
        )
        input_size = config.partition_weight_shape[0]
        group_size = (
            input_size if config.group_size == -1 else config.group_size
        )
        zp_bias = (
            config.weight_type.bias
            if config.weight_type.has_bias()
            else 0
        )

        output = hygon_triton_w4a16_gemm(
            x_2d,
            w_q,
            w_s,
            w_zp,
            group_size,
            zp_bias,
        )
        if bias is not None:
            output.add_(bias)

        return output.reshape(output_shape)


def register_hygon_triton_wna16_linear_kernel(registry: dict) -> bool:
    """Prefer the Hygon kernel in the OOT linear-kernel candidate list."""
    from vllm.platforms import PlatformEnum, current_platform

    if current_platform._enum != PlatformEnum.OOT:
        return False

    if getattr(current_platform, "vendor_name", "").lower() != "hygon":
        return False

    candidates = registry.setdefault(PlatformEnum.OOT, [])
    if HygonTritonWNA16LinearKernel not in candidates:
        candidates.insert(0, HygonTritonWNA16LinearKernel)

    return True


__all__ = [
    "HygonTritonWNA16LinearKernel",
    "hygon_triton_w4a16_gemm",
    "register_hygon_triton_wna16_linear_kernel",
]
