# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon empty-vLLM MoE compatibility patches."""

from __future__ import annotations

import functools


def patch_empty_moe() -> None:
    """Route empty-vLLM MoE hooks through the shared FL dispatch layer."""
    import vllm.model_executor.layers.fused_moe.fused_moe as fused_moe_module

    if getattr(
        fused_moe_module,
        "_vllm_fl_hygon_empty_moe_patched",
        False,
    ):
        return

    from vllm_fl.dispatch import CachedOp
    from vllm_fl.ops.fused_moe.activation import (
        apply_moe_activation as apply_moe_activation_fl,
    )

    fused_moe_module.moe_align_block_size = CachedOp("moe_align_block_size")
    fused_moe_module.apply_moe_activation = apply_moe_activation_fl

    # Hygon has CUDA-shaped capabilities but cannot execute NVIDIA Marlin.
    # Force compressed-tensors WNA16 MoE onto the generic Triton path.
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe as ct_moe,
    )

    current_check = ct_moe.check_moe_marlin_supports_layer
    if not getattr(current_check, "_vllm_fl_hygon_patched", False):

        @functools.wraps(current_check)
        def check_moe_marlin_supports_layer_hygon(layer, group_size):
            from vllm.platforms import current_platform

            vendor = getattr(current_platform, "vendor_name", "").lower()
            if vendor == "hygon":
                return False
            return current_check(layer, group_size)

        check_moe_marlin_supports_layer_hygon._vllm_fl_hygon_patched = True
        ct_moe.check_moe_marlin_supports_layer = (
            check_moe_marlin_supports_layer_hygon
        )

    fused_moe_module._vllm_fl_hygon_empty_moe_patched = True


__all__ = ["patch_empty_moe"]
