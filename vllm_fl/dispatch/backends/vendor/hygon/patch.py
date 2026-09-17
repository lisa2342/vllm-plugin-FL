# Copyright (c) 2026 BAAI. All rights reserved.

"""Install Hygon-specific vLLM compatibility hooks."""

from __future__ import annotations

from .patches.empty_moe import patch_empty_moe
from .patches.flaggems_attention import (
    patch_flaggems_attention_config,
    patch_flaggems_hybrid_attention,
)
from .patches.mm_encoder_attention import patch_mm_encoder_attention

_patches_applied = False


def apply_hygon_moe_patches() -> None:
    """Install the Hygon MoE compatibility hook before model construction."""
    from .hygon import HygonBackend

    if not HygonBackend().is_available():
        return

    patch_empty_moe()


def apply_hygon_patches() -> None:
    """Install Hygon-specific compatibility patches once."""
    global _patches_applied

    if _patches_applied:
        return

    from .hygon import HygonBackend

    if not HygonBackend().is_available():
        return

    patch_flaggems_attention_config()
    patch_flaggems_hybrid_attention()
    patch_mm_encoder_attention()
    patch_empty_moe()
    _patches_applied = True


def apply_hygon_model_construction_patches() -> None:
    """Install Hygon hooks required before model layer construction."""
    register_hygon_quant_kernels()
    patch_empty_moe()


def register_hygon_quant_kernels() -> None:
    """Prefer Hygon quant kernels in vLLM's OOT candidate registry."""
    from vllm.model_executor.kernels.linear import _POSSIBLE_KERNELS

    from .impl.wna16 import register_hygon_triton_wna16_linear_kernel

    register_hygon_triton_wna16_linear_kernel(_POSSIBLE_KERNELS)


__all__ = [
    "apply_hygon_model_construction_patches",
    "patch_flaggems_attention_config",
    "patch_flaggems_hybrid_attention",
    "patch_empty_moe",
    "apply_hygon_moe_patches",
    "apply_hygon_patches",
    "patch_mm_encoder_attention",
    "register_hygon_quant_kernels",
]
