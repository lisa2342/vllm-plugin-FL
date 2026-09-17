# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon multimodal encoder attention compatibility patches."""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)


def _ensure_vit_flash_attn_func():
    """Install the ViT FlashAttention callable in the current Hygon worker."""
    import vllm.v1.attention.backends.fa_utils as fa_utils

    flash_attn_varlen_func = getattr(
        fa_utils,
        "flash_attn_varlen_func",
        None,
    )
    if flash_attn_varlen_func is not None:
        return flash_attn_varlen_func

    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        if flash_attn_varlen_func is None:
            raise ImportError("vLLM's bundled FlashAttention is unavailable")

        logger.info("Using vllm.vllm_flash_attn for Hygon ViT attention")
    except (ImportError, ModuleNotFoundError):
        from flash_attn import flash_attn_varlen_func

        logger.info("Using flash_attn for Hygon ViT attention")

    fa_utils.flash_attn_varlen_func = flash_attn_varlen_func
    return flash_attn_varlen_func


def patch_mm_encoder_attention() -> None:
    """Route Hygon OOT FlashAttention calls through the FA implementation."""
    import vllm.model_executor.layers.attention.mm_encoder_attention as mm_mod

    current_forward_native = mm_mod.MMEncoderAttention.forward_native
    if getattr(
        current_forward_native,
        "_vllm_fl_hygon_mm_encoder_patch",
        False,
    ):
        return

    original_forward_native = current_forward_native

    @functools.wraps(original_forward_native)
    def forward_native_hygon(
        self,
        query,
        key,
        value,
        cu_seqlens=None,
        max_seqlen=None,
        sequence_lengths=None,
    ):
        if self.is_flash_attn_backend:
            _ensure_vit_flash_attn_func()
            return self._forward_fa(
                query,
                key,
                value,
                cu_seqlens,
                max_seqlen,
            )

        return original_forward_native(
            self,
            query,
            key,
            value,
            cu_seqlens,
            max_seqlen,
            sequence_lengths,
        )

    forward_native_hygon._vllm_fl_hygon_mm_encoder_patch = True
    mm_mod.MMEncoderAttention.forward_native = forward_native_hygon
    logger.info(
        "Hygon MMEncoderAttention patched: "
        "forward_native routes FLASH_ATTN to _forward_fa"
    )


__all__ = ["patch_mm_encoder_attention"]
