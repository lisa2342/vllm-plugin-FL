# Copyright (c) 2026 BAAI. All rights reserved.

"""Thin installers for Hygon-specific empty-vLLM compatibility hooks."""

from __future__ import annotations

import functools
import logging
import os

logger = logging.getLogger(__name__)


_patches_applied = False
_HYGON_FLAGGEMS_DECODE_BACKEND_ENV = "VLLM_FL_FLAGGEMS_DECODE_BACKEND"
_TRITON_MIN_LAUNCH_GRID_SIZE_2D = 128
_TRITON_NUM_PAR_SOFTMAX_SEGMENTS = 16


def patch_flaggems_attention_config() -> None:
    """Install the validated Hygon FlagGems varlen-attention config.

    FlagGems reads ``mha_block_16`` from its mutable runtime heuristic map
    immediately before launch. Updating that map here keeps the hardware
    workaround in the Hygon plugin instead of patching the FlagGems checkout.
    """
    try:
        import flag_gems
        from flag_gems import runtime
    except ImportError:
        logger.debug("FlagGems is unavailable; skipping Hygon attention config")
        return

    if getattr(flag_gems, "vendor_name", "").lower() != "hygon":
        return

    for name in (
        "mha_block_128",
        "mha_block_64",
        "mha_block_32",
        "mha_block_16",
    ):
        config = runtime.get_heuristic_config(name)
        if config is None:
            logger.warning("FlagGems has no %s heuristic config", name)
            continue

        # 保留原 BLOCK_M 和 warp 配置，只压低 KV tile 宽度。
        config["BLOCK_N"] = lambda _args: 32
        config["num_stages"] = lambda _args: 3

    logger.info(
        "Applied Hygon FlagGems varlen safety config: "
        "all mha_block_* BLOCK_N=32, num_stages=3"
    )


def _use_hygon_triton_decode() -> tuple[bool, str]:
    mode = os.environ.get(
        _HYGON_FLAGGEMS_DECODE_BACKEND_ENV,
        "auto",
    ).strip().lower()
    if mode not in {"auto", "triton", "flaggems"}:
        raise ValueError(
            f"Invalid {_HYGON_FLAGGEMS_DECODE_BACKEND_ENV}={mode!r}; "
            "expected auto, triton, or flaggems"
        )
    return mode in {"auto", "triton"}, mode


def patch_flaggems_hybrid_attention() -> None:
    """Use FlagGems for prefill and vLLM Triton for pure decode on Hygon.

    This vendor patch leaves the generic AttentionFL backend and its KV-cache
    layout untouched. It wraps the metadata builder to allocate the Triton
    split-KV workspace once, and wraps ``forward`` to replace only the compute
    kernel for uniform one-token decode batches. Mixed batches, final prefill
    chunks, cascade attention, DCP, and non-causal attention use the original
    FlagGems path.
    """
    try:
        import flag_gems
        import torch
        from vllm.config import CUDAGraphMode
        from vllm.utils.math_utils import next_power_of_2
        from vllm.v1.attention.backends.utils import split_decodes_and_prefills
        from vllm.v1.kv_cache_interface import KVQuantMode
        from vllm_fl.dispatch.backends.flaggems.impl.attention import (
            AttentionFLImpl,
            AttentionFLMetadataBuilder,
        )
    except ImportError:
        logger.debug(
            "FlagGems attention dependencies are unavailable; skipping the "
            "Hygon hybrid attention patch"
        )
        return

    if getattr(flag_gems, "vendor_name", "").lower() != "hygon":
        return
    if getattr(
        AttentionFLMetadataBuilder,
        "_fl_hygon_hybrid_attention_patched",
        False,
    ):
        return

    triton_decode_enabled, mode = _use_hygon_triton_decode()
    if not triton_decode_enabled:
        logger.info(
            "Hygon AttentionFL decode kernel policy: flaggems "
            "(%s=flaggems)",
            _HYGON_FLAGGEMS_DECODE_BACKEND_ENV,
        )
        return

    original_builder_init = AttentionFLMetadataBuilder.__init__
    original_build = AttentionFLMetadataBuilder.build
    original_forward = AttentionFLImpl.forward

    @functools.wraps(original_builder_init)
    def builder_init(self, kv_cache_spec, layer_names, vllm_config, device):
        original_builder_init(
            self,
            kv_cache_spec,
            layer_names,
            vllm_config,
            device,
        )
        self._fl_hygon_triton_decode_enabled = self.headdim >= 32
        self._fl_hygon_triton_seq_threshold_3d = None
        self._fl_hygon_triton_num_segments = None
        self._fl_hygon_triton_segm_output = None
        self._fl_hygon_triton_segm_max = None
        self._fl_hygon_triton_segm_expsum = None

        if not self._fl_hygon_triton_decode_enabled:
            logger.warning(
                "Triton decode requires head_size >= 32; keeping FlagGems "
                "decode for head_size=%s",
                self.headdim,
            )
            return

        seq_threshold = max(
            1,
            _TRITON_MIN_LAUNCH_GRID_SIZE_2D // self.num_heads_kv,
        )
        decode_cudagraph_enabled = self.compilation_config.cudagraph_mode in (
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.FULL,
        )
        if decode_cudagraph_enabled:
            capture_sizes = self.compilation_config.cudagraph_capture_sizes
            if not capture_sizes:
                raise ValueError(
                    "CUDA Graph decode is enabled but no capture sizes are configured"
                )
            seq_threshold = min(
                capture_sizes,
                key=lambda size: abs(size - seq_threshold),
            )

        num_segments = _TRITON_NUM_PAR_SOFTMAX_SEGMENTS
        workspace_shape = (seq_threshold, self.num_heads_q, num_segments)
        self._fl_hygon_triton_seq_threshold_3d = seq_threshold
        self._fl_hygon_triton_num_segments = num_segments
        self._fl_hygon_triton_segm_output = torch.empty(
            (*workspace_shape, next_power_of_2(self.headdim)),
            dtype=torch.float32,
            device=device,
        )
        self._fl_hygon_triton_segm_max = torch.empty(
            workspace_shape,
            dtype=torch.float32,
            device=device,
        )
        self._fl_hygon_triton_segm_expsum = torch.empty_like(
            self._fl_hygon_triton_segm_max
        )

    @functools.wraps(original_build)
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = original_build(
            self,
            common_prefix_len,
            common_attn_metadata,
            fast_build,
        )
        metadata._fl_hygon_use_triton_decode = False

        causal = common_attn_metadata.causal
        can_classify_decode = (
            self._fl_hygon_triton_decode_enabled
            and common_attn_metadata.max_query_len == 1
            and isinstance(causal, bool)
            and causal
            and not metadata.use_cascade
            and self.dcp_world_size == 1
            and common_attn_metadata.is_prefilling is not None
        )
        if not can_classify_decode:
            return metadata

        num_decodes, num_prefills, _, _ = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=1,
            require_uniform=True,
            treat_short_extends_as_decodes=False,
        )
        metadata._fl_hygon_use_triton_decode = (
            num_decodes > 0 and num_prefills == 0
        )
        if metadata._fl_hygon_use_triton_decode:
            metadata._fl_hygon_triton_seq_threshold_3d = (
                self._fl_hygon_triton_seq_threshold_3d
            )
            metadata._fl_hygon_triton_num_segments = (
                self._fl_hygon_triton_num_segments
            )
            metadata._fl_hygon_triton_segm_output = (
                self._fl_hygon_triton_segm_output
            )
            metadata._fl_hygon_triton_segm_max = self._fl_hygon_triton_segm_max
            metadata._fl_hygon_triton_segm_expsum = (
                self._fl_hygon_triton_segm_expsum
            )
        return metadata

    @functools.wraps(original_forward)
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=None,
        output_scale=None,
        output_block_scale=None,
    ):
        if not getattr(
            attn_metadata,
            "_fl_hygon_use_triton_decode",
            False,
        ):
            return original_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        if output is None:
            raise ValueError("Output tensor must be provided")
        if output_scale is not None or output_block_scale is not None:
            return original_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        from vllm.v1.attention.ops.triton_unified_attention import (
            unified_attention,
        )

        num_actual_tokens = attn_metadata.num_actual_tokens
        key_cache, value_cache = kv_cache.unbind(0)
        descale_shape = (
            attn_metadata.query_start_loc.shape[0] - 1,
            self.num_kv_heads,
        )
        unified_attention(
            q=query[:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=output[:num_actual_tokens],
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=attn_metadata.max_query_len,
            seqused_k=attn_metadata.seq_lens,
            max_seqlen_k=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            block_table=attn_metadata.block_table,
            softcap=self.logits_soft_cap,
            q_descale=None,
            k_descale=layer._k_scale.expand(descale_shape),
            v_descale=layer._v_scale.expand(descale_shape),
            seq_threshold_3D=(
                attn_metadata._fl_hygon_triton_seq_threshold_3d
            ),
            num_par_softmax_segments=(
                attn_metadata._fl_hygon_triton_num_segments
            ),
            softmax_segm_output=attn_metadata._fl_hygon_triton_segm_output,
            softmax_segm_max=attn_metadata._fl_hygon_triton_segm_max,
            softmax_segm_expsum=attn_metadata._fl_hygon_triton_segm_expsum,
            kv_quant_mode=KVQuantMode.NONE,
        )
        return output

    AttentionFLMetadataBuilder.__init__ = builder_init
    AttentionFLMetadataBuilder.build = build
    AttentionFLMetadataBuilder._fl_hygon_hybrid_attention_patched = True
    AttentionFLImpl.forward = forward
    AttentionFLImpl._fl_hygon_hybrid_attention_patched = True
    logger.info(
        "Installed Hygon hybrid AttentionFL: FlagGems prefill + Triton decode "
        "(%s=%s)",
        _HYGON_FLAGGEMS_DECODE_BACKEND_ENV,
        mode,
    )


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
            raise ImportError(
                "vLLM's bundled FlashAttention is unavailable"
            )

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

    fused_moe_module.moe_align_block_size = CachedOp(
        "moe_align_block_size"
    )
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
