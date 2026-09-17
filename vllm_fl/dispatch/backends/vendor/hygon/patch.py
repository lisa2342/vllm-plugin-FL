# Copyright (c) 2026 BAAI. All rights reserved.

"""Thin installers for Hygon-specific empty-vLLM compatibility hooks."""

from __future__ import annotations

import functools
import logging
import os
from dataclasses import replace

logger = logging.getLogger(__name__)


_patches_applied = False
_HYGON_FLAGGEMS_DECODE_BACKEND_ENV = "VLLM_FL_FLAGGEMS_DECODE_BACKEND"
_HYGON_FLAGGEMS_MIXED_ATTENTION_ENV = "VLLM_FL_FLAGGEMS_MIXED_ATTENTION"
_HYGON_FLAGGEMS_ROUTE_DIAGNOSTICS_ENV = "VLLM_FL_FLAGGEMS_ROUTE_DIAGNOSTICS"
_HYGON_FLAGGEMS_NATIVE_PAGE_STRIDE_ENV = "VLLM_FL_FLAGGEMS_NATIVE_PAGE_STRIDE"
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


def _use_hygon_mixed_attention() -> bool:
    value = os.environ.get(_HYGON_FLAGGEMS_MIXED_ATTENTION_ENV, "0")
    value = value.strip().lower()
    if value in {"0", "false", "off", "no"}:
        return False
    if value in {"1", "true", "on", "yes"}:
        return True
    raise ValueError(
        f"Invalid {_HYGON_FLAGGEMS_MIXED_ATTENTION_ENV}={value!r}; "
        "expected 0/1"
    )


def _use_hygon_native_page_stride() -> bool:
    value = os.environ.get(_HYGON_FLAGGEMS_NATIVE_PAGE_STRIDE_ENV, "0")
    value = value.strip().lower()
    if value in {"0", "false", "off", "no"}:
        return False
    if value in {"1", "true", "on", "yes"}:
        return True
    raise ValueError(
        f"Invalid {_HYGON_FLAGGEMS_NATIVE_PAGE_STRIDE_ENV}={value!r}; "
        "expected 0/1"
    )


def _hygon_route_diagnostics_enabled() -> bool:
    return os.environ.get(_HYGON_FLAGGEMS_ROUTE_DIAGNOSTICS_ENV, "0").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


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
            AttentionFLBackend,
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

    # AttentionFLImpl.do_kv_cache_update() follows vLLM 0.24's split cache
    # update contract.  The AttentionBackend base class defaults this flag to
    # True, which makes Attention.forward() skip unified_kv_cache_update().
    # Keep this Hygon-side compatibility fix vendor-local: without it both
    # FlagGems prefill and Triton decode read uninitialized cache pages.
    AttentionFLBackend.forward_includes_kv_cache_update = False
    logger.info(
        "Enabled vLLM unified KV-cache updates for Hygon AttentionFL"
    )

    if getattr(
        AttentionFLMetadataBuilder,
        "_fl_hygon_hybrid_attention_patched",
        False,
    ):
        return

    triton_decode_enabled, mode = _use_hygon_triton_decode()
    mixed_enabled = _use_hygon_mixed_attention()
    native_page_stride = _use_hygon_native_page_stride()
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
    kv_layout_diagnostics_logged = False
    block_stride_adjustment_logged = False

    if native_page_stride:
        logger.info(
            "Hygon FlagGems native page-stride addressing enabled "
            "(%s=1); using the unmodified block table",
            _HYGON_FLAGGEMS_NATIVE_PAGE_STRIDE_ENV,
        )

    def flaggems_block_table(kv_cache, attn_metadata):
        """Adjust a private page table for Hygon's flattened KV loader."""
        nonlocal block_stride_adjustment_logged

        if attn_metadata is None:
            return None
        block_table = attn_metadata.block_table
        if block_table is None or block_table.numel() == 0:
            return block_table
        if native_page_stride:
            return block_table

        key_cache, _ = kv_cache.unbind(0)
        flat_block_stride = key_cache.shape[1] * key_cache.stride(1)
        physical_block_stride = key_cache.stride(0)
        if physical_block_stride % flat_block_stride:
            raise ValueError(
                "Hygon FlagGems KV block stride is not an integer multiple "
                f"of the flat stride: physical={physical_block_stride}, "
                f"flat={flat_block_stride}"
            )

        stride_factor = physical_block_stride // flat_block_stride
        if stride_factor == 1:
            return block_table

        cached_factor = getattr(
            attn_metadata,
            "_fl_hygon_flaggems_block_stride_factor",
            None,
        )
        cached_table = getattr(
            attn_metadata,
            "_fl_hygon_flaggems_block_table",
            None,
        )
        if cached_factor != stride_factor or cached_table is None:
            cached_table = block_table * stride_factor
            attn_metadata._fl_hygon_flaggems_block_stride_factor = stride_factor
            attn_metadata._fl_hygon_flaggems_block_table = cached_table

        if not block_stride_adjustment_logged:
            logger.info(
                "Hygon FlagGems page-table adjustment: physical_stride=%d "
                "flat_stride=%d factor=%d",
                physical_block_stride,
                flat_block_stride,
                stride_factor,
            )
            block_stride_adjustment_logged = True
        return cached_table

    def flaggems_metadata(kv_cache, attn_metadata):
        if attn_metadata is None:
            return None
        block_table = flaggems_block_table(kv_cache, attn_metadata)
        if block_table is attn_metadata.block_table:
            return attn_metadata

        cached_metadata = getattr(
            attn_metadata,
            "_fl_hygon_flaggems_metadata",
            None,
        )
        if (
            cached_metadata is None
            or cached_metadata.block_table is not block_table
        ):
            cached_metadata = replace(attn_metadata, block_table=block_table)
            attn_metadata._fl_hygon_flaggems_metadata = cached_metadata
        return cached_metadata

    def make_prefill_triton_reference(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
    ):
        """Capture inputs and run Triton before FlagGems can mutate state."""
        if (
            not _hygon_route_diagnostics_enabled()
            or output is None
            or attn_metadata is None
            or attn_metadata.num_actual_tokens > 128
            or attn_metadata.max_query_len <= 1
            or attn_metadata.use_cascade
            or self.dcp_world_size != 1
            or not isinstance(attn_metadata.causal, bool)
            or not attn_metadata.causal
        ):
            return None

        from vllm.v1.attention.ops.triton_unified_attention import (
            unified_attention,
        )

        import numpy as np

        num_actual_tokens = attn_metadata.num_actual_tokens
        query_host = query[:num_actual_tokens].detach().float().cpu().numpy()
        key_host = key[:num_actual_tokens].detach().float().cpu().numpy()
        value_host = value[:num_actual_tokens].detach().float().cpu().numpy()
        input_finite = (
            bool(np.isfinite(query_host).all()),
            bool(np.isfinite(key_host).all()),
            bool(np.isfinite(value_host).all()),
        )
        input_max_abs = (
            float(np.abs(query_host).max()),
            float(np.abs(key_host).max()),
            float(np.abs(value_host).max()),
        )
        key_cache, value_cache = kv_cache.unbind(0)

        cache_stats = None
        num_reqs = attn_metadata.query_start_loc.shape[0] - 1
        if num_reqs == 1:
            seq_len = int(attn_metadata.seq_lens[0].item())
            block_size = key_cache.shape[1]
            num_blocks = (seq_len + block_size - 1) // block_size
            block_ids = attn_metadata.block_table[0, :num_blocks].tolist()
            cached_key_host = np.concatenate(
                [
                    key_cache[block_id].detach().float().cpu().numpy()
                    for block_id in block_ids
                ],
                axis=0,
            )[:seq_len]
            cached_value_host = np.concatenate(
                [
                    value_cache[block_id].detach().float().cpu().numpy()
                    for block_id in block_ids
                ],
                axis=0,
            )[:seq_len]
            key_denominator = max(float(np.linalg.norm(key_host)), 1e-12)
            value_denominator = max(float(np.linalg.norm(value_host)), 1e-12)
            cache_stats = {
                "key_finite": bool(np.isfinite(cached_key_host).all()),
                "value_finite": bool(np.isfinite(cached_value_host).all()),
                "key_relative_l2": float(
                    np.linalg.norm(cached_key_host - key_host) / key_denominator
                ),
                "value_relative_l2": float(
                    np.linalg.norm(cached_value_host - value_host)
                    / value_denominator
                ),
            }

        triton_output = torch.empty_like(output[:num_actual_tokens])
        descale_shape = (
            attn_metadata.query_start_loc.shape[0] - 1,
            self.num_kv_heads,
        )
        unified_attention(
            q=query[:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=triton_output,
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=attn_metadata.max_query_len,
            seqused_k=attn_metadata.seq_lens,
            max_seqlen_k=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            block_table=attn_metadata.block_table,
            softcap=self.logits_soft_cap,
            q_descale=None,
            k_descale=layer._k_scale.expand(descale_shape),
            v_descale=layer._v_scale.expand(descale_shape),
            kv_quant_mode=KVQuantMode.NONE,
        )
        return triton_output, input_finite, input_max_abs, cache_stats

    def diagnose_prefill_against_triton(
        self,
        layer,
        kv_cache,
        attn_metadata,
        output,
        reference,
    ) -> None:
        """Compare FlagGems with a Triton result captured before its launch."""
        if reference is None:
            return

        triton_output, input_finite, input_max_abs, cache_stats = reference
        num_actual_tokens = attn_metadata.num_actual_tokens

        # FlagGems replaces torch.isfinite globally on Hygon, and its current
        # pointwise implementation cannot compile this diagnostic operation.
        # Copy these small (<=128-token) diagnostic tensors to the host and
        # perform statistics with NumPy so diagnostics cannot kill the engine.
        import numpy as np

        fg_output_host = output[:num_actual_tokens].detach().float().cpu().numpy()
        triton_output_host = triton_output.detach().float().cpu().numpy()
        fg_finite = bool(np.isfinite(fg_output_host).all())
        triton_finite = bool(np.isfinite(triton_output_host).all())
        delta = np.nan_to_num(fg_output_host - triton_output_host)
        denominator = max(float(np.linalg.norm(triton_output_host)), 1e-12)
        relative_l2 = float(np.linalg.norm(delta) / denominator)
        max_abs = float(np.abs(delta).max())

        if not getattr(attn_metadata, "_fl_hygon_prefill_metadata_logged", False):
            raw_table = attn_metadata.block_table
            raw_slots = attn_metadata.slot_mapping[:num_actual_tokens]
            logger.info(
                "Hygon prefill metadata: requests=%d actual_tokens=%d "
                "max_query_len=%d max_seq_len=%d block_table_shape=%s "
                "block_table_first=%s slot_first=%s slot_last=%s",
                attn_metadata.query_start_loc.shape[0] - 1,
                num_actual_tokens,
                attn_metadata.max_query_len,
                attn_metadata.max_seq_len,
                tuple(raw_table.shape),
                raw_table[0, : min(8, raw_table.shape[1])].tolist(),
                raw_slots[: min(8, raw_slots.numel())].tolist(),
                raw_slots[-min(8, raw_slots.numel()) :].tolist(),
            )
            attn_metadata._fl_hygon_prefill_metadata_logged = True

        log = logger.warning if (not fg_finite or relative_l2 > 0.02) else logger.info
        log(
            "Hygon short-prefill compare: layer=%s q_finite=%s "
            "k_finite=%s v_finite=%s fg_finite=%s triton_finite=%s "
            "max_abs=%.6g relative_l2=%.6g",
            getattr(layer, "layer_name", "unknown"),
            input_finite[0],
            input_finite[1],
            input_finite[2],
            fg_finite,
            triton_finite,
            max_abs,
            relative_l2,
        )
        if cache_stats is not None:
            log(
                "Hygon short-prefill inputs: layer=%s q_max=%.6g "
                "k_max=%.6g v_max=%.6g cache_k_finite=%s "
                "cache_v_finite=%s cache_k_relative_l2=%.6g "
                "cache_v_relative_l2=%.6g",
                getattr(layer, "layer_name", "unknown"),
                input_max_abs[0],
                input_max_abs[1],
                input_max_abs[2],
                cache_stats["key_finite"],
                cache_stats["value_finite"],
                cache_stats["key_relative_l2"],
                cache_stats["value_relative_l2"],
            )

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
        self._fl_hygon_mixed_enabled = False
        self._fl_hygon_route_log_count = 0
        self._fl_hygon_last_logged_route = None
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
        if mixed_enabled and decode_cudagraph_enabled:
            logger.warning(
                "Hygon mixed attention is eager-only; keeping FlagGems "
                "fallback while CUDA Graph mode is enabled"
            )
        self._fl_hygon_mixed_enabled = mixed_enabled and not decode_cudagraph_enabled
        if self._fl_hygon_mixed_enabled:
            # ModelRunner will reorder the batch as [decode requests,
            # prefill requests], which lets the vendor patch slice the
            # contiguous Q/KV metadata without changing cache layout.
            self.reorder_batch_threshold = 1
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
        metadata._fl_hygon_use_mixed_attention = False
        metadata._fl_hygon_num_decode_reqs = 0
        metadata._fl_hygon_num_decode_tokens = 0
        # The scheduler reuses and updates the source block-table storage
        # between model-execution steps.  The Hygon FlagGems workaround keeps
        # a scaled private table so it can be shared by all attention layers
        # in one step, but that private tensor must never survive into the
        # next step/request.
        metadata._fl_hygon_flaggems_block_stride_factor = None
        metadata._fl_hygon_flaggems_block_table = None
        metadata._fl_hygon_flaggems_metadata = None
        mixed_mode = getattr(self, "_fl_hygon_mixed_enabled", False)

        causal = common_attn_metadata.causal
        can_classify_decode = (
            self._fl_hygon_triton_decode_enabled
            and (
                mixed_mode
                or common_attn_metadata.max_query_len == 1
            )
            and isinstance(causal, bool)
            and causal
            and not metadata.use_cascade
            and self.dcp_world_size == 1
            and common_attn_metadata.is_prefilling is not None
        )
        if not can_classify_decode:
            return metadata

        (
            num_decodes,
            num_prefills,
            num_decode_tokens,
            _num_prefill_tokens,
        ) = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=1,
            require_uniform=not mixed_mode,
            treat_short_extends_as_decodes=False,
        )
        # Only one-token decode requests are eligible for Triton.  A short
        # extend/final-prefill remains on the FlagGems path.
        decode_tokens_are_uniform = num_decode_tokens == num_decodes
        metadata._fl_hygon_use_triton_decode = (
            num_decodes > 0
            and num_prefills == 0
            and decode_tokens_are_uniform
        )
        metadata._fl_hygon_use_mixed_attention = (
            mixed_mode
            and num_decodes > 0
            and num_prefills > 0
            and decode_tokens_are_uniform
            and metadata.scheduler_metadata is None
        )
        metadata._fl_hygon_num_decode_reqs = num_decodes
        metadata._fl_hygon_num_decode_tokens = num_decode_tokens
        if _hygon_route_diagnostics_enabled():
            route = (
                "mixed(triton_decode+flaggems_prefill)"
                if metadata._fl_hygon_use_mixed_attention
                else "triton_decode"
                if metadata._fl_hygon_use_triton_decode
                else "flaggems"
            )
            count = self._fl_hygon_route_log_count
            last_route = self._fl_hygon_last_logged_route
            if route != last_route or count < 8 or count % 100 == 0:
                logger.info(
                    "Hygon attention route #%d: decodes=%d prefills=%d "
                    "decode_tokens=%d actual_tokens=%d selected=%s mixed=%s",
                    count,
                    num_decodes,
                    num_prefills,
                    num_decode_tokens,
                    common_attn_metadata.num_actual_tokens,
                    route,
                    mixed_mode,
                )
                self._fl_hygon_last_logged_route = route
            self._fl_hygon_route_log_count = count + 1
        if (
            metadata._fl_hygon_use_triton_decode
            or metadata._fl_hygon_use_mixed_attention
        ):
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
        nonlocal kv_layout_diagnostics_logged
        if (
            _hygon_route_diagnostics_enabled()
            and not kv_layout_diagnostics_logged
            and attn_metadata is not None
        ):
            key_cache, value_cache = kv_cache.unbind(0)
            logger.info(
                "Hygon attention tensors: query_shape=%s query_stride=%s "
                "key_cache_shape=%s key_cache_stride=%s "
                "value_cache_stride=%s output_shape=%s output_stride=%s",
                tuple(query.shape),
                tuple(query.stride()),
                tuple(key_cache.shape),
                tuple(key_cache.stride()),
                tuple(value_cache.stride()),
                tuple(output.shape) if output is not None else None,
                tuple(output.stride()) if output is not None else None,
            )
            kv_layout_diagnostics_logged = True

        if getattr(attn_metadata, "_fl_hygon_use_mixed_attention", False):
            return forward_mixed(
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

        if not getattr(
            attn_metadata,
            "_fl_hygon_use_triton_decode",
            False,
        ):
            fg_metadata = flaggems_metadata(kv_cache, attn_metadata)
            triton_reference = None
            if output_scale is None and output_block_scale is None:
                triton_reference = make_prefill_triton_reference(
                    self,
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    attn_metadata,
                    output,
                )
            result = original_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                fg_metadata,
                output,
                output_scale,
                output_block_scale,
            )
            if output_scale is None and output_block_scale is None:
                diagnose_prefill_against_triton(
                    self,
                    layer,
                    kv_cache,
                    attn_metadata,
                    output,
                    triton_reference,
                )
            return result

        if output is None:
            raise ValueError("Output tensor must be provided")
        if output_scale is not None or output_block_scale is not None:
            fg_metadata = flaggems_metadata(kv_cache, attn_metadata)
            return original_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                fg_metadata,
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

    def forward_mixed(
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
    ):
        """Run Triton on decode rows and FlagGems on prefill rows.

        This path is intentionally eager-only for the first implementation.
        It relies on ModelRunner's reorder contract and uses dataclass metadata
        views, so Q/KV cache/block-table layouts remain unchanged.
        """
        if (
            output is None
            or output_scale is not None
            or output_block_scale is not None
        ):
            fg_metadata = flaggems_metadata(kv_cache, attn_metadata)
            return original_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                fg_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        num_decode_reqs = attn_metadata._fl_hygon_num_decode_reqs
        num_decode_tokens = attn_metadata._fl_hygon_num_decode_tokens
        num_actual_tokens = attn_metadata.num_actual_tokens
        if (
            num_decode_reqs <= 0
            or num_decode_tokens != num_decode_reqs
            or num_decode_tokens >= num_actual_tokens
        ):
            fg_metadata = flaggems_metadata(kv_cache, attn_metadata)
            return original_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                fg_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        from vllm.v1.attention.ops.triton_unified_attention import (
            unified_attention,
        )
        from vllm.v1.kv_cache_interface import KVQuantMode

        key_cache, value_cache = kv_cache.unbind(0)
        decode_query_start = attn_metadata.query_start_loc[: num_decode_reqs + 1]
        decode_seq_lens = attn_metadata.seq_lens[:num_decode_reqs]
        decode_block_table = attn_metadata.block_table[:num_decode_reqs]
        if (
            attn_metadata._fl_hygon_triton_seq_threshold_3d is not None
            and num_decode_reqs
            > attn_metadata._fl_hygon_triton_seq_threshold_3d
        ):
            fg_metadata = flaggems_metadata(kv_cache, attn_metadata)
            return original_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                fg_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        descale_shape = (num_decode_reqs, self.num_kv_heads)
        unified_attention(
            q=query[:num_decode_tokens],
            k=key_cache,
            v=value_cache,
            out=output[:num_decode_tokens],
            cu_seqlens_q=decode_query_start,
            max_seqlen_q=1,
            seqused_k=decode_seq_lens,
            max_seqlen_k=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            block_table=decode_block_table,
            softcap=self.logits_soft_cap,
            q_descale=None,
            k_descale=layer._k_scale.expand(descale_shape),
            v_descale=layer._v_scale.expand(descale_shape),
            seq_threshold_3D=attn_metadata._fl_hygon_triton_seq_threshold_3d,
            num_par_softmax_segments=attn_metadata._fl_hygon_triton_num_segments,
            softmax_segm_output=attn_metadata._fl_hygon_triton_segm_output,
            softmax_segm_max=attn_metadata._fl_hygon_triton_segm_max,
            softmax_segm_expsum=attn_metadata._fl_hygon_triton_segm_expsum,
            kv_quant_mode=KVQuantMode.NONE,
        )

        prefill_start = num_decode_tokens
        prefill_query_start = (
            attn_metadata.query_start_loc[num_decode_reqs:]
            - prefill_start
        )
        fg_block_table = flaggems_block_table(kv_cache, attn_metadata)
        prefill_metadata = replace(
            attn_metadata,
            num_actual_tokens=num_actual_tokens - prefill_start,
            query_start_loc=prefill_query_start,
            seq_lens=attn_metadata.seq_lens[num_decode_reqs:],
            block_table=fg_block_table[num_decode_reqs:],
            slot_mapping=attn_metadata.slot_mapping[prefill_start:],
            max_query_len=attn_metadata.max_query_len,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
            dcp_context_kv_lens=None,
            max_dcp_context_kv_len=0,
            scheduler_metadata=None,
            prefix_scheduler_metadata=None,
        )
        return original_forward(
            self,
            layer,
            query[prefill_start:],
            key[prefill_start:],
            value[prefill_start:],
            kv_cache,
            prefill_metadata,
            output[prefill_start:],
            output_scale,
            output_block_scale,
        )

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
