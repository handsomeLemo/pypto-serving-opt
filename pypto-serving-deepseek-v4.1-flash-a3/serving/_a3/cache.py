# Copyright (c) PyPTO Contributors.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Scheduler-visible cache plan derived from the model's native cache templates.

The old adapter derived block geometry from the retired ``prefill_prepare.checkpoint_cache``
byte-arena ABI. The in-tree model owns the cache geometry instead: ``host.prepare_prefill_inputs``
materializes the six native cache pools plus the FP32 compressor state pool, and the model
docstring states serving may supply its own paged metadata directly. This plan maps those
pools onto the scheduler's KVCacheGroupSpec contract:

* window (SWA) pool - token capacity 128, all 40 layers
* compressed C1A/C2A KV pool - token capacity 128 (C2A stores 2 tokens per row)
* indexer pool - token capacity 128
* C2A compressor state pool - per request slot, not per block

All pools are per-DP-rank partitions (num_partitions = scheduled DP ranks),
matching the model's rank-local cache ownership (generation.py binds one
cache pool per rank).
"""

from __future__ import annotations

from dataclasses import dataclass

from serving._support.config_types import KVCacheGroupSpec, KVCacheSpec

from .config import A3Config
from .source import KernelSource

_DTYPE_BYTES = {"torch.bfloat16": 2, "torch.float16": 2, "torch.float32": 4, "torch.int8": 1,
                "torch.uint8": 1, "torch.int64": 8, "torch.int32": 4}


@dataclass(frozen=True)
class CachePlan:
    groups: tuple[KVCacheGroupSpec, ...]
    physical_bases: dict[str, int]
    resident_bytes_per_rank: tuple[int, ...]
    layouts: tuple[dict, ...]

    @property
    def view_groups(self) -> dict[str, str]:
        return {name: group.name for group in self.groups for name in (group.name,)}

    @property
    def reserved_page(self) -> int:
        return max(group.num_blocks for group in self.groups if group.num_blocks) - 1

    @classmethod
    def from_native_templates(cls, source: KernelSource, templates, config: A3Config):
        """Derive scheduler block pools from the model's native cache tensors.

        ``templates`` is the host-side cache template produced by
        ``host.prepare_resident_inputs`` (cache_state from a capacity-0 call):
        the six payload/scale pools with their native page geometry, plus the
        per-request state pool. All ranks share the same geometry.
        """
        C = source.config
        M = C.FLASH
        if config.slots_per_dp > C.MAX_BATCH_PER_DP:
            raise ValueError(f"A3 model decode graph supports at most {C.MAX_BATCH_PER_DP} request slots per DP")
        if config.max_context > M.max_position_embeddings:
            raise ValueError("A3 context exceeds the model's position embeddings")
        block_rows = C.BLOCK_SIZE
        blocks_per_seq = (config.max_context + block_rows - 1) // block_rows
        # One extra reserved page per pool, mirroring the model's +1 template page.
        pool_blocks = config.slots_per_dp * blocks_per_seq + 1

        def pool_bytes(name, extra_dims):
            template = templates[name]
            per_page = _DTYPE_BYTES[str(template.dtype)] * (
                template.shape[0] * extra_dims if extra_dims else 1)
            return per_page

        # Token capacity semantics (graph addressing, utils.paged_slots):
        #   window pages store BLOCK_SIZE source tokens (ratio 1);
        #   compressed/index pages store 2*BLOCK_SIZE source tokens each
        #   (pos//2//BLOCK_SIZE addressing, ratio 2) — and BOTH pools share the
        #   c2a slot numbering (publish_index_cache writes via compressed_slots),
        #   so they must be ONE scheduler group with a joint page size.
        #   The state pool is per request slot: one page per request lifetime.
        window_sources = M.num_hidden_layers
        joint_layers = tuple(sorted(set(M.kv_source_layer_ids) | set(M.index_source_layer_ids)))
        window_blocks = (config.max_context + block_rows - 1) // block_rows
        compressed_blocks = (config.max_context + 2 * block_rows - 1) // (2 * block_rows)
        groups = [
            KVCacheGroupSpec(
                "a3_window_swa", tuple(range(window_sources)),
                KVCacheSpec(block_rows, _page_bytes(templates, "window_cache", scale="window_scales"), 1),
                window_blocks, num_blocks=pool_blocks, num_partitions=config.scheduled_dp,
                max_requests_per_partition=config.slots_per_dp),
            KVCacheGroupSpec(
                "a3_compressed_kv", joint_layers,
                KVCacheSpec(2 * block_rows,
                            _page_bytes(templates, "compressed_cache", scale="compressed_scales")
                            + _page_bytes(templates, "index_cache", scale="index_scales"), 2),
                compressed_blocks, num_blocks=pool_blocks, num_partitions=config.scheduled_dp,
                max_requests_per_partition=config.slots_per_dp),
        ]
        # C2A compressor state: FP32, per request slot. The scheduler's block
        # accounting is token-based (one block holds token_capacity source
        # tokens), while this pool physically stores one state page per request
        # slot. Expose it as a single-block group: block token capacity =
        # max_context so one request owns exactly one block for its whole
        # lifetime, matching the model's per-slot state pages.
        state_page = templates["state_cache"]
        groups.append(KVCacheGroupSpec(
            "a3_compressor_state", tuple(sorted(M.kv_source_layer_ids)),
            KVCacheSpec(config.max_context, _DTYPE_BYTES[str(state_page.dtype)]
                        * int(state_page.shape[-2] * state_page.shape[-1] * state_page.shape[0])),
            1, num_blocks=config.slots_per_dp, num_partitions=config.scheduled_dp,
            max_requests_per_partition=config.slots_per_dp))
        rank_bytes = sum(_pool_total(templates, name) for name in
                         ("window_cache", "window_scales", "compressed_cache", "compressed_scales",
                          "index_cache", "index_scales", "state_cache"))
        sizes = tuple(rank_bytes for _ in range(C.EP_SIZE if hasattr(C, "EP_SIZE") else 16))
        layouts = tuple(dict(model_owned=True, cache_layout=C.CACHE_LAYOUT_VERSION)
                        for _ in range(16))
        return cls(tuple(groups), {group.name: 0 for group in groups}, sizes, layouts)

    def native_pages(self, group, scheduler_pages):
        limits = {item.name: item.num_blocks for item in self.groups}
        if group not in limits or len(set(scheduler_pages)) != len(scheduler_pages):
            raise ValueError("Unknown cache group or duplicate request pages")
        if any(type(page) is not int or not 0 <= page < limits[group] for page in scheduler_pages):
            raise ValueError("Scheduler page outside its A3 partition pool")
        return tuple(self.physical_bases[group] + page for page in scheduler_pages)


def _page_bytes(templates, payload, *, scale=None):
    """Bytes of one physical page: payload plus its per-page scale plane."""
    cache = templates[payload]
    per_page = cache.numel() // max(1, cache.shape[1]) if cache.ndim >= 2 else cache.numel()
    total = per_page * _DTYPE_BYTES[str(cache.dtype)]
    if scale is not None:
        scales = templates[scale]
        per_scale = scales.numel() // max(1, scales.shape[1]) if scales.ndim >= 2 else scales.numel()
        total += per_scale * _DTYPE_BYTES[str(scales.dtype)]
    return total


def _pool_total(templates, name):
    value = templates[name]
    return value.numel() * _DTYPE_BYTES[str(value.dtype)]
