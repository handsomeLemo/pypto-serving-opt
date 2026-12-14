# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bindings to the in-tree model's resident generation entry points.

The retired adapter bound the old lib's ``prefill_fwd.compile_prefill`` /
``prefill_fwd.prefill_fwd``. The model's own lifecycle is
``driver.compile_generation_graphs`` + ``generation.open_resident_graphs``;
``serving.runtime.open_session`` already exercises that exact path, and this
adapter now delegates to the same entries so both serving entries share one
model contract.
"""

from __future__ import annotations

from .source import KernelSource


class A3Bindings:
    """Model-native graph compile and resident-session entries."""

    def __init__(self, source: KernelSource):
        self.source = source

    def compile_generation_graphs(self, graph_dir, *, devices, context, prefill_capacity,
                                  prefill_slab_rows, decode_capacity, request_slots, checkpoint=None):
        driver = self.source.module("driver")
        return driver.compile_generation_graphs(
            graph_dir / "prefill", graph_dir / "decode", devices=devices, context=context,
            prefill_capacity=prefill_capacity, prefill_slab_rows=prefill_slab_rows,
            decode_capacity=decode_capacity, request_slots=request_slots, checkpoint=checkpoint)

    def load_manifest(self, directory, *, mode, capacity=None, request_slots=1):
        return self.source.module("driver").load_manifest(
            directory, mode=mode, capacity=capacity, request_slots=request_slots)

    def open_resident_graphs(self, options, devices, weights, engram, memory, report, *,
                             prefill_slab_rows, request_slots=1, selected_layers=None):
        generation = self.source.module("generation")
        return generation.open_resident_graphs(
            options, devices, weights, engram, memory, report,
            prefill_slab_rows=prefill_slab_rows, request_slots=request_slots,
            selected_layers=selected_layers)

    def require_generation(self):
        self.source.require_generation()