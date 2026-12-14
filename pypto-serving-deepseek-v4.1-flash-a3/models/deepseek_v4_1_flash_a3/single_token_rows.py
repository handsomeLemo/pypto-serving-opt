# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-token CPU staging for the A3 device-position Decode graph."""
import numpy as np
import torch

from .config import FLASH
from .engram import _LongHistory
from .replay import DeviceStepInputs


class SingleTokenRows:
    """Keep immutable hash metadata and append compressed IDs to the request's CPU history."""

    def __init__(self, engram):
        self.engram = engram
        self.token_map = engram.token_map.numpy()
        self.multipliers = engram.multipliers.numpy()
        self.primes = engram.primes.numpy().reshape(len(FLASH.engram_layer_ids), FLASH.engram_max_ngram_size - 1, -1)
        self.offsets = engram.offsets.numpy().reshape(self.primes.shape)
        self.names = [f"layers.{layer}.engram.embed." for layer in FLASH.engram_layer_ids]

    def lookup(self, token, position, owner):
        if not 0 <= token < len(self.token_map):
            raise ValueError("Invalid Engram token")
        entry = self.engram.history.get(owner)
        if isinstance(entry, _LongHistory):
            storage, length = entry
        else:
            storage = entry
            length = 0 if storage is None else storage.numel()
        if not 0 <= position <= length:
            raise ValueError("Missing Engram history for single-token Decode")
        end = position + 1
        if not isinstance(entry, _LongHistory) or end > storage.numel():
            grown = torch.empty(1 << (end - 1).bit_length(), dtype=torch.int64)
            if position:
                grown[:position].copy_(storage[:position])
            storage = grown
        history = storage.numpy()
        count = min(position, FLASH.engram_max_ngram_size - 1)
        recent = np.full(FLASH.engram_max_ngram_size, self.engram.pad_id, dtype=np.int64)
        recent[0] = self.token_map[token]
        recent[1:1 + count] = history[position - count:position][::-1]
        products = self.multipliers * recent
        rolling = np.bitwise_xor.accumulate(products, axis=-1)[:, 1:]
        ids = torch.from_numpy((rolling[:, :, None] % self.primes + self.offsets).reshape(len(self.names), -1))
        output = []
        for name, indices in zip(self.names, ids):
            codes = self.engram.checkpoint.tensor_rows(name + "weight", indices)
            scales = self.engram.checkpoint.tensor_rows(name + "scale", indices)
            if codes.dtype != torch.int8 or codes.shape[-1] != FLASH.engram_head_dim:
                raise ValueError("Unsupported Engram weight layout")
            if scales.dtype != torch.float32 or scales.shape[-1] != FLASH.engram_head_dim // 32:
                raise ValueError("Unsupported Engram scale layout")
            output.append((codes.unflatten(-1, (-1, 32)) * scales.unsqueeze(-1)).bfloat16().reshape(-1))
        history[position] = recent[0]
        self.engram.history[owner] = _LongHistory(storage, end)
        return torch.stack(output)


class SingleTokenDecodeInputs(DeviceStepInputs):
    """Stage the identical live prefix once and upload it to each active TP rank."""

    def stage_token(self, weights, engram, token, position, owner, *, seed_position=False):
        if seed_position:
            super().stage_token(weights, engram, token, position, owner, seed_position=True)
            return
        if getattr(self, "_rows", None) is None or self._rows.engram is not engram:
            self._rows = SingleTokenRows(engram)
        ids = torch.tensor([token], dtype=torch.int64)
        embedding = weights.lookup_rows(ids)
        lookup = self._rows.lookup(token, position, owner)
        live = self.fields[1]
        live["x_hc"][0].copy_(embedding)
        live["engram_lookup"][:, 0].copy_(lookup)

    def upload_live(self, runtime, rank, owner):
        image = self.images[1]
        runtime.copy_to(self.devices[rank].data_ptr, image.data_ptr(), self.token_prefix_bytes, worker_id=rank)
