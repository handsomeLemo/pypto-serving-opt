# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serving batch lowering and transactional lifecycle, independent of model math."""

from __future__ import annotations

import logging
from typing import Protocol

import torch

from serving._support.config_types import DecodeResult, PrefillResult

from .state import RequestLedger

logger = logging.getLogger(__name__)


class ResidentSession(Protocol):
    """Session contract implemented by the native resident resource owner.

    A session owns workers, compiled entries, compute operands, physical cache,
    both HOST Engram tables and all request state. execute must return one
    last-query logit row per request, ordered by DP then request order. Both
    phases must consume the same physical state. clear_request must clear SWA,
    compressed/ring KV, Indexer/candidates, source versions and Engram history.
    """
    def execute(self, phase, input_contract, rank_payloads, handles) -> torch.Tensor: ...
    def clear_request(self, handle) -> None: ...
    def close(self) -> None: ...


class A3Runner:
    """Lower shared serving batches while keeping transactional request ownership."""
    def __init__(self, source, config, cache_plan, session: ResidentSession, vocabulary):
        self.source, self.config, self.cache_plan, self.session = source, config, cache_plan, session
        self.ledger = RequestLedger(config, cache_plan, vocabulary)
        self.vocabulary = vocabulary
        if callable(getattr(session, "bind_ledger", None)):
            session.bind_ledger(self.ledger)
        self.closed, self.failed = False, False
        self.dispatch_count = 0

    def _check_open(self):
        if self.closed or self.failed:
            raise RuntimeError("A3 resident runner is closed or failed; teardown is required")

    def _batch(self, batch, phase):
        self._check_open()
        count = len(batch.request_ids)
        if not count or len(set(batch.request_ids)) != count:
            raise ValueError("A3 batch needs distinct nonempty request IDs")
        if len(batch.cache_partitions) != count or len(batch.block_ids_by_group) != count:
            raise ValueError("A3 batch requires explicit DP partitions and grouped page tables")
        if batch.token_ids.device.type != "cpu" or batch.token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("A3 input token metadata must be CPU integers")
        if phase == "decode" and any(not params.temperature <= 0 for params in batch.sampling_params):
            raise ValueError("A3 currently supports greedy generation only")
        tokens = batch.token_ids.reshape(-1).tolist()
        if len(tokens) > self.config.step_tokens:
            raise ValueError("Scheduler batch exceeds the configured per-step token budget")
        if phase == "prefill":
            fields = (batch.chunk_lens, batch.chunk_offsets, batch.chunk_starts, batch.seq_lens, batch.prompt_lens)
            if any(len(values) != count for values in fields):
                raise ValueError("Incomplete A3 Prefill metadata")
            if sum(batch.chunk_lens) != len(tokens):
                raise ValueError("Prefill token extent differs from packed chunks")
            expected_offset = 0
            for size, offset in zip(batch.chunk_lens, batch.chunk_offsets, strict=True):
                if type(size) is not int or not 0 < size <= self.config.chunk_tokens or offset != expected_offset:
                    raise ValueError("Invalid or non-contiguous Prefill chunk packing")
                expected_offset += size
        else:
            if (batch.seq_lens.device.type != "cpu" or batch.seq_lens.dtype not in (torch.int32, torch.int64)
                    or batch.seq_lens.numel() != count or len(tokens) != count):
                raise ValueError("A3 Decode needs one token and length per request")
        chunks, created, previous_pages = [], [], {}
        try:
            for row, request_id in enumerate(batch.request_ids):
                dp = batch.cache_partitions[row]
                if type(dp) is not int or not 0 <= dp < self.config.scheduled_dp:
                    raise ValueError("Invalid scheduler DP partition")
                if phase == "prefill":
                    start, size = batch.chunk_starts[row], batch.chunk_lens[row]
                    if batch.seq_lens[row] != start + size:
                        raise ValueError("Prefill sequence length differs from chunk end")
                    selected = tokens[batch.chunk_offsets[row]:batch.chunk_offsets[row] + size]
                    state = self.ledger.requests.get(request_id)
                    if state is None:
                        if start:
                            raise ValueError("A3 cannot resume an unknown request from a nonzero position")
                        state = self.ledger.admit(request_id, dp, batch.prompt_lens[row],
                                                  batch.block_ids_by_group[row], processed_length=size)
                        created.append(state.handle)
                    elif state.prompt_length != batch.prompt_lens[row]:
                        raise ValueError("Stable prompt length changed between chunks")
                else:
                    state = self.ledger.requests.get(request_id)
                    if state is None:
                        raise ValueError("Decode has no Prefill state for this request")
                    selected, start = [tokens[row]], int(batch.seq_lens.reshape(-1)[row]) - 1
                if state.handle.dp != dp:
                    raise ValueError("Live A3 request cannot change DP partition")
                if state.handle not in created:
                    previous_pages[state.handle] = dict(state.pages)
                self.ledger.extend_pages(state.handle, batch.block_ids_by_group[row], start + len(selected))
                chunks.append(self.ledger.prepare_chunk(state.handle, selected, start, row, phase))
        except Exception:
            for handle in created:
                self.ledger.release(handle, lambda _: None)  # No device dispatch has occurred.
            for handle, previous in previous_pages.items():
                self.ledger.restore_pages_before_dispatch(handle, previous)
            raise
        return tuple(chunks)

    def run(self, batch, phase):
        logger.warning("A3_STAGE runner begin phase=%s owners=%s", phase, batch.request_ids)
        chunks = self._batch(batch, phase)
        logger.warning("A3_STAGE runner batch validated phase=%s", phase)
        output = None
        try:
            # Packed per-DP image layout: one prefill collective advances every
            # active DP group; the single-image layout keeps per-DP waves. The
            # packed decode layout advances every active DP group's decode rows
            # in one collective, each group in its own image pair.
            if phase == "prefill":
                packed = bool(getattr(self.session, "packed_prefill", False))
            else:
                packed = bool(getattr(self.session, "packed_decode", False))
            for wave in self.ledger.dispatches(chunks, packed_prefill=packed if phase == "prefill" else False,
                                               packed_decode=packed if phase == "decode" else False):
                contract, order = self.ledger.input_contract(wave)
                payloads = rank_metadata(self.source, self.cache_plan, self.ledger, wave)
                result = self.session.execute(phase, contract, payloads, tuple(handle for handle, _ in order))
                if (not isinstance(result, torch.Tensor) or result.device.type != "cpu"
                        or result.shape != (len(wave), self.vocabulary) or not result.is_floating_point()
                        or not torch.isfinite(result).all()):
                    raise ValueError("A3 session returned invalid last-query logit rows")
                if output is None:
                    output = torch.empty((len(chunks), self.vocabulary), dtype=result.dtype)
                for row, (_, destination) in enumerate(order):
                    output[destination].copy_(result[row])
                self.ledger.commit(wave)
                self.dispatch_count += 1
        except Exception:
            self.failed = True
            try:
                # Transactional failure path: release synchronously so the
                # runner state is consistent before the error propagates.
                self.release_finished_requests([chunk.handle.request_id for chunk in chunks])
            except Exception:
                logger.exception("A3 request cleanup failed after dispatch failure")
            raise
        return PrefillResult(None, output) if phase == "prefill" else DecodeResult(None, output)

    def release_finished_requests(self, request_ids):
        """Release finished-request state on the FIFO device lane.

        Synchronous by design (A5 reference): the release rides the caller's
        wave lifecycle, so the runtime orders it with in-flight device work
        instead of admitting a standalone device control mid-run.
        """
        errors = []
        for request_id in dict.fromkeys(request_ids):
            state = self.ledger.requests.get(request_id)
            if state is not None:
                try:
                    self.ledger.release(state.handle, self.session.clear_request)
                except Exception as error:
                    self.failed = True
                    errors.append(error)
        if errors:
            raise RuntimeError("A3 request cleanup failed; affected slots remain quarantined") from errors[0]

    def close(self):
        if self.closed:
            return
        cleanup_error = None
        try:
            self.release_finished_requests(list(self.ledger.requests))
        except Exception as error:
            cleanup_error = error
        # Session teardown must run even when individual request clearing failed.
        self.session.close()
        self.closed = True
        self.ledger.requests.clear()
        if cleanup_error:
            logger.warning("A3 session teardown reclaimed quarantined request state: %s", cleanup_error)


def rank_metadata(source, cache_plan, ledger, chunks):
    """Validate the wave once; the resident session builds its own payloads."""
    config = ledger.config
    ledger.input_contract(tuple(chunks))  # Reject an over-capacity collective.
    return tuple({} for _ in range(config.ep))
