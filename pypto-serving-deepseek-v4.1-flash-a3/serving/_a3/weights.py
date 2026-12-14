# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Request identity, per-DP slots, page ownership and original input contracts."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import A3Config


@dataclass(frozen=True)
class RequestHandle:
    request_id: str
    dp: int
    slot: int
    generation: int


@dataclass
class RequestState:
    handle: RequestHandle
    prompt_length: int
    pages: dict[str, tuple[int, ...]]
    history: list[int] = field(default_factory=list)
    epoch: int = 0
    prefilled: bool = False
    poisoned: bool = False


@dataclass(frozen=True)
class RequestChunk:
    handle: RequestHandle
    tokens: tuple[int, ...]
    start: int
    output_row: int
    phase: str


class RequestLedger:
    def __init__(self, config: A3Config, cache_plan, vocabulary: int):
        self.config, self.cache_plan, self.vocabulary = config, cache_plan, vocabulary
        self.requests: dict[str, RequestState] = {}
        self._slots = [[None] * config.slots_per_dp for _ in range(config.dp)]
        self._generations = [[0] * config.slots_per_dp for _ in range(config.dp)]
        self._page_owners = {}
        self.peak_per_dp = [0] * config.dp
        # Packed decode window: the model-owned per-DP decode capacity.
        self._decode_capacity = config.decode_capacity

    def _validated_pages(self, pages, dp, owner, length):
        groups = {group.name: group for group in self.cache_plan.groups}
        if set(pages) != set(groups):
            raise ValueError("Every A3 request needs all native cache groups")
        result = {}
        for name, ids in pages.items():
            ids = tuple(ids)
            group = groups[name]
            self.cache_plan.native_pages(name, ids)
            if not (length + group.spec.token_capacity - 1) // group.spec.token_capacity <= len(ids) <= group.max_blocks_per_seq:
                raise ValueError("Request page count does not cover the processed context")
            for page in ids:
                previous = self._page_owners.get((dp, name, page))
                if previous is not None and previous != owner:
                    raise ValueError("A3 physical page belongs to another active request")
            result[name] = ids
        return result

    def admit(self, request_id, dp, prompt_length, pages, *, processed_length):
        if not isinstance(request_id, str) or not request_id or request_id in self.requests:
            raise ValueError("Request ID is empty or already active")
        if type(dp) is not int or not 0 <= dp < self.config.scheduled_dp:
            raise ValueError("Missing or invalid scheduler DP partition")
        if len(self.requests) >= self.config.max_num_seqs or None not in self._slots[dp]:
            raise ValueError("A3 active slot capacity exhausted; scheduler must queue this request")
        if type(prompt_length) is not int or not 0 < prompt_length <= self.config.max_context:
            raise ValueError("Prompt length exceeds A3 context capacity")
        slot = self._slots[dp].index(None)
        handle = RequestHandle(request_id, dp, slot, self._generations[dp][slot] + 1)
        validated = self._validated_pages(pages, dp, handle, processed_length)
        state = RequestState(handle, prompt_length, validated)
        self.requests[request_id] = state
        self._slots[dp][slot] = handle
        self._generations[dp][slot] = handle.generation
        for name, ids in validated.items():
            for page in ids:
                self._page_owners[(dp, name, page)] = handle
        self.peak_per_dp[dp] = max(self.peak_per_dp[dp], sum(v is not None for v in self._slots[dp]))
        return state

    def get(self, handle):
        state = self.requests.get(handle.request_id)
        if state is None or state.handle != handle or state.poisoned:
            raise ValueError("Stale or failed A3 request generation")
        return state

    def extend_pages(self, handle, pages, length):
        state = self.get(handle)
        validated = self._validated_pages(pages, handle.dp, handle, length)
        if any(validated[name][:len(old)] != old for name, old in state.pages.items()):
            raise ValueError("Live A3 page mapping cannot be replaced or shortened")
        state.pages = validated
        for name, ids in validated.items():
            for page in ids:
                self._page_owners[(handle.dp, name, page)] = handle

    def restore_pages_before_dispatch(self, handle, previous):
        """Roll back HOST-only page growth after batch validation fails."""
        state = self.get(handle)
        for name, current in state.pages.items():
            old = previous[name]
            if current[:len(old)] != old:
                raise ValueError("Cannot restore a replaced live page mapping")
            for page in current[len(old):]:
                self._page_owners.pop((handle.dp, name, page))
        state.pages = previous

    def prepare_chunk(self, handle, tokens, start, output_row, phase):
        state = self.get(handle)
        tokens = tuple(tokens)
        if phase not in ("prefill", "decode"):
            raise ValueError("Unknown A3 execution phase")
        if not tokens or any(type(t) is not int or not 0 <= t < self.vocabulary for t in tokens):
            raise ValueError("A3 requires nonempty in-vocabulary integer token rows")
        if type(start) is not int or start != len(state.history):
            raise ValueError("A3 request position differs from committed history")
        end = start + len(tokens)
        if end > self.config.max_context or len(tokens) > self.config.dispatch_tokens_per_dp:
            raise ValueError("A3 context or per-dispatch token capacity exceeded")
        if phase == "prefill" and (state.prefilled or end > state.prompt_length):
            raise ValueError("Prefill chunk crosses the original prompt boundary")
        if phase == "decode" and (not state.prefilled or len(tokens) != 1):
            raise ValueError("Decode requires the same request's completed Prefill state")
        self._validated_pages(state.pages, handle.dp, handle, end)
        return RequestChunk(handle, tokens, start, output_row, phase)

    def commit(self, chunks):
        # Validate the complete dispatch before changing any request history.
        seen = set()
        for chunk in chunks:
            if chunk.handle in seen:
                raise ValueError("A request appears twice in one dispatch")
            seen.add(chunk.handle)
            self.prepare_chunk(chunk.handle, chunk.tokens, chunk.start, chunk.output_row, chunk.phase)
        for chunk in chunks:
            state = self.get(chunk.handle)
            state.history.extend(chunk.tokens)
            state.epoch += 1
            state.prefilled = len(state.history) >= state.prompt_length

    def release(self, handle, clear_device_state):
        state = self.requests.get(handle.request_id)
        if state is None or state.handle != handle:
            return  # A delayed completion cannot release a newer generation.
        state.poisoned = True
        # Do not reuse a slot or any of its pages until all model state is cleared.
        clear_device_state(handle)
        for name, ids in state.pages.items():
            for page in ids:
                self._page_owners.pop((handle.dp, name, page))
        state.history.clear()
        self._slots[handle.dp][handle.slot] = None
        del self.requests[handle.request_id]

    def dispatches(self, chunks, *, packed_prefill=False, packed_decode=False):
        """Split a scheduler batch into collective calls (model contract).

        The single-image resident layout executes one DP group per collective
        call (replay.py owner protocol); each yielded wave covers chunks of
        exactly one DP partition, bounded by the per-DP dispatch token capacity.
        The packed per-DP image layout advances every active DP group in one
        collective, each group in its own capacity window, so the whole
        prefill step is one wave once every per-DP total fits the window.
        The packed decode layout advances every active DP group's decode
        rows in one collective, each group in its own image pair, bounded
        by the per-DP decode capacity.
        """
        pending = list(chunks)
        if packed_decode:
            if any(chunk.phase != "decode" for chunk in pending):
                raise ValueError("Packed decode dispatch requires decode-only chunks")
            totals = {}
            for chunk in pending:
                totals[chunk.handle.dp] = totals.get(chunk.handle.dp, 0) + len(chunk.tokens)
            for dp, count in sorted(totals.items()):
                if count > self._decode_capacity:
                    raise ValueError(
                        f"DP {dp} decode rows {count} exceed the packed decode capacity "
                        f"{self._decode_capacity}")
            if pending:
                yield tuple(pending)
            return
        if packed_prefill:
            if any(chunk.phase != "prefill" for chunk in pending):
                raise ValueError("Packed prefill dispatch requires prefill-only chunks")
            totals = {}
            for chunk in pending:
                totals[chunk.handle.dp] = totals.get(chunk.handle.dp, 0) + len(chunk.tokens)
            for dp, count in sorted(totals.items()):
                if count > self.config.dispatch_tokens_per_dp:
                    raise ValueError(
                        f"DP {dp} prefill tokens {count} exceed the packed dispatch capacity "
                        f"{self.config.dispatch_tokens_per_dp}")
            if pending:
                yield tuple(pending)
            return
        while pending:
            first_dp = pending[0].handle.dp
            current, following = [], []
            count = 0
            for chunk in pending:
                if chunk.handle.dp == first_dp and count + len(chunk.tokens) <= self.config.dispatch_tokens_per_dp:
                    count += len(chunk.tokens)
                    current.append(chunk)
                else:
                    following.append(chunk)
            if not current:
                raise ValueError("Request chunk exceeds the A3 dispatch token capacity")
            yield tuple(current)
            pending = following

    def input_contract(self, chunks):
        """Build the existing A3 DP_engines ABI; empty partitions remain explicit."""
        engines = [dict(dp_rank=dp, active=0, requests=[]) for dp in range(self.config.dp)]
        rows = []
        for chunk in chunks:
            state = self.get(chunk.handle)
            request = dict(request_slot=chunk.handle.slot, generation=chunk.handle.generation, token_ids=list(chunk.tokens),
                           position_ids=list(range(chunk.start, chunk.start + len(chunk.tokens))),
                           live_token_mask=[1] * len(chunk.tokens), initial_context_length=chunk.start,
                           prompt_length=state.prompt_length,
                           history_tokens=list(state.history))
            engine = engines[chunk.handle.dp]
            engine["active"] += len(chunk.tokens)
            engine["requests"].append(request)
            rows.append((chunk.handle, chunk.output_row))
        if any(engine["active"] > self.config.dispatch_tokens_per_dp for engine in engines):
            raise ValueError("A3 per-DP collective token capacity exceeded")
        # Actual logits arrive in DP-major slot order; retain the original
        # scheduler row independently from its slot and from its packed token row.
        rows.sort(key=lambda row: (row[0].dp, row[0].slot))
        return dict(topology=self.config.topology, DP_engines=engines), tuple(rows)
