"""Exercise HTTP engine scheduling without allocating accelerator resources."""

import asyncio
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from serving.batch import BatchScheduler, _prefill_grants
from serving.engine import Engine, QueueFull, RequestJob


@dataclass(frozen=True)
class Handle:
    key: str
    dp: int


class FakePacked:
    slots = 32
    capacities = (128, 32)

    def __init__(self):
        self.calls = []
        self.live = {}
        self.released = []

    def admit(self, key, dp, prompt_length):
        handle = Handle(key, dp)
        self.live[handle] = prompt_length
        return handle

    def release(self, handle):
        del self.live[handle]
        self.released.append(handle)

    def advance_batch(self, phase, queries, *, sampled_ids):
        assert sampled_ids
        self.calls.append((phase, queries))
        outputs = {}
        for handle, tokens in queries:
            assert handle in self.live
            if phase == "prefill":
                self.live[handle] -= len(tokens)
            if self.live[handle] == 0:
                outputs[handle] = tokens[-1] + 1
        return outputs


def scheduler(*, history=64):
    metrics = dict(last_decode_batch=0, peak_decode_batch=0)
    packed = FakePacked()
    return BatchScheduler(packed, dp_size=4, max_active=128, page_size=128, history_pages=history,
                          chunk_size=128, eos_id=3, metrics=metrics)


def test_http_engine_advances_128_in_one_decode():
    async def run():
        batch = scheduler()

        @contextmanager
        def session():
            yield SimpleNamespace(batch=batch, metadata=batch.metrics)

        async with Engine(session(), max_waiting=0) as engine:
            jobs = [engine.submit([10 + i], 2, True) for i in range(128)]
            with pytest.raises(QueueFull):
                engine.submit([10], 1, False)
            for i, job in enumerate(jobs):
                assert await job.events.get() == ("token", 11 + i)
                assert await job.events.get() == ("token", 12 + i)
                assert await job.events.get() == ("done", None)
            assert engine.snapshot()["runtime"]["peak_decode_batch"] == 128
            assert engine.snapshot()["completed_requests"] == 128
            assert engine.snapshot()["inflight_requests"] == 0
            assert len(batch.packed.released) == 128
            assert [phase for phase, _ in batch.packed.calls] == ["prefill", "decode"]
            _, queries = batch.packed.calls[1]
            assert Counter(h.dp for h, _ in queries) == {dp: 32 for dp in range(4)}

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_history_budget_eos_and_cancellation_release_slots():
    batch = scheduler(history=2)
    jobs = [RequestJob(tokens=[7] * 129, max_tokens=2) for _ in range(5)]
    assert batch.step(jobs) == []
    assert len(batch.pending) == 1
    assert batch.reserved == [2, 2, 2, 2]
    jobs[0].cancelled.set()
    events = batch.step([])
    assert (jobs[0], "cancelled", None) in events
    assert len(batch.pending) == 0
    assert all(k == "token" for _, k, _ in events[1:])
    # Another cancelled job returns capacity for a one-token prompt that hits EOS.
    jobs[4].cancelled.set()
    stop = RequestJob(tokens=[2], max_tokens=5)
    events = batch.step([stop])
    assert (stop, "token", 3) in events and (stop, "done", None) in events
    assert not batch.packed.live and batch.reserved == [0] * 4


@pytest.mark.parametrize("demands,budget,grants", [
    ([], 8192, []),
    ([8192], 8192, [8192]),
    ([6144, 2048], 8192, [6144, 2048]),
    ([2048, 6144], 8192, [2048, 6144]),
    ([8192, 1, 8192], 8192, [4096, 1, 4095]),
    ([8, 8, 8, 8], 2, [1, 1, 0, 0]),
])
def test_prefill_budget(demands, budget, grants):
    assert _prefill_grants(demands, budget) == grants


@pytest.mark.parametrize("sizes", [(6144, 2048), (2048, 6144)])
def test_same_dp_finishes_in_one_graph_in_either_admission_order(sizes):
    packed = FakePacked()
    packed.capacities = (8192, 32)
    batch = BatchScheduler(packed, dp_size=1, max_active=2, page_size=128, history_pages=128,
                           chunk_size=8192, eos_id=3, metrics={})
    jobs = [RequestJob(tokens=list(range(n)), max_tokens=1, ignore_eos=True) for n in sizes]
    events = batch.step(jobs)
    (phase, queries), = packed.calls
    assert phase == "prefill"
    assert [(h.key, ids) for h, ids in queries] == [(j.key, j.tokens) for j in jobs]
    assert events == [event for j in jobs for event in [(j, "token", len(j.tokens)), (j, "done", None)]]


def test_skewed_continuations_finish_together_without_duplicate_dispatch():
    batch = scheduler(history=4096)
    batch.packed.capacities = (8192, 32)
    batch.chunk_size = 8192
    jobs = [RequestJob(tokens=list(range(8192 + 6144)), max_tokens=1, ignore_eos=True) for _ in range(4)]
    assert not batch.step(jobs)
    tails = [RequestJob(tokens=list(range(2048)), max_tokens=1, ignore_eos=True) for _ in range(4)]
    batch.step(tails)
    assert not batch.packed.live
    first, second = batch.packed.calls
    assert [h.dp for h, _ in first[1]] == list(range(4))
    for dp in range(4):
        queries = {h.key: ids for h, ids in second[1] if h.dp == dp}
        assert queries == {jobs[dp].key: jobs[dp].tokens[8192:], tails[dp].key: tails[dp].tokens}


def test_failed_prefill_does_not_advance_scheduler_cursor(monkeypatch):
    batch = scheduler()

    def fail(*args, **kwargs):
        raise RuntimeError("dispatch failed")

    monkeypatch.setattr(batch.packed, "advance_batch", fail)
    with pytest.raises(RuntimeError, match="dispatch failed"):
        batch.step([RequestJob(tokens=[7] * 200, max_tokens=1)])
    state, = batch.active[0].values()
    assert (state.cursor, state.prefill_steps) == (0, 0)
