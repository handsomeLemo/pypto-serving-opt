"""Regression cases for long absolute positions, pooled history and safe slot reuse."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from models.deepseek_v4_1_flash_a3 import config as C
from models.deepseek_v4_1_flash_a3.host import prepare_prefill_inputs
from models.deepseek_v4_1_flash_a3.packed import PackedSession, _page_runs
from models.deepseek_v4_1_flash_a3.utils import (
    DECODE_CACHE_NAMES, history_pool_size, paged_slots, sliding_page_table, window_metadata, window_pages_per_slot,
)


@pytest.mark.parametrize("end", [131071, 307201, 1048568])
def test_ring_keeps_every_live_row_across_an_odd_chunk_boundary(end):
    page = C.BLOCK_SIZE
    start = end - 8192
    pages = (C.FLASH.max_position_embeddings + page - 1) // page
    stride = window_pages_per_slot(pages, 8192)
    table = torch.arange(pages, dtype=torch.int32).unsqueeze(0)
    ring = sliding_page_table(table, torch.tensor([1]), pages_per_slot=stride)
    # Simulate the actual publish-then-attend order, including the preceding visible history.
    pos = torch.arange(start - C.FLASH.sliding_window + 1, end, dtype=torch.int32)
    slots = paged_slots(pos, torch.zeros_like(pos), ring)
    assert slots.unique().numel() == len(pos)
    values = torch.full((2 * stride * page,), -1, dtype=torch.int32)
    values[slots] = pos
    queries = torch.tensor([start, start + 1, end - 1], dtype=torch.int32)
    req = torch.zeros_like(queries)
    _, visible, lengths = window_metadata(queries, req, ring)
    assert lengths.tolist() == [128] * 3
    assert torch.equal(values[visible.long()], queries[:, None] - 127 + torch.arange(128))
    published = paged_slots(queries, req, table, page, 2, True)
    assert torch.equal(published, torch.where(queries % 2 == 1, queries // 2, -1).long())


def test_packed_history_pool_admission_and_reuse():
    slots, context, capacity = 2, 384, 128
    template = prepare_prefill_inputs(torch.empty(0, C.FLASH.hidden_size), capacity, max_seq_len=context,
                                      request_slots=slots, history_pool_pages=3)
    cache = {name: template[name] for name in DECODE_CACHE_NAMES.values()}
    assert cache["compressed_cache"].shape[1] == cache["index_cache"].shape[1] == 4
    assert template["c1a_index_block_table"].shape == (2, 3)
    graphs = SimpleNamespace(host_io={"idle_inputs": (template, {})}, host_cache=[cache] * C.EP_SIZE,
                             ranks=[[{n: SimpleNamespace(data_ptr=v.data_ptr()) for n, v in cache.items()}]
                                    * C.EP_SIZE], runtime=SimpleNamespace(copy_to=lambda *args, **kwargs: None),
                             weights=SimpleNamespace(lookup_rows=lambda ids: torch.zeros(len(ids), C.FLASH.hidden_size)),
                             engram=SimpleNamespace(lookup=lambda ids, n, offset, **kw:
                                                    template["engram_lookup"][:, :n], history={}))
    session = PackedSession(graphs, slots, context, (capacity, 16), history_pool_pages=3)
    images = {}
    def dispatch(groups, index, size, *, sampled_ids):
        for dp, group in enumerate(groups):
            if group:
                images[dp] = session._inputs(group, index, size)[0]
        return {}
    session._dispatch = dispatch
    a, b = session.admit("long", 0, 384), session.admit("short", 0, 129)
    def advance(h, count):
        session.advance_batch("prefill", [(h, [42] * count)])
    advance(a, 128)
    advance(b, 128)
    advance(a, 128)
    assert session.history["long"].pages == [0, 2]
    assert images[0]["c1a_compressed_slots"][0].item() == 2 * C.BLOCK_SIZE
    assert images[0]["c2a_compressed_slots"][1].item() == 64
    other = session.admit("other", 1, 1)
    with pytest.raises(ValueError, match="pool exhausted"):
        session.advance_batch("prefill", [(other, [42]), (b, [42])])
    assert session.history["other"].committed == 0 and session.history["other"].pages == []
    assert session.history["short"].committed == 128 and not session.failed
    session.release(b)
    advance(a, 128)
    assert session.history["long"].pages == [0, 2, 1]
    assert images[0]["window_indices"][0, 0, 0].item() == 2 * C.BLOCK_SIZE + 1
    advance(other, 1)
    assert session.history["other"].pages == [0]
    session.release(a)
    assert sorted(session._free_pages[0]) == [0, 1, 2]


def test_pool_budget_and_page_reset_runs():
    assert history_pool_size(8192, 8, 8192) == 8192
    assert history_pool_size(8192, 8) == 65536
    for invalid in (8191, 65537, False):
        with pytest.raises(ValueError):
            history_pool_size(8192, 8, invalid)
    assert list(_page_runs([4, 5, 9, 6, 8, 0], 2)) == [(0, 1), (4, 6), (6, 7), (8, 10)]


def test_precision_guard_checks_teacher_history_before_comparing_logits():
    from models.deepseek_v4_1_flash_a3.verify_long_context import compare_trace

    logits = torch.zeros(3, C.FLASH.vocab_size)
    logits[:, 42] = 1
    reference = dict(logits=logits, decode_input_ids=[23, 17],
                     policy={"relative_l2_max": 0.03, "cosine_min": 0.999})
    checks = compare_trace(logits, [23, 99], reference)
    assert [step["passed"] for step in checks] == [True, True, False]
    assert checks[-1] == {"same_history": False, "passed": False}


def test_frozen_long_reference_rejects_another_prompt_or_graph(tmp_path):
    from models.deepseek_v4_1_flash_a3.verify_long_context import load_reference, token_digest

    assert token_digest([1, 258]) != token_digest([258, 1])
    identity = dict(token_ids_sha256=token_digest([1, 258]), graph_geometry={"prefill_capacity": 8192})
    path = tmp_path / "logits-131072.pt"
    torch.save(dict(logits=torch.zeros(8, C.FLASH.vocab_size),
                    policy=dict(**identity, input_length=131072)), path)
    assert load_reference(path, identity, length=131072)["policy"]["graph_geometry"] == identity["graph_geometry"]
    for different in ({"token_ids_sha256": token_digest([258, 1])}, {"graph_geometry": {"prefill_capacity": 4096}}):
        with pytest.raises(ValueError, match="Reference"):
            load_reference(path, {**identity, **different}, length=131072)
    with pytest.raises(ValueError, match="Reference"):
        load_reference(path, identity, length=1048568)


def test_offline_long_replay_does_not_credit_different_decode_inputs(tmp_path):
    from models.deepseek_v4_1_flash_a3.compare_native_replays import compare_saved

    original, candidate = tmp_path / "main", tmp_path / "candidate"
    original.mkdir()
    candidate.mkdir()
    logits = torch.zeros(8, C.FLASH.vocab_size)
    logits[:, 11] = 1
    policy = dict(input_length=131072, checkpoint_identity={"config": "same"}, input_sha256="seed",
                  token_ids_sha256="whole_prompt", graph_geometry={"prefill_capacity": 8192},
                  relative_l2_max=0.01, cosine_min=0.9999)
    bundle = dict(logits=logits, token_ids=[11] * 8, decode_input_ids=[11] * 7, policy=policy)
    torch.save(bundle, original / "logits-131072.pt")
    torch.save(bundle, candidate / "logits-131072.pt")
    assert all(row["different_values"] == 0 for row in compare_saved(original, candidate, 131072)["steps"])
    bundle["decode_input_ids"][2] = 12
    torch.save(bundle, candidate / "logits-131072.pt")
    result = compare_saved(original, candidate, 131072)
    assert not result["passed"]
    assert [row["same_history"] for row in result["steps"]] == [True] * 3 + [False] * 5


def test_workspace_for_full_reindex_pool_and_short_graph():
    from models.deepseek_v4_1_flash_a3.generation import resident_ring_heap

    gib = 1024 ** 3
    assert resident_ring_heap(8192, 8200, 2048) == (4 * gib, 4 * gib, 4 * gib, gib)
    assert resident_ring_heap(8192, 1048576, 2048) == (4 * gib, 4 * gib, 4 * gib, 2 * gib)
    assert resident_ring_heap(8192, 131080, 2048, ring2_mib=2048) == (4 * gib, 4 * gib, 2 * gib, 2 * gib)
    for invalid in (0, 3072, -1, True, 2048.0):
        with pytest.raises(ValueError, match="power of two"):
            resident_ring_heap(8192, 131080, 512, ring2_mib=invalid)


@pytest.mark.parametrize("tp,service_slab,wide_heap", [(1, 2048, 2), (2, 128, 4), (4, 128, 4)])
def test_automatic_prefill_geometry(monkeypatch, tp, service_slab, wide_heap):
    from models.deepseek_v4_1_flash_a3.driver import default_prefill_slab_rows
    from models.deepseek_v4_1_flash_a3.resident_workspace import resident_ring_heap

    monkeypatch.setattr(C, "TP_SIZE", tp)
    gib = 1024 ** 3
    assert default_prefill_slab_rows(8192, serving=True) == service_slab
    assert default_prefill_slab_rows(256, serving=True) == 128
    assert default_prefill_slab_rows(8192) == 2048
    assert default_prefill_slab_rows(256) == 64
    for context in (32776, 131080):
        for slab in (1024, 2048):
            assert resident_ring_heap(8192, context, slab) == (4 * gib, 4 * gib, wide_heap * gib, 2 * gib)
        assert resident_ring_heap(8192, context, 512)[2] == 4 * gib
        assert resident_ring_heap(8192, context, 2048, ring2_mib=4096)[2] == 4 * gib


@pytest.mark.parametrize("fresh,requested,artifact_slab", [
    (True, None, 2048), (True, 512, 512), (False, None, 512), (False, 128, 512),
])
def test_service_compiles_or_reuses_manifest_slab(monkeypatch, tmp_path, fresh, requested, artifact_slab):
    from models.deepseek_v4_1_flash_a3 import driver, topology, weights
    from serving.runtime import LaunchConfig, open_session

    monkeypatch.setattr(topology, "configure", lambda *args, **kwargs: None)
    monkeypatch.setattr(C, "TP_SIZE", 1)
    monkeypatch.setattr(C, "DP_SIZE", 16)
    compiled = []
    monkeypatch.setattr(driver, "compile_generation_graphs",
                        lambda *args, **kwargs: compiled.append(kwargs["prefill_slab_rows"]))
    monkeypatch.setattr(driver, "load_manifest", lambda path, **kwargs: {
        "history_capacity": 32776, "window_chunk_capacity": 8192, "history_pool_pages": 257,
        "moe_slab_rows": artifact_slab if kwargs["mode"] == "prefill" else 16,
    })

    class GeometryAccepted(Exception):
        pass

    def stop_before_loading_weights(path):
        raise GeometryAccepted

    monkeypatch.setattr(weights, "Checkpoint", stop_before_loading_weights)
    settings = LaunchConfig(tmp_path, tuple(range(16)), 32776, 8192, requested,
                            graph_dir=None if fresh else tmp_path, cache_dir=tmp_path, tp=1, max_active=32)
    mismatch = requested is not None and requested != artifact_slab
    expected = (pytest.raises(ValueError, match="must match --prefill-moe-slab-rows")
                if mismatch else pytest.raises(GeometryAccepted))
    with expected:
        with open_session(settings):
            pytest.fail("The test must stop before loading weights")
    assert compiled == ([artifact_slab] if fresh else [])


def test_lookup_fixture_preserves_length_all_facts_and_eos_scoring():
    from models.deepseek_v4_1_flash_a3.long_context_probe import retrieval_prompt, score_retrieval

    class Characters:
        def encode(self, text, add_special_tokens):
            return SimpleNamespace(ids=list(map(ord, text)))

        def decode(self, ids, skip_special_tokens):
            return "".join(map(chr, ids))

        def token_to_id(self, token):
            return 0

    tokenizer = Characters()
    for length in (131072, 307200, 1048568):
        ids, probe = retrieval_prompt(tokenizer, length)
        assert len(ids) == length
        assert ids[8192:16384] != ids[16384:24576]
        expected = probe["expected"]
        for start, tag, digit in zip(probe["offsets"], ("Alder", "Birch", "Cedar"), expected, strict=True):
            assert tokenizer.decode(ids[start:start + 45], False).startswith(
                f"\nCheckpoint {tag}: its assigned digit is {digit}.\n")
        assert expected not in tokenizer.decode(ids[-120:], False)
        answer = list(map(ord, expected)) + [0, ord("9")]
        assert score_retrieval(tokenizer, answer, answer[:-1], probe)["correct"]
        assert not score_retrieval(tokenizer, answer, [ord("x")] * 4, probe)["scored"]
        wrong = list(map(ord, expected[::-1]))
        assert not score_retrieval(tokenizer, wrong, wrong[:-1], probe)["correct"]


def test_packed_session_binds_manifest_slab_and_requires_matched_page_pools(monkeypatch):
    from models.deepseek_v4_1_flash_a3 import driver, generation, packed

    args = SimpleNamespace(runtime_dir="prefill", decode_runtime_dir="decode", capacity=128,
                           decode_capacity=16, context_capacity=384)
    sizes = {"prefill": 3, "decode": 3}
    weights = SimpleNamespace(checkpoint=SimpleNamespace(attention_format=C.ATTENTION_FORMAT))
    def manifest(path, **kwargs):
        assert kwargs["attention_format"] == weights.checkpoint.attention_format
        return dict(history_capacity=384, window_chunk_capacity=128, history_pool_pages=sizes[path], moe_slab_rows=64)

    @contextmanager
    def resident(*positional, prefill_slab_rows, request_slots):
        assert prefill_slab_rows == 64 and request_slots == 2
        yield SimpleNamespace(host_cache=[{"window_cache": torch.empty(1, 7, 1)}])

    monkeypatch.setattr(driver, "load_manifest", manifest)
    monkeypatch.setattr(generation, "open_resident_graphs", resident)
    with packed.open_packed_session(args, list(range(16)), weights, SimpleNamespace(history={}), None, {},
                                    request_slots=2) as session:
        assert list(session._free_pages[0]) == [0, 1, 2]
    sizes["decode"] = 5
    with pytest.raises(ValueError, match="History pool capacity"):
        with packed.open_packed_session(args, list(range(16)), weights, None, None, {}, request_slots=2):
            pass
