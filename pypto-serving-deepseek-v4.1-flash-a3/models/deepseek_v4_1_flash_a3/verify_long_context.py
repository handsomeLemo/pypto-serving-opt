"""Run B1 chunk-boundary and full-vocabulary regressions on a matched A3 graph pair."""

import argparse
from array import array
import hashlib
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

if __name__ == "__main__":
    from .topology import configure_cli
    configure_cli(sys.argv[1:])

from . import config as C
from .engram import HostEngram
from .long_context_probe import retrieval_prompt, score_retrieval
from .packed import open_packed_session
from .reference import compare_logits
from .weights import Checkpoint, ResidentWeights


@contextmanager
def record_hbm(sampler, report, save):
    sampler.thread.start()
    try:
        yield
    finally:
        sampler.stopped.set()
        sampler.thread.join(timeout=22)
        report["hbm"] = {k: v for k, v in sampler.report().items() if k != "samples"}
        save()


def run_partition(session, tokens, fixture_length, chunk, first, name, trace=None):
    handle = session.admit(name, 0, fixture_length)
    logits, times = [], []
    start = 0
    while start < fixture_length:
        end = min(fixture_length, start + (first if not start else chunk))
        before = time.monotonic()
        result = session.advance_batch("prefill", [(handle, tokens[start:end])])
        times.append(time.monotonic() - before)
        if (handle in result) != (end == fixture_length):
            raise RuntimeError(f"Unexpected sampled row for [{start}, {end})")
        if end == fixture_length:
            logits.append(result[handle])
        start = end
        print(f"CHUNK {name} committed={end} seconds={times[-1]:.3f}", flush=True)
    prefill_seconds = sum(times)
    decode_times = []
    for step in range(7):
        token = int(logits[-1].argmax()) if trace is None else trace[step]
        before = time.monotonic()
        logits.append(session.advance_batch("decode", [(handle, [token])])[handle])
        decode_times.append(time.monotonic() - before)
    logits = torch.stack(logits)
    if logits.shape != (8, C.FLASH.vocab_size) or not torch.isfinite(logits).all():
        raise ValueError(f"Invalid logits for {name}")
    before = time.monotonic()
    session.release(handle)
    return logits, dict(first_chunk=first, chunks=len(times), prefill_calls=len(times),
                        decode_calls=len(decode_times), committed_positions=fixture_length + len(decode_times),
                        first_seconds=times[0], last_seconds=times[-1], prefill_seconds=prefill_seconds,
                        decode_seconds=decode_times, release_seconds=time.monotonic() - before,
                        token_ids=logits.argmax(dim=-1).tolist())


def token_digest(ids):
    """Hash the entire prompt as little-endian 32-bit token IDs."""
    data = array("I", ids)
    if data.itemsize != 4:
        raise RuntimeError("Expected 32-bit token storage")
    if sys.byteorder != "little":
        data.byteswap()
    return hashlib.sha256(data).hexdigest()


def graph_geometry(prefill, decode):
    shared = ("history_capacity", "topology", "request_slots_per_dp", "window_chunk_capacity",
              "weight_layout", "cache_layout", "quantization")
    if any(prefill[key] != decode[key] for key in shared):
        raise ValueError("Prefill and Decode manifests have incompatible history or model layouts")
    # Original single-slot artifacts predate the configurable physical page pool.
    full_pool = (prefill["history_capacity"] + 127) // 128 * prefill["request_slots_per_dp"]
    pages = prefill.get("history_pool_pages", full_pool)
    if pages != decode.get("history_pool_pages", full_pool):
        raise ValueError("Prefill and Decode history page pools differ")
    return {**{key: prefill[key] for key in shared}, "history_pool_pages": pages,
            "prefill_capacity": prefill["capacity"], "decode_capacity": decode["capacity"],
            "prefill_slab_rows": prefill["moe_slab_rows"], "decode_slab_rows": decode["moe_slab_rows"]}


def load_reference(path, identity, *, length=8192):
    if path.is_dir():
        path = path / "logits.pt"
    reference = torch.load(path, weights_only=True, map_location="cpu")
    if (reference["logits"].shape != (8, C.FLASH.vocab_size)
            or reference["policy"].get("input_length", 8192) != length
            or any(reference["policy"].get(key) != value for key, value in identity.items())):
        raise ValueError(f"Reference checkpoint, prompt or vocabulary mismatch at {length} in {path}")
    return reference


def compare_trace(logits, decode_inputs, reference):
    """Compare a step only if both runs consumed the same preceding tokens."""
    expected = reference.get("decode_input_ids", reference["logits"].argmax(dim=1).tolist()[:-1])
    if len(decode_inputs) != len(expected) or len(expected) + 1 != len(logits):
        raise ValueError("Decode trace and logits have incompatible lengths")
    rows = []
    for index, (a, b) in enumerate(zip(logits, reference["logits"], strict=True)):
        if decode_inputs[:index] == expected[:index]:
            rows.append(dict(same_history=True, **compare_logits(a, b, reference["policy"])))
        else:
            rows.append(dict(same_history=False, passed=False))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", default=os.environ.get("TASK_DEVICE"))
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 131072, 307200, 1048568])
    parser.add_argument("--reference-8k", type=Path, help="Frozen reference.py directory or the saved 8K graph anchor")
    parser.add_argument("--cpu-reference-8k", type=Path, help="Also check an independent reference.py golden")
    parser.add_argument("--repeat-8k", action="store_true", help="Repeat the identical 8K replay after a cache reset")
    parser.add_argument("--retrieval-probe", action="store_true",
                        help="Use numbered records and three long-distance lookups for inputs over 8K")
    parser.add_argument("--anchor-only", action="store_true", help="Freeze original native logits for each requested length")
    parser.add_argument("--native-reference-dir", type=Path,
                        help="Compare each length with a frozen original graph of matching geometry")
    args = parser.parse_args()
    from .driver import load_manifest

    prefill = load_manifest(args.graphs / "prefill", mode="prefill")
    geometry = graph_geometry(prefill, load_manifest(args.graphs / "decode", mode="decode", capacity=16))
    context, chunk = prefill["history_capacity"], prefill["capacity"]
    devices = [] if not args.devices else [int(device) for device in args.devices.split(",")]
    if (len(devices) != 16 or len(set(devices)) != 16
            or any(n < 2 or n + 8 > context for n in args.lengths)):
        parser.error("Supply 16 allocated devices and lengths that leave room for eight output tokens")
    if args.anchor_only and (args.native_reference_dir or args.reference_8k or args.repeat_8k):
        parser.error("Freeze native anchors in a separate run from candidate comparisons")
    if 8192 in args.lengths and not args.anchor_only and not (args.reference_8k or args.native_reference_dir):
        parser.error("The 8K regression requires --reference-8k or --native-reference-dir")
    if args.cpu_reference_8k and (8192 not in args.lengths or args.anchor_only):
        parser.error("--cpu-reference-8k requires an 8K regression")
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).with_name("input_ids.json")
    seed = json.loads(fixture.read_bytes())["input_ids"]
    if len(seed) != 8192:
        raise ValueError("Expected the canonical 8192-token fixture")
    checkpoint = Checkpoint(args.checkpoint)
    weights = ResidentWeights(checkpoint)
    tokenizer = Tokenizer.from_file(str(checkpoint.root / "tokenizer.json"))
    prompts = {}
    for length in args.lengths:
        if args.retrieval_probe and length > len(seed):
            prompts[length] = retrieval_prompt(tokenizer, length)
        else:
            prompts[length] = ((seed * math.ceil(length / len(seed)))[:length], None)
    engram = HostEngram(checkpoint, tokenizer)
    identity = dict(checkpoint_identity=checkpoint.identity,
                    input_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest())
    options = SimpleNamespace(runtime_dir=args.graphs / "prefill", decode_runtime_dir=args.graphs / "decode",
                              capacity=chunk, decode_capacity=16, context_capacity=context,
                              max_new_tokens=8, profile_all_steps=None, ignore_eos=True, chunk_size=chunk,
                              window_chunk_capacity=prefill["window_chunk_capacity"])
    from .generation import HbmSampler, open_resident_graphs
    memory = HbmSampler(devices)
    strict = dict(relative_l2_max=0.01, cosine_min=0.9999)
    reference = load_reference(args.reference_8k, identity) if args.reference_8k else None
    cpu_reference = load_reference(args.cpu_reference_8k, identity) if args.cpu_reference_8k else None
    if cpu_reference and cpu_reference["policy"].get("format") != "deepseek-v41-w8a8-acceptance-v1":
        raise ValueError("--cpu-reference-8k requires a frozen W8A8 reference.py bundle")
    report = dict(**identity, context=context, chunk=chunk, graph_geometry=geometry, retrieval_probe=args.retrieval_probe,
                  native_anchor=args.anchor_only, cases={}, passed=False)
    report["policies"] = {"partition": strict}
    for name, bundle in (("reference", reference), ("cpu_reference", cpu_reference)):
        if bundle is not None:
            report["policies"][name] = bundle["policy"]
    def save():
        path = args.output / "report.json"
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pending.replace(path)
    save()
    # Separate resident sessions keep the production replay and the packed scheduler independent.
    with open_resident_graphs(options, devices, weights, engram, memory, {},
                              prefill_slab_rows=prefill["moe_slab_rows"]) as graphs, record_hbm(memory, report, save):
        for number, length in enumerate(args.lengths):
            if number:
                graphs.reset()
            tokens, probe = prompts[length]
            request = dict(request_id=f"aligned-{length}", dp_rank=0, input_ids=tokens)
            prompt_hash = token_digest(request["input_ids"])
            anchor_name = "anchor-8k.pt" if length == 8192 else f"logits-{length}.pt"
            original = None
            if args.native_reference_dir is not None:
                original = load_reference(args.native_reference_dir / anchor_name,
                                          {**identity, "token_ids_sha256": prompt_hash, "graph_geometry": geometry},
                                          length=length)
            teacher = original or (reference if length == 8192 else None)
            if teacher is not None:
                native_tokens = teacher["logits"].argmax(dim=1).tolist()
                request["trace_token_ids"] = [*teacher.get("decode_input_ids", native_tokens[:-1]), native_tokens[-1]]
            path = args.output / (anchor_name if args.anchor_only else f"logits-{length}.pt")
            native_report = {}
            graphs.replay(tokenizer, request, memory, native_report, options=options, save_logits=path,
                          collect_routing=False, label=request["request_id"])
            bundle = torch.load(path, weights_only=True, map_location="cpu")
            baseline = bundle["logits"]
            if (baseline.shape != (8, C.FLASH.vocab_size) or not torch.isfinite(baseline).all()
                    or bundle["token_ids"] != baseline.argmax(dim=1).tolist()):
                raise ValueError(f"Invalid native logits at {length}")
            if (native_report["prefill_calls"] != math.ceil(length / chunk) or native_report["decode_calls"] != 7
                    or native_report["committed_positions"] != length + 7):
                raise ValueError(f"Incomplete Prefill/Decode replay at {length}")
            bundle["policy"] = {**identity, **strict, "reference": "native A3 graph", "input_length": length,
                                "token_ids_sha256": prompt_hash, "graph_geometry": geometry}
            bundle["decode_input_ids"] = native_report.get("decode_input_ids", bundle["token_ids"][:-1])
            torch.save(bundle, path)
            case = report["cases"][length] = dict(passed=False, aligned=native_report)
            if probe:
                case["retrieval"] = score_retrieval(tokenizer, bundle["token_ids"], bundle["decode_input_ids"], probe)
            if original is not None:
                case["original"] = compare_trace(baseline, bundle["decode_input_ids"], original)
            if length == 8192:
                if reference is not None:
                    case["reference"] = compare_trace(baseline, bundle["decode_input_ids"], reference)
                if cpu_reference is not None:
                    case["cpu_reference"] = compare_trace(baseline, bundle["decode_input_ids"], cpu_reference)
            save()
            if length == 8192 and args.repeat_8k:
                graphs.reset()
                repeat_path = args.output / "repeat-8192.pt"
                repeat_report = {}
                graphs.replay(tokenizer, request, memory, repeat_report, options=options, save_logits=repeat_path,
                              collect_routing=False, label="repeat-8192")
                repeat = torch.load(repeat_path, weights_only=True, map_location="cpu")
                case["repeat"] = compare_trace(repeat["logits"], repeat_report.get("decode_input_ids", repeat["token_ids"][:-1]), bundle)
                save()
            print(f"NATIVE length={length} committed={native_report['committed_positions']}", flush=True)
    report["native_hbm"] = report.pop("hbm")
    if args.anchor_only:
        for case in report["cases"].values():
            case["passed"] = True
        report["passed"] = True
        save()
        return
    memory = HbmSampler(devices)
    engram.history.clear()
    with open_packed_session(options, devices, weights, engram, memory, {}, request_slots=1) as session, \
            record_hbm(memory, report, save):
        for length in args.lengths:
            case = report["cases"][length]
            native = torch.load(args.output / f"logits-{length}.pt", weights_only=True, map_location="cpu")
            baseline = native["logits"]
            # A non-page-aligned, odd first cut exercises both cache wrap and ratio-two carry.
            first = max(1, min(chunk // 2 - 1, length - 1))
            memory.phase = f"shifted-{length}"
            shifted, case["shifted"] = run_partition(session, prompts[length][0], length, chunk, first,
                                                     f"shifted-{length}", trace=native["decode_input_ids"])
            case["partition"] = [compare_logits(a, b, strict) for a, b in zip(shifted, baseline, strict=True)]
            comparisons = ("partition", "repeat", "original") if "original" in case else (
                "partition", "repeat", "reference", "cpu_reference")
            case["acceptance_comparisons"] = list(comparisons)
            case["passed"] = all(r["passed"] for key in comparisons for r in case.get(key, []))
            save()
            print(f"PRECISION length={length} passed={case['passed']}", flush=True)
            if not all(row["passed"] for row in case["partition"]):
                torch.save(shifted, args.output / f"failed-shifted-{length}.pt")
    report["passed"] = all(case["passed"] for case in report["cases"].values())
    save()
    if not report["passed"]:
        raise RuntimeError(f"Full-vocabulary regression. See {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
