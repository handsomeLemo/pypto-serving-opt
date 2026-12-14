"""Compare mixed-length DP4 packed requests with isolated, teacher-forced inference."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

if __name__ == "__main__":
    from .topology import configure_cli
    configure_cli(sys.argv[1:])

from . import config as C
from .driver import load_manifest
from .engram import HostEngram
from .generation import HbmSampler
from .packed import open_packed_session
from .reference import compare_logits
from .verify_long_context import record_hbm, run_partition
from .weights import Checkpoint, ResidentWeights


def compare_batch(session, batch, prompts, references, chunk):
    """Interleave requests through noncontiguous pages and sample eight steps per request."""
    handles, ids, pos, logits = [], [], [], []
    kinds = list(prompts)
    for i in range(batch):
        kind = kinds[(i // C.DP_SIZE + i % C.DP_SIZE) % len(kinds)]
        handles.append(session.admit(f"b{batch}-{i}", i % C.DP_SIZE, len(prompts[kind])))
        ids.append(kind)
        pos.append(0)
        logits.append([])

    prefill_calls = 0
    while True:
        remaining = [chunk] * C.DP_SIZE
        live = [0] * C.DP_SIZE
        for i, handle in enumerate(handles):
            if pos[i] < len(prompts[ids[i]]):
                live[handle.dp] += 1
        queries = []
        for i, handle in enumerate(handles):
            prompt = prompts[ids[i]]
            if pos[i] == len(prompt):
                continue
            # An odd first wave crosses compressor/page boundaries. Redistribute the
            # subsequent token budget as shorter requests finish.
            fair_share = max(1, remaining[handle.dp] // live[handle.dp])
            count = min(1025 if pos[i] == 0 else chunk, fair_share, remaining[handle.dp], len(prompt) - pos[i])
            live[handle.dp] -= 1
            if count:
                queries.append((handle, prompt[pos[i]:pos[i] + count]))
                pos[i] += count
                remaining[handle.dp] -= count
        if not queries:
            break
        result = session.advance_batch("prefill", queries)
        prefill_calls += 1
        for i, handle in enumerate(handles):
            if handle in result:
                if pos[i] != len(prompts[ids[i]]) or logits[i]:
                    raise RuntimeError("Misattributed packed Prefill logits")
                logits[i].append(result[handle])

    for step in range(7):
        outputs = session.advance_batch("decode", [
            (handle, [int(references[ids[i]][step].argmax())]) for i, handle in enumerate(handles)
        ])
        for i, handle in enumerate(handles):
            logits[i].append(outputs[handle])
    metrics = []
    for i, handle in enumerate(handles):
        rows = [compare_logits(a, b, {"relative_l2_max": 0.01, "cosine_min": 0.9999})
                for a, b in zip(logits[i], references[ids[i]], strict=True)]
        metrics.append(dict(dp=handle.dp, slot=handle.slot, input_length=ids[i],
                            passed=all(row["passed"] for row in rows),
                            relative_l2_max=max(row["relative_l2"] for row in rows),
                            cosine_min=min(row["cosine"] for row in rows),
                            greedy_matches=sum(row["token_id"] == row["reference_token_id"] for row in rows)))
        session.release(handle)
    return dict(passed=all(item["passed"] for item in metrics), prefill_calls=prefill_calls,
                decode_calls=7, requests=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", default=os.environ.get("TASK_DEVICE"))
    parser.add_argument("--request-slots", type=int, default=8)
    parser.add_argument("--batches", type=int, nargs="+", default=(4, 16, 32))
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=(131073, 129, 2048, 513))
    args = parser.parse_args()
    manifest = load_manifest(args.graphs / "prefill", mode="prefill", request_slots=args.request_slots)
    devices = list(map(int, args.devices.split(",")))
    if len(devices) != 16 or len(set(devices)) != 16 or C.DP_SIZE != 4:
        parser.error("The packed regression needs 16 devices in DP4")
    if any(not 1 <= batch <= args.request_slots * C.DP_SIZE for batch in args.batches):
        parser.error("Each batch must fit --request-slots across the four DP groups")
    decode = load_manifest(args.graphs / "decode", mode="decode", request_slots=args.request_slots)
    if any(batch > C.DP_SIZE * decode["capacity"] for batch in args.batches):
        parser.error("Each batch must fit the Decode graph token capacity")
    capacity, context = manifest["capacity"], manifest["history_capacity"]
    if any(not 1 <= length <= context - 7 for length in args.prompt_lengths):
        parser.error("Each prompt and seven Decode steps must fit the graph context")
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = Checkpoint(args.checkpoint)
    weights = ResidentWeights(checkpoint)
    engram = HostEngram(checkpoint, Tokenizer.from_file(str(checkpoint.root / "tokenizer.json")))
    options = SimpleNamespace(runtime_dir=args.graphs / "prefill", decode_runtime_dir=args.graphs / "decode",
                              capacity=capacity, decode_capacity=decode["capacity"], context_capacity=context, max_new_tokens=8,
                              profile_all_steps=None)
    seed = json.loads(Path(__file__).with_name("input_ids.json").read_bytes())["input_ids"]
    lengths = args.prompt_lengths
    prompts = {length: (seed[offset:] + seed[:offset]) * (length // len(seed) + 1)
               for offset, length in enumerate(lengths)}
    prompts = {length: tokens[:length] for length, tokens in prompts.items()}
    report = dict(checkpoint_identity=checkpoint.identity, context=context, history_pool_pages=manifest["history_pool_pages"],
                  request_slots_per_dp=args.request_slots, isolated={}, batches={}, passed=False)
    def save():
        path = args.output / "report.json"
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pending.replace(path)
    save()
    memory = HbmSampler(devices)
    with open_packed_session(options, devices, weights, engram, memory, {}, request_slots=args.request_slots) as session, \
            record_hbm(memory, report, save):
        references = {}
        for length, tokens in prompts.items():
            memory.phase = f"single-{length}"
            references[length], report["isolated"][length] = run_partition(
                session, tokens, length, capacity, capacity, f"single-{length}"
            )
            save()
        for batch in args.batches:
            memory.phase = f"batch-{batch}"
            start = time.monotonic()
            outcome = compare_batch(session, batch, prompts, references, capacity)
            outcome["seconds"] = time.monotonic() - start
            report["batches"][batch] = outcome
            save()
            print(f"PACKED batch={batch} passed={outcome['passed']}", flush=True)
    report["passed"] = all(outcome["passed"] for outcome in report["batches"].values())
    save()
    if not report["passed"]:
        raise RuntimeError(f"Packed precision regression. See {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
