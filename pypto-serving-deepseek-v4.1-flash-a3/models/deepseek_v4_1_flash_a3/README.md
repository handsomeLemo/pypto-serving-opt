# DeepSeek V4.1 Flash A3

The default text-generation path runs two handwritten PyPTO programs on 16 A3
devices (DP4, TP4, EP16). Each program owns its layer schedule and calls the
phase-specific operators beside the forward entries. One request runs in one TP group.
All sixteen ranks participate in expert communication.

The model also supports DP8/TP2 and DP16/TP1 with EP16.
Select a topology when compiling both phases and when starting generation, for
example `--tp 2 --dp 8 --ep 16`. Each topology uses its own graph pair.
For contexts above 16,384 positions, each request slot retains enough sliding
window pages for a full Prefill chunk and its preceding visible keys. Compressed
and Indexer caches keep their original page maps for the complete history.

| | Prefill | Decode |
| --- | --- | --- |
| Distributed entry | `prefill_fwd.l3_prefill_fwd` binds rank-local slices and communication windows | `decode_fwd.l3_decode_fwd` binds Decode views, valid counts and windows |
| Per-rank schedule | `l2_prefill_fwd` iterates the requested layer range, normally 0 through 39 | `l2_decode_fwd` runs `decode_encoder` (0–19) and `decode_decoder` (20–39) |
| Attention | Explicit modes 0–5 select SWA, C2A full, C2A reuse, C1A reindex across history, C1A reindex using candidates, and C1A reuse | The encoder and decoder call Decode-specific SWA, C2A and C1A kernels |
| MoE | The compile-time MoE slab ranges from 64 to 2048 rows per TP rank. The graph routes to EP16, synchronizes dispatch and combine, and reuses its temporary slabs across rounds and layers | Graph-local expert dispatch and combine use the Decode valid counts and resident expert weights |
| Input | Prepared embedding and Engram rows, positions, page tables, weights and typed cache tensors | Hidden and pre-mix rows, metadata, weights and views of the same caches. Single-request generation compiles a 16-row input allocation per active rank. The general Decode artifact has 80 rows |

Each phase has its own rank loop. Each rank owns 24 routed experts. Both
phases share the W8A8 checkpoint bank and seven mutable allocations per rank:
window KV payload and scales, compressed KV payload and scales, index payload
and scales, and compressor state. Decode flattens the source and page axes as
views of the Prefill allocations. The final active Prefill row supplies the
first generated token. Each subsequent token takes one Decode call.

## Compile and run

From the `pypto-serving-deepseek-v4.1-flash-a3/` directory, compile into fresh directories. Prefill capacity
must be a multiple of 16 in 16..8192. Both phases need the same history
capacity, including reserved output positions. Pass the same checkpoint to both
compile commands and to generation. The 1017 ModelScope export uses native BF16
Q-A and KV input projections, dynamic INT8 Q-B and expert projections, and
group-32 E8M0 Engram scales. Its graphs record the projection dtype and RMSNorm epsilon.

For contexts above 16,384 tokens, set `--swa-chunk-capacity` on both compile
commands to size the sliding-window cache for a particular Prefill capacity.
For example, a 512-token graph uses five data pages per request slot at this
setting. The default is 8,192 tokens. The compressed KV and Indexer caches
retain the full requested history. Use a matched pair of artifacts for replay.

```bash
model=models.deepseek_v4_1_flash_a3
python -m "$model.prefill_fwd" --compile-only --checkpoint "$CHECKPOINT" --capacity 128 \
  --prefill-moe-slab-rows 128 --context-capacity 256 --prepare-windows \
  --output "$GRAPH_DIR/prefill"
python -m "$model.decode_fwd" --compile-only --checkpoint "$CHECKPOINT" \
  --decode-capacity 16 --context-capacity 256 --prepare-windows \
  --output "$GRAPH_DIR/decode"
```

Run generation in a 16-device allocation. The driver checks the artifact
manifests, loads the checkpoint once per session, and prepares the tensor
inputs for each call.

```bash
python -m "$model.generate" --checkpoint "$CHECKPOINT" --devices "$TASK_DEVICE" \
  --graph-dir "$GRAPH_DIR" --prefill-moe-slab-rows 128 \
  --tokens 42,43 --max-new-tokens 2 --ignore-eos \
  --output "$RUN_DIR"
```

Use `--prompt` for text or `--tokens-file` for a JSON array of token IDs.
Omit `--graph-dir` to compile both phases under a fresh `--output` directory.
Generation builds both programs with startup communication-window reservation. It
acquires the two 16-rank domains after loading the checkpoint and reports their
times in `window_reservation_seconds`. The first request then uses the retained
windows. For reusable generation artifacts, add `--prepare-windows` to both
`--compile-only` commands. Standalone compilation defaults to the tensor-only ABI.
`generation/tokens.json` holds the generated IDs. `--dump-logits` saves the
vocabulary vector for each emitted token.

For single-request greedy generation, the following switches are opt-in:

* `--sampled-id-only` reads the owner rank's sampled ID each step. Reference
  checks, cache audits and `--dump-logits` still read the full vocabulary.
* `--resident-decode-inputs` seeds all ranks on the first Decode step, then
  uploads only the active TP group's changing input spans.
* `--device-decode-step` enables both options above and advances positions and
  cache coordinates on the device. Compile Decode with this flag and
  `--prepare-windows --decode-capacity 16`, then pass the flag to `generate`.
  It requires DP4/TP4 and one request slot. Auto-compilation via `generate`
  selects the matching graph. Prefill uses the ordinary graph.
* With device positions enabled, `--single-token-host-rows` reuses CPU Engram
  history and stages one shared copy of the active ranks' token input prefix.

For the bundled 8192-token replay, build Prefill with `--capacity 8192`,
Decode with `--decode-capacity 16`, and both programs with
`--context-capacity 8200 --prepare-windows`. Prefill selects a 2048-row
MoE slab at this capacity. On TP1 the resident pair automatically uses a
2 GiB third ring. Run the compiled pair with

```bash
python -m "$model.prefill_fwd" --checkpoint "$CHECKPOINT" --devices "$TASK_DEVICE" \
  --runtime-dir "$GRAPH_DIR/prefill" --decode-runtime-dir "$GRAPH_DIR/decode" \
  --input-ids-json models/deepseek_v4_1_flash_a3/input_ids.json \
  --chunk-size 8192 --max-new-tokens 8 --ignore-eos --output "$RUN_DIR"
```

The default Prefill numerical check runs the layer-20 replay gather on one A3 device
for layer ranges starting at 0, 19 and 20. Run it with
`python -m models.deepseek_v4_1_flash_a3.prefill_fwd -d "$TASK_DEVICE"`
in a single-device allocation.

The [1122 long-context regression](https://github.com/Adelaide999/pypto-lib/commit/456f9858ce27d91769451c39fb864ba00cc6b20c)
reported the following results on DP4/TP4/EP16 with 512-token chunks and
repeating input IDs `[42, 43, 97, 681, 1024, 320, 419, 135]`. One request
processed the entire input with Prefill. A second processed the last input
token with Decode. At that position, upstream compared each phase's 129,280
logits with its saved output from the same checkpoint and input.

| Input tokens | Changed Prefill logits | Changed Decode logits | Prefill vs Decode relative L2, before and after | Top token in both phases |
| ---: | ---: | ---: | ---: | ---: |
| 32,770 | 0 | 0 | 8.15% | 97 |
| 1,048,576 | 0 | 0 | 47.20% | 104 |

## Packed request execution

Compile both phases with the same `--request-slots-per-dp` and
`--context-capacity`. DP4 with 32 slots per DP and `--decode-capacity 32`
supports 128 live requests in one Decode dispatch. Each TP rank can sample
up to 16 rows, so the scheduler assigns sampling to two ranks per DP for
32 requests. The token capacity bounds each dispatch on each DP owner.
By default the compressed KV and Indexer pools reserve a full context per
slot. To share a smaller fixed pool, pass the same `--history-pool-pages`
to both compilers. For example, `--context-capacity 1048576
--swa-chunk-capacity 8192 --request-slots-per-dp 8 --history-pool-pages 8192`
gives each DP owner 8192 history data pages per source across its eight slots.
A page covers 128 C1A rows. One request can use the entire pool. Additional
requests can use its free pages. The sliding window and compressor state
have their own per-slot storage.

Each dispatch acquires the pages needed for that step. On a history-pool
capacity error the caller can reschedule a smaller batch or release a
finished request and retry. Allocation checks cover every DP before
dispatch. Released pages become available after their device reset completes.

In a Python integration, select the checkpoint and topology before importing
the model kernels or constructing the resident weights. The command-line entry
points do this when given the checkpoint path.

```python
from models.deepseek_v4_1_flash_a3.topology import configure

configure(tp=4, checkpoint=checkpoint_path)
```

Use `packed.open_packed_session` with a matched graph pair, the resident
checkpoint weights and HostEngram. One worker thread owns the session.
The caller chooses the phase, DP owners and request set for each dispatch.

```python
a = session.admit("a", dp=0, prompt_length=3)
b = session.admit("b", dp=0, prompt_length=2)
first = session.advance_batch("prefill", [(a, [11, 12]), (b, [21, 22])])
tail = session.advance_batch("prefill", [(a, [13])])
next_rows = session.advance_batch("decode", [
    (b, [int(first[b].argmax())]), (a, [int(tail[a].argmax())]),
])
session.release(a)
session.release(b)
```

Outputs are full-vocabulary logits keyed by the session-local handle.
An intermediate prompt chunk yields no logits for that request. Omitted
requests retain their pages and history. Release a finished or cancelled
request after its dispatch returns. Reusing its ID creates a new handle.
After a device or reset failure, close the session.

For B1 precision checks use `python -m models.deepseek_v4_1_flash_a3.verify_long_context`
with `--graphs`, `--checkpoint`, a fresh `--output` directory and
`--reference-8k` pointing at a frozen 8K reference directory. The default
inputs are 8192, 131072, 307200 and 1048568 tokens, with eight generated
tokens per request. The verifier compares all vocabulary logits across
different chunk boundaries, including an odd first cut and the transition
to Decode. A native 8200-context graph can provide a separate 8K regression
anchor via `--lengths 8192 --anchor-only`. To check both references in a
single run, pass the saved native anchor to `--reference-8k` and the
frozen `reference.py` directory to `--cpu-reference-8k`. The report records
both policies and flags steps that consumed different input histories.
Use `--anchor-only` with the original graph pair to freeze all requested
lengths. On the candidate, pass `--native-reference-dir ORIGINAL_OUTPUT`.
The verifier checks the actual token IDs, checkpoint and graph geometry
before replaying the original Decode inputs. It checks each of the eight
full-vocabulary vectors for the same greedy token, relative L2 up to 1%,
and cosine similarity of at least 0.9999. The report retains optional 8K
CPU and short-graph measurements alongside the matched-original regression.
The 1M case uses 1,048,568 prompt tokens and reserves eight output positions.
Pass `--retrieval-probe` to both original and candidate runs to exercise long
inputs with individually numbered records. Three facts appear near the
beginning, middle and end. The final question asks for all three digits.
Each aligned run reports the expected answer, token offsets and observed
greedy answer. Compare that retrieval result with the original model's
answer alongside the per-step numerical checks. The 8K fixture stays
compatible with the frozen reference.
For already saved runs, `python -m models.deepseek_v4_1_flash_a3.compare_native_replays
--original ORIGINAL_OUTPUT --candidate CANDIDATE_OUTPUT --lengths 131072 307200 1048568
--output comparison.json` runs the comparison on the host. When two greedy
traces diverge it identifies the first change and flags later steps with
different histories. Use the native reference directory to replay that length
with identical Decode inputs.
For an eight-slot graph,
`verify_packed_history` compares mixed B4/B16/B32 requests to isolated runs.
With 32-slot graphs, pass `--request-slots 32 --batches 32 64 128`.
Use `--prompt-lengths` to select mixed lengths that fit the compiled context.

## Packed Prefill Indexer

The Indexer groups requests by how many compressed keys are visible to their
queries (up to 16K, up to 32K, or longer). Contiguous request rows share the
original tensors. Interleaved rows are gathered per request, and the selected
indices are written back in input order. Up to four queries can share a decoded
key panel.

Beyond 32K keys, the Indexer streams 16K-key bands. Decoding the next band can
overlap scoring the current one. Each band updates the Top-512 keys and, for
C1A, the best 2,048 eight-key candidate blocks. Selection excludes invalid
pages and keys beyond each query's visible history. C1A reindex can rescore
just the candidate pool. C2A maps up to 512 visible keys directly.

From the serving package directory, run the request-local Torch comparison
with the A3 simulator. It compares physical indices, candidate IDs and counts
exactly. The attention case also checks the sparse-attention output. For a
single allocated A3 device, replace `--sim` with `--device "$TASK_DEVICE"`.

```bash
python -m models.deepseek_v4_1_flash_a3.validate_prefill_indexer --case interleaved --sim
python -m models.deepseek_v4_1_flash_a3.validate_prefill_indexer --case published-interleaved --attention --sim
python -m models.deepseek_v4_1_flash_a3.validate_prefill_indexer --case band-ties --sim
```

## Source files

- `prefill_fwd.py` and `decode_fwd.py` own the phase schedules. The adjacent
  kernels implement projections, attention, Indexer, mHC, Engram and MoE.
- `driver.py` builds both graphs and verifies the manifests. `generation.py`
  and `replay.py` keep the weights, caches and communication windows resident.
- `config.py` defines the topology and geometry. `weights.py`, `host.py` and
  `utils.py` load the checkpoint and prepare the tensors passed to the graphs.

Run the CPU regression tests from the serving package directory with
`python -m pytest -q tests`.

See the [module map](MODULE_ALIGNMENT.md) for kernel ownership and the
[upstream fixed-trace guide](https://github.com/hw-native-sys/pypto-lib/blob/ea58359d7b2f1fd62960b9fba702af1e2ff93aa0/docs/models/deepseek_v4_1_flash_a3/accuracy.md) for the comparison tooling in PyPTO-Lib.
