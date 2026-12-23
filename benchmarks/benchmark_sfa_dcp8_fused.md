# Validate DCP8 BF16 followers with HCCL and mode-3 SFA

[benchmark_sfa_dcp8_fused.py](benchmark_sfa_dcp8_fused.py) runs eight processes on eight NPUs on one node. It compares two consecutive followers against a separate full-page reference for each layer. It uses the installed worker's cache-write and gather hooks, real HCCL collectives and the native sparse flash attention operator.

The benchmark supplies projected queries, sharded KV, indexer TopK and metadata. It skips model initialization and begins immediately after the cache write. It sets the on-demand flag on each synthetic layer. It does not execute the indexer computation, projections, actual cache writes, attention output merge, model forward or serving engine. Measure overlap with the indexer, model accuracy, time to first token and throughput in separate end-to-end runs.

## Prepare and launch

Follow the [standalone build and wheel instructions](../csrc/attention/sfa_dcp_on_demand/standalone/README.md) to enable **all four** DCP8 operators and install the complete native wheel. Use matching vLLM, PyTorch, torch_npu, Ascend Triton, CANN and driver versions on a supported Ascend910_9382 or Ascend910_9391 system. Reserve eight idle devices with several GiB of free memory each. The long cases keep two source caches, the full reference, restored pages and collective buffers in memory.

Use fresh worker processes and keep source directories off the Python import path. From the repository root, save the absolute script path before changing directories.

```bash
script="$PWD/benchmarks/benchmark_sfa_dcp8_fused.py"
run=$(mktemp -d)
(
    cd "$run" || exit 1
    torchrun --standalone --nproc-per-node=8 "$script" \
        --cases causal mixed long_bs8 --layout layerwise --validate-only
)
```

For timings, omit `--validate-only`. Each timed run repeats validation first. Use a fresh launch for each layout.

```bash
(
    cd "$run" || exit 1
    torchrun --standalone --nproc-per-node=8 "$script" \
        --cases causal mixed long_bs5 long_bs8 --layout contiguous \
        --warmup 1 --iters 3 --rounds 3
)
```

The benchmark requires the installed wheel's Python modules, manifest, two shared libraries and native SFA operator. It checks matching manifest digests across ranks and requires an empty DCP8 operator namespace before the first case. The first eligible follower selects the provider and loads the package through the worker's normal dispatch path. There is no library path override. Missing operators, incompatible layouts, fallback execution, registration conflicts and unsuccessful validation fail the run. The normal worker can still use its usual fallback when optional acceleration is unavailable.

## Workloads

Every case uses prefill requests, 64 query heads, one KV head, 128 rows per page, BF16 fields of width 512 and 64, and INT32 TopK with 2048 entries. The default `layerwise` layout puts the two fields in one allocation with a nonzero offset and an extra 32 bytes per page. The `contiguous` layout uses separate dense allocations.

| Case | Batch | What it covers |
| --- | ---: | --- |
| `causal` | 3 | Short causal suffixes crossing page and stripe boundaries |
| `mixed` | 8 | Variable prefill lengths, including one-token chunks, unaligned pages and shared prefixes |
| `long_bs5` | 5 | Up to 524288 history tokens with rank-specific history sampling |
| `long_bs8` | 8 | Up to 524288 history tokens with overlapping rank selections from a shared pool |

The default cases are `causal mixed long_bs8`. The mixed-length workload contains no decode requests. The rank-specific generators use sorted unique visible tokens including the newest token and right-pad each short row with `-1`. The physical page allocation is fragmented, and long enough requests share their first complete stripe.

Three extra query rows each repeat a distinct positive token index. If the final request has length `L`, these rows point at `L`, `L + 1` and `L + 2` in its allocated final stripe. Every such slot must be absent from the local reference mask and the eight-rank union. Incorrectly accepting even one padded row would change the expected mask. Each rank's `stale_queries` record lists the logical token, owner, compact row, physical slot, both reference bits and the observed bits before and after the mask MAX. All four bits must be zero. SFA receives only live queries.

## Read the results

Rank zero emits JSON records with a `section` field. Save the process exit status and require the final `complete` record with `status=passed`. The `start` record includes the installed version, plugin digests, build identity and arguments. Each `validation` record includes the request lengths, owner counts, padded capacity and observations from every rank.

The first validation pass observes successful PyTorch dispatcher calls and forwards the worker's collectives to HCCL. Each rank must see the following sequence for one case.

| Route | Calls in submission order |
| --- | --- |
| Full reference for each KV image | One asynchronous full-page AllGather |
| First follower | `mark_`, INT8 MAX AllReduce, `slots_`, `pack_`, asynchronous AllGather, `scatter_` |
| Second follower | `pack_`, asynchronous AllGather, `scatter_` |

Each follower issues one AllGather covering the whole batch. The second follower reuses the first plan and sends a different layer's KV. The full references use a separate metadata context to avoid invalidating the shared plan. Auxiliary collectives for manifest comparison, the independent mask oracle and result reporting are outside the observed worker calls. Each layer reports `operators`, `events` and the input and output byte counts of its KV AllGather. The `triggered_registration` flag must be true only for the first follower of the first case on each rank. Start a fresh run for a different cold case.

The CPU oracle derives row owners from the original page allocation. An auxiliary AllGather combines the local oracles before validation. The benchmark checks the local mask and the MAX result, physical and destination slots including `-1` tails, both field-major wire planes, every selected restored row and zero bytes in every padding tail. Unselected restored rows are outside the read set. The native SFA calls use identical query, TopK and page table inputs, `TND` queries, `PA_BSND` KV, `sparse_mode=3` and `attention_mode=2`. Outputs must be finite. Any unequal BF16 encoding, including a signed-zero difference, fails the run. The JSON includes mismatch counts and maximum absolute differences per layer and rank.

The second validation pass runs even with `--validate-only`. It clears the shared plan and query cache, then submits first-follower transport, SFA, second-follower transport and SFA in sequence. It retains both device outputs before comparing either with the matching full-page reference from the first pass. The worker's normal AllGather waits and first-plan owner count readback remain in place. The benchmark adds no dispatcher tracing, mask copies, payload inspections, device synchronization or output readback between those calls. This pass exercises the two-layer sequence without the extra synchronization from the first pass.

Each layer reports `mode3_sfa` for the instrumented pass and `mode3_sfa_consecutive` for the second pass. Both all-rank mismatch totals must be zero. Operator counts and collective traces cover only the instrumented pass. Neither validation pass contributes to the timing samples.

The selected KV, owner imbalance padding and alignment padding byte counts sum to one follower's gathered output size on each rank. Each owner contributes one eighth of that size. The mask byte count is the input size per rank for the first follower's MAX. These are logical tensor sizes. HCCL may choose different physical links and algorithms. Hardware counters are needed to measure HCCS traffic.

## Timing scope

Validation instrumentation is disabled during timing. Each round warms each phase, synchronizes the ranks and NPUs, then measures wall time for the requested iterations through final device synchronization. The phase order rotates between rounds. `round_max_rank_mean_ms` is the maximum across ranks of each rank's mean milliseconds per call. `median_ms` is the median of those round values.

- `hccl_mask_max`, `hccl_full_allgather` and `hccl_sparse_allgather` isolate the matching HCCL tensor sizes with preallocated buffers. The AllGather phases include the wait.
- `full_pages`, `first_follower` and `reused_follower` measure the post-write hooks through contiguous KV fields. The first follower rebuilds the plan for every iteration. The reused follower receives a plan prepared before timing. Registration and initial validation are excluded.
- Phases ending in `_with_sfa` also run the native attention operator on the returned fields. These measurements cover the indicated KV and SFA work only.

## CPU checks

From the repository root, the following tests exercise the generators, stale slots across eight CPU masks, plugin requirements, slot and payload verification, the two-layer call order and BF16 comparison. They require PyTorch and pytest. They do not execute the worker, HCCL or NPU operators.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 python -B -m pytest --noconftest -p no:cacheprovider -q \
    tests/ut/attention/test_benchmark_sfa_dcp8_fused.py
```
