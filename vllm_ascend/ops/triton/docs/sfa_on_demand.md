# SFA DCP prefill TopK union, KV packing and scatter

## Description

- **Function** — Transport the main KV rows selected across the entire DCP batch to layers that reuse a replicated indexer's TopK. The [SFA DCP backend](../../../attention/context_parallel/sfa_cp.py) starts the ordinary asynchronous page AllGather for the indexer layer. The first eligible follower builds a [shared address plan](../../../attention/context_parallel/sfa_dcp_on_demand.py). Every eligible follower packs its own KV, issues one asynchronous AllGather and scatters the result into the original compact page layout. SFA uses the original TopK, table, lengths and sparse mode 3.
- **Formula** — Let `B` be the operator page size, `D` the DCP size, `A` the compact pages per owner and `L = A * B`. For token `x` of request `r`, the compact slot is `s = table[r, x // B] * B + x % B`. The owner is `d = s // L` and the local row is `i = s % L`. For the global binary mask `M`, let `P[d,i] = sum(M[d,0:i+1])` and `N = max(P[:,L-1])`. The common send capacity `R` includes padding as defined below. A hit at `s` is sent from physical slot `ids[i // B] * B + i % B` on rank `d`. The receiver scatters row `d * R + P[d,i] - 1` to slot `s`.
- **Algorithm flow**
    1. For zero-based query row `t` in request `r`, the planner computes the right-aligned causal length `V = seq_lens[r] - cum_query_lens[r] + t + 1`. Padded rows have `V = 0`. A single request uses request ID zero and checks both the request end and the actual token count. Multiple requests use `searchsorted` to skip empty requests.
    2. [`mark_hits_into_scratch`](../dcp/sfa_on_demand.py) uses the [optional Ascend C marker](#transfer-layouts) on eligible DCP8 inputs. The Triton implementation stages table rows up to 8192 columns wide in the unified buffer (UB). It bitcasts page IDs through FP32 for the gather. Wider rows use masked loads from the requested columns. Both paths map invalid, invisible and padded candidates to a private sentinel at `D*L`.
    3. The Ascend C marker accumulates hits per request in each core's UB and merges them into scratch with atomic INT32 MAX. The Triton path spreads writes to repeated slots by reordering the indices within each batch. It uses atomic `index_add_` with unit increments for every candidate, including the sentinel. It clamps counts to one at the end and before any batch that could overflow INT32, allowing for one pre-existing hit per slot. The [batching rules](#candidate-batching) use only the input shape.
    4. Each rank contributes `D*L` bytes to one INT8 MAX AllReduce per plan. With a compatible DCP8 compactor, `binary_tile_prefix` sums up to 2048 reduced bytes per tile, masking the final tile at the owner boundary. The ordinary Triton path restores the mask to INT32 and `tile_prefix` sums each tile of `U = min(B, 512)` rows. Both compute inclusive INT32 counts across tiles within each owner. The PyTorch fallback computes a per-row prefix for `searchsorted`. The planner reads the final column once to obtain all `D` live counts and size the AllGather. A full owner makes `R = L`. An empty union makes `R = 1`.
    5. In `hits_to_slots`, successive prefix counts delimit each tile's contiguous output interval. Empty tiles skip the write. Full tiles use consecutive offsets. For partial tiles, the Ascend C compactor selects offsets in order with `GatherMask` and the Triton fallback sorts hit offsets ahead of a sentinel. Both write just the live rows. Only local nonempty tiles read physical page IDs. Both slot vectors start at `-1`.
    6. Each follower packs its own KV, zeroes padding and issues one asynchronous AllGather for the entire batch. The first field-major transfer can prepare scatter indices while AllGather is in flight. After the wait, the follower restores only live rows into fresh contiguous fields. A single packed field is zeroed first because [A3 QSFA](../../../../csrc/attention/kv_quant_sparse_flash_attention_vllm/op_host/kv_quant_sparse_flash_attention_vllm_tiling.cpp) can preprocess every physical row. Split fields leave unselected rows uninitialized and are valid only for the corresponding TopK and metadata.
- **Supported modes** — Eager prefill-only SFA with a replicated indexer, DCP size greater than one and PCP size one. Each DCP group forms its own union. Data-parallel replicas do not exchange selections. Decode, mixed prefill/decode batches, speculative decoding, MTP, sharded indexers, NoPE, TurboQuant, full-graph replay and stream capture retain their existing paths. The Triton wrappers apply the same layout checks on Atlas A2, Atlas A3 and 950PR & 950DT Products. Eligible followers can build a plan in PyTorch when Triton is unavailable or the layout fails `can_use_triton`.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `topk_indices` | Input | Logical token indices for `T` query rows, shape `[T,K]` or `[T,1,K]` | INT32 | ND, unit column stride |
| `request_ids` | Input | Request for every query, shape `[T]` | INT32 | ND, contiguous |
| `visible_lens` | Input | Right-aligned visible lengths, shape `[T]` | INT32 | ND, contiguous |
| `kv_gather_block_table` | Input | Compact page IDs in owner order, shape `[requests,columns]` | INT32 | ND, unit column stride |
| `block_size` | Attribute | Tokens `B` per operator page | int | scalar |
| `mask` | Input/output | Binary `[D,L]`, initialized to zero for a fresh plan. Marking preserves existing hits. Slot construction reads the global union. | INT32 for marking and ordinary slots, INT8 for DCP8 tile counts and slots | ND, contiguous |
| `scratch` | Input/output | Flat `[D*L+1]` storage for `mark_hits_into_scratch`. The final entry is reserved for invalid candidates. | INT32 | ND, contiguous |
| `prefix` | Output/input | Inclusive counts from `tile_prefix`, shape `[D,L/U]`, or `binary_tile_prefix`, shape `[8,ceil(L/2048)]`. `hits_to_slots` also accepts per-row counts `[D,L]`. | INT32 | ND, contiguous |
| `owner_counts` | Plan attribute | Live counts before padding, one entry per owner | tuple of int | Host |
| `ids` | Input | This owner's physical page IDs, shape `[A]` | INT32 or INT64 | ND, contiguous |
| `dcp_rank` | Attribute | Local owner in `[0,D)` | int | scalar |
| `rows_per_rank` | Attribute | Common send capacity `R` | int | scalar |
| `local_slots` | Output/input | Physical slots or `-1` for padding, shape `[R]` | INT64 | ND, contiguous |
| `dest_slots` | Output/input | Compact destinations or `-1` for padding, shape `[D*R]` | INT32 | ND, contiguous |
| `num_pages` | Attribute | Compact page count `D*A` | int | scalar |
| `kv_cache` | Input | One packed or two matching fields, each `[pages,B,H,C]` | BF16, FP16, INT8, UINT8, FP8 E4M3FN or E5M2 | PA_BSND, unit feature stride |
| `out` | Optional output | Keyword-only send buffer for `pack_kv`, shape `[capacity,H,sum(C)]` with `capacity >= R` | Same as cache | ND, contiguous |
| Packed KV | Output | Send buffer, shape `[R,H,sum(C)]` | Same as cache | ND, contiguous |
| `gathered` | Input | Receive buffer in rank order, shape `[D*R,H,sum(C)]` | Same as cache | ND, contiguous |
| `split_sizes` | Attribute | Width `C` of each field in input order | tuple of int | N/A |
| Scattered KV | Output | One tensor per field, each `[D*A,B,H,C]` | Same as cache | PA_BSND, contiguous |

## Constraints

- On NPU with `D = 8`, `B = 128` and `N >= 16384`, the planner aligns HCCL sends to whole pages with `R = min(L, ceil(N / 128) * 128)`. Otherwise `R = max(1, N)`. Alignment adds at most 127 padding rows per rank and leaves full owners unchanged. For example, 33,054 hits on the busiest rank require 33,152 rows per sender. The 98 extra rows have `-1` slots and zero KV bytes. Alignment changes neither the selected rows nor the collective sequence.
- All tensors reside on the same NPU. Request IDs are in range even for padded queries. Compact IDs fit in `[0,D*A)` and physical IDs in `[0,pages)`. The original indexer must produce valid causal token indices and negative padding. Marking ignores negative indices and out-of-range table addresses. It preserves any addressable nonnegative candidate in the causal column prefix because the [arch35 reader](../../../../csrc/attention/sparse_flash_attention_vllm/op_kernel/arch35/sparse_flash_attention_vllm_service_vector_mla.h) can use that value directly. For odd `V < K`, the [arch22 reader](../../../../csrc/attention/sparse_flash_attention_vllm/op_kernel/arch22/sparse_flash_attention_vllm_service_vector_mla.h) also examines the partner column `V` and checks its token against `V`. Marking includes that partner when `0 <= token < V`. A negative candidate does not truncate marking of other columns.
- Triton requires `1 <= K <= 4096`, a positive power-of-two `B`, `0 < D*L <= 2^31 - 1` and `1 <= C <= 1024` per field. Each nonnegative destination occurs once. The standalone copy wrappers accept multiple heads. Both fields must share dtype and leading dimensions. The production backend requires `H = 1` and either split BF16/FP16 fields or a single packed INT8/FP8 field.
- Both marking interfaces preserve earlier hits. The planner uses `mark_hits_into_scratch(..., scratch)` and excludes the last entry from reduction and prefix sums. Callers with a standalone two-dimensional mask use `mark_hits(..., mask)`, which copies the mask to temporary storage with a sentinel and copies back only the dictionary entries.
- Grids are capped at the vector-core count. Marking uses power-of-two candidate tiles of 32 to 1024 lanes and up to four chunks per query. Table preload width, prefix layout, page shifts, copy direction, field widths, head count and tile geometry specialize the kernels. Counts and lengths are runtime arguments, although a new size can select another tile. Pointer dtype, alignment and stride classes can also change the lazy JIT variants.

### Candidate batching

Both Triton entry points, `mark_hits` and `mark_hits_into_scratch`, use the same batching rules at every DCP size. Let `W` be the width after rounding each query row up to a whole number of candidate tiles. The marker chooses the batch size from `T * W`, including padding, without reading any device values. Each index already identifies its compact slot, so a permutation may cross row and request boundaries.

| Padded candidate count | Query rows per kernel launch, capped by remaining rows | Maximum combined size of indices, reordered indices and unit increments |
| --- | --- | --- |
| Below `2^22` | `floor(2^20 / W)` | 12 MiB |
| At least `2^22` | `ceil(2^22 / W)` | 48 MiB + 16 KiB |

For each complete group of 4,194,304 indices in a launch, the marker interleaves eight equal stretches. It views the group as `[8,128,32,128]`, permutes the axes to `[1,3,0,2]` and flattens the result. Each output column combines eight runs of 32 entries from distant parts of the input. The kernel always emits whole rows. With `W = 3072`, the last row contributes 2,048 extra indices beyond the group. These stay in order and add 8 KiB each to the index and increment vectors.

In smaller launches, including the last short launch of a large input, the marker transposes each complete 32,768-entry window from `[256,128]` to `[128,256]`. It leaves the final partial window in order. The table counts only the three INT32 vectors. The `D*L+1` scratch entries, the input tensors and the backend's internal allocations are separate.

### Transfer layouts

`prepare_on_demand_kv` sets `transfer.field_major` for NPU DCP8 plans with owner counts, a local rank, one KV head and two BF16 fields of widths 512 and 64, in that order. Each sender's `[R,1,576]` buffer contains a contiguous `[R,512]` plane followed by a contiguous `[R,64]` plane. Both planes have their own zero-padded tail. All ranks use this layout regardless of page size, local strides, selection density or available kernels.

On Ascend910_9382 and Ascend910_9391 the first eligible DCP8 follower can register the [optional Ascend C build](../../../../csrc/attention/sfa_dcp_on_demand/standalone/README.md) under `vllm_ascend/attention/context_parallel/_dcp8_fused/`. The [worker loader](../../../attention/context_parallel/dcp8_fused.py) checks the selected device and matches the build manifest against torch, torch_npu, C++ ABI, CANN, ACL, driver and SoC before loading. It rejects preloaded DCP8 libraries or conflicting registrations and verifies the mapped paths, file identities and SHA256 of both libraries on first use. Use a target-local build for CANN 9.1.x or 9.3.x. The package can omit the entire directory. Each kernel is optional. The default standalone build includes only scatter.

The worker selects the optional planner provider only for BF16 DCP8 field-major transfers with 128-row pages. `torch.ops.dcp8_fused.mark_` consumes the INT32 TopK, request IDs, visible lengths, compact table and 32-byte-aligned scratch with a final sentinel. The marker accepts 1–6144 ND table columns. Wider tables use Triton.

The Ascend C marker normally uses INT32 through 328 columns, binary FP16 for 329–384 and a bitmap for 385–6144. At up to 384 columns, `K` of 1024, 2048 or 4096 can also select the bitmap when `T * K >= 4 * (blocks + requests - 1) * max(4096, 128 * columns)`. The launch uses `blocks = min(T, vector core count)` and `requests` counts table rows. This heuristic still needs device measurements to establish when filtering saves time. It changes only per-core storage and processing. The communication protocol and selected slots stay the same.

For those three widths the bitmap filters previous hits from fully visible batches of 2048 or 4096 candidates within the current request. Other batches use per-row insertion. A one-byte summary per page lets the marker skip empty 16-page groups. Eight hit pages share a write only after the kernel verifies that all compact IDs are in range and have a constant positive stride supported by the transfer. Sparse, irregular, shared and partial groups can use individual page writes. Unused invalid table entries leave the sentinel unchanged.

The verified `torch.ops.dcp8_fused.slots_` overload accepts the mask, inclusive prefix, physical page IDs, local rank, two slot outputs initialized to -1 and an optional `tile_rows` argument. The default of 128 uses the INT32 mask and page prefix and remains compatible with older six-argument plugins. At 2048 it reads the reduced INT8 mask directly. Each local tile prepares up to 16 INT64 physical page bases. Vector gathers select the two 32-bit words of each base and add the row offset to its low word. The seven low bits of every base are zero, so the addition cannot carry into its high word. The operator writes only live rows. Ordinary wrappers and incompatible layouts continue to use Triton. All variants keep the same mask MAX, owner counts, padded wire and KV collective.

`torch.ops.dcp8_fused.pack_` takes the two BF16 fields, INT64 physical slots, the local live count and a disjoint ND send buffer. It reads both fields and zeroes both padding tails in one launch. The operator requires a power-of-two page size, dense rows, and 32-byte alignment of each payload and page pitch. Source storage can be ND or contiguous NCHW. Shared Layerwise views keep their storage offsets and independent page pitches, including gaps that are fractional multiples of a row. All slot calculations and cache offsets retain 64-bit precision.

When fused packing is unavailable, contiguous fields use `index_select(out=...)` on the live rows. For dense rows separated by whole-row page gaps, the page pitch in rows is `p = stride(0) / C`, with `p >= B`. The sender maps each live physical slot `s` to `s + floor(s / B) * (p - B)` and selects directly into the send plane. The source view preserves the storage offset and ends at the last logical row of the last page. Fractional row gaps between pages, gaps within a page or strided features use explicit page and row indices in chunks of at most 16,384 rows.

`torch.ops.dcp8_fused.scatter_` takes the field-major receive tensor, global INT32 destinations and two disjoint, contiguous BF16 output views. The payload must be 32-byte aligned. Physical storage must be ND, and the compact row count must fit in signed INT32. The kernel restores both fields on the consuming stream and skips negative slots, including an entirely empty owner. It needs no owner-relative indices or RoPE concatenation. Registration and storage checks are local to the worker and independent for pack and scatter. Errors from an operator invocation propagate to the caller.

If the extension is absent or the layout is unsupported, `transfer.scatter` restores the 512-wide main field one owner at a time using only live rows. The registered `torch.ops._C_ascend.npu_scatter_nd_update_sk` operator takes owner-relative INT32 indices, widened to INT64 if the owner's largest field exceeds `2^31 - 1` elements. When the operator is unregistered, `index_copy_` uses INT64 indices with the same wire layout.

The 64-wide RoPE field uses one SK call across all owners when SK is registered, at least two owners have hits, the destinations are INT32, and both the per-owner main plane and the entire RoPE plane fit within `2^31 - 1` elements. The live BF16 RoPE values must also fit in 32 MiB (262,144 rows). Each follower concatenates only the live prefixes in rank order and scatters them with global indices. Otherwise RoPE follows the per-owner main field path. Neither path changes the AllGather.

Other transfers use row-major packing. The standalone `pack_on_demand_kv` and `scatter_on_demand_kv` helpers always use this layout. Triton's `pack_kv(kv_cache, local_slots, out=...)` writes and returns the first `local_slots.numel()` rows of a disjoint buffer, leaving extra rows untouched. Omitting `out` allocates exactly the required rows. Integer views preserve payload bits, and HCCL transports FP8 as bytes.

For power-of-two field widths, Triton packing and scatter choose 16, 8 or 1 rows per tile according to work per vector core and the UB budget. Multi-row block copies require valid consecutive slots. Packing also requires a single physical page because page strides may include padding. Scatter can span contiguous output pages. Irregular tiles stage the contiguous side in UB and address the other side one row at a time. Tails and non-power-of-two fields use scalar slot addressing and bounded column loads.

### Plan and buffer lifetime

The query cache keeps two INT32 vectors for a step. Reuse requires the same stream, row count, actual token count and identical immutable cumulative query and sequence length tensors. A plan belongs to consecutive followers of the same TopK buffer in that step. A new indexer, a changed buffer or a gap in layer order invalidates the plan. All ranks must agree on the compact layout, layer order and buffer sharing. No coverage threshold changes the protocol.

The backend waits for layerwise loading and the current cache write before packing. A native split-cache follower can start AllGather before Q projection. A native packed-cache follower waits for the cache commit after projection. The indexer layer retains its asynchronous full-page gather.

For field-major packing, a plan retains at most two INT64 index vectors keyed by `(B, p)`. Each vector contains one entry per live local row. Fields and later followers with the same page layout can reuse the indices. Every follower reads fresh KV. A different stream computes its own indices without changing the plan's cache.

On the plan's stream, the first field-major transfer without a registered fused scatter prepares scatter indices and identifies nonempty owners before `Work.wait()`. Preparation reads only plan metadata. The transfer keeps the schedule private until scatter starts on the same stream. Later followers reuse it when the block size and store operator match. A different consumer stream or a fallback due to the actual receive layout computes the schedule at scatter time.

Each call to `transfer.wait(work)` calls `work.wait()` once, even if preparing the schedule raises an exception. If preparation or the wait fails, the exception propagates. The caller must discard that transfer and skip scatter. The plan receives neither the pending schedule nor the send and receive buffers from that failed transfer.

After the HCCL wait and successful scatter submission, a plan may retain one send/receive pair totaling at most 192 MiB per rank. Reuse requires the plan's stream and matching device, dtype, head count and field widths. Cross-stream transfers use explicit waits and record tensor use on the consuming stream. They release the transport buffers after use.

The cap excludes slot vectors and the fresh compact page arrays needed for attention. The field-major scatter fallback also caches `D*R` relative indices on the plan's stream, costing `4*D*R` bytes for INT32 or `8*D*R` bytes for INT64. A combined RoPE store adds one cached INT32 index per live row (at most 1 MiB). Each combined store allocates its own temporary RoPE values on the consuming stream. The plan retains neither those values nor attention output fields.

## Origin and Differences

- **Origin** — The kernels use the [DCP compact page table](../../../attention/context_parallel/sfa_dcp_utils.py). The binary prefix follows [Qwen4 union cache](../qwen4_exp/union_cache.py). The table lookup follows [DSpark SWA indices](../dspark_swa_indices.py), and partial tiles adapt the position sort from [sparse index remapping](../sparse_index_remap.py). See also the [Ascend gather and scatter tutorial](https://github.com/Ascend/triton-ascend-ops/blob/main/tutorial/best_practice/004-gather_scatter.py).
- **Differences** — Only tile offsets enter the FP32 sort. Page IDs and slot addresses retain integer precision. The union deduplicates transported KV, while scatter restores the original compact addresses so SFA sees the original candidate order and multiplicity.

## Test Cases

CPU tests cover planning, dispatch, restoration of INT32 masks after INT8 MAX, page-stride changes, metadata reuse, wait failures, buffer ownership and both field-major scatter paths. Single-NPU tests compare masks, slots and KV bytes exactly against PyTorch. They exercise the 8192/8193-column boundary, a complete `2^22` group, a group boundary inside a padded row, window tails, repeated hits, the sentinel, both prefix layouts, large physical page IDs and strided multi-head caches. The BF16 mode-3 attention comparison against full pages uses `atol = rtol = 2^-6`.

```bash
pytest --noconftest -q tests/ut/attention/test_sfa_dcp_on_demand.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_sfa_dcp_on_demand.py
```

The [distributed benchmark](../../../../benchmarks/benchmark_sfa_dcp_on_demand.py) checks two followers with distinct KV. It computes the expected capacity from an independent CPU union, verifies slots and zero send padding, and reports owner imbalance separately from HCCL alignment. These examples exercise peer-only hits and a full union. Timings cover synthetic KV transport and exclude model execution and overlap with the indexer or projections.

Performance measurements for the interleaved marker and the field-major changes are limited to DCP8. The DCP4 command below provides a functional example. Measure other group sizes, hardware and workloads separately.

```bash
torchrun --standalone --nproc-per-node=8 benchmarks/benchmark_sfa_dcp_on_demand.py \
    --backend hccl --triton --batch-size 8 --seq-len 524544 --query-len 256 \
    --different-topk --query-stride 32 --topk 2048
torchrun --standalone --nproc-per-node=4 benchmarks/benchmark_sfa_dcp_on_demand.py \
    --backend hccl --triton --full-union --query-len 128 --topk 2048 --seq-len 131072
```
