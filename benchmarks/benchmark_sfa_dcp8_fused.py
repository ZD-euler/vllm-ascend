# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare installed DCP8 BF16 followers with full-page transport and real mode-3 SFA.

    torchrun --standalone --nproc-per-node=8 benchmark_sfa_dcp8_fused.py --cases causal mixed long_bs8

Run from outside the source checkout. Every rank must start with a matching
installed wheel, all four optional DCP8 kernels, native SFA and Ascend Triton.
Inputs are synthetic. The installed post-write hooks, HCCL and SFA run on NPUs.
See benchmark_sfa_dcp8_fused.md for the validation and timing boundaries.
"""

import argparse
import hashlib
import importlib
import json
import os
import time
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from importlib.metadata import distribution
from itertools import accumulate
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

WORLD, BLOCK, K = 8, 128, 2048
PADDED_QUERIES = 3
STRIPE = BLOCK * WORLD
WIDTHS = (512, 64)
ROW_BYTES = sum(WIDTHS) * 2
OPS = ("mark_", "slots_", "pack_", "scatter_")
SEED = 20261222
# (history length, new queries). All requests have a positive causal suffix.
CASES = {
    "causal": [(4093, 5), (127, 3), (1021, 7)],
    "mixed": [(0, 1), (1, 3), (125, 5), (254, 1), (893, 9), (1022, 7), (2047, 130), (4479, 257)],
    "long_bs5": [(524288, 256), (131035, 17), (65537, 129), (4093, 5), (294, 2)],
    "long_bs8": [
        (524288, 17),
        (196595, 33),
        (65539, 129),
        (32763, 65),
        (8191, 3),
        (2019, 7),
        (1020, 11),
        (126, 5),
    ],
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def gather(tensor):
    """Auxiliary collectives for references and reporting run outside the audited hooks."""
    output = tensor.new_empty((WORLD * len(tensor), *tensor.shape[1:]))
    dist.all_gather_into_tensor(output, tensor.contiguous())
    return output.view(WORLD, *tensor.shape)


def installed_module(wheel, name):
    module = importlib.import_module(name)
    filename = Path(*name.split(".")).with_suffix(".py")
    expected = Path(wheel.locate_file(filename)).resolve(strict=True)
    require(expected == Path(module.__file__).resolve(), f"Import outside the installed wheel: {name}")
    return module


def read_plugin(wheel, loader):
    package = Path("vllm_ascend/attention/context_parallel/_dcp8_fused")
    files = {str(entry) for entry in wheel.files or ()}
    for name in ("manifest.json", *loader._LIBRARIES):
        require(str(package / name) in files, f"Missing installed wheel entry: {name}")
    raw = (loader._DIRECTORY / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    operators = manifest["operators"]
    require(len(operators) == len(OPS) and set(operators) == set(OPS), "The wheel must contain all four DCP8 operators")
    return manifest, hashlib.sha256(raw).digest()


def load_worker(device):
    wheel = distribution("vllm_ascend")
    base = "vllm_ascend.attention.context_parallel"
    utils = installed_module(wheel, "vllm_ascend.utils")
    require(utils.enable_custom_op(), "Native vLLM Ascend operators unavailable")
    require(
        torch._C._dispatch_has_kernel_for_dispatch_key("_C_ascend::npu_sparse_flash_attention", "PrivateUse1"),
        "Missing NPU sparse flash attention",
    )
    cp = installed_module(wheel, base + ".sfa_cp")
    loader = installed_module(wheel, base + ".dcp8_fused")
    installed_module(wheel, base + ".sfa_dcp_on_demand")
    installed_module(wheel, "vllm_ascend.ops.triton.dcp.sfa_on_demand")
    require(cp.HAS_TRITON, "Ascend Triton unavailable")
    require(not loader._namespace_ops() and not loader._load_once.cache_info().misses, "Use a fresh worker process")
    manifest, digest = read_plugin(wheel, loader)
    fingerprints = gather(torch.tensor(list(digest), device=device, dtype=torch.int32)).cpu()
    require(torch.equal(fingerprints, fingerprints[0].expand_as(fingerprints)), "Different manifests across ranks")
    return cp, loader, {"version": wheel.version, "sha256": manifest["sha256"], "runtime": manifest["runtime"]}


@dataclass
class Batch:
    topk: torch.Tensor
    ids: torch.Tensor
    table: torch.Tensor
    ends: torch.Tensor
    lengths: torch.Tensor
    local_mask: torch.Tensor
    physical: list[list[int]]


def candidates(history, count, rank, request, shared_pool):
    """Generate sorted, unique, causal selections with a rank-specific history window."""
    rng = torch.Generator().manual_seed(SEED + request * WORLD + (0 if shared_pool else rank))
    rows = torch.full((count, K), -1, dtype=torch.int32)
    if history >= K + WORLD:
        pool = torch.randperm(history - WORLD - 2, generator=rng, dtype=torch.int32) + WORLD + 1
        if shared_pool:
            pool = pool[: max(K, history // 8)]
        j = torch.arange(count)
        windows = (j[:, None] * 997 + rank * 7001 + torch.arange(K - 4)) % len(pool)
        rows[:, 0], rows[:, 1] = 0, rank + 1
        rows[:, 2:-2] = pool[windows].sort(dim=1).values
        rows[:, -2], rows[:, -1] = history + j - 1, history + j
    else:
        for j in range(count):
            last = history + j
            n = min(last, K - 1)
            rows[j, :n] = torch.arange(last) if n == last else torch.randperm(last, generator=rng)[:n].sort().values
            rows[j, n] = last
    return rows


def make_batch(name, rank):
    """Build fragmented physical pages and a CPU oracle independent of the installed planner."""
    requests = CASES[name]
    counts = [(h + q + STRIPE - 1) // STRIPE for h, q in requests]
    rng = torch.Generator().manual_seed(SEED)
    free = iter((1 + torch.randperm(2 * sum(counts), generator=rng)).tolist())
    physical = [[next(free) for _ in range(count)] for count in counts]
    shared = [i for i, (h, _) in enumerate(requests) if h >= STRIPE]
    for request in shared[1:]:
        physical[request][0] = physical[shared[0]][0]
    ids = torch.tensor(sorted({page for pages in physical for page in pages}), dtype=torch.int32)
    table = torch.zeros(len(requests), max(4, max(counts)) * WORLD, dtype=torch.int32)
    mask = torch.zeros(WORLD, len(ids) * BLOCK, dtype=torch.int8)
    ends = list(accumulate(q for _, q in requests))
    topk = torch.empty((ends[-1] + PADDED_QUERIES, 1, K), dtype=torch.int32)
    # Each padded row points at its own would-be newest token. All three
    # tokens have storage in the final stripe, beyond the last live token.
    last_length = sum(requests[-1])
    require(last_length + PADDED_QUERIES <= counts[-1] * STRIPE, "No spare slots in the last stripe")
    topk[ends[-1] :, 0] = last_length + torch.arange(PADDED_QUERIES, dtype=torch.int32)[:, None]
    for i, ((h, q), pages) in enumerate(zip(requests, physical, strict=True)):
        compact = torch.searchsorted(ids, torch.tensor(pages, dtype=torch.int32))
        table[i, : len(pages) * WORLD] = (compact[:, None] + torch.arange(WORLD) * len(ids)).flatten()
        rows = candidates(h, q, rank, i, name == "long_bs8")
        topk[ends[i] - q : ends[i], 0] = rows
        # Derive the owner's physical row from the original stripe allocation,
        # without indexing through the generated attention table.
        tokens = rows[rows >= 0].long()
        owner = tokens // BLOCK % WORLD
        mask[owner, compact[tokens // STRIPE] * BLOCK + tokens % BLOCK] = 1
    lengths = torch.tensor([h + q for h, q in requests], dtype=torch.int32)
    return Batch(topk, ids, table, torch.tensor(ends, dtype=torch.int32), lengths, mask, physical)


def check_query_padding(batch, union):
    """Prove that accepting any stale query would change both reference masks."""
    padding = batch.topk[int(batch.ends[-1]) :, 0]
    require(len(padding) == PADDED_QUERIES, "Wrong number of padded queries")
    witnesses = []
    for offset, row in enumerate(padding):
        token = int(batch.lengths[-1]) + offset
        require((row == token).all(), "Unexpected stale token")
        require(token < len(batch.physical[-1]) * STRIPE, "Unallocated stale token")
        page = batch.physical[-1][token // STRIPE]
        owner = token // BLOCK % WORLD
        slot = batch.ids.tolist().index(page) * BLOCK + token % BLOCK
        destination = int(batch.table[-1, token // BLOCK]) * BLOCK + token % BLOCK
        require(destination == owner * batch.local_mask.shape[1] + slot, "Wrong stale token mapping")
        local_hit = int(batch.local_mask[owner, slot])
        global_hit = int(union[owner, slot])
        require(not local_hit and not global_hit, "Stale token already selected by a live query")
        witnesses.append(
            dict(
                query_row=int(batch.ends[-1]) + offset,
                token=token,
                owner=owner,
                compact_row=slot,
                physical_slot=page * BLOCK + token % BLOCK,
                local_reference_hit=local_hit,
                union_reference_hit=global_hit,
            )
        )
    return witnesses


def cache_fields(pages, layout, device, seed):
    torch.manual_seed(seed)
    if layout == "contiguous":
        return tuple(torch.randn(pages, BLOCK, 1, width, dtype=torch.bfloat16, device=device) for width in WIDTHS)
    # Both planes alias one Layerwise allocation. The extra 32 bytes make
    # the page gap a fractional row for both fields.
    pitch = BLOCK * sum(WIDTHS) + 16
    backing = torch.randn(16 + pages * pitch, dtype=torch.bfloat16, device=device)
    fields = []
    offset = 16
    for width in WIDTHS:
        fields.append(backing.as_strided((pages, BLOCK, 1, width), (pitch, width, width, 1), offset))
        offset += BLOCK * width
    return tuple(fields)


def check_layout(cache, topk, table, device):
    require(device.type == "npu" and device.index is not None, "Select an indexed NPU")
    require(topk.device == device and topk.dtype == torch.int32 and topk.is_contiguous(), "Invalid NPU TopK")
    require(table.device == device and table.dtype == torch.int32 and table.is_contiguous(), "Invalid NPU block table")
    require(len(cache) == 2 and table.ndim == 2 and topk.ndim == 3, "Invalid KV or planner tensor rank")
    require(topk.shape[1:] == (1, K) and 0 < table.shape[1] <= 6144, "Unsupported planner layout")
    for x, width in zip(cache, WIDTHS, strict=True):
        require(x.device == device and x.dtype == torch.bfloat16, "Expected BF16 on the selected NPU")
        require(x.shape == (len(cache[0]), BLOCK, 1, width), "Invalid KV shape")
        require(x.stride(1) == width and x.stride(-1) == 1, "Invalid KV row stride")
        require(x.data_ptr() % 32 == 0 and x.stride(0) % 16 == 0 and x.stride(0) >= BLOCK * width, "Invalid KV pitch")


def make_metadata(cp, batch, device):
    ids, table, ends, lengths = (x.to(device) for x in (batch.ids, batch.table, batch.ends, batch.lengths))
    # The probe starts after the cache write. Slot mapping is unused here.
    slots = torch.full((len(batch.topk),), -1, dtype=torch.int32, device=device)
    local_table = ids[table[:, ::WORLD].long()]
    rank_offset = dist.get_rank() * BLOCK
    local_lengths = lengths // STRIPE * BLOCK + ((lengths % STRIPE) - rank_offset).clamp(0, BLOCK)
    context = cp.DCPContext(slots, local_table, local_lengths, ids, table)
    return cp.AscendSFADCPMetadata(
        num_actual_tokens=int(batch.ends[-1]),
        num_input_tokens=len(batch.topk),
        num_prefills=len(batch.ends),
        block_size=BLOCK,
        slot_mapping=slots,
        seq_lens=lengths,
        seq_lens_cpu=batch.lengths,
        cum_query_lens=ends,
        block_table=table,
        sin=None,
        cos=None,
        dcp_context=context,
    )


def make_layer(cp, index, topk):
    """Supply synthetic model state and the actual HCCL process group to the installed hooks."""
    impl = object.__new__(cp.AscendSFADCPImpl)
    impl._on_demand_kv = True
    impl._on_demand_layer_idx = index
    impl._is_mtp_layer = impl._sharded_indexer = impl._local_topk = False
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl.is_pcp_decode_sharded = False
    impl.qk_rope_head_dim = WIDTHS[1]
    impl.dcp_size, impl.dcp_rank = WORLD, dist.get_rank()
    impl.dcp_device_group = dist.group.WORLD
    impl.dcp_group = SimpleNamespace(world_size=WORLD, device_group=dist.group.WORLD)
    impl.topk_indices_buffer = topk
    impl.has_indexer = True
    impl.skip_topk = index > 0
    return impl


def transport(impl, cache, meta):
    """Run the actual worker's post-write dispatch, wait, split or scatter."""
    impl._on_kv_cache_written(cache, meta)
    launch = meta.dcp_context.gather_context
    require(launch.handle is not None, "Missing asynchronous KV gather")
    if impl.skip_topk:
        transfer = launch.on_demand
        require(transfer is not None and transfer.field_major and transfer._use_fused, "Follower did not select DCP8")
    else:
        require(launch.on_demand is None, "Indexer unexpectedly used the follower route")
    fields = impl._finish_dcp_kv_gather(cache, meta)
    require(launch.handle is None, "Missing KV gather wait")
    return tuple(field.contiguous() for field in fields), launch.gathered


def attend(meta, topk, query, fields):
    output, _, _ = torch.ops._C_ascend.npu_sparse_flash_attention(
        query=query[0],
        key=fields[0],
        value=fields[0],
        sparse_indices=topk[: meta.num_actual_tokens],
        scale_value=1 / 24,
        sparse_block_size=1,
        block_table=meta.dcp_context.kv_gather_block_table,
        actual_seq_lengths_query=meta.cum_query_lens,
        actual_seq_lengths_kv=meta.seq_lens,
        query_rope=query[1],
        key_rope=fields[1],
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        return_softmax_lse=False,
    )
    require(output.shape == query[0].shape and output.dtype == torch.bfloat16, "Unexpected SFA output layout")
    return output


class Audit(TorchDispatchMode):
    """Observe actual dispatcher submissions and forward collectives to HCCL unchanged."""

    def __init__(self):
        super().__init__()
        self.events = []
        self.before = self.after = None
        self.sends = []
        self._reduce = dist.all_reduce
        self._gather = dist.all_gather_into_tensor

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        name = getattr(getattr(func, "_schema", None), "name", "")
        if name.startswith("dcp8_fused::"):
            self.events.append(name.split("::")[1])
        return output

    def reduce(self, tensor, *, op, group):
        require(group is dist.group.WORLD and op == dist.ReduceOp.MAX, "Unexpected mask reduction")
        self.before = tensor.clone()
        result = self._reduce(tensor, op=op, group=group)
        self.after = tensor.clone()
        self.events.append("MAX")
        return result

    def gather(self, output, tensor, *, group, async_op):
        require(group is dist.group.WORLD and async_op, "Expected asynchronous DCP AllGather")
        result = self._gather(output, tensor, group=group, async_op=async_op)
        self.sends.append((tuple(tensor.shape), tensor.dtype, tensor.nbytes))
        self.events.append("AllGather")
        return result

    def run(self, impl, cache, meta, expected_events, shape):
        with (
            patch.object(dist, "all_reduce", self.reduce),
            patch.object(dist, "all_gather_into_tensor", self.gather),
            self,
        ):
            fields, wire = transport(impl, cache, meta)
        require(self.events == expected_events, f"Unexpected submissions: {self.events}, expected {expected_events}")
        require(self.sends == [(shape, torch.bfloat16, wire.nbytes // WORLD)], f"Unexpected AG input: {self.sends}")
        counts = Counter(self.events)
        record = {
            "events": self.events,
            "operators": {name: counts[name] for name in OPS},
            "kv_allgather_input_bytes": self.sends[0][2],
            "kv_allgather_output_bytes": wire.nbytes,
        }
        return fields, wire, record


def check_plan(plan, ids, selected, capacity, rank):
    require(plan.dcp_rank == rank and plan.num_pages == WORLD * len(ids), "Wrong ownership or compact page count")
    require(plan.owner_counts == tuple(map(len, selected)) and plan.rows_per_rank == capacity, "Wrong capacity")
    require(plan.local_slots.dtype == torch.int64 and plan.dest_slots.dtype == torch.int32, "Wrong slot dtype")
    dest = plan.dest_slots.cpu().view(WORLD, capacity)
    local = plan.local_slots.cpu()
    require(local.shape == (capacity,), "Wrong physical slot vector size")
    for owner, slots in enumerate(selected):
        count = len(slots)
        expected = slots + owner * len(ids) * BLOCK
        require(torch.equal(dest[owner, :count], expected), f"Wrong destinations for owner {owner}")
        require((dest[owner, count:] == -1).all(), f"Wrong destination padding for owner {owner}")
        if owner == rank:
            physical = ids[slots // BLOCK].long() * BLOCK + slots % BLOCK
            require(torch.equal(local[:count], physical) and (local[count:] == -1).all(), "Wrong physical slots")


def check_payload(full, restored, wire, selected, capacity):
    """Check all ranks' payload bytes, both padding tails and every restored live row."""
    require(wire.shape == (WORLD * capacity, 1, sum(WIDTHS)), "Wrong received shape")
    require(wire.dtype == torch.bfloat16 and wire.is_contiguous(), "Wrong received dtype or strides")
    main, rope = wire.view(WORLD, -1).split([capacity * width for width in WIDTHS], dim=1)
    for width, ref, got, plane in zip(WIDTHS, full, restored, (main, rope), strict=True):
        require(got.shape == ref.shape and got.dtype == ref.dtype == torch.bfloat16, "Wrong restored field layout")
        src, dst = (x.view(WORLD, -1, width) for x in (ref, got))
        for owner, slots in enumerate(selected):
            payload = plane[owner].view(capacity, width)
            padding = payload[len(slots) :]
            if padding.numel():
                require(not padding.view(torch.uint8).cpu().any(), f"Nonzero padding: {owner=} {width=}")
            for start in range(0, len(slots), 16384):
                chunk = slots[start : start + 16384].to(ref.device)
                expected = src[owner].index_select(0, chunk).view(torch.uint8)
                actual = dst[owner].index_select(0, chunk).view(torch.uint8)
                raw = payload[start : start + len(chunk)].view(torch.uint8)
                require(torch.equal(raw, expected), f"Wrong gathered bytes: {owner=} {width=} {start=}")
                require(torch.equal(actual, expected), f"Wrong restored bytes: {owner=} {width=} {start=}")


def sfa_difference(reference, actual):
    """Count BF16 elements with unequal encodings, including differences in signed zero."""
    require(reference.shape == actual.shape and actual.dtype == reference.dtype == torch.bfloat16, "Wrong SFA layout")
    unequal, maximum = 0, 0.0
    for a, b in zip(reference.split(32), actual.split(32), strict=True):
        a, b = a.cpu().contiguous(), b.cpu().contiguous()
        require(torch.isfinite(a).all() and torch.isfinite(b).all(), "Nonfinite SFA output")
        unequal += int((a.view(torch.int16) != b.view(torch.int16)).sum())
        maximum = max(maximum, float((a.float() - b.float()).abs().max()))
    return {"mismatched_bf16_elements": unequal, "max_abs_diff": maximum, "elements": reference.numel()}


def rank_records(record, device):
    # HCCL tensor collectives keep reporting independent of Python object collectives.
    raw = json.dumps(record, sort_keys=True, allow_nan=False).encode()
    sizes = gather(torch.tensor([len(raw)], device=device, dtype=torch.int32)).flatten().cpu().tolist()
    data = torch.zeros(max(sizes), dtype=torch.int32)
    data[: len(raw)] = torch.tensor(list(raw), dtype=torch.int32)
    payloads = gather(data.to(device)).cpu()
    return [json.loads(bytes(row[:size].tolist())) for row, size in zip(payloads, sizes, strict=True)]


def consecutive_sfa(case, references):
    """Submit two follower/attention pairs before inspecting either result."""
    meta = case.meta
    meta.dcp_context.shared_kv_plan = meta.dcp_context.query_cache = None
    outputs = []
    for impl, cache in zip(case.layers[1:], case.caches, strict=True):
        fields, wire = transport(impl, cache, meta)
        del wire
        outputs.append(attend(meta, case.topk, case.query, fields))
        del fields
    require(len(outputs) == len(references) == 2, "Expected two consecutive follower outputs")
    return [sfa_difference(ref, out) for ref, out in zip(references, outputs, strict=True)]


def verify_case(worker, case, cold):
    """Validate two different cache images while retaining the first follower's address plan."""
    rank = dist.get_rank()
    loader, cp = worker.loader, worker.cp
    meta, topk, query = case.meta, case.topk, case.query
    full_meta = make_metadata(cp, case.batch, case.device)
    expected = case.capacity, 1, sum(WIDTHS)
    pages = len(case.batch.ids), BLOCK, 1, sum(WIDTHS)
    indexer, first, second = case.layers
    registration = loader._load_once.cache_info().misses
    require(registration == int(not cold), "Unexpected registration state on entry")
    records, references, shared = [], [], None
    padding = check_query_padding(case.batch, case.union)
    for layer, (impl, cache) in enumerate(zip((first, second), case.caches, strict=True), 1):
        full, full_wire, reference = Audit().run(indexer, cache, full_meta, ["AllGather"], pages)
        del full_wire
        before = loader._load_once.cache_info().misses
        require(before == registration, "The indexer triggered DCP8 registration")
        audit = Audit()
        events = ["pack_", "AllGather", "scatter_"]
        if layer == 1:
            events = ["mark_", "MAX", "slots_", *events]
        fields, wire, follower = audit.run(impl, cache, meta, events, expected)
        registration = loader._load_once.cache_info().misses
        require(registration == 1 and loader._registered() == frozenset(OPS), "Incomplete worker registration")
        plan = meta.dcp_context.shared_kv_plan.plan
        if layer == 1:
            shared = plan
            require(audit.before.dtype == torch.int8, "Mask must use one byte per row")
            before_max, after_max = audit.before.cpu(), audit.after.cpu()
            require(torch.equal(before_max, case.batch.local_mask), "Local mask differs from physical oracle")
            require(torch.equal(after_max, case.union), "Reduced mask differs from peer oracle")
            for witness in padding:
                address = witness["owner"], witness["compact_row"]
                witness["before_max_hit"] = int(before_max[address])
                witness["after_max_hit"] = int(after_max[address])
            check_plan(plan, case.batch.ids, case.selected, case.capacity, rank)
        else:
            require(plan is shared, "Consecutive follower rebuilt the address plan")
        check_payload(full, fields, wire, case.selected, case.capacity)
        references.append(attend(meta, topk, query, full))
        difference = sfa_difference(references[-1], attend(meta, topk, query, fields))
        records.append(
            dict(
                layer=layer,
                load_attempts_before=before,
                load_attempts_after=registration,
                triggered_registration=registration != before,
                full_reference=reference,
                follower=follower,
                mode3_sfa=difference,
            )
        )
        del full, fields, wire
    del shared, plan, audit
    consecutive = consecutive_sfa(case, references)
    for record, difference in zip(records, consecutive, strict=True):
        record["mode3_sfa_consecutive"] = difference
    require(torch.equal(topk.cpu(), case.batch.topk), "The shared TopK was modified")
    require(torch.equal(meta.dcp_context.kv_gather_block_table.cpu(), case.batch.table), "The compact table changed")
    return rank_records(dict(rank=rank, device=case.device.index, stale_queries=padding, layers=records), case.device)


def prepare_phase(case, name):
    """Allocate isolated HCCL buffers or prepare a fresh or reused production plan before timing."""
    pages = len(case.batch.ids)
    device, meta = case.device, case.meta
    meta.dcp_context.shared_kv_plan = meta.dcp_context.query_cache = None
    if name == "hccl_mask_max":
        mask = case.batch.local_mask.to(device)
        return lambda: dist.all_reduce(mask, op=dist.ReduceOp.MAX)
    if name.startswith("hccl_"):
        rows = pages * BLOCK if name == "hccl_full_allgather" else case.capacity
        send = torch.zeros(rows, 1, sum(WIDTHS), dtype=torch.bfloat16, device=device)
        output = send.new_empty((WORLD * rows, 1, sum(WIDTHS)))
        return lambda: dist.all_gather_into_tensor(output, send, async_op=True).wait()

    phase = name.removesuffix("_with_sfa")
    full, first, reuse = case.layers
    impl = {"full_pages": full, "first_follower": first, "reused_follower": reuse}[phase]
    if impl is reuse:
        transport(first, case.caches[0], meta)

    def invoke():
        if impl is first:
            meta.dcp_context.shared_kv_plan = meta.dcp_context.query_cache = None
        elif impl is reuse:
            impl._on_demand_layer_idx = meta.dcp_context.shared_kv_plan.layer_idx + 1
        fields, wire = transport(impl, case.caches[0], meta)
        del wire
        if name.endswith("_with_sfa"):
            return attend(meta, case.topk, case.query, fields)
        return fields

    return invoke


def timings(case, args):
    phases = ["full_pages", "first_follower", "reused_follower"]
    phases += [name + "_with_sfa" for name in phases]
    phases += ["hccl_mask_max", "hccl_full_allgather", "hccl_sparse_allgather"]
    samples = {name: [] for name in phases}
    for _ in range(args.rounds):
        for name in phases:
            invoke = prepare_phase(case, name)
            for _ in range(args.warmup):
                invoke()
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(args.iters):
                invoke()
            torch.npu.synchronize()
            milliseconds = (time.perf_counter() - start) * 1000 / args.iters
            del invoke
            values = torch.tensor([milliseconds], device=case.device, dtype=torch.float32)
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
            samples[name].append(float(values.cpu()[0]))
        phases.append(phases.pop(0))
    return {name: {"median_ms": median(values), "round_max_rank_mean_ms": values} for name, values in samples.items()}


def run_case(worker, name, cold, args):
    rank, device = dist.get_rank(), worker.device
    batch = make_batch(name, rank)
    # Independent reference, excluded from production mask and KV collective counts.
    union = gather(batch.local_mask.to(device)).cpu().amax(0)
    selected = [bank.nonzero().flatten() for bank in union]
    counts = list(map(len, selected))
    capacity = max(1, max(counts))
    if capacity >= 16384:
        capacity += -capacity % BLOCK
    pages = int(batch.ids.max()) + 1
    caches = [cache_fields(pages, args.layout, device, SEED + layer * WORLD + rank) for layer in (1, 2)]
    meta = make_metadata(worker.cp, batch, device)
    topk = batch.topk.to(device)
    for cache in caches:
        check_layout(cache, topk, meta.dcp_context.kv_gather_block_table, device)
    layers = [make_layer(worker.cp, layer, topk) for layer in range(3)]
    torch.manual_seed(SEED + rank)
    queries = meta.num_actual_tokens
    query = tuple(torch.randn(queries, 64, width, dtype=torch.bfloat16, device=device) for width in WIDTHS)
    case = SimpleNamespace(
        device=device,
        batch=batch,
        union=union,
        selected=selected,
        capacity=capacity,
        topk=topk,
        meta=meta,
        query=query,
        caches=caches,
        layers=layers,
    )
    observations = verify_case(worker, case, cold)
    total = sum(layer["mode3_sfa"]["mismatched_bf16_elements"] for row in observations for layer in row["layers"])
    consecutive_total = sum(
        layer["mode3_sfa_consecutive"]["mismatched_bf16_elements"] for row in observations for layer in row["layers"]
    )
    if rank == 0:
        report = dict(
            section="validation",
            case=name,
            layout=args.layout,
            requests_history_query=CASES[name],
            queries=meta.num_actual_tokens,
            query_padding=PADDED_QUERIES,
            world_size=WORLD,
            block_size=BLOCK,
            topk=K,
            query_heads=query[0].shape[1],
            field_widths=WIDTHS,
            allocated_pages_per_rank=pages,
            compact_pages_per_rank=len(batch.ids),
            duplicate_page_references_per_rank=sum(map(len, batch.physical)) - len(batch.ids),
            compact_rows_per_rank=len(batch.ids) * BLOCK,
            owner_counts=counts,
            rows_per_rank=capacity,
            mask_allreduce_input_bytes_per_rank=union.numel(),
            selected_kv_bytes_per_layer=sum(counts) * ROW_BYTES,
            imbalance_padding_bytes_per_layer=(WORLD * max(counts) - sum(counts)) * ROW_BYTES,
            alignment_padding_bytes_per_layer=WORLD * (capacity - max(counts)) * ROW_BYTES,
            masks_and_slots_exact=True,
            selected_and_wire_bytes_exact=True,
            wire_padding_zero=True,
            mode3_sfa_mismatched_bf16_elements_all_ranks=total,
            mode3_sfa_consecutive_mismatched_bf16_elements_all_ranks=consecutive_total,
            validation_by_rank=observations,
        )
        print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)
    require(
        total == consecutive_total == 0,
        f"{name}: unequal mode-3 SFA elements across ranks, audited={total}, consecutive={consecutive_total}",
    )
    if not args.validate_only:
        results = timings(case, args)
        if rank == 0:
            print(json.dumps(dict(section="timings", case=name, layout=args.layout, phases=results)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=["causal", "mixed", "long_bs8"])
    parser.add_argument("--layout", choices=("contiguous", "layerwise"), default="layerwise")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 0 or min(args.iters, args.rounds) < 1:
        parser.error("Use nonnegative warmup and positive iters and rounds")
    if any(int(os.environ.get(key, 0)) != WORLD for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE")):
        parser.error("Launch a single node with torchrun --standalone --nproc-per-node=8")
    torch.set_num_threads(1)
    importlib.import_module("torch_npu")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(minutes=10))
    try:
        require(dist.get_world_size() == WORLD and dist.get_backend() == "hccl", "Expected an eight-rank HCCL group")
        require(dist.get_rank() == device.index == torch.npu.current_device(), "Incorrect rank-to-device binding")
        cp, loader, manifest = load_worker(device)
        worker = SimpleNamespace(device=device, cp=cp, loader=loader)
        if dist.get_rank() == 0:
            print(json.dumps(dict(section="start", wheel=manifest, options=vars(args)), sort_keys=True), flush=True)
        for index, name in enumerate(args.cases):
            run_case(worker, name, index == 0, args)
        dist.barrier()
        if dist.get_rank() == 0:
            print(json.dumps(dict(section="complete", ranks=WORLD, cases=args.cases, status="passed")), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
