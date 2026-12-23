# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP prefill main-KV transport with synthetic, correlated TopK.

    torchrun --standalone --nproc-per-node=2 benchmarks/benchmark_sfa_dcp_on_demand.py --batch-size 2 --different-topk

Use --backend hccl on Ascend and --triton to require Ascend Triton kernels.
For a causal 100% union use --full-union --query-len 128 --topk 2048.
Each request has its own compact pages and the specified sequence and query
lengths. Full measures the indexer layer's full-page KV transport. Each
first_follower sample computes uncached query bounds, builds the batch union
with mask MAX, packs, gathers and scatters.
The next follower reuses the addresses and, when eligible, the completed
send and receive buffers. It still transports its own KV. Each buffer reuse
flag is true only if every rank reused the corresponding allocation.

All timings include waiting for asynchronous AllGather and restoring contiguous
fields, except that the optional buffer-only baseline uses preallocated buffers.
They exclude actual indexer, projection and attention computations and their
overlap with communication. Byte counts describe collective tensors and
separate owner imbalance from additional HCCL row alignment. With
multiple rounds the scalar timings are medians of the per-round rank maxima.
"""

import argparse
import importlib
import json
import os
import sys
import time
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from runpy import run_path
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist

SOURCE = Path(__file__).resolve().parents[1] / "vllm_ascend"


@dataclass
class Collectives:
    expected_input_bytes: int | None = None
    mask_allreduces: int = 0
    mask_bytes: int = 0
    kv_allgathers: int = 0

    def reduce_mask(self, mask):
        if mask.dtype != torch.int8:
            raise AssertionError(f"Expected int8 mask on the wire, got {mask.dtype}")
        self.mask_bytes = mask.nbytes
        dist.all_reduce(mask, op=dist.ReduceOp.MAX)
        self.mask_allreduces += 1

    def gather_kv(self, x, output=None):
        if self.expected_input_bytes is not None and x.nbytes != self.expected_input_bytes:
            raise AssertionError(f"Expected {self.expected_input_bytes} AllGather input bytes, got {x.nbytes}")
        out = output if output is not None else x.new_empty((dist.get_world_size() * x.shape[0], *x.shape[1:]))
        dist.all_gather_into_tensor(out, x, async_op=True).wait()
        self.kv_allgathers += 1
        return out


def measure(fn, device, args):
    for _ in range(args.warmup):
        fn()
    dist.barrier()
    if device.type == "npu":
        torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(args.iters):
        fn()
    if device.type == "npu":
        torch.npu.synchronize()
    ms = torch.tensor([(time.perf_counter() - start) * 1000 / args.iters], device=device)
    dist.all_reduce(ms, op=dist.ReduceOp.MAX)
    return ms.item()


def measure_rounds(cases, device, args):
    order = list(cases)
    samples = {name: [] for name in order}
    for _ in range(args.rounds):
        for name in order:
            samples[name].append(measure(cases[name], device, args))
        order.append(order.pop(0))
    result = {f"{name}_max_rank_mean_ms": median(values) for name, values in samples.items()}
    if args.rounds > 1:
        result["max_rank_mean_ms_by_round"] = samples
    return result


def make_topk(args, table, rank, world):
    """Build local TopK and an independent CPU reference for the global union."""
    # Every query sees this prefix. Windows overlap or abut in permutation order.
    prefix = args.seq_len - args.query_len + 1
    rank_stride = (args.topk + 1) // 2 if args.different_topk else 0
    starts = torch.arange(args.query_len) * args.query_stride + rank * rank_stride
    offsets = (starts[:, None] + torch.arange(args.topk)) % prefix
    span = args.topk + (args.query_len - 1) * args.query_stride + (world - 1) * rank_stride
    generator = torch.Generator().manual_seed(7)
    topk, selected = [], []
    for pages in table:
        pool = torch.randperm(prefix, generator=generator)
        topk.append(pool[offsets].int())
        if args.full_union:
            # At j queries before the last, L-j tokens are visible. The K-wide
            # block ending at L-j*K (exclusive) is therefore fully visible.
            blocks = torch.arange(args.seq_len, dtype=torch.int32).view(-1, args.topk)
            topk[-1][-len(blocks) :] = blocks
            continue
        positions = pool[:span]
        selected.append(pages[positions // args.block_size].long() * args.block_size + positions % args.block_size)
    # Full coverage has no partial pages. Its compact addresses are independent
    # of the generated TopK, table mapping and production planner.
    slots = torch.arange(args.batch_size * args.seq_len) if args.full_union else torch.cat(selected).sort().values
    return torch.cat(topk).unsqueeze(1), slots


def load_triton_kernels():
    """Use the operator beside this benchmark even if another plugin version is installed."""
    importlib.import_module("vllm_ascend")  # Install Ascend's Triton compatibility shims first.
    spec = spec_from_file_location("sfa_on_demand", SOURCE / "ops/triton/dcp/sfa_on_demand.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the local SFA DCP Triton operator")
    kernels = module_from_spec(spec)
    sys.modules[spec.name] = kernels
    spec.loader.exec_module(kernels)
    return kernels


def check_rows(full, actual, selected, counts):
    """Only selected rows of the scattered page bank are initialized."""
    for expected, restored in zip(full, actual, strict=True):
        if restored.shape != expected.shape or restored.dtype != expected.dtype:
            raise AssertionError("Scatter changed the compact KV layout")
        # Narrow first. The global main field can exceed 2**31 elements.
        src, dst = (x.view(len(counts), -1, x.shape[-1]) for x in (expected, restored))
        for owner, slots in enumerate(selected.split(counts)):
            for chunk in slots.split(16384):
                if not chunk.numel():
                    continue
                relative = chunk - owner * src.shape[1]
                a = src[owner].index_select(0, relative)
                b = dst[owner].index_select(0, relative)
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise AssertionError("Selected KV bytes differ from full-page transport")


def benchmark(args, device):
    """Exercise the production planner, pack and scatter without loading weights."""
    ops = SimpleNamespace(**run_path(str(SOURCE / "attention/context_parallel/sfa_dcp_on_demand.py")))
    world, rank = dist.get_world_size(), dist.get_rank()
    block, batch = args.block_size, args.batch_size
    pages_per_request = (args.seq_len + block * world - 1) // (block * world)
    num_pages = batch * pages_per_request
    sizes = (args.nope_dim, args.rope_dim)
    ids = torch.arange(1, num_pages + 1, dtype=torch.int32, device=device)
    # AllGather concatenates ranks. Each rank stores adjacent request banks.
    cols = torch.arange(world * pages_per_request, dtype=torch.int32)
    offsets = torch.arange(batch, dtype=torch.int32)[:, None] * pages_per_request
    table = cols % world * num_pages + offsets + cols // world
    topk, selected = make_topk(args, table, rank, world)
    topk, table = topk.to(device), table.to(device)
    lengths = torch.full((batch,), args.seq_len, dtype=torch.int32, device=device)
    ends = torch.arange(1, batch + 1, dtype=torch.int32, device=device) * args.query_len
    torch.manual_seed(100 + rank)
    kv = tuple(torch.randn(num_pages + 1, block, 1, width, device=device, dtype=torch.bfloat16) for width in sizes)
    row_bytes = sum(sizes) * kv[0].element_size()
    field_major = device.type == "npu" and world == 8 and sizes == (512, 64)
    kernels = None
    if args.triton:
        kernels = load_triton_kernels()
        if field_major:
            # Mirror worker initialization once, outside the measurements.
            importlib.import_module("vllm_ascend.utils").enable_custom_op()
        if not kernels.can_use_triton(topk, kv):
            raise RuntimeError("The chosen shape or device cannot use the Triton kernels")

    page_rows = block * num_pages
    # Compute ownership from the CPU oracle, independently of the plan's slots.
    counts = torch.bincount(selected // page_rows, minlength=world).tolist()
    largest = max(counts)
    expected_rows = max(1, largest)
    if args.backend == "hccl" and world == 8 and block == 128 and largest >= 16384:
        expected_rows = min(page_rows, largest + (-largest % 128))
    full_comm, follower_comm = Collectives(page_rows * row_bytes), Collectives(expected_rows * row_bytes)

    def pack_pages(cache):
        return torch.cat([x.index_select(0, ids) for x in cache], dim=-1)

    def full_pages(cache):
        packed = pack_pages(cache)
        return tuple(x.contiguous() for x in full_comm.gather_kv(packed).split(sizes, dim=-1))

    def follower(cache, plan=None):
        if plan is None:
            plan = ops.build_on_demand_kv_plan(
                topk,
                ends,
                lengths,
                ids,
                table,
                block_size=block,
                dcp_size=world,
                dcp_rank=rank,
                num_actual_tokens=batch * args.query_len,
                reduce_mask=follower_comm.reduce_mask,
                kernels=kernels,
            )
            if plan is None:
                raise AssertionError("A nonempty prefill batch must produce a plan")
        transfer = ops.prepare_on_demand_kv(cache, plan, kernels=kernels)
        out = follower_comm.gather_kv(transfer.send, output=transfer.output)
        fields = transfer.scatter(out, block_size=block, split_sizes=sizes)
        return plan, fields, transfer, out

    def padding_tails(transfer):
        if transfer.field_major != field_major:
            raise AssertionError("Unexpected AllGather layout for this device and cache shape")
        if not field_major:
            return (transfer.send[counts[rank] :],)
        # Decode the two planes independently of the production helper.
        planes = transfer.send.view(-1).split([expected_rows * width for width in sizes])
        return tuple(plane.view(expected_rows, -1)[counts[rank] :] for plane in planes)

    # Enqueue both followers before any host reads or reference collectives.
    # Keep both outputs to expose overwrites and both buffer pairs to rule
    # out allocator recycling in the pointer comparison.
    next_kv = tuple(torch.randn_like(x) for x in kv)
    plan, first_fields, first, first_out = follower(kv)
    # Save the first tail before the second layer can borrow the send buffer.
    first_padding = tuple(tail.clone() for tail in padding_tails(first))
    _, next_fields, second, next_out = follower(next_kv, plan)
    if device.type == "npu":
        torch.npu.synchronize()
    reused = torch.tensor(
        [second.send.data_ptr() == first.send.data_ptr(), next_out.data_ptr() == first_out.data_ptr()],
        device=device,
        dtype=torch.int32,
    )
    if any(tail.view(torch.uint8).cpu().any() for tail in (*first_padding, *padding_tails(second)) if tail.numel()):
        raise AssertionError(f"Nonzero KV padding on rank {rank}")
    del first, first_out, second, next_out, first_padding

    # Check the whole union on every rank, including rows requested only by peers.
    rows = plan.rows_per_rank
    if plan.owner_counts != tuple(counts) or plan.dcp_rank != rank:
        raise AssertionError("The plan's unpadded owner counts or rank differ from the CPU oracle")
    if rows != expected_rows or plan.local_slots.shape != (rows,) or plan.dest_slots.shape != (world * rows,):
        raise AssertionError(f"Incorrect send or receive capacity: {counts=}, {expected_rows=}, {rows=}")
    dest = plan.dest_slots.cpu().view(world, rows)
    local = plan.local_slots.cpu()
    for owner, slots in enumerate(selected.split(counts)):
        count = counts[owner]
        if not torch.equal(dest[owner, :count], slots) or (dest[owner, count:] != -1).any():
            raise AssertionError(f"Incorrect compact slots or padding for owner {owner}")
        if owner == rank:
            # Physical page zero is reserved. The compact dictionary starts at page one.
            physical = slots - rank * page_rows + block
            if not torch.equal(local[:count], physical) or (local[count:] != -1).any():
                raise AssertionError(f"Incorrect physical slots or padding on rank {rank}")
    padding = rows * world - selected.numel()
    if args.full_union and (counts != [page_rows] * world or rows != page_rows or padding):
        raise AssertionError(f"Expected {page_rows} unpadded rows per rank, got {counts=}, {rows=}")
    selected = selected.to(device)
    # Materialize only one full-page reference at a time for long contexts.
    check_rows(full_pages(next_kv), next_fields, selected, counts)
    del next_fields, next_kv
    check_rows(full_pages(kv), first_fields, selected, counts)
    del first_fields
    if follower_comm.mask_allreduces != 1 or follower_comm.kv_allgathers != 2:
        raise AssertionError(f"Unexpected communication for two followers: {follower_comm}")
    if follower_comm.mask_bytes != world * page_rows:
        raise AssertionError(f"Expected one byte per compact row, got {follower_comm.mask_bytes} bytes")
    # Reporting only. Exclude this reduction from the transport counts and timings.
    dist.all_reduce(reused, op=dist.ReduceOp.MIN)
    send_reused, output_reused = map(bool, reused.cpu().tolist())

    cases = {
        "full": lambda: full_pages(kv),
        "first_follower": lambda: follower(kv),
        "reuse_follower": lambda: follower(kv, plan),
    }
    if args.include_buffer_only:
        send = pack_pages(kv)
        out = send.new_empty((world * num_pages, *send.shape[1:]))
        cases["buffer_only"] = lambda: dist.all_gather_into_tensor(out, send, async_op=True).wait()
    result = {
        **vars(args),
        "world_size": world,
        "field_major": field_major,
        "scatter_sk_registered": hasattr(torch.ops._C_ascend, "npu_scatter_nd_update_sk"),
        "selected_kv_exact": True,
        "slots_exact": True,
        "send_padding_zero": True,
        "two_follower_mask_allreduces": follower_comm.mask_allreduces,
        "two_follower_kv_allgathers": follower_comm.kv_allgathers,
        "union_rows": selected.numel(),
        "union_rows_by_rank": counts,
        "max_selected_rows_per_rank": largest,
        "rows_per_rank": rows,
        "alignment_padding_rows_per_rank": rows - largest,
        "alignment_padding_bytes_all_ranks": world * (rows - largest) * row_bytes,
        "imbalance_padding_bytes_all_ranks": (world * largest - selected.numel()) * row_bytes,
        "full_kv_allgather_input_bytes_per_rank": page_rows * row_bytes,
        "candidate_kv_allgather_input_bytes_per_rank": rows * row_bytes,
        "equal_length_padding_bytes_all_ranks": padding * row_bytes,
        "mask_allreduce_bytes_per_rank": follower_comm.mask_bytes,
        "send_buffer_reused": send_reused,
        "output_buffer_reused": output_reused,
        **measure_rounds(cases, device, args),
    }
    if rank == 0:
        print(json.dumps(result, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "hccl"), default="gloo")
    parser.add_argument("--triton", action="store_true", help="Require Ascend Triton kernels with HCCL")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=16384)
    parser.add_argument("--query-len", type=int, default=32)
    parser.add_argument("--query-stride", type=int, default=1, help="Offset between TopK windows (0 through K)")
    parser.add_argument("--topk", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--nope-dim", type=int, default=512)
    parser.add_argument("--rope-dim", type=int, default=64)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--different-topk", action="store_true")
    mode.add_argument("--full-union", action="store_true", help="Cover every KV row with causal TopK on each rank")
    parser.add_argument("--include-buffer-only", action="store_true", help="Also time a preallocated full KV AllGather")
    parser.add_argument("--rounds", type=int, default=1, help="Rotate measurement order each round and report medians")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    sizes = (args.batch_size, args.query_len, args.topk, args.block_size, args.nope_dim, args.rope_dim, args.iters)
    if min(sizes) < 1 or args.rounds < 1 or args.warmup < 0:
        parser.error("Sizes, iterations and rounds must be positive and warmup nonnegative")
    if args.topk > args.seq_len - args.query_len + 1:
        parser.error("The first query must see at least --topk tokens")
    if not 0 <= args.query_stride <= args.topk:
        parser.error("--query-stride must be in [0, topk]")
    if args.full_union and (args.seq_len % args.topk or args.query_len < max(2, args.seq_len // args.topk)):
        parser.error("--full-union requires L divisible by K and at least max(2, L/K) queries per request")
    if args.triton and args.backend != "hccl":
        parser.error("--triton requires --backend hccl")
    device = torch.device("cpu")
    if args.backend == "hccl":
        importlib.import_module("torch_npu")
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
    dist.init_process_group(args.backend)
    try:
        if dist.get_world_size() < 2:
            parser.error("Launch with torchrun and at least two ranks")
        if args.full_union and args.seq_len % (dist.get_world_size() * args.block_size):
            parser.error("--full-union requires L divisible by world size times block size")
        benchmark(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
