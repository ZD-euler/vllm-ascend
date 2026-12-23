# SPDX-License-Identifier: Apache-2.0
"""Stable compaction oracle, guard checks and optional single-NPU timing."""

import argparse
import importlib
import json
import os
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from runpy import run_path
from statistics import median
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

PAGE = 128
TILE = 2048
GUARD = 0x5A5A5A5A
ROOT = Path(__file__).resolve().parents[4]


class SlotSubmissions(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = getattr(getattr(func, "_schema", None), "name", "")
        if name == "dcp8_fused::slots_":
            self.calls.append(("slots_", args[6] if len(args) == 7 else PAGE))
        elif name.startswith("dcp8_fused::"):
            self.calls.append((name, None))
        return result


def kernels(root, name):
    path = root / "vllm_ascend/ops/triton/dcp/sfa_on_demand.py"
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fixture(pages, pattern, rank, wide, truncated):
    rows = pages * PAGE
    ids = torch.arange(pages, dtype=torch.int64 if wide else torch.int32)
    ids = ids.flip(0) * 7 + (2**34 + 27 if wide else 2**25 + 9)
    mask = torch.zeros((8, rows), dtype=torch.int32)
    if pattern == "full":
        mask.fill_(1)
    elif pattern == "one":
        mask[0, -1] = 1
    elif pattern == "signed":
        bounds = torch.iinfo(ids.dtype)
        values = [bounds.min, bounds.max, -1, 0, -(1 << 25) - 1, (1 << 25) - 1, 1 << 25]
        if wide:
            values.extend([-(1 << 56) - 1, (1 << 56) - 1, 1 << 56, (1 << 61) + (1 << 33) + 3])
        ids[: len(values)] = torch.tensor(values, dtype=ids.dtype)
        ids[-1] = -47
        # Exercise both words of the page base, including a low word
        # ending at 0xffffffff, and all offsets of the short final tile.
        mask[:, ::5] = 1
        mask[:, PAGE - 1 :: PAGE] = 1
        mask[:, -PAGE:] = 1
    elif pattern == "tail":
        for owner in range(8):
            # One to eight hits in the first tile. Exercise every alignment
            # of the next tile and truncate the final partial page group.
            mask[owner, : owner + 1] = 1
            mask[owner, TILE : TILE * 2] = 1
            mask[owner, TILE * 2 + owner :: 29] = 1
            mask[owner, -1] = 1
    elif pattern == "sparse":
        rng = torch.Generator().manual_seed(20261222 + pages)
        mask.random_(0, 51, generator=rng)
        mask = (mask == 0).int()
        mask[1].zero_()
        mask[5, 0] = mask[5, -1] = 1
    elif pattern != "empty":
        raise KeyError(pattern)
    prefix = mask.view(8, pages, PAGE).sum(2, dtype=torch.int32).cumsum(1, dtype=torch.int32)
    live = int(prefix[:, -1].max())
    capacity = max(1, live - 11) if truncated else min(rows, max(1, live + (13 if live else 0)))
    return (mask, prefix, ids, PAGE, capacity, rank)


def binary_fixture(params):
    mask, prefix, *rest = params
    pages = TILE // PAGE
    ends = torch.arange(pages - 1, prefix.shape[1] + pages - 1, pages).clamp_max(prefix.shape[1] - 1)
    return (mask.to(torch.int8), prefix[:, ends], *rest)


def oracle(mask, prefix, ids, block, capacity, rank):
    """Enumerate selected rows in owner order, independent of prefix counts."""
    rows = mask.shape[1]
    local = torch.full((capacity,), -1, dtype=torch.int64)
    dest = torch.full((8, capacity), -1, dtype=torch.int32)
    for owner in range(8):
        selected = mask[owner].nonzero().flatten()[:capacity]
        dest[owner, : len(selected)] = owner * rows + selected
        if owner == rank:
            local[: len(selected)] = ids[selected // block].long() * block + selected % block
    return local, dest.flatten()


def grouped(mask, prefix, ids, block, capacity, rank):
    """Visit tiles in reverse to catch output overlaps and owner carry."""
    rows = mask.shape[1]
    stride = TILE if mask.dtype == torch.int8 else block
    local = torch.full((capacity,), -1, dtype=torch.int64)
    dest = torch.full((8, capacity), -1, dtype=torch.int32)
    for owner in range(7, -1, -1):
        for start in reversed(range(0, rows, TILE)):
            stop = min(rows, start + TILE)
            begin = int(prefix[owner, start // stride - 1]) if start else 0
            end = min(int(prefix[owner, (stop - 1) // stride]), capacity)
            if end <= begin:
                continue
            if (dest[owner, begin:end] >= 0).any():
                raise AssertionError("Overlapping DMA intervals")
            selected = torch.arange(start, stop)[mask[owner, start:stop].bool()][: end - begin]
            dest[owner, begin:end] = owner * rows + selected
            if owner == rank:
                local[begin:end] = ids[selected // block].long() * block + selected % block
    return local, dest.flatten()


def compare(observed, expected):
    for actual, ref in zip(observed, expected, strict=True):
        torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)


def guards(params, expected):
    mask, prefix, ids, _, capacity, rank = params
    backing, guarded = [], []
    for ref in expected:
        raw = torch.full((len(ref) + 32,), GUARD, dtype=ref.dtype)
        raw[16:-16] = -1
        backing.append(raw.to(mask.device))
        raw[16:-16] = ref
        guarded.append(raw)
    options = (TILE,) if mask.dtype == torch.int8 else ()
    torch.ops.dcp8_fused.slots_(mask, prefix, ids, rank, *(x[16:-16] for x in backing), *options)
    compare(backing, guarded)
    if len(backing[0]) != capacity + 32:
        raise AssertionError("Local guard shape")


def timing(fn, params, args):
    for _ in range(args.warmup):
        fn(*params)
    torch.npu.synchronize()
    samples = []
    for _ in range(args.rounds):
        start = time.perf_counter()
        for _ in range(args.iters):
            fn(*params)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000 / args.iters)
    return dict(round_ms=samples, median_ms=median(samples))


def check_provider_isolation(device, ordinary, provider):
    """Keep the ordinary planner on Triton after this process has used the BF16 plugin."""
    planner = run_path(str(ROOT / "vllm_ascend/attention/context_parallel/sfa_dcp_on_demand.py"))
    pages, rank, capacity = 17, 6, 5
    ids = torch.arange(pages, dtype=torch.int64) + (1 << 35)
    inputs = (
        torch.tensor([[0, 127, 128, 255]], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([256], dtype=torch.int32),
        ids,
        torch.tensor([[rank * pages + 15, rank * pages + 16]], dtype=torch.int32),
    )
    metadata = tuple(t.to(device) for t in inputs)
    mask = torch.zeros((8, pages * PAGE), dtype=torch.int8)
    mask[0, :capacity] = 1
    mask[rank, [1920, 2047, 2048, 2175]] = 1
    expected = oracle(mask, None, ids, PAGE, capacity, rank)

    def reduce_mask(binary):
        binary[0, :capacity].fill_(1)

    for selected in (provider, ordinary):
        with SlotSubmissions() as dispatched:
            plan = planner["build_on_demand_kv_plan"](
                *metadata,
                block_size=PAGE,
                dcp_size=8,
                dcp_rank=rank,
                num_actual_tokens=1,
                reduce_mask=reduce_mask,
                kernels=selected,
            )
        if selected is provider:
            if dispatched.calls.count(("slots_", TILE)) != 1:
                raise AssertionError(f"Expected BF16 tile dispatch, got {dispatched.calls}")
        elif dispatched.calls:
            raise AssertionError(f"Ordinary planner used fused operators {dispatched.calls}")
        if plan.owner_counts != (5, 0, 0, 0, 0, 0, 4, 0):
            raise AssertionError(f"Unexpected live counts {plan.owner_counts}")
        compare((plan.local_slots, plan.dest_slots), expected)

    # Simulate an output failing the second ND check after prefix creation.
    # The per-page Triton kernel must rebuild 17 counts from the two tiles.
    binary = mask.to(device)
    prefix = provider.binary_tile_prefix(binary, metadata[3], PAGE)
    if prefix is None or prefix.shape != (8, 2):
        raise AssertionError("Expected a complete tile and a short final tile")
    with patch.object(ordinary, "_planner_op", return_value=None), SlotSubmissions() as dispatched:
        actual = provider.hits_to_slots(binary, prefix, metadata[3], PAGE, capacity, rank)
    if dispatched.calls:
        raise AssertionError(f"Declined slot call used fused operators {dispatched.calls}")
    compare(actual, expected)
    print(json.dumps(dict(ordinary_plan_exact=True, eligibility_fallback_exact=True)), flush=True)


def run(args, candidate=None, baseline=None):
    cases = [
        (1, "empty", 0, False, False),
        (16, "one", 0, True, False),
        (17, "one", 7, True, False),
        (17, "signed", 7, True, False),
        (17, "signed", 1, False, True),
        (33, "tail", 3, True, False),
        (63, "tail", 7, False, True),
        (65, "full", 4, True, False),
        (4104, "sparse", 1, False, False),
        (4104, "sparse", 5, True, False),
        (4104, "full", 3, False, False),
    ]
    if args.include_wide:
        cases.append((16385, "tail", 7, True, False))
    for case in cases:
        cpu = fixture(*case)
        expected = oracle(*cpu)
        compare(grouped(*cpu), expected)
        compact = binary_fixture(cpu)
        compare(grouped(*compact), expected)
        record = dict(case=case, cpu_exact=True, capacity=cpu[4], tiles=compact[1].shape[1])
        if candidate is not None:
            params = tuple(t.to(args.device) if torch.is_tensor(t) else t for t in cpu)
            guards(params, expected)
            binary = compact[0].to(args.device)
            counts = candidate.binary_tile_prefix(binary, params[2], PAGE)
            if counts is None:
                raise AssertionError("Expected the INT8 tile prefix on this build")
            torch.testing.assert_close(counts.cpu(), compact[1], rtol=0, atol=0)
            tiled = (binary, counts, *params[2:])
            guards(tiled, expected)
            with SlotSubmissions() as dispatched:
                compare(candidate.hits_to_slots(*params), expected)
                compare(candidate.hits_to_slots(*tiled), expected)
            calls = dispatched.calls
            if calls != [("slots_", PAGE), ("slots_", TILE)]:
                raise AssertionError(f"Unexpected dispatch {calls}")
            record.update(npu_exact=True, calls=calls, guards=True)
            if args.iters:
                record["tile_prefix"] = timing(candidate.binary_tile_prefix, (binary, params[2], PAGE), args)
                record["candidate"] = timing(candidate.hits_to_slots, tiled, args)
            for name, module in (("page_prefix_slots", candidate), ("baseline", baseline)):
                if module is None:
                    continue
                compare(module.hits_to_slots(*params), expected)
                if args.iters:
                    record[name] = timing(module.hits_to_slots, params, args)
            compare(params[:3], cpu[:3])
            compare(tiled[:2], compact[:2])
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", action="store_true")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--library", default=os.environ.get("DCP8_LIBRARY"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--include-wide", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1 or min(args.iters, args.warmup) < 0:
        parser.error("Use positive rounds and nonnegative iters and warmup")
    if args.npu and not args.library:
        parser.error("--npu requires --library or DCP8_LIBRARY")
    torch.set_num_threads(1)
    if not args.npu:
        run(args)
        return
    importlib.import_module("torch_npu")
    torch.npu.set_device(args.device)
    run_path(str(Path(__file__).with_name("stage_plugin.py")))["load_build"](args.library, "slots_")
    ordinary = kernels(ROOT, "_dcp8_slots")
    candidate = ordinary.dcp8_bf16_provider()
    baseline = kernels(args.baseline, "_dcp8_slots_baseline") if args.baseline else None
    with torch.npu.stream(torch.npu.Stream()):
        check_provider_isolation(args.device, ordinary, candidate)
        run(args, candidate, baseline)


if __name__ == "__main__":
    main()
