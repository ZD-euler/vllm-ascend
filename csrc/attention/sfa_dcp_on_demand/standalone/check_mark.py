# SPDX-License-Identifier: Apache-2.0
"""CPU oracle and single-NPU checks for the DCP8 marker."""

import argparse
import hashlib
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

PAGE = 128
GUARD = -0x5A5A5A5A  # Atomic MAX must expose stray writes of either 0 or 1.
DEFAULT = (
    "partner",
    "odd_full",
    "bad_table",
    "invalid",
    "empty",
    "mixed",
    "shared",
    "hot",
    "short",
    "boundary",
    "direct_end",
    "slim_begin",
    "slim_end",
    "bitmap_begin",
    "switch",
    "wide_short",
    "filter_1024",
    "filter_mixed",
    "filter_4096",
    "filter_sentinel",
    "filter_narrow",
    "filter_slim",
    "stripe_owner",
    "stripe_tail",
    "stripe_limit",
    "long",
    "wide",
)
ALL = (*DEFAULT, "fallback", "short_full", "short_full_328", "short_full_4104")
ROOT = Path(__file__).resolve().parents[4]


def inputs(name):
    """Return backing tensors, view extents and the compact dictionary size."""
    rows, width, cols, batch, pages = {
        "partner": (4, 32, 3, 1, 8),
        "odd_full": (1, 32, 3, 1, 8),
        "bad_table": (3, 1024, 4104, 2, 128),
        "invalid": (151, 37, 5, 3, 8),
        "empty": (79, 2051, 319, 3, 32),
        "mixed": (851, 2051, 4103, 5, 408),
        "shared": (347, 2048, 320, 3, 128),
        "hot": (2048, 2048, 4104, 8, 16),
        "short": (2048, 2048, 320, 8, 2560),
        "boundary": (99, 4096, 321, 1, 328),
        "direct_end": (103, 4096, 328, 2, 336),
        "slim_begin": (103, 4096, 329, 2, 336),
        "slim_end": (101, 2051, 384, 2, 392),
        "bitmap_begin": (51, 35, 385, 2, 392),
        "switch": (2048, 2048, 4104, 1, 4104),
        "wide_short": (1024, 2048, 6144, 4, 2048),
        "filter_1024": (12599, 1024, 4097, 1, 4104),
        "filter_mixed": (733, 2048, 4129, 3, 4144),
        "filter_4096": (173, 4096, 6144, 1, 6144),
        "filter_sentinel": (733, 2048, 385, 1, 392),
        "filter_narrow": (4221, 2048, 289, 3, 296),
        "filter_slim": (4801, 2048, 384, 3, 392),
        "stripe_owner": (97, 2048, 4107, 2, 4112),
        "stripe_tail": (97, 2048, 4105, 2, 4112),
        "stripe_limit": (1, 1024, 385, 1, 16),
        "long": (2048, 2048, 4104, 8, 32832),
        "wide": (521, 31, 6144, 3, 1024),
        "fallback": (43, 1025, 6145, 2, 128),
        "short_full": (65536, 2048, 320, 8, 2560),
        "short_full_328": (65536, 2048, 328, 8, 2560),
        "short_full_4104": (65536, 2048, 4104, 8, 2560),
    }[name]
    rng = torch.Generator().manual_seed(20261222 + cols)
    strided = name in (
        "partner",
        "invalid",
        "mixed",
        "shared",
        "boundary",
        "wide",
        "fallback",
        "direct_end",
        "slim_begin",
        "slim_end",
        "bitmap_begin",
        "filter_mixed",
        "stripe_owner",
        "stripe_tail",
    )
    raw = torch.zeros((rows, width + 11 * strided), dtype=torch.int32)
    table = torch.zeros((batch, cols + 7 * strided), dtype=torch.int32)
    table[:, :cols] = torch.arange(batch * cols).view(batch, cols) % pages
    requests = torch.arange(rows, dtype=torch.int32) * batch // rows
    visible = torch.full((rows,), cols * PAGE, dtype=torch.int32)
    topk = raw[:, :width]
    if not name.startswith(("short_full", "filter_")):
        topk.random_(0, cols * PAGE, generator=rng)
    if name == "partner":
        topk.fill_(31)
        visible[:] = torch.tensor([3, 3, 0, 2])
        topk[0, :5] = torch.tensor([127, 128, 216, 1, 0])
        topk[1, 3] = 3
        topk[3, 2] = 0
    elif name == "odd_full":
        visible.fill_(31)
        topk.fill_(217)
        topk[0, 31] = 4
        table[0, 2] = -1
    elif name == "bad_table":
        table[:, 17] = pages
        topk.fill_(83)
        topk[-1, -1] = 17 * PAGE + 63
    elif name == "empty":
        visible.zero_()
    elif name in ("direct_end", "slim_begin", "slim_end", "bitmap_begin"):
        topk.fill_(31)
        topk[:, :8] = torch.tensor([0, 1, 127, 128, 255, 256, cols * PAGE - 2, cols * PAGE - 1])
        topk[1, 8:12] = torch.tensor([-(2**31), -1, cols * PAGE, 2**31 - 1])
        # A partner below the visible bound is included even at an odd K.
        visible[-1] = 3
        topk[-1, 3] = 2
        table[1, cols - 1] = 0
    elif name == "switch":
        # Late high hits must preserve earlier low hits on the same core.
        topk.fill_(381)
        topk[-6, 0] = 63
        topk[-5, 0] = 384 * PAGE - 1
        topk[-1, :2] = torch.tensor([384 * PAGE, cols * PAGE - 1])
    elif name == "wide_short":
        # High columns stay legal. Only the actual candidate values are low.
        topk.remainder_(384 * PAGE)
        topk[:, 0] = 384 * PAGE - 1
        topk[-1, 1] = -(2**31)
    elif name == "filter_1024":
        # On 48 AIVs each core crosses a 256-row metadata boundary and
        # finishes with two or three rows. Each row introduces one new word.
        topk.fill_(31)
        word = (torch.arange(rows, dtype=torch.int32)[:, None] + 1) * 32
        topk[:, -8:] = word + torch.tensor([0, 1, 1, 15, 16, 30, 31, 31])
        table[0, cols - 1] = -1  # Unused padding must leave the sentinel clear.
    elif name == "filter_mixed":
        # A long run spans cores. Short runs switch requests inside DMA
        # batches and revisit the same logical tokens with different mappings.
        requests.zero_()
        requests[5:10] = torch.tensor([1, 0, 2, 1, 0])
        requests[401:414] = 1
        requests[-89:] = 2
        table[1, 0] = pages - 1
        table[1, 1:] = -1
        table[2, :2] = 0  # Intra-request aliases and a shared physical page.
        topk.fill_(31)
        topk[:, :2] = torch.tensor([127, 128])
        topk[:, -1] = 4096 * PAGE + torch.arange(rows)
        short = requests == 1
        visible[short] = 7
        topk[short, :9] = torch.tensor([0, 1, 2, 3, 4, 5, 5, 6, 7], dtype=torch.int32)
        # One partial row inside the long request requires the per-row path.
        visible[217] = 3
        topk[217, 3:5] = torch.tensor([2, 47])
    elif name == "filter_4096":
        # Every lane misses, including the final token of the largest bitmap.
        topk.copy_(torch.arange(cols * PAGE - rows * width, cols * PAGE, dtype=torch.int32).view_as(topk))
    elif name == "filter_sentinel":
        # Only the last batch supplies an out-of-range token.
        topk.fill_(15)
        topk[-1, -2:] = torch.tensor([cols * PAGE - 1, 2**31 - 1])
    elif name in ("filter_narrow", "filter_slim"):
        # Enough work per AIV to use filtering on a small table. Each
        # successive row adds a fresh bit among many duplicate candidates.
        topk.fill_(31)
        topk[:, 0] = torch.arange(rows, dtype=torch.int32) + PAGE
        topk[:, -1] = cols * PAGE - 1
        table[1, cols - 1] = 0
    elif name in ("stripe_owner", "stripe_tail"):
        # An owner-major table with a byte stride larger than UINT16_MAX.
        # Touch two full stripes, isolated sign bits around summary block
        # boundaries, and a partial final stripe separated by empty tiles.
        column = torch.arange(cols, dtype=torch.int32)
        table[:, :cols] = column % 8 * (pages // 8) + column // 8
        table[0, 13] = table[0, 12]  # Almost regular, with one alias.
        table[1, 8:16] = 0  # Zero stride and a cross-request alias.
        table[:, 16:1023] = -1  # Unused padding must not set the sentinel.
        active = torch.cat((column[:16], column[[1023, 1024, 2047, 2049]], column[4096:]))
        topk.fill_(15)
        topk[:, : len(active)] = active * PAGE + (active % 8) * 16 + 15
        topk[:, -2] = requests * PAGE + 63
        if name == "stripe_tail":
            # Only nine pages expand in the final tile. Leave a unique hit
            # in lane nine of the previous active tile, mapped away from
            # physical page zero. Leaking that lane to page zero is visible.
            topk[:, -3] = (2048 + 9) * PAGE
            topk[-1, -1] = 2**31 - 1
    elif name == "stripe_limit":
        # All eight pages have hits and equal strides, but the last page
        # is exactly one past the dictionary. Only the sentinel may be set
        # there. A full-page transfer would overwrite the trailing guard.
        stripe = torch.arange(8, dtype=torch.int32)
        table[0, :8] = pages - 2 * (7 - stripe)
        topk.fill_(63)
        topk[0, :8] = stripe * PAGE + 63
    elif name in ("invalid", "mixed", "wide", "fallback"):
        # Arbitrary row order forces private-bitmap resets inside a DMA batch.
        requests[10:30:2] = 1
        table[:, 0:5] = torch.tensor([0, -1, pages, 0x7FC00001, pages - 1])
        table[:, cols - 1] = 2
        visible[::17] = 3
        visible[-5:] = 0
        topk[:, :9] = torch.tensor([0, 128, 256, 1, 384, -1, cols * PAGE, 2**31 - 1, -(2**31)])
        topk[:, 9:13] = torch.tensor([512, 127, 63, cols * PAGE - 1])
        if name == "mixed":
            # An empty request and a short request sharing a page with a long one.
            requests[requests == 2] = 3
            table[1, 4:] = -1
            topk[:, 13:] %= 97
            topk[requests == 1, 0] = 7
    elif name == "shared":
        table[:, :cols] = torch.arange(cols) % 17
        topk[:, 0] = requests * PAGE + 63
    elif name == "hot":
        table.fill_(0)
        topk.fill_(72)
        topk[::13, -1] = 73
    elif name in ("long", "short") or name.startswith("short_full"):
        history = 524288 if name == "long" else 32768
        query = rows // batch
        if name.startswith("short_full"):
            # Keep identical causal queries, the same compact dictionary
            # and the same 320 live columns at each padded table width.
            rng.manual_seed(20261222)
            table.fill_(-1)
            table[:, :320] = torch.arange(batch * 320, dtype=torch.int32).view(batch, 320)
        for req, group in enumerate(topk.split(query)):
            pool = torch.randperm(history, dtype=torch.int32, generator=rng)[:10240]
            # Limit temporary storage even for BS8 x 8192 x 2048.
            for piece in group.split(256):
                piece.copy_(pool[torch.arange(piece.numel()) % len(pool)].view_as(piece))
            group[:, -1] = history + torch.arange(query)
            visible[req * query : (req + 1) * query] = history + 1 + torch.arange(query)
    return (raw, requests, visible, table), width, cols, pages


def views(tensors, width, cols):
    raw, requests, visible, table = tensors
    topk = raw[:, :width]
    return (topk[:, None] if width % 2 == 0 else topk), requests, visible, table[:, :cols]


def oracle(args, pages):
    """Map each candidate independently, including tile padding at the sentinel."""
    x, req, vis, table = args
    x = x.flatten(1)
    width = x.shape[1]
    tile = min(1024, max(32, 1 << (width - 1).bit_length()))
    result = torch.zeros(pages * PAGE + 1, dtype=torch.int32)
    result[-1] = int(len(x) > 0 and width % tile != 0)
    lanes = torch.arange(width)
    for start in range(0, len(x), 256):
        sl = slice(start, start + 256)
        values, length = x[sl].long(), vis[sl, None]
        valid = (lanes < length) | ((lanes == length) & (length % 2 == 1) & (values < length))
        columns = values // PAGE
        valid &= (columns >= 0) & (columns < table.shape[1])
        page = table[req[sl, None].long(), columns.masked_fill(~valid, 0)]
        valid &= (page >= 0) & (page < pages)
        slots = page.long() * PAGE + values % PAGE
        slots.masked_fill_(~valid, len(result) - 1)
        result |= (torch.bincount(slots.flatten(), minlength=len(result)) != 0).int()
    return result


def cpu_union(args, pages):
    """Independent model of request-local membership and aliased page MAX."""
    x, req, vis, table = args
    x = x.flatten(1)
    width = x.shape[1]
    pad = width < 32 or (width & (width - 1) if width < 1024 else width % 1024)
    invalid = bool(pad and len(x))
    limit = table.shape[1] * PAGE
    hits = torch.zeros((pages, PAGE), dtype=torch.int32)
    for request, mapping in enumerate(table):
        seen = torch.zeros(limit + 1, dtype=torch.bool)
        selected = (req == request).nonzero().flatten()
        for part in selected.split(256):
            if not len(part):
                continue
            rows = x[part].clone()
            for row, length in zip(rows, vis[part].tolist(), strict=True):
                count = max(0, min(length, width))
                if count < width and count % 2 and 0 <= row[count] < count:
                    count += 1
                row[count:] = -1
            rows[(rows < 0) | (rows >= limit)] = limit
            seen |= torch.bincount(rows.flatten().long(), minlength=limit + 1) != 0
        invalid |= bool(seen[-1])
        values = seen[:-1].reshape(-1, PAGE)
        for column, page in enumerate(mapping.tolist()):
            if 0 <= page < pages:
                hits[page] |= values[column].int()
            elif values[column].any():
                invalid = True
    return torch.cat((hits.flatten(), torch.tensor([int(invalid)], dtype=torch.int32)))


def load_kernels(root, name):
    path = Path(root) / "vllm_ascend/ops/triton/dcp/sfa_on_demand.py"
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def require_equal(actual, expected, context):
    if not torch.equal(actual, expected):
        idx = (actual != expected).flatten().nonzero()[0].item()
        raise AssertionError(
            f"{context}: first mismatch at {idx}, got {actual.flatten()[idx]}, expected {expected.flatten()[idx]}"
        )


def timings(fn, params, scratch, warmup, iters, rounds):
    def run():
        scratch.zero_()
        fn(*params, PAGE, scratch)

    for _ in range(warmup):
        run()
    torch.npu.synchronize()
    samples = []
    for _ in range(rounds):
        start = time.perf_counter()
        for _ in range(iters):
            run()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000 / iters)
    return {"round_ms": samples, "median_ms": median(samples)}


def raw_timings(params, scratch, expected, args):
    """Direct operator, preallocated scratch. Clear outside the timed interval."""
    op = torch.ops.dcp8_fused.mark_
    scratch.zero_()
    op(*params, scratch)
    require_equal(scratch.cpu(), expected, "forced mark_ from zeros")
    for _ in range(args.warmup):
        op(*params, scratch)
    samples = []
    for _ in range(args.rounds):
        scratch.zero_()
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(args.iters):
            op(*params, scratch)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000 / args.iters)
        require_equal(scratch.cpu(), expected, "forced mark_ accumulated")
    return {
        "operator": "dcp8_fused::mark_",
        "timed_submissions": args.rounds * args.iters,
        "includes_zero": False,
        "round_ms": samples,
        "median_ms": median(samples),
    }


def library_info(path):
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[-1].endswith("/libdcp8_kernel.so"):
            mapped.add(Path(parts[-1]).resolve(strict=True))
    if len(mapped) != 1:
        raise RuntimeError(f"Expected one mapped DCP8 kernel library, found {mapped}")
    kernel = mapped.pop()
    return {
        "binding": str(path),
        "binding_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "kernel": str(kernel),
        "kernel_sha256": hashlib.sha256(kernel.read_bytes()).hexdigest(),
    }


def check(name, args, candidate=None, baseline=None):
    tensors, width, cols, pages = inputs(name)
    cpu = views(tensors, width, cols)
    expected = oracle(cpu, pages)
    require_equal(cpu_union(cpu, pages), expected, f"{name} CPU")
    record = dict(
        case=name,
        rows=len(cpu[0]),
        width=width,
        columns=cols,
        candidates=cpu[0].numel(),
        dictionary_slots=pages * PAGE,
        cpu_exact=True,
        live=int(expected[:-1].sum()),
        sentinel=int(expected[-1]),
    )
    if candidate is None:
        print(json.dumps(record), flush=True)
        return
    device = tuple(t.to(args.device) for t in tensors)
    params = views(device, width, cols)
    storage = torch.full((len(expected) + 2 * PAGE,), GUARD, dtype=torch.int32)
    storage[PAGE:-PAGE] = 0
    storage[PAGE + 5] = 1
    backing = storage.to(args.device)
    scratch = backing[PAGE:-PAGE]
    calls = []
    lookup = candidate._planner_op

    def counted(op_name, *values):
        op = lookup(op_name, *values)
        if op is None:
            return None

        def submit(*inputs):
            op(*inputs)
            calls.append(op_name)

        return submit

    with patch.object(candidate, "_planner_op", counted):
        for repeat in range(2):
            candidate.mark_hits_into_scratch(*params, PAGE, scratch)
            storage[PAGE:-PAGE] |= expected
            require_equal(backing.cpu(), storage, f"{name} repeat={repeat}, guards and sentinel")
    expected_calls = [] if name == "fallback" else ["mark_", "mark_"]
    if calls != expected_calls:
        raise AssertionError(f"{name}: unexpected dispatch {calls}")
    for original, observed in zip(tensors, device, strict=True):
        require_equal(observed.cpu(), original, f"{name} input mutation")
    record.update(npu_exact=True, calls=calls, guards=True, **args.library_info)
    if args.raw and cols <= 6144:
        record["raw"] = raw_timings(params, scratch, expected, args)
    for key, module in (("candidate", candidate), ("baseline", baseline)):
        if module is None:
            continue
        if args.iters:
            record[key] = timings(module.mark_hits_into_scratch, params, scratch, args.warmup, args.iters, args.rounds)
        else:
            scratch.zero_()
            module.mark_hits_into_scratch(*params, PAGE, scratch)
        require_equal(scratch.cpu(), expected, f"{name} {key} from zeros")
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=ALL, default=DEFAULT)
    parser.add_argument("--npu", action="store_true")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--library", default=os.environ.get("DCP8_LIBRARY"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--raw", action="store_true", help="Also time direct mark_ calls, excluding scratch zeroing")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1 or min(args.iters, args.warmup) < 0:
        parser.error("Use positive rounds and nonnegative iters and warmup")
    if args.npu and not args.library:
        parser.error("--npu requires --library or DCP8_LIBRARY")
    if args.raw and (not args.npu or not args.iters):
        parser.error("--raw requires --npu and positive --iters")
    torch.set_num_threads(1)
    if not args.npu:
        for name in args.cases:
            check(name, args)
        return
    importlib.import_module("torch_npu")
    torch.npu.set_device(args.device)
    path = Path(args.library).resolve(strict=True)
    run_path(str(Path(__file__).with_name("stage_plugin.py")))["load_build"](path, "mark_")
    args.library_info = library_info(path)
    candidate = load_kernels(ROOT, "_dcp8_mark")
    candidate.mark_hits_into_scratch = candidate.dcp8_bf16_provider().mark_hits_into_scratch
    baseline = load_kernels(args.baseline, "_dcp8_mark_baseline") if args.baseline else None
    with torch.npu.stream(torch.npu.Stream()):
        for name in args.cases:
            check(name, args, candidate, baseline)


if __name__ == "__main__":
    main()
