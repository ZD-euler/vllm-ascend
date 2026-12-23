# SPDX-License-Identifier: Apache-2.0
"""Shared validation helpers for the scale and stream experiments."""

import argparse
import hashlib
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

OPS = ("mark_", "slots_", "pack_", "scatter_")


def arguments(parser):
    parser.add_argument("--library", type=Path, help="Register one test build of libdcp8_fused.so")
    for name in OPS:
        parser.add_argument(
            f"--expect-{name[:-1]}",
            action=argparse.BooleanOptionalAction,
            default=None if name == "scatter_" else False,
            help="Require every applicable validation call to use this fused operator",
        )


def expectations(args, parser):
    if args.expect_scatter is None:
        args.expect_scatter = args.library is not None
    args.expected = {name: getattr(args, f"expect_{name[:-1]}") for name in OPS}
    if (args.backend == "gloo" and args.library) or (any(args.expected.values()) and not args.library):
        parser.error("Fused operators require HCCL and --library")


def all_ranks(values, device):
    local = torch.tensor(values, dtype=torch.int32, device=device)
    rows = torch.empty(dist.get_world_size() * local.numel(), dtype=local.dtype, device=device)
    dist.all_gather_into_tensor(rows, local)
    return rows.view(dist.get_world_size(), -1).cpu().tolist()


def library_info(args, device):
    """Report the binding plus the actual mapped Ascend C kernel, including its resolved path."""
    if not args.library:
        return {"library": None, "library_sha256": None, "kernel_sha256": None}
    path = args.library.resolve(strict=True)
    if str(path) not in torch.ops.loaded_libraries:
        raise RuntimeError(f"Unregistered library {path}")
    # CANN builds put libdcp8_kernel.so under lib/. A stale LD_LIBRARY_PATH
    # can resolve a different file, so fingerprint the mapped DSO directly.
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[-1].endswith("/libdcp8_kernel.so"):
            mapped.add(Path(parts[-1]).resolve(strict=True))
    if len(mapped) != 1:
        raise RuntimeError(f"Expected one mapped DCP8 kernel library, found {mapped}")
    kernel = mapped.pop()
    binding_sha, kernel_sha = (hashlib.sha256(p.read_bytes()).digest() for p in (path, kernel))
    hashes = all_ranks(list(binding_sha + kernel_sha), device)
    if any(row != hashes[0] for row in hashes):
        raise AssertionError("DCP8 binding or device kernel SHA256 differs between ranks")
    return {
        "library": str(path),
        "library_sha256": binding_sha.hex(),
        "kernel_library": str(kernel),
        "kernel_sha256": kernel_sha.hex(),
        "library_hashes_verified_ranks": len(hashes),
    }


@contextmanager
def submissions():
    """Observe successful dispatcher calls even when the worker holds bound overloads."""
    calls = dict.fromkeys(OPS, 0)

    class CountSubmissions(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            name = getattr(getattr(func, "_schema", None), "name", "")
            if name.startswith("dcp8_fused::"):
                calls[name.split("::")[1]] += 1
            return output

    with CountSubmissions():
        yield calls


def verify(calls, expected, device, *, plans, transfers):
    want = {name: (plans if name in ("mark_", "slots_") else transfers) if expected.get(name) else 0 for name in OPS}
    observed = [dict(zip(OPS, row, strict=True)) for row in all_ranks([calls[name] for name in OPS], device)]
    if any(row != want for row in observed):
        raise AssertionError(f"Unexpected fused submissions by rank, {want=}, {observed=}")
    return {"validation_calls": calls, "validation_calls_by_rank": observed}
