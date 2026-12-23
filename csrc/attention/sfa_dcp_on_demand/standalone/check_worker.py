# SPDX-License-Identifier: Apache-2.0
"""Exercise the worker's package loader and DCP8 transfer on a single NPU.

Without --package, use the installed plugin. The test accepts a staged Python
package, never a library path. It models MAX and AllGather with local tensors.
No weights, distributed process group, model runner or device peers are needed.
"""

import argparse
import importlib
import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch

WORLD = 8
BLOCK = 128
WIDTHS = (512, 64)
CP = "vllm_ascend.attention.context_parallel"


def load(name, path):
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def worker_modules(root):
    # Load the actual package files in this fresh process. Their own paths
    # determine where the worker looks for the optional, fixed-name DSOs.
    def resolve(name):
        if root is None:
            return importlib.import_module(name)
        return load(name, root.resolve().joinpath(*name.split(".")).with_suffix(".py"))

    loader = resolve(CP + ".dcp8_fused")
    ops = resolve(CP + ".sfa_dcp_on_demand")
    kernels = resolve("vllm_ascend.ops.triton.dcp.sfa_on_demand")
    return loader, ops, kernels


def inputs():
    # A and B share their first stripe. Physical page IDs differ from the
    # compact order, and some owners have no selected rows.
    ids = torch.tensor([2, 4, 1], dtype=torch.int32)
    columns = torch.arange(WORLD, dtype=torch.int32) * len(ids)
    table = torch.stack([torch.cat([columns + page for page in row]) for row in ((0, 1, 2), (0, 2, 1))])
    topk = torch.tensor(
        [
            [0, 127, 128, 256, 896, 1023, 2048, -1],
            [1, 129, 259, 386, 1024, 1409, 2049, -1],
            [0, 3, 128, 255, 895, 1024, 1025, -1],
        ],
        dtype=torch.int32,
    )
    ends = torch.tensor([2, 3], dtype=torch.int32)
    lengths = torch.tensor([2050, 1026], dtype=torch.int32)
    masks = []
    for rank in range(WORLD):
        local = topk.clone()
        local[0, 1] = 100 + rank
        mask = torch.zeros((WORLD, len(ids) * BLOCK), dtype=torch.int8)
        for row, tokens in enumerate(local.tolist()):
            for token in tokens:
                if token < 0:
                    continue
                page, position = divmod(token, BLOCK)
                stripe, owner = divmod(page, WORLD)
                bank = (0, 1, 2)[stripe] if row < 2 else (0, 2, 1)[stripe]
                mask[owner, bank * BLOCK + position] = 1
        masks.append((local[:, None], mask))
    return ids, table, ends, lengths, masks


def layerwise(rank, device):
    # All fields share one offset allocation and use a fractional-row page gap.
    pitch = BLOCK * sum(WIDTHS) + 16
    rng = torch.Generator().manual_seed(9119 + rank)
    raw = torch.randint(0, 256, (2 * (16 + 5 * pitch),), dtype=torch.uint8, generator=rng)
    source = raw.to(device).view(torch.bfloat16)
    cpu = raw.view(torch.bfloat16)
    fields, refs = [], []
    offset = 16
    for width in WIDTHS:
        shape, strides = (5, BLOCK, 1, width), (pitch, width, width, 1)
        fields.append(source.as_strided(shape, strides, offset))
        refs.append(cpu.as_strided(shape, strides, offset))
        offset += BLOCK * width
    return tuple(fields), tuple(refs)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_dispatch(loader, ops, cache, topk, fallback):
    require(not loader._registered(), "test requires a process without a preloaded DCP8 library")
    for fields, world, block in (
        (cache, 4, BLOCK),
        (cache, WORLD, 64),
        (cache[:1], WORLD, BLOCK),
        (tuple(x.half() for x in cache), WORLD, BLOCK),
        ((cache[0], cache[1][..., :32]), WORLD, BLOCK),
    ):
        require(not ops.use_dcp8_fused(fields, topk, world, block), "unexpected plugin eligibility")
    require(not loader._registered(), "unsupported layout triggered registration")
    for _ in range(2):
        require(ops.use_dcp8_fused(cache, topk, WORLD, BLOCK) == (not fallback), "worker loader outcome")
    if fallback:
        require(not loader._registered(), "a fallback worker registered fused operators")
        return set()
    manifest = json.loads((loader._DIRECTORY / "manifest.json").read_text())
    enabled = set(manifest["operators"])
    require(loader._registered() == enabled, "manifest and actual registration differ")
    return enabled


class LocalGather:
    """Only the eight-rank transport is simulated. The production wait hook runs."""

    def __init__(self, wire, sends):
        self.wire, self.sends = wire, sends
        self.joins = 0

    def wait(self):
        self.joins += 1
        torch.cat(self.sends, out=self.wire)


def verify_protocol(ops, kernels, device, enabled):
    ids, table, ends, lengths, inputs_by_rank = inputs()
    union = torch.stack([mask for _, mask in inputs_by_rank]).amax(0)
    selected = [bank.nonzero().flatten() for bank in union]
    counts = tuple(len(indices) for indices in selected)
    capacity = max(counts)
    expected_dest = torch.full((WORLD, capacity), -1, dtype=torch.int32)
    expected_wire = []
    for owner, indices in enumerate(selected):
        expected_dest[owner, : len(indices)] = indices + owner * union.shape[1]
    sends = []
    metadata = tuple(t.to(device) for t in (ends, lengths, ids, table))
    global_mask = union.to(device)
    max_calls = 0
    for rank, (topk, local_mask) in enumerate(inputs_by_rank):
        cache, refs = layerwise(rank, device)
        tokens = topk.to(device)
        require(kernels.can_use_triton(tokens, cache), "Triton path unavailable for worker check")

        def reduce(mask, expected=local_mask):
            nonlocal max_calls
            require(mask.dtype == torch.int8 and torch.equal(mask.cpu(), expected), "local marker mismatch")
            mask.copy_(global_mask)
            max_calls += 1

        plan = ops.build_on_demand_kv_plan(
            tokens,
            *metadata,
            block_size=BLOCK,
            dcp_size=WORLD,
            dcp_rank=rank,
            num_actual_tokens=len(topk),
            reduce_mask=reduce,
            kernels=kernels,
            query_cache=ops.OnDemandQueryCache(),
        )
        require(plan.owner_counts == counts and plan.rows_per_rank == capacity, "wrong equalized capacity")
        require(torch.equal(plan.dest_slots.cpu(), expected_dest.flatten()), "wrong destinations or padding")
        indices = selected[rank]
        pages, offsets = ids[indices // BLOCK].long(), indices % BLOCK
        physical = torch.full((capacity,), -1, dtype=torch.int64)
        physical[: len(indices)] = pages * BLOCK + offsets
        require(torch.equal(plan.local_slots.cpu(), physical), "wrong physical slots or padding")
        transfer = ops.prepare_on_demand_kv(cache, plan, kernels=kernels, use_fused=bool(enabled))
        require(transfer.field_major, "unexpected wire layout")
        sends.append(transfer.send)
        planes = []
        for field, width in zip(refs, WIDTHS, strict=True):
            plane = torch.zeros((capacity, width * 2), dtype=torch.uint8)
            plane[: len(indices)] = field[pages, offsets, 0].view(torch.uint8)
            planes.append(plane.flatten())
        expected_wire.append(torch.cat(planes))
        if rank == 0:
            receiver = transfer
    require(max_calls == WORLD, "expected exactly one mask MAX per logical rank")
    wire = sends[0].new_empty((WORLD * capacity, 1, sum(WIDTHS)))
    gather = LocalGather(wire, sends)
    receiver.wait(gather)
    require(gather.joins == 1, "wrong number of AllGather waits")
    fields = receiver.scatter(wire, block_size=BLOCK, split_sizes=WIDTHS)
    require(torch.equal(wire.cpu().view(torch.uint8).flatten(), torch.cat(expected_wire)), "wire or padding mismatch")
    for owner, indices in enumerate(selected):
        start = 0
        for field, width in zip(fields, WIDTHS, strict=True):
            end = start + 2 * capacity * width
            ref = expected_wire[owner][start:end].view(capacity, width * 2)[: len(indices)]
            actual = field.view(WORLD, -1, width)[owner].cpu()[indices].view(torch.uint8)
            require(torch.equal(actual, ref), "selected KV bytes differ from raw physical rows")
            start = end
    return {"owner_counts": counts, "capacity": capacity, "gathered_bytes": wire.nbytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, help="Staged Python package root. Default uses the installed package.")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--expect-fallback", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    importlib.import_module("torch_npu")
    device = torch.device(args.device)
    torch.npu.set_device(device)
    importlib.import_module("vllm_ascend.utils").enable_custom_op()
    loader, ops, kernels = worker_modules(args.package)
    dispatch = load("_dcp8_dispatch", Path(__file__).with_name("bench_dispatch.py"))
    with torch.npu.stream(torch.npu.Stream()):
        cache, _ = layerwise(0, device)
        tokens = inputs()[-1][0][0].to(device)
        enabled = verify_dispatch(loader, ops, cache, tokens, args.expect_fallback)
        if enabled:
            kernels = kernels.dcp8_bf16_provider()
        with dispatch.submissions() as calls:
            result = verify_protocol(ops, kernels, device, enabled)
    torch.npu.synchronize()
    expected = {name: (1 if name == "scatter_" else WORLD) if name in enabled else 0 for name in dispatch.OPS}
    require(calls == expected, f"unexpected submissions {calls=} {expected=}")
    result.update(
        worker_loader=str(loader.__file__),
        registrations=sorted(enabled),
        verified_libraries=({name: str(loader._mapped_library(name)) for name in loader._LIBRARIES} if enabled else {}),
        submissions=calls,
        wire_and_selected_kv_bitwise_equal=True,
        mask_and_slots_exact=True,
        physical_devices=1,
        simulated_collectives=["mask MAX", "KV AllGather"],
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
