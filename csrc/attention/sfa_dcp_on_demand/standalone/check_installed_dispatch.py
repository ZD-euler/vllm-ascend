# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check an installed wheel's DCP prefill layer dispatch in a fresh single-NPU process.

Run outside the checkout with vLLM and a matching wheel containing the optional
plugin. Model initialization, projected KV inputs, TopK and peer traffic are
synthetic. The installed SFA execution hooks select and load their own operators.
"""

import argparse
import importlib
import json
from collections import Counter
from importlib.metadata import distribution
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

FIXTURE = SimpleNamespace(**run_path(str(Path(__file__).with_name("check_worker.py"))))
WORLD, BLOCK, WIDTHS = FIXTURE.WORLD, FIXTURE.BLOCK, FIXTURE.WIDTHS
require = FIXTURE.require


class Submissions(TorchDispatchMode):
    """Observe successful dispatcher calls even when the first layer registers them lazily."""

    def __init__(self):
        super().__init__()
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = getattr(getattr(func, "_schema", None), "name", "")
        if name.startswith("dcp8_fused::"):
            self.calls[name.split("::")[1]] += 1
        return result


def installed_module(dist, name):
    module = importlib.import_module(name)
    relative = Path(*name.split(".")).with_suffix(".py")
    expected = Path(dist.locate_file(relative)).resolve(strict=True)
    require(expected == Path(module.__file__).resolve(), f"Import came from outside the installed wheel: {name}")
    return module


def check_bytes(actual, expected, what):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype, f"Wrong {what} layout")
    observed = actual.cpu().contiguous().view(torch.uint8)
    require(torch.equal(observed, expected.contiguous().view(torch.uint8)), f"Wrong {what} bytes")


def wires(full, selected, capacity, sparse):
    """Build the peer payloads independently on CPU from compact physical pages."""
    if not sparse:
        return torch.cat(full, dim=-1).view(WORLD, -1, BLOCK, 1, sum(WIDTHS))
    rows = []
    for owner, indices in enumerate(selected):
        planes = []
        for field, width in zip(full, WIDTHS, strict=True):
            plane = torch.zeros(capacity, width, dtype=field.dtype)
            plane[: len(indices)] = field[owner, indices]
            planes.append(plane.flatten())
        rows.append(torch.cat(planes).view(capacity, 1, sum(WIDTHS)))
    return torch.stack(rows)


class Peers:
    """Rank zero supplies the actual send tensor. Seven peers use CPU reference data."""

    def __init__(self, masks, device):
        self.group = object()
        self.device = device
        self.local = masks[0][1]
        self.union = torch.stack([mask for _, mask in masks]).amax(0)
        self.selected = [bank.nonzero().flatten() for bank in self.union]
        self.capacity = max(map(len, self.selected))
        self.events = []
        self.pending = None

    def reduce(self, mask, *, op, group):
        require(group is self.group and op == torch.distributed.ReduceOp.MAX, "Unexpected reduction")
        check_bytes(mask, self.local, "rank-zero mask")
        mask.copy_(self.union.to(self.device))
        self.events.append("MAX")

    def gather(self, send, group, output=None):
        require(group is self.group and self.pending is None, "Unexpected or overlapping gather")
        check_bytes(send, self.payloads[0], "rank-zero KV send")
        if output is None:
            output = send.new_empty((WORLD * len(send), *send.shape[1:]))
        self.events.append("pages" if send.ndim == 4 else "rows")
        sends = [send, *self.payloads[1:].to(self.device).unbind()]
        self.pending = FIXTURE.LocalGather(output, sends)
        return output, self.pending

    def prepare(self, layer, ids):
        cache, local = FIXTURE.layerwise(layer * WORLD, self.device)
        refs = [local] + [FIXTURE.layerwise(layer * WORLD + rank, "cpu")[1] for rank in range(1, WORLD)]
        self.full = tuple(
            torch.stack([fields[i][ids.long()] for fields in refs]).view(WORLD, -1, width)
            for i, width in enumerate(WIDTHS)
        )
        self.payloads = wires(self.full, self.selected, self.capacity, sparse=layer > 0)
        return cache, local

    def finish(self, fields, layer):
        require(self.pending.joins == 1, "Each AllGather must be joined exactly once")
        self.pending = None
        for field, ref, width in zip(fields, self.full, WIDTHS, strict=True):
            actual = field.cpu().reshape(WORLD, -1, width)
            if layer:
                live = self.union.bool()
                actual, ref = actual[live], ref[live]
            check_bytes(actual, ref, f"layer {layer} restored field {width}")


def layer_impl(cp, layer, buffer, group):
    # Skip weight and process-group initialization. Keep the actual SFA
    # eligibility checks, IndexCache accessors, planner and gather methods.
    cls = cp.AscendSFADCPImpl
    impl = object.__new__(cls)
    impl._on_demand_kv = True
    impl._on_demand_layer_idx = layer
    impl._is_mtp_layer = impl._sharded_indexer = impl._local_topk = False
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl.is_pcp_decode_sharded = False
    impl.qk_rope_head_dim = WIDTHS[1]
    impl.dcp_size, impl.dcp_rank = WORLD, 0
    impl.dcp_group = impl.dcp_device_group = group
    impl.topk_indices_buffer = buffer
    impl.has_indexer = True
    impl.skip_topk = layer > 0
    return impl


def exercise(cp, loader, device, enabled):
    ids, table, ends, lengths, masks = FIXTURE.inputs()
    peers = Peers(masks, device)
    topk = masks[0][0].to(device)
    buffer = torch.full_like(topk[:, 0], -1)
    # The final two queries share a physical slot in the synthetic page table.
    # Derive rank zero's actual cache positions from the request coordinates.
    positions = []
    for request, (start, end) in enumerate(zip([0, *ends.tolist()[:-1]], ends.tolist(), strict=True)):
        for token in range(int(lengths[request]) - (end - start), int(lengths[request])):
            page, offset = divmod(token, BLOCK)
            compact = int(table[request, page])
            require(compact < len(ids), "Expected rank-zero query slot")
            positions.append((int(ids[compact]), offset))
    slots = torch.tensor([page * BLOCK + offset for page, offset in positions], dtype=torch.int32, device=device)
    local_table = ids[table[:, ::WORLD].long()].to(device)
    local_lengths = (lengths // (WORLD * BLOCK) * BLOCK + (lengths % (WORLD * BLOCK)).clamp_max(BLOCK)).to(device)
    context = cp.DCPContext(slots, local_table, local_lengths, ids.to(device), table.to(device))
    metadata = cp.AscendSFADCPMetadata(
        num_actual_tokens=len(topk),
        num_input_tokens=len(topk),
        num_prefills=len(lengths),
        block_size=BLOCK,
        slot_mapping=slots,
        seq_lens=lengths.to(device),
        seq_lens_cpu=lengths,
        cum_query_lens=ends.to(device),
        block_table=table.to(device),
        sin=None,
        cos=None,
        dcp_context=context,
    )

    def write_projected(values, cos, sin, cache, write_slots, meta):
        # The fixture supplies already normalized and rotated values.
        require(write_slots is slots and meta is metadata, "Unexpected cache write metadata")
        for field, rows in zip(cache, values.split(WIDTHS, dim=-1), strict=True):
            for row, (page, offset) in enumerate(positions):
                field[page, offset, 0].copy_(rows[row])
        return None, None

    first_plan = previous = None
    trace = []
    with (
        patch.object(cp, "all_gather_async", peers.gather),
        patch.object(torch.distributed, "all_reduce", peers.reduce),
        Submissions() as submissions,
    ):
        for layer in range(3):
            impl = layer_impl(cp, layer, buffer, peers.group)
            cache, refs = peers.prepare(layer, ids)
            inputs = torch.stack([torch.cat([field[p, r, 0] for field in refs]) for p, r in positions]).to(device)
            for field in cache:
                for page, offset in positions:
                    field[page, offset, 0].zero_()
            impl._exec_kv_local = write_projected
            impl.exec_kv(inputs, None, None, cache, slots, metadata)
            require((context.gather_context is not None) == bool(layer), "Wrong early follower launch")
            impl._on_kv_cache_written(cache, metadata)
            transfer = context.gather_context.on_demand
            if layer == 0:
                require(transfer is None and not loader._namespace_ops(), "Indexer selected the plugin")
                impl._before_indexer(metadata)
                impl._update_indexcache_topk_indices(topk)
            else:
                require(
                    transfer is not None and transfer.field_major and transfer._use_fused, "Follower skipped plugin"
                )
                require(loader._registered() == enabled, "Missing or unexpected plugin registration")
                if layer == 1:
                    first_plan = context.shared_kv_plan.plan
                else:
                    require(context.shared_kv_plan.plan is first_plan, "Second follower rebuilt the plan")
                    require(not torch.equal(previous, transfer.send.cpu().view(torch.uint8)), "Stale follower KV")
                previous = transfer.send.cpu().view(torch.uint8).clone()
            require(peers.pending.joins == 0, "Gather joined before consumption")
            fields = impl._finish_dcp_kv_gather(cache, metadata)
            peers.finish(fields, layer)
            expected = {name: min(1, layer) if name in ("mark_", "slots_") else layer for name in enabled}
            require(
                submissions.calls == Counter(expected), f"Unexpected submissions at layer {layer}: {submissions.calls}"
            )
            trace.append(dict(submissions.calls))
    require(peers.events == ["pages", "MAX", "rows", "rows"], f"Wrong collective order: {peers.events}")
    require(loader._load_once.cache_info().misses == 1, "Expected exactly one registration attempt")
    return dict(
        simulated_collectives=peers.events,
        cumulative_submissions_by_layer=trace,
        selected_kv_bitwise_equal=True,
        full_indexer_kv_bitwise_equal=True,
        plan_reused=True,
        fresh_follower_kv=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    importlib.import_module("torch_npu")
    device = torch.device(args.device)
    torch.npu.set_device(device)
    dist = distribution("vllm_ascend")
    package = "vllm_ascend.attention.context_parallel"
    cp = installed_module(dist, package + ".sfa_cp")
    loader = installed_module(dist, package + ".dcp8_fused")
    installed_module(dist, package + ".sfa_dcp_on_demand")
    require(not loader._namespace_ops() and not loader._load_once.cache_info().misses, "Use a fresh worker process")
    enabled = frozenset(json.loads((loader._DIRECTORY / "manifest.json").read_text())["operators"])
    require(bool(enabled), "Expected a wheel with the DCP8 plugin")
    with torch.npu.stream(torch.npu.Stream()):
        result = exercise(cp, loader, device, enabled)
    torch.npu.synchronize()
    result.update(
        worker_loader=str(loader.__file__),
        installed_version=dist.version,
        registrations=sorted(enabled),
        physical_devices=1,
        simulated_ranks=WORLD,
        synthetic_inputs=["projected KV", "TopK"],
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
