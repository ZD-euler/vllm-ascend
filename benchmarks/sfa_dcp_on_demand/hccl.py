# SPDX-License-Identifier: Apache-2.0
"""Eight-rank HCCL correctness checks for the packaged candidate, without a model."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load_local(name: str, filename: str):
    if name in sys.modules:
        return sys.modules[name]
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_fixtures = _load_local("_sfa_dcp_plan_fixtures", "fixtures.py")
_benchmark = _load_local("_sfa_dcp_plan_benchmark", "benchmark.py")

WIDTHS = _benchmark.WIDTHS
exact = _benchmark.exact
providers = _benchmark.providers
submissions = _benchmark.submissions

OWNERS = _fixtures.OWNERS
PAGE = _fixtures.PAGE
SEED = _fixtures.SEED
WIDTH = _fixtures.WIDTH
generate = _fixtures.generate
reference = _fixtures.reference
require = _fixtures.require
specs = _fixtures.specs

CASES = ("short_uniform", "shared_tails", "long_query_4104")
TILE = 2048


def rank_inputs(spec, rank):
    """Partition some history hits, leaving the full generated TopK as the union oracle."""
    arrays = generate(spec)
    union = reference(spec, arrays)
    tokens, requests = arrays[:2]
    histories = np.asarray(spec["histories"], np.int32)[requests, None]
    # Residues 1..8 belong to just one rank. Keep token zero, the remaining
    # residues and all current query tokens in common. Bound host temporaries.
    for start in range(0, len(tokens), 128):
        span = slice(start, start + 128)
        part = tokens[span]
        residue = part % (2 * OWNERS)
        private = (residue >= 1) & (residue <= OWNERS) & (part < histories[span])
        part[private & (residue != rank + 1)] = -1
    return arrays, reference(spec, arrays), union


def rank_record(plan, local):
    return [
        plan.dcp_rank,
        *plan.owner_counts,
        plan.rows_per_rank,
        local.stats["physical"],
        *bytes.fromhex(local.stats["mask_sha256"]),
    ]


def agreement(records, union):
    """Inspect every sender's real readback before launching a variable-size transfer."""
    require(len(records) == OWNERS, "Missing HCCL rank")
    ranks = []
    for rank, record in enumerate(records):
        require(
            record[: OWNERS + 2] == [rank, *union.counts, union.capacity],
            f"Rank {rank} disagrees on owner counts or capacity",
        )
        count, *digest = record[OWNERS + 2 :]
        require(0 < count < union.stats["physical"] and len(digest) == 32, f"Bad pre-MAX record {rank}")
        ranks.append(
            dict(
                rank=rank,
                owner_counts=record[1 : OWNERS + 1],
                rows_per_rank=record[OWNERS + 1],
                pre_max_hits=count,
                pre_max_mask_sha256=bytes(digest).hex(),
            )
        )
    require(len({item["pre_max_mask_sha256"] for item in ranks}) == OWNERS, "Expected distinct pre-MAX masks")
    return ranks


def transfer_small_batch(planner, plan, ref, device):
    """One full-batch send per rank. Compare every BF16 payload bit and both padding tails."""
    import torch
    import torch.distributed as dist

    def bits(owner, width):
        rng = np.random.default_rng([SEED, owner, width])
        return rng.integers(0, 0x7F80, (ref.mask.shape[1], width), dtype=np.int16)

    cache = tuple(
        torch.from_numpy(bits(plan.dcp_rank, w)).view(torch.bfloat16).to(device).view(-1, PAGE, 1, w) for w in WIDTHS
    )
    with submissions() as (calls, _):
        transfer = planner.prepare_on_demand_kv(cache, plan, use_fused=True)
        send = transfer.send
        require(
            transfer.field_major
            and send.dtype == torch.bfloat16
            and send.is_contiguous()
            and tuple(send.shape) == (ref.capacity, 1, sum(WIDTHS)),
            "Wrong BF16 send layout",
        )
        gathered = send.new_empty((OWNERS * ref.capacity, 1, sum(WIDTHS)))
        transfer.wait(dist.all_gather_into_tensor(gathered, send, async_op=True))
        fields = transfer.scatter(gathered, block_size=PAGE, split_sizes=WIDTHS)
    require(calls == {"pack_": 1, "scatter_": 1} and len(fields) == len(WIDTHS), "Wrong transfer dispatch")
    wire = gathered.view(torch.int16).view(OWNERS, -1).cpu().numpy()
    exact(send.view(torch.int16).flatten(), wire[plan.dcp_rank], "local wire")
    destinations = torch.from_numpy(np.flatnonzero(ref.mask)).to(device)
    offset = 0
    for field, width in zip(fields, WIDTHS):
        require(
            field.dtype == torch.bfloat16 and tuple(field.shape) == (plan.num_pages, PAGE, 1, width),
            f"Wrong restored BF16 field {width}",
        )
        hits = field.view(-1, width).index_select(0, destinations).view(torch.int16).cpu().numpy()
        end = offset + ref.capacity * width
        start = 0
        for owner, count in enumerate(ref.counts):
            expected = bits(owner, width)[ref.local[owner, :count]]
            plane = wire[owner, offset:end].reshape(ref.capacity, width)
            require(
                np.array_equal(plane[:count], expected)
                and not plane[count:].any()
                and np.array_equal(hits[start : start + count], expected),
                f"BF16 mismatch {owner=} {width=}",
            )
            start += count
        offset = end
    return dict(
        dispatch=dict(calls),
        send_bytes=send.nbytes,
        gathered_bytes=gathered.nbytes,
        wire_and_selected_bits_exact=True,
        padding_zero=True,
    )


def run_case(spec, device, provider, planner):
    import torch
    import torch.distributed as dist

    rank = dist.get_rank()
    arrays, local, union = rank_inputs(spec, rank)
    reductions = 0

    def reduce_mask(mask):
        nonlocal reductions
        require(mask.device == device and mask.is_contiguous(), "Unexpected MAX layout")
        exact(mask, local.mask.astype(np.int8), "pre-MAX local mask")
        dist.all_reduce(mask, op=dist.ReduceOp.MAX)
        exact(mask, union.mask.astype(np.int8), "post-MAX global mask")
        reductions += 1

    def tensor(array):
        return torch.from_numpy(array).to(device)

    ends = np.cumsum(spec["queries"], dtype=np.int32)
    lengths = np.add(spec["queries"], spec["histories"], dtype=np.int32)
    inputs = []
    with submissions(slot_inputs=inputs) as (calls, slots):
        plan = planner.build_on_demand_kv_plan(
            tensor(arrays[0]),
            tensor(ends),
            tensor(lengths),
            tensor(union.ids),
            tensor(arrays[3]),
            block_size=PAGE,
            dcp_size=OWNERS,
            dcp_rank=rank,
            num_actual_tokens=len(arrays[0]),
            reduce_mask=reduce_mask,
            kernels=provider,
        )
    require(
        reductions == 1 and calls == {"mark_": 1, "slots_": 1} and slots == [("torch.int8", TILE)],
        f"Wrong planner dispatch {calls=} {slots=} {reductions=}",
    )
    require(plan.dcp_rank == rank and plan.num_pages == arrays[-1], "Wrong rank or compact page count")
    exact(inputs[0][0], union.mask.astype(np.int8), "slots mask")
    exact(inputs[0][1], union.prefix(TILE), "inclusive tile prefix")
    exact(plan.local_slots, union.local[rank], "local slots with padding")
    exact(plan.dest_slots, union.dest, "destination slots with padding")
    record = tensor(np.asarray(rank_record(plan, local), dtype=np.int32))
    records = record.new_empty((OWNERS * len(record),))
    dist.all_gather_into_tensor(records, record)
    ranks = agreement(records.view(OWNERS, -1).cpu().tolist(), union)
    row = dict(
        **spec,
        oracle=union.stats,
        by_rank=ranks,
        dispatch=dict(calls),
        tile_rows=TILE,
        masks_prefix_slots_exact=True,
        counts_and_capacity_agree=True,
    )
    if spec["case"] == "shared_tails":
        row["bf16"] = transfer_small_batch(planner, plan, union, device)
    torch.npu.synchronize()
    dist.barrier()
    return row


def main():
    require(os.environ.get("PLAN_PHASE") == "hccl", "Set PLAN_PHASE=hccl to run HCCL checks")
    for key in ("PLAN_PACKAGE", "PLAN_OPTIONS", "PLAN_BUILD", "DCP8_BUILD_SOC"):
        require(bool(os.environ.get(key)), f"Set {key} for HCCL execution")
    options = json.loads(os.environ["PLAN_OPTIONS"])
    if "phase" in options:
        require(options["phase"] == "hccl", "PLAN_OPTIONS['phase'] must be 'hccl'")
    else:
        options["phase"] = "hccl"
    rank = int(os.environ["LOCAL_RANK"])
    require(
        0 <= rank < OWNERS
        and rank == int(os.environ["RANK"])
        and int(os.environ["WORLD_SIZE"]) == int(os.environ["LOCAL_WORLD_SIZE"]) == OWNERS,
        "Expected eight local ranks",
    )
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    for key in ("HCCL_IF_IP", "HCCL_SOCKET_IFNAME"):
        if key in os.environ:
            require(bool(os.environ[key]), f"{key} must be non-empty when set")
    for key in ("TRITON_CACHE_DIR", "ASCEND_CACHE_PATH"):
        if os.environ.get(key):
            directory = Path(os.environ[key]) / f"rank-{rank}"
            directory.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(directory)

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    require(torch.npu.device_count() == OWNERS, "Unexpected device count")
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    require(
        torch.npu.current_device() == rank and torch.npu.get_device_name(rank) == os.environ["DCP8_BUILD_SOC"],
        "Wrong NPU or build target",
    )
    package = Path(os.environ["PLAN_PACKAGE"])
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    try:
        require(
            dist.get_rank() == rank and dist.get_world_size() == OWNERS and dist.get_backend() == "hccl",
            "Unexpected process group",
        )
        provider, planner, _ = providers(package, "candidate", device=device)
        matrix = {spec["case"]: spec for spec in specs(selected=CASES)}
        rows = []
        for name in CASES:
            print(f"HCCL rank {rank}: starting {name}", flush=True)
            rows.append(run_case(matrix[name], device, provider, planner))
            print(f"HCCL rank {rank}: passed {name}", flush=True)
    finally:
        dist.destroy_process_group()
    if rank == 0:
        manifests = json.loads((package / "identity.json").read_text())["manifests"]
        result = dict(
            complete=True,
            options=options,
            build=os.environ["PLAN_BUILD"],
            manifests=manifests,
            execution_order=["candidate"],
            communication=True,
            backend="hccl",
            seed=SEED,
            page=PAGE,
            width=WIDTH,
            owners=OWNERS,
            rows=rows,
        )
        target = Path(os.environ.get("PLAN_OUTPUT", "result.json"))
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x") as stream:
            json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        target.chmod(0o644)


if __name__ == "__main__":
    main()
