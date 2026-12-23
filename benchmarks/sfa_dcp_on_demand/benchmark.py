# SPDX-License-Identifier: Apache-2.0
"""Independent CPU oracle and one-device comparison of two packaged DCP8 planners."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from functools import partial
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
OWNERS = _fixtures.OWNERS
PAGE = _fixtures.PAGE
SEED = _fixtures.SEED
WIDTH = _fixtures.WIDTH
compact_table = _fixtures.compact_table
crosscheck = _fixtures.crosscheck
generate = _fixtures.generate
reference = _fixtures.reference
require = _fixtures.require
specs = _fixtures.specs

TOOLS = Path("csrc/attention/sfa_dcp_on_demand/standalone")
CP = Path("vllm_ascend/attention/context_parallel")
PLUGIN = CP / "_dcp8_fused"
ARMS = ("baseline", "candidate")
OPS = ("mark_", "slots_", "pack_", "scatter_")
WIDTHS = (512, 64)
DEVICE = "npu:0"
STAGES = ("mark", "mark_native", "prefix_readback", "slots", "post_max", "plan", "plan_cached")
# Pin the complete independent probe inventories. Neither a successful exit
# nor a subset of passing records establishes coverage of the requested cases.
MARK_CASES = (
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
SLOT_CASES = (
    [1, "empty", 0, False, False],
    [16, "one", 0, True, False],
    [17, "one", 7, True, False],
    [17, "signed", 7, True, False],
    [17, "signed", 1, False, True],
    [33, "tail", 3, True, False],
    [63, "tail", 7, False, True],
    [65, "full", 4, True, False],
    [4104, "sparse", 1, False, False],
    [4104, "sparse", 5, True, False],
    [4104, "full", 3, False, False],
    [16385, "tail", 7, True, False],
)


def cpu(selected):
    for spec in specs(selected=selected):
        arrays = generate(spec)
        expected = reference(spec, arrays)
        crosscheck(arrays, expected)
        print(json.dumps(dict(**spec, cpu_exact=True, stats=expected.stats)), flush=True)
        del arrays, expected


def probe_report(script, stdout, manifest, library, kernel):
    records = [json.loads(line) for line in stdout.splitlines() if line.lstrip().startswith("{")]
    rows = [r for r in records if "case" in r]
    required = {"check_mark.py": MARK_CASES, "check_slots.py": SLOT_CASES}[script]
    require(
        json.dumps([r["case"] for r in rows]) == json.dumps(required),
        f"Missing, duplicate or unexpected cases in {script}",
    )
    require(
        all(r.get(k) is True for r in rows for k in ("cpu_exact", "npu_exact", "guards")),
        f"Incomplete {script} checks",
    )
    if script == "check_mark.py":
        require(
            all(
                r["calls"] == ["mark_", "mark_"]
                and r["raw"]["operator"] == "dcp8_fused::mark_"
                and r["binding"] == str(library)
                and r["kernel"] == str(kernel)
                and r["binding_sha256"] == manifest["sha256"][library.name]
                and r["kernel_sha256"] == manifest["sha256"][kernel.name]
                for r in rows
            ),
            "Unexpected candidate marker dispatch or library",
        )
        return dict(checks=rows)
    require(
        all(r["calls"] == [["slots_", 128], ["slots_", 2048]] for r in rows),
        "Missing page or tile dispatch",
    )
    flags = ("ordinary_plan_exact", "eligibility_fallback_exact")
    isolation = [r for r in records if any(k in r for k in flags)]
    require(
        len(isolation) == 1 and all(isolation[0].get(k) is True for k in flags),
        "Missing or failed ordinary planner or eligibility fallback check",
    )
    return dict(checks=rows, **{k: isolation[0][k] for k in flags})


def standalone(package, manifests):
    """Run both standalone probes and the mixed-version check in fresh processes."""
    manifest = manifests["candidate"]
    build = Path(tempfile.mkdtemp(prefix="standalone-"))
    (build / "lib").mkdir()
    library = build / "libdcp8_fused.so"
    kernel = build / "lib/libdcp8_kernel.so"
    for path in (library, kernel):
        shutil.copyfile(package / "candidate" / PLUGIN / path.name, path)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"][path.name], "Wrong library")
    (build / "runtime.json").write_text(json.dumps(manifest["runtime"]))
    (build / "enabled_ops.txt").write_text("\n".join(manifest["operators"]) + "\n")
    reports = []
    for script, extra in (("check_mark.py", "--raw"), ("check_slots.py", "--include-wide")):
        package_path = package / "candidate" / TOOLS / script
        path = package_path if package_path.is_file() else HERE.parents[1] / TOOLS / script
        require(path.is_file(), f"Missing standalone probe script: {path}")
        command = [
            sys.executable,
            str(path),
            "--npu",
            "--device",
            DEVICE,
            "--library",
            str(library),
            extra,
            "--warmup",
            "1",
            "--rounds",
            "1",
            "--iters",
            "1",
        ]
        print("Running", command, flush=True)
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE)
        print(result.stdout, flush=True)
        result.check_returncode()
        report = probe_report(script, result.stdout, manifest, library, kernel)
        reports.append(dict(script=script, command=command, exit_code=result.returncode, **report))
    target = build / "legacy.json"
    command = [sys.executable, str(HERE / "benchmark.py"), "legacy", str(target)]
    print("Running", command, flush=True)
    result = subprocess.run(command, check=True)
    report = json.loads(target.read_text())
    verify_legacy_report(report, manifests["baseline"])
    reports.append(dict(script="legacy", command=command, exit_code=result.returncode, checks=[report]))
    return reports


def module(name, file):
    require(file.resolve(strict=True) == file and name not in sys.modules, f"Unexpected import target {name}")
    spec = importlib.util.spec_from_file_location(name, file)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def providers(package, arm, device=DEVICE):
    import torch

    root = package / arm
    loader = module("_vllm_ascend_dcp8_standalone", root / CP / "dcp8_fused.py")
    require(
        loader.load_for_worker(torch.device(device)) and loader._registered() == frozenset(OPS),
        "No verified DCP8 plugin",
    )
    kernels = module("_planner_kernels", root / "vllm_ascend/ops/triton/dcp/sfa_on_demand.py")
    plan = module("_planner_transfer", root / CP / "sfa_dcp_on_demand.py")
    require(kernels.HAS_TRITON, "Triton unavailable")
    for name in OPS:
        op = getattr(torch.ops.dcp8_fused, name).default
        require(op is kernels.verified_op(name) is plan.verified_op(name), f"Wrong {name} overload")
    # These workloads are all eligible. Fallback must fail, including during timing.
    kernels._mark_hits_kernel = kernels._hits_to_slots_kernel = None
    return kernels.dcp8_bf16_provider(), plan, loader.verified_op("mark_")


@contextmanager
def submissions(cached_bounds=None, *, slot_inputs=None):
    """Observe successful dispatcher calls only during untimed validation."""
    from torch.utils._python_dispatch import TorchDispatchMode

    calls = Counter()
    slots = []

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            name = getattr(getattr(func, "_schema", None), "name", "")
            if name.startswith("dcp8_fused::"):
                op = name.split("::")[1]
                calls[op] += 1
                if op == "mark_" and cached_bounds is not None:
                    require(
                        all(args[i + 1].data_ptr() == t.data_ptr() for i, t in enumerate(cached_bounds)),
                        "Marker did not consume the prefilled query bounds",
                    )
                if op == "slots_":
                    tile = args[6] if len(args) > 6 else (kwargs or {}).get("tile_rows", PAGE)
                    slots.append((str(args[0].dtype), tile))
                    if slot_inputs is not None:
                        slot_inputs.append(args)
            return result

    with Trace():
        yield calls, slots


def exact(tensor, expected, what):
    observed = tensor.cpu().numpy()
    require(
        observed.shape == expected.shape and observed.dtype == expected.dtype and np.array_equal(observed, expected),
        f"{what} differs from CPU reference",
    )


def legacy_fixture():
    """Seventeen compact pages per owner. Rank 7 has hits on both sides of row 2048 and padding."""
    length = 16 * OWNERS * PAGE
    spec = dict(histories=[length - 1], queries=[1], shared_pages_per_owner=0, distribution="padded")
    table, pages = compact_table(spec["histories"], spec["queries"], 0)
    topk = np.full((1, WIDTH), -1, np.int32)
    topk[0, :12] = [0, 1, 2, 3, 4, 126, 127, 128, 7 * PAGE, 8 * PAGE - 1, length - PAGE, length - 1]
    arrays = topk, np.array([0], np.int32), np.array([length], np.int32), table, pages
    return arrays, reference(spec, arrays)


def verify_legacy_report(report, manifest):
    _, ref = legacy_fixture()
    require(
        report.get("case") == "candidate_python_baseline_plugin"
        and report.get("sha256") == manifest["sha256"]
        and report.get("schema_args") == 6
        and report.get("dispatch") == {"mark_": 1, "slots_": 1}
        and report.get("slot_mask_dtype") == "torch.int32"
        and report.get("prefix_shape") == [OWNERS, 17]
        and report.get("owner_counts") == list(ref.counts)
        and report.get("rank") == 7
        and all(report.get(k) is True for k in ("binary_declined", "page_prefix_exact", "slots_exact")),
        "Incomplete six-argument plugin compatibility check",
    )


def check_legacy(package, target, manifest):
    """Load unmodified candidate Python next to a private copy of the baseline plugin."""
    from unittest.mock import patch

    import torch

    select_device()
    root = Path(tempfile.mkdtemp(prefix="legacy-"))
    mixed = root / "candidate"
    shutil.copytree(package / "candidate", mixed, ignore=shutil.ignore_patterns("_dcp8_fused"))
    shutil.copytree(package / "baseline" / PLUGIN, mixed / PLUGIN)
    require(json.loads((mixed / PLUGIN / "manifest.json").read_text()) == manifest, "Wrong legacy manifest")
    with torch.inference_mode():
        provider, planner, _ = providers(root, "candidate")
        loader = sys.modules["_vllm_ascend_dcp8_standalone"]
        schema = loader.verified_op("slots_")._schema
        require(len(schema.arguments) == 6, "Expected the original six-argument slots_")
        for name in manifest["sha256"]:
            require(loader._mapped_library(name) == mixed / PLUGIN / name, f"Unexpected loaded {name}")
        arrays, ref = legacy_fixture()
        topk, _, lengths, table, pages = arrays
        slot_inputs, declined, reductions = [], [], []
        binary_prefix = provider.binary_tile_prefix

        def watch_binary(mask, ids, block_size):
            output = binary_prefix(mask, ids, block_size)
            require(mask.dtype == torch.int8 and output is None, "Legacy plugin accepted an INT8 prefix")
            declined.append(True)
            return output

        def reduce_identity(mask):
            exact(mask, ref.mask.astype(np.int8), "legacy pre-MAX mask")
            reductions.append(True)

        def device(array):
            return torch.from_numpy(array).to(DEVICE)

        with patch.object(provider, "binary_tile_prefix", watch_binary), submissions(slot_inputs=slot_inputs) as trace:
            plan = planner.build_on_demand_kv_plan(
                device(topk),
                device(np.array([1], np.int32)),
                device(lengths),
                device(ref.ids),
                device(table),
                block_size=PAGE,
                dcp_size=OWNERS,
                dcp_rank=7,
                num_actual_tokens=1,
                reduce_mask=reduce_identity,
                kernels=provider,
            )
        calls, slots = trace
        require(
            calls == Counter(mark_=1, slots_=1)
            and slots == [("torch.int32", PAGE)]
            and declined == reductions == [True],
            "Unexpected legacy planner dispatch",
        )
        (args,) = slot_inputs
        require(len(args) == 6 and args[3] == 7, "Wrong legacy slots_ arguments")
        exact(args[0], ref.mask, "legacy INT32 slot mask")
        exact(args[1], ref.prefix(PAGE), "legacy INT32 page prefix")
        exact(args[2], ref.ids, "legacy physical page IDs")
        require(
            plan.owner_counts == ref.counts
            and plan.rows_per_rank == ref.capacity
            and plan.num_pages == pages
            and plan.dcp_rank == 7,
            "Wrong legacy plan metadata",
        )
        exact(plan.local_slots, ref.local[7], "legacy local slots and padding")
        exact(plan.dest_slots, ref.dest, "legacy dest slots and padding")
        torch.npu.synchronize()
        report = dict(
            case="candidate_python_baseline_plugin",
            sha256=manifest["sha256"],
            schema=str(schema),
            schema_args=len(schema.arguments),
            dispatch=dict(calls),
            slot_mask_dtype=slots[0][0],
            prefix_shape=list(args[1].shape),
            owner_counts=list(plan.owner_counts),
            rank=plan.dcp_rank,
            binary_declined=True,
            page_prefix_exact=True,
            slots_exact=True,
        )
    verify_legacy_report(report, manifest)
    print(json.dumps(report), flush=True)
    with target.open("x") as stream:
        json.dump(report, stream)


def check_transfer(planner, plans, ref):
    """Exercise all senders on one NPU. Validate every bit of both selected BF16 fields."""
    import torch

    rng = np.random.default_rng(SEED)
    rows = ref.mask.shape[1]
    sends, selected = [], []
    for owner, plan in enumerate(plans):
        cache, live, planes = [], [], []
        count = ref.counts[owner]
        for width in WIDTHS:
            bits = rng.integers(0, 0x7F80, (rows, width), dtype=np.int16)
            device = torch.from_numpy(bits).view(torch.bfloat16).to(DEVICE)
            cache.append(device.view(-1, PAGE, 1, width))
            hits = bits[ref.local[owner, :count]]
            live.append(hits)
            plane = np.zeros((ref.capacity, width), dtype=np.int16)
            plane[:count] = hits
            planes.append(plane.ravel())
        transfer = planner.prepare_on_demand_kv(tuple(cache), plan, use_fused=True)
        require(transfer.field_major, "Expected BF16 field-major send")
        exact(transfer.send.view(torch.int16).flatten(), np.concatenate(planes), f"wire {owner}")
        sends.append(transfer.send)
        selected.append(live)
    # A local concatenation preserves the rank order without invoking HCCL.
    gathered = torch.cat(sends)
    fields = transfer.scatter(gathered, block_size=PAGE, split_sizes=WIDTHS)
    for i, (field, width) in enumerate(zip(fields, WIDTHS, strict=True)):
        require(
            field.dtype == torch.bfloat16 and tuple(field.shape) == (plans[0].num_pages, PAGE, 1, width),
            f"Wrong restored field {width}",
        )
        flat = field.view(torch.int16).cpu().numpy().reshape(OWNERS, rows, width)
        for owner in range(OWNERS):
            observed = flat[owner, ref.mask[owner].astype(bool)]
            require(np.array_equal(observed, selected[owner][i]), f"Restored field {width}, owner {owner}")


def summarize(ms):
    data = np.asarray(ms, dtype=np.float64)
    require(data.size and np.isfinite(data).all() and (data > 0).all(), "Invalid duration")
    p10, p50, p90 = np.percentile(data, [10, 50, 90])
    return dict(p10_ms=float(p10), p50_ms=float(p50), p90_ms=float(p90), samples_ms=ms)


def measure(steps, reset, validate, options):
    """Independent synchronized wall and device-event passes, each with a fresh warmup."""
    import torch

    result = {}
    for clock in ("wall", "event"):
        if clock == "event":
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        timings = {name: [] for name in steps}
        for iteration in range(-options["warmup"], options["rounds"]):
            sequence = list(steps)
            shift = iteration % len(sequence)
            for name in sequence[shift:] + sequence[:shift]:
                fn = steps[name]
                if name in ("mark", "mark_native"):
                    reset()
                torch.npu.synchronize()
                if clock == "wall":
                    begin = time.perf_counter_ns()
                    value = fn()
                    torch.npu.synchronize()
                    elapsed = (time.perf_counter_ns() - begin) / 1e6
                else:
                    start.record()
                    value = fn()
                    end.record()
                    torch.npu.synchronize()
                    elapsed = float(start.elapsed_time(end))
                if iteration >= 0:
                    timings[name].append(elapsed)
                validate(name, value)
                del value
        result[clock] = {name: summarize(ms) for name, ms in timings.items()}
    return result


def run_case(arm, spec, options, provider, planner, native):
    import torch

    arrays = generate(spec)
    ref = reference(spec, arrays)
    tile = 2048 if arm == "candidate" else PAGE
    expected_prefix = ref.prefix(tile)

    def device(array):
        return torch.from_numpy(array).to(DEVICE)

    topk, requests, visible, table = [device(x) for x in arrays[:-1]]
    ids = device(ref.ids)
    cumulative = device(np.cumsum(spec["queries"], dtype=np.int32))
    lengths = device(np.add(spec["queries"], spec["histories"], dtype=np.int32))
    scratch = topk.new_zeros(ref.scratch.shape)
    binary = device(ref.mask.astype(np.int8))
    page_mask = topk.new_empty(binary.shape)
    local_rows = ref.mask.shape[1]

    cache = planner.OnDemandQueryCache()
    bounds = cache.get(len(topk), len(topk), cumulative, lengths)
    exact(bounds[0], arrays[1], "prefilled request IDs")
    exact(bounds[1], arrays[2], "prefilled visible lengths")

    def build_plan(query_cache, rank=0, reduce=lambda x: None):
        return planner.build_on_demand_kv_plan(
            topk,
            cumulative,
            lengths,
            ids,
            table,
            block_size=PAGE,
            dcp_size=OWNERS,
            dcp_rank=rank,
            num_actual_tokens=len(topk),
            reduce_mask=reduce,
            kernels=provider,
            query_cache=query_cache,
        )

    plan = partial(build_plan, None)
    plan_cached = partial(build_plan, cache)

    def mark():
        provider.mark_hits_into_scratch(topk, requests, visible, table, PAGE, scratch)

    def mark_native():
        native(topk, requests, visible, table, scratch)

    def prefix_readback():
        # Match the provider choice inside build_on_demand_kv_plan. Its INT32
        # marker scratch is already allocated when the MAX callback returns.
        binary_prefix = getattr(provider, "binary_tile_prefix", None)
        prefix = binary_prefix(binary, ids, PAGE) if binary_prefix is not None else None
        if prefix is None:
            page_mask.copy_(binary)
            prefix = provider.tile_prefix(page_mask, PAGE)
            mask = page_mask
        else:
            mask = binary
        counts = tuple(prefix[:, -1].contiguous().cpu().tolist())
        capacity = planner._gather_rows(max(counts), local_rows, device_type="npu", dcp_size=OWNERS, block_size=PAGE)
        return mask, prefix, counts, capacity

    def post_max():
        mask, prefix, counts, capacity = prefix_readback()
        local, dest = provider.hits_to_slots(mask, prefix, ids, PAGE, capacity, 0)
        return mask, prefix, counts, capacity, local, dest

    def check_plan(p, rank, mode):
        if mode == "plan_cached":
            require(
                cache.bounds is bounds and cache.cum_query_lens is cumulative and cache.seq_lens is lengths,
                "Query cache was invalidated during a cached plan",
            )
        require(
            p.owner_counts == ref.counts
            and p.rows_per_rank == ref.capacity
            and p.num_pages == arrays[-1]
            and p.dcp_rank == rank,
            f"{mode} owner counts, capacity or layout",
        )
        exact(p.local_slots, ref.local[rank], f"{mode} local with padding rank {rank}")
        exact(p.dest_slots, ref.dest, f"{mode} dest with padding")

    def validate(name, output):
        if name in ("mark", "mark_native"):
            exact(scratch, ref.scratch, name + " physical mask and sentinel")
        elif name == "prefix_readback":
            mask, prefix, counts, capacity = output
            require(mask is (binary if arm == "candidate" else page_mask), "Unexpected prefix dispatch")
            require(counts == ref.counts and capacity == ref.capacity, "Wrong readback or capacity")
            exact(prefix, expected_prefix, "inclusive prefix")
        elif name == "slots":
            exact(output[0], ref.local[0], "slots local with padding")
            exact(output[1], ref.dest, "slots dest with padding")
        elif name == "post_max":
            validate("prefix_readback", output[:4])
            validate("slots", output[4:])
        else:
            check_plan(output, 0, name)

    # A full production call for every simulated sender. Confirm the pre-MAX
    # bytes, plugin entry points, tile argument and both output vectors.
    reductions = []

    def reduce_identity(mask):
        require(mask.dtype == torch.int8 and mask.is_contiguous(), "MAX requires contiguous INT8")
        exact(mask, ref.mask.astype(np.int8), "plan pre-MAX mask")
        reductions.append(True)

    transfer = spec["case"] == "shared_tails"
    mask_type = "torch.int8" if arm == "candidate" else "torch.int32"

    def validate_plans(mode, fn, cached_bounds, verify_transfer):
        reductions.clear()
        with submissions(cached_bounds) as (calls, slots_seen):
            plans = []
            for rank in range(OWNERS):
                p = fn(rank, reduce_identity)
                check_plan(p, rank, mode)
                if verify_transfer:
                    plans.append(p)
            if verify_transfer:
                check_transfer(planner, plans, ref)
        expected = Counter(mark_=OWNERS, slots_=OWNERS)
        if verify_transfer:
            expected.update(pack_=OWNERS, scatter_=1)
        require(len(reductions) == OWNERS and calls == expected, f"{mode} unexpected native submissions {calls}")
        require(slots_seen == [(mask_type, tile)] * OWNERS, f"{mode} unexpected slots dispatch {slots_seen}")
        return dict(calls)

    calls = validate_plans("plan", plan, None, transfer)
    cached_calls = validate_plans("plan_cached", plan_cached, bounds, False)
    with submissions() as (post_calls, post_slots):
        validate("post_max", post_max())
    require(
        post_calls == Counter(slots_=1) and post_slots == [(mask_type, tile)],
        f"Unexpected post-MAX dispatch {post_calls}, {post_slots}",
    )

    fixed = prefix_readback()
    validate("prefix_readback", fixed)

    def slots():
        return provider.hits_to_slots(fixed[0], fixed[1], ids, PAGE, fixed[3], 0)

    steps = dict(
        mark=mark,
        mark_native=mark_native,
        prefix_readback=prefix_readback,
        slots=slots,
        post_max=post_max,
        plan=plan,
        plan_cached=plan_cached,
    )
    timing = measure(steps, scratch.zero_, validate, options)
    for tensor, host in zip((topk, requests, visible, table, ids), (*arrays[:-1], ref.ids)):
        exact(tensor, host, "immutable input")
    exact(binary, ref.mask.astype(np.int8), "reduced mask")
    exact(fixed[1], expected_prefix, "fixed prefix")
    exact(bounds[0], arrays[1], "cached request IDs")
    exact(bounds[1], arrays[2], "cached visible lengths")
    checks = dict(
        mask_and_sentinel=True,
        prefix=True,
        owner_counts=True,
        all_rank_slots_with_padding=True,
        input_unchanged=True,
        dispatch=calls,
        tile_rows=tile,
        slots_mask_dtype=mask_type,
        cached_dispatch=cached_calls,
        cached_all_rank_slots_with_padding=True,
        cached_bounds_reused=True,
        post_max_exact=True,
        post_max_dispatch=dict(post_calls),
        bf16_wire_and_hits_bitwise=transfer,
    )
    return dict(**spec, stats=ref.stats, checks=checks, timing=timing)


def select_device():
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    require(torch.npu.device_count() == 8, "Unexpected number of visible devices")
    torch.npu.set_device(DEVICE)
    require(
        torch.npu.current_device() == 0 and torch.npu.get_device_name(0) == os.environ["DCP8_BUILD_SOC"],
        "Wrong NPU or build target",
    )


def worker(arm, target, package, options):
    import torch

    select_device()
    rows = []
    with torch.inference_mode():
        ops = providers(package, arm)
        for spec in specs(options["real"], options["case"]):
            print(f"Starting {arm} {spec['case']}", flush=True)
            row = run_case(arm, spec, options, *ops)
            print(
                arm,
                row["case"],
                {
                    clock: {stage: stats["p50_ms"] for stage, stats in data.items()}
                    for clock, data in row["timing"].items()
                },
                flush=True,
            )
            rows.append(row)
        torch.npu.synchronize()
    with target.open("x") as stream:
        json.dump(dict(arm=arm, rows=rows), stream, allow_nan=False)


def combine(results, options):
    """Compare only identical inputs and exact reference outputs, retaining every sample."""
    order = list(ARMS) if options["passes"] == 1 else [*ARMS, *reversed(ARMS)]
    require([r["arm"] for r in results] == order, "Wrong execution order")
    workload = specs(options["real"], options["case"])
    require(all(len(r["rows"]) == len(workload) for r in results), "Incomplete shape matrix")
    rows = []
    for index, spec in enumerate(workload):
        group = [r["rows"][index] for r in results]
        require(
            all(all(row[k] == v for k, v in spec.items()) and row["stats"] == group[0]["stats"] for row in group),
            "Input or reference changed across versions",
        )
        row = dict(**spec, stats=group[0]["stats"])
        for arm in ARMS:
            versions = [item for name, item in zip(order, group) if name == arm]
            require(all(x["checks"] == versions[0]["checks"] for x in versions), "Dispatch changed across passes")
            row[arm] = dict(checks=versions[0]["checks"])
            for clock in ("wall", "event"):
                row[arm][clock] = {}
                for stage in STAGES:
                    trials = [x["timing"][clock][stage]["samples_ms"] for x in versions]
                    require(all(len(t) == options["rounds"] for t in trials), "Missing timing samples")
                    stats = summarize([y for trial in trials for y in trial])
                    stats["pass_p50_ms"] = [float(np.median(t)) for t in trials]
                    row[arm][clock][stage] = stats
        row["speedup"] = {
            clock: {
                stage: row["baseline"][clock][stage]["p50_ms"] / row["candidate"][clock][stage]["p50_ms"]
                for stage in row["baseline"][clock]
            }
            for clock in ("wall", "event")
        }
        rows.append(row)
    variants = [row["stats"] for row in rows if row["case"] in ("long_query", "long_query_328", "long_query_4104")]
    for stats in variants[1:]:
        require(
            all(
                stats[key] == variants[0][key]
                for key in ("topk_sha256", "ids_sha256", "mask_sha256", "local_sha256", "dest_sha256", "owner_counts")
            ),
            "Changing the padded table width changed the long-query inputs or reference plan",
        )
    return order, rows


def run(package, options):
    # A torch.library namespace cannot be registered twice. Serial fresh
    # interpreters also ensure that no two workers touch this NPU together.
    with tempfile.TemporaryDirectory() as work:
        reports = []
        order = ARMS if options["passes"] == 1 else (*ARMS, *reversed(ARMS))
        for index, arm in enumerate(order):
            target = Path(work) / f"{index}.json"
            subprocess.run([sys.executable, str(HERE / "benchmark.py"), "worker", arm, str(target)], check=True)
            reports.append(json.loads(target.read_text()))
    return combine(reports, options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="phase", required=True)
    local = modes.add_parser("cpu")
    local.add_argument("--case", action="append", default=[])
    modes.add_parser("check")
    modes.add_parser("run")
    modes.add_parser("legacy").add_argument("target", type=Path)
    child = modes.add_parser("worker")
    child.add_argument("arm", choices=ARMS)
    child.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.phase == "cpu":
        cpu(args.case)
        return
    phase = {"worker": "run", "legacy": "check"}.get(args.phase, args.phase)
    require(os.environ.get("PLAN_PHASE") == phase, f"Set PLAN_PHASE={phase} to run {args.phase} mode")
    require(
        bool(os.environ.get("PLAN_PACKAGE")) and bool(os.environ.get("PLAN_OPTIONS")),
        "Set PLAN_PACKAGE and PLAN_OPTIONS for device execution",
    )
    require(bool(os.environ.get("DCP8_BUILD_SOC")), "Set DCP8_BUILD_SOC to the target NPU name")
    options = json.loads(os.environ["PLAN_OPTIONS"])
    if "phase" in options:
        require(options["phase"] == phase, f"PLAN_OPTIONS['phase'] must be {phase!r}")
    else:
        options["phase"] = phase
    package = Path(os.environ["PLAN_PACKAGE"])
    if args.phase == "worker":
        worker(args.arm, args.target, package, options)
        return
    manifests = json.loads((package / "identity.json").read_text())["manifests"]
    if args.phase == "legacy":
        check_legacy(package, args.target, manifests["baseline"])
        return
    require(bool(os.environ.get("PLAN_BUILD")), "Set PLAN_BUILD for device report output")
    if phase == "check":
        order, rows = ["candidate", "candidate_python_baseline_plugin"], standalone(package, manifests)
    else:
        order, rows = run(package, options)
    result = dict(
        complete=True,
        options=options,
        build=os.environ["PLAN_BUILD"],
        manifests=manifests,
        logical_device=0,
        communication=False,
        seed=SEED,
        page=PAGE,
        owners=OWNERS,
        width=WIDTH,
        execution_order=order,
        rows=rows,
    )
    if phase == "run":
        result.update(
            reduce_mask="identity, no HCCL",
            measured_rank=0,
            simulated_ranks=OWNERS,
            expected_cases=[s["case"] for s in specs(options["real"], options["case"])],
            query_cache=dict(plan=False, plan_cached=True),
            units="ms",
            numpy_version=np.__version__,
            wall="single call through synchronize",
            event="NPU stream elapsed, separate samples",
            speedup="baseline p50 / candidate p50",
        )
    target = Path(os.environ.get("PLAN_OUTPUT", "result.json"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
    target.chmod(0o644)


if __name__ == "__main__":
    main()
