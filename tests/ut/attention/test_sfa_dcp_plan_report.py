# SPDX-License-Identifier: Apache-2.0
"""Synthetic input only. Run with python3 -B -m unittest tests/ut/attention/test_sfa_dcp_plan_report.py -v."""
import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

_PLAN_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "sfa_dcp_on_demand"


def _load_plan_module(name: str, filename: str):
    if name in sys.modules:
        return sys.modules[name]
    path = _PLAN_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_report = _load_plan_module("_sfa_dcp_plan_report", "report.py")
write_report = _report.write_report

STAGES = ("mark", "mark_native", "prefix_readback", "slots", "post_max", "plan", "plan_cached")


def fixture(tag="trial", case="synthetic"):
    # A has pooled median 5, unlike the mean of the process medians (2 + 30) / 2.
    row = dict(
        case=case,
        batch=2,
        H=None,
        Q=None,
        histories=[32768, 65536],
        queries=[31, 79],
        q_total=110,
        table_cols=520,
        distribution="hot",
        shared_pages_per_owner=1,
        stats=dict(
            logical=10,
            physical=8,
            owner_counts=[1] * 8,
            ratio=10 / 98414,
            **{k + "_sha256": "0" * 64 for k in ("topk", "table", "ids", "mask", "local", "dest")},
        ),
        speedup={clock: dict.fromkeys(STAGES, 1.25) for clock in ("wall", "event")},
    )
    manifests = {}
    for arm in ("baseline", "candidate"):
        a = arm == "baseline"
        manifests[arm] = dict(
            schema=1,
            runtime=dict(soc="Ascend910_9382"),
            operators=["mark_", "slots_", "pack_", "scatter_"],
            sha256={"libdcp8_kernel.so": ("a" if a else "b") * 64, "libdcp8_fused.so": "c" * 64},
        )
        transfer = case == "shared_tails"
        check = dict(
            mask_and_sentinel=True,
            prefix=True,
            owner_counts=True,
            all_rank_slots_with_padding=True,
            input_unchanged=True,
            cached_all_rank_slots_with_padding=True,
            cached_bounds_reused=True,
            post_max_exact=True,
            post_max_dispatch=dict(slots_=1),
            bf16_wire_and_hits_bitwise=transfer,
            dispatch=dict(mark_=8, slots_=8),
            cached_dispatch=dict(mark_=8, slots_=8),
            tile_rows=128 if a else 2048,
            slots_mask_dtype="torch.int32" if a else "torch.int8",
        )
        if transfer:
            check["dispatch"].update(pack_=8, scatter_=1)
        row[arm] = dict(checks=check)
        for clock, scale in (("wall", 1), ("event", 0.1)):
            row[arm][clock] = {
                stage: dict(
                    samples_ms=[v * scale for v in ([1, 2, 3, 7, 30, 90] if a else [4] * 6)],
                    p50_ms=(5 if a else 4) * scale,
                    p90_ms=(60 if a else 4) * scale,
                    pass_p50_ms=[v * scale for v in ([2, 30] if a else [4, 4])],
                )
                for stage in STAGES
            }
    return dict(
        complete=True,
        options=dict(phase="run", passes=2, tag=tag, case=[case], real=False, rounds=3, warmup=1),
        expected_cases=[case],
        build="f" * 64,
        manifests=manifests,
        numpy_version="test",
        communication=False,
        logical_device=0,
        measured_rank=0,
        units="ms",
        seed=8980101,
        simulated_ranks=8,
        owners=8,
        page=128,
        width=2048,
        reduce_mask="identity, no HCCL",
        query_cache=dict(plan=False, plan_cached=True),
        execution_order=["baseline", "candidate", "candidate", "baseline"],
        rows=[row],
    )


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "summary"

    def generate(self, *runs, build=None):
        paths = []
        for i, run in enumerate(runs):
            path = self.root / f"{i}.json"
            path.write_text(json.dumps(run), encoding="utf-8")
            paths.append(path)
        write_report(paths, self.out, build)

    def test_subset_reports_keep_each_run_and_process(self):
        self.generate(fixture(), fixture("second", "shared_tails"), fixture("repeat"), build="f" * 64)
        with (self.out / "cases.csv").open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([r["run_tag"] for r in rows], ["trial", "second", "repeat"])
        self.assertEqual([r["bf16_wire_and_hits"] for r in rows], ["not_tested", "exact", "not_tested"])
        self.assertEqual(json.loads(rows[0]["queries"]), [31, 79])
        self.assertEqual(float(rows[0]["logical_coverage_ratio"]), 10 / 98414)
        for stage in STAGES:
            for suffix, value in (
                ("wall_baseline_p50_ms", 5),
                ("wall_baseline_p90_ms", 60),
                ("wall_p50_speedup", 1.25),
                ("event_baseline_p90_ms", 6),
                ("wall_baseline_pass1_p50_ms", 2),
                ("wall_baseline_pass2_p50_ms", 30),
            ):
                self.assertEqual(float(rows[0][f"{stage}_{suffix}"]), value)
        report = (self.out / "report.md").read_text(encoding="utf-8")
        for text in ("31, 79", "无 HCCL", "不能相加", "5.0000 → 4.0000 (1.250×)", "运行 `repeat`"):
            self.assertIn(text, report)

    def test_incomplete_or_inconsistent_records_fail_before_writing(self):
        for field, value in (
            ("complete", False),
            ("execution_order", ["baseline", "candidate"]),
            ("expected_cases", ["synthetic", "absent"]),
            ("rows.0.candidate.checks.cached_bounds_reused", False),
            ("rows.0.baseline.checks.tile_rows", 2048),
            ("rows.0.baseline.checks.post_max_dispatch", {}),
            ("rows.0.candidate.checks.post_max_exact", None),
            ("rows.0.baseline.event.post_max", None),
            ("rows.0.candidate.wall.mark.samples_ms", [4] * 5),
            ("rows.0.candidate.event.slots.samples_ms", [0] * 6),
            ("rows.0.baseline.wall.plan.p50_ms", 16),
            ("rows.0.baseline.event.mark_native.p90_ms", 1),
            ("rows.0.baseline.event.plan_cached.pass_p50_ms", [3, 0.2]),
            ("rows.0.speedup.wall.plan", 0.8),
        ):
            with self.subTest(field=field):
                run = fixture()
                obj = run
                *path, key = field.split(".")
                for part in path:
                    obj = obj[int(part) if part.isdigit() else part]
                if value is None:
                    del obj[key]
                else:
                    obj[key] = value
                with self.assertRaises(ValueError):
                    self.generate(run)
                self.assertFalse(self.out.exists())

    def test_mixed_versions_and_duplicate_run_are_rejected(self):
        with self.assertRaises(ValueError):
            self.generate(fixture(), build="e" * 64)
        with self.assertRaises(ValueError):
            self.generate(fixture(), fixture())
        second = fixture("second")
        second["build"] = "e" * 64
        with self.assertRaises(ValueError):
            self.generate(fixture(), second)
        second = fixture("second")
        second["manifests"]["baseline"]["sha256"]["libdcp8_kernel.so"] = "d" * 64
        with self.assertRaises(ValueError):
            self.generate(fixture(), second)
        second = fixture("second")
        second["rows"][0]["stats"]["topk_sha256"] = "a" * 64
        with self.assertRaises(ValueError):
            self.generate(fixture(), second)
