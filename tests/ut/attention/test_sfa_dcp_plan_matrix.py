# SPDX-License-Identifier: Apache-2.0
"""NumPy-only contract checks. The larger matrix is exercised by benchmark.py cpu."""
import importlib.util
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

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


_fixtures = _load_plan_module("_sfa_dcp_plan_fixtures", "fixtures.py")
_benchmark = _load_plan_module("_sfa_dcp_plan_benchmark", "benchmark.py")

MARK_CASES = _benchmark.MARK_CASES
SLOT_CASES = _benchmark.SLOT_CASES
combine = _benchmark.combine
legacy_fixture = _benchmark.legacy_fixture
probe_report = _benchmark.probe_report
verify_legacy_report = _benchmark.verify_legacy_report

OWNERS = _fixtures.OWNERS
PAGE = _fixtures.PAGE
WIDTH = _fixtures.WIDTH
compact_table = _fixtures.compact_table
crosscheck = _fixtures.crosscheck
generate = _fixtures.generate
reference = _fixtures.reference
specs = _fixtures.specs
wire_rows = _fixtures.wire_rows


class ReferenceTests(unittest.TestCase):
    def test_partial_final_tile_aliases_and_padding(self):
        # The two request tables share compact page 0. Request 1 maps its
        # second logical page to the very last physical page of owner 7.
        spec = dict(distribution="padded", histories=[4096, 4096], queries=[1, 1], shared_pages_per_owner=1)
        tokens = np.full((2, WIDTH), -1, dtype=np.int32)
        tokens[0, :5] = [0, 0, 127, 128, 129]
        tokens[1, :4] = [0, 127, 129, 255]
        table = np.array([[0, 1], [0, 135]], dtype=np.int32)
        arrays = (tokens, np.array([0, 1]), np.array([4097, 4097]), table, 17 * OWNERS)
        ref = reference(spec, arrays)
        crosscheck(arrays, ref)
        last = 135 * PAGE
        self.assertEqual(ref.counts, (4, 0, 0, 0, 0, 0, 0, 2))
        self.assertEqual(ref.capacity, 4)
        self.assertEqual(ref.stats["alias_hits"], 2)
        self.assertEqual(ref.stats["sentinel"], 1)
        self.assertEqual(ref.dest[:4].tolist(), [0, 127, 128, 129])
        self.assertEqual(ref.dest[-4:].tolist(), [last + 1, last + 127, -1, -1])
        self.assertEqual(ref.local[-1].tolist(), [int(ref.ids[16]) * PAGE + 1, int(ref.ids[16]) * PAGE + 127, -1, -1])
        self.assertEqual(ref.prefix(2048)[-1].tolist(), [0, 2])
        ref.dest[-1] = 0
        with self.assertRaises(RuntimeError):
            crosscheck(arrays, ref)

    def test_empty_union_and_capacity_threshold(self):
        spec = specs(selected=["empty"])[0]
        arrays = generate(spec)
        ref = reference(spec, arrays)
        crosscheck(arrays, ref)
        self.assertEqual(ref.counts, (0,) * OWNERS)
        self.assertEqual(ref.dest.tolist(), [-1] * OWNERS)
        self.assertEqual(ref.local.reshape(-1).tolist(), [-1] * OWNERS)
        self.assertEqual(ref.stats["sentinel"], 1)
        for live, expected in ((0, 1), (16383, 16383), (16384, 16384), (16385, 16512), (32768, 32768)):
            self.assertEqual(wire_rows(live, 32768), expected)

    def test_matrix_selection_and_determinism(self):
        matrix = specs()
        self.assertEqual(len(matrix), len({s["case"] for s in matrix}))
        for h in (32, 64, 128, 256, 512):
            self.assertTrue(any(s["H"] == h * 1024 and s["batch"] == 8 and s["Q"] == 256 for s in matrix))
            self.assertTrue(any(s["H"] == h * 1024 and s["batch"] == 1 and s["Q"] == 32 for s in matrix))
        self.assertEqual(specs(real=True)[0]["case"], "nativehf01")
        with self.assertRaises(RuntimeError):
            specs(selected=["nativehf01"])
        with self.assertRaises(RuntimeError):
            specs(selected=["nonexistent"])
        shared = specs(selected=["shared_tails"])[0]
        a, b = [reference(shared, generate(shared)) for _ in range(2)]
        self.assertGreater(a.stats["alias_hits"], 0)
        self.assertEqual(a.stats, b.stats)

    def test_padding_preserves_active_mapping_and_compact_pages(self):
        long_queries = specs(selected=["long_query", "long_query_328", "long_query_4104"])
        self.assertEqual([s["table_cols"] for s in long_queries], [320, 328, 4104])
        first = generate(long_queries[0], width=32)
        for item in long_queries[1:]:
            sample = generate(item, width=32)
            for actual, expected in zip(sample[:3], first[:3]):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(sample[4], first[4])
            self.assertEqual(sample[3].shape, (2, item["table_cols"]))
            np.testing.assert_array_equal(sample[3][:, :320], first[3])
            self.assertTrue((sample[3][:, 320:] == -1).all())
        real = specs(real=True, selected=["nativehf01"])[0]
        self.assertEqual(real["table_cols"], 2088)
        for item in (real, specs(selected=["shared_tails"])[0]):
            args = item["histories"], item["queries"], item["shared_pages_per_owner"]
            original, pages = compact_table(*args)
            padded, padded_pages = compact_table(*args, table_cols=original.shape[1] + OWNERS)
            self.assertEqual(pages, padded_pages)
            np.testing.assert_array_equal(original, padded[:, :-OWNERS])
            self.assertTrue((padded[:, -OWNERS:] == -1).all())


class ProbeTests(unittest.TestCase):
    def test_six_argument_plugin_tail_and_evidence(self):
        arrays, ref = legacy_fixture()
        crosscheck(arrays, ref)
        self.assertEqual(ref.prefix(128).shape, (8, 17))
        self.assertEqual(ref.prefix(2048)[7].tolist(), [2, 4])
        self.assertEqual(ref.counts, (7, 1, 0, 0, 0, 0, 0, 4))
        self.assertEqual(ref.local[7, 4:].tolist(), [-1] * 3)
        self.assertEqual(ref.dest[-7:].tolist(), [7 * 2176 + i for i in (128, 255, 2048, 2175)] + [-1] * 3)
        manifest = {"sha256": {"libdcp8_kernel.so": "kernel", "libdcp8_fused.so": "binding"}}
        report = dict(
            case="candidate_python_baseline_plugin",
            sha256=manifest["sha256"],
            schema_args=6,
            dispatch={"mark_": 1, "slots_": 1},
            slot_mask_dtype="torch.int32",
            prefix_shape=[8, 17],
            owner_counts=list(ref.counts),
            rank=7,
            binary_declined=True,
            page_prefix_exact=True,
            slots_exact=True,
        )
        verify_legacy_report(report, manifest)
        for key, wrong in (
            ("schema_args", 7),
            ("sha256", {}),
            ("dispatch", {"mark_": 1, "slots_": 2}),
            ("slot_mask_dtype", "torch.int8"),
            ("prefix_shape", [8, 2]),
            ("owner_counts", [0] * 8),
            ("binary_declined", False),
            ("page_prefix_exact", False),
            ("slots_exact", False),
        ):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                verify_legacy_report(dict(report, **{key: wrong}), manifest)

    def test_require_complete_ordered_inventory_and_isolation_receipt(self):
        library, kernel = Path("/lib.so"), Path("/lib/kernel.so")
        manifest = {"sha256": {library.name: "binding-hash", kernel.name: "kernel-hash"}}
        isolation = dict(ordinary_plan_exact=True, eligibility_fallback_exact=True)
        common = dict(cpu_exact=True, npu_exact=True, guards=True)
        mark = [
            dict(
                case=name,
                calls=["mark_", "mark_"],
                raw={"operator": "dcp8_fused::mark_"},
                binding=str(library),
                kernel=str(kernel),
                binding_sha256="binding-hash",
                kernel_sha256="kernel-hash",
                **common,
            )
            for name in MARK_CASES
        ]
        slots = [dict(case=case, calls=[["slots_", 128], ["slots_", 2048]], **common) for case in SLOT_CASES]

        def parse(script, records):
            output = "probe log\n" + "\n".join(json.dumps(row) for row in records)
            return probe_report(script, output, manifest, library, kernel)

        for script, rows, header in (("check_mark.py", mark, []), ("check_slots.py", slots, [isolation])):
            report = parse(script, header + rows)
            self.assertEqual(report["checks"], rows)
            if header:
                for key in isolation:
                    self.assertIs(report[key], True)
            for bad in (rows[1:], rows[:-1], [rows[1], *rows[1:]], rows[::-1], rows + rows[:1]):
                with self.subTest(script=script, count=len(bad)), self.assertRaises(RuntimeError):
                    parse(script, header + bad)
        for bad in (
            [],
            [isolation] * 2,
            [dict(ordinary_plan_exact=True)],
            [dict(isolation, ordinary_plan_exact=False)],
            [dict(isolation, eligibility_fallback_exact=False)],
        ):
            with self.assertRaises(RuntimeError):
                parse("check_slots.py", bad + slots)


class ComparisonTests(unittest.TestCase):
    def test_abba_preserves_samples_and_detects_input_drift(self):
        options = dict(real=False, case=["empty"], passes=2, rounds=3)
        spec = specs(selected=options["case"])[0]
        reports = []
        for arm, median in zip(("baseline", "candidate", "candidate", "baseline"), (4, 1, 3, 6)):
            values = [median - 0.25, median, median + 0.25]
            stages = {k: dict(samples_ms=values) for k in ("mark", "mark_native", "prefix_readback", "slots", "plan")}
            stages["post_max"] = dict(samples_ms=[v / 4 for v in values])
            stages["plan_cached"] = dict(samples_ms=[v / 2 for v in values])
            row = dict(
                **spec,
                stats={"mask_sha256": "same"},
                checks={"tile": arm},
                timing={"wall": stages, "event": stages},
            )
            reports.append(dict(arm=arm, rows=[row]))
        _, rows = combine(reports, options)
        self.assertEqual(rows[0]["baseline"]["wall"]["plan"]["pass_p50_ms"], [4, 6])
        self.assertEqual(rows[0]["speedup"]["wall"]["plan"], 2.5)
        self.assertEqual(rows[0]["baseline"]["event"]["plan_cached"]["pass_p50_ms"], [2, 3])
        self.assertEqual(rows[0]["speedup"]["wall"]["plan_cached"], 2.5)
        self.assertEqual(rows[0]["baseline"]["wall"]["post_max"]["pass_p50_ms"], [1, 1.5])
        self.assertEqual(rows[0]["speedup"]["event"]["post_max"], 2.5)
        truncated = deepcopy(reports)
        truncated[1]["rows"][0]["timing"]["event"]["post_max"]["samples_ms"].pop()
        with self.assertRaises(RuntimeError):
            combine(truncated, options)
        for field in ("stats", "checks"):
            other = deepcopy(reports)
            other[-1]["rows"][0][field] = {}
            with self.assertRaises(RuntimeError):
                combine(other, options)
        with self.assertRaises(RuntimeError):
            combine(reports[::-1][:2], options)


if __name__ == "__main__":
    unittest.main()
