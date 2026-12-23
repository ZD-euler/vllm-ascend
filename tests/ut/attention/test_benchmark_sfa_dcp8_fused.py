# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the DCP8 benchmark's independent data and validation helpers."""

import json
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

SCRIPT = Path(__file__).resolve().parents[3] / "benchmarks/benchmark_sfa_dcp8_fused.py"
BENCH = SimpleNamespace(**run_path(str(SCRIPT)))


class TestDCP8Benchmark(unittest.TestCase):
    def test_padding_is_allocated_and_missing_from_every_live_mask(self):
        for name in BENCH.CASES:
            batches = [BENCH.make_batch(name, rank) for rank in range(BENCH.WORLD)]
            union = torch.stack([batch.local_mask for batch in batches]).amax(0)
            for rank, batch in enumerate(batches):
                with self.subTest(case=name, rank=rank):
                    padding = batch.topk[int(batch.ends[-1]) :, 0]
                    self.assertEqual(len(padding), 3)
                    tokens = padding[:, 0].long()
                    self.assertTrue(torch.equal(tokens, int(batch.lengths[-1]) + torch.arange(3)))
                    self.assertTrue((padding == tokens[:, None]).all())
                    self.assertTrue((tokens < len(batch.physical[-1]) * BENCH.STRIPE).all())
                    pages = batch.table[-1, tokens // BENCH.BLOCK].long()
                    slots = pages * BENCH.BLOCK + tokens % BENCH.BLOCK
                    self.assertEqual(slots.unique().numel(), 3)
                    self.assertFalse(batch.local_mask.flatten()[slots].any())
                    self.assertFalse(union.flatten()[slots].any())
                    witnesses = BENCH.check_query_padding(batch, union)
                    self.assertEqual([row["token"] for row in witnesses], tokens.tolist())
                    bad_union = union.clone()
                    bad_union.flatten()[slots[1]] = 1
                    with self.assertRaisesRegex(AssertionError, "already selected"):
                        BENCH.check_query_padding(batch, bad_union)

    def test_consecutive_followers_compare_only_after_both_attention_calls(self):
        context = SimpleNamespace(shared_kv_plan=object(), query_cache=object())
        case = SimpleNamespace(
            meta=SimpleNamespace(dcp_context=context),
            layers=("producer", "first", "second"),
            caches=(1, 2),
            topk=object(),
            query=object(),
        )
        events = []
        references = [torch.tensor([i], dtype=torch.bfloat16) for i in case.caches]
        plan = object()

        def transport(impl, cache, meta):
            events.append(("transport", impl, cache))
            self.assertIs(meta, case.meta)
            if impl == "first":
                self.assertIsNone(context.shared_kv_plan)
                self.assertIsNone(context.query_cache)
                context.shared_kv_plan = plan
            else:
                self.assertIs(context.shared_kv_plan, plan)
            return cache, object()

        def attend(meta, topk, query, fields):
            events.append(("attend", fields))
            self.assertIs(meta, case.meta)
            self.assertIs(topk, case.topk)
            self.assertIs(query, case.query)
            return torch.tensor([fields], dtype=torch.bfloat16)

        def compare(reference, actual):
            events.append(("compare", int(reference[0])))
            return BENCH.sfa_difference(reference, actual)

        overrides = dict(transport=transport, attend=attend, sfa_difference=compare)
        with patch.dict(BENCH.consecutive_sfa.__globals__, overrides):
            differences = BENCH.consecutive_sfa(case, references)
        self.assertEqual(
            events,
            [
                ("transport", "first", 1),
                ("attend", 1),
                ("transport", "second", 2),
                ("attend", 2),
                ("compare", 1),
                ("compare", 2),
            ],
        )
        self.assertEqual([row["mismatched_bf16_elements"] for row in differences], [0, 0])
        references[1].fill_(3)
        with patch.dict(BENCH.consecutive_sfa.__globals__, overrides):
            differences = BENCH.consecutive_sfa(case, references)
        self.assertEqual([row["mismatched_bf16_elements"] for row in differences], [0, 1])

    def test_prefill_masks_from_attention_table(self):
        for name in BENCH.CASES:
            with self.subTest(case=name):
                batch = BENCH.make_batch(name, rank=3)
                expected = torch.zeros_like(batch.local_mask).flatten()
                begin = 0
                for request, (history, count) in enumerate(BENCH.CASES[name]):
                    rows = batch.topk[begin : begin + count, 0]
                    self.assertEqual(int(batch.ends[request]), begin + count)
                    self.assertEqual(int(batch.lengths[request]), history + count)
                    self.assertTrue(torch.equal(rows.max(1).values, history + torch.arange(count)))
                    self.assertTrue(((rows[:, 1:] > rows[:, :-1]) | (rows[:, 1:] == -1)).all())
                    self.assertFalse(((rows[:, :-1] == -1) & (rows[:, 1:] >= 0)).any())
                    tokens = rows[rows >= 0].long()
                    pages = batch.table[request, tokens // BENCH.BLOCK].long()
                    expected[pages * BENCH.BLOCK + tokens % BENCH.BLOCK] = 1
                    begin += count
                self.assertTrue(torch.equal(expected, batch.local_mask.flatten()))
                self.assertEqual(len(batch.topk), begin + 3)
                self.assertTrue((batch.topk[begin:] >= 0).all())
                shared = sum(history >= BENCH.STRIPE for history, _ in BENCH.CASES[name])
                self.assertEqual(sum(map(len, batch.physical)) - len(batch.ids), max(0, shared - 1))

    def test_partial_or_missing_plugin_fails(self):
        package = Path("vllm_ascend/attention/context_parallel/_dcp8_fused")
        libraries = ("libdcp8_kernel.so", "libdcp8_fused.so")
        with TemporaryDirectory() as tmp:
            loader = SimpleNamespace(_DIRECTORY=Path(tmp), _LIBRARIES=libraries)
            wheel = SimpleNamespace(files=[])
            with self.assertRaisesRegex(AssertionError, "Missing installed wheel entry"):
                BENCH.read_plugin(wheel, loader)
            wheel.files = [package / name for name in ("manifest.json", *libraries)]
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({"operators": ["scatter_"]}), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "all four DCP8 operators"):
                BENCH.read_plugin(wheel, loader)
            manifest.write_text(json.dumps({"operators": BENCH.OPS}), encoding="utf-8")
            metadata, digest = BENCH.read_plugin(wheel, loader)
            self.assertEqual(tuple(metadata["operators"]), BENCH.OPS)
            self.assertEqual(len(digest), 32)

    def test_device_and_layout_checks(self):
        batch = BENCH.make_batch("causal", rank=0)
        device = torch.device("cpu")
        with torch.random.fork_rng(devices=[]):
            fields = BENCH.cache_fields(3, "layerwise", device, seed=10)
        for field, width in zip(fields, BENCH.WIDTHS, strict=True):
            self.assertEqual(field.stride(0) % width, 16)
            self.assertEqual(field.stride(1), width)
            self.assertGreater(field.storage_offset(), 0)
        with self.assertRaisesRegex(AssertionError, "indexed NPU"):
            BENCH.check_layout(fields, batch.topk, batch.table, device)

    def test_physical_slots_and_destination_padding(self):
        ids = torch.tensor([5, 11], dtype=torch.int32)
        selected = [torch.empty(0, dtype=torch.int64) for _ in range(BENCH.WORLD)]
        selected[0], selected[1] = torch.tensor([1, 3]), torch.tensor([BENCH.BLOCK + 2])
        dest = torch.full((BENCH.WORLD, 2), -1, dtype=torch.int32)
        dest[0] = selected[0]
        dest[1, 0] = 3 * BENCH.BLOCK + 2
        plan = SimpleNamespace(
            dcp_rank=1,
            num_pages=2 * BENCH.WORLD,
            rows_per_rank=2,
            owner_counts=tuple(map(len, selected)),
            local_slots=torch.tensor([11 * BENCH.BLOCK + 2, -1]),
            dest_slots=dest.flatten(),
        )
        BENCH.check_plan(plan, ids, selected, 2, 1)
        dest[1, 1] = 0
        with self.assertRaisesRegex(AssertionError, "destination padding"):
            BENCH.check_plan(plan, ids, selected, 2, 1)
        dest[1, 1] = -1
        plan.local_slots[0] = BENCH.BLOCK + 2
        with self.assertRaisesRegex(AssertionError, "physical slots"):
            BENCH.check_plan(plan, ids, selected, 2, 1)

    def test_all_owner_fields_and_padding_bytes(self):
        capacity = 2
        selected = [torch.empty(0, dtype=torch.int64) for _ in range(BENCH.WORLD)]
        selected[0], selected[1] = torch.tensor([2, 4]), torch.tensor([1])
        full, restored, planes = [], [], []
        for width in BENCH.WIDTHS:
            source = torch.zeros(BENCH.WORLD, BENCH.BLOCK, 1, width, dtype=torch.bfloat16)
            source[0, 2].fill_(1)
            source[0, 4].fill_(2)
            source[1, 1].fill_(3)
            full.append(source)
            restored.append(source.clone())
            plane = source.new_zeros(BENCH.WORLD, capacity, width)
            plane[0] = source[0, [2, 4], 0]
            plane[1, 0] = source[1, 1, 0]
            planes.append(plane.flatten(1))
        wire = torch.cat(planes, dim=1).view(-1, 1, sum(BENCH.WIDTHS))
        BENCH.check_payload(full, restored, wire, selected, capacity)
        flat = wire.view(BENCH.WORLD, -1)
        for owner, column in ((1, BENCH.WIDTHS[0]), (1, -1), (7, 0)):
            flat[owner, column] = -0.0
            with self.assertRaisesRegex(AssertionError, "Nonzero padding"):
                BENCH.check_payload(full, restored, wire, selected, capacity)
            flat[owner, column] = 0
        flat[0, 0] = -1
        with self.assertRaisesRegex(AssertionError, "Wrong gathered bytes"):
            BENCH.check_payload(full, restored, wire, selected, capacity)
        flat[0, 0] = 1
        restored[1][1, 1, 0, 3] = 10
        with self.assertRaisesRegex(AssertionError, "Wrong restored bytes"):
            BENCH.check_payload(full, restored, wire, selected, capacity)

    def test_sfa_difference_uses_bf16_bits(self):
        reference = torch.zeros(33, 2, 2, dtype=torch.bfloat16)
        actual = reference.clone()
        actual[0, 0, 0] = -0.0
        actual[-1, 1, 1] = 2
        result = BENCH.sfa_difference(reference, actual)
        self.assertEqual(result["mismatched_bf16_elements"], 2)
        self.assertEqual(result["max_abs_diff"], 2.0)
        self.assertEqual(result["elements"], reference.numel())
        actual[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(AssertionError, "Nonfinite"):
            BENCH.sfa_difference(reference, actual)
