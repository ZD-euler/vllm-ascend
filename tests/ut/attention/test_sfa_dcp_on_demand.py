# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for DCP prefill transport. Run with pytest --noconftest without vLLM."""

from __future__ import annotations

import ast
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

CP = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/context_parallel"
OPS = SimpleNamespace(**run_path(str(CP / "sfa_dcp_on_demand.py")))


def i32(values):
    return torch.tensor(values, dtype=torch.int32)


def one_page(indices, rank=0, seq_len=8, reduce_mask=lambda mask: None, **kwargs):
    return OPS.build_on_demand_kv_plan(
        i32([indices]),
        i32([1]),
        i32([seq_len]),
        i32([2]),
        i32([[0, 1]]),
        block_size=4,
        dcp_size=2,
        dcp_rank=rank,
        num_actual_tokens=1,
        reduce_mask=reduce_mask,
        **kwargs,
    )


class TestOnDemandKV(TestCase):
    def test_worker_registration_requires_matching_dcp8_bf16_fields(self):
        device = SimpleNamespace(type="npu", index=0)
        topk = SimpleNamespace(device=device, shape=(8, 2048), dtype=torch.int32)
        loader = Mock(return_value=True)

        def field(width, dtype=torch.bfloat16):
            return SimpleNamespace(device=device, shape=(9, 128, 1, width), ndim=4, dtype=dtype, stride=lambda dim: 1)

        module = "vllm_ascend.attention.context_parallel.dcp8_fused"
        with patch.dict("sys.modules", {module: SimpleNamespace(load_for_worker=loader)}):
            cache = (field(512), field(64))
            for fields, world, block in (
                (cache, 4, 128),
                (cache, 8, 64),
                (cache[:1], 8, 128),
                ((field(512, torch.float16), field(64, torch.float16)), 8, 128),
                ((field(512), field(32)), 8, 128),
            ):
                self.assertFalse(OPS.use_dcp8_fused(fields, topk, world, block))
            loader.assert_not_called()
            self.assertTrue(OPS.use_dcp8_fused(cache, topk, 8, 128))
            loader.assert_called_once_with(device)

    def test_short_prefix_ignores_unused_columns(self):
        # Only the first two columns are consumed by mode 3, even when the
        # remaining columns name a visible row or stale out-of-range tokens.
        plan = one_page([1, 1, 0, 99], seq_len=2)
        self.assertEqual(plan.local_slots.tolist(), [9])
        self.assertEqual(plan.dest_slots.tolist(), [1, -1])
        # A paired load can consume one extra visible candidate only when
        # the causal prefix ends in the middle of a pair.
        for extra, expected in ((2, [8, 10]), (3, [8])):
            with self.subTest(extra=extra):
                plan = one_page([0, 0, 0, extra, 1], seq_len=3)
                self.assertEqual(plan.local_slots.tolist(), expected)

    def test_addressable_future_and_invalid_candidates(self):
        # Some mode-3 kernels load future candidates in the active columns
        # before applying causality. Keep their KV, preserve the original
        # indices, and never index through missing columns or invalid pages.
        topk = i32([[0, -1, 7, 9, 15, 99, -2, 1]])
        plan = OPS.build_on_demand_kv_plan(
            topk,
            i32([1]),
            i32([6]),
            i32([2]),
            i32([[0, 1, -1, 2]]),
            block_size=4,
            dcp_size=2,
            dcp_rank=1,
            num_actual_tokens=1,
            reduce_mask=lambda mask: None,
        )
        self.assertEqual(plan.local_slots.tolist(), [11])
        self.assertEqual(plan.dest_slots.tolist(), [0, 7])

    def test_batch_union_scatter_preserves_each_ranks_logical_topk(self):
        # The two requests share physical page 5 on both ranks. Their second
        # pages differ and the compact dictionary sorts page 2 before 5.
        physical = [[5, 2], [5, 7]]
        table = i32([[1, 4, 0, 3], [1, 4, 2, 5]])
        topks = [
            [[0, 8, 4, 8], [12, 0, 4, 12], [0, 8, 3, 8], [0, 11, 11, 8, 4], [10]],
            [[1, 9, 0], [0, 1, 6], [0], [4, 0], [2]],
        ]
        # The fifth query is padding and cannot add either of its hits.
        hits = [([0, 4, 7, 8, 11], [0, 4]), ([1, 4, 5], [4, 6])]
        masks = torch.zeros(2, 2, 12, dtype=torch.int8)
        for rank, owners in enumerate(hits):
            for owner, slots in enumerate(owners):
                masks[rank, owner, slots] = 1
        expected_slots = [[8, 9, 20, 21, 23, 28, 31], [8, 20, 22, -1, -1, -1, -1]]
        destinations = i32([0, 1, 4, 5, 7, 8, 11, 12, 16, 18, -1, -1, -1, -1])
        rng = torch.Generator().manual_seed(7)
        original = torch.randn(2, 8, 4, 2, 6, generator=rng).bfloat16()
        sends = []
        for rank, rows in enumerate(topks):

            def reduce_mask(mask, rank=rank):
                self.assertEqual((mask.dtype, mask.nbytes), (torch.int8, 24))
                torch.testing.assert_close(mask, masks[rank])
                mask.copy_(masks.amax(0))

            indices = i32([row + [-1] * (8 - len(row)) for row in rows]).unsqueeze(1)
            saved = indices.clone()
            plan = OPS.build_on_demand_kv_plan(
                indices,
                i32([2, 4]),
                i32([13, 12]),
                i32([2, 5, 7]),
                table,
                block_size=4,
                dcp_size=2,
                dcp_rank=rank,
                num_actual_tokens=4,
                reduce_mask=reduce_mask,
            )
            torch.testing.assert_close(indices, saved)
            torch.testing.assert_close(plan.local_slots, torch.tensor(expected_slots[rank], dtype=torch.int64))
            torch.testing.assert_close(plan.dest_slots, destinations)
            self.assertEqual((plan.rows_per_rank, plan.num_pages), (7, 6))
            sends.append(OPS.pack_on_demand_kv(original[rank].split((4, 2), -1), plan))

        self.assertEqual(sends[1][3:].count_nonzero().item(), 0)
        sends[1][3:].fill_(42)  # Padding must never overwrite a live destination, including row zero.
        restored = OPS.scatter_on_demand_kv(torch.cat(sends), plan, block_size=4, split_sizes=(4, 2))
        self.assertTrue(all(x.is_contiguous() for x in restored))
        cache = torch.cat(restored, -1)
        self.assertEqual(cache.shape, (6, 4, 2, 6))
        for rows in topks:
            for row, tokens in enumerate(rows[:4]):
                req = row // 2
                # Direct reads from unmodified physical shards, independent
                # of the compact dictionary and the transport addresses.
                expected = torch.stack([original[t // 4 % 2, physical[req][t // 8], t % 4] for t in tokens])
                positions = i32(tokens)
                actual = cache[table[req, positions // 4], positions % 4]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_empty_owner_and_raw_packed_bytes(self):
        for dtype in (torch.int8, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                raw = (torch.arange(256) + torch.arange(12)[:, None]).to(torch.uint8).reshape(3, 4, 1, 256)
                sends = []
                for rank in range(2):
                    plan = one_page([3, 3, 3, 3, 3, 3, 3], rank)
                    self.assertEqual(plan.local_slots.tolist(), [11] if rank == 0 else [-1])
                    self.assertEqual(plan.dest_slots.tolist(), [3, -1])
                    sends.append(OPS.pack_on_demand_kv((raw.view(dtype),), plan).view(torch.uint8))
                self.assertEqual(sends[1].count_nonzero().item(), 0)
                gathered = torch.cat(sends).view(dtype)
                (cache,) = OPS.scatter_on_demand_kv(gathered, plan, block_size=4, split_sizes=(256,))
                self.assertEqual(cache.shape, (2, 4, 1, 256))
                self.assertEqual(cache.dtype, dtype)
                # Packed QSFA can preprocess entire pages, including misses.
                expected = torch.zeros_like(cache, dtype=torch.uint8)
                expected[0, 3] = raw[2, 3]
                torch.testing.assert_close(cache.view(torch.uint8), expected)

    def test_empty_and_full_unions_still_pack_a_single_collective(self):
        # Neither peer alone saturates an owner. The union needs four rows
        # per rank even though the second owner has no hits.
        plan = one_page([0, 1], rank=1, reduce_mask=lambda mask: mask[0, 2:].fill_(1))
        self.assertEqual(plan.rows_per_rank, 4)
        self.assertEqual(plan.dest_slots.tolist(), [0, 1, 2, 3, -1, -1, -1, -1])
        self.assertEqual(plan.local_slots.tolist(), [-1] * 4)
        empty = one_page([-1] * 4)
        self.assertEqual(empty.rows_per_rank, 1)
        self.assertEqual(empty.dest_slots.tolist(), [-1, -1])
        packed = OPS.pack_on_demand_kv((torch.ones(3, 4, 1, 8),), empty)
        torch.testing.assert_close(packed, torch.zeros(1, 1, 8))

    def test_large_dcp8_hccl_send_capacity(self):
        # Capacities for eight 512K histories with 256-token query chunks.
        local_rows = 525312
        cases = (
            (0, 1),
            (16383, 16383),
            (16384, 16384),
            (16385, 16512),
            (33054, 33152),
            (65943, 66048),
            (131644, 131712),
            (262807, 262912),
            (local_rows - 1, local_rows),
            (local_rows, local_rows),
        )
        for hits, expected in cases:
            with self.subTest(hits=hits):
                rows = OPS._gather_rows(hits, local_rows, device_type="npu", dcp_size=8, block_size=128)
                self.assertEqual(rows, expected)
        for device, world, block in (("cpu", 8, 128), ("npu", 4, 128), ("npu", 8, 64)):
            with self.subTest(device=device, world=world, block=block):
                rows = OPS._gather_rows(33054, local_rows, device_type=device, dcp_size=world, block_size=block)
                self.assertEqual(rows, 33054)

    def test_kernel_plan_passes_tile_prefix_and_preserves_live_owner_counts(self):
        def reduce_mask(mask):
            self.assertEqual(mask.dtype, torch.int8)
            mask[0, -1] = 1  # MAX with a peer-only hit.

        def tile_prefix(mask, block):
            self.assertEqual(mask.dtype, torch.int32)
            counts = mask.unflatten(1, (-1, min(block, 512))).sum(-1)
            return counts.cumsum(1, dtype=torch.int32)

        def slots(mask, prefix, ids, block, rows, rank, *, compact):
            self.assertEqual(mask.dtype, torch.int32)
            full = mask.cumsum(1, dtype=torch.int32)
            step = min(block, 512) if compact else 1
            torch.testing.assert_close(prefix, full[:, step - 1 :: step])
            return OPS._hits_to_slots(full, ids, block, rows, rank)

        for block, compact in ((1, True), (4, True), (1024, True), (4, False)):
            with self.subTest(block=block, compact=compact):
                kernels = SimpleNamespace(
                    mark_hits_into_scratch=OPS._mark_hits, hits_to_slots=partial(slots, compact=compact)
                )
                if compact:
                    kernels.tile_prefix = tile_prefix
                # The requests select different owners. A peer supplies one extra hit on owner zero.
                plan = OPS.build_on_demand_kv_plan(
                    i32([[0], [0]]),
                    i32([1, 2]),
                    i32([block, block]),
                    i32([5, 7]),
                    i32([[0], [3]]),
                    block_size=block,
                    dcp_size=2,
                    dcp_rank=1,
                    num_actual_tokens=2,
                    reduce_mask=reduce_mask,
                    kernels=kernels,
                )
                self.assertEqual((plan.owner_counts, plan.rows_per_rank), ((2, 1), 2))
                self.assertEqual(plan.local_slots.tolist(), [7 * block, -1])
                self.assertEqual(plan.dest_slots.tolist(), [0, 2 * block - 1, 3 * block, -1])
                empty = one_page([-1], kernels=kernels)
                self.assertEqual((empty.owner_counts, empty.rows_per_rank), ((0, 0), 1))

    def test_dcp8_plan_keeps_reduced_bytes_and_counts_the_short_final_tile(self):
        pages, block, rank = 17, 128, 6
        ids = torch.arange(pages, dtype=torch.int64) + (1 << 35)
        reduced = []

        def reduce_mask(mask):
            mask[rank, -1] = 1  # Peer-only hit in this owner's 17th page.
            mask[0, :4] = 1
            reduced.append(mask)

        def binary_tile_prefix(mask, dictionary, page_size):
            self.assertIs(mask, reduced[-1])
            self.assertEqual(mask.dtype, torch.int8)
            self.assertIs(dictionary, ids)
            self.assertEqual(page_size, block)
            counts = torch.stack([tile.sum(1) for tile in mask.split(2048, dim=1)], dim=1)
            return counts.cumsum(1, dtype=torch.int32)

        def slots(mask, prefix, dictionary, page_size, capacity, owner):
            self.assertIs(mask, reduced[-1])
            self.assertEqual(prefix[rank].tolist(), [1, 2])
            return OPS._hits_to_slots(mask.cumsum(1, dtype=torch.int32), dictionary, page_size, capacity, owner)

        kernels = SimpleNamespace(
            mark_hits_into_scratch=OPS._mark_hits, binary_tile_prefix=binary_tile_prefix, hits_to_slots=slots
        )
        plan = OPS.build_on_demand_kv_plan(
            i32([[127]]),
            i32([1]),
            i32([128]),
            ids,
            i32([[rank * pages + 15]]),
            block_size=block,
            dcp_size=8,
            dcp_rank=rank,
            num_actual_tokens=1,
            reduce_mask=reduce_mask,
            kernels=kernels,
        )
        self.assertEqual(plan.owner_counts, (4, 0, 0, 0, 0, 0, 2, 0))
        self.assertEqual(plan.rows_per_rank, 4)
        self.assertEqual(plan.local_slots.tolist(), [int(ids[15]) * block + 127, int(ids[16]) * block + 127, -1, -1])
        base = rank * pages * block
        self.assertEqual(plan.dest_slots.view(8, 4)[rank].tolist(), [base + 2047, base + 2175, -1, -1])

    def test_query_bounds_follow_layout_including_empty_requests_and_padding(self):
        cache = OPS.OnDemandQueryCache()
        ends, lengths = i32([2, 2, 3]), i32([8, 0, 9])
        bounds = cache.get(4, 3, ends, lengths)
        self.assertEqual(bounds[0][:3].tolist(), [0, 0, 2])
        self.assertEqual(bounds[1].tolist(), [7, 8, 9, 0])
        self.assertIs(cache.get(4, 3, ends, lengths), bounds)
        self.assertEqual(cache.get(4, 2, ends, lengths)[1].tolist(), [7, 8, 0, 0])
        self.assertEqual(cache.get(2, 2, ends, lengths)[1].tolist(), [7, 8])
        lengths = i32([4, 0, 3])
        self.assertEqual(cache.get(2, 2, ends, lengths)[1].tolist(), [3, 4])
        self.assertEqual(cache.get(2, 2, i32([1, 1, 2]), lengths)[1].tolist(), [4, 3])
        # A single request can end before the scheduled or the padded row count.
        for end, actual, expected in ((2, 3, [7, 8, 0, 0]), (3, 2, [6, 7, 0, 0]), (0, 2, [0] * 4)):
            with self.subTest(end=end, actual=actual):
                requests, visible = cache.get(4, actual, i32([end]), i32([8]))
                torch.testing.assert_close(requests, i32([0] * 4))
                torch.testing.assert_close(visible, i32(expected))

    def test_transfer_buffers_are_private_until_scatter_and_match_the_cache_layout(self):
        sizes = (4, 2)
        changes = (((2, 4), 1, torch.bfloat16), (sizes, 2, torch.bfloat16), (sizes, 1, torch.float16))
        for widths, heads, dtype in changes:
            with self.subTest(widths=widths, heads=heads, dtype=dtype):
                plan = one_page([3, 0, 4])
                cache = torch.arange(72, dtype=torch.bfloat16).view(3, 4, 1, 6)
                initial = OPS.prepare_on_demand_kv((cache + 2).split(sizes, -1), plan)
                received = torch.cat((initial.send, initial.send))
                initial.scatter(received, block_size=4, split_sizes=sizes)
                pending = OPS.prepare_on_demand_kv(cache.split(sizes, -1), plan)
                self.assertEqual(pending.output.data_ptr(), received.data_ptr())
                other = OPS.prepare_on_demand_kv((cache + 1).split(sizes, -1), plan)
                self.assertIsNone(other.output)
                torch.testing.assert_close(pending.send, cache[2, [0, 3]])
                torch.testing.assert_close(other.send, pending.send + 1)
                received.copy_(torch.cat((pending.send, pending.send)))
                fields = pending.scatter(received, block_size=4, split_sizes=sizes)
                # The total width can stay the same even if the split changes.
                changed = torch.full((3, 4, heads, 6), 13, dtype=dtype)
                fresh = OPS.prepare_on_demand_kv(changed.split(widths, -1), plan)
                self.assertIsNone(fresh.output)
                self.assertNotEqual(fresh.send.data_ptr(), pending.send.data_ptr())
                torch.testing.assert_close(fresh.send, changed[2, [0, 3]])
                torch.testing.assert_close(torch.cat(fields, -1)[0, [0, 3]], cache[2, [0, 3]])

    def test_transfer_buffer_limit_includes_send_and_receive(self):
        cache = (torch.ones(3, 4, 1, 8),)
        for excess in (0, 1):
            with self.subTest(excess=excess):
                plan = one_page([3])
                transfer = OPS.prepare_on_demand_kv(cache, plan)
                received = torch.cat((transfer.send, transfer.send))
                limit = transfer.send.nbytes + received.nbytes - excess
                with patch.dict(OPS.prepare_on_demand_kv.__globals__, _MAX_REUSABLE_BYTES=limit):
                    transfer.scatter(received, block_size=4, split_sizes=(8,))
                following = OPS.prepare_on_demand_kv(cache, plan)
                self.assertEqual(following.send.data_ptr() == transfer.send.data_ptr(), excess == 0)
                self.assertIs(following.output, None if excess else received)

    def test_field_major_transfer_handles_strided_pages_empty_owners_and_reuse(self):
        sizes = (512, 64)
        rng = torch.Generator().manual_seed(7)
        rope_stores = []

        def use_npu_layout(cache, plan):
            device = SimpleNamespace(type="npu")
            specs = tuple(SimpleNamespace(device=device, shape=x.shape, ndim=x.ndim, dtype=x.dtype) for x in cache)
            return OPS._use_field_major(specs, plan)

        def scatter(dst, indices, values):
            self.assertEqual((indices.shape, indices.dtype), ((len(values), 1), torch.int32))
            self.assertGreater(len(values), 0)
            if values.shape[1] == sizes[1]:
                self.assertEqual(dst.shape, (64, sizes[1]))
                rope_stores.append(indices)
            dst.index_copy_(0, indices[:, 0].long(), values)

        def field(owner, layer, index, width):
            if owner == 4:
                # Row gaps still need the bounded fallback, including its last chunk.
                return torch.randn(4, 4, 1, width + 1, generator=rng).bfloat16()[..., :width]
            # Owner zero shares one pitch across fields on layer zero, then
            # changes only the RoPE pitch. Keep a storage offset and no suffix.
            gap = 1 + layer * index if owner == 0 else (index + owner) % 2
            pitch = (4 + gap) * width
            raw = torch.randn(1 + 3 * pitch + 4 * width, generator=rng).bfloat16()
            return raw.as_strided((4, 4, 1, width), (pitch, width, width, 1), 1)

        def wait_for_gather(transfer):
            pending = []
            transfer.wait(SimpleNamespace(wait=lambda: pending.append(transfer._pending_scatter)))
            self.assertEqual(len(pending), 1)
            return pending[0]

        for sk, empty in ((scatter, False), (None, False), (scatter, True)):
            with (
                self.subTest(sk=sk is not None, empty=empty),
                patch.object(torch.ops._C_ascend, "npu_scatter_nd_update_sk", sk, create=True),
                patch.dict(OPS.prepare_on_demand_kv.__globals__, _use_field_major=use_npu_layout, _STRIDED_COPY_ROWS=1),
            ):
                hits = ((),) * 8 if empty else ((0, 7), (1,), (), (4,), (1, 3, 6), (), (), (7,))
                tokens = [8 * owner + slot for owner, selected in enumerate(hits) for slot in selected]
                plans = [
                    OPS.build_on_demand_kv_plan(
                        i32([tokens or [-1]]),
                        i32([1]),
                        i32([64]),
                        i32([3, 1]),
                        i32([list(range(16))]),
                        block_size=4,
                        dcp_size=8,
                        dcp_rank=rank,
                        num_actual_tokens=1,
                        reduce_mask=lambda mask: None,
                    )
                    for rank in range(8)
                ]
                rows = 1 if empty else 3
                previous = None
                page_slots = schedule = rope_indices = None
                for layer in range(2):
                    rope_stores.clear()
                    sends, expected = [], []
                    for owner, selected in enumerate(hits):
                        cache = tuple(field(owner, layer, i, width) for i, width in enumerate(sizes))
                        transfer = OPS.prepare_on_demand_kv(cache, plans[owner])
                        self.assertTrue(transfer.field_major)
                        # Physical pages 3 and 1 map to the first and second compact pages.
                        packed = torch.zeros(rows, sum(sizes), dtype=torch.bfloat16)
                        source = torch.cat([torch.cat((x[3], x[1])) for x in cache], -1)
                        live = source.index_select(0, i32(selected))[:, 0]
                        packed[: len(selected)] = live
                        expected.append(live)
                        wire = torch.cat([piece.flatten() for piece in packed.split(sizes, -1)])
                        torch.testing.assert_close(transfer.send.flatten(), wire, atol=0, rtol=0)
                        sends.append(transfer.send)
                        if owner == 0:
                            receiver = transfer
                    if not empty:
                        if layer == 0:
                            page_slots = plans[0]._page_slots[(4, 5)]
                            self.assertEqual(page_slots.tolist(), [15, 8])
                        else:
                            self.assertIs(plans[0]._page_slots[(4, 5)], page_slots)
                            self.assertEqual(plans[0]._page_slots[(4, 6)].tolist(), [18, 9])
                    if previous is not None:
                        self.assertEqual(receiver.send.data_ptr(), previous[0].data_ptr())
                        self.assertIs(receiver.output, previous[1])
                    gathered = torch.cat(sends, out=receiver.output)
                    # The first follower prepares indices before joining the
                    # collective. The next one uses the published schedule.
                    pending = wait_for_gather(receiver)
                    if layer == 0:
                        schedule = pending
                        self.assertIsNone(plans[0]._field_scatter)
                        live = [(owner, count) for owner, count, _ in schedule.live]
                        self.assertEqual(live, [(i, len(x)) for i, x in enumerate(hits) if x])
                        rope_indices = schedule.rope_indices
                        if sk and not empty:
                            torch.testing.assert_close(rope_indices, i32(tokens).view(-1, 1))
                        else:
                            self.assertIsNone(rope_indices)
                    else:
                        self.assertIsNone(pending)
                    fields = receiver.scatter(gathered, block_size=4, split_sizes=sizes)
                    self.assertIs(plans[0]._field_scatter, schedule)
                    self.assertEqual(len(rope_stores), int(rope_indices is not None))
                    if rope_indices is not None:
                        self.assertIs(rope_stores[0], rope_indices)
                    self.assertTrue(all(x.is_contiguous() for x in fields))
                    actual = torch.cat(fields, -1).view(64, -1).index_select(0, i32(tokens))
                    torch.testing.assert_close(actual, torch.cat(expected), atol=0, rtol=0)
                    if layer == 0:
                        previous = (receiver.send, gathered)
                        receiver.send.fill_(37)  # The next pack must clear both padding tails again.

    def test_fused_pack_handles_layerwise_gaps_padding_and_fallback(self):
        sizes = (512, 64)
        capacity = 3
        slots = torch.tensor([7, 0, -1])

        def pack(main, rope, indices, count, wire):
            self.assertIs(indices, slots)
            for src, dst in zip((main, rope), OPS._wire_fields(wire), strict=True):
                dst.zero_()
                for j, slot in enumerate(indices[:count].tolist()):
                    dst[j].copy_(src[slot // 4, slot % 4, 0])

        for mode in ("strided", "empty", "unaligned", "blocked", "error"):
            error = RuntimeError("pack failed") if mode == "error" else None
            op = Mock(wraps=pack, side_effect=error)
            pitch = 4 * sum(sizes) + (1 if mode == "unaligned" else 16)
            raw = torch.arange(16 + 2 * pitch).bfloat16()
            main = raw.as_strided((2, 4, 1, 512), (pitch, 512, 512, 1), 16)
            rope = raw.as_strided((2, 4, 1, 64), (pitch, 64, 64, 1), 16 + 4 * 512)
            npu = SimpleNamespace(
                get_npu_format=lambda x, blocked=main if mode == "blocked" else None: 29 if x is blocked else 2
            )
            count = 0 if mode == "empty" else 2
            plan = OPS.OnDemandKVPlan(slots, i32([-1] * 24), 16, capacity, (count,) + (0,) * 7, 0)
            wire = torch.full((capacity, 1, sum(sizes)), -1, dtype=torch.bfloat16)
            with (
                self.subTest(mode=mode),
                patch.dict("sys.modules", torch_npu=npu),
                patch.dict(OPS._pack_field_major.__globals__, _fused_op=Mock(return_value=op)),
            ):
                if error is not None:
                    with self.assertRaises(RuntimeError) as caught:
                        OPS._pack_field_major((main, rope), plan, wire, use_fused=True)
                    self.assertIs(caught.exception, error)
                    continue
                observed = OPS._pack_field_major((main, rope), plan, wire, use_fused=True)
                self.assertIs(observed, wire)
                self.assertEqual(op.call_count, int(mode in ("strided", "empty")))
                expected = []
                for src in (main, rope):
                    plane = torch.zeros(capacity, src.shape[-1], dtype=torch.bfloat16)
                    if count:
                        plane[0], plane[1] = src[1, 3, 0], src[0, 0, 0]
                    expected.append(plane.flatten())
                torch.testing.assert_close(wire.flatten(), torch.cat(expected), atol=0, rtol=0)

    def test_default_transfer_ignores_registered_fused_operators(self):
        sizes = (512, 64)
        cache = tuple(torch.arange(4 * width).view(1, 4, 1, width).bfloat16() for width in sizes)
        plan = OPS.OnDemandKVPlan(torch.tensor([2]), i32([4 * rank + 2 for rank in range(8)]), 8, 1, (1,) * 8, 0)
        registered = Mock(return_value=Mock(side_effect=AssertionError("unexpected fused dispatch")))
        with patch.dict(
            OPS.prepare_on_demand_kv.__globals__,
            _use_field_major=lambda *_: True,
            _fused_op=registered,
            _field_store=lambda: OPS._index_copy,
        ):
            transfer = OPS.prepare_on_demand_kv(cache, plan)
            transfer.wait(Mock())
            output = transfer.scatter(transfer.send.repeat(8, 1, 1), block_size=4, split_sizes=sizes)
        for field, source in zip(output, cache, strict=True):
            torch.testing.assert_close(field[:, 2], source[:, 2].expand(8, -1, -1))
        registered.assert_not_called()

    def test_fused_scatter_uses_global_slots_and_skips_owner_indices(self):
        sizes = (512, 64)
        cache = tuple(torch.ones(1, 4, 1, width, dtype=torch.bfloat16) for width in sizes)
        dest = i32([3] + [-1] * 13 + [28, 31])
        gathered = torch.zeros(16, 1, 576, dtype=torch.bfloat16)
        main, rope = gathered.view(8, -1).split((1024, 128), -1)
        main[0, :512], rope[0, :64] = 2, 3
        main[7], rope[7] = 4, 5

        def restore(wire, slots, out_main, out_rope):
            self.assertIs(wire, gathered)
            self.assertIs(slots, dest)
            for out, plane in ((out_main, main), (out_rope, rope)):
                rows = out.view(32, -1)
                rows[slots[slots >= 0].long()] = plane.reshape(16, -1)[slots >= 0]

        for mode in ("fused", "blocked", "misaligned", "disabled", "error"):
            error = RuntimeError("launch failed") if mode == "error" else None
            op = Mock(wraps=restore, side_effect=error)
            wire = gathered
            if mode == "misaligned":
                wire = gathered.new_empty(gathered.numel() + 1)[1:].view_as(gathered).copy_(gathered)
            npu = SimpleNamespace(
                get_npu_format=lambda x, blocked=dest if mode == "blocked" else None: 29 if x is blocked else 2
            )
            plan = OPS.OnDemandKVPlan(torch.tensor([2, -1]), dest, 8, 2, (1,) + (0,) * 6 + (2,), 0)
            work = Mock()
            with (
                self.subTest(mode=mode),
                patch.dict("sys.modules", torch_npu=npu),
                patch.dict(
                    OPS.prepare_on_demand_kv.__globals__,
                    _use_field_major=lambda *_: True,
                    _fused_op=lambda name, device, scatter=op: scatter if name == "scatter_" else None,
                    _field_store=lambda: OPS._index_copy,
                ),
            ):
                transfer = OPS.prepare_on_demand_kv(cache, plan, use_fused=mode != "disabled")
                transfer.wait(work)
                work.wait.assert_called_once_with()
                self.assertEqual(transfer._pending_scatter is None, mode != "disabled")
                if error is not None:
                    with self.assertRaises(RuntimeError) as caught:
                        transfer.scatter(wire, block_size=4, split_sizes=sizes)
                    self.assertIs(caught.exception, error)
                    self.assertIsNone(plan._buffers)
                    self.assertIsNone(plan._field_scatter)
                    continue
                fields = transfer.scatter(wire, block_size=4, split_sizes=sizes)
                self.assertEqual(op.call_count, int(mode == "fused"))
                self.assertEqual(plan._field_scatter is None, mode == "fused")
                for field, first in zip(fields, (2, 3), strict=True):
                    self.assertTrue(field.is_contiguous())
                    rows = field.view(32, -1)
                    self.assertTrue((rows[3] == first).all())
                    self.assertTrue((rows[[28, 31]] == first + 2).all())

    def test_combined_rope_store_requires_multiple_owners_and_bounded_int32_planes(self):
        # Eight owners with 32,768 BF16 rows each need exactly 32 MiB for RoPE.
        for active, count, rows, combined in (
            (1, 1, 1, False),
            (8, 32768, 32768, True),
            (8, 32769, 32769, False),
            (8, 1, 1 << 22, False),
        ):
            with self.subTest(active=active, count=count, rows=rows):
                counts = (count,) * active + (0,) * (8 - active)
                dest = torch.arange(8, dtype=torch.int32)[:, None] * rows + torch.arange(count, dtype=torch.int32)
                dest[active:] = -1
                plan = OPS.OnDemandKVPlan(torch.arange(count), dest.flatten(), 8 * rows, count, counts, 0)
                schedule = OPS._prepare_field_scatter(plan, 1, Mock())
                self.assertEqual(schedule.rope_indices is not None, combined)

    def test_field_scatter_wait_joins_once_and_keeps_failed_transfers_private(self):
        cache = tuple(torch.ones(1, 4, 1, width, dtype=torch.bfloat16) for width in (512, 64))
        for failure in ("prepare", "wait"):
            error = RuntimeError(failure)
            prepare = Mock(wraps=OPS._prepare_field_scatter, side_effect=error if failure == "prepare" else None)
            work = SimpleNamespace(wait=Mock(side_effect=error if failure == "wait" else None))
            with (
                self.subTest(failure=failure),
                patch.dict(
                    OPS.prepare_on_demand_kv.__globals__,
                    _use_field_major=lambda *_: True,
                    _prepare_field_scatter=prepare,
                ),
            ):
                plan = OPS.OnDemandKVPlan(torch.tensor([0]), i32([0] + [-1] * 7), 8, 1, (1,) + (0,) * 7, 0)
                transfer = OPS.prepare_on_demand_kv(cache, plan)
                with self.assertRaises(RuntimeError) as caught:
                    transfer.wait(work)
                self.assertIs(caught.exception, error)
                prepare.assert_called_once()
                work.wait.assert_called_once_with()
                self.assertIsNone(plan._field_scatter)
                self.assertIsNone(plan._buffers)

    def test_wait_and_scatter_on_different_streams_do_not_recycle_buffers(self):
        events = []
        launch = object()
        waiter = SimpleNamespace(wait_stream=lambda s: events.append(("waiter", s)))
        consumer = SimpleNamespace(wait_stream=lambda s: events.append(("consumer", s)))
        current = SimpleNamespace(stream=launch)
        npu = SimpleNamespace(stream=lambda s: patch.object(current, "stream", s))
        with (
            patch.dict(OPS.prepare_on_demand_kv.__globals__, _current_stream=lambda _: current.stream),
            patch.object(torch, "npu", npu, create=True),
        ):
            cache = (torch.ones(3, 4, 1, 8),)
            plan = one_page([3])
            transfer = OPS.prepare_on_demand_kv(cache, plan)
            received = torch.cat((transfer.send, transfer.send))
            received.record_stream = lambda s: events.append(("received", s))
            plan.dest_slots.record_stream = lambda s: events.append(("dest", s))
            current.stream = waiter
            transfer.wait(SimpleNamespace(wait=lambda: events.append(("work", current.stream))))
            current.stream = consumer
            (field,) = transfer.scatter(received, block_size=4, split_sizes=(8,))
            current.stream = launch
            following = OPS.prepare_on_demand_kv(cache, plan)
        torch.testing.assert_close(field[0, 3], cache[0][2, 3])
        self.assertEqual(events[:3], [("work", launch), ("waiter", launch), ("consumer", launch)])
        self.assertCountEqual(events[3:], [("received", consumer), ("dest", consumer)])
        self.assertIsNone(following.output)
        self.assertNotEqual(following.send.data_ptr(), transfer.send.data_ptr())


def load_dispatch(events, graph):
    """Run the native SFA forward and DCP hooks with CPU doubles at the device and connector boundaries."""

    class BaseSFA:
        def exec_kv(self, values, cos, sin, kv_cache, *args, **kwargs):
            if not self.uses_packed_sfa_main_cache:
                events.append("write")
                kv_cache[0].copy_(values)
            return None, values

        def _store_packed_kv_cache(self, pe, values, scale, kv_cache, *args):
            events.append("write")
            kv_cache[0].copy_(values)

        def _q_proj_and_k_up_proj(self, x):
            events.append("project")
            return x, x

    def gather_query(q, pe):
        events.append("query")
        return scope["DCPGatherContext"](torch.zeros(2, 1, 20), None, None, (16, 4))

    def gather(payload, group, output=None):
        events.append(("rows", len(payload)) if payload.ndim == 3 else "pages")
        received = output if output is not None else payload.new_zeros((2 * payload.shape[0], *payload.shape[1:]))
        if payload.ndim == 3:
            impl.last_transfer = payload, received

        def wait():
            # A missing wait leaves zeros or the previous layer's KV.
            events.append("wait")
            received.copy_(torch.cat((payload, payload)))

        return received, SimpleNamespace(wait=wait)

    def attention(impl, q, pe, kv, indices, meta, ends, lengths, *, block_table, sparse_mode, return_lse):
        context = meta.dcp_context
        decode = context.kv_gather_block_ids is None
        assert (sparse_mode, return_lse) == ((0, True) if decode else (3, False))
        assert ends is meta.cum_query_lens
        assert lengths is (context.seq_lens if decode else meta.seq_lens)
        assert block_table is (context.block_table if decode else context.kv_gather_block_table)
        if not decode:
            torch.testing.assert_close(indices, impl.expected_topk.unsqueeze(1))
            assert all(field.is_contiguous() for field in kv)
        events.append("sfa")
        positions = indices[:, 0, 0].clamp_min(0)
        out = kv[0][block_table[0, positions // meta.block_size], positions % meta.block_size]
        if return_lse:
            return out, torch.zeros(1, len(out), 1), torch.ones(1, len(out), 1)
        return out

    scope = dict(
        vars(OPS),
        __name__=__name__,
        dataclass=dataclass,
        DCPImplMixin=type("DCPImplMixin", (), {}),
        AscendSFAImpl=BaseSFA,
        AscendSFADCPMetadata=SimpleNamespace,
        AscendAttentionState=SimpleNamespace(DecodeOnly="decode", SpecDecoding="spec"),
        CUDAGraphMode=SimpleNamespace(FULL="full"),
        is_forward_context_available=lambda: True,
        get_forward_context=lambda: graph,
        PreprocessType=SimpleNamespace(NATIVE="native", PROLOG_V3="prolog"),
        OProjRowParallelOp=type("OProjRowParallelOp", (), {}),
        wait_for_kv_layer_from_connector=lambda _: None,
        notify_kv_cache_written=lambda _: None,
        attention_transfer_window=nullcontext,
        maybe_save_kv_layer_to_connector=lambda *_: events.append("save"),
        HAS_TRITON=False,
        _index_select_kv_blocks=lambda x, ids: x.index_select(0, ids),
        all_gather_async=gather,
        enable_sfa_dcp_force_tmajor_restore=lambda: False,
        DeviceOperator=SimpleNamespace(execute_sparse_flash_attention_process=attention),
    )
    path = CP / "sfa_dcp_utils.py"
    nodes = ast.parse(path.read_text(encoding="utf-8")).body
    as_bytes = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == "as_byte_view")
    exec(compile(ast.Module([as_bytes], type_ignores=[]), str(path), "exec"), scope)
    path = CP.parent / "sfa_v1.py"
    nodes = ast.parse(path.read_text(encoding="utf-8")).body
    base = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == "AscendSFAImpl")
    methods = {"_forward_impl", "_get_indexcache_topk_indices", "_update_indexcache_topk_indices"}
    for node in base.body:
        if isinstance(node, ast.FunctionDef) and node.name in methods:
            exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), scope)
            setattr(BaseSFA, node.name, scope[node.name])
    path = CP / "sfa_cp.py"
    nodes = ast.parse(path.read_text(encoding="utf-8")).body
    names = {"DCPGatherContext", "SharedKVPlan", "DCPContext", "AscendSFADCPImpl"}
    classes = [node for node in nodes if isinstance(node, ast.ClassDef) and node.name in names]
    exec(compile(ast.Module(classes, type_ignores=[]), str(path), "exec"), scope)
    cls = scope["AscendSFADCPImpl"]

    def new_context():
        return scope["DCPContext"](i32([0, 1]), i32([[2]]), i32([4]), i32([2]), i32([[0, 1]]))

    impl = cls.__new__(cls)
    impl._start_dcp_query_gather = gather_query
    return impl, new_context


class TestPrefillDispatch(TestCase):
    def setUp(self):
        self.events = []
        self.graph = SimpleNamespace(cudagraph_runtime_mode=None)
        self.impl, self.new_context = load_dispatch(self.events, self.graph)
        self.impl.__dict__.update(
            _on_demand_kv=True,
            _is_mtp_layer=False,
            _sharded_indexer=False,
            _local_topk=False,
            _dcp_index_topk=4,
            dcp_group=object(),
            dcp_size=2,
            dcp_rank=0,
            qk_rope_head_dim=4,
            enable_sparse_sfa_turboquant=False,
            uses_packed_sfa_main_cache=False,
            use_index_cache=True,
            topk_indices_buffer=i32([[2, 0, 2, -1], [0, 0, 0, -1]]),
            _reduce_on_demand_mask=lambda _: self.events.append("mask"),
            _remap_sparse_indices=self.remap,
            _merge_dcp_outputs=self.merge,
            preprocess_type="native",
            prepare_query_hook=None,
            rope_single=lambda x, *_: x,
            _compose_sfa_kv_cache=lambda cache: cache,
            _get_indexer_attn_metadata=lambda: SimpleNamespace(),
            _prepare_indexer_metadata=lambda *_: None,
            indexer=self.indexer,
            g_proj=None,
            o_proj=None,
            _decode_o_proj_out=False,
            _parallel_o_proj=None,
            _v_up_proj=lambda x: x[:, 0],
            _finalize_o_proj=lambda x, dst: dst.copy_(x),
            layerwise_kv_cache_hook=SimpleNamespace(wait_for_layer=lambda _: self.events.append("load")),
        )
        self.meta = SimpleNamespace(
            dcp_context=self.new_context(),
            attn_state="prefill",
            pcp_partitioned=False,
            pcp_has_global_prefill=False,
            num_prefills=1,
            num_decodes=0,
            num_decode_tokens=0,
            num_actual_tokens=2,
            num_input_tokens=2,
            block_size=4,
            max_seq_len=4,
            seq_lens=i32([4]),
            cum_query_lens=i32([2]),
            sin=None,
            cos=None,
            slot_mapping=i32([0, 1]),
        )
        self.cache = tuple(torch.zeros(3, 4, 1, d, dtype=torch.bfloat16) for d in (16, 4))

    def indexer(self, *args, **kwargs):
        self.events.append("index")
        return self.impl.expected_topk.unsqueeze(1)

    def remap(self, indices):
        self.events.append("remap")
        return indices

    def merge(self, output, *args, **kwargs):
        self.events.append("merge")
        return output

    def run_layer(self, layer, *, produce=None):
        impl, meta = self.impl, self.meta
        self.events.clear()
        impl._on_demand_layer_idx = layer
        impl.layer_name = f"model.layers.{layer}"
        impl.skip_topk = produce is None
        impl.runtime_has_indexer = not impl.skip_topk
        impl.expected_topk = impl.topk_indices_buffer.clone() if produce is None else produce
        values = torch.arange(12).reshape(3, 4, 1, 1) + 10 * layer
        impl.prepare_native_inputs_hook = lambda x: (x, values)
        hidden = torch.zeros(meta.num_input_tokens, self.cache[0].shape[-1])
        result = impl._forward_impl(impl.layer_name, hidden, self.cache, meta, output=torch.empty_like(hidden))
        self.assertIsNone(meta.dcp_context.gather_context)
        torch.testing.assert_close(impl.topk_indices_buffer, impl.expected_topk)
        # Each layer has distinct KV, even when reusing the same hit plan.
        expected = 8 + impl.expected_topk[:, 0] % meta.block_size + 10 * layer
        torch.testing.assert_close(result[:, 0], expected.float())
        return self.events.copy()

    def test_indexer_and_consecutive_followers_overlap_at_different_boundaries(self):
        producer = ["load", "write", "project", "pages", "index", "wait", "sfa", "save"]
        first = ["load", "write", "mask", ("rows", 2), "project", "wait", "sfa", "save"]
        reused = ["load", "write", ("rows", 2), "project", "wait", "sfa", "save"]
        # max_seq_len == K. A short sequence still goes through the union.
        self.assertEqual(self.run_layer(0, produce=self.impl.topk_indices_buffer.clone()), producer)
        self.assertIsNone(self.meta.dcp_context.query_cache)
        self.assertEqual(self.run_layer(1), first)
        send, received = self.impl.last_transfer
        self.assertEqual(self.run_layer(2), reused)
        next_send, next_received = self.impl.last_transfer
        self.assertEqual(next_send.data_ptr(), send.data_ptr())
        self.assertEqual(next_received.data_ptr(), received.data_ptr())
        # A new producer overwrites the same buffer and changes the hit set.
        self.assertEqual(self.run_layer(3, produce=i32([[1, 0, -1, -1], [0, 1, -1, -1]])), producer)
        self.assertEqual(self.run_layer(4), first)
        new_send, new_received = self.impl.last_transfer
        self.assertNotEqual(new_send.data_ptr(), send.data_ptr())
        self.assertNotEqual(new_received.data_ptr(), received.data_ptr())
        self.assertEqual(self.run_layer(5), reused)
        self.impl.topk_indices_buffer = i32([[2, 1, -1, -1], [1, 1, -1, -1]])
        self.assertEqual(self.run_layer(6), first)
        self.impl.topk_indices_buffer[0, 0] = 0
        self.assertEqual(self.run_layer(8), first)
        # Simulate the next step reusing both TopK and length buffers.
        self.meta.dcp_context = self.new_context()
        self.meta.seq_lens.fill_(8)
        self.meta.max_seq_len = 8
        self.impl.topk_indices_buffer[0, 0] = 3
        self.assertEqual(self.run_layer(9), first)

    def test_full_coverage_followers_reuse_the_union_and_still_send_rows(self):
        self.meta.seq_lens.fill_(8)
        self.meta.max_seq_len = 8
        self.impl.topk_indices_buffer.copy_(i32([[0, 1, 2, 3], [4, 5, 6, 7]]))
        self.assertEqual(self.run_layer(1), ["load", "write", "mask", ("rows", 4), "project", "wait", "sfa", "save"])
        self.assertEqual(self.run_layer(2), ["load", "write", ("rows", 4), "project", "wait", "sfa", "save"])

    def test_packed_follower_waits_for_the_packed_cache_commit(self):
        self.impl.uses_packed_sfa_main_cache = True
        self.cache = (torch.zeros(3, 4, 1, 32, dtype=torch.int8),)
        self.assertEqual(self.run_layer(1), ["load", "project", "write", "mask", ("rows", 2), "wait", "sfa", "save"])

    def test_fp8_followers_reuse_byte_transport_and_restore_all_bit_patterns(self):
        self.impl.uses_packed_sfa_main_cache = True
        previous = None
        for layer in (1, 2):
            raw = (torch.arange(256) + torch.arange(12)[:, None] + layer).to(torch.uint8).view(3, 4, 1, 256)
            cache = (raw.view(torch.float8_e4m3fn),)
            self.impl._on_demand_layer_idx = layer
            self.impl._start_shared_kv_gather(cache, self.meta)
            send, received = self.impl.last_transfer
            self.assertEqual((send.dtype, received.dtype), (torch.uint8, torch.uint8))
            if previous is not None:
                self.assertEqual(send.data_ptr(), previous[0].data_ptr())
                self.assertEqual(received.data_ptr(), previous[1].data_ptr())
            previous = send, received
            (field,) = self.impl._finish_dcp_kv_gather(cache, self.meta)
            self.assertEqual(field.dtype, cache[0].dtype)
            expected = torch.zeros(2, 4, 1, 256, dtype=torch.uint8)
            expected[0, [0, 2]] = raw[2, [0, 2]]
            torch.testing.assert_close(field.view(torch.uint8), expected)

    def test_single_token_prefill_with_decode_only_scheduler_state(self):
        # A cached prefill tail can be scheduled as DecodeOnly. DCP still
        # classifies it as prefill and supplies a history gather table.
        self.meta.attn_state = "decode"
        self.meta.num_actual_tokens = self.meta.num_input_tokens = 1
        self.meta.cum_query_lens = i32([1])
        self.impl.topk_indices_buffer = i32([[3, 0, 3, -1]])
        self.assertEqual(self.run_layer(1), ["load", "write", "mask", ("rows", 2), "project", "wait", "sfa", "save"])

    def test_original_routes(self):
        for case in ("disabled", "mixed", "graph", "pcp", "decode"):
            with self.subTest(case=case):
                self.impl._on_demand_kv = case != "disabled"
                self.graph.cudagraph_runtime_mode = "full" if case == "graph" else None
                self.meta.pcp_partitioned = case == "pcp"
                self.meta.num_decodes = self.meta.num_decode_tokens = int(case in ("mixed", "decode"))
                if case == "decode":
                    self.meta.attn_state = "decode"
                    self.meta.num_prefills = 0
                    self.meta.dcp_context.kv_gather_block_ids = None
                events = self.run_layer(1)
                self.assertIsNone(self.meta.dcp_context.query_cache)
                if case == "decode":
                    self.assertEqual(events, ["load", "write", "project", "query", "remap", "sfa", "merge", "save"])
                else:
                    self.assertEqual(events, ["load", "write", "project", "pages", "wait", "sfa", "save"])
