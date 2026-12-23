# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate SFA DCP row transport, scatter and mode-3 attention on one NPU."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.attention.context_parallel.sfa_dcp_on_demand import (  # noqa: E402
    OnDemandKVPlan,
    build_on_demand_kv_plan,
    pack_on_demand_kv,
    prepare_on_demand_kv,
    scatter_on_demand_kv,
)
from vllm_ascend.ops.triton.dcp import sfa_on_demand  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton  # noqa: E402
from vllm_ascend.utils import enable_custom_op  # noqa: E402


def test_dcp8_field_major_reuse_and_cross_stream_scatter():
    # Register the real SK operator when present. Without it, scatter uses index_copy_.
    enable_custom_op()
    block, widths = 128, (512, 64)
    counts = (5, 0, 9, 2, 7, 1, 6, 4)
    rows = max(counts)
    positions = torch.tensor([0, 5, 31, 127, 128, 137, 156, 247, 255])
    dest = torch.full((8, rows), -1, dtype=torch.int32)
    physical = torch.full((8, rows), -1, dtype=torch.int64)
    for owner, count in enumerate(counts):
        dest[owner, :count] = owner * 2 * block + positions[:count]
        physical[owner, :count] = positions[:count] ^ block  # Reverse the two physical pages.
    slots = dest.flatten().npu()
    plans = [OnDemandKVPlan(physical[i].npu(), slots, 16, rows, counts, i) for i in range(8)]
    rng = torch.Generator().manual_seed(961)
    producer, consumer = torch.npu.current_stream(), torch.npu.Stream()
    first_send = gathered = None
    for layer in range(2):
        transfers, expected_wire = [], []
        expected = [torch.empty((16 * block, width * 2), dtype=torch.uint8) for width in widths]
        for owner, count in enumerate(counts):
            cache, planes = [], []
            for width, target in zip(widths, expected, strict=True):
                shape = (2, block + int(owner % 2 == 0), 1, 2 * width)
                raw = torch.randint(256, shape, dtype=torch.uint8, generator=rng)
                cache.append(raw.npu().view(torch.bfloat16)[:, :block])
                values = raw[:, :block].reshape(-1, 2 * width)[physical[owner, :count]]
                target[dest[owner, :count].long()] = values
                plane = torch.zeros((rows, 2 * width), dtype=torch.uint8)
                plane[:count] = values
                planes.append(plane.flatten())
            expected_wire.append(torch.cat(planes))
            transfers.append(prepare_on_demand_kv(tuple(cache), plans[owner], kernels=sfa_on_demand))
        assert all(t.field_major for t in transfers)
        receiver = transfers[0]
        if layer:
            assert receiver.send is first_send and receiver.output is gathered
            # Safe, distinct, deliberately wrong addresses reveal any read
            # from the producer's cached slots by the other stream.
            cached = plans[0]._owner_slots
            assert cached is not None
            cached.copy_(torch.arange(rows, device="npu", dtype=cached.dtype).repeat(8, 1))
        else:
            first_send = receiver.send
            assert receiver.output is None
        # Simulate the single AllGather and its completion event on this NPU.
        gathered = torch.cat([t.send for t in transfers], out=receiver.output)
        ready = torch.npu.Event()
        ready.record()
        with torch.npu.stream(consumer if layer else producer):
            receiver.wait(ready)
            fields = receiver.scatter(gathered, block_size=block, split_sizes=widths)
        if layer:
            producer.wait_stream(consumer)
            assert plans[0]._owner_slots is cached and plans[0]._buffers is None
        assert torch.equal(gathered.view(torch.uint8).cpu().reshape(8, -1), torch.stack(expected_wire))
        live = dest[dest >= 0].long()
        for field, target, width in zip(fields, expected, widths, strict=True):
            assert field.dtype == torch.bfloat16 and field.shape == (16, block, 1, width)
            actual = field.view(torch.uint8).cpu().reshape(16 * block, -1)
            assert torch.equal(actual[live], target[live])


@pytest.mark.parametrize(
    "widths,dtype,k,rank",
    [
        ((512, 64), torch.bfloat16, 2048, 0),
        ((512, 64), torch.float16, 4096, 1),
        ((656,), torch.int8, 513, 1),
        ((656,), torch.float8_e4m3fn, 2048, 1),
        ((656,), torch.float8_e5m2, 2048, 0),
        ((656,), torch.uint8, 4096, 0),
    ],
)
def test_sfa_on_demand_matches_torch(widths, dtype, k, rank):
    block, pages = 128, 13  # The final 512-row hit-mask tile is partial.
    rng = torch.Generator().manual_seed(81)
    # Preserve the physical page stride, including an unused row after each page.
    byte_width = sum(widths) * dtype.itemsize
    heads = 2 if dtype == torch.float16 else 1
    raw = torch.randint(256, (pages + 1, block + 1, heads, byte_width), generator=rng, dtype=torch.uint8)
    cpu_cache, npu_cache = [storage[:, :block].view(dtype).split(widths, -1) for storage in (raw, raw.npu())]
    ids = torch.arange(1, pages + 1, dtype=torch.int64 if rank else torch.int32)
    cols = torch.arange(2 * pages, dtype=torch.int32)
    table = (cols % 2 * pages + cols // 2).repeat(2, 1)
    ends = torch.tensor([2, 3], dtype=torch.int32)
    last = 2 * pages * block - 1
    lengths = torch.tensor([last + 1, 2800], dtype=torch.int32)

    def run(topk, cache, *, empty, kernels=None):
        hits = []

        def reduce_mask(mask):
            assert mask.dtype == torch.int8 and mask.nbytes == 2 * pages * block
            hits.append(mask.cpu().clone())
            if not empty:
                mask[0, -37:] = 1  # Additional rows selected only on a peer.

        plan = build_on_demand_kv_plan(
            topk,
            *(x.to(topk.device) for x in (ends, lengths, ids, table)),
            block_size=block,
            dcp_size=2,
            dcp_rank=rank,
            num_actual_tokens=3,
            reduce_mask=reduce_mask,
            kernels=kernels,
        )
        packed = pack_on_demand_kv(cache, plan, kernels=kernels)
        assert packed.is_contiguous() and packed.dtype == dtype
        packed_bytes = packed.view(torch.uint8)
        # A distinct peer payload exposes incorrect rank offsets in scatter.
        peer = torch.full_like(packed_bytes, 117)
        gathered = torch.cat((peer, packed_bytes) if rank else (packed_bytes, peer)).view(dtype)
        restored = scatter_on_demand_kv(gathered, plan, block_size=block, split_sizes=widths, kernels=kernels)
        assert all(field.is_contiguous() and field.dtype == dtype for field in restored)
        assert [field.shape for field in restored] == [(2 * pages, block, heads, w) for w in widths]
        result = torch.cat([field.view(torch.uint8).cpu() for field in restored], -1).flatten(0, 1)
        dest = plan.dest_slots.cpu()
        valid = dest >= 0
        reference = gathered.view(torch.uint8).cpu()[valid]
        if len(widths) == 1:
            expected = torch.zeros_like(result)
            expected[dest[valid]] = reference
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        else:
            torch.testing.assert_close(result[dest[valid]], reference, rtol=0, atol=0)
        return hits[0], plan.local_slots.cpu(), dest, packed_bytes.cpu()

    for step in range(2):
        topk = torch.randint(1400, (4, k), generator=rng, dtype=torch.int32)
        topk[:, ::7] = -1
        topk[:, 1:7] = torch.tensor([0, 128, 128, 256, -2, 90000])
        topk[1, 4] = last
        if k == 2048:
            # A fully valid row alongside rows with internal holes and padding.
            topk[1] = torch.randperm(2400, generator=rng)[:k]
            topk[1, -1] = last
        if k == 513 and step == 1:
            topk.fill_(-1)
            topk[:, 0] = 0  # Rank one must send only zeros after a nonempty invocation.
        empty = dtype in (torch.float16, torch.float8_e5m2) and step == 1
        if empty:
            topk.fill_(-1)
        if dtype == torch.uint8 and step == 1:
            topk[1, : last + 1] = torch.arange(last + 1)  # Both owners are fully covered.
        if k >= 2048:
            topk = topk.unsqueeze(1)
        device_topk = topk.npu()
        assert sfa_on_demand.can_use_triton(device_topk, npu_cache)
        expected = run(topk, cpu_cache, empty=empty)
        actual = run(device_topk, npu_cache, empty=empty, kernels=sfa_on_demand)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
        assert torch.equal(device_topk.cpu(), topk)


@pytest.mark.parametrize("table_cols", [18, 4096, 4097, 4104, 8192, 8193])
def test_mark_hits_single_query_across_three_chunks(table_cols):
    block, pages = 128, 9
    columns = torch.arange(2 * pages, dtype=torch.int32)
    table = torch.full((1, table_cols), -1, dtype=torch.int32)
    table[0, : len(columns)] = columns % 2 * pages + columns // 2
    topk = torch.full((1, 1, 2051), -1, dtype=torch.int32)
    # Token 128 straddles the first chunk boundary. A mode-3 kernel can
    # load future token 2049. The odd causal prefix allows one extra lane
    # for a paired load in the final chunk, but excludes token 2.
    topk[0, 0, [0, 1023, 1024, 1025, 2047, 2048]] = torch.tensor([0, 128, 128, 2049, 128, 2048], dtype=torch.int32)
    topk[0, 0, 2049:] = torch.tensor([1, 2])
    topk[0, 0, 7:10] = torch.tensor([-2, 2**31 - 1, table_cols * block])
    if table_cols >= 4096:
        # The last address must work on both sides of the UB preload limit.
        table[0, -1] = 2
        table[0, -2] = 2 * pages
        topk[0, 0, 10:12] = torch.tensor([18 * block, (table_cols - 1) * block + 9])
        topk[0, 0, 12] = (table_cols - 2) * block + 3
    mask = torch.zeros((2, pages * block), dtype=torch.int32, device="npu")
    mask[1, -3] = 1  # A standalone mask has no spare sentinel element.
    sfa_on_demand.mark_hits(
        topk.npu(),
        torch.tensor([0], dtype=torch.int32, device="npu"),
        torch.tensor([2049], dtype=torch.int32, device="npu"),
        table.npu(),
        block,
        mask,
    )
    expected_mask = torch.zeros((2, pages * block), dtype=torch.int32)
    expected_mask[0, [0, 1, 8 * block, 8 * block + 1]] = 1
    expected_mask[1, [0, -3]] = 1
    if table_cols >= 4096:
        expected_mask[0, 2 * block + 9] = 1
    torch.testing.assert_close(mask.cpu(), expected_mask, rtol=0, atol=0)


@pytest.mark.parametrize("table_cols,width", [(5, 32), (5, 2048), (5, 2051), (4104, 2048), (8193, 2048)])
def test_mark_hits_accumulates_across_candidate_batches(table_cols, width):
    # More than 2**20 candidates with distinct hits on either side of the
    # workspace boundary. Leave padding in both input strides on device.
    block, rows = 128, 32769 if width == 32 else 513
    topk = torch.full((rows, width + 1), -1, dtype=torch.int32)
    topk[0, :6] = torch.tensor([0, 127, 128, 256, 512, 640])
    topk[1, :width] = 129  # Repeated in the last, partial batch as well.
    topk[2:-2, : width // 2] = 383  # Heavy contention on both a slot and the invalid sentinel.
    topk[-2, width - 1] = 383
    topk[-1, :5] = torch.tensor([129, 129, -1, 1, 3])
    requests = torch.zeros(rows, dtype=torch.int32)
    requests[1] = requests[-1] = 1
    visible = torch.full_like(requests, width)
    visible[-1] = 3
    table = torch.full((2, table_cols + 1), -1, dtype=torch.int32)
    table[:, :5] = torch.tensor([[1, -1, 0, 2, 4], [2, 3, 1, 0, 4]])
    table[:, table_cols] = 0  # A lookup into the row padding would create a false hit.
    expected = torch.zeros((2, 2 * block), dtype=torch.int32)
    expected[1, 8] = 1  # Already set by a previous invocation.
    storage = torch.zeros(expected.numel() + 2, dtype=torch.int32)
    storage[:-2].copy_(expected.flatten())
    storage[-1] = 73  # Guard immediately beyond the private sentinel.
    storage = storage.npu()
    if width == 2051:
        # With 3072 padded candidates per row, successive 32768-entry
        # windows split rows 10 and 21 at columns 2048 and 1024. The
        # shorter request also exercises the odd partner in the new window.
        topk[10, 2047:2049] = torch.tensor([5, 6])
        requests[21] = 1
        visible[21] = 1025
        topk[21].fill_(-1)
        topk[21, 1023:1027] = torch.tensor([7, 9, 10, 11])
        # The first batch ends after row 340. Both batches have a tail
        # following their last complete window, each with a unique hit.
        topk[340, width - 1] = 7
        topk[341, 0] = 8
        topk[-2, width - 2] = 9
        expected[0, block + 5 : block + 10] = 1
        expected[1, [7, 9, 10]] = 1
    if table_cols == 4104:
        # With 512K history and 256 new tokens, the last real pages are
        # 4095 and 4097. Put their hits in different candidate batches.
        history = 512 * 1024
        table[0, 4095] = 2
        table[1, 4097] = 3
        visible[0] = history + 1
        visible[-1] = history + 256
        topk[0, 6:8] = torch.tensor([history - 1, table_cols * block + 21])
        topk[-1, 0] = history + 255
        topk[-1, 4] = -1
        expected[1, [127, 255]] = 1
    topk = topk.npu()[:, :width]
    requests, visible, table = requests.npu(), visible.npu(), table.npu()[:, :table_cols]
    # Only tile padding can set the sentinel on this first invocation.
    # A pre-existing bit and a repeated hit must both survive the next call.
    sfa_on_demand.mark_hits_into_scratch(topk[1:2], requests[1:2], visible[1:2], table, block, storage[:-1])
    first = torch.zeros_like(expected)
    first[1, [8, 129]] = 1
    result = storage.cpu()
    torch.testing.assert_close(result[:-2].view_as(first), first, rtol=0, atol=0)
    assert result[-2:].tolist() == [int(width == 2051), 73]
    sfa_on_demand.mark_hits_into_scratch(topk, requests, visible, table, block, storage[:-1])
    expected[0, [0, 127, 128, 255]] = 1
    expected[1, [1, 129]] = 1
    result = storage.cpu()
    torch.testing.assert_close(result[:-2].view_as(expected), expected, rtol=0, atol=0)
    assert result[-2:].tolist() == [1, 73]


@pytest.mark.parametrize("rows,width", [(2048, 2048), (1379, 2051)])
def test_mark_hits_striped_batch_and_partial_row(rows, width):
    # The first case fills exactly 2**22 candidates. With 3072 padded
    # columns the boundary splits row 1365 at column 1024, followed by
    # the rest of that row and a short batch with a partial window.
    block = 128
    topk = torch.arange(rows * (width + 1), dtype=torch.int32).view(rows, width + 1)
    pages = topk.numel() // block + 1
    table = torch.arange(pages, dtype=torch.int32).view(1, -1)
    requests = torch.zeros(rows, dtype=torch.int32, device="npu")
    visible = torch.full_like(requests, pages * block)
    storage = torch.zeros(pages * block + 2, dtype=torch.int32)
    storage[-3] = 1  # Pre-existing hit.
    storage[-1] = 73  # Guard beyond the private sentinel.
    device_storage = storage.npu()
    sfa_on_demand.mark_hits_into_scratch(
        topk.npu()[:, :width], requests, visible, table.npu(), block, device_storage[:-1]
    )
    # Every candidate has a unique slot. The extra input column must
    # remain unmarked, and only tile padding can set the sentinel.
    storage[: topk.numel()].view_as(topk)[:, :width] = 1
    storage[-2] = int(width == 2051)
    torch.testing.assert_close(device_storage.cpu(), storage, rtol=0, atol=0)


@pytest.mark.parametrize("block", [1, 16, 128, 512, 1024])
def test_hits_to_slots_partial_pages_and_large_physical_ids(block):
    ids = torch.tensor([2**33 + 7, 9, 2**34 + 1, 5], dtype=torch.int64)
    mask = torch.zeros((3, len(ids) * block), dtype=torch.int32)
    mask[0, [block - 1, 2 * block]] = 1
    # A full page starts at send ordinal one. The final owner is empty.
    mask[1, [0, 3 * block - 1, 4 * block - 1]] = 1
    mask[1, block : 2 * block] = 1
    rows = min(mask.shape[1], block + 5)
    prefix = mask.cumsum(1, dtype=torch.int32)
    device_mask, device_ids = mask.npu(), ids.npu()
    compact = sfa_on_demand.tile_prefix(device_mask, block)
    tile = min(block, 512)
    torch.testing.assert_close(compact.cpu(), prefix[:, tile - 1 :: tile], rtol=0, atol=0)
    expected = torch.full((3, rows), -1, dtype=torch.int32)
    expected[0, :2] = torch.tensor([block - 1, 2 * block])
    slots = mask[1].nonzero().flatten()
    expected[1, : len(slots)] = mask.shape[1] + slots
    physical = torch.full((rows,), -1, dtype=torch.int64)
    physical[: len(slots)] = ids[slots // block] * block + slots % block
    for counts in (prefix.npu(), compact):
        local, dest = sfa_on_demand.hits_to_slots(device_mask, counts, device_ids, block, rows, 1)
        torch.testing.assert_close(dest.cpu(), expected.flatten(), rtol=0, atol=0)
        torch.testing.assert_close(local.cpu(), physical, rtol=0, atol=0)


@pytest.mark.parametrize("widths,dtype", [((512, 64), torch.bfloat16), ((656,), torch.float8_e4m3fn)])
def test_pack_kv_single_row_tiles_with_strided_heads(widths, dtype):
    pages, block, heads = 2, 128, 2
    rng = torch.Generator().manual_seed(82)
    cache, fields = [], []
    for pad, width in enumerate(widths, start=1):
        # Slice on device to keep independent page, row and head strides.
        shape = (pages, block + pad, heads, (width + 16 * pad) * dtype.itemsize)
        raw = torch.randint(256, shape, generator=rng, dtype=torch.uint8)
        cache.append(raw.npu().view(dtype)[:, :block, :, :width])
        fields.append(raw[:, :block, :, : width * dtype.itemsize])

    # Four slots select single-row tiles on A3, exercising scalar slot addressing.
    capacity = pages * block
    slots = torch.tensor([capacity - 1, -1, 0, capacity], dtype=torch.int64)
    packed = sfa_on_demand.pack_kv(tuple(cache), slots.npu())
    source = torch.cat(fields, -1)
    zero = torch.zeros_like(source[0, 0])
    expected = torch.stack((source[-1, -1], zero, source[0, 0], zero))
    assert packed.is_contiguous() and packed.dtype == dtype
    torch.testing.assert_close(packed.view(torch.uint8).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "widths,dtype,heads,pad,extra",
    [
        ((512, 64), torch.bfloat16, 1, 0, 0),
        ((512, 64), torch.bfloat16, 2, 1, 17),
        ((656,), torch.float8_e4m3fn, 2, 1, 17),
    ],
)
def test_pack_into_buffer_and_scatter_permuted_tiles(widths, dtype, heads, pad, extra):
    init_device_properties_triton()
    rows, block = 16 * get_vectorcore_num() + 3, 128
    rng = torch.Generator().manual_seed(151)
    fields, cache = [], []
    for width in widths:
        size = width * dtype.itemsize
        raw = torch.randint(256, (2, block + pad, heads, size + 16 * pad), generator=rng, dtype=torch.uint8)
        fields.append(raw[:, :block, :, :size])
        cache.append(raw.npu()[:, :block, :, :size].view(dtype))
    source = torch.cat(fields, -1).flatten(0, 1)
    slots = torch.arange(rows, dtype=torch.int64) % len(source)
    # Keep both endpoints of a 16-row tile unchanged and permute the interior.
    # The next tile crosses a page boundary with possible storage padding.
    slots[17:31] = slots[17:31].flip(0)
    slots[32:48] = torch.arange(block - 8, block + 8)
    slots[49] = -1
    slots[-3:] = torch.tensor([-1, len(source), len(source) - 1])
    expected = source[slots.clamp(0, len(source) - 1)]
    expected[(slots < 0) | (slots >= len(source))] = 0
    out = torch.full((rows + extra, heads, source.shape[-1]), 173, dtype=torch.uint8, device="npu")
    packed = sfa_on_demand.pack_kv(tuple(cache), slots.npu(), out=out.view(dtype))
    assert packed.data_ptr() == out.data_ptr() and packed.dtype == dtype and packed.is_contiguous()
    torch.testing.assert_close(packed.view(torch.uint8).cpu(), expected, rtol=0, atol=0)
    if extra:
        assert (out[rows:].cpu() == 173).all()

    dest = torch.arange(rows, dtype=torch.int32)
    dest[17:31] = dest[17:31].flip(0)
    dest[55] = -1
    pages = (rows + block - 1) // block
    restored = sfa_on_demand.scatter_kv(packed, dest.npu(), pages, block, widths)
    actual = torch.cat([field.view(torch.uint8).cpu() for field in restored], -1).flatten(0, 1)
    valid = dest >= 0
    torch.testing.assert_close(actual[dest[valid]], expected[valid], rtol=0, atol=0)


@pytest.mark.parametrize("widths,dtype", [((656,), torch.int8), ((512, 64), torch.bfloat16)])
def test_pack_and_scatter_partial_tile_at_end_of_allocation(widths, dtype):
    init_device_properties_triton()
    cores = get_vectorcore_num()
    rng = torch.Generator().manual_seed(74)
    # Separate, tightly sized allocations expose any overread of the final field.
    raw = tuple(torch.randint(256, (2, 128, 1, w * dtype.itemsize), dtype=torch.uint8, generator=rng) for w in widths)
    cache = tuple(field.npu().view(dtype) for field in raw)
    source = torch.cat(raw, -1).flatten(0, 1)
    for rows in (1, 2 * cores + 1, 8 * cores + 1):
        slots = torch.arange(rows, dtype=torch.int64) % source.shape[0]
        slots[1::3] = -1
        slots[-1] = source.shape[0] - 1
        expected = source[slots.clamp_min(0)]
        expected[slots < 0] = 0
        packed = sfa_on_demand.pack_kv(cache, slots.npu())
        assert packed.is_contiguous() and packed.dtype == dtype
        torch.testing.assert_close(packed.view(torch.uint8).cpu(), expected, rtol=0, atol=0)
        # Use a tightly sized receive buffer. Put the last live row at the
        # very end of the last destination page with holes between writes.
        pages = (2 * rows + 127) // 128
        dest = pages * 128 - 1 - 2 * torch.arange(rows - 1, -1, -1, dtype=torch.int32)
        dest[slots < 0] = -1
        restored = sfa_on_demand.scatter_kv(expected.npu().view(dtype), dest.npu(), pages, 128, widths)
        valid = dest >= 0
        for field, reference in zip(restored, expected.split([w * dtype.itemsize for w in widths], -1)):
            assert field.is_contiguous() and field.dtype == dtype
            actual = field.view(torch.uint8).cpu().flatten(0, 1)
            torch.testing.assert_close(actual[dest[valid]], reference[valid], rtol=0, atol=0)


def test_bf16_on_demand_matches_full_page_sparse_attention():
    enable_custom_op()
    rng = torch.Generator().manual_seed(928)
    block, pages, k = 128, 17, 2048
    widths = (512, 64)
    query, rope = [torch.randn(4, 64, d, generator=rng, dtype=torch.bfloat16).npu() for d in widths]
    full = tuple(torch.randn(2 * pages, block, 1, d, generator=rng, dtype=torch.bfloat16).npu() for d in widths)
    # Two queries per request. The long request owns 16 pages per rank,
    # the short one owns the last page and has 128 then 129 visible tokens.
    ends = torch.tensor([2, 4], dtype=torch.int32).npu()
    lengths = torch.tensor([4096, 129], dtype=torch.int32).npu()
    table = torch.zeros(2, 32, dtype=torch.int32)
    cols = torch.arange(32)
    table[0] = cols % 2 * pages + cols // 2
    table[1, :2] = torch.tensor([16, 33])
    table = table.npu()
    topk = torch.full((4, 1, k), -1, dtype=torch.int32)
    topk[:2, 0, 1:] = torch.randperm(4093, generator=rng)[: k - 1].sort().values + 2
    topk[1, 0, -1] = 4095
    topk[2, 0, :128] = torch.arange(128)
    topk[3, 0, :129] = torch.arange(129)
    # Each rank needs one distinct token on owner zero. The two short
    # queries have their own physical page and share the same batch gather.
    topks = []
    for rank in range(2):
        topk[:2, 0, 0] = rank
        topks.append(topk.npu())

    def attend(cache, indices):
        output, _, _ = torch.ops._C_ascend.npu_sparse_flash_attention(
            query=query,
            key=cache[0],
            value=cache[0],
            sparse_indices=indices,
            scale_value=1 / 24,
            sparse_block_size=1,
            block_table=table,
            actual_seq_lengths_query=ends,
            actual_seq_lengths_kv=lengths,
            query_rope=rope,
            key_rope=cache[1],
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
        )
        return output.cpu().float()

    sends, plans = [], []
    for rank, indices in enumerate(topks):

        def union(mask, rank=rank):
            mask[0, 1 - rank] = 1

        plan = build_on_demand_kv_plan(
            indices,
            ends,
            lengths,
            torch.arange(pages, dtype=torch.int32, device="npu"),
            table,
            block_size=block,
            dcp_size=2,
            dcp_rank=rank,
            num_actual_tokens=4,
            reduce_mask=union,
            kernels=sfa_on_demand,
        )
        plans.append(plan)
        local = tuple(field.narrow(0, rank * pages, pages) for field in full)
        sends.append(pack_on_demand_kv(local, plan, kernels=sfa_on_demand))
    torch.testing.assert_close(plans[0].dest_slots.cpu(), plans[1].dest_slots.cpu())
    restored = scatter_on_demand_kv(
        torch.cat(sends), plans[0], block_size=block, split_sizes=widths, kernels=sfa_on_demand
    )
    for indices in topks:
        expected = attend(full, indices)
        actual = attend(restored, indices)
        torch.testing.assert_close(actual, expected, atol=2**-6, rtol=2**-6)
