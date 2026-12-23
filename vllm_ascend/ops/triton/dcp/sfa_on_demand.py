# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mark the SFA DCP TopK union, pack owned rows and restore gathered rows."""

import sys
from functools import lru_cache, partial
from types import ModuleType

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    _resolve_triton_ascend_op,
    extract_slice,
    get_element,
    get_ub_size_bytes,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

if __package__:
    from vllm_ascend.attention.context_parallel.dcp8_fused import verified_op
else:
    # Loose files in standalone probes use the explicitly verified test build.
    # A registered torch.ops namespace by itself never enables a kernel.
    def verified_op(name: str):
        build = sys.modules.get("_vllm_ascend_dcp8_standalone")
        return build.verified_op(name) if build is not None else None


_sort = _resolve_triton_ascend_op("sort") if HAS_TRITON else None

# Bound each table preload and candidate tile on A2/A3 (192 KiB UB).
_MAX_TABLE_TILE = 8192
_MARK_TILE = 1024
_MAX_MARK_INDICES = 1 << 20  # Small batches use up to 12 MiB across three INT32 vectors.
_STRIPED_MARK_INDICES = 1 << 22  # Interleave distant candidates across a complete 4 Mi-element batch.
_MARK_STRIPES = 8
_MARK_WINDOW = 1 << 15
_MARK_GROUP = 128
_MAX_MARK_ADDITIONS = torch.iinfo(torch.int32).max - 1  # Reserve one for a pre-existing hit.
_SLOT_TILE = 512
_DCP8_SLOT_TILE = 2048  # Ascend C compacts up to 16 128-row pages per task.
_MIN_TILE = 32  # Keep short vectors aligned and avoid singleton tensors on A3.
_MAX_TOPK = 4096
_MAX_FIELD_WIDTH = 1024
_CACHE_DTYPES = (torch.float16, torch.bfloat16, torch.int8, torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2)


def _grid(tasks: int) -> tuple[int]:
    # Also initialize for standalone launches outside the model worker.
    init_device_properties_triton()
    return (min(tasks, get_vectorcore_num()),)


def _supported_topk(x: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and x.device.type == "npu"
        and x.dtype == torch.int32
        and (x.ndim == 2 or (x.ndim == 3 and x.shape[1] == 1))
        and 0 < x.shape[-1] <= _MAX_TOPK
        and x.stride(-1) == 1
    )


def _supported_cache(kv_cache: tuple[torch.Tensor, ...]) -> bool:
    if len(kv_cache) not in (1, 2):
        return False
    first = kv_cache[0]
    return (
        HAS_TRITON
        and first.device.type == "npu"
        and first.dtype in _CACHE_DTYPES
        and first.ndim == 4
        and min(first.shape) > 0
        and first.shape[1] & (first.shape[1] - 1) == 0
        and all(
            field.shape[:-1] == first.shape[:-1]
            and field.dtype == first.dtype
            and field.device == first.device
            and field.stride(-1) == 1
            and 0 < field.shape[-1] <= _MAX_FIELD_WIDTH
            for field in kv_cache
        )
    )


def can_use_triton(topk_indices: torch.Tensor, kv_cache: tuple[torch.Tensor, ...]) -> bool:
    """Check the indexer and main-cache layouts without reading device data."""
    return _supported_topk(topk_indices) and _supported_cache(kv_cache) and topk_indices.device == kv_cache[0].device


def _check_dictionary(dictionary: torch.Tensor, block_size: int) -> None:
    if (
        block_size <= 0
        or block_size & (block_size - 1)
        or dictionary.numel() % block_size
        or not 0 < dictionary.numel() <= torch.iinfo(torch.int32).max
    ):
        raise ValueError("SFA slot dictionary must contain whole power-of-two pages and fit in int32")


@triton.jit(do_not_specialize=["rows", "width", "row_stride", "table_stride", "table_cols", "num_pages"])
def _mark_hits_kernel(
    topk_ptr,
    request_ids_ptr,
    visible_lens_ptr,
    table_ptr,
    output_ptr,
    rows,
    width,
    row_stride,
    table_stride,
    table_cols,
    num_pages,
    PAGE_BITS: tl.constexpr,
    TILE: tl.constexpr,
    CHUNKS: tl.constexpr,
    TABLE_TILE: tl.constexpr,
):
    # Split wide TopK rows across cores even when there are few queries.
    for task in range(tl.program_id(0), rows * CHUNKS, tl.num_programs(0)):
        row = task // CHUNKS
        lane = tl.arange(0, TILE)
        col = (task - row * CHUNKS) * TILE + lane
        request = tl.load(request_ids_ptr + row).to(tl.int64)
        visible = tl.load(visible_lens_ptr + row)
        # Arch35 can dereference every nonnegative candidate in the causal
        # prefix. Arch22 also examines the partner of an odd final column,
        # with a per-token bound. Match the union of the two read sets.
        paired = (col == visible) & ((visible & 1) != 0)
        candidate = (col < width) & ((col < visible) | paired)
        logical = tl.load(topk_ptr + row.to(tl.int64) * row_stride + col, candidate, other=-1)
        page_col = logical >> PAGE_BITS
        valid = (logical >= 0) & (page_col < table_cols) & ((col < visible) | (logical < visible))
        table_row = table_ptr + request * table_stride
        lookup = tl.where(valid, page_col, 0)
        if TABLE_TILE:
            # As in dspark_swa_indices, gather in UB. Bitcast the payload
            # because Ascend's FP32 gather must preserve every page-ID bit.
            columns = tl.arange(0, TABLE_TILE)
            pages = tl.load(table_row + columns, columns < table_cols, other=0)
            page = tl.gather(pages.to(tl.float32, bitcast=True), lookup, 0).to(tl.int32, bitcast=True)
        else:
            # Rows wider than the UB budget still use the same bounded
            # index buffer. Keep speculative reads inside the table row.
            page = tl.load(table_row + lookup, valid, other=-1)
        valid = valid & (page >= 0) & (page < num_pages)
        slot = (page << PAGE_BITS) + (logical & ((1 << PAGE_BITS) - 1))
        # Write a complete tile, including a private sentinel for all
        # invisible, invalid and padded lanes. The sentinel also fits in INT32.
        tl.store(output_ptr + task * TILE + lane, tl.where(valid, slot, num_pages << PAGE_BITS))


def mark_hits(
    topk_indices: torch.Tensor,
    request_ids: torch.Tensor,
    visible_lens: torch.Tensor,
    kv_gather_block_table: torch.Tensor,
    block_size: int,
    mask: torch.Tensor,
) -> None:
    """Accumulate hits into a standalone mask without assuming spare storage."""
    if mask.ndim != 2 or mask.dtype != torch.int32 or mask.device != topk_indices.device or not mask.is_contiguous():
        raise ValueError("Expected a contiguous two-dimensional int32 mask on the TopK device")
    _check_dictionary(mask, block_size)
    scratch = mask.new_zeros((mask.numel() + 1,))
    scratch[:-1].copy_(mask.view(-1))
    mark_hits_into_scratch(topk_indices, request_ids, visible_lens, kv_gather_block_table, block_size, scratch)
    mask.view(-1).copy_(scratch[:-1])


def _planner_op(name: str, *tensors: torch.Tensor):
    op = verified_op(name)
    if op is None:
        return None
    if torch.npu.get_device_name(tensors[0].device.index) not in ("Ascend910_9382", "Ascend910_9391"):
        return None
    get_format = getattr(sys.modules.get("torch_npu"), "get_npu_format", None)
    if get_format is None or any(get_format(x) != 2 for x in tensors):
        return None
    return op


@lru_cache(maxsize=1)
def dcp8_bf16_provider() -> ModuleType:
    """Bind the two optional planner calls only for an eligible DCP8 BF16 follower.

    The ordinary wrappers lack cache dtype and DCP group information. Keep
    them on Triton even when the process has registered the optional library.
    """
    provider = ModuleType("dcp8_bf16")
    provider.can_use_triton = can_use_triton
    provider.mark_hits_into_scratch = partial(mark_hits_into_scratch, dcp8_bf16=True)
    # Only this provider pairs the INT8 prefix with an INT8-capable
    # hits_to_slots, even after the process has loaded the optional plugin.
    provider.binary_tile_prefix = _binary_tile_prefix
    provider.tile_prefix = tile_prefix
    provider.hits_to_slots = partial(hits_to_slots, dcp8_bf16=True)
    provider.pack_kv = pack_kv
    provider.scatter_kv = scatter_kv
    return provider


def mark_hits_into_scratch(
    topk_indices: torch.Tensor,
    request_ids: torch.Tensor,
    visible_lens: torch.Tensor,
    kv_gather_block_table: torch.Tensor,
    block_size: int,
    scratch: torch.Tensor,
    *,
    dcp8_bf16: bool = False,
) -> None:
    """Accumulate hits into a binary INT32 mask including one final binary sentinel."""
    table = kv_gather_block_table
    if not _supported_topk(topk_indices) or table.ndim != 2 or not table.numel() or scratch.ndim != 1:
        raise ValueError("Expected SFA int32 TopK rows, a two-dimensional table and a flat mask with a sentinel")
    rows, width = topk_indices.shape[0], topk_indices.shape[-1]
    if request_ids.shape != (rows,) or visible_lens.shape != (rows,):
        raise ValueError("Expected one request ID and visible length per TopK row")
    if any(
        x.device != topk_indices.device or x.dtype != torch.int32 or not x.is_contiguous()
        for x in (request_ids, visible_lens, scratch)
    ) or (table.device != topk_indices.device or table.dtype != torch.int32 or table.stride(1) != 1):
        raise ValueError("Expected contiguous int32 SFA metadata on the TopK device and unit-stride table columns")
    _check_dictionary(scratch[:-1], block_size)
    if not rows:
        return

    if (
        dcp8_bf16
        and block_size == 128
        and (scratch.numel() - 1) % (8 * block_size) == 0
        and table.shape[1] <= 6144
        and max(rows, table.shape[0]) <= 0x7FFFFFFF
        and width <= topk_indices.stride(0) <= 0x3FFFFFFF
        and scratch.data_ptr() % 32 == 0
    ):
        args = (topk_indices, request_ids, visible_lens, table, scratch)
        fused = _planner_op("mark_", *args)
        if fused is not None:
            fused(*args)
            return

    tile = min(_MARK_TILE, max(_MIN_TILE, triton.next_power_of_2(width)))
    chunks = triton.cdiv(width, tile)
    table_cols = table.shape[1]
    table_tile = max(_MIN_TILE, triton.next_power_of_2(table_cols)) if table_cols <= _MAX_TABLE_TILE else 0
    padded_width = chunks * tile
    if rows * padded_width >= _STRIPED_MARK_INDICES:
        # The kernel emits whole rows. At padded width 3072 the last row
        # adds 2048 entries to indices and ones (48 MiB + 16 KiB total).
        batch_rows = triton.cdiv(_STRIPED_MARK_INDICES, padded_width)
    else:
        batch_rows = min(rows, _MAX_MARK_INDICES // padded_width)
    indices = scratch.new_empty((batch_rows, padded_width))
    ones = scratch.new_ones((indices.numel(),))
    additions = 0

    for start in range(0, rows, batch_rows):
        count = min(batch_rows, rows - start)
        output = indices[:count]
        _mark_hits_kernel[_grid(count * chunks)](
            topk_indices[start:],
            request_ids[start:],
            visible_lens[start:],
            table,
            output,
            count,
            width,
            topk_indices.stride(0),
            table.stride(0),
            table_cols,
            (scratch.numel() - 1) // block_size,
            block_size.bit_length() - 1,
            tile,
            chunks,
            table_tile,
        )
        # All candidates can point to the same slot, including the sentinel.
        # Bound its worst-case count using host shapes alone, then restore
        # binary membership once at the end for ordinary batches.
        if additions + output.numel() > _MAX_MARK_ADDITIONS:
            scratch.clamp_max_(1)
            additions = 0
        # Slots already encode request ownership. Interleave distant runs
        # across the full batch to spread atomic writes to hot slots. Short
        # batches transpose local windows and any partial window stays in order.
        flat = output.view(-1)
        stop = flat.numel() - flat.numel() % _MARK_WINDOW
        if stop:
            groups = _MARK_WINDOW // _MARK_GROUP
            if stop == _STRIPED_MARK_INDICES:
                runs = flat[:stop].view(_MARK_STRIPES, -1, groups // _MARK_STRIPES, _MARK_GROUP)
                ordered = runs.permute(1, 3, 0, 2)
            else:
                ordered = flat[:stop].view(-1, groups, _MARK_GROUP).transpose(1, 2)
            index = ordered.contiguous().view(-1)
            scratch.index_add_(0, index, ones[:stop])
            del index
        if stop < flat.numel():
            scratch.index_add_(0, flat[stop:], ones[stop : flat.numel()])
        additions += output.numel()
    scratch.clamp_max_(1)


def tile_prefix(mask: torch.Tensor, block_size: int) -> torch.Tensor:
    """Return each owner's inclusive INT32 counts at slot-tile boundaries."""
    _check_dictionary(mask, block_size)
    if mask.ndim != 2 or mask.dtype != torch.int32 or not mask.is_contiguous() or mask.shape[1] % block_size:
        raise ValueError("Expected a contiguous two-dimensional int32 mask with whole pages per owner")
    tile_rows = min(block_size, _SLOT_TILE)
    counts = mask if tile_rows == 1 else mask.view(mask.shape[0], -1, tile_rows).sum(-1, dtype=torch.int32)
    return counts.cumsum(1, dtype=torch.int32)


@lru_cache(maxsize=1)
def _supports_binary_tiles(op) -> bool:
    # Workers retain a verified OpOverload. The loose-file probes wrap its
    # packet. Old six-argument plugins have the same manifest and op name.
    schema = getattr(getattr(op, "default", op), "_schema", None)
    arguments = schema.arguments if schema is not None else ()
    return len(arguments) == 7 and arguments[-1].name == "tile_rows"


@triton.jit(do_not_specialize=["tasks", "tiles_per_owner", "rows"])
def _binary_tile_counts_kernel(mask_ptr, counts_ptr, tasks, tiles_per_owner, rows, TILE: tl.constexpr):
    lane = tl.arange(0, TILE)
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        owner = task // tiles_per_owner
        start = (task - owner * tiles_per_owner) * TILE
        # A short last tile never reads the next owner's first page.
        values = tl.load(mask_ptr + owner * rows + start + lane, start + lane < rows, other=0)
        tl.store(counts_ptr + task, tl.sum(values.to(tl.int32), axis=0))


def _binary_tile_prefix(mask: torch.Tensor, ids: torch.Tensor, block_size: int) -> torch.Tensor | None:
    """Reduce an eligible INT8 MAX result directly into inclusive INT32 tile counts."""
    if (
        not HAS_TRITON
        or block_size != 128
        or mask.device.type != "npu"
        or mask.dtype != torch.int8
        or mask.ndim != 2
        or mask.shape[0] != 8
        or mask.shape[1] != ids.numel() * block_size
        or ids.device != mask.device
        or ids.ndim != 1
        or ids.dtype not in (torch.int32, torch.int64)
        or not mask.is_contiguous()
        or not ids.is_contiguous()
        or not _supports_binary_tiles(_planner_op("slots_", mask, ids))
    ):
        return None
    _check_dictionary(mask, block_size)
    owners, rows = mask.shape
    tiles = triton.cdiv(rows, _DCP8_SLOT_TILE)
    counts = mask.new_empty((owners, tiles), dtype=torch.int32)
    tasks = owners * tiles
    _binary_tile_counts_kernel[_grid(tasks)](mask, counts, tasks, tiles, rows, _DCP8_SLOT_TILE)
    return counts.cumsum(1, dtype=torch.int32)


@triton.jit(do_not_specialize=["tasks", "tiles_per_owner", "local_rows", "rows_per_rank", "dcp_rank"])
def _hits_to_slots_kernel(
    mask_ptr,
    prefix_ptr,
    ids_ptr,
    local_ptr,
    dest_ptr,
    tasks,
    tiles_per_owner,
    local_rows,
    rows_per_rank,
    dcp_rank,
    PAGE_BITS: tl.constexpr,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    TILE_PREFIX: tl.constexpr = False,
):
    lane = tl.arange(0, TILE)
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        owner = task // tiles_per_owner
        row = (task - owner * tiles_per_owner) * ROWS
        compact = owner * local_rows + row
        # Inclusive counts delimit this tile's disjoint output interval.
        # Restart at zero for each owner, including after a nonempty one.
        if TILE_PREFIX:
            previous = tl.load(prefix_ptr + tl.maximum(task - 1, 0))
            end = tl.load(prefix_ptr + task)
        else:
            previous = tl.load(prefix_ptr + tl.maximum(compact - 1, 0))
            end = tl.load(prefix_ptr + compact + ROWS - 1)
        begin = tl.where(row == 0, 0, previous)
        if end > begin:
            positions = lane
            if end - begin < ROWS:
                # Only small lane numbers enter the FP32 sort. Page IDs
                # and compact addresses retain their full integer range.
                hit = tl.load(mask_ptr + compact + lane, lane < ROWS, other=0)
                keys = tl.where(hit != 0, lane, TILE).to(tl.float32)
                positions = _sort(keys, descending=False).to(tl.int32)
            count = tl.minimum(end, rows_per_rank) - begin
            # Mask the exact tail. Rounding a partial DMA up to 32 bytes
            # would overwrite the next tile's hits or the owner's padding.
            tl.store(dest_ptr + owner * rows_per_rank + begin + lane, compact + positions, lane < count)
            if owner == dcp_rank:
                page = tl.load(ids_ptr + (row >> PAGE_BITS)).to(tl.int64)
                page_offset = row & ((1 << PAGE_BITS) - 1)
                physical = (page << PAGE_BITS) + (page_offset + positions)
                tl.store(local_ptr + begin + lane, physical, lane < count)


def hits_to_slots(
    mask: torch.Tensor,
    prefix: torch.Tensor,
    ids: torch.Tensor,
    block_size: int,
    rows_per_rank: int,
    dcp_rank: int,
    *,
    dcp8_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build send slots and destinations from an inclusive per-row or per-tile prefix."""
    _check_dictionary(mask, block_size)
    if (
        not HAS_TRITON
        or mask.device.type != "npu"
        or prefix.dtype != torch.int32
        or ids.dtype not in (torch.int32, torch.int64)
        or mask.ndim != 2
        or ids.ndim != 1
        or mask.shape[1] != ids.numel() * block_size
        or not 1 <= rows_per_rank <= mask.shape[1]
        or not 0 <= dcp_rank < mask.shape[0]
        or any(x.device != mask.device or not x.is_contiguous() for x in (mask, prefix, ids))
    ):
        raise ValueError("Invalid SFA hit mask, inclusive prefix, page dictionary, rank or send capacity")
    owners, local_rows = mask.shape
    tile_rows = min(block_size, _SLOT_TILE)
    eligible = dcp8_bf16 and owners == 8 and block_size == 128
    binary = mask.dtype == torch.int8
    if binary:
        if not eligible or prefix.shape != (owners, triton.cdiv(local_rows, _DCP8_SLOT_TILE)):
            raise ValueError("Expected DCP8 binary mask with inclusive 2048-row tile counts")
    elif mask.dtype != torch.int32 or prefix.shape not in (mask.shape, (owners, local_rows // tile_rows)):
        raise ValueError("Expected INT32 mask with inclusive row or page counts")
    local = torch.full((rows_per_rank,), -1, device=mask.device, dtype=torch.int64)
    dest = torch.full((owners * rows_per_rank,), -1, device=mask.device, dtype=torch.int32)
    if eligible and (binary or prefix.shape[1] == local_rows // 128):
        fused = _planner_op("slots_", mask, prefix, ids, local, dest)
        if binary and fused is not None and _supports_binary_tiles(fused):
            fused(mask, prefix, ids, dcp_rank, local, dest, _DCP8_SLOT_TILE)
            return local, dest
        if not binary and fused is not None:
            fused(mask, prefix, ids, dcp_rank, local, dest)
            return local, dest
    if binary:
        # A non-ND output can disqualify this call after prefix generation.
        # Triton needs page boundaries and never crosses a physical page.
        mask = mask.int()
        prefix = tile_prefix(mask, block_size)
    tiles_per_owner = local_rows // tile_rows
    tasks = owners * tiles_per_owner
    _hits_to_slots_kernel[_grid(tasks)](
        mask,
        prefix,
        ids,
        local,
        dest,
        tasks,
        tiles_per_owner,
        local_rows,
        rows_per_rank,
        dcp_rank,
        block_size.bit_length() - 1,
        tile_rows,
        max(_MIN_TILE, tile_rows),
        prefix.shape[1] != local_rows,
    )
    return local, dest


@triton.jit
def _field_offset(slot, page_stride, row_stride, PAGE_BITS: tl.constexpr, PACK: tl.constexpr):
    if PACK:
        return (slot >> PAGE_BITS) * page_stride + (slot & ((1 << PAGE_BITS) - 1)) * row_stride
    else:
        # Scatter writes ordinary contiguous pages, including across page boundaries.
        return slot.to(tl.int64) * row_stride


@triton.jit
def _copy_field(
    field_ptr,
    packed_ptr,
    slots,
    first,
    consecutive,
    capacity,
    page_stride,
    row_stride,
    PACKED_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE_BITS: tl.constexpr,
    TILE: tl.constexpr,
    PACK: tl.constexpr,
):
    col = tl.arange(0, WIDTH)
    lane = tl.arange(0, TILE)[:, None]
    packed = packed_ptr + lane * PACKED_STRIDE + col[None, :]
    if consecutive:
        base = _field_offset(first, page_stride, row_stride, PAGE_BITS, PACK)
        field = field_ptr + base + lane.to(tl.int64) * row_stride + col[None, :]
        if PACK:
            tl.store(packed, tl.load(field))
        else:
            tl.store(field, tl.load(packed))
    else:
        # Stage the contiguous side in UB. On the indirect side each load
        # or store still moves a whole row at one scalar address.
        if PACK:
            data = tl.zeros((TILE, WIDTH), field_ptr.dtype.element_ty)
        else:
            data = tl.load(packed)
        for i in range(0, TILE):
            slot = get_element(slots, (i,))
            if (slot >= 0) & (slot < capacity):
                offset = _field_offset(slot, page_stride, row_stride, PAGE_BITS, PACK)
                if PACK:
                    values = tl.load(field_ptr + offset + col)
                    data = insert_slice(data, values[None, :], (i, 0), (1, WIDTH), (1, 1))
                else:
                    values = extract_slice(data, (i, 0), (1, WIDTH), (1, 1))
                    tl.store(field_ptr + offset + col, tl.reshape(values, (WIDTH,)))
        if PACK:
            tl.store(packed, data)


@triton.jit
def _copy_row(field_ptr, packed_ptr, valid, WIDTH: tl.constexpr, PACK: tl.constexpr):
    col = tl.arange(0, triton.next_power_of_2(WIDTH))
    # Keep speculative loads inside the final packed 656-byte row.
    src_col = col if triton.next_power_of_2(WIDTH) == WIDTH else tl.minimum(col, WIDTH - 1)
    if PACK:
        values = tl.load(field_ptr + src_col, valid & (col < WIDTH), other=0)
        tl.store(packed_ptr + col, values, col < WIDTH)
    else:
        if valid:
            tl.store(field_ptr + col, tl.load(packed_ptr + src_col), col < WIDTH)


@triton.jit(do_not_specialize=["rows", "capacity"])
def _copy_kv_kernel(
    main_ptr,
    rope_ptr,
    slots_ptr,
    packed_ptr,
    rows,
    capacity,
    main_page_stride,
    main_row_stride,
    main_head_stride,
    rope_page_stride,
    rope_row_stride,
    rope_head_stride,
    HEADS: tl.constexpr,
    MAIN_WIDTH: tl.constexpr,
    ROPE_WIDTH: tl.constexpr,
    PAGE_BITS: tl.constexpr,
    TILE: tl.constexpr,
    PACK: tl.constexpr,
):
    WIDTH: tl.constexpr = MAIN_WIDTH + ROPE_WIDTH
    tail = 0
    if TILE > 1:
        tiles = rows // TILE
        tail = tiles * TILE
        lane = tl.arange(0, TILE)
        for task in range(tl.program_id(0), tiles * HEADS, tl.num_programs(0)):
            head = (task % HEADS).to(tl.int64)
            row = (task // HEADS) * TILE
            slots = tl.load(slots_ptr + row + lane)
            first = get_element(slots, (0,))
            # Endpoints alone cannot detect holes or permutations. Page
            # strides in strided PA_BSND views may include extra padding.
            consecutive = (first >= 0) & (first <= capacity - TILE)
            first = tl.where(consecutive, first, 0)
            consecutive = consecutive & (tl.sum((slots == first + lane).to(tl.int32), 0) == TILE)
            if PACK:
                consecutive = consecutive & ((first & ((1 << PAGE_BITS) - 1)) <= (1 << PAGE_BITS) - TILE)
            packed = packed_ptr + (row.to(tl.int64) * HEADS + head) * WIDTH
            _copy_field(
                main_ptr + head * main_head_stride,
                packed,
                slots,
                first,
                consecutive,
                capacity,
                main_page_stride,
                main_row_stride,
                HEADS * WIDTH,
                MAIN_WIDTH,
                PAGE_BITS,
                TILE,
                PACK,
            )
            if ROPE_WIDTH:
                _copy_field(
                    rope_ptr + head * rope_head_stride,
                    packed + MAIN_WIDTH,
                    slots,
                    first,
                    consecutive,
                    capacity,
                    rope_page_stride,
                    rope_row_stride,
                    HEADS * WIDTH,
                    ROPE_WIDTH,
                    PAGE_BITS,
                    TILE,
                    PACK,
                )

    # A3 can fault on partial 2D copies and singleton tensor bitmasks.
    # A scalar slot per tail row also allows an exactly sized HCCL buffer.
    for task in range(tl.program_id(0), (rows - tail) * HEADS, tl.num_programs(0)):
        head = (task % HEADS).to(tl.int64)
        slot = tl.load(slots_ptr + tail + task // HEADS)
        valid = (slot >= 0) & (slot < capacity)
        slot = tl.where(valid, slot, 0)
        packed = packed_ptr + (tail * HEADS + task.to(tl.int64)) * WIDTH
        main = _field_offset(slot, main_page_stride, main_row_stride, PAGE_BITS, PACK) + head * main_head_stride
        _copy_row(main_ptr + main, packed, valid, MAIN_WIDTH, PACK)
        if ROPE_WIDTH:
            rope = _field_offset(slot, rope_page_stride, rope_row_stride, PAGE_BITS, PACK) + head * rope_head_stride
            _copy_row(rope_ptr + rope, packed + MAIN_WIDTH, valid, ROPE_WIDTH, PACK)


def _copy_kv(fields: tuple[torch.Tensor, ...], slots: torch.Tensor, packed: torch.Tensor, *, pack: bool) -> None:
    rows, heads, width = packed.shape
    if not rows:
        return
    main = fields[0]
    rope = fields[1] if len(fields) == 2 else None
    init_device_properties_triton()
    cores = get_vectorcore_num()
    # Reserve space for buffering, slice temporaries and compiler scratch.
    # A 16-row 512+64 BF16 payload uses 18 KiB of the 192 KiB A3 UB.
    tile = 1
    if all(field.shape[-1] & (field.shape[-1] - 1) == 0 for field in fields):
        max_rows = min(rows * heads // cores, get_ub_size_bytes() // (8 * width * 2))
        tile = 16 if max_rows >= 16 else 8 if max_rows >= 8 else 1
    # Integer views retain all bit patterns, including FP8 NaN payloads.
    storage = torch.uint8 if main.element_size() == 1 else torch.int16
    _copy_kv_kernel[(min(rows * heads, cores),)](
        main.view(storage),
        None if rope is None else rope.view(storage),
        slots,
        packed.view(storage),
        rows,
        main.shape[0] * main.shape[1],
        *main.stride()[:3],
        *((0, 0, 0) if rope is None else rope.stride()[:3]),
        heads,
        main.shape[-1],
        width - main.shape[-1],
        main.shape[1].bit_length() - 1 if pack else 0,
        tile,
        pack,
    )


def pack_kv(
    kv_cache: tuple[torch.Tensor, ...], local_slots: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Gather selected KV rows and zero padding, optionally writing into out[:rows].

    A supplied buffer must be contiguous, have the same dtype and device as
    the cache, fit [rows, heads, sum(widths)] and be disjoint from the inputs.
    Any extra rows are left untouched.
    """
    if (
        not _supported_cache(kv_cache)
        or local_slots.device != kv_cache[0].device
        or local_slots.dtype != torch.int64
        or local_slots.ndim != 1
        or not local_slots.is_contiguous()
    ):
        raise ValueError("Expected strided PA_BSND SFA fields and contiguous int64 physical slots")
    main = kv_cache[0]
    rows = local_slots.numel()
    shape = (main.shape[2], sum(field.shape[-1] for field in kv_cache))
    if out is None:
        out = main.new_empty((rows, *shape))
    elif (
        out.device != main.device
        or out.dtype != main.dtype
        or not out.is_contiguous()
        or out.ndim != 3
        or out.shape[0] < rows
        or out.shape[1:] != shape
    ):
        raise ValueError("Expected a compatible contiguous SFA send buffer with sufficient row capacity")
    elif out.shape[0] > rows:
        out = out[:rows]
    _copy_kv(kv_cache, local_slots, out, pack=True)
    return out


def scatter_kv(
    gathered: torch.Tensor,
    dest_slots: torch.Tensor,
    num_pages: int,
    block_size: int,
    split_sizes: tuple[int, ...],
) -> tuple[torch.Tensor, ...]:
    """Split and scatter rank-major rows into ordinary contiguous PA_BSND fields.

    Packed fields zero unselected rows. Split fields initialize only hits.
    Each destination occurs once, even when requests share a prefix page.
    """
    if (
        not HAS_TRITON
        or gathered.device.type != "npu"
        or gathered.dtype not in _CACHE_DTYPES
        or gathered.ndim != 3
        or gathered.shape[1] <= 0
        or not gathered.is_contiguous()
        or dest_slots.device != gathered.device
        or dest_slots.dtype != torch.int32
        or dest_slots.shape != (gathered.shape[0],)
        or not dest_slots.is_contiguous()
        or num_pages <= 0
        or block_size <= 0
        or num_pages * block_size > torch.iinfo(torch.int32).max
        or len(split_sizes) not in (1, 2)
        or any(not 0 < width <= _MAX_FIELD_WIDTH for width in split_sizes)
        or sum(split_sizes) != gathered.shape[-1]
    ):
        raise ValueError("Invalid SFA gathered rows, destinations or output page layout")
    heads = gathered.shape[1]
    fields = tuple(gathered.new_empty((num_pages, block_size, heads, width)) for width in split_sizes)
    if len(fields) == 1:
        # A3 QSFA may dequantize all physical rows before sparse indexing.
        # Use a byte view so clearing packed FP8 needs no floating-point op.
        fields[0].view(torch.uint8).zero_()
    _copy_kv(fields, dest_slots, gathered, pack=False)
    return fields
