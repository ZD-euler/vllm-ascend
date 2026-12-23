# SPDX-License-Identifier: Apache-2.0
"""Transport the batch-wide TopK union in the ordinary SFA DCP page layout."""

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

import torch

if __package__:
    from vllm_ascend.attention.context_parallel.dcp8_fused import load_for_worker, verified_op
else:
    # Loose files in standalone probes use the explicitly verified test build.
    # A registered torch.ops namespace by itself never enables a kernel.
    def verified_op(name: str) -> Callable | None:
        build = sys.modules.get("_vllm_ascend_dcp8_standalone")
        return build.verified_op(name) if build is not None else None

    def load_for_worker(device: torch.device) -> bool:
        from vllm_ascend.attention.context_parallel.dcp8_fused import load_for_worker as load

        return load(device)


# Bound idle storage per plan. A full 128K BF16 (512 + 64) gather on four
# ranks uses 36 MiB to send and 144 MiB to receive. Larger transfers still
# use exactly the same protocol, but release both buffers after scatter.
_MAX_REUSABLE_BYTES = 192 * 1024 * 1024
# At most 127 extra rows per sender, less than 0.8% at this size.
_MIN_ALIGNED_ROWS = 16384
_FIELD_WIDTHS = (512, 64)
_STRIDED_COPY_ROWS = 16384  # At most 16 MiB per temporary for a BF16 main field.
_MAX_ROPE_SCRATCH_BYTES = 32 << 20
_ACL_FORMAT_NCHW = 0
_ACL_FORMAT_ND = 2


def _current_stream(device: torch.device):
    return torch.npu.current_stream(device) if device.type == "npu" else None


def use_dcp8_fused(cache: tuple[torch.Tensor, ...], topk: torch.Tensor, dcp_size: int, block_size: int) -> bool:
    """Load the optional build only after the worker selects an eligible follower."""
    if (
        dcp_size != 8
        or block_size != 128
        or topk.device.type != "npu"
        or topk.dtype != torch.int32
        or not 1 <= topk.shape[-1] <= 4096
        or len(cache) != 2
        or cache[0].ndim != 4
        or not cache[0].shape[0]
        or any(
            x.device != topk.device
            or x.dtype != torch.bfloat16
            or x.shape != (cache[0].shape[0], block_size, 1, width)
            or x.stride(-1) != 1
            for x, width in zip(cache, _FIELD_WIDTHS, strict=True)
        )
    ):
        return False
    return load_for_worker(topk.device)


@dataclass(slots=True)
class _KVBuffers:
    send: torch.Tensor
    output: torch.Tensor
    split_sizes: tuple[int, ...]


@dataclass(slots=True)
class _FieldScatter:
    block_size: int
    store: Callable
    slots: torch.Tensor
    live: tuple[tuple[int, int, torch.Tensor], ...]
    rope_indices: torch.Tensor | None = None


@dataclass(slots=True)
class OnDemandKVPlan:
    """Addresses shared by followers of one indexer. Both vectors use -1 for padding."""

    local_slots: torch.Tensor
    dest_slots: torch.Tensor
    num_pages: int
    rows_per_rank: int
    owner_counts: tuple[int, ...] | None = None  # Live rows before equalization and HCCL alignment.
    dcp_rank: int | None = None
    _page_slots: dict[tuple[int, int], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _field_scatter: _FieldScatter | None = field(default=None, init=False, repr=False, compare=False)
    _buffers: _KVBuffers | None = field(default=None, init=False, repr=False, compare=False)
    _stream: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._stream = _current_stream(self.local_slots.device)

    @property
    def _owner_slots(self) -> torch.Tensor | None:
        return None if self._field_scatter is None else self._field_scatter.slots


def _query_bounds(
    num_rows: int,
    num_actual_tokens: int,
    cum_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Apply right-down causality while indices are still request-relative.
    if seq_lens.numel() == 1 and cum_query_lens.numel() == 1:
        # A single request needs neither a binary search nor an indexed load.
        # Both the request end and the actual token count bound the live rows.
        positions = torch.arange(1, num_rows + 1, dtype=torch.int32, device=seq_lens.device)
        visible = positions + (seq_lens - cum_query_lens)
        visible.masked_fill_(positions > cum_query_lens.clamp_max(num_actual_tokens), 0)
        return torch.zeros_like(positions), visible.to(torch.int32)
    # searchsorted also skips empty requests and bounds the padded token tail.
    rows = torch.arange(num_rows, dtype=torch.int32, device=seq_lens.device)
    requests = torch.searchsorted(cum_query_lens.contiguous(), rows, right=True, out_int32=True)
    live = (rows < num_actual_tokens) & (requests < seq_lens.numel())
    requests.clamp_(max=seq_lens.numel() - 1)
    visible = (seq_lens - cum_query_lens).index_select(0, requests) + rows + 1
    return requests, visible.masked_fill_(~live, 0).to(torch.int32)


@dataclass(slots=True)
class OnDemandQueryCache:
    """One step's immutable query layout, independent of every indexer's TopK."""

    cum_query_lens: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    num_actual_tokens: int = -1
    bounds: tuple[torch.Tensor, torch.Tensor] | None = None
    _stream: Any = field(default=None, init=False, repr=False, compare=False)

    def get(
        self,
        num_rows: int,
        num_actual_tokens: int,
        cum_query_lens: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The metadata builder creates a new DCPContext for every step. Compare
        # tensor identity here so replacing a metadata view also invalidates it.
        stream = _current_stream(seq_lens.device)
        if (
            self.bounds is None
            or self.bounds[0].numel() != num_rows
            or self.num_actual_tokens != num_actual_tokens
            or self.cum_query_lens is not cum_query_lens
            or self.seq_lens is not seq_lens
            or self._stream != stream
        ):
            self.bounds = _query_bounds(num_rows, num_actual_tokens, cum_query_lens, seq_lens)
            self.cum_query_lens = cum_query_lens
            self.seq_lens = seq_lens
            self.num_actual_tokens = num_actual_tokens
            self._stream = stream
        return self.bounds


def _mark_hits(
    topk: torch.Tensor,
    requests: torch.Tensor,
    visible: torch.Tensor,
    table: torch.Tensor,
    block_size: int,
    scratch: torch.Tensor,
) -> None:
    # Bound temporary storage even when the PyTorch fallback sees a long prefill.
    width = topk.shape[-1]
    rows_per_chunk = max(1, (1 << 20) // width)
    lanes = torch.arange(width, dtype=torch.int32, device=topk.device)
    table_flat = table.flatten()
    num_pages = (scratch.numel() - 1) // block_size
    for start in range(0, topk.shape[0], rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        logical = topk[rows].flatten(1)
        limit = visible[rows, None]
        # Arch35 can dereference any nonnegative index in the causal column
        # prefix. Arch22 also checks the second lane of an odd final pair,
        # but bounds its token by the visible length.
        paired = (lanes == limit) & ((limit & 1) != 0) & (logical < limit)
        valid = ((lanes < limit) | paired) & (logical >= 0) & (logical < table.shape[1] * block_size)
        columns = logical.masked_fill(~valid, 0) // block_size
        columns.add_(requests[rows, None] * table.shape[1])
        pages = table_flat.index_select(0, columns.flatten()).view_as(logical)
        valid &= (pages >= 0) & (pages < num_pages)
        slots = pages.mul_(block_size).add_(logical % block_size)
        # Repeated hits all write 1. Invalid lanes use a private scratch
        # element outside the reduced mask and cannot clobber slot zero.
        slots.masked_fill_(~valid, scratch.numel() - 1)
        scratch.scatter_(0, slots.flatten().long(), 1)


def _hits_to_slots(
    prefix: torch.Tensor, ids: torch.Tensor, block_size: int, rows_per_rank: int, dcp_rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # The first row reaching ordinal j is the j-th hit. A missing ordinal
    # returns local_rows, so padding needs no nonzero() or host read.
    owners, local_rows = prefix.shape
    ordinals = torch.arange(1, rows_per_rank + 1, dtype=torch.int32, device=prefix.device)
    rows = torch.searchsorted(prefix, ordinals.expand(owners, -1).contiguous())
    padding = rows == local_rows
    local = rows[dcp_rank].clamp_max(local_rows - 1)
    pages = ids.index_select(0, local // block_size)
    local_slots = pages.long().mul_(block_size).add_(local % block_size).masked_fill_(padding[dcp_rank], -1)
    offsets = torch.arange(owners, device=prefix.device) * local_rows
    dest_slots = rows.add_(offsets[:, None]).masked_fill_(padding, -1).flatten().int()
    return local_slots, dest_slots


def _gather_rows(max_hits: int, local_rows: int, *, device_type: str, dcp_size: int, block_size: int) -> int:
    """Choose one capacity from the reduced mask, even for an empty union."""
    # Large eight-rank HCCL gathers benefit from page-aligned sender lengths.
    # Round only the wire capacity. Hit counts and physical slots stay exact.
    if device_type == "npu" and dcp_size == 8 and block_size == 128 and max_hits >= _MIN_ALIGNED_ROWS:
        return min(local_rows, (max_hits + block_size - 1) // block_size * block_size)
    return max(1, max_hits)


def build_on_demand_kv_plan(
    topk_indices: torch.Tensor,
    cum_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_gather_block_ids: torch.Tensor,
    kv_gather_block_table: torch.Tensor,
    *,
    block_size: int,
    dcp_size: int,
    dcp_rank: int,
    num_actual_tokens: int,
    reduce_mask: Callable[[torch.Tensor], None],
    kernels: ModuleType | None = None,
    query_cache: OnDemandQueryCache | None = None,
) -> OnDemandKVPlan | None:
    """Union the whole batch and derive the sender and receiver row addresses.

    The ordinary compact table already encodes DCP ownership, interleaving
    and shared prefixes. Only this rank's sending rows need physical IDs.
    reduce_mask must perform in-place MAX on a binary int8 tensor across
    the DCP group. The marker and all inclusive counts use int32.
    """
    local_rows = kv_gather_block_ids.numel() * block_size
    if not local_rows or not seq_lens.numel() or not num_actual_tokens:
        return None
    get_bounds = _query_bounds if query_cache is None else query_cache.get
    requests, visible = get_bounds(topk_indices.shape[0], num_actual_tokens, cum_query_lens, seq_lens)
    device = topk_indices.device
    args = (topk_indices, requests, visible, kv_gather_block_table, block_size)
    # Both markers scatter invalid candidates into the final element.
    # Only the dictionary view participates in the collective and prefix.
    scratch = torch.zeros(dcp_size * local_rows + 1, dtype=torch.int32, device=device)
    mask = scratch[:-1].view(dcp_size, local_rows)
    if kernels is None:
        _mark_hits(*args, scratch)
    elif hasattr(kernels, "mark_hits_into_scratch"):
        kernels.mark_hits_into_scratch(*args, scratch)
    else:
        # Keep compatibility with kernel providers accepting only a 2D mask.
        kernels.mark_hits(*args, mask)
    # MAX on {0, 1} needs just one byte per slot on the wire.
    binary = mask.to(torch.int8)
    reduce_mask(binary)
    # Eager HCCL needs a common capacity. Read back once per shared plan.
    # The PyTorch searchsorted path needs an inclusive count at every row.
    if kernels is None:
        prefix = binary.cumsum(1, dtype=torch.int32)
    else:
        # A compatible compactor consumes the reduced bytes directly.
        # Older providers and unsupported layouts still use the page prefix.
        binary_prefix = getattr(kernels, "binary_tile_prefix", None)
        counts = binary_prefix(binary, kv_gather_block_ids, block_size) if binary_prefix is not None else None
        if counts is not None:
            mask, prefix = binary, counts
        else:
            mask.copy_(binary)
            if hasattr(kernels, "tile_prefix"):
                prefix = kernels.tile_prefix(mask, block_size)
            else:
                prefix = mask.cumsum(1, dtype=torch.int32)
    # All prefix layouts end with the actual per-owner counts. All ranks
    # need these even when only some can use the Triton wrappers.
    owner_counts = tuple(prefix[:, -1].contiguous().cpu().tolist())
    rows_per_rank = _gather_rows(
        max(owner_counts), local_rows, device_type=device.type, dcp_size=dcp_size, block_size=block_size
    )
    if kernels is None:
        local_slots, dest_slots = _hits_to_slots(prefix, kv_gather_block_ids, block_size, rows_per_rank, dcp_rank)
    else:
        local_slots, dest_slots = kernels.hits_to_slots(
            mask, prefix, kv_gather_block_ids, block_size, rows_per_rank, dcp_rank
        )
    return OnDemandKVPlan(
        local_slots, dest_slots, dcp_size * kv_gather_block_ids.numel(), rows_per_rank, owner_counts, dcp_rank
    )


def _storage_view(x: torch.Tensor) -> torch.Tensor:
    # Move FP8 rows as bytes so even NaN payloads survive indexing and padding.
    return x.view(torch.uint8) if x.is_floating_point() and x.element_size() == 1 else x


def pack_on_demand_kv(
    kv_cache: tuple[torch.Tensor, ...],
    plan: OnDemandKVPlan,
    *,
    kernels: ModuleType | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather this layer's selected main KV rows into one contiguous send buffer."""
    local_slots = plan.local_slots
    if kernels is not None:
        if out is not None:
            return kernels.pack_kv(kv_cache, local_slots, out=out)
        return kernels.pack_kv(kv_cache, local_slots)
    slots = local_slots.clamp_min(0)
    block_size = kv_cache[0].shape[1]
    pages, offsets = slots // block_size, slots % block_size
    # Flattening page-strided cache views can copy the entire cache.
    parts = [_storage_view(cache)[pages, offsets] for cache in kv_cache]
    if out is not None:
        packed = torch.cat(parts, dim=-1, out=_storage_view(out))
    else:
        packed = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    packed.masked_fill_((local_slots < 0)[:, None, None], 0)
    return packed.contiguous().view(kv_cache[0].dtype)


def scatter_on_demand_kv(
    gathered: torch.Tensor,
    plan: OnDemandKVPlan,
    *,
    block_size: int,
    split_sizes: tuple[int, ...],
    kernels: ModuleType | None = None,
) -> tuple[torch.Tensor, ...]:
    """Restore selected rows directly into contiguous SFA fields.

    Packed QSFA can preprocess entire pages, so its unselected rows are
    zeroed. Split fields initialize only rows addressed by the shared TopK.
    """
    if kernels is not None:
        return kernels.scatter_kv(gathered, plan.dest_slots, plan.num_pages, block_size, split_sizes)
    num_rows = plan.num_pages * block_size
    # Padding writes identical zeros to one extra row. A fixed-size index
    # avoids the host synchronization of boolean indexing on an NPU.
    dest = plan.dest_slots.long().masked_fill_(plan.dest_slots < 0, num_rows)
    result = []
    for part in _storage_view(gathered).split(split_sizes, dim=-1):
        output = part.new_empty((num_rows + 1, *part.shape[1:]))
        if len(split_sizes) == 1:
            output.zero_()
        output.index_copy_(0, dest, part)
        result.append(output[:num_rows].view(gathered.dtype).unflatten(0, (plan.num_pages, block_size)))
    return tuple(result)


def _use_field_major(kv_cache: tuple[torch.Tensor, ...], plan: OnDemandKVPlan) -> bool:
    # Wire format must agree across the group, independent of local strides,
    # kernel availability, hit counts and the contents of this rank's cache.
    return (
        plan.owner_counts is not None
        and len(plan.owner_counts) == 8
        and plan.dcp_rank is not None
        and kv_cache[0].device.type == "npu"
        and len(kv_cache) == 2
        and all(
            x.dtype == torch.bfloat16 and x.ndim == 4 and x.shape[2:] == (1, width)
            for x, width in zip(kv_cache, _FIELD_WIDTHS, strict=True)
        )
    )


def _wire_fields(wire: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Preserve the AllGather shape while storing both planes contiguously
    # inside each sender's slice. Each plane has its own zero-padded tail.
    rows = wire.shape[0]
    main, rope = _FIELD_WIDTHS
    flat = wire.view(-1)
    return flat[: rows * main].view(rows, main), flat[rows * main :].view(rows, rope)


def _pack_strided_field(
    src: torch.Tensor, dst: torch.Tensor, slots: torch.Tensor, cache: dict[tuple[int, int], torch.Tensor]
) -> None:
    pages, block, _, width = src.shape
    pitch, tail = divmod(src.stride(0), width)
    if pages and pitch >= block and not tail and src.stride(1) == width and src.stride(3) == 1:
        # Unit-stride rows separated only by whole-row page gaps. Keep the
        # original storage offset and stop at the very last logical element.
        rows = src.as_strided(((pages - 1) * pitch + block, width), (width, 1))
        key = (block, pitch)
        physical = cache.get(key)
        if physical is None:
            physical = torch.add(slots, slots // block, alpha=pitch - block)
            # At most two live-prefix index vectors, even if layers change layout.
            if len(cache) == len(_FIELD_WIDTHS):
                cache.pop(next(iter(cache)))
            cache[key] = physical
        torch.index_select(rows, 0, physical, out=dst)
        return
    # Non-integral page gaps and strided rows still use bounded temporaries.
    for start in range(0, slots.numel(), _STRIDED_COPY_ROWS):
        part = slots[start : start + _STRIDED_COPY_ROWS]
        dst[start : start + len(part)].copy_(src[part // block, part % block, 0])


def _can_fuse_pack(kv_cache: tuple[torch.Tensor, ...], slots: torch.Tensor, out: torch.Tensor) -> bool:
    # The field-major dispatch already checked BF16, one head and both
    # widths. A page may have a gap of any multiple of one 32-byte DMA unit.
    pages, block = kv_cache[0].shape[:2]
    get_format = getattr(sys.modules.get("torch_npu"), "get_npu_format", None)
    if (
        get_format is None
        or not pages
        or not 0 < block <= torch.iinfo(torch.int32).max
        or block & (block - 1)
        or slots.dtype != torch.int64
        or slots.ndim != 1
        or not 0 < slots.numel() <= torch.iinfo(torch.int32).max
        or slots.device != out.device
        or not slots.is_contiguous()
        or out.shape != (slots.numel(), 1, sum(_FIELD_WIDTHS))
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.data_ptr() % 32
        or not _nd_storage(slots, out)
    ):
        return False
    for src, width in zip(kv_cache, _FIELD_WIDTHS, strict=True):
        if (
            src.device != out.device
            or src.shape[:2] != (pages, block)
            or src.stride(3) != 1
            or src.stride(1) != width
            or src.stride(0) < block * width
            or src.stride(0) % 16
            or src.data_ptr() % 32
        ):
            return False
        fmt = get_format(src)
        if fmt != _ACL_FORMAT_ND and not (fmt == _ACL_FORMAT_NCHW and src.is_contiguous()):
            return False
    return True


def _pack_field_major(
    kv_cache: tuple[torch.Tensor, ...],
    plan: OnDemandKVPlan,
    out: torch.Tensor | None = None,
    *,
    use_fused: bool = False,
) -> torch.Tensor:
    assert plan.owner_counts is not None and plan.dcp_rank is not None
    count = plan.owner_counts[plan.dcp_rank]
    if out is None:
        out = kv_cache[0].new_empty((plan.rows_per_rank, 1, sum(_FIELD_WIDTHS)))
    fused = _fused_op("pack_", out.device) if use_fused else None
    if fused is not None and _can_fuse_pack(kv_cache, plan.local_slots, out):
        fused(*kv_cache, plan.local_slots, count, out)
        return out
    if not count:
        return out.zero_()
    slots = plan.local_slots[:count]
    page_slots = None
    for src, dst in zip(kv_cache, _wire_fields(out), strict=True):
        if src.is_contiguous():
            torch.index_select(src.view(-1, dst.shape[1]), 0, slots, out=dst[:count])
        else:
            if page_slots is None:
                page_slots = plan._page_slots if _current_stream(src.device) == plan._stream else {}
            _pack_strided_field(src, dst[:count], slots, page_slots)
        if count < plan.rows_per_rank:
            dst[count:].zero_()
    return out


def _index_copy(dst: torch.Tensor, indices: torch.Tensor, src: torch.Tensor) -> None:
    dst.index_copy_(0, indices, src)


def _field_store() -> Callable:
    # The worker loads the extension after selecting the device.
    scatter = getattr(torch.ops._C_ascend, "npu_scatter_nd_update_sk", None)
    return _index_copy if scatter is None else scatter


def _fused_op(name: str, device: torch.device) -> Callable | None:
    # Optional A3 extension registered by the worker. Never change the wire
    # format or collective sequence based on rank-local operator availability.
    if device.type != "npu":
        return None
    op = verified_op(name)
    if op is None:
        return None
    if torch.npu.get_device_name(device.index) not in ("Ascend910_9382", "Ascend910_9391"):
        return None
    return op


def _nd_storage(*tensors: torch.Tensor) -> bool:
    # Logical contiguity alone does not exclude internal blocked/NZ storage.
    get_format = getattr(sys.modules.get("torch_npu"), "get_npu_format", None)
    return get_format is not None and all(get_format(x) == _ACL_FORMAT_ND for x in tensors)


def _prepare_field_scatter(plan: OnDemandKVPlan, block_size: int, store: Callable) -> _FieldScatter:
    """Prepare owner-relative live prefixes without touching the receive buffer."""
    counts = plan.owner_counts
    assert counts is not None
    rows = plan.num_pages * block_size // len(counts)
    # A global BF16 plane can exceed 2**31 elements. Narrow each destination
    # to one owner and use int64 if even that plane exceeds the int32 range.
    wide = store is _index_copy or rows * max(_FIELD_WIDTHS) > torch.iinfo(torch.int32).max
    offsets = torch.arange(
        0, len(counts) * rows, rows, device=plan.dest_slots.device, dtype=torch.int64 if wide else torch.int32
    )
    dest = plan.dest_slots.view(len(counts), -1)
    slots = dest - offsets[:, None]
    indices = slots if store is _index_copy else slots.unsqueeze(-1)
    # Never submit negative padding to either store, even for an empty union.
    live = tuple((owner, count, indices[owner, :count]) for owner, count in enumerate(counts) if count)
    # A single SK store can address the entire RoPE plane when it fits
    # int32. Cache only the global indices, in the same order as the wire.
    rope_indices = None
    rope = _FIELD_WIDTHS[1]
    if (
        len(counts) == 8
        and len(live) > 1
        and not wide
        and dest.dtype == torch.int32
        and plan.num_pages * block_size * rope <= torch.iinfo(torch.int32).max
        and sum(counts) * rope * torch.bfloat16.itemsize <= _MAX_ROPE_SCRATCH_BYTES
    ):
        rope_indices = torch.cat([dest[owner, :count] for owner, count, _ in live]).view(-1, 1)
    return _FieldScatter(block_size, store, slots, live, rope_indices)


def _scatter_field_major(
    gathered: torch.Tensor, plan: OnDemandKVPlan, block_size: int, *, use_fused: bool = False
) -> tuple[torch.Tensor, ...]:
    """Restore live rows into fresh split PA fields, optionally combining RoPE stores."""
    fused = _fused_op("scatter_", gathered.device) if use_fused else None
    rows = plan.num_pages * block_size
    slots = plan.dest_slots
    fields = None
    if (
        fused is not None
        and 0 < 8 * plan.rows_per_rank <= rows <= torch.iinfo(torch.int32).max
        and gathered.shape == (8 * plan.rows_per_rank, 1, sum(_FIELD_WIDTHS))
        and gathered.dtype == torch.bfloat16
        and gathered.is_contiguous()
        and gathered.data_ptr() % 32 == 0
        and slots.device == gathered.device
        and slots.dtype == torch.int32
        and slots.shape == (gathered.shape[0],)
        and slots.is_contiguous()
        and _nd_storage(gathered, slots)
    ):
        # A direct 4D allocation can acquire an NCHW storage descriptor.
        fields = tuple(
            gathered.new_empty((rows, width)).view(plan.num_pages, block_size, 1, width) for width in _FIELD_WIDTHS
        )
        if _nd_storage(*fields) and all(x.data_ptr() % 32 == 0 for x in fields):
            # The kernel consumes global slots and ignores negative padding.
            # Never retry a failed launch against potentially written fields.
            fused(gathered, slots, *fields)
            return fields
    same_stream = _current_stream(gathered.device) == plan._stream
    schedule = plan._field_scatter if same_stream else None
    store = _field_store()
    if schedule is None or schedule.block_size != block_size or schedule.store is not store:
        schedule = _prepare_field_scatter(plan, block_size, store)
        if same_stream:
            plan._field_scatter = schedule
    if fields is None:
        fields = tuple(gathered.new_empty((plan.num_pages, block_size, 1, width)) for width in _FIELD_WIDTHS)
    if not schedule.live:
        return fields
    owners, capacity = schedule.slots.shape
    main, rope = _FIELD_WIDTHS
    # Split the wire just once. Each owner's two live slices remain contiguous.
    wire = gathered.view(owners, -1)
    src_main = wire[:, : capacity * main].view(owners, capacity, main)
    src_rope = wire[:, capacity * main :].view(owners, capacity, rope)
    dst_main = fields[0].view(owners, -1, main).unbind()
    dst_rope = fields[1].view(owners, -1, rope).unbind() if schedule.rope_indices is None else None
    for owner, count, indices in schedule.live:
        store(dst_main[owner], indices, src_main[owner, :count])
        if dst_rope is not None:
            store(dst_rope[owner], indices, src_rope[owner, :count])
    if schedule.rope_indices is not None:
        # This layer's values live only on the current scatter stream.
        values = torch.cat([src_rope[owner, :count] for owner, count, _ in schedule.live])
        store(fields[1].view(-1, rope), schedule.rope_indices, values)
    return fields


@dataclass(slots=True)
class OnDemandKVTransfer:
    """One follower owns its send and optional receive buffer until scatter."""

    send: torch.Tensor
    output: torch.Tensor | None
    _plan: OnDemandKVPlan | None
    _kernels: ModuleType | None
    _stream: Any
    field_major: bool = False
    _block_size: int = 0
    _use_fused: bool = False
    _pending_scatter: _FieldScatter | None = field(default=None, init=False, repr=False)

    def wait(self, work: torch.distributed.Work) -> None:
        """Join HCCL on the stream that will eventually recycle these buffers."""
        stream = _current_stream(self.send.device)
        if stream == self._stream:
            plan = self._plan
            try:
                # Only the first follower needs this work. Queue it before the
                # HCCL dependency, then publish only if scatter uses this stream.
                if (
                    self.field_major
                    and self._block_size
                    and plan is not None
                    and stream == plan._stream
                    and plan._field_scatter is None
                    and self._pending_scatter is None
                    # The actual receive tensor is available only at scatter.
                    # A layout fallback can still prepare SK indices there.
                    and (not self._use_fused or _fused_op("scatter_", self.send.device) is None)
                ):
                    self._pending_scatter = _prepare_field_scatter(plan, self._block_size, _field_store())
            finally:
                work.wait()
        else:
            # An early wait (e.g. weight prefetch) can precede scatter. Keep
            # the dependency on the launch stream even if the caller changed.
            with torch.npu.stream(self._stream):
                work.wait()
            stream.wait_stream(self._stream)

    def scatter(
        self, gathered: torch.Tensor, *, block_size: int, split_sizes: tuple[int, ...]
    ) -> tuple[torch.Tensor, ...]:
        """After work.wait(), enqueue scatter and return only idle transport storage."""
        plan, self._plan = self._plan, None
        if plan is None:
            raise RuntimeError("An SFA KV transfer can only be scattered once")
        stream = _current_stream(self.send.device)
        if stream != self._stream:
            stream.wait_stream(self._stream)
            gathered.record_stream(stream)
        if stream != plan._stream:
            plan.dest_slots.record_stream(stream)
        if self.field_major:
            assert split_sizes == _FIELD_WIDTHS
            if stream == self._stream == plan._stream and plan._field_scatter is None:
                plan._field_scatter = self._pending_scatter
            self._pending_scatter = None
            fields = _scatter_field_major(gathered, plan, block_size, use_fused=self._use_fused)
        else:
            fields = scatter_on_demand_kv(
                gathered, plan, block_size=block_size, split_sizes=split_sizes, kernels=self._kernels
            )
        # A failed collective or scatter never returns its buffers. Subsequent
        # writes on this stream are ordered after scatter's last read. Keep no
        # reference to the fields consumed by attention or to this transfer.
        if (
            stream == self._stream == plan._stream
            and self.send.device.type in ("cpu", "npu")
            and self.send.nbytes + gathered.nbytes <= _MAX_REUSABLE_BYTES
        ):
            plan._buffers = _KVBuffers(self.send, gathered, split_sizes)
        return fields


def prepare_on_demand_kv(
    kv_cache: tuple[torch.Tensor, ...],
    plan: OnDemandKVPlan,
    *,
    kernels: ModuleType | None = None,
    use_fused: bool = False,
) -> OnDemandKVTransfer:
    """Pack fresh KV and borrow at most one matched send/receive pair from this plan.

    Pass send and output to AllGather, then wait before calling scatter.
    Both tensors retain the cache dtype. Transport FP8 as byte views.
    Only opt into fused dispatch after use_dcp8_fused validates this worker
    and layout. Process-wide operator registration alone is insufficient.
    """
    main = kv_cache[0]
    stream = _current_stream(main.device)
    if stream != plan._stream:
        stream.wait_stream(plan._stream)
        plan.local_slots.record_stream(stream)
    buffers, plan._buffers = plan._buffers, None
    out = output = None
    if (
        buffers is not None
        and stream == plan._stream
        and buffers.send.device == main.device
        and buffers.send.dtype == main.dtype
        and buffers.send.shape[1] == main.shape[2]
        and buffers.split_sizes == tuple(x.shape[-1] for x in kv_cache)
    ):
        out, output = buffers.send, buffers.output
    del buffers
    field_major = _use_field_major(kv_cache, plan)
    if field_major:
        send = _pack_field_major(kv_cache, plan, out, use_fused=use_fused)
    else:
        send = pack_on_demand_kv(kv_cache, plan, kernels=kernels, out=out)
    return OnDemandKVTransfer(send, output, plan, kernels, stream, field_major, main.shape[1], use_fused)
