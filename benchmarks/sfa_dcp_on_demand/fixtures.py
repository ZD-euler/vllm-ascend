# SPDX-License-Identifier: Apache-2.0
"""Deterministic synthetic DCP8 TopK fixtures and optional capture replay."""
from __future__ import annotations

import hashlib
import json
import os
import string
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BATCH, QUERY, WIDTH, PAGE, OWNERS = 8, 4096, 2048, 128, 8
SEED = 8980101
REAL = "nativehf01"
REAL_MAX_MODEL_LEN = 266241

_TAG_CHARS = frozenset(string.ascii_letters + string.digits + "._-")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _resolve_capture_dir(capture_dir: Path | None) -> Path:
    if capture_dir is not None:
        return Path(capture_dir)
    env_dir = os.environ.get("DCP8_CAPTURE_DIR")
    require(bool(env_dir), "Set DCP8_CAPTURE_DIR or pass capture_dir to load real TopK capture")
    return Path(env_dir)


def _is_valid_capture_tag(tag: object) -> bool:
    return (
        isinstance(tag, str)
        and tag.startswith("native")
        and len(tag) <= 80
        and all(ch in _TAG_CHARS for ch in tag[6:])
    )


def capture(directory: Path, tag: str, h: int, *, expected_sha256: str | None = None):
    require(_is_valid_capture_tag(tag), "Unexpected capture name")
    # The worker writes the capture before run_arm validates the replay.
    # Only the matching per-wave receipt can establish that it passed.
    trial = "formal-09"
    sample = directory.parent / "runs" / tag / f"h{h}" / "A/samples" / f"{trial}.json"
    require(sample.is_file() and sample.resolve(strict=True) == sample, "Missing or redirected model sample")
    receipt = json.loads(sample.read_text())
    identity = dict(H=h, Q=QUERY, run_id=tag, trial=trial, arm="A")
    require(
        receipt.get("status") == "passed" and all(receipt.get(k) == v for k, v in identity.items()),
        "TopK capture has no matching passed model sample",
    )
    path = directory / tag / f"h{h}"
    meta, raw = path / "metadata.json", path / "topk.i32"
    size = BATCH * QUERY * WIDTH * 4
    for f in (meta, raw):
        require(f.resolve(strict=True) == f and f.is_file(), "Missing or redirected capture")
    require(raw.stat().st_size == size and meta.stat().st_size <= 8192, "Bad capture size")
    info = json.loads(meta.read_text())
    expected = dict(
        **identity,
        rank=0,
        batch=BATCH,
        owner_layer=10,
        follower_layer=13,
        source="IndexCache.topk_indices_buffer[:32768]",
        shape=[BATCH * QUERY, WIDTH],
        dtype="<i4",
        order="C",
        nbytes=size,
    )
    require(all(info.get(k) == v for k, v in expected.items()), "Wrong TopK fixture identity or layout")
    data = np.fromfile(raw, dtype="<i4")
    actual_sha = digest(data)
    require(data.nbytes == size and actual_sha == info.get("sha256"), "TopK fixture digest mismatch")
    sha_guard = expected_sha256 if expected_sha256 is not None else os.environ.get("DCP8_CAPTURE_SHA256")
    if sha_guard:
        require(actual_sha == sha_guard, "TopK fixture digest mismatch against DCP8_CAPTURE_SHA256")
    return data.reshape(BATCH * QUERY, WIDTH)


def table_width(span):
    stripe = OWNERS * PAGE
    return (span + stripe - 1) // stripe * OWNERS


def specs(real=False, selected=()):
    """Include the original matrix unchanged and extend its history and query coverage."""
    k = 1024
    shapes = [
        ("short_uniform", [512 * k], [256], "uniform", 0),
        ("short_hot", [512 * k], [256], "hot", 0),
        ("long_query", [32 * k] * 2, [8 * k] * 2, "uniform", 0),
        ("long_query_328", [32 * k] * 2, [8 * k] * 2, "uniform", 0),
        ("long_query_4104", [32 * k] * 2, [8 * k] * 2, "uniform", 0),
        ("mixed_short", [32 * k + 3, 40 * k + 61, 56 * k + 127], [256, 511, 1025], "uniform", 2),
        ("short_bs4", [512 * k] * 4, [256] * 4, "uniform", 0),
        (
            "mixed_wide",
            [32 * k + 5, 64 * k - 31, 128 * k + 47, 256 * k + 3, 512 * k - 17],
            [256, 513, 128, 769, 384],
            "uniform",
            16,
        ),
        ("mixed_hot", [32 * k + i * 137 for i in range(6)], [63, 128, 257, 514, 768, 1023], "hot", 4),
        ("shared_bs7", [256 * k] * 7, [512] * 7, "uniform", 4),
        ("short_bs8", [512 * k] * 8, [256] * 8, "uniform", 0),
        ("random35", [512 * k] * 8, [4096] * 8, "random35", 0),
        ("shared_tails", [32 * k + 5, 64 * k - 13], [31, 79], "hot", 12),
        ("empty", [32 * k], [37], "empty", 0),
        ("padded", [64 * k - 1, 128 * k + 11], [61, 129], "padded", 3),
    ]
    for history in (32, 64, 128, 256, 512):
        for batch, query, kind in ((1, 32, "uniform"), (1, 512, "hot"), (8, 256, "uniform")):
            if history == 512 and batch == 8:  # already in short_bs8
                continue
            shapes.append((f"h{history}k_b{batch}_q{query}", [history * k] * batch, [query] * batch, kind, 0))
    shapes.append(("h256k_b1_q4096", [256 * k], [4096], "uniform", 0))
    if real:
        shapes.insert(0, (REAL, [256 * k] * BATCH, [QUERY] * BATCH, "real", 0))
    padded = {"long_query_328": 328, "long_query_4104": 4104, REAL: table_width(REAL_MAX_MODEL_LEN)}
    items = [
        dict(
            case=name,
            batch=len(h),
            histories=h,
            queries=q,
            q_total=sum(q),
            H=h[0] if len(set(h)) == 1 else None,
            Q=q[0] if len(set(q)) == 1 else None,
            table_cols=padded.get(name, table_width(max(a + b for a, b in zip(h, q)))),
            distribution=kind,
            shared_pages_per_owner=shared,
        )
        for name, h, q, kind, shared in shapes
    ]
    unknown = set(selected) - {s["case"] for s in items}
    require(not unknown, f"Unknown or disabled cases {sorted(unknown)}")
    return [s for s in items if not selected or s["case"] in selected]


def compact_table(histories, queries, shared, *, table_cols=None, page=128, owners=8):
    """Share full DCP stripes, then allocate disjoint compact tails per request."""

    require(
        len(histories) == len(queries) > 0 and 0 <= shared * owners * page <= min(histories),
        "Invalid shared prefix",
    )
    spans = [h + q for h, q in zip(histories, queries)]
    stripes = [(n + owners * page - 1) // (owners * page) for n in spans]
    # One unused page per owner, then the shared prefix and private tails.
    per_owner = 1 + shared + sum(n - shared for n in stripes)
    if table_cols is None:
        table_cols = max(stripes) * owners
    require(max(stripes) * owners <= table_cols <= 6144, "Invalid padded table width")
    # Padding changes the marker's table extent only. It must not allocate extra
    # KV pages, move shared pages or change any valid token's physical address.
    table = np.full((len(spans), table_cols), -1, np.int32)
    offset = 1 + shared
    for row, (span, n) in enumerate(zip(spans, stripes)):
        col = np.arange((span + page - 1) // page, dtype=np.int32)
        local = col // owners
        compact = np.where(local < shared, 1 + local, offset + local - shared)
        table[row, : len(col)] = (col % owners) * per_owner + compact
        offset += n - shared
    return table, per_owner * owners


def generate(spec, *, width=2048, capture_dir: Path | None = None, expected_sha256: str | None = None):
    """Generate legal causal candidates with distinct history IDs in each row."""

    histories, queries, kind = spec["histories"], spec["queries"], spec["distribution"]
    require(
        kind in ("uniform", "hot", "random35", "empty", "padded", "real")
        and min(histories) >= width
        and min(queries) > 0,
        "Unsupported matrix geometry",
    )
    if kind == "real":
        tokens = capture(_resolve_capture_dir(capture_dir), REAL, 262144, expected_sha256=expected_sha256)
    else:
        tokens = np.empty((sum(queries), width), np.int32)
    requests = np.repeat(np.arange(len(histories), dtype=np.int32), queries)
    visible = np.empty(len(tokens), np.int32)
    begin = 0
    for r, (h, q) in enumerate(zip(histories, queries)):
        rng = np.random.default_rng([SEED, r, h, q])
        rows = tokens[begin : begin + q]
        visible[begin : begin + q] = h + 1 + np.arange(q, dtype=np.int32)
        begin += q
        if kind == "real":
            continue
        if kind == "empty":
            rows.fill(-1)
            continue
        # One known shared hit makes physical aliasing observable even with
        # small queries. Every row includes the current query token as well.
        rows[:, 0] = 0
        count = width - 2
        if kind == "hot":
            rows[:, 1:-1] = rng.choice(h - 1, count, replace=False) + 1
        else:
            pool = None
            if kind == "random35":
                n = round(0.35 * (h + q)) - q - 1
                require(count <= n <= h - 1, "Invalid 35% history pool")
                pool = (rng.choice(h - 1, n, replace=False) + 1).astype(np.int32)
            # Sample fresh subsets independently across queries. No fixed
            # stride, cycling window, or within-row duplicate.
            for row in rows:
                if pool is None:
                    row[1:-1] = rng.choice(h - 1, count, replace=False) + 1
                else:
                    row[1:-1] = pool[rng.choice(len(pool), count, replace=False)]
        rows[:, -1] = visible[begin - q : begin] - 1
        if kind == "padded":
            rows[::3, 1:55] = -1
        rng.permuted(rows, axis=1, out=rows)
    table, pages = compact_table(histories, queries, spec["shared_pages_per_owner"], table_cols=spec["table_cols"])
    return tokens, requests, visible, table, pages


def digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def wire_rows(max_hits, local_rows):
    """Independently reproduce the public NPU alignment rule."""
    if max_hits < 16384:
        return max(1, max_hits)
    return min(local_rows, ((max_hits + PAGE - 1) // PAGE) * PAGE)


@dataclass
class Reference:
    scratch: np.ndarray
    ids: np.ndarray
    counts: tuple
    capacity: int
    local: np.ndarray
    dest: np.ndarray
    stats: dict

    @property
    def mask(self):
        return self.scratch[:-1].reshape(OWNERS, -1)

    def prefix(self, tile):
        starts = np.arange(0, self.mask.shape[1], tile)
        return np.add.reduceat(self.mask, starts, axis=1, dtype=np.int32).cumsum(axis=1, dtype=np.int32)


def _parse_owner_counts(raw: str) -> tuple[int, ...]:
    stripped = raw.strip()
    values = json.loads(stripped) if stripped.startswith("[") else [int(x) for x in stripped.split(",")]
    parsed = tuple(int(x) for x in values)
    require(len(parsed) == OWNERS, "DCP8_CAPTURE_OWNER_COUNTS must contain 8 integers")
    return parsed


def reference(spec, arrays, *, expected_owner_counts: tuple[int, ...] | None = None):
    """Union logical IDs per request first, then resolve physical aliases across requests."""
    tokens, requests, visible, table, pages = arrays
    require(
        tokens.shape == (sum(spec["queries"]), WIDTH) and tokens.dtype == np.int32,
        "Unexpected TopK layout",
    )
    # These workloads have a complete K=2048 causal *column* prefix. The
    # standalone probes cover partial lanes, odd partners and invalid metadata.
    require(visible.min() >= WIDTH and tokens.min() >= -1, "Invalid candidate metadata")
    scratch = np.zeros(pages * PAGE + 1, dtype=np.int32)
    logical = history = begin = 0
    for request, (h, q) in enumerate(zip(spec["histories"], spec["queries"])):
        x = tokens[begin : begin + q]
        require((requests[begin : begin + q] == request).all() and x.max() < h + q, "Bad request-relative token")
        if spec["distribution"] != "real":
            require((x.max(axis=1) < visible[begin : begin + q]).all(), "Non-causal synthetic token")
        # -1 maps to a private entry at the far end of this logical row.
        live = np.zeros(h + q + 1, dtype=np.bool_)
        live[x] = True
        scratch[-1] |= int(live[-1])
        ids = np.flatnonzero(live[:-1])
        physical = table[request, ids // PAGE]
        require(((physical >= 0) & (physical < pages)).all(), "Invalid compact page")
        scratch[physical * PAGE + ids % PAGE] = 1
        logical += len(ids)
        history += int(live[:h].sum())
        begin += q
    mask = scratch[:-1].reshape(OWNERS, -1)
    per_owner = mask.shape[1]
    physical = int(mask.sum())
    counts = tuple(int(row.sum()) for row in mask)
    capacity = wire_rows(max(counts), per_owner)
    # A non-identity dictionary detects use of compact addresses as physical KV rows.
    id_type = np.int64 if spec["shared_pages_per_owner"] else np.int32
    ids = np.random.default_rng([SEED, pages]).permutation(per_owner // PAGE).astype(id_type)
    local = np.full((OWNERS, capacity), -1, dtype=np.int64)
    dest = np.full((OWNERS, capacity), -1, dtype=np.int32)
    for rank, (owner, count) in enumerate(zip(mask, counts)):
        selected = np.flatnonzero(owner)
        local[rank, :count] = ids[selected // PAGE].astype(np.int64) * PAGE + selected % PAGE
        dest[rank, :count] = rank * per_owner + selected
    ratio = logical / (sum(spec["histories"]) + len(tokens))
    require(
        logical > physical if spec["shared_pages_per_owner"] else logical == physical,
        "Unexpected physical aliasing",
    )
    if spec["distribution"] == "random35":
        require(abs(ratio - 0.35) < 0.001, "Unexpected random35 coverage")
    if spec["distribution"] == "real":
        owner_guard = expected_owner_counts
        if owner_guard is None and (raw_counts := os.environ.get("DCP8_CAPTURE_OWNER_COUNTS")):
            owner_guard = _parse_owner_counts(raw_counts)
        if owner_guard is not None:
            require(counts == tuple(owner_guard), "Captured owner counts differ from expected reference")
    stats = dict(
        topk_sha256=digest(tokens),
        table_sha256=digest(table),
        ids_sha256=digest(ids),
        mask_sha256=digest(mask),
        sentinel=int(scratch[-1]),
        local_sha256=digest(local),
        dest_sha256=digest(dest),
        ids_dtype=str(ids.dtype),
        owner_counts=list(counts),
        rows_per_rank=capacity,
        aligned_padding=capacity - max(counts),
        total_padding=OWNERS * capacity - physical,
        local_rows=per_owner,
        logical=logical,
        history=history,
        current=logical - history,
        ratio=ratio,
        physical=physical,
        history_ratio=history / sum(spec["histories"]),
        alias_hits=logical - physical,
        padding_lanes=int(np.count_nonzero(tokens == -1)),
    )
    return Reference(scratch, ids, counts, capacity, local, dest.ravel(), stats)


def crosscheck(arrays, ref):
    """CPU-only second route. Resolve every candidate first and invert the slot dictionaries."""
    tokens, requests, _, table, pages = arrays
    direct = np.zeros(pages * PAGE + 1, dtype=np.bool_)
    for begin in range(0, len(tokens), 128):
        span = slice(begin, begin + 128)
        logical = tokens[span]
        physical = table[requests[span, None], np.maximum(logical, 0) // PAGE]
        direct[np.where(logical < 0, pages * PAGE, physical * PAGE + logical % PAGE)] = True
    require(np.array_equal(direct, ref.scratch), "Direct physical mask mismatch")
    dest = ref.dest.reshape(OWNERS, -1)
    inverse = np.argsort(ref.ids)
    dense_prefix = ref.mask.cumsum(1, dtype=np.int32)
    for tile in (PAGE, 2048):
        ends = np.arange(tile, ref.mask.shape[1] + tile, tile).clip(max=ref.mask.shape[1]) - 1
        require(np.array_equal(dense_prefix[:, ends], ref.prefix(tile)), "Tile prefix mismatch")
    for rank, n in enumerate(ref.counts):
        rows = ref.local[rank]
        require((rows[n:] == -1).all() and (dest[rank, n:] == -1).all(), "Wrong padding")
        compact = inverse[rows[:n] // PAGE] * PAGE + rows[:n] % PAGE
        require(
            np.array_equal(compact + rank * ref.mask.shape[1], dest[rank, :n])
            and (np.diff(compact) > 0).all()
            and (ref.mask[rank, compact] == 1).all()
            and n == dense_prefix[rank, -1],
            "Inverse local/destination mapping mismatch",
        )
