# SPDX-License-Identifier: Apache-2.0
"""Single-device pack guard and byte checks, including noncontiguous Layerwise views."""

import argparse
import os
from pathlib import Path
from runpy import run_path

import torch
import torch_npu  # noqa: F401

WIDTHS = (512, 64)
ROW = sum(WIDTHS)
GUARD = 0xA7


def probe(device, block, capacity, count, gap, start=0):
    # Both cache views alias one allocation, with a sentinel prefix and a
    # page pitch that can include an extra 32 bytes beyond both payloads.
    pages = (capacity + 2 * block - 1) // block + 1
    pitch = block * ROW + gap
    rng = torch.Generator().manual_seed(block * capacity + count)
    raw = torch.randint(0, 256, (2 * (pages * pitch + 32),), dtype=torch.uint8, generator=rng)
    source = raw.to(device)
    inputs, expected = [], []
    slots = torch.arange(start, start + capacity, dtype=torch.int64)
    if capacity > 64:
        # Keep a dense first batch and force the next batch across pages.
        slots[64:] = torch.randperm(pages * block, generator=rng)[: capacity - 64]
        if count > 4:
            # Even dense-looking batches must reject malformed interior slots.
            slots[1:4] = torch.tensor([-1, pages * block, 2**40])
        if count > 64:
            slots[64] = pages * block - 1
    # Nonnegative garbage in the tail proves that count determines padding.
    slots[count:] = 0
    valid = (torch.arange(capacity) < count) & (slots >= 0) & (slots < pages * block)
    selected = slots[valid]
    offset = 16
    for width in WIDTHS:
        shape = (pages, block, 1, width)
        inputs.append(source.view(torch.bfloat16).as_strided(shape, (pitch, width, width, 1), offset))
        # The independent oracle indexes raw bytes using physical page/row
        # coordinates. It leaves all padding zero, even on an empty sender.
        expected_plane = torch.zeros(capacity, 2 * width, dtype=torch.uint8)
        row_starts = (offset + (selected // block) * pitch + (selected % block) * width) * 2
        expected_plane[valid] = raw[row_starts[:, None] + torch.arange(2 * width)]
        expected.append(expected_plane.flatten())
        offset += block * width
    reference = torch.full((2 * ROW * capacity + 64,), GUARD, dtype=torch.uint8)
    backing = reference.to(device)
    reference[32:-32] = torch.cat(expected)
    wire = backing[32:-32].view(torch.bfloat16).view(capacity, 1, ROW)
    indices = slots.to(device)
    torch.ops.dcp8_fused.pack_(*inputs, indices, count, wire)
    if not torch.equal(reference, backing.cpu()):
        bad = (reference != backing.cpu()).nonzero()[0].item() - 32
        raise AssertionError(f"Payload, padding or guard mismatch at byte {bad}, {block=} {capacity=} {count=} {gap=}")
    if not torch.equal(raw, source.cpu()) or not torch.equal(indices.cpu(), slots):
        raise AssertionError(f"Input mutation {block=} {capacity=} {count=} {gap=}")
    print(f"DCP8 pack bytes and guards passed {block=} {capacity=} {count=} {gap=} {start=}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default=os.environ.get("DCP8_LIBRARY"))
    args = parser.parse_args()
    if not args.library:
        parser.error("Provide --library or DCP8_LIBRARY")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    run_path(str(Path(__file__).with_name("stage_plugin.py")))["load_build"](args.library, "pack_")
    with torch.npu.stream(torch.npu.Stream()):
        for params in (
            (128, 1, 0, 0),
            (128, 1, 1, 0),
            (128, 63, 23, 16),
            (128, 64, 64, 0),
            # One entirely consecutive 64-row DMA candidate crosses the
            # 128-token boundary at slot 128 in both shared cache views.
            (128, 64, 64, 16, 96),
            (64, 65, 65, 0),
            (32, 127, 123, 16),
            (128, 1024, 0, 0),
            (128, 1025, 996, 0),
            (128, 8195, 8195, 16),
            (128, 65537, 64001, 0),
        ):
            probe(device, *params)
    torch.npu.synchronize()


if __name__ == "__main__":
    main()
