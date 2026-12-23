# SPDX-License-Identifier: Apache-2.0
"""Single-device raw-byte and guard checks before starting eight workers."""

import argparse
import os
from pathlib import Path
from runpy import run_path

import torch
import torch_npu  # noqa: F401

WIDTHS = (512, 64)
PAGE = 128
GUARD = 0xA7


def probe(capacity, device):
    stride = (2 * capacity + PAGE - 1) // PAGE * PAGE
    rows = 8 * stride
    random = torch.Generator().manual_seed(4200 + capacity)
    wire = torch.randint(0, 256, (8, capacity * 1152), dtype=torch.uint8, generator=random)
    slots = torch.full((8, capacity), -1, dtype=torch.int32)
    for owner in range(8):
        length = max(0, capacity - owner)
        if owner == 7:
            length = 0
        step = 1 if owner % 2 == 0 else 2
        slots[owner, :length] = owner * stride + torch.arange(length, dtype=torch.int32) * step
    if capacity >= 64:
        # A dense-looking batch with internal holes must fall back to per-row stores.
        slots[2, 13:16] = torch.tensor([-1, rows, -2], dtype=torch.int32)
        slots[3, 5] = 2**31 - 1
        slots[5, 0] = -(2**31)
        slots[6, -1] = rows - 1

    fields = []
    expected = []
    backing = []
    # Construct the oracle as bytes from the original flat, owner-major input.
    # Padded source rows here are deliberately nonzero to catch stray writes.
    offset = 0
    for width in WIDTHS:
        nbytes = 2 * width
        ref = torch.full((rows + 4, nbytes), GUARD, dtype=torch.uint8)
        raw = ref.to(device)
        backing.append(raw)
        fields.append(raw[2:-2].view(torch.bfloat16).view(-1, PAGE, 1, width))
        plane = wire[:, offset : offset + capacity * nbytes].view(8, capacity, nbytes)
        offset += capacity * nbytes
        for owner in range(8):
            valid = (slots[owner] >= 0) & (slots[owner] < rows)
            ref[2 + slots[owner, valid].long()] = plane[owner, valid]
        expected.append(ref)

    src = wire.to(device)
    idx = slots.flatten().to(device)
    torch.ops.dcp8_fused.scatter_(src.view(torch.bfloat16).view(-1, 1, 576), idx, *fields)
    for width, observed, ref in zip(WIDTHS, backing, expected, strict=True):
        actual = observed.cpu()
        if not torch.equal(actual, ref):
            bad = (actual != ref).any(dim=1).nonzero()[0].item() - 2
            raise AssertionError(f"Payload, hole or guard mismatch at {capacity=} {width=} row={bad}")
    if not torch.equal(src.cpu(), wire) or not torch.equal(idx.cpu(), slots.flatten()):
        raise AssertionError(f"Input mutation at {capacity=}")
    print(f"DCP8 fused probe passed {capacity=} bytes, guards, holes and inputs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default=os.environ.get("DCP8_LIBRARY"))
    args = parser.parse_args()
    if not args.library:
        parser.error("Provide --library or DCP8_LIBRARY")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    run_path(str(Path(__file__).with_name("stage_plugin.py")))["load_build"](args.library, "scatter_")
    with torch.npu.stream(torch.npu.Stream()):
        for capacity in (1, 63, 64, 65, 1024, 1025, 8195):
            probe(capacity, device)
    torch.npu.synchronize()
