# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU integration of AscendSFADCPImpl's cache-write hook, planner and worker loader."""

import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import pytest
import torch

FIXTURE = run_path(str(Path(__file__).with_name("test_sfa_dcp_on_demand.py")), run_name=__name__)
OPS = FIXTURE["OPS"]
LOADER = "vllm_ascend.attention.context_parallel.dcp8_fused"


class DeviceView:
    """Expose the worker's device metadata while keeping all payload operations on CPU."""

    def __init__(self, tensor):
        self.tensor = tensor
        self.device = SimpleNamespace(type="npu", index=3)

    def __getattr__(self, name):
        return getattr(self.tensor, name)

    def __getitem__(self, item):
        return self.tensor[item]


def planner():
    return SimpleNamespace(
        mark_hits_into_scratch=Mock(wraps=OPS._mark_hits),
        hits_to_slots=lambda mask, *args: OPS._hits_to_slots(*args),
    )


class TestFusedFollowerDispatch(TestCase):
    def test_only_eligible_followers_request_registration_on_the_selected_device(self):
        for mode in ("indexer", "disabled", "mixed", "graph", "block64", "wrong_device", "missing", "ready"):
            with self.subTest(mode=mode):
                self.exercise(mode)

    def exercise(self, mode):
        fixture = FIXTURE["TestPrefillDispatch"]()
        fixture.setUp()
        impl, meta = fixture.impl, fixture.meta
        impl.dcp_size, impl.qk_rope_head_dim = 8, 64
        impl._on_demand_kv = mode != "disabled"
        impl.skip_topk = mode != "indexer"
        impl.runtime_has_indexer = not impl.skip_topk
        impl.topk_indices_buffer = DeviceView(impl.topk_indices_buffer)
        meta.block_size = 64 if mode == "block64" else 128
        meta.num_decodes = meta.num_decode_tokens = int(mode == "mixed")
        fixture.graph.cudagraph_runtime_mode = "full" if mode == "graph" else None
        values = torch.arange(3 * meta.block_size).reshape(3, meta.block_size, 1, 1).bfloat16()
        fields = tuple(DeviceView(values.expand(-1, -1, -1, width).contiguous()) for width in (512, 64))
        native, fused = planner(), planner()
        native.dcp8_bf16_provider = lambda: fused
        native.can_use_triton = Mock(return_value=True)
        npu = SimpleNamespace(
            current_device=lambda: 0 if mode == "wrong_device" else 3,
            get_device_name=lambda _: "Ascend910_9382",
            is_current_stream_capturing=lambda: False,
            current_stream=lambda _: None,
        )
        loader = run_path(str(FIXTURE["CP"] / "dcp8_fused.py"))
        worker = SimpleNamespace(load_for_worker=Mock(wraps=loader["load_for_worker"]))
        register = Mock(return_value=mode == "ready")
        sends = []

        def gather(send, group, output=None):
            # Leave data unavailable until the real DCP gather context joins the work.
            sends.append(tuple(send.shape))
            output = send.new_empty((8 * len(send), *send.shape[1:])) if output is None else output
            return output, SimpleNamespace(wait=lambda: torch.cat([send] * 8, out=output))

        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(torch.ops._C_ascend, "npu_scatter_nd_update_sk", None, create=True),
            pytest.MonkeyPatch.context() as modules,
            patch.dict(loader["load_for_worker"].__globals__, _load_once=register),
            patch.dict(impl._start_shared_kv_gather.__globals__, all_gather_async=gather, HAS_TRITON=True),
        ):
            # Keep lazy imports made by assert_close, including DTensor's
            # process-wide dispatcher registrations, across subtests.
            modules.setitem(sys.modules, LOADER, worker)
            modules.setitem(sys.modules, "vllm_ascend.ops.triton.dcp", SimpleNamespace(sfa_on_demand=native))
            sparse = mode in ("block64", "wrong_device", "missing", "ready")
            for layer in (1, 2):
                impl._on_demand_layer_idx = layer
                impl._on_kv_cache_written(fields, meta)
                transfer = meta.dcp_context.gather_context.on_demand
                if sparse:
                    self.assertEqual(transfer._use_fused, mode == "ready")
                    self.assertEqual(transfer.send.shape, (2, 1, 576))
                else:
                    self.assertIsNone(transfer)
                restored = impl._finish_dcp_kv_gather(fields, meta)
                for field, raw in zip(restored, fields, strict=True):
                    torch.testing.assert_close(field[0, [0, 2]], raw[2, [0, 2]])
        self.assertEqual(worker.load_for_worker.call_count, 2 if sparse and mode != "block64" else 0)
        if mode in ("ready", "missing"):
            register.assert_called_once_with("Ascend910_9382")
        else:
            register.assert_not_called()
        self.assertEqual(fused.mark_hits_into_scratch.call_count, int(mode == "ready"))
        self.assertEqual(native.mark_hits_into_scratch.call_count, int(mode in ("block64", "missing")))
        if sparse:
            self.assertEqual(fixture.events.count("mask"), 1)
            self.assertEqual(sends, [(2, 1, 576)] * 2)
        if mode == "wrong_device":
            native.can_use_triton.assert_not_called()
