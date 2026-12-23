# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for staging, first-use verification and registration conflicts."""

import json
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / "csrc/attention/sfa_dcp_on_demand/standalone/stage_plugin.py"
KERNEL = "libdcp8_kernel.so"
BINDING = "libdcp8_fused.so"
CP = "vllm_ascend.attention.context_parallel"
TRITON = "vllm_ascend.ops.triton.dcp.sfa_on_demand"
OPS = ("scatter_", "pack_", "mark_", "slots_")


def mapping(path, *, inode_delta=0, suffix=""):
    info = path.stat()
    dev = f"{os.major(info.st_dev):02x}:{os.minor(info.st_dev):02x}"
    return f"1000-2000 r-xp 00000000 {dev} {info.st_ino + inode_delta} {path}{suffix}"


class TestDCP8Fused(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.build = Path(stack.enter_context(TemporaryDirectory(prefix="dcp8 build "))).resolve()
        self.identity = dict(
            soc="Ascend910_9382",
            torch="2.13.0+cpu",
            torch_npu="2.13.0.post1",
            torch_abi=1,
            cann="9.3.0",
            acl_sha256="a" * 64,
            driver="driver",
        )
        (self.build / "runtime.json").write_text(json.dumps(self.identity))
        (self.build / "enabled_ops.txt").write_text("scatter_\n")
        (self.build / "lib").mkdir()
        (self.build / "lib" / KERNEL).write_bytes(b"kernel")
        (self.build / BINDING).write_bytes(b"binding")
        self.stage = run_path(str(STAGE))["stage"]
        self.root = self.stage(self.build)
        self.loader = run_path(str(self.root.parent / "dcp8_fused.py"))
        self.load = self.loader["_load_once"]
        self.maps = Mock(return_value=[])
        self.runtime = Mock(return_value=self.identity)
        self.logger = Mock()
        self.dlopen = stack.enter_context(patch.object(torch.ops, "load_library", side_effect=self.map_library))
        # Restore only our own entries. Lazy PyTorch imports can register
        # operators that remain live for the lifetime of the process.
        modules = stack.enter_context(pytest.MonkeyPatch.context())
        modules.setitem(sys.modules, "vllm.logger", SimpleNamespace(logger=self.logger))
        modules.setitem(sys.modules, "_vllm_ascend_dcp8_standalone", None)
        stack.enter_context(
            patch.dict(self.load.__wrapped__.__globals__, runtime_identity=self.runtime, _process_maps=self.maps)
        )

    def map_library(self, path):
        # A normal ELF file contributes more than one line with the same inode.
        self.maps.return_value.extend([mapping(Path(path))] * 2)

    def register(self, names, kind):
        library = torch.library.Library("dcp8_fused", kind)
        self.addCleanup(library._destroy)
        for name in names:
            library.define(f"{name}(Tensor input) -> Tensor")
            library.impl(name, torch.clone, "PrivateUse1")
            library.impl(name, torch.clone, "CPU")

    def install(self, names):
        path = self.root / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["operators"] = list(names)
        path.write_text(json.dumps(manifest))

        def dlopen(filename):
            self.map_library(filename)
            if Path(filename).name == BINDING:
                self.register(names, "DEF")

        self.dlopen.side_effect = dlopen
        self.assertTrue(self.load(self.identity["soc"]))

    @contextmanager
    def consumers(self, *, standalone=False, return_planner=False):
        """Load both production lookup sites with CPU stubs for NPU layout and Triton imports."""
        device = SimpleNamespace(type="npu", index=0)
        tensor = SimpleNamespace(device=device)
        npu = SimpleNamespace(get_device_name=lambda _: self.identity["soc"], current_device=lambda: 0)

        def jit(fn=None, **_kwargs):
            return fn if fn is not None else lambda kernel: kernel

        modules = {
            CP + ".dcp8_fused": SimpleNamespace(**self.loader),
            "torch_npu": SimpleNamespace(get_npu_format=lambda _: 2),
            "vllm.triton_utils": SimpleNamespace(
                HAS_TRITON=False, triton=SimpleNamespace(jit=jit), tl=SimpleNamespace(constexpr=int)
            ),
            "vllm_ascend.ops.triton.triton_utils": Mock(),
        }
        with pytest.MonkeyPatch.context() as stubs, patch.object(torch, "npu", npu, create=True):
            for name, module in modules.items():
                stubs.setitem(sys.modules, name, module)
            transport = run_path(
                str(self.root.parent / "sfa_dcp_on_demand.py"),
                run_name="_probe_transport" if standalone else CP + ".sfa_dcp_on_demand",
            )
            planner = run_path(
                str(self.root.parents[2] / "ops/triton/dcp/sfa_on_demand.py"),
                run_name="_probe_planner" if standalone else TRITON,
            )

            def lookup(name):
                if name in ("scatter_", "pack_"):
                    return transport["_fused_op"](name, device)
                return planner["_planner_op"](name, tensor)

            yield planner if return_planner else lookup

    def test_binary_tiles_require_the_extended_slots_schema_and_bf16_provider(self):
        # Workers cache the overload while standalone probes expose its packet.
        library = torch.library.Library("dcp8_slot_probe", "FRAGMENT")
        self.addCleanup(library._destroy)
        args = "Tensor mask, Tensor prefix, Tensor ids, int rank, Tensor(a!) local, Tensor(b!) dest"
        library.define(f"legacy_({args}) -> ()")
        library.define(f"slots_({args}, int tile_rows=128) -> ()")
        with self.consumers(return_planner=True) as planner:
            self.assertNotIn("binary_tile_prefix", planner)
            provider = planner["dcp8_bf16_provider"]()
            self.assertTrue(callable(provider.binary_tile_prefix))
            for name, supported in (("legacy_", False), ("slots_", True)):
                packet = getattr(torch.ops.dcp8_slot_probe, name)
                for op in (packet, packet.default):
                    with self.subTest(op=op):
                        self.assertEqual(planner["_supports_binary_tiles"](op), supported)

    def test_scatter_only_worker_ignores_later_fragment_and_namespace_replacement(self):
        with self.consumers() as lookup:
            self.install(["scatter_"])
            scatter = torch.ops.dcp8_fused.scatter_.default
            self.assertIs(lookup("scatter_"), scatter)
            self.register(OPS[1:], "FRAGMENT")
            self.assertEqual(self.loader["_registered"](), frozenset(OPS))
            for name in OPS[1:]:
                self.assertIsNone(lookup(name))
            with patch.object(torch.ops.dcp8_fused, "scatter_", Mock()) as replacement:
                bound = lookup("scatter_")
                self.assertIs(bound, scatter)
                replacement.assert_not_called()
        # The dispatcher resolves the packet again when handling a mode.
        # Exercise the bound overload with the real namespace restored.
        submissions = run_path(str(STAGE.with_name("bench_dispatch.py")))["submissions"]
        with submissions() as calls:
            result = bound(torch.ones(1))
        self.assertEqual(calls, dict(scatter_=1, pack_=0, mark_=0, slots_=0))
        torch.testing.assert_close(result, torch.ones(1))

    def test_full_worker_reuses_verified_overloads_without_dispatcher_probes(self):
        with self.consumers() as lookup:
            self.assertTrue(all(lookup(name) is None for name in OPS))
            self.install(OPS)
            bound = {name: getattr(torch.ops.dcp8_fused, name).default for name in OPS}
            with patch.object(torch._C, "_dispatch_has_kernel_for_dispatch_key", side_effect=AssertionError):
                for name, op in bound.items():
                    self.assertIs(lookup(name), op)
                    self.assertIs(lookup(name), op)

    def test_unverified_operators_do_not_enable_either_consumer(self):
        self.root.rename(self.root.with_name("disabled"))
        self.register(OPS, "FRAGMENT")
        with self.consumers() as lookup, self.consumers(standalone=True) as probe:
            self.assertFalse(self.load(self.identity["soc"]))
            for name in OPS:
                self.assertIsNone(lookup(name))
                self.assertIsNone(probe(name))
        self.dlopen.assert_not_called()

    def test_explicit_probe_build_is_restricted_and_does_not_authorize_worker(self):
        load_build = run_path(str(STAGE))["load_build"]
        sources = self.build / "lib" / KERNEL, self.build / BINDING
        manifest = json.loads((self.root / "manifest.json").read_text())
        loader = self.loader | {"runtime_identity": self.runtime}
        build_files = Mock(return_value=(loader, sources, manifest))

        def dlopen(filename):
            self.map_library(filename)
            if Path(filename).name == BINDING:
                self.register(["scatter_"], "DEF")

        self.dlopen.side_effect = dlopen
        with (
            self.consumers() as lookup,
            self.consumers(standalone=True) as probe,
            patch.dict(load_build.__globals__, build_files=build_files),
        ):
            load_build(sources[1], "scatter_")
            self.register(OPS[1:], "FRAGMENT")
            self.assertIs(probe("scatter_"), torch.ops.dcp8_fused.scatter_)
            for name in OPS[1:]:
                self.assertIsNone(probe(name))
            for name in OPS:
                self.assertIsNone(lookup(name))

    def test_staged_worker_loads_matching_pair_once(self):
        files = {path.name for path in (self.build / "package").rglob("*") if path.is_file()}
        self.assertEqual(
            files,
            {
                KERNEL,
                BINDING,
                "manifest.json",
                "sfa_cp.py",
                "sfa_dcp_on_demand.py",
                "sfa_on_demand.py",
                "dcp8_fused.py",
            },
        )
        with self.assertRaises(FileExistsError):
            self.stage(self.build)

        def register(path):
            self.map_library(path)
            if Path(path).name == BINDING:
                lib = torch.library.Library("dcp8_fused", "DEF")
                self.addCleanup(lib._destroy)
                lib.define("scatter_(Tensor input) -> ()")
                lib.impl("scatter_", lambda _x: None, "PrivateUse1")

        self.dlopen.side_effect = register
        self.assertTrue(self.load(self.identity["soc"]))
        reads = self.maps.call_count
        self.assertTrue(self.load(self.identity["soc"]))
        self.assertEqual(self.maps.call_count, reads)
        self.runtime.assert_called_once()
        expected = [str(self.root / name) for name in (KERNEL, BINDING)]
        self.assertEqual([call.args[0] for call in self.dlopen.call_args_list], expected)

    def test_absence_or_runtime_mismatch_preserves_sparse_fallback(self):
        for changes in ({"torch_abi": 0}, {"driver": "other"}):
            self.runtime.return_value = self.identity | changes
            self.assertFalse(self.load(self.identity["soc"]))
            self.load.cache_clear()
        self.root.rename(self.root.with_name("disabled"))
        self.runtime.reset_mock()
        self.assertFalse(self.load(self.identity["soc"]))
        self.runtime.assert_not_called()
        self.maps.assert_not_called()
        self.dlopen.assert_not_called()

    def test_preexisting_mappings_are_rejected_before_registration(self):
        for path, suffix in (
            (self.build / "lib" / KERNEL, ""),
            (self.build / BINDING, ""),
            (self.root / KERNEL, " (deleted)"),
            (self.root / BINDING, ".1"),
        ):
            with self.subTest(path=path, suffix=suffix):
                self.maps.return_value = [mapping(path, suffix=suffix)]
                with self.assertRaisesRegex(RuntimeError, "already mapped"):
                    self.load(self.identity["soc"])
                self.dlopen.assert_not_called()

    def test_inaccessible_runtime_metadata_warns_once_and_preserves_sparse_fallback(self):
        for error in (
            PermissionError("cannot read /proc/self/maps"),
            FileNotFoundError("mapped ACL library disappeared"),
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid version file"),
        ):
            with self.subTest(error=error):
                self.load.cache_clear()
                self.logger.reset_mock()
                self.runtime.side_effect = error
                self.assertFalse(self.load(self.identity["soc"]))
                self.assertFalse(self.load(self.identity["soc"]))
                self.logger.warning.assert_called_once()
                self.assertIn("runtime metadata", self.logger.warning.call_args.args[0])
                self.assertIn(error, self.logger.warning.call_args.args)
                self.dlopen.assert_not_called()

    def test_plugin_io_errors_do_not_trigger_runtime_metadata_fallback(self):
        self.maps.side_effect = PermissionError("cannot verify plugin mappings")
        with self.assertRaisesRegex(PermissionError, "plugin mappings"):
            self.load(self.identity["soc"])
        self.dlopen.assert_not_called()
        (self.root / "manifest.json").write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            self.load(self.identity["soc"])
        self.logger.warning.assert_not_called()

    def test_empty_namespace_and_schema_only_conflicts_are_rejected(self):
        for kind in ("DEF", "FRAGMENT"):
            with self.subTest(kind=kind):
                lib = torch.library.Library("dcp8_fused", kind)
                try:
                    if kind == "FRAGMENT":
                        lib.define("pack_(Tensor input) -> ()")
                    with self.assertRaisesRegex(RuntimeError, "already defined|already registered"):
                        self.load(self.identity["soc"])
                    self.dlopen.assert_not_called()
                finally:
                    lib._destroy()

    def test_existing_soname_under_a_different_filename_is_rejected(self):
        query = Mock(side_effect=[OSError("absent"), object()])
        with (
            patch.object(os, "RTLD_NOLOAD", 4, create=True),
            patch.dict(self.load.__wrapped__.__globals__, ctypes=SimpleNamespace(CDLL=query)),
            self.assertRaisesRegex(RuntimeError, "SONAME already loaded: libdcp8_fused"),
        ):
            self.load(self.identity["soc"])
        self.assertEqual([call.kwargs["mode"] for call in query.call_args_list], [4, 4])
        self.dlopen.assert_not_called()

    def test_mapped_paths_and_inodes_must_match_the_verified_files(self):
        kernel = self.root / KERNEL
        binding = self.root / BINDING
        for wrong, calls in (
            ([], 1),
            ([mapping(self.build / "lib" / KERNEL)], 1),
            ([mapping(kernel, inode_delta=1)], 1),
            ([mapping(kernel), mapping(self.build / BINDING)], 2),
            ([mapping(kernel), mapping(binding), mapping(self.build / "lib" / KERNEL)], 2),
        ):
            with self.subTest(wrong=wrong):
                self.dlopen.reset_mock()
                self.dlopen.side_effect = None
                self.maps.side_effect = [[], wrong] if calls == 1 else [[], [mapping(kernel)], wrong]
                with self.assertRaisesRegex(RuntimeError, "Unexpected DCP8 library mappings"):
                    self.load(self.identity["soc"])
                self.assertEqual(self.dlopen.call_count, calls)

    def test_partial_or_corrupt_installation_is_rejected_before_dlopen(self):
        (self.root / BINDING).write_bytes(b"corrupt")
        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            self.load(self.identity["soc"])
        (self.root / KERNEL).unlink()
        with self.assertRaisesRegex(RuntimeError, "regular DCP8 plugin file"):
            self.load(self.identity["soc"])
        self.dlopen.assert_not_called()

    def test_dlopen_and_post_load_errors_propagate(self):
        self.dlopen.side_effect = RuntimeError("dlopen failed")
        with self.assertRaisesRegex(RuntimeError, "dlopen failed"):
            self.load(self.identity["soc"])
        self.dlopen.side_effect = self.map_library
        with self.assertRaisesRegex(RuntimeError, "operator registration differs"):
            self.load(self.identity["soc"])

        def corrupt(path):
            self.map_library(path)
            if Path(path).name == BINDING:
                (self.root / KERNEL).write_bytes(b"changed")

        self.maps.return_value.clear()
        self.dlopen.side_effect = corrupt
        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            self.load(self.identity["soc"])
