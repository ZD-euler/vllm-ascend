# SPDX-License-Identifier: Apache-2.0
"""Stage a package-local DCP8 plugin in a fresh directory under the build root."""

import argparse
import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path
from types import ModuleType

import torch

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend"
MODULES = (
    "attention/context_parallel/dcp8_fused.py",
    "attention/context_parallel/sfa_dcp_on_demand.py",
    "attention/context_parallel/sfa_cp.py",
    "ops/triton/dcp/sfa_on_demand.py",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_files(build):
    identity = json.loads((build / "runtime.json").read_text())
    loader = runpy.run_path(str(SOURCE / "attention/context_parallel/dcp8_fused.py"))
    if not loader["supported"](identity):
        raise RuntimeError(f"Unsupported or incomplete DCP8 build identity {identity}")
    ops = (build / "enabled_ops.txt").read_text().splitlines()
    if not ops or len(set(ops)) != len(ops) or not set(ops) <= loader["_OPERATORS"]:
        raise RuntimeError(f"Invalid DCP8 operator list {ops}")
    sources = (build / "lib/libdcp8_kernel.so", build / "libdcp8_fused.so")
    for src in sources:
        if not src.is_file() or src.is_symlink() or not src.stat().st_size:
            raise RuntimeError(f"Missing or invalid DCP8 build output {src}")
    manifest = {
        "schema": 1,
        "runtime": identity,
        "operators": ops,
        "sha256": {src.name: sha(src) for src in sources},
    }
    return loader, sources, manifest


def load_build(library, operator):
    """Explicit, single-process registration for the standalone NPU probes."""
    path = Path(library).resolve(strict=True)
    loader, sources, manifest = build_files(path.parent)
    if sources[1] != path or operator not in manifest["operators"]:
        raise RuntimeError(f"Expected a libdcp8_fused.so build with {operator}, got {path}")
    identity = loader["runtime_identity"](torch.npu.get_device_name(torch.npu.current_device()))
    if identity != manifest["runtime"]:
        raise RuntimeError(f"DCP8 build differs from the active worker: {identity}")
    operators = frozenset(manifest["operators"])
    loader["_load_libraries"](sources, manifest["sha256"], operators)

    # Private, loose-file probes can wrap the selected build's packets to
    # count submissions. Never install this resolver as the worker loader.
    def verified_op(name):
        return getattr(torch.ops.dcp8_fused, name) if name in operators else None

    probe = ModuleType("_vllm_ascend_dcp8_standalone")
    probe.verified_op = verified_op
    sys.modules[probe.__name__] = probe


def stage(build):
    _, sources, manifest = build_files(build)
    # Create a new staging root before writing anything. Copy exactly the
    # integration modules, even when running inside a complete checkout.
    package = build / "package"
    package.mkdir()
    target = package / "vllm_ascend/attention/context_parallel/_dcp8_fused"
    target.mkdir(parents=True)
    for src in sources:
        shutil.copyfile(src, target / src.name)
        if sha(target / src.name) != manifest["sha256"][src.name]:
            raise RuntimeError(f"DCP8 library changed during staging: {src}")
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    for name in MODULES:
        dst = package / "vllm_ascend" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE / name, dst)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    target = stage(args.build.resolve(strict=True))
    print(f"Staged DCP8 plugin at {target}")


if __name__ == "__main__":
    main()
