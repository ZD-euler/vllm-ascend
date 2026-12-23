# SPDX-License-Identifier: Apache-2.0
"""Load an optional package-local DCP8 build after worker device selection."""

import ctypes
import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from threading import Lock
from types import MappingProxyType

import torch

_DIRECTORY = Path(__file__).resolve().with_name("_dcp8_fused")
_LIBRARIES = ("libdcp8_kernel.so", "libdcp8_fused.so")
_OPERATORS = frozenset(("pack_", "scatter_", "mark_", "slots_"))
# Registration is process-global. Serialize the first access across threads
# because loading the same torch.library namespace twice is unsupported.
_REGISTRATION = Lock()
_VERIFIED_OPS: Mapping[str, Callable] = MappingProxyType({})


def verified_op(name: str) -> Callable | None:
    """Return only the overloads published by this worker's package loader."""
    return _VERIFIED_OPS.get(name)


def _process_maps() -> list[str]:
    return Path("/proc/self/maps").read_text(errors="surrogateescape").splitlines()


def _mappings(names: tuple[str, ...]) -> set[tuple[Path, int, int]]:
    # One DSO usually has several memory segments. Preserve the device and
    # inode so replacing the file at the same path cannot hide an old mapping.
    mappings = set()
    for line in _process_maps():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[-1].startswith("/"):
            continue
        filename = fields[-1].rsplit("/", 1)[-1].removesuffix(" (deleted)")
        if any(filename == name or filename.startswith(name + ".") for name in names):
            major, minor = fields[3].split(":")
            dev = os.makedev(int(major, 16), int(minor, 16))
            mappings.add((Path(fields[-1]), dev, int(fields[4])))
    return mappings


def _mapped_library(name: str) -> Path | None:
    # Ambiguous, stale or inaccessible runtime mappings disable the plugin.
    mappings = _mappings((name,))
    if len(mappings) != 1:
        return None
    path, device, inode = mappings.pop()
    info = path.stat()
    return path if (info.st_dev, info.st_ino) == (device, inode) else None


def _version(path: Path) -> str | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    for line in lines:
        key, _, value = line.partition("=")
        if key.strip().lower() == "version":
            return value.strip().strip('"')
    return None


def _cann_version(acl: Path) -> str | None:
    # Resolve the selected toolkit's unversioned symlinks before searching.
    for parent in acl.resolve().parents[:5]:
        if parent == parent.parent:
            break
        for info in (parent / "ascend_toolkit_install.info", parent / "version.info"):
            version = _version(info)
            if version:
                return version
    return None


def runtime_identity(soc: str, *, build_acl: Path | None = None) -> dict:
    """Capture a build fingerprint or identify the running worker before dlopen."""
    acl = build_acl if build_acl is not None else _mapped_library("libascendcl.so")
    driver = _version(Path("/usr/local/Ascend/driver/version.info"))
    if not driver:
        # Some containers mount the HAL without driver/version.info.
        hal = _mapped_library("libascend_hal.so")
        if hal is not None:
            driver = "hal-sha256-" + hashlib.sha256(hal.read_bytes()).hexdigest()
    return {
        "soc": soc,
        "torch": str(torch.__version__),
        "torch_npu": getattr(sys.modules.get("torch_npu"), "__version__", None),
        "torch_abi": int(torch.compiled_with_cxx11_abi()),
        "cann": _cann_version(acl) if acl is not None else None,
        "acl_sha256": hashlib.sha256(acl.read_bytes()).hexdigest() if acl is not None else None,
        "driver": driver,
    }


def supported(identity: dict) -> bool:
    return (
        identity.get("soc") in ("Ascend910_9382", "Ascend910_9391")
        and bool(identity.get("torch") and identity.get("torch_npu"))
        and identity.get("torch_abi") in (0, 1)
        and str(identity.get("cann")).startswith(("9.1.", "9.3."))
        and bool(identity.get("acl_sha256") and identity.get("driver"))
    )


def _registered() -> frozenset[str]:
    return frozenset(
        name
        for name in _OPERATORS
        if getattr(torch.ops.dcp8_fused, name, None) is not None
        and torch._C._dispatch_has_kernel_for_dispatch_key(f"dcp8_fused::{name}", "PrivateUse1")
    )


def _namespace_ops() -> frozenset[str]:
    # A schema without a PrivateUse1 kernel still collides with m.def().
    prefix = "dcp8_fused::"
    return frozenset(name[len(prefix) :] for name in torch._C._dispatch_get_all_op_names() if name.startswith(prefix))


def _check_namespace_available() -> None:
    if _namespace_ops() or any(getattr(torch.ops.dcp8_fused, name, None) is not None for name in _OPERATORS):
        raise RuntimeError("DCP8 operators were already registered outside the packaged plugin")
    # TORCH_LIBRARY in the binding also conflicts with an empty DEF. Probe
    # from Python so a duplicate definition raises before a static C++ initializer.
    try:
        namespace = torch.library.Library("dcp8_fused", "DEF")
    except RuntimeError as error:
        raise RuntimeError("The dcp8_fused namespace is already defined") from error
    namespace._destroy()


def _check_sonames_available() -> None:
    # A renamed or symlinked DSO can still satisfy DT_NEEDED through its
    # original SONAME, even if its basename in /proc/self/maps is different.
    # RTLD_NOLOAD only queries the dynamic loader's existing handles.
    if not hasattr(os, "RTLD_NOLOAD"):
        return
    for name in _LIBRARIES:
        try:
            ctypes.CDLL(name, mode=os.RTLD_NOLOAD)
        except OSError:
            continue
        raise RuntimeError(f"DCP8 library SONAME already loaded: {name}")


def _verified_file(path: Path, digest: str) -> tuple[Path, int, int]:
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if hashlib.sha256(stream.read()).hexdigest() != digest:
            raise RuntimeError(f"DCP8 plugin digest mismatch for {path.name}")
    return path, info.st_dev, info.st_ino


def _load_libraries(libraries: tuple[Path, Path], digests: dict[str, str], operators: frozenset[str]) -> None:
    # Absolute dlopen alone cannot displace a dependency with the same SONAME.
    # Check before loading anything and again before running the binding's
    # static initializers. A failed registration requires a fresh worker.
    expected = [_verified_file(path, digests[path.name]) for path in libraries]
    mapped = _mappings(_LIBRARIES)
    if mapped:
        raise RuntimeError(f"DCP8 libraries already mapped before plugin loading: {mapped}")
    _check_sonames_available()
    _check_namespace_available()
    for index, path in enumerate(libraries, start=1):
        torch.ops.load_library(str(path))
        mapped = _mappings(_LIBRARIES)
        if mapped != set(expected[:index]):
            raise RuntimeError(f"Unexpected DCP8 library mappings after loading {path}: {mapped}")
    # Re-open both paths and check the mapped file identities as well as their
    # contents. This runs only once per process, outside the transfer loop.
    for path in libraries:
        if _verified_file(path, digests[path.name]) not in mapped:
            raise RuntimeError(f"DCP8 library changed during loading: {path}")
    if _namespace_ops() != operators or _registered() != operators:
        raise RuntimeError("DCP8 operator registration differs from the installed manifest")


@cache
def _load_once(soc: str) -> bool:
    global _VERIFIED_OPS

    # The package may omit the entire directory. Partial installs, malformed
    # metadata, failed loads and missing kernels must be visible to the caller.
    try:
        _DIRECTORY.lstat()
    except FileNotFoundError:
        return False
    if _DIRECTORY.is_symlink() or not _DIRECTORY.is_dir():
        raise RuntimeError(f"Expected a package-owned directory at {_DIRECTORY}")
    for name in ("manifest.json", *_LIBRARIES):
        path = _DIRECTORY / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"Expected a regular DCP8 plugin file at {path}")
    manifest = json.loads((_DIRECTORY / "manifest.json").read_text(encoding="utf-8"))
    operators = frozenset(manifest["operators"])
    if (
        manifest["schema"] != 1
        or not operators
        or not operators <= _OPERATORS
        or len(operators) != len(manifest["operators"])
        or set(manifest["sha256"]) != set(_LIBRARIES)
    ):
        raise RuntimeError("Invalid DCP8 operator manifest")
    from vllm.logger import logger

    built = manifest["runtime"]
    try:
        identity = runtime_identity(soc)
    except (OSError, UnicodeError) as error:
        # A restricted worker may lack access to driver or toolkit metadata.
        # Package validation, registration and operator errors must propagate.
        logger.warning("Cannot read DCP8 worker runtime metadata. Using the standard sparse transfer. %s", error)
        return False
    if not supported(identity) or built != identity:
        logger.warning(
            "DCP8 plugin build differs from the worker or lacks runtime metadata. "
            "Using the standard sparse transfer. Built for %s, running on %s",
            built,
            identity,
        )
        return False
    kernel, binding = _LIBRARIES
    _load_libraries((_DIRECTORY / kernel, _DIRECTORY / binding), manifest["sha256"], operators)
    # Publish the entire set at once under the registration lock. Bind each
    # exact overload so later namespace additions cannot extend a partial build.
    _VERIFIED_OPS = MappingProxyType({name: getattr(torch.ops.dcp8_fused, name).default for name in operators})
    logger.info("Registered packaged DCP8 operators %s", sorted(operators))
    return True


@cache
def _load_device(index: int) -> bool:
    soc = torch.npu.get_device_name(index)
    if soc not in ("Ascend910_9382", "Ascend910_9391"):
        return False
    with _REGISTRATION:
        return _load_once(soc)


def load_for_worker(device: torch.device) -> bool:
    """Load once on the selected worker device. The caller validates the layout."""
    if device.type != "npu" or device.index is None or torch.npu.current_device() != device.index:
        return False
    return _load_device(device.index)
