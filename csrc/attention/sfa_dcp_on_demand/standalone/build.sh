#!/usr/bin/env bash
# Run once in the target environment before launching workers.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
build=${1:?expected temporary build directory}
mkdir -p "$build"
cd "$build"
build=$PWD
shift
for option in "$@"; do
    if [[ ! "$option" =~ ^-DDCP8_BUILD_(SCATTER|PACK|MARK|SLOTS)=(ON|OFF)$ ]]; then
        echo "Unsupported operator selection: $option" >&2
        exit 1
    fi
done
cmake_bin=$(command -v cmake || command -v cmake3 || true)
[[ -x $cmake_bin ]] || { echo "No cmake or cmake3 in the selected image" >&2; exit 1; }
"$cmake_bin" --version
toolkit=
for candidate in "${ASCEND_HOME_PATH:-}" "${ASCEND_TOOLKIT_HOME:-}" "${ASCEND_CANN_PACKAGE_PATH:-}" \
    /usr/local/Ascend/cann /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/latest; do
    [[ -n $candidate ]] || continue
    for subdir in tools/tikcpp/ascendc_kernel_cmake compiler/tikcpp/ascendc_kernel_cmake \
        ascendc_devkit/tikcpp/samples/cmake; do
        if [[ -f "$candidate/$subdir/ascendc.cmake" ]]; then
            toolkit=$candidate
            ascendc_dir=$(dirname "$(readlink -f "$candidate/$subdir/ascendc.cmake")")
            break 2
        fi
    done
done
if [[ ! $toolkit ]]; then
    echo "Missing AscendC CMake module. ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-}, ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME:-}" >&2
    exit 1
fi
export ASCEND_HOME_PATH="$toolkit"
python - "$src" <<'PY'
import json
import os
import runpy
import sys
import sysconfig
from pathlib import Path
import torch
import torch_npu

soc = os.environ.get("DCP8_BUILD_SOC")
if soc is None:
    soc = torch.npu.get_device_name(0)
print(f"NPU build target={soc} torch={torch.__version__} torch_npu={torch_npu.__version__}")
# The op also checks aclrtGetSocName on each worker before its first launch.
if soc not in ("Ascend910_9382", "Ascend910_9391"):
    raise RuntimeError(f"Expected Ascend910_9382 or Ascend910_9391, got {soc}")
torch_dir = Path(torch.__file__).resolve().parent
npu_dir = Path(torch_npu.__file__).resolve().parent
include_dir = Path(sysconfig.get_path("include"))
for file in (torch_dir / "include/torch/library.h", npu_dir / "include/torch_npu/csrc/framework/OpCommand.h",
             include_dir / "Python.h"):
    if not file.is_file():
        raise FileNotFoundError(file)
args = [f"-DTORCH_PATH={torch_dir}", f"-DTORCH_NPU_PATH={npu_dir}", f"-DPYTHON_INCLUDE_PATH={include_dir}",
        f"-DTORCH_ABI={int(torch.compiled_with_cxx11_abi())}", f"-DSOC_VERSION={soc}"]
Path("torch_args").write_text("\n".join(args) + "\n")
root = Path(sys.argv[1]).parents[3]
loader = root / "vllm_ascend/attention/context_parallel/dcp8_fused.py"
identity = runpy.run_path(str(loader))["runtime_identity"](
    soc, build_acl=Path(os.environ["ASCEND_HOME_PATH"]) / "lib64/libascendcl.so"
)
print(f"DCP8 build identity={identity}")
Path("runtime.json").write_text(json.dumps(identity, sort_keys=True) + "\n")
PY
mapfile -t torch_args <torch_args
(
    # CANN 9.3 imports sibling Python modules from extract_src_template.py.
    # Keep the relaxed script lookup local to CMake and its subprocesses.
    unset PYTHONSAFEPATH
    cann_util=
    for module_dir in "$ascendc_dir" "$toolkit/$subdir" "$toolkit/aarch64-linux/tikcpp/ascendc_kernel_cmake"; do
        util="$module_dir/legacy_modules/util"
        if [[ -f "$util/extract_src_template.py" ]]; then
            cann_util=$(readlink -f "$util")
            export PYTHONPATH="$cann_util${PYTHONPATH:+:$PYTHONPATH}"
            echo "AscendC build-only Python utilities: $cann_util"
            break
        fi
    done
    [[ -n $cann_util ]] || { echo "No CANN legacy_modules/util under $ascendc_dir" >&2; exit 1; }
    python - "$cann_util" <<'PY'
import importlib.util
import sys
from pathlib import Path

print(f"AscendC Python executable={sys.executable} sys.path={sys.path}", flush=True)
spec = importlib.util.find_spec("host_stub_util")
if spec is None or spec.origin is None:
    raise ModuleNotFoundError(f"CANN host_stub_util unavailable under {sys.argv[1]}")
module_file = Path(spec.origin).resolve()
print(f"AscendC host_stub_util={module_file}", flush=True)
if not module_file.is_relative_to(Path(sys.argv[1]).resolve()):
    raise ImportError(f"Refusing host_stub_util outside the selected CANN utilities: {module_file}")
from host_stub_util import ArgumentError, ExtractError
PY
    "$cmake_bin" -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH="$toolkit" \
        -DCMAKE_INSTALL_PREFIX="$build/out" -DDCP8_BUILD_SCATTER=ON -DDCP8_BUILD_PACK=OFF \
        -DDCP8_BUILD_MARK=OFF -DDCP8_BUILD_SLOTS=OFF "${torch_args[@]}" "$@"
    "$cmake_bin" --build "$build" --parallel 4 --target dcp8_fused
)
for library in lib/libdcp8_kernel.so libdcp8_fused.so; do
    [[ -s "$build/$library" ]] || { echo "Missing $library" >&2; exit 1; }
done
