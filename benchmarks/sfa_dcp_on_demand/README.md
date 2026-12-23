# DCP8 On-Demand Planner Benchmarks and Standalone Checks

`benchmarks/sfa_dcp_on_demand/` provides CPU reference fixtures, single-device ABBA comparison harnesses, 8-rank HCCL correctness checks, and offline report generation for the packaged DCP8 on-demand planners (`baseline` vs `candidate`).

## Contents

| File | Purpose |
| --- | --- |
| [fixtures.py](fixtures.py) | Deterministic synthetic TopK generators, compact page tables, CPU reference planner, double-check oracle, and optional capture replay |
| [benchmark.py](benchmark.py) | CPU oracle runner (`cpu`), standalone probe & legacy 6-argument plugin checks (`check`, `legacy`), and single-NPU serial ABBA timing/correctness harness (`run`, `worker`) |
| [hccl.py](hccl.py) | Eight-rank HCCL correctness verification covering pre-MAX/post-MAX masks, `mark_`/`slots_` dispatch, rank agreement, and `shared_tails` BF16 bit-exact wire + scatter |
| [report.py](report.py) | Offline validator and summary generator producing `report.md` and `cases.csv` from one or more `result.json` outputs |

Companion NumPy/stdlib unit tests live under `tests/ut/attention/`:
- [test_sfa_dcp_plan_matrix.py](../../tests/ut/attention/test_sfa_dcp_plan_matrix.py)
- [test_sfa_dcp_plan_report.py](../../tests/ut/attention/test_sfa_dcp_plan_report.py)

## Environment variables

### Device runs (`benchmark.py` non-`cpu` modes and `hccl.py`)

Device phases require packaged `baseline` and `candidate` directories under `PLAN_PACKAGE` (with `identity.json`) and an Ascend NPU environment matching `DCP8_BUILD_SOC`:

- `PLAN_PHASE`: must match the active phase (`check`, `run`, or `hccl`).
- `PLAN_PACKAGE`: path to the directory containing `identity.json`, `baseline/`, and `candidate/`.
- `PLAN_OPTIONS`: JSON configuration string (for example `{"phase": "run", "tag": "trial", "real": false, "case": [], "passes": 2, "warmup": 1, "rounds": 3}`). `passes=2` is required by `report.py` for ABBA validation; if `"phase"` is omitted, `benchmark.py` / `hccl.py` populates it from the active phase.
- `PLAN_BUILD`: 64-character lowercase hexadecimal SHA-256 build digest (`[0-9a-f]{64}`) required for `check`, `run`, and `hccl` result publication and validated by `report.py`.
- `DCP8_BUILD_SOC`: expected NPU device name (e.g. `Ascend910_9382`).
- `PLAN_OUTPUT`: optional output JSON path (defaults to `result.json` in the current working directory).

### 8-rank HCCL checks (`hccl.py`)

Launch eight local ranks with `torchrun --standalone --nproc-per-node=8`:

- `RANK`, `LOCAL_RANK`, `WORLD_SIZE=8`, `LOCAL_WORLD_SIZE=8`, `MASTER_ADDR` (defaults to `127.0.0.1`), `MASTER_PORT`.
- Optional HCCL / cache overrides: `HCCL_IF_IP`, `HCCL_SOCKET_IFNAME`, `TRITON_CACHE_DIR`, `ASCEND_CACHE_PATH` (per-rank subdirectories are created when set).

### Optional capture replay (`fixtures.py`)

Synthetic workloads work without external files. When `real=True` is requested:

- `DCP8_CAPTURE_DIR`: canonical absolute path (without symbolic links, as `fixtures.py` enforces `resolve(strict=True) == path`) to the directory holding the captured TopK input and receipt files (or pass `capture_dir=...` to `generate()`).
- `DCP8_CAPTURE_SHA256`: optional expected SHA-256 hex digest for the captured `topk.i32` array.
- `DCP8_CAPTURE_OWNER_COUNTS`: optional expected 8-rank owner counts (JSON array or comma-separated integers).

## CPU checks and offline reports

CPU reference matrix check:

```bash
python3 -B benchmarks/sfa_dcp_on_demand/benchmark.py cpu
```

Unit tests:

```bash
python3 -B -m unittest tests/ut/attention/test_sfa_dcp_plan_matrix.py tests/ut/attention/test_sfa_dcp_plan_report.py -v
```

Offline summary generation:

```bash
python3 -B benchmarks/sfa_dcp_on_demand/report.py --out summary path/to/result.json
```

> **Note:** CPU unit checks and Ascend NPU / HCCL device validation are tracked separately and were not run as part of preparing this draft branch.
