# Optional Ascend C operators for SFA DCP prefill

These operators accelerate selected stages of the [on-demand KV transfer](../../../../vllm_ascend/ops/triton/docs/sfa_on_demand.md). The regular vLLM Ascend build leaves them out. This directory has its own CMake project under `standalone/`, outside the attention operator discovery paths. Run the commands below from the repository root in a configured Linux Ascend environment.

Enable `--additional-config '{"sfa_dcp_on_demand_kv": true}'` on all ranks to use the on-demand protocol. The setting is off by default. Eligible indexer layers gather all requested pages asynchronously while computing TopK. The first eligible follower constructs the batch-wide TopK union and exchanges the mask with one INT8 MAX AllReduce. Each follower sends its own selected KV in a single asynchronous AllGather, including at full coverage. The persistent cache stays sharded. Layerwise loading, decode, mixed batches and graph replay keep their existing paths.

## Build and stage

Start with a clean checkout and a fresh build directory per toolchain, SoC and operator set. Use the same torch, torch_npu and CANN environment as the workers, with the CANN Ascend C CMake module and compilers, a C++17 compiler and Python development headers. The default build includes only scatter. This command builds all four operators.

```bash
tools="$PWD/csrc/attention/sfa_dcp_on_demand/standalone"
build=$(mktemp -d)
bash "$tools/build.sh" "$build" \
    -DDCP8_BUILD_PACK=ON -DDCP8_BUILD_MARK=ON -DDCP8_BUILD_SLOTS=ON
python "$tools/stage_plugin.py" "$build"
```

For a scatter-only build, omit all three options. To include only the marker, use a fresh directory and pass `-DDCP8_BUILD_SCATTER=OFF -DDCP8_BUILD_MARK=ON`. At least one operator must be enabled.

The build discovers the SoC on device 0. For an offline build, set `DCP8_BUILD_SOC` to the deployment target, either `Ascend910_9382` or `Ascend910_9391`. Staging still requires a complete runtime identity. Build in a device-enabled environment if driver metadata is missing.

The build records the active operator names in `enabled_ops.txt` and the target identity in `runtime.json`. The staging tool creates a new `$build/package` directory. It copies four Python integration modules for the staged worker check and adds exactly these three runtime files.

```text
vllm_ascend/attention/context_parallel/_dcp8_fused/
    libdcp8_kernel.so
    libdcp8_fused.so
    manifest.json
```

The Python modules in the staging tree are a subset of the checkout. The worker checks require a matching vLLM Ascend installation for the rest of the package, including Triton utilities and native dependencies.

## Single-device checks

Run each check in a fresh process. The first command checks the source checkout before adding the optional libraries. The second uses the staged plugin. The worker probe selects its device, checks eligibility, exercises registration twice and counts actual operator submissions on a non-default stream. It tests fragmented physical pages, shared prefixes, inactive owners, padding and raw Layerwise bytes across eight logical senders. It simulates the mask MAX and KV AllGather locally. It uses no model weights and does not measure eight-device HCCL or model performance.

```bash
python "$tools/check_worker.py" --package "$PWD" --expect-fallback
python "$tools/check_worker.py" --package "$build/package"
```

The following standalone probes explicitly register the selected build. Keep the complete build directory, including `lib/libdcp8_kernel.so`, `runtime.json` and `enabled_ops.txt`. They accept `--library` or the test-only `DCP8_LIBRARY` variable. The production loader always uses the fixed package location. Run only the checks for operators included in your build.

The explicit probes use `stage_plugin.py` to validate the build and expose its declared operators to the loose Python files loaded by these tools. This test mode permits wrapping declared operator packets for instrumentation. It grants no permissions to installed worker modules. Calling `torch.ops.load_library` alone does not enable these wrappers. Run a package check in a separate fresh process.

```bash
library="$build/libdcp8_fused.so"
python "$tools/check_fused.py" --library "$library"
python "$tools/check_pack.py" --library "$library"
python "$tools/check_mark.py" --npu --library "$library" --raw --iters 3
python "$tools/check_mark.py" --npu --library "$library" --cases fallback
python "$tools/check_slots.py" --npu --library "$library" --include-wide --iters 3
```

The [marker](mark_kernel.cpp) chooses one layout per launch within a 192 KiB unified buffer per vector core. The default is INT32 for 1–328 table columns, binary FP16 for 329–384 and a bitmap for 385–6144. For smaller tables with up to 384 columns, the marker also selects a bitmap when `K` is 1024, 2048 or 4096 and `rows * K >= 4 * (blocks + requests - 1) * max(4096, 128 * columns)`. Here `blocks` is the smaller of the query row count and the vector core count, and `requests` is the number of table rows. This shape-based heuristic estimates repeated work. The factor of four still needs validation on target hardware across query lengths and hit distributions.

For those three K values, a bitmap core can check 2048 or 4096 fully visible candidates from its current request against prior hits with `Gather`. It compacts misses with `GatherMask` and applies scalar OR to preserve colliding bits. Request changes, partial rows and other widths use per-row insertion. The marker accepts unsorted candidates and preserves the same visibility and odd partner rules in every layout.

Before expanding the bitmap, the core summarizes each 128-token page in one byte and skips empty groups of 16 pages. It combines eight page writes only when all eight have hits and their compact IDs form an in-range progression with a positive, representable stride. Other groups write individual hit pages. Atomic INT32 MAX merges aliases across requests and cores. Padding beyond the final table column is excluded from writes. An invalid table entry sets the scratch sentinel only if its logical page has a hit.

The default marker checks cover layout boundaries, repeated and all-new candidates, bit collisions, uneven tails across metadata batches, mixed request lengths, shared pages and sentinel handling. Select `--cases filter_narrow filter_slim stripe_owner stripe_tail stripe_limit` to check the smaller bitmap layouts, strided writes, aliases, a partial group and a group ending one page past the dictionary. A full page of negative INT32 values on each side of scratch exposes stray atomic writes of zero or one. The 6145-column fallback case checks the Triton wrapper.

The marker probe reports the binding and mapped kernel digests, actual wrapper submissions and synchronized wall time per call. Wrapper timings include scratch zeroing. With `--raw`, direct calls to `torch.ops.dcp8_fused.mark_` use preallocated scratch cleared before each timed round. The probe verifies the accumulated mask after every round. This option requires `--npu` and positive `--iters` and skips direct calls on unsupported layouts.

The marker and compactor checks also accept `--baseline` pointing to another checkout for wrapper timings. For large marker cases, add `--cases short_full_328 short_full_4104`. Each uses a 512 MiB INT32 TopK tensor for eight requests with 32768 history tokens, 8192 new queries and K 2048. Run these cases one process at a time.

The compactor probe requires a build that supports `tile_rows=2048`. It checks both the six-argument page interface and the INT8 tile interface against independently enumerated slots. Cases include a short final tile, signed INT32 and INT64 page IDs, truncated output, guard regions and empty owners. With `--include-wide`, compact destinations exceed 2²⁴. Timings separate the new prefix (`tile_prefix`), its slot call (`candidate`) and the page-based slot call (`page_prefix_slots`). These are single-device measurements with prepared inputs.

## Create and check a wheel

Use a fresh checkout for each wheel variant to avoid stale build artifacts. After running the source and staged checks above, copy only the plugin directory into the checkout. The package already contains the integration modules. Keep the usual vLLM Ascend native build enabled for a complete installation.

```bash
cp -R "$build/package/vllm_ascend/attention/context_parallel/_dcp8_fused" \
    vllm_ascend/attention/context_parallel/
python -m pip wheel --no-build-isolation --no-deps --wheel-dir "$build/wheels" .
python -m zipfile -l "$build"/wheels/vllm_ascend-*.whl
```

Verify that the wheel contains the two libraries and manifest. Install the wheel in a fresh matching worker environment. Run the probe outside the checkout so it imports the installed package.

```bash
python -m pip install --no-deps "$build"/wheels/vllm_ascend-*.whl
(cd "$build" && python "$tools/check_worker.py")
(cd "$build" && python "$tools/check_installed_dispatch.py" --device npu:0)
```

The second probe requires the installed wheel, vLLM and a supported NPU. It runs the installed `AscendSFADCPImpl` cache-write and gather hooks without manually registering DCP8 operators or selecting a provider. It injects projected KV and TopK and skips model initialization. It checks full pages for the indexer, one shared mask MAX, two follower AllGathers, fresh selected KV bytes and successful dispatcher submissions. Seven peers and all collectives are simulated on one device. Use separate multi-device and model tests for HCCL and inference.

To build without the optional plugin, omit the entire `_dcp8_fused` directory and follow the regular wheel procedure. An incomplete staged directory fails packaging. Restart all workers when changing builds.

## Worker behavior

The first eligible follower checks DCP size eight, the selected NPU, block size 128, INT32 TopK with K from 1 to 4096 and two BF16 fields of widths 512 and 64 with one head and unit feature stride. The [worker loader](../../../../vllm_ascend/attention/context_parallel/dcp8_fused.py) recognizes Ascend910_9382 and Ascend910_9391 and CANN 9.1.x and 9.3.x. It matches the exact SoC, torch and torch_npu version strings, torch C++ ABI, CANN version, SHA256 of the mapped ACL runtime and driver version. If driver metadata is absent, it compares the mapped HAL library digest. Build for the specific deployment environment.

An absent plugin or an unsupported runtime leaves the on-demand route active. A runtime mismatch or unreadable runtime metadata emits a warning. A partial installation, digest mismatch, existing DCP8 library mapping, occupied PyTorch namespace, failed load or operator error raises an exception. Start each process with one plugin build and no manually preloaded DCP8 libraries. The loader uses Linux `/proc/self/maps` to check the exact paths, device numbers and inodes of both mapped libraries and verifies their SHA256 against the packaged manifest. These checks occur only during registration. The manifest detects mismatched files and assumes a trusted installation.

The generic KV helpers default to `use_fused=False`. The worker opts in after checking eligibility and loading the plugin. If the current device differs from the TopK device, the worker uses the PyTorch planner with the same mask MAX and KV AllGather protocol.

After successful registration the worker saves the verified default PyTorch overloads in a read-only mapping. Both planner and transfer wrappers use this fixed set without repeating dispatcher queries. If a scatter-only worker later sees additional operators in the same namespace, mark, slots and pack continue to use their normal fallbacks. Start a fresh worker to change the operator set. The process must keep its registered kernels intact. Replacing a dispatch implementation for an existing schema or unloading a plugin in a running worker is unsupported.

Each stage checks its layout separately. The packer accepts aligned Layerwise page gaps, separate pitches and nonzero storage offsets. It requires dense rows and 32-byte payload and page-pitch alignment. Other page layouts use PyTorch packing. Scatter requires aligned ND tensors and INT32 global slots. The fallback uses SK or index-copy. Mark and slots require a Triton-capable planner. The marker accepts at most 6144 table columns. Ordinary Triton wrappers stay independent of these registrations.

On eligible DCP8 workers, `binary_tile_prefix` sums the reduced INT8 mask in groups of up to 2048 rows per owner and computes an inclusive INT32 prefix. The final group can contain any number of whole 128-row pages. The planner passes the same INT8 mask to `slots_(mask, prefix, ids, rank, local, dest, 2048)`. The six-argument call still accepts an INT32 mask and the inclusive page prefix. Workers using a verified older six-argument plugin retain the page-based path.

## CPU checks

These checks use CPU tensors and simulated device metadata, mappings and collectives. The operator oracles can run without CANN or torch_npu.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -B -m pytest --noconftest -p no:cacheprovider -q \
    tests/ut/attention/test_dcp8_fused.py \
    tests/ut/attention/test_sfa_dcp_fused_dispatch.py \
    tests/ut/attention/test_sfa_dcp_on_demand.py
python "$tools/check_mark.py"
python "$tools/check_slots.py" --include-wide
```
