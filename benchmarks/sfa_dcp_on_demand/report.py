# SPDX-License-Identifier: Apache-2.0
"""离线汇总同一构建的 DCP8 串行 ABBA 测量。只需 Python 3.9+ 标准库。

python3 -B report.py --out summary out/runs/{short,long}/result.json
可加 --build 指定预期的完整构建摘要。输出 report.md 和 cases.csv。
"""
import argparse
import csv
import json
import math
import statistics
import string
from pathlib import Path

ARMS = ("baseline", "candidate")
CLOCKS = ("wall", "event")
PLANS = ("plan", "plan_cached")
PARTS = ("mark", "prefix_readback", "slots", "post_max", "mark_native")
STAGES = PLANS + PARTS
KERNEL = "libdcp8_kernel.so"
EXACT = (
    "mask_and_sentinel",
    "prefix",
    "owner_counts",
    "all_rank_slots_with_padding",
    "input_unchanged",
    "cached_all_rank_slots_with_padding",
    "cached_bounds_reused",
    "post_max_exact",
)
HASHES = ("topk_sha256", "ids_sha256", "mask_sha256", "local_sha256", "dest_sha256")

_HEX_CHARS = frozenset("0123456789abcdef")
_TAG_FIRST_CHARS = frozenset(string.ascii_letters + string.digits)
_TAG_REST_CHARS = frozenset(string.ascii_letters + string.digits + "._-")
_CASE_CHARS = frozenset(string.ascii_letters + string.digits + "_")


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _is_valid_tag(value) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 80
        and value[0] in _TAG_FIRST_CHARS
        and all(ch in _TAG_REST_CHARS for ch in value[1:])
    )


def _is_valid_case(value) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 64 and all(ch in _CASE_CHARS for ch in value)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_run(run):
    opt, manifests = run["options"], run["manifests"]
    require(
        run["complete"] is True and opt["phase"] == "run" and _is_sha256(run["build"]),
        "需要完整 run 结果及构建摘要",
    )
    require(_is_valid_tag(opt["tag"]), "运行标签无效")
    require(
        opt["passes"] == 2
        and run["execution_order"] == [*ARMS, *reversed(ARMS)]
        and all(type(opt[k]) is int and opt[k] > 0 for k in ("warmup", "rounds")),
        "需要完整 ABBA 采样",
    )
    require(
        run["communication"] is False
        and run["reduce_mask"] == "identity, no HCCL"
        and run["logical_device"] == run["measured_rank"] == 0
        and run["simulated_ranks"] == run["owners"] == 8
        and run["units"] == "ms"
        and run["seed"] == 8980101
        and run["page"] == 128
        and run["width"] == 2048
        and run["query_cache"] == {"plan": False, "plan_cached": True},
        "单卡测量口径不匹配",
    )
    require(
        set(manifests) == set(ARMS) and manifests["baseline"]["runtime"] == manifests["candidate"]["runtime"],
        "两版运行环境不一致",
    )
    for arm, manifest in manifests.items():
        require(
            manifest["schema"] == 1
            and manifest["runtime"]["soc"] == "Ascend910_9382"
            and sorted(manifest["operators"]) == ["mark_", "pack_", "scatter_", "slots_"]
            and set(manifest["sha256"]) == {KERNEL, "libdcp8_fused.so"}
            and all(_is_sha256(x) for x in manifest["sha256"].values()),
            f"{arm} 插件清单无效",
        )
    require(
        manifests["baseline"]["sha256"][KERNEL] != manifests["candidate"]["sha256"][KERNEL],
        "两版内核摘要相同",
    )
    names = [row["case"] for row in run["rows"]]
    require(
        names
        and names == run["expected_cases"]
        and len(set(names)) == len(names)
        and all(_is_valid_case(n) for n in names)
        and (not opt["case"] or sorted(names) == sorted(opt["case"])),
        "用例清单有遗漏、重复或错序",
    )
    require(
        ("nativehf01" in names) == (opt["real"] and (not opt["case"] or "nativehf01" in opt["case"])),
        "真实捕获开关与用例不符",
    )


def validate_case(row):
    h, q, stats = row["histories"], row["queries"], row["stats"]
    require(
        len(h) == len(q) == row["batch"] > 0
        and sum(q) == row["q_total"]
        and all(type(v) is int and v > 0 for v in h + q)
        and row["H"] == (h[0] if len(set(h)) == 1 else None)
        and row["Q"] == (q[0] if len(set(q)) == 1 else None)
        and row["distribution"] in ("uniform", "hot", "random35", "padded", "empty", "real")
        and (row["distribution"] == "real") == (row["case"] == "nativehf01")
        and 0 <= row["shared_pages_per_owner"] * 1024 <= min(h)
        and max(a + b for a, b in zip(h, q)) <= row["table_cols"] * 128,
        "形状或分布不一致",
    )
    require(
        all(_is_sha256(stats[k]) for k in (*HASHES, "table_sha256"))
        and len(stats["owner_counts"]) == 8
        and sum(stats["owner_counts"]) == stats["physical"]
        and 0 <= stats["physical"] <= stats["logical"] <= sum(h) + sum(q)
        and math.isclose(stats["ratio"], stats["logical"] / (sum(h) + sum(q))),
        "参考摘要或覆盖率不一致",
    )
    transfer = row["case"] == "shared_tails"
    calls = dict(mark_=8, slots_=8)
    for arm, tile, dtype in (("baseline", 128, "torch.int32"), ("candidate", 2048, "torch.int8")):
        check = row[arm]["checks"]
        require(
            all(check[k] is True for k in EXACT) and check["bf16_wire_and_hits_bitwise"] is transfer,
            f"{arm} 精度检查不完整",
        )
        require(
            check["tile_rows"] == tile
            and check["slots_mask_dtype"] == dtype
            and check["dispatch"] == (dict(calls, pack_=8, scatter_=1) if transfer else calls)
            and check["cached_dispatch"] == calls
            and check["post_max_dispatch"] == {"slots_": 1},
            f"{arm} 算子调用不匹配",
        )


def validate_times(row, rounds):
    for clock in CLOCKS:
        for stage in STAGES:
            for arm in ARMS:
                data = row[arm][clock][stage]
                values = data["samples_ms"]
                name = f"{arm}.{clock}.{stage}"
                require(
                    len(values) == 2 * rounds
                    and all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in values),
                    f"{name} 样本缺失或无效",
                )
                # The two processes contribute equal-sized blocks in acquisition order.
                p50 = statistics.median(values)
                p90 = statistics.quantiles(values, n=10, method="inclusive")[-1]
                passes = data["pass_p50_ms"]
                require(
                    math.isclose(data["p50_ms"], p50)
                    and math.isclose(data["p90_ms"], p90)
                    and len(passes) == 2
                    and math.isclose(passes[0], statistics.median(values[:rounds]))
                    and math.isclose(passes[1], statistics.median(values[rounds:])),
                    f"{name} 分位数不符",
                )
            a, b = [row[arm][clock][stage]["p50_ms"] for arm in ARMS]
            require(math.isclose(row["speedup"][clock][stage], a / b), f"{clock}.{stage} 加速比不符")


def read_runs(paths, build=None):
    runs, cases, long_inputs = {}, {}, {}
    for path in paths:
        case = ""
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
            validate_run(run)
            if build is None:
                build = run["build"]
            require(run["build"] == build, "构建摘要不符，请分开输出")
            if runs:
                first = next(iter(runs.values()))
                require(
                    run["manifests"] == first["manifests"] and run["numpy_version"] == first["numpy_version"],
                    "插件清单或 NumPy 版本不同，请分开输出",
                )
            tag = run["options"]["tag"]
            require(tag not in runs, f"重复的运行标签 {tag}")
            for row in run["rows"]:
                case = row["case"]
                validate_case(row)
                validate_times(row, run["options"]["rounds"])
                inputs = {k: v for k, v in row.items() if k not in (*ARMS, "speedup")}
                require(inputs == cases.setdefault(case, inputs), "同名用例的输入或参考结果改变")
                if case in ("long_query", "long_query_328", "long_query_4104"):
                    for k in (*HASHES, "owner_counts"):
                        value = row["stats"][k]
                        require(value == long_inputs.setdefault(k, value), f"变宽页表改变了 {k}")
            runs[tag] = run
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{path} {case} {error}") from error
    return runs


def csv_row(run, row):
    opt, stats = run["options"], row["stats"]
    result = dict(
        run_tag=opt["tag"],
        build=run["build"],
        warmup=opt["warmup"],
        rounds_per_pass=opt["rounds"],
        samples_per_arm_clock=2 * opt["rounds"],
        measured_rank=0,
        communication=False,
        case=row["case"],
        BS=row["batch"],
        H=row["H"],
        Q=row["Q"],
        q_total=row["q_total"],
        histories=json.dumps(row["histories"]),
        queries=json.dumps(row["queries"]),
        distribution=row["distribution"],
        table_cols=row["table_cols"],
        shared_pages_per_owner=row["shared_pages_per_owner"],
        logical_coverage_ratio=stats["ratio"],
        logical_hits=stats["logical"],
        physical_hits=stats["physical"],
        baseline_exact=True,
        candidate_exact=True,
        bf16_wire_and_hits="exact" if row["case"] == "shared_tails" else "not_tested",
    )
    for stage in STAGES:
        for clock in CLOCKS:
            prefix = f"{stage}_{clock}"
            for arm in ARMS:
                data = row[arm][clock][stage]
                for metric in ("p50_ms", "p90_ms"):
                    result[f"{prefix}_{arm}_{metric}"] = data[metric]
                for n, value in enumerate(data["pass_p50_ms"], 1):
                    result[f"{prefix}_{arm}_pass{n}_p50_ms"] = value
            result[f"{prefix}_p50_speedup"] = row["speedup"][clock][stage]
    return result


def table(lines, header):
    lines.extend(["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])


def cells(lines, *values):
    lines.append("| " + " | ".join(map(str, values)) + " |")


def lengths(values):
    return str(values[0]) if len(set(values)) == 1 else ", ".join(map(str, values))


def preview(row, stage):
    a, b = [row[arm]["wall"][stage]["p50_ms"] for arm in ARMS]
    return f"{a:.4f} → {b:.4f} ({a / b:.3f}×)"


def markdown(runs):
    first = next(iter(runs.values()))
    lines = [
        "# DCP8 单卡串行建计划",
        "",
        "按运行包约定，A 为基线（baseline，INT32、128 行），B 为候选（candidate，INT8、2048 行）。"
        "主表为同步墙钟 P50，单位 ms，显示 A → B（A/B 倍）。大于 1 表示候选更快。",
        "",
        "每次运行单独统计。四个独立进程按 A1、B1、B2、A2 执行。"
        "每版合并两次进程的原始样本求分位数。wall 计至同步完成，event 另行测量流上耗时，可能含排队和主机等待。"
        "两轮快慢方向不一致时需留意波动。",
        "",
        "单卡只计 rank 0，MAX 使用恒等操作，无 HCCL。未测模型推理或多卡端到端时延。"
        "K=2048，每页 128 行。H 和 Q 为每个请求的历史与查询 token 数，混合批次按请求顺序列出。"
        "覆盖率为逐请求去重后的逻辑命中数除以 Σ(H+Q)。",
        "",
        "精度通过表示两版的记录均确认 mask 和哨兵、前缀、owner 计数、8 个模拟 rank 的槽位与填充、"
        "缓存复用、post_max 和算子调用与预期相符。仅 shared_tails 额外逐位核对 BF16 发送内容和命中位置。"
        "真实用例仅复用 rank 0 的 TopK，页表与本地字典由脚本生成。离线报告核对结果记录与样本，未重新执行算子。",
        "",
        "plan 重新计算查询边界，plan_cached 复用预填边界，两者均重建计划。"
        "mark 经 provider 标记，mark_native 直接调用插件。prefix_readback 含前缀、计数回读与容量计算，"
        "slots 使用已就绪的前缀。post_max 从已就绪的 INT8 mask 连续执行前缀、回读与槽位生成。"
        "**各阶段独立测量且范围有重叠，不能相加推断整段时延。**",
        "",
        f"- 构建 `{first['build']}`，NumPy `{first['numpy_version']}`",
    ]
    for arm in ARMS:
        lines.append(f"- {arm} 内核 SHA-256 `{first['manifests'][arm]['sha256'][KERNEL]}`")
    for tag, run in runs.items():
        opt = run["options"]
        rows = sorted(run["rows"], key=lambda r: (r["batch"], r["histories"], r["queries"], r["table_cols"]))
        lines.extend(
            [
                "",
                f"## 运行 `{tag}` · {len(rows)} 个用例",
                "",
                f"每阶段、每种计时每进程预热 {opt['warmup']} 次，采样 {opt['rounds']} 次，"
                f"每版合并 {2 * opt['rounds']} 个样本。",
                "",
                "### 整段墙钟 P50（ms）",
            ]
        )
        table(lines, ("case", "BS", "H", "Q", "ΣQ", "分布", "table_cols", "共享页/owner", "覆盖率", *PLANS, "精度"))
        for row in rows:
            cells(
                lines,
                row["case"],
                row["batch"],
                lengths(row["histories"]),
                lengths(row["queries"]),
                row["q_total"],
                row["distribution"],
                row["table_cols"],
                row["shared_pages_per_owner"],
                f"{row['stats']['ratio']:.3%}",
                *(preview(row, s) for s in PLANS),
                "通过",
            )
        lines.extend(["", "### 分段墙钟 P50（ms）"])
        table(lines, ("case", *PARTS))
        for row in rows:
            cells(lines, row["case"], *(preview(row, s) for s in PARTS))
        lines.extend(["", "### 各用例分位数与进程中位数（ms）"])
        for row in rows:
            lines.extend(["", f"#### `{row['case']}`"])
            table(lines, ("时钟", "阶段", "P50 A → B", "P50 A/B", "P90 A → B", "P50 A1 / A2", "P50 B1 / B2"))
            for clock in CLOCKS:
                for stage in STAGES:
                    a, b = [row[arm][clock][stage] for arm in ARMS]
                    passes = [" / ".join(f"{x:.5f}" for x in d["pass_p50_ms"]) for d in (a, b)]
                    cells(
                        lines,
                        clock,
                        stage,
                        f"{a['p50_ms']:.5f} → {b['p50_ms']:.5f}",
                        f"{row['speedup'][clock][stage]:.3f}×",
                        f"{a['p90_ms']:.5f} → {b['p90_ms']:.5f}",
                        *passes,
                    )
    return "\n".join(lines) + "\n"


def write_report(paths, out, build=None):
    runs = read_runs(paths, build)
    report = markdown(runs)
    records = [csv_row(run, row) for run in runs.values() for row in run["rows"]]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cases.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (out / "report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+", help="一个或多个已发布的 result.json")
    parser.add_argument("--out", type=Path, required=True, help="报告目录")
    parser.add_argument("--build", help="预期的构建摘要")
    args = parser.parse_args()
    try:
        write_report(args.results, args.out, args.build)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
