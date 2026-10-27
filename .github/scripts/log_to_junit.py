#!/usr/bin/env python3
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""log_to_junit.py — 把单测日志解析成 GitLab CI 可展示的 JUnit 报告。

支持自动识别三种日志格式（TransformerEngine 夜间单测产物，也兼容其它同类日志）：

1. CTest / GoogleTest          如 L0_cppunittest.log
   每行 ``N/M Test #K: 用例 ...***Passed|Failed|Skipped|Timeout X.XX sec``
2. pytest 逐用例 verbose 格式  如 L0_pytorch_debug_unittest.log、L1_pytorch_distributed_unittest.log
   ``path/to/test_x.py::test_name[param] PASSED|FAILED|SKIPPED ...``
3. pytest 点阵进度格式          如 L0_pytorch_unittest.log
   只有 ``collected N items`` + 汇总行 ``N passed, M failed, K skipped in T``，
   失败用例名来自 ``short test summary info`` 块

用法::

    # 解析单个/多个日志
    python3 log_to_junit.py L0_cppunittest.log L0_pytorch_unittest.log

    # 解析某个目录下所有 *.log（递归），输出到 junit/ 目录
    python3 log_to_junit.py -o junit/ .

    # 通配符
    python3 log_to_junit.py 'L*.log'

每个输入日志生成一个 ``<日志名>.junit.xml``。

GitLab CI 里配合 artifacts 使用（junit 报告即使失败也会上传展示）::

    test:
      script:
        - python3 log_to_junit.py -o junit/ .
      artifacts:
        when: always
        reports:
          junit: junit/*.junit.xml

退出码: 只要存在失败用例就返回 1（方便 CI 判失败），全部通过返回 0；
--no-exit-fail 可强制返回 0。
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_ANSI_RE = re.compile(r"\x1B\[[0-9;]*[mK]")

# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #

STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"
STATUS_ERROR = "error"


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    # 二进制/异常字节用 replace 兜底，不中断解析
    return strip_ansi(raw.decode("utf-8", errors="replace"))


def _split_node_id(node_id: str) -> tuple[str, str]:
    """把 ``pytorch/test_x.py::Class::test[param]`` 拆成 (classname, name)。

    classname 用点号路径，name 保留 ``::`` 之后的完整部分，便于 GitLab 分组。
    """
    node_id = node_id.strip()
    if "::" in node_id:
        module, _, rest = node_id.partition("::")
        classname = module.replace("/", ".").removesuffix(".py")
        return classname, rest
    return "", node_id


def _detail_status(status: str) -> str:
    s = status.lower()
    if s in ("ok", "passed", "pass", "xpass") or s.startswith("subpassed"):
        return STATUS_PASSED
    if s.startswith("skip") or s == "xfail":
        return STATUS_SKIPPED
    if s == "error":
        return STATUS_ERROR
    return STATUS_FAILED


# --------------------------------------------------------------------------- #
# CTest / GoogleTest 解析
# --------------------------------------------------------------------------- #

_CTEST_LINE_RE = re.compile(
    r"^\s*\d+/\d+\s+Test\s+#\d+:\s+(?P<name>.*)\s+\.{2,}\s*\*{0,3}"
    r"(?P<status>Passed|Failed|Skipped|Timeout|SEGFAULT|Subprocess\s+aborted)"
    r"\s+(?P<time>\d+(?:\.\d+)?)\s*sec\s*$",
    re.IGNORECASE,
)

# 形如 ``96% tests passed, 333 tests failed out of 8330``
_CTEST_SUMMARY_RE = re.compile(
    r"(?P<rate>[\d.]+)%\s+tests\s+passed,\s+(?P<failed>\d+)\s+tests\s+failed\s+out\s+of\s+(?P<total>\d+)",
    re.IGNORECASE,
)

# 行首形如 ``   1/8330 Test    #4: `` 用于判断是否为 ctest 日志
_CTEST_PROBE_RE = re.compile(r"^\s*\d+/\d+\s+Test\s+#\d+:\s+\S", re.MULTILINE)


def _split_ctest_name(full: str) -> tuple[str, str]:
    """拆 ctest 用例名。

    - ``OperatorTest/CastTestSuite.TestCastTranspose/params``
      -> classname ``OperatorTest.CastTestSuite``, name ``TestCastTranspose/params``
    - ``UtilTest.NVRTC`` -> classname ``UtilTest``, name ``NVRTC``
    """
    full = re.sub(r"\s*#\s*GetParam\(\)\s*=.*$", "", full).strip()
    program, sep, rest = full.partition("/")
    if not sep:
        classname, dot, name = full.rpartition(".")
        return (classname or "ctest", name) if dot else ("ctest", full)
    classname, dot, name = rest.partition(".")
    if not dot:
        return program, rest
    return f"{program}.{classname}", name


def parse_ctest(text: str) -> list[dict]:
    """返回按 gtest 程序分组的 suite 列表。"""
    groups: dict[str, dict] = {}
    for line in text.splitlines():
        m = _CTEST_LINE_RE.match(line)
        if not m:
            continue
        full = m.group("name").strip()
        status = m.group("status")
        try:
            secs = float(m.group("time"))
        except ValueError:
            secs = 0.0
        if status.lower() == "passed":
            st = STATUS_PASSED
        elif status.lower() == "skipped":
            st = STATUS_SKIPPED
        else:
            st = STATUS_FAILED
        classname, name = _split_ctest_name(full)
        # 分组：带斜杠的取 gtest 程序名（如 OperatorTest），不带斜杠的取类名
        program = full.partition("/")[0] if "/" in full else (classname or "ctest")
        group = groups.setdefault(
            program,
            {"name": program, "tests": 0, "failed": 0, "skipped": 0,
             "errors": 0, "time": 0.0, "cases": []},
        )
        group["tests"] += 1
        group["time"] += secs
        case = {
            "classname": classname,
            "name": name,
            "status": st,
            "time": secs,
            "message": "",
            "details": "",
        }
        if st == STATUS_FAILED:
            group["failed"] += 1
            case["message"] = f"CTest 状态: {status}"
            case["details"] = case["message"]
        elif st == STATUS_SKIPPED:
            group["skipped"] += 1
        group["cases"].append(case)

    if not groups:
        return []
    # 按汇总行校验总失败数（日志被截断时以解析结果为准）
    m = _CTEST_SUMMARY_RE.search(text)
    if m:
        total_failed = int(m.group("failed"))
        actual_failed = sum(g["failed"] for g in groups.values())
        if total_failed > actual_failed:
            # 汇总行有失败而逐行没抓到：补一条占位失败用例，避免 GitLab 数字对不上
            groups.setdefault("(未解析的失败用例)", {
                "name": "(未解析的失败用例)", "tests": 0, "failed": 0,
                "skipped": 0, "errors": 0, "time": 0.0, "cases": [],
            })
            groups["(未解析的失败用例)"]["failed"] += total_failed - actual_failed
            groups["(未解析的失败用例)"]["tests"] += total_failed - actual_failed
    return list(groups.values())


# --------------------------------------------------------------------------- #
# pytest 解析
# --------------------------------------------------------------------------- #

_SESSION_SPLIT_RE = re.compile(
    r"^=+\s*test session starts\s*=+", re.IGNORECASE | re.MULTILINE
)

# pytest 逐用例输出。先试「状态在行首」，再试「用例名在前、状态收尾」
# （后者兼容同花行内打印了运行输出再输出 PASSED/FAILED 的情况）。
_VERBOSE_RE = [
    re.compile(
        r"(?:\[[^\]]+\]\s+\[\s*\d+%\]\s+)?"
        r"(?P<status>PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)\s+(?P<name>.+)$"
    ),
    re.compile(
        r"(?P<name>\S.*?)\s+"
        r"(?P<status>SUBPASSED(?:\[[^\]]+\]|\([^)]*\))?|PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)"
        r"(?:\s+\([^)]*\))?(?:\s+\[\s*\d+%\])?$"
    ),
]

# pytest node_id，如 ``pytorch/distributed/test_comm_gemm_overlap.py::test_x[ALL-GATHER P2P]``。
# 参数括号里可能带空格（``\S+`` 会在空格处截断），所以用方括号分组补上。
_NODE_ID_RE = re.compile(r"\S+\.py::[^\s\[\]]*(?:\[[^\]]*\])?")

# 汇总行，如 ``=== 4 failed, 52 passed, 2 skipped, 2 warnings in 44.36s ===``
_SUMMARY_LINE_RE = re.compile(
    r"^=+[^\S\r\n]+(?P<body>[^=\r\n]*?\b(?:passed|failed|skipped|xfailed|xpassed|errors?)\b"
    r"[^=\r\n]*?)(?:[^\S\r\n]+in[^=\r\n]*)?[^\S\r\n]+=+[^\S\r\n]*$",
    re.IGNORECASE | re.MULTILINE,
)


def _parse_pytest_counts(body: str) -> dict[str, int]:
    counts = {STATUS_PASSED: 0, STATUS_FAILED: 0, STATUS_SKIPPED: 0, STATUS_ERROR: 0}
    for key in ("passed", "xpassed"):
        counts[STATUS_PASSED] += sum(
            int(n) for n in re.findall(rf"(\d+)\s+{key}\b", body, re.IGNORECASE)
        )
    counts[STATUS_SKIPPED] += sum(
        int(n) for n in re.findall(r"(\d+)\s+(?:skipped|xfailed)\b", body, re.IGNORECASE)
    )
    counts[STATUS_FAILED] += sum(
        int(n) for n in re.findall(r"(\d+)\s+failed\b", body, re.IGNORECASE)
    )
    counts[STATUS_ERROR] += sum(
        int(n) for n in re.findall(r"(\d+)\s+errors?\b", body, re.IGNORECASE)
    )
    return counts


def _session_time(block: str) -> float:
    for m in _SUMMARY_LINE_RE.finditer(block):
        tm = re.search(r"\bin\s+(\d+(?:\.\d+)?)s\b", m.group("body"))
        if tm:
            return float(tm.group(1))
    return 0.0


def _failure_reasons(block: str) -> dict[str, str]:
    """抓 FAILURES / ERRORS 区块的用例头与 ``E   ...`` 行，映射 用例名->原因。"""
    reasons: dict[str, str] = {}
    in_failures = False
    current: str | None = None
    error_lines: list[str] = []

    def flush() -> None:
        if current and error_lines:
            reasons[current] = _best_reason(error_lines)

    for raw in block.splitlines():
        line = raw.rstrip()
        if re.match(r"^=+\s*(?:FAILURES|ERRORS)\s*=+$", line, re.IGNORECASE):
            flush()
            in_failures = True
            current = None
            error_lines = []
            continue
        if not in_failures:
            continue
        if re.match(r"^=+\s*short test summary info\s*=+$", line, re.IGNORECASE):
            flush()
            in_failures = False
            current = None
            error_lines = []
            continue
        header = re.match(r"^_+\s*(?P<name>\S.*?\S)\s*_+$", line)
        if header and re.search(r"[A-Za-z0-9]", header.group("name")):
            flush()
            current = header.group("name")
            error_lines = []
            continue
        if current and re.match(r"^E\s+", line):
            error_lines.append(re.sub(r"^E\s+", "", line).strip())
    flush()
    return reasons


def _best_reason(lines: list[str]) -> str:
    meaningful = [ln for ln in lines if ln]
    for ln in reversed(meaningful):
        if re.search(r"(?:[A-Za-z_.]+(?:Error|Exception)|Failed):", ln):
            return ln[:500]
    for ln in meaningful:
        if ln.startswith("assert "):
            return f"Assertion failed: {ln[7:]}"[:500]
    return meaningful[-1][:500] if meaningful else ""


def _split_pytest_summary_line(line: str) -> tuple[str, str]:
    if " - " in line:
        name, reason = line.split(" - ", 1)
        return name.strip(), reason.strip()
    return line.strip(), ""


def _looks_like_ctest(text: str) -> bool:
    # 只要有一条完整的 ctest 用例行就算；或出现 N/M Test 头且带 CTest 汇总/工程头
    return bool(_CTEST_LINE_RE.search(text)) or (
        _CTEST_PROBE_RE.search(text) is not None
        and re.search(r"(?:\d+%\s*tests\s+passed|Test\s+project\b)", text, re.IGNORECASE)
        is not None
    )


def _looks_like_pytest(text: str) -> bool:
    return (
        re.search(r"^=+\s*test session starts\s*=+", text, re.IGNORECASE | re.MULTILINE)
        is not None
        or re.search(r"collected\s+\d+\s+items?", text, re.IGNORECASE) is not None
    )


def parse_pytest(text: str, source: str) -> list[dict]:
    """按 ``test session starts`` 切分成一个个 pytest 运行块，各自生成一个 suite。"""
    markers = list(_SESSION_SPLIT_RE.finditer(text))
    if markers:
        ends = [m.start() for m in markers[1:]] + [len(text)]
        blocks = [text[m.start():e] for m, e in zip(markers, ends)]
    else:
        # 只有 collected 行、没有 session 头的日志：整篇当一个 session
        blocks = [text]
    suites: list[dict] = []

    for idx, block in enumerate(blocks, start=1):
        module = _session_module(block) or f"session-{idx}"
        label = module
        if any(s["name"] == f"{source} / {label}" for s in suites):
            n = sum(1 for s in suites if s["name"].startswith(f"{source} / {module}")) + 1
            label = f"{module} (#{n})"

        suite = {
            "name": f"{source} / {label}",
            "tests": 0, "failed": 0, "skipped": 0, "errors": 0,
            "time": _session_time(block), "cases": [],
        }
        counts = _parse_pytest_counts(
            "\n".join(m.group("body") for m in _SUMMARY_LINE_RE.finditer(block))
        )
        collected = re.search(r"collected\s+(\d+)\s+items?", block, re.IGNORECASE)

        # 短汇总块（``short test summary info``）单独处理，避免其 FAILED 行
        # 被误当成逐用例输出。
        short_parts = re.split(
            r"^=+\s*short test summary info\s*=+$",
            block,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        verbose_text = short_parts[0]
        short_text = short_parts[1] if len(short_parts) > 1 else ""

        verbose_cases: dict[tuple[str, str], dict] = {}
        # pytest 有时把运行输出和状态拆成两行，例如警告独占一行、下一行才是
        # ``PASSED``。用 pending_name 把 node_id 和下一行的状态拼起来。
        pending_name: str | None = None
        for line in verbose_text.splitlines():
            line = line.strip()
            pm = _NODE_ID_RE.match(line)
            if pm:
                pending_name = pm.group(0)
            case = _match_verbose_line(line)
            if case:
                key = (case["node_id"], case["status"])
                if key not in verbose_cases:
                    verbose_cases[key] = case
                pending_name = None
                continue
            if pending_name:
                sm = re.match(r"(PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)$", line)
                if sm:
                    status = _detail_status(sm.group(1))
                    classname, test_name = _split_node_id(pending_name)
                    key = (pending_name, status)
                    if key not in verbose_cases:
                        verbose_cases[key] = {
                            "node_id": pending_name,
                            "classname": classname,
                            "name": test_name,
                            "status": status,
                            "time": 0.0,
                            "message": "",
                            "details": "",
                        }
                    pending_name = None
                    continue
        verbose = len(verbose_cases) >= 1

        # 短汇总块里的 FAILED/ERROR 行（点阵格式唯一的失败来源）。
        # 遇到首个非 FAILED/ERROR 行（汇总行、shell echo 等）即停止。
        failed_short: list[dict] = []
        for raw in short_text.splitlines():
            s = raw.strip()
            if not s:
                continue
            m = re.match(r"^(FAILED|ERROR)\s+(.+)$", s, re.IGNORECASE)
            if not m:
                break
            st = STATUS_ERROR if m.group(1).upper() == "ERROR" else STATUS_FAILED
            name, reason = _split_pytest_summary_line(m.group(2))
            if name and ("::" in name or re.search(r"\.py$", name)):
                failed_short.append({"node_id": name, "status": st, "reason": reason})

        reasons = _failure_reasons(block)

        def add_case(case: dict) -> None:
            suite["cases"].append(case)
            suite["tests"] += 1
            if case["status"] == STATUS_FAILED:
                suite["failed"] += 1
            elif case["status"] == STATUS_ERROR:
                suite["errors"] += 1
            elif case["status"] == STATUS_SKIPPED:
                suite["skipped"] += 1

        # 1) 逐用例输出（仅 verbose 格式有）
        if verbose:
            for case in verbose_cases.values():
                add_case(case)
        # 2) 短汇总里的失败/错误用例，补齐逐用例没覆盖到的
        for d in failed_short:
            if (d["node_id"], d["status"]) in verbose_cases:
                continue
            classname, name = _split_node_id(d["node_id"])
            add_case({
                "node_id": d["node_id"],
                "classname": classname,
                "name": name,
                "status": d["status"],
                "time": 0.0,
                "message": d["reason"],
                "details": d["reason"],
            })

        # 3) 给所有失败用例补原因（FAILURES 区块的 E 行）
        for case in suite["cases"]:
            if case["status"] not in (STATUS_FAILED, STATUS_ERROR):
                continue
            reason = _reason_for(case, reasons)
            if not case["message"]:
                case["message"] = reason or "pytest 报告该用例失败，日志中未记录具体异常"
            case["details"] = case["message"]
            # GitLab displays testcase/system-out in the failed-test details pane.
            # Keep the short reason above for the test list, and preserve the
            # complete pytest session here so collection failures retain their
            # traceback instead of only showing the summary.
            case["system_out"] = block

        # 用汇总行数字校准 totals（点阵格式只有汇总行，拿不到逐个通过用例）
        if any(counts.values()):
            suite["failed"] = max(suite["failed"], counts[STATUS_FAILED])
            suite["errors"] = max(suite["errors"], counts[STATUS_ERROR])
            suite["skipped"] = max(suite["skipped"], counts[STATUS_SKIPPED])
            suite["tests"] = max(
                suite["tests"],
                counts[STATUS_PASSED]
                + suite["failed"] + suite["errors"] + suite["skipped"],
            )
        elif collected:
            suite["tests"] = max(suite["tests"], int(collected.group(1)))

        suites.append(suite)

    return suites


def _reason_for(case: dict, reasons: dict[str, str]) -> str:
    """按多种显示名尝试匹配 FAILURES 区块的原因。

    FAILURES 区块头用 ``Class.test``（点号），而短汇总用 ``Class::test``，
    所以需要尝试 ``::`` 转 ``.`` 的变体（与后端 _pytest_failure_display_names
    一致）。
    """
    candidates: list[str] = []
    node_id = case.get("node_id", "")
    if node_id:
        candidates.append(node_id)
        rest = node_id.split("::", 1)[1] if "::" in node_id else node_id
        candidates.append(rest)
        candidates.append(rest.replace("::", "."))
        candidates.append(rest.rsplit("::", 1)[-1])
    candidates.append(case.get("name", ""))
    for name in candidates:
        if name and name in reasons:
            return reasons[name]
    return ""


def _match_verbose_line(line: str) -> dict | None:
    line = line.strip()
    if not line:
        return None
    for pattern in _VERBOSE_RE:
        m = pattern.match(line)
        if not m:
            continue
        name = m.group("name").strip()
        status = _detail_status(m.group("status"))
        if not name or re.fullmatch(r"\[\s*\d+%\]", name):
            return None
        # 清理行内打印输出：名字截断到 node_id（``x.py::test[param]``）
        node = _NODE_ID_RE.match(name)
        if node:
            name = node.group(0)
        if "::" not in name:
            return None
        classname, test_name = _split_node_id(name)
        return {
            "node_id": name,
            "classname": classname,
            "name": test_name,
            "status": status,
            "time": 0.0,
            "message": "",
            "details": "",
        }
    return None


def _session_module(block: str) -> str | None:
    """尽量取到该 session 测试的模块路径，如 ``pytorch/test_recipe.py``。"""
    m = re.search(r"(?m)^\s*([A-Za-z0-9_./-]+\.py)(?:\s|::)", block)
    if m:
        return m.group(1)
    return None


# --------------------------------------------------------------------------- #
# 通用兜底解析（既不是 ctest 也不是 pytest 的日志）
# --------------------------------------------------------------------------- #

def parse_generic(text: str, source: str) -> list[dict]:
    """仿照后端 driver 摘要：优先 ``Error: sub-test failed: xxx`` 子用例。"""
    cases: list[dict] = []
    for m in re.finditer(
        r"^Error:\s+sub-test failed:\s*(?P<name>.+)$", text, re.IGNORECASE | re.MULTILINE
    ):
        name = m.group("name").strip().strip("'\"")
        cases.append({
            "classname": source,
            "name": name,
            "status": STATUS_FAILED,
            "time": 0.0,
            "message": "子测试失败",
            "details": "子测试失败",
        })
    if cases:
        return [{
            "name": source, "tests": len(cases), "failed": len(cases),
            "skipped": 0, "errors": 0, "time": 0.0, "cases": cases,
        }]
    error = re.search(
        r"(?m)^(?:.*(?:Error|Exception|Traceback|Segmentation fault|FAILED).*)$",
        text,
    )
    if error:
        case = {
            "classname": source, "name": source, "status": STATUS_FAILED,
            "time": 0.0, "message": error.group(0).strip()[:500],
            "details": error.group(0).strip()[:500],
        }
        return [{
            "name": source, "tests": 1, "failed": 1,
            "skipped": 0, "errors": 0, "time": 0.0, "cases": [case],
        }]
    case = {
        "classname": source, "name": source, "status": STATUS_PASSED,
        "time": 0.0, "message": "", "details": "",
    }
    return [{
        "name": source, "tests": 1, "failed": 0,
        "skipped": 0, "errors": 0, "time": 0.0, "cases": [case],
    }]


# --------------------------------------------------------------------------- #
# JUnit 输出
# --------------------------------------------------------------------------- #

def parse_log(path: Path) -> list[dict]:
    text = read_text(path)
    if _looks_like_ctest(text):
        suites = parse_ctest(text)
    elif _looks_like_pytest(text):
        suites = parse_pytest(text, path.stem)
    else:
        suites = parse_generic(text, path.stem)

    # CTest and generic logs do not have per-session blocks. Preserve the
    # source log for their failed cases as well, so every GitLab failure has
    # actionable output instead of only a short parsed message.
    for suite in suites:
        for case in suite["cases"]:
            if case["status"] in (STATUS_FAILED, STATUS_ERROR):
                case.setdefault("system_out", text)
    return suites


def write_junit(out_path: Path, suites: list[dict]) -> None:
    root = ET.Element("testsuites")
    for suite in suites:
        attrs = {
            "name": suite["name"],
            "tests": str(suite["tests"]),
            "failures": str(suite["failed"]),
            "errors": str(suite["errors"]),
            "skipped": str(suite["skipped"]),
            "time": f"{suite['time']:.3f}",
        }
        node = ET.SubElement(root, "testsuite", attrs)
        for case in suite["cases"]:
            case_attrs = {
                "classname": case["classname"],
                "name": case["name"],
                "time": f"{case['time']:.3f}",
            }
            tc = ET.SubElement(node, "testcase", case_attrs)
            if case["status"] == STATUS_FAILED:
                el = ET.SubElement(tc, "failure", {"message": (case["message"] or "failed")[:500]})
                if case.get("details"):
                    el.text = case["details"][:2000]
            elif case["status"] == STATUS_ERROR:
                el = ET.SubElement(tc, "error", {"message": (case["message"] or "error")[:500]})
                if case.get("details"):
                    el.text = case["details"][:2000]
            elif case["status"] == STATUS_SKIPPED:
                ET.SubElement(tc, "skipped")
            if case.get("system_out"):
                ET.SubElement(tc, "system-out").text = case["system_out"]
    tree = ET.ElementTree(root)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)


def collect_logs(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for p in paths:
        if any(ch in p for ch in "*?["):
            found.extend(Path(f) for f in glob.glob(p))
        elif os.path.isdir(p):
            found.extend(sorted(Path(p).rglob("*.log")))
        elif os.path.isfile(p):
            found.append(Path(p))
    # 去重、保持输入顺序
    seen: set[Path] = set()
    result: list[Path] = []
    for p in found:
        if p not in seen:
            seen.add(p)
            result.append(p)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="log_to_junit.py",
        description=__doc__.split("\n")[0],
    )
    ap.add_argument(
        "paths", nargs="+",
        help="日志文件 / 目录（递归扫 *.log）/ 通配符",
    )
    ap.add_argument(
        "-o", "--output-dir", default=".",
        help="JUnit 输出目录（默认当前目录）",
    )
    ap.add_argument(
        "--no-exit-fail", action="store_true",
        help="存在失败用例时也返回 0（默认返回 1）",
    )
    args = ap.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logs = collect_logs(args.paths)
    if not logs:
        print("没有找到 .log 文件", file=sys.stderr)
        return 2

    total_failed = 0
    total_suites = 0
    for log in logs:
        suites = parse_log(log)
        out_path = out_dir / f"{log.stem}.junit.xml"
        write_junit(out_path, suites)
        failed = sum(s["failed"] + s["errors"] for s in suites)
        total_failed += failed
        total_suites += len(suites)
        print(
            f"{log.name}: {len(suites)} 个 suite，"
            f"tests={sum(s['tests'] for s in suites)}，"
            f"failed/errors={failed}，"
            f"skipped={sum(s['skipped'] for s in suites)}"
            f"  -> {out_path}"
        )

    print()
    print("在 .gitlab-ci.yml 中这样接入测试报告：")
    print("    artifacts:")
    print("      when: always")
    print(f"      reports:")
    print(f"        junit: {out_dir}/*.junit.xml")

    if total_failed and not args.no_exit_fail:
        print(f"\n共 {total_failed} 个失败用例，退出码 1", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
