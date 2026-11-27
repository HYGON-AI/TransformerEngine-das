#!/usr/bin/env python3
"""解析 junit XML, 汇总测试结果并写入 GitHub step summary.

用法:
    parse_junit.py [REPORTS_DIR] [--summary FILE] [--no-fail]

REPORTS_DIR 为空时依次取 XML_LOG_DIR 环境变量、reports/junit。
目录下所有 *.xml 都会被递归解析(pytest 和 ctest 的 junit 都支持)。
存在失败/错误用例或损坏的 XML 时以 1 退出, --no-fail 可关闭。
"""

from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

FAILED_STATUSES = ("failure", "error")
MESSAGE_LIMIT = 300


def _status(case: ET.Element) -> str:
    """返回 passed / failure / error / skipped."""
    for child in case:
        if child.tag == "failure":
            return "failure"
        if child.tag == "error":
            return "error"
        if child.tag == "skipped":
            return "skipped"
    return "passed"


def _message(case: ET.Element) -> str:
    for child in case:
        if child.tag in FAILED_STATUSES:
            # 断言消息的开头往往是子进程 stderr 里的无关 warning(例如 jax 扩展缺失),
            # 真正的异常类型和原因在 traceback 末尾, 所以超长时保留结尾。
            parts = [child.get("message") or "", child.text or ""]
            text = " ".join(" ".join(p.split()) for p in parts if p)
            if len(text) > MESSAGE_LIMIT:
                return "..." + text[-MESSAGE_LIMIT:]
            return text
    return ""


def _rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def collect(reports_dir: Path):
    files = sorted(reports_dir.rglob("*.xml"))
    rows = []
    failed = []
    broken = []
    total = {"tests": 0, "passed": 0, "failure": 0, "error": 0, "skipped": 0, "time": 0.0}

    for path in files:
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as exc:
            broken.append((path, str(exc)))
            continue

        counts = {"tests": 0, "passed": 0, "failure": 0, "error": 0, "skipped": 0}
        elapsed = 0.0
        for case in root.iter("testcase"):
            counts["tests"] += 1
            status = _status(case)
            counts[status] += 1
            try:
                elapsed += float(case.get("time") or 0)
            except ValueError:
                pass
            if status in FAILED_STATUSES:
                name = f'{case.get("classname", "")}.{case.get("name", "?")}'.strip(".")
                failed.append((path, name, status, _message(case)))

        rows.append((path, counts, elapsed))
        for key in counts:
            total[key] += counts[key]
        total["time"] += elapsed

    return files, rows, failed, broken, total


def select_failures(failed, limit: int):
    """按 limit 截取失败列表, 返回 (要展示的条目, 被省略的条数)。"""
    if limit and len(failed) > limit:
        return failed[:limit], len(failed) - limit
    return failed, 0


def render_markdown(rows, failed, broken, total, base: Path, limit: int) -> str:
    lines = ["## JUnit 测试结果", ""]
    if rows:
        lines.append("| 报告 | 用例 | 通过 | 失败 | 错误 | 跳过 | 耗时(s) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for path, counts, elapsed in rows:
            lines.append(
                f"| `{_rel(path, base)}` | {counts['tests']} | {counts['passed']} | "
                f"{counts['failure']} | {counts['error']} | {counts['skipped']} | {elapsed:.1f} |"
            )
        lines.append("")
    lines.append(
        f"**总计**: 报告 {len(rows)} 份, 用例 {total['tests']}, 通过 {total['passed']}, "
        f"失败 {total['failure']}, 错误 {total['error']}, 跳过 {total['skipped']}, "
        f"耗时 {total['time']:.1f}s"
    )

    if failed:
        shown, omitted = select_failures(failed, limit)
        lines += ["", f"<details><summary>失败用例 ({len(failed)})</summary>", ""]
        if omitted:
            lines.append(
                f"> 仅列出前 {len(shown)} 条, 另有 {omitted} 条未列出 "
                f"(用 `--max-failures 0` 输出全部)。"
            )
            lines.append("")
        for path, name, status, message in shown:
            suffix = f": {message}" if message else ""
            lines.append(f"- `{_rel(path, base)}` — `{name}` ({status}){suffix}")
        lines += ["", "</details>"]

    if broken:
        lines += ["", "<details><summary>无法解析的报告</summary>", ""]
        for path, error in broken:
            lines.append(f"- `{_rel(path, base)}`: {error}")
        lines += ["", "</details>"]

    return "\n".join(lines) + "\n"


def render_text(files, rows, failed, broken, total, base: Path, limit: int) -> str:
    lines = ["================ JUnit 测试结果 ================"]
    if not files:
        lines.append("没有找到任何 junit XML")
        return "\n".join(lines)
    for path, counts, elapsed in rows:
        lines.append(
            f"{_rel(path, base)}: tests={counts['tests']} passed={counts['passed']} "
            f"failure={counts['failure']} error={counts['error']} "
            f"skipped={counts['skipped']} time={elapsed:.1f}s"
        )
    lines.append(
        f"总计: tests={total['tests']} passed={total['passed']} "
        f"failure={total['failure']} error={total['error']} "
        f"skipped={total['skipped']} time={total['time']:.1f}s"
    )
    if failed:
        shown, omitted = select_failures(failed, limit)
        lines.append(f"失败用例 (共 {len(failed)} 条):")
        for path, name, status, message in shown:
            suffix = f" - {message}" if message else ""
            lines.append(f"  [{_rel(path, base)}] {name} ({status}){suffix}")
        if omitted:
            lines.append(
                f"  ... 仅列出前 {len(shown)} 条, 另有 {omitted} 条未列出 "
                f"(--max-failures 0 输出全部)"
            )
    if broken:
        lines.append("无法解析的报告:")
        for path, error in broken:
            lines.append(f"  [{_rel(path, base)}] {error}")
    lines.append("================================================")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="汇总 junit XML 测试结果")
    parser.add_argument("reports_dir", nargs="?", default=None,
                        help="junit XML 所在目录 (默认 XML_LOG_DIR 或 reports/junit)")
    parser.add_argument("--summary", default=os.getenv("GITHUB_STEP_SUMMARY"),
                        help="markdown 汇总写入的文件 (默认 GITHUB_STEP_SUMMARY)")
    parser.add_argument("--max-failures", type=int, default=0,
                        help="最多列出多少条失败用例 (0 表示全部列出, 默认 0); "
                             "超限时汇总里会标明省略了多少条")
    parser.add_argument("--no-fail", action="store_true",
                        help="即使有失败/错误也返回 0")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir or os.getenv("XML_LOG_DIR") or "reports/junit")
    if not reports_dir.is_dir():
        print(f"[parse_junit] 目录不存在, 跳过: {reports_dir}", file=sys.stderr)
        return 0

    files, rows, failed, broken, total = collect(reports_dir)
    print(render_text(files, rows, failed, broken, total, reports_dir, args.max_failures))

    if args.summary:
        try:
            with open(args.summary, "a", encoding="utf-8") as handle:
                handle.write(
                    render_markdown(rows, failed, broken, total, reports_dir, args.max_failures)
                )
        except OSError as exc:
            print(f"[parse_junit] 写入 step summary 失败: {exc}", file=sys.stderr)

    if not files:
        return 0
    if (total["failure"] or total["error"] or broken) and not args.no_fail:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
