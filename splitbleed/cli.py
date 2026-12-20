"""Command-line interface for splitbleed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .analyzer import Finding, Severity, analyze_file

DEFAULT_SKIP_DIRS = frozenset({
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "build",
    "dist",
    ".ipynb_checkpoints",
})


def _collect_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            print(f"splitbleed: path not found: {raw}", file=sys.stderr)
            continue
        if p.is_file():
            if p.suffix in (".py", ".ipynb"):
                files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in DEFAULT_SKIP_DIRS for part in child.parts):
                    continue
                if child.is_file() and child.suffix in (".py", ".ipynb"):
                    files.append(child)
    return files


def _format_text(findings: list[Finding], scanned: int) -> str:
    if not findings:
        return f"splitbleed: 0 findings across {scanned} file(s)."
    lines: list[str] = []
    for f in findings:
        lines.append(f"{f.location()}: [{f.severity.value.upper()}] {f.rule}: {f.message}")
        if f.suggestion:
            lines.append(f"  fix: {f.suggestion}")
    lines.append(f"\nsplitbleed: {len(findings)} finding(s) across {scanned} file(s).")
    return "\n".join(lines)


def _format_markdown(findings: list[Finding], scanned: int) -> str:
    if not findings:
        return f"No split-leakage findings across **{scanned}** file(s)."
    lines = [
        "| Location | Severity | Rule | Details |",
        "| --- | --- | --- | --- |",
    ]
    for f in findings:
        msg = f.message.replace("|", "\\|")
        lines.append(f"| `{f.location()}` | {f.severity.value} | `{f.rule}` | {msg} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="splitbleed",
        description="Static AST linter that catches ML preprocessing and resampling data leakage across train/test splits.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Python (.py) or Jupyter notebook (.ipynb) files or directories to scan.",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--fail-on",
        choices=("high", "medium", "low", "any", "none"),
        default="high",
        help="Exit non-zero if any finding meets or exceeds this severity (default: high).",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="RULE",
        help="Rule name to ignore (may be passed multiple times).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    args = parser.parse_args(argv)
    ignored_rules = {r.strip().lower() for r in args.ignore}
    files = _collect_files(args.paths)

    all_findings: list[Finding] = []
    parse_errors = 0
    for fpath in files:
        try:
            findings = analyze_file(fpath)
        except (SyntaxError, ValueError, OSError) as exc:
            print(f"splitbleed: skipping {fpath}: {exc}", file=sys.stderr)
            parse_errors += 1
            continue
        for finding in findings:
            if finding.rule.lower() not in ignored_rules:
                all_findings.append(finding)

    if args.format == "json":
        payload = {
            "scanned_files": len(files),
            "parse_errors": parse_errors,
            "findings": [f.to_dict() for f in all_findings],
        }
        print(json.dumps(payload, indent=2))
    elif args.format == "markdown":
        print(_format_markdown(all_findings, len(files)))
    else:
        print(_format_text(all_findings, len(files)))

    if args.fail_on == "none":
        return 0
    if args.fail_on == "any":
        return 1 if all_findings else 0
    threshold = Severity(args.fail_on).rank
    return 1 if any(f.severity.rank >= threshold for f in all_findings) else 0
