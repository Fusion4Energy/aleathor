#!/usr/bin/env python3
"""Validate, and optionally execute, the maintained example notebooks."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
LOCAL_PATH = re.compile(r"/(?:home|Users)/[^\"'\s]+")


def notebooks() -> list[Path]:
    return sorted(EXAMPLES.glob("[0-9][0-9]_*.ipynb"))


def code_cells(path: Path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if notebook.get("nbformat") != 4:
        raise ValueError("expected notebook format 4")
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") == "code":
            yield index, cell, "".join(cell.get("source", []))


def static_errors(path: Path) -> list[str]:
    errors = []
    for index, cell, source in code_cells(path):
        label = f"{path.name}: cell {index}"
        if not source.strip():
            errors.append(f"{label}: empty code cell")
        if cell.get("execution_count") is not None or cell.get("outputs"):
            errors.append(f"{label}: generated output is committed")
        if LOCAL_PATH.search(source):
            errors.append(f"{label}: contains a machine-specific absolute path")
        if "._sys" in source:
            errors.append(f"{label}: uses the private native-system API")
        try:
            ast.parse(source, filename=f"{path}:{index}")
        except SyntaxError as error:
            errors.append(f"{label}: {error.msg} (line {error.lineno})")
    return errors


def execute(path: Path, timeout: float) -> list[str]:
    try:
        from jupyter_client import KernelManager
    except ImportError:
        return ["jupyter_client is unavailable; install aleathor's notebook dependencies"]

    errors = []
    manager = KernelManager(kernel_name="python3")
    manager.start_kernel(cwd=str(ROOT), env={**os.environ, "MPLBACKEND": "Agg"})
    client = manager.client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=timeout)
        setup = "import matplotlib; matplotlib.use('Agg')"
        sources = [("setup", setup)] + [
            (f"cell {index}", source) for index, _, source in code_cells(path)
        ]
        for label, source in sources:
            message_id = client.execute(source, stop_on_error=True)
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    errors.append(f"{path.name}: {label}: timed out after {timeout:g}s")
                    return errors
                message = client.get_iopub_msg(timeout=remaining)
                if message.get("parent_header", {}).get("msg_id") != message_id:
                    continue
                msg_type = message["header"]["msg_type"]
                if msg_type == "error":
                    content = message["content"]
                    errors.append(
                        f"{path.name}: {label}: {content['ename']}: {content['evalue']}"
                    )
                    return errors
                if msg_type == "status" and message["content"].get("execution_state") == "idle":
                    break
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="run cells in fresh kernels")
    parser.add_argument("--timeout", type=float, default=120.0, help="per-cell timeout")
    parser.add_argument("paths", nargs="*", type=Path, help="specific notebooks")
    args = parser.parse_args()

    paths = [path.resolve() for path in args.paths] if args.paths else notebooks()
    errors = []
    for path in paths:
        current = static_errors(path)
        if args.execute and not current:
            current.extend(execute(path, args.timeout))
        status = "PASS" if not current else "FAIL"
        print(f"{status} {path.relative_to(ROOT)}")
        errors.extend(current)

    for error in errors:
        print(error, file=sys.stderr)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
