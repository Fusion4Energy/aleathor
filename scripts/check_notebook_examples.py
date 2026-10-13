#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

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
MAINTAINED_NOTEBOOKS = (
    "01_getting_started.ipynb",
    "02_loading_and_querying.ipynb",
    "03_cell_mutation.ipynb",
    "04_visualization.ipynb",
    "05_geometry_recipes.ipynb",
    "06_jupyter_viewer.ipynb",
    "07_trace_and_trace_many.ipynb",
    "08_plot_ray_slice.ipynb",
    "09_render_3d.ipynb",
    "10_coverage_diagnostics.ipynb",
    "12_jupyter_geometry_diagnostics.ipynb",
    "13_lost_particle_analysis.ipynb",
    "14_verified_slice_geometry_errors.ipynb",
    "15_nuclear_data.ipynb",
    "16_material_responses_and_photon_production.ipynb",
    "17_advanced_slice_scans.ipynb",
    "18_advanced_nuclear_data.ipynb",
    "19_advanced_photon_attribution.ipynb",
)
NUCLEAR_NOTEBOOKS = {
    "15_nuclear_data.ipynb",
    "16_material_responses_and_photon_production.ipynb",
    "18_advanced_nuclear_data.ipynb",
    "19_advanced_photon_attribution.ipynb",
}


def notebooks() -> list[Path]:
    return [EXAMPLES / name for name in MAINTAINED_NOTEBOOKS]


def clean_notebook(path: Path) -> bool:
    """Remove execution artifacts and empty code cells, preserving sources."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    before = json.dumps(notebook)
    cells = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            if not "".join(cell.get("source", [])).strip():
                continue
            cell["execution_count"] = None
            cell["outputs"] = []
            cell.get("metadata", {}).pop("execution", None)
        cells.append(cell)
    notebook["cells"] = cells
    notebook.get("metadata", {}).pop("widgets", None)
    if json.dumps(notebook) == before:
        return False
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return True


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


def execute(path: Path, timeout: float, kernel: str) -> list[str]:
    try:
        from jupyter_client import KernelManager
    except ImportError:
        return ["jupyter_client is unavailable; install aleathor's notebook dependencies"]

    errors = []
    manager = KernelManager(kernel_name=kernel)
    manager.start_kernel(cwd=str(path.parent), env={**os.environ, "MPLBACKEND": "Agg"})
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
    parser.add_argument("--clean", action="store_true",
                        help="remove saved outputs and empty code cells before checking")
    parser.add_argument("--execute", action="store_true", help="run cells in fresh kernels")
    parser.add_argument("--skip-nuclear-execution", action="store_true",
                        help="check nuclear notebooks statically without executing them")
    parser.add_argument("--timeout", type=float, default=120.0, help="per-cell timeout")
    parser.add_argument(
        "--kernel", default=os.environ.get("ALEATHOR_NOTEBOOK_KERNEL", "python3"),
        help="Jupyter kernel used with --execute (default: python3 or ALEATHOR_NOTEBOOK_KERNEL)",
    )
    parser.add_argument("paths", nargs="*", type=Path, help="specific notebooks")
    args = parser.parse_args()

    paths = [path.resolve() for path in args.paths] if args.paths else notebooks()
    errors = []
    for path in paths:
        if args.clean and clean_notebook(path):
            print(f"CLEAN {path.relative_to(ROOT)}", flush=True)
        current = static_errors(path)
        skip_execution = args.skip_nuclear_execution and path.name in NUCLEAR_NOTEBOOKS
        if args.execute and not current and skip_execution:
            print(f"SKIP execution {path.relative_to(ROOT)}: nuclear data unavailable", flush=True)
        if args.execute and not current and not skip_execution:
            current.extend(execute(path, args.timeout, args.kernel))
        status = "PASS" if not current else "FAIL"
        print(f"{status} {path.relative_to(ROOT)}", flush=True)
        errors.extend(current)

    for error in errors:
        print(error, file=sys.stderr)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
