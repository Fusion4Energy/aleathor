#!/usr/bin/env python3
"""Benchmark the performance-sensitive geometry rendering paths.

Examples:
    uv run python benchmarks/benchmark_rendering.py --write-baseline benchmarks/baseline.json
    uv run python benchmarks/benchmark_rendering.py --baseline benchmarks/baseline.json

The output is JSON so a dedicated, fixed-hardware CI runner can archive a
baseline and fail when a median exceeds its allowed regression factor.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter
from typing import Callable

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

import aleathor as ath
from aleathor.plotting import plot_slice_filled
from aleathor.viewer.plane import SlicePlane
from aleathor.viewer.render import RenderRequest, SliceRenderService


def _model() -> ath.Model:
    """Return a small, deterministic model with several visible boundaries."""
    model = ath.Model("render benchmark")
    radii = (2.0, 4.0, 6.0)
    spheres = [ath.Sphere(0, 0, 0, radius=radius) for radius in radii]
    box = ath.RPP(-8, 8, -8, 8, -8, 8)
    model.add_cell(region=-spheres[0], material=1)
    model.add_cell(region=-spheres[1] & +spheres[0], material=2)
    model.add_cell(region=-spheres[2] & +spheres[1], material=3)
    model.add_cell(region=-box & +spheres[2], material=4)
    return model


def _measure(action: Callable[[], None], repeats: int) -> dict[str, float]:
    """Return robust timing statistics with GC excluded from the measurement."""
    action()  # warm-up: lazy C caches, fonts, and NumPy dispatch
    samples = []
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            started = perf_counter()
            action()
            samples.append(perf_counter() - started)
    finally:
        if was_enabled:
            gc.enable()
    return {
        "median_s": statistics.median(samples),
        "min_s": min(samples),
        "max_s": max(samples),
        "samples": samples,
    }


def _run(resolution: int, mesh_resolution: int, repeats: int) -> dict[str, object]:
    model = _model()
    bounds = (-8.0, 8.0, -8.0, 8.0)

    def grid() -> None:
        model.slice.grid(axis="z", value=0.0, bounds=bounds,
                         resolution=(resolution, resolution))

    grid_result = model.slice.grid(axis="z", value=0.0, bounds=bounds,
                                   resolution=(resolution, resolution))

    def matplotlib_fill() -> None:
        figure, axes = plt.subplots(figsize=(6, 6))
        plot_slice_filled(grid_result, ax=axes, color_by="material",
                          show_contours=True)
        figure.canvas.draw()
        plt.close(figure)

    service = SliceRenderService(model)
    request = RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0), bounds=bounds,
        pixel_size=(resolution, resolution), max_pixels=resolution * resolution,
        color_by="material", contour_mode="auto",
    )

    def viewer_render() -> None:
        service.render(request)

    def mesh() -> None:
        model.mesh.sample(
            nx=mesh_resolution, ny=mesh_resolution, nz=mesh_resolution,
            bounds=(-8, 8, -8, 8, -8, 8),
        )

    return {
        "metadata": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "resolution": resolution,
            "mesh_resolution": mesh_resolution,
            "repeats": repeats,
        },
        "benchmarks": {
            "slice_grid": _measure(grid, repeats),
            "matplotlib_fill": _measure(matplotlib_fill, repeats),
            "viewer_render": _measure(viewer_render, repeats),
            "mesh_sample": _measure(mesh, repeats),
        },
    }


def _load(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _compare(result: dict[str, object], baseline: dict[str, object], limit: float) -> list[str]:
    failures = []
    current = result["benchmarks"]
    previous = baseline["benchmarks"]
    for name, values in current.items():
        if name not in previous:
            continue
        actual = values["median_s"]
        expected = previous[name]["median_s"]
        if actual > expected * limit:
            failures.append(
                f"{name}: {actual:.4f}s exceeds {expected:.4f}s × {limit:g}"
            )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--mesh-resolution", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--write-baseline", type=Path)
    parser.add_argument("--max-regression", type=float, default=1.25)
    args = parser.parse_args()
    if args.resolution < 1 or args.mesh_resolution < 1 or args.repeats < 1:
        parser.error("resolution, mesh-resolution, and repeats must be positive")
    if args.max_regression < 1:
        parser.error("max-regression must be at least 1")

    result = _run(args.resolution, args.mesh_resolution, args.repeats)
    print(json.dumps(result, indent=2))

    if args.write_baseline:
        args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
        with args.write_baseline.open("w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")

    if args.baseline:
        failures = _compare(result, _load(args.baseline), args.max_regression)
        if failures:
            print("Performance regression:", *failures, sep="\n", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
