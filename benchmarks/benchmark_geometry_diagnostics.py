#!/usr/bin/env python3
"""Measure bounded geometry-diagnostic work on an explicit MCNP model.

This is deliberately a local benchmark, not a CI timing test. It records the
viewport, diagnostic mode, elapsed time, peak RSS, and published diagnostic
sizes so large-model changes can be compared without using the viewer.

Example:
    PYTHONPATH=src python benchmarks/benchmark_geometry_diagnostics.py \
      /path/to/model.i --axis z --value 60 --bounds -10 1700 -700 700 \
      --resolution 1000 --modes none fast

Add ``--include-slice-validator`` only for an explicitly requested deep scan:
it constructs analytical curves and may be expensive on large models.

Add ``--include-tile-refinement`` to measure the bounded path-conditioned
candidate pass on the first ``fast`` or ``full`` grid.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

# AleaTHOR imports plotting helpers. Keep Matplotlib's transient cache out of
# a read-only home directory so benchmark output stays machine-readable.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/aleathor_mpl")

import aleathor as ath

try:
    import resource
except ImportError:  # pragma: no cover - Unix benchmark environments have it
    resource = None


def _peak_rss_kib() -> int | None:
    if resource is None:
        return None
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value // 1024 if sys.platform == "darwin" else value


def _measure(action: Callable[[], Any]) -> tuple[dict[str, Any], Any]:
    before_rss = _peak_rss_kib()
    started = perf_counter()
    result = action()
    elapsed = perf_counter() - started
    after_rss = _peak_rss_kib()
    return {
        "elapsed_s": elapsed,
        "peak_rss_kib": after_rss,
        "peak_rss_delta_kib": (
            None if before_rss is None or after_rss is None
            else max(0, after_rss - before_rss)
        ),
    }, result


def _grid_summary(grid: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {"keys": sorted(grid.keys())}
    for key in ("cell_ids", "errors", "coverage", "secondary_cell_ids"):
        value = grid.get(key)
        if value is None:
            continue
        summary[f"{key}_count"] = int(getattr(value, "size", len(value)))
        if key == "errors":
            summary["error_pixels"] = int((value != 0).sum())
    for key in ("error_components", "error_lines"):
        value = grid.get(key)
        if value is not None:
            summary[f"{key}_count"] = len(value)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="MCNP input deck")
    parser.add_argument("--axis", choices=("x", "y", "z"), default="z")
    parser.add_argument("--value", type=float, default=0.0)
    parser.add_argument("--bounds", type=float, nargs=4, required=True,
                        metavar=("MIN_U", "MAX_U", "MIN_V", "MAX_V"))
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--modes", choices=("none", "fast", "full"),
                        nargs="+", default=("none", "fast"))
    parser.add_argument("--include-surface-labels", action="store_true",
                        help="measure bounded surface-label placement on the first grid")
    parser.add_argument("--surface-label-method",
                        choices=("curves", "sparse", "boundary"),
                        default="curves")
    parser.add_argument("--include-slice-validator", action="store_true")
    parser.add_argument("--include-tile-refinement", action="store_true",
                        help="measure bounded path-conditioned coverage refinement")
    parser.add_argument("--refinement-tile-size", type=int, default=16)
    parser.add_argument("--refinement-max-tiles", type=int, default=256)
    parser.add_argument("--refinement-interior-sentinels", type=int, default=32)
    parser.add_argument("--refinement-max-candidates", type=int, default=4096)
    parser.add_argument("--refinement-max-exact-fallback-pixels", type=int,
                        default=0)
    parser.add_argument("--global-tile-refinement", action="store_true",
                        help="benchmark the global tile engine instead of path conditioning")
    parser.add_argument("--max-errors", type=int, default=12)
    parser.add_argument("--max-crossings", type=int, default=5000)
    parser.add_argument("--output", type=Path,
                        help="write the JSON report to this path as well")
    args = parser.parse_args()
    if args.resolution < 1:
        parser.error("--resolution must be positive")
    if args.max_errors < 1 or args.max_crossings < 1:
        parser.error("--max-errors and --max-crossings must be positive")
    if (args.refinement_tile_size < 1 or args.refinement_max_tiles < 1 or
            args.refinement_interior_sentinels < 0 or
            args.refinement_max_candidates < 1 or
            args.refinement_max_exact_fallback_pixels < 0):
        parser.error("refinement sizes and limits must be non-negative")
    if (args.include_tile_refinement and
            not any(mode in ("fast", "full") for mode in args.modes)):
        parser.error("--include-tile-refinement requires a fast or full grid mode")
    return args


def main() -> int:
    args = _parse_args()
    if not args.model.is_file():
        raise SystemExit(f"model is not a file: {args.model}")

    load_metrics, model = _measure(lambda: ath.read_mcnp(args.model))
    report: dict[str, Any] = {
        "metadata": {
            "model": str(args.model.resolve()),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pid": os.getpid(),
            "axis": args.axis,
            "value": args.value,
            "bounds": args.bounds,
            "resolution": args.resolution,
            "modes": args.modes,
            "surface_labels_requested": args.include_surface_labels,
            "surface_label_method": args.surface_label_method,
            "slice_validator_requested": args.include_slice_validator,
            "tile_refinement_requested": args.include_tile_refinement,
            "tile_refinement_engine": (
                "tile" if args.global_tile_refinement else "path"),
            "refinement_tile_size": args.refinement_tile_size,
            "refinement_max_tiles": args.refinement_max_tiles,
            "refinement_interior_sentinels":
                args.refinement_interior_sentinels,
            "refinement_max_candidates": args.refinement_max_candidates,
            "refinement_max_exact_fallback_pixels":
                args.refinement_max_exact_fallback_pixels,
        },
        "load": load_metrics,
        "stages": {},
    }

    label_grid = None
    refinement_grid = None
    for mode in args.modes:
        metrics, grid = _measure(lambda mode=mode: model.slice.grid(
            axis=args.axis, value=args.value, bounds=tuple(args.bounds),
            resolution=(args.resolution, args.resolution), error_mode=mode))
        metrics.update(_grid_summary(grid))
        report["stages"][f"grid_{mode}"] = metrics
        if label_grid is None:
            label_grid = grid
        if refinement_grid is None and mode in ("fast", "full"):
            refinement_grid = grid

    if args.include_tile_refinement:
        metrics, refined = _measure(lambda: model.slice.refine_tile_coverage(
            refinement_grid,
            tile_size=(args.refinement_tile_size,
                       args.refinement_tile_size),
            max_candidates=args.refinement_max_candidates,
            max_exact_fallback_pixels=
                args.refinement_max_exact_fallback_pixels,
            path_conditioned=not args.global_tile_refinement,
            max_tiles=args.refinement_max_tiles,
            interior_sentinels=args.refinement_interior_sentinels))
        metrics.update({
            "tile_refinement": refined["tile_refinement"],
            "tile_selection": refined["tile_selection"],
            "diagnostics_incomplete": refined["diagnostics_incomplete"],
            "provisional_pixels": int(
                (refined["provisional_mask"] != 0).sum()),
            "error_pixels": int((refined["errors"] != 0).sum()),
        })
        report["stages"]["tile_refinement"] = metrics

    if args.include_surface_labels:
        metrics, labels = _measure(lambda: model.slice.surface_labels(
            label_grid, method=args.surface_label_method))
        metrics.update({
            "label_count": len(labels),
            "cache_keys": [repr(key) for key in
                           label_grid.get("_surface_label_cache", {})],
            "sparse_stats": model._sys.sparse_surface_label_stats(),
        })
        report["stages"]["surface_labels"] = metrics

    if args.include_slice_validator:
        metrics, validation = _measure(lambda: model.analysis.validate_slice(
            axis=args.axis, value=args.value, bounds=tuple(args.bounds),
            strict=True, allow_exterior_void=True, max_errors=args.max_errors,
            max_crossings=args.max_crossings))
        metrics.update({
            "summary": validation.summary,
            "crossings_checked": validation.stats["crossings_checked"],
            "exact_queries": validation.stats["exact_queries"],
            "truncated": validation.stats["truncated"],
        })
        report["stages"]["slice_validator"] = metrics

    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
