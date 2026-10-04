#!/usr/bin/env python3
"""Compare cell-local integration strategies at explicit work and memory budgets."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

import aleathor as ath
import pyalea._alea as native


def cases():
    sphere = ath.Sphere(0, 0, 0, radius=1)
    cylinder = -ath.ZCylinder(0, 0, 1) & +ath.ZPlane(0) & -ath.ZPlane(200)
    return {
        "box": (-ath.RPP(-1, 1, -2, 2, -3, 3), 48, {}),
        "sphere": (-sphere, 4 * math.pi / 3, {}),
        "cylinder": (cylinder, 200 * math.pi, {}),
        "rotated_cylinder": (-ath.RCC(0, 0, 0, 2, 3, 4, 1), math.pi * math.sqrt(29), {}),
        "shell": (-sphere & +ath.Sphere(0, 0, 0, radius=.99),
                  4 * math.pi / 3 * (1 - .99**3), {}),
        "tetrahedron": (-ath.RPP(0, 1, 0, 1, 0, 1) & -ath.Plane(1, 1, 1, 1), 1 / 6, {}),
        "disconnected": (-ath.Sphere(-2, 0, 0, radius=1) | -ath.Sphere(2, 0, 0, radius=1),
                         8 * math.pi / 3, {}),
        "loose_bounds": (-sphere, 4 * math.pi / 3, {"bounds": (-3, 3, -3, 3, -3, 3)}),
        "clipped": (-sphere, 2 * math.pi / 3, {"bounds": (0, 1, -1, 1, -1, 1)}),
        "near_empty": (-ath.RPP(0, 1, 0, 1, 0, 1) & -ath.Plane(1, 1, 1, .01), .01**3 / 6, {}),
    }


def stop_reasons(result):
    if result.converged:
        return ["tolerance"]
    reasons = []
    if result.evaluation_limit_reached:
        reasons.append("evaluations")
    if result.memory_limit_reached:
        reasons.append("memory")
    for key, label in [("max_depth_reached", "depth"), ("min_size_reached", "size"),
                       ("precision_limit_reached", "precision")]:
        if result.stats[key]:
            reasons.append(label)
    return reasons


def main():
    geometries = cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--strategies", nargs="+", choices=["octree", "longest_axis", "adaptive"],
                        default=["octree", "longest_axis", "adaptive"])
    parser.add_argument("--cases", nargs="+", choices=list(geometries), default=list(geometries))
    parser.add_argument("--depth", type=int, default=14)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--max-evaluations", type=int, default=16_000_000)
    parser.add_argument("--memory-mib", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Save measurements as JSON")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    native_revision = subprocess.run(["git", "-C", "csrc/libalea", "rev-parse", "HEAD"],
                                     capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", "csrc/libalea", "status", "--porcelain"],
                                capture_output=True, text=True, check=True).stdout)
    rows = []
    for name in args.cases:
        region, exact, extra = geometries[name]
        model = ath.Model(name)
        cell = model.add_cell(region, material=0)
        for strategy in args.strategies:
            reference = None
            for workers in args.workers:
                elapsed = []
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    result = cell.estimate_volume(split_strategy=strategy, workers=workers,
                        max_depth=args.depth, relative_tolerance=args.tolerance,
                        max_evaluations=args.max_evaluations, max_memory_bytes=args.memory_mib * 1024**2,
                        **extra)
                    elapsed.append(time.perf_counter() - start)
                    signature = (result.volume, result.lower_bound, result.upper_bound)
                    if reference is None:
                        reference = signature
                    elif signature != reference:
                        raise RuntimeError(f"Non-deterministic bounds for {name}/{strategy}")
                if not result.lower_bound <= exact <= result.upper_bound:
                    raise RuntimeError(f"Analytic volume escaped bounds for {name}/{strategy}")
                row = dict(case=name, strategy=strategy, workers=workers,
                    seconds=min(elapsed), analytic_volume=exact, volume=result.volume,
                    lower_bound=result.lower_bound, upper_bound=result.upper_bound,
                    relative_uncertainty=result.relative_uncertainty,
                    actual_relative_error=abs(result.volume - exact) / exact,
                    converged=result.converged, stop_reasons=stop_reasons(result),
                    bounds=result.bounds, complete_cell_domain=result.complete_cell_domain,
                    stats=result.stats)
                rows.append(row)
                print(f"{name:18s} {strategy:12s} workers={workers:2d} "
                      f"gap={100*result.relative_uncertainty:.5g}% "
                      f"error={100*row['actual_relative_error']:.5g}% "
                      f"evals={result.stats['interval_evaluations']} "
                      f"storage={result.stats['peak_memory_bytes']/1024**2:.2f}MiB "
                      f"seconds={min(elapsed):.4f} stop={','.join(row['stop_reasons'])}", flush=True)
    if args.output:
        settings = {key: value for key, value in vars(args).items() if key != "output"}
        args.output.write_text(json.dumps(dict(revision=revision, native_revision=native_revision,
            native_dirty=dirty, extension=native.__file__, settings=settings, measurements=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
