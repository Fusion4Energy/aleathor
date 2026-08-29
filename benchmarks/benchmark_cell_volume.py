#!/usr/bin/env python3
"""Benchmark deterministic cell-local octree volume estimation."""

import argparse
import time

import aleathor as ath


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    model = ath.Model("cell-volume benchmark")
    sphere = model.add_cell(-ath.Sphere(0, 0, 0, radius=10), material=0)
    reference = None
    for workers in args.workers:
        elapsed = []
        result = None
        for _ in range(args.repeats):
            start = time.perf_counter()
            result = sphere.estimate_volume(
                max_depth=args.depth,
                relative_tolerance=0.0,
                workers=workers,
            )
            elapsed.append(time.perf_counter() - start)
        signature = (result.volume, result.lower_bound, result.upper_bound)
        if reference is None:
            reference = signature
        elif signature != reference:
            raise RuntimeError("worker counts produced different estimates")
        print(
            f"workers={workers:2d} actual={result.actual_workers:2d} "
            f"best={min(elapsed):.4f}s nodes={result.stats['total_nodes']} "
            f"volume={result.volume:.8g}"
        )


if __name__ == "__main__":
    main()
