#!/usr/bin/env python3
"""Compare deterministic serial and parallel void-octree classification."""

from __future__ import annotations

import argparse
import gc
from statistics import median
from time import perf_counter

import aleathor as ath


def build_array_model(count: int) -> ath.Model:
    model = ath.Model(f"void benchmark: {count} separated spheres")
    material = model.add_material(name="solid", density=1.0)
    side = 1
    while side**3 < count:
        side += 1
    spacing = 3.0
    placed = 0
    offset = 0.5 * spacing * (side - 1)
    for iz in range(side):
        for iy in range(side):
            for ix in range(side):
                if placed == count:
                    return model
                sphere = ath.Sphere(
                    ix * spacing - offset,
                    iy * spacing - offset,
                    iz * spacing - offset,
                    radius=0.8,
                )
                model.add_cell(region=-sphere, material=material, density=1.0)
                placed += 1
    return model


def measure(model, *, bounds, depth, workers, repeats):
    elapsed = []
    expected = None
    last_stats = None
    for _ in range(repeats):
        started = perf_counter()
        result = model.void.generate(
            bounds=bounds,
            max_depth=depth,
            min_size=0.1,
            workers=workers,
        )
        elapsed.append(perf_counter() - started)
        boxes = result.get_boxes()
        if expected is None:
            expected = boxes
        elif boxes != expected:
            raise RuntimeError("void generation was not deterministic")
        last_stats = result.execution_stats
        del result
        gc.collect()  # roll back uncommitted generated CSG before the next run
    return median(elapsed), expected, last_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=int, default=27)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    model = build_array_model(args.cells)
    side = 1
    while side**3 < args.cells:
        side += 1
    extent = 0.5 * 3.0 * (side - 1) + 2.0
    bounds = (-extent, extent, -extent, extent, -extent, extent)

    serial_time, serial_boxes, serial_stats = measure(
        model, bounds=bounds, depth=args.depth, workers=1,
        repeats=args.repeats,
    )
    parallel_time, parallel_boxes, parallel_stats = measure(
        model, bounds=bounds, depth=args.depth, workers=args.workers,
        repeats=args.repeats,
    )
    if parallel_boxes != serial_boxes:
        raise RuntimeError("parallel boxes differ from the serial baseline")

    print(f"cells:             {args.cells}")
    print(f"depth:             {args.depth}")
    print(f"void boxes:        {len(serial_boxes)}")
    print(f"serial median:     {serial_time:.6f} s")
    print(f"parallel median:   {parallel_time:.6f} s")
    print(f"speedup:           {serial_time / parallel_time:.2f}x")
    print(f"serial stats:      {serial_stats}")
    print(f"parallel stats:    {parallel_stats}")


if __name__ == "__main__":
    main()
