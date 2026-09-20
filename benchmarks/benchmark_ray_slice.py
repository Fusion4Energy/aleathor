#!/usr/bin/env python3
"""Benchmark compact ray slices against a saved build's JSON receipt.

Run once per worker count/build, with the desired extension on PYTHONPATH:
    python benchmarks/benchmark_ray_slice.py MODEL --workers 4 --rays 64 256 1024
Use --output baseline.json before a scheduling change; then --baseline baseline.json.
For small timing differences, alternate builds and use an otherwise idle machine.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import statistics
import time


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def checksum(result):
    digest = hashlib.sha256()
    for field in fields(result):
        value = getattr(result, field.name)
        if hasattr(value, "tobytes"):
            digest.update(field.name.encode())
            digest.update(str((value.shape, str(value.dtype))).encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--workers", type=positive, default=4)
    parser.add_argument("--rays", type=positive, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--repeats", type=positive, default=8)
    parser.add_argument("--axis", choices=["x", "y", "z"], default="z")
    parser.add_argument("--position", type=float, default=80)
    parser.add_argument("--bounds", type=float, nargs=4,
                        default=[500, 1500, -500, 500])
    parser.add_argument("--include-paths", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Set both backends before importing/loading the extension or creating a pool.
    os.environ.update(OMP_NUM_THREADS=str(args.workers), OMP_DYNAMIC="FALSE",
                      ALEA_NUM_THREADS=str(args.workers), OPENBLAS_NUM_THREADS="1")
    import aleathor as ath
    import pyalea._alea as _alea

    model = ath.load(str(args.model))
    plane = ath.SlicePlane.from_axis(args.axis, args.position)
    configuration = dict(model=str(args.model.resolve()), workers=args.workers,
                         axis=args.axis, position=args.position, bounds=args.bounds,
                         include_paths=args.include_paths)
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    if baseline and baseline["configuration"] != configuration:
        raise ValueError("baseline configuration differs")
    report = dict(configuration=configuration, native=_alea.__file__,
                  backend=getattr(_alea, "PARALLEL_BACKEND", "openmp"),
                  measurements={})
    for rays in args.rays:
        def trace():
            return ath.trace_ray_slice(model, plane, tuple(args.bounds),
                                       n_rays=rays, include_paths=args.include_paths)
        expected = checksum(trace())  # warm caches, outside timings
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            result = trace()
            samples.append(time.perf_counter() - start)
            if checksum(result) != expected:
                raise RuntimeError("ray output changed between repetitions")
            del result
        entry = dict(samples_s=samples, median_s=statistics.median(samples),
                     digest=expected)
        if baseline:
            previous = baseline["measurements"][str(rays)]
            if previous["digest"] != expected:
                raise RuntimeError("ray output differs from baseline")
            entry["baseline_time_ratio"] = entry["median_s"] / previous["median_s"]
        report["measurements"][str(rays)] = entry
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
