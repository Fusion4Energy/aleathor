# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Benchmark bounded MCNP lost-particle analysis on a supplied model/output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import aleathor as ath


def timed(action):
    started = time.perf_counter()
    value = action()
    return value, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("outp", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-parallel-scratch-bytes", type=int,
                        default=64 * 1024 * 1024)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(worker < 0 for worker in args.workers):
        parser.error("repeats must be positive and workers non-negative")

    model, load_seconds = timed(lambda: ath.load(args.model))
    parsed, parse_seconds = timed(
        lambda: ath.read_mcnp_lost_particles(args.outp))
    _, cache_seconds = timed(model._ensure_query_caches)

    output = {
        "model": str(args.model),
        "outp": str(args.outp),
        "record_count": parsed["record_count"],
        "load_seconds": load_seconds,
        "parse_seconds": parse_seconds,
        "query_cache_seconds": cache_seconds,
        "max_parallel_scratch_bytes": args.max_parallel_scratch_bytes,
        "configurations": [],
    }
    reference = None
    for workers in args.workers:
        elapsed = []
        report = None
        for _ in range(args.repeats):
            report, seconds = timed(
                lambda: model.analysis.analyze_mcnp_lost_particles(
                    parsed, workers=workers,
                    max_parallel_scratch_bytes=
                        args.max_parallel_scratch_bytes))
            elapsed.append(seconds)
        if reference is None:
            reference = report
        output["configurations"].append({
            "workers": workers,
            "repeats": args.repeats,
            "seconds": elapsed,
            "median_seconds": statistics.median(elapsed),
            "minimum_seconds": min(elapsed),
            "maximum_seconds": max(elapsed),
            "matches_reference_report": report == reference,
            "summary": report["summary"],
        })

    rendered = json.dumps(output, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
