#!/usr/bin/env python3
"""Measure 2D viewer rendering separately from Python publication overhead.

Each worker count runs in a new process because the native pool reads its
worker limit during initialization. Use a representative model on HPC:

    python benchmarks/benchmark_viewer_pipeline.py --model MODEL.i \
        --workers 8 56 --resolution 1000 --repeats 5 --output viewer.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter


def _positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def _summary(samples):
    return {
        "median_s": statistics.median(samples),
        "min_s": min(samples),
        "max_s": max(samples),
        "samples_s": samples,
    }


def _example_model(ath):
    model = ath.Model("viewer pipeline benchmark")
    spheres = [ath.Sphere(0, 0, 0, radius=value) for value in (2, 4, 6)]
    box = ath.RPP(-8, 8, -8, 8, -8, 8)
    model.add_cell(region=-spheres[0], material=1)
    model.add_cell(region=-spheres[1] & +spheres[0], material=2)
    model.add_cell(region=-spheres[2] & +spheres[1], material=3)
    model.add_cell(region=-box & +spheres[2], material=4)
    return model


def _child_result(args):
    os.environ.update(
        OMP_NUM_THREADS=str(args.child_worker), OMP_DYNAMIC="FALSE",
        ALEA_NUM_THREADS=str(args.child_worker), OPENBLAS_NUM_THREADS="1")

    import aleathor as ath
    import pyalea._alea as _alea
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    model = ath.load(str(args.model)) if args.model else _example_model(ath)
    viewer = ath.viewer(
        model, axis=args.axis, value=args.position,
        bounds=tuple(args.bounds),
        pixel_size=(args.resolution, args.resolution),
        label_by="none", show_surface_labels=False)
    viewer.enable_performance_profiling(max_events=max(2048, args.repeats * 30))
    session = SliceSession(viewer)
    session.apply(record_history=False)
    plot = BokehSlicePlot(session)
    plot.show()

    # Warm native caches, NumPy dispatch, and Bokeh property machinery.
    warm = viewer.render()
    plot.apply_result(warm)
    viewer.performance_profile(clear=True)

    pipeline_samples = []
    render_samples = []
    result = None
    for _ in range(args.repeats):
        started = perf_counter()
        render_started = perf_counter()
        result = viewer.render()
        render_samples.append(perf_counter() - render_started)
        plot.apply_result(result)
        pipeline_samples.append(perf_counter() - started)

    publication_samples = []
    for _ in range(args.repeats):
        started = perf_counter()
        plot.apply_result(result)
        publication_samples.append(perf_counter() - started)

    profile = viewer.performance_profile()
    output = {
        "workers": args.child_worker,
        "backend": getattr(_alea, "PARALLEL_BACKEND", "unreported"),
        "native_extension": str(Path(_alea.__file__).resolve()),
        "model": str(args.model.resolve()) if args.model else "built-in",
        "resolution": list(result.stats.resolution),
        "repeats": args.repeats,
        "pipeline": _summary(pipeline_samples),
        "render_call": _summary(render_samples),
        "precomputed_publication": _summary(publication_samples),
        "phase_summary": profile["summary"],
        "payload": {
            "image_bytes": int(result.image_rgba.nbytes),
            "contour_segments": int(result.stats.contour_segments),
            "labels": len(result.labels or ()),
        },
    }
    plot.close()
    session.close()
    return output


def _child_command(args, worker):
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--child-worker", str(worker),
        "--resolution", str(args.resolution),
        "--repeats", str(args.repeats),
        "--axis", args.axis,
        "--position", str(args.position),
        "--bounds", *(str(value) for value in args.bounds),
    ]
    if args.model:
        command.extend(("--model", str(args.model.resolve())))
    return command


def _run_child(args, worker):
    completed = subprocess.run(
        _child_command(args, worker), capture_output=True, text=True)
    if completed.returncode:
        details = completed.stderr.strip() or completed.stdout.strip()
        if not details:
            details = "child process produced no diagnostic output"
        raise RuntimeError(
            "viewer benchmark child failed for workers={}:\n{}".format(
                worker, details))
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        details = completed.stdout.strip() or "<empty stdout>"
        if completed.stderr.strip():
            details += "\nstderr:\n" + completed.stderr.strip()
        raise RuntimeError(
            "viewer benchmark child returned invalid JSON for workers={}: "
            "{}\n{}".format(worker, exc, details)) from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--workers", type=_positive, nargs="+",
                        default=[1, 2, 4, 8])
    parser.add_argument("--resolution", type=_positive, default=1000)
    parser.add_argument("--repeats", type=_positive, default=5)
    parser.add_argument("--axis", choices=("x", "y", "z"), default="z")
    parser.add_argument("--position", type=float, default=0.0)
    parser.add_argument("--bounds", type=float, nargs=4,
                        default=(-8.0, 8.0, -8.0, 8.0))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--child-worker", type=_positive, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.bounds[0] >= args.bounds[1] or args.bounds[2] >= args.bounds[3]:
        parser.error("bounds must be ordered as u0 u1 v0 v1")
    if args.model and not args.model.is_file():
        parser.error("model file does not exist: {}".format(args.model))

    if args.child_worker:
        print(json.dumps(_child_result(args)))
        return 0

    runs = []
    for worker in args.workers:
        try:
            runs.append(_run_child(args, worker))
        except RuntimeError as exc:
            parser.exit(1, "error: {}\n".format(exc))
    report = {
        "schema": "aleathor.viewer-pipeline-benchmark/v1",
        "python": sys.version.split()[0],
        "runs": runs,
        "interpretation": (
            "pipeline and precomputed_publication stop before network transfer "
            "and browser paint; enable viewer profiling in a live notebook for "
            "those phases"),
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
