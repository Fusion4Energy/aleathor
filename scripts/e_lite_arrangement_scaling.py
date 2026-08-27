#!/usr/bin/env python3
"""Scale E-lite full-arrangement verification around the known defect."""

from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path
from time import monotonic

import aleathor as ath
import _alea

from e_lite_arrangement_acceptance import target_matches
from e_lite_bounded_acceptance import (
    MODEL,
    local_point_to_world,
    project_receipt_to_plane,
)


def emit(stage: str, **values: object) -> None:
    print(json.dumps({
        "stage": stage,
        "peak_rss_mib": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        **values,
    }, default=str), flush=True)


def coarse_options() -> dict:
    return dict(
        horizontal_rays=2, vertical_rays=2, max_rays=4,
        max_events=4096, max_events_per_ray=256,
        max_findings=128, max_components=128,
        max_output_bytes=2 * 1024 * 1024,
        max_scratch_bytes=4 * 1024 * 1024,
        max_coverage_fallbacks=128, max_coverage_hits=64,
        coverage_uniform_probes_per_ray=2,
        max_coverage_probes=256, max_coverage_findings=128,
        max_coverage_components=128, max_component_links=128,
        enable_critical_refinement=False, max_refinement_frontiers=16)


def tile_options() -> dict:
    return dict(
        max_events=4096, max_events_per_ray=256,
        max_findings=128, max_components=128,
        max_output_bytes=2 * 1024 * 1024,
        max_scratch_bytes=4 * 1024 * 1024,
        max_coverage_fallbacks=128, max_coverage_hits=64,
        max_coverage_probes=256, max_coverage_findings=128,
        max_coverage_components=128, max_component_links=128,
        max_refinement_frontiers=16,
        max_critical_tiles=16, max_critical_tile_sources=32,
        max_critical_scratch_bytes=8 * 1024 * 1024,
        max_curves_per_tile=512, max_critical_points=512,
        max_critical_probes=1024, max_critical_findings=128,
        max_critical_boundary_evidence=128, max_curve_pairs=8192,
        max_critical_sector_witnesses=2048,
        critical_tile_padding=0.01, critical_probe_radius=1.0e-4)


def receipt_summary(report: dict) -> dict:
    return {
        key: report.get(key) for key in (
            "arrangement_complete", "verification_stop_reason",
            "verification_tile_count", "verification_tiles_processed",
            "verification_tiles_queued", "verified_arrangement_page_count",
            "subdivided_verification_page_count",
            "incomplete_verification_page_count",
            "arrangement_pending_tile_count",
            "arrangement_base_tiles_queued",
            "verification_peak_parallel_workers",
            "verification_peak_parallel_scratch_bytes",
            "omitted_critical_finding_count", "critical_finding_count")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spans", nargs="+", type=float,
                        default=(1.0, 10.0, 30.0))
    parser.add_argument("--page-span", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--parallel-scratch-mib", type=int, default=80)
    parser.add_argument("--max-pages-per-span", type=int, default=512)
    parser.add_argument("--max-seconds-per-span", type=float, default=120.0)
    parser.add_argument(
        "--output", type=Path,
        default=Path("/tmp/e_lite_arrangement_scaling.json"))
    args = parser.parse_args()
    if (not args.spans or any(span <= 0.0 for span in args.spans) or
            args.page_span <= 0.0 or args.batch_size < 1 or
            args.workers < 1 or args.parallel_scratch_mib < 1 or
            args.max_pages_per_span < 1 or args.max_seconds_per_span <= 0.0):
        parser.error("spans, limits, batch size, workers, and scratch must be positive")
    if tuple(args.spans) != tuple(sorted(set(args.spans))):
        parser.error("spans must be unique and strictly increasing")

    run_started = monotonic()
    phase = monotonic()
    model = ath.load(MODEL, populate_regions=False)
    emit("model_loaded", seconds=monotonic() - phase,
         cells=model._sys.cell_count, surfaces=model._sys.surface_count)
    phase = monotonic()
    model._sys.prepare_query_acceleration()
    emit("queries_prepared", seconds=monotonic() - phase)
    openmp = {
        "core_enabled": bool(_alea.OPENMP_ENABLED),
        "core_max_threads": int(_alea.OPENMP_MAX_THREADS),
        "binding_enabled": bool(_alea.BINDING_OPENMP_ENABLED),
        "binding_max_threads": int(_alea.BINDING_OPENMP_MAX_THREADS),
    }
    emit("native_parallel_build", **openmp,
         requested_workers=args.workers)
    local_point, _projection = project_receipt_to_plane(model._sys)
    x, y, z = local_point_to_world(model._sys, local_point)

    output = {
        "model": MODEL,
        "centre_world_point": (x, y, z),
        "policy": {
            "spans": args.spans, "page_span": args.page_span,
            "batch_size": args.batch_size, "workers": args.workers,
            "parallel_scratch_mib": args.parallel_scratch_mib,
            "max_pages_per_span": args.max_pages_per_span,
            "max_seconds_per_span": args.max_seconds_per_span,
        },
        "native_parallel_build": openmp,
        "scales": [],
    }
    exit_code = 0
    for span in args.spans:
        half = 0.5 * span
        bounds = (x - half, x + half, y - half, y + half)
        scale_started = monotonic()
        coarse = model.analysis.screen_slice_transitions(
            axis="z", value=z, bounds=bounds, **coarse_options())
        emit("scale_coarse_completed", span=span,
             seconds=monotonic() - scale_started,
             findings=coarse["finding_count"],
             components=coarse["component_count"])

        common = dict(
            axis="z", value=z, bounds=bounds,
            max_tile_span=args.page_span, max_tiles=args.batch_size,
            max_findings=4096, tile_options=tile_options(),
            max_workers=args.workers,
            max_parallel_scratch_bytes=(
                args.parallel_scratch_mib * 1024 * 1024),
            max_subdivision_depth=4)
        report = coarse
        resume = False
        batches = 0
        benchmark_stop_reason = "none"
        while True:
            report = model.analysis.verify_slice_arrangement(
                report, **common, resume=resume)
            resume = True
            batches += 1
            elapsed = monotonic() - scale_started
            emit("scale_batch_completed", span=span, batches=batches,
                 seconds=elapsed, receipt=receipt_summary(report))
            if not report.get("verification_has_more", False):
                break
            if report.get("verification_tiles_processed", 0) >= \
                    args.max_pages_per_span:
                benchmark_stop_reason = "benchmark_page_budget"
                break
            if elapsed >= args.max_seconds_per_span:
                benchmark_stop_reason = "benchmark_time_budget"
                break

        matches = target_matches(report)
        summary = {
            "span": span,
            "bounds": bounds,
            "seconds": monotonic() - scale_started,
            "batches": batches,
            "benchmark_stop_reason": benchmark_stop_reason,
            "coarse": {
                key: coarse.get(key) for key in (
                    "complete", "stop_reason", "executed_rays",
                    "finding_count", "component_count")},
            "arrangement": receipt_summary(report),
            "target_match_count": len(matches),
            "first_target": matches[0] if matches else None,
            "peak_rss_mib": (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        }
        output["scales"].append(summary)
        output["total_seconds"] = monotonic() - run_started
        args.output.write_text(json.dumps(output, indent=2, default=str) + "\n")
        emit("scale_completed", span=span, seconds=summary["seconds"],
             batches=batches, benchmark_stop_reason=benchmark_stop_reason,
             arrangement=summary["arrangement"],
             target_match_count=len(matches))
        if (benchmark_stop_reason != "none" or
                not report.get("arrangement_complete", False) or not matches):
            emit("expansion_stopped", span=span,
                 reason=(benchmark_stop_reason if
                         benchmark_stop_reason != "none" else
                         report.get("verification_stop_reason", "no_target")))
            exit_code = 2
            break

    emit("matrix_completed", seconds=monotonic() - run_started,
         completed_scales=len(output["scales"]), output=str(args.output))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
