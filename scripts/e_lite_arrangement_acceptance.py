#!/usr/bin/env python3
"""Verify the known E-lite defect with a tiny forced-arrangement slice."""

from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path
from time import monotonic

import aleathor as ath

from e_lite_bounded_acceptance import (
    MCNP_CURRENT_CELL,
    MCNP_SURFACE,
    MCNP_UNIVERSE,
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


def target_matches(report):
    return [
        finding for finding in report.get("critical_findings", ())
        if finding.get("kind") == "non_adjacent_transition"
        and finding.get("universe_id") == MCNP_UNIVERSE
        and finding.get("current_cell_id") == MCNP_CURRENT_CELL
        and finding.get("primary_surface_id") == MCNP_SURFACE
        and finding.get("after_cell_id") == 140583
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-width", type=float, default=0.1)
    parser.add_argument("--page-span", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--parallel-scratch-mib", type=int, default=80)
    parser.add_argument(
        "--output", type=Path,
        default=Path("/tmp/e_lite_arrangement_acceptance.json"))
    args = parser.parse_args()
    if (args.half_width <= 0.0 or args.page_span <= 0.0 or
            args.batch_size < 1 or args.workers < 1 or
            args.parallel_scratch_mib < 1):
        parser.error("spans, batch size, workers, and scratch must be positive")

    started = monotonic()
    phase = monotonic()
    model = ath.load(MODEL, populate_regions=False)
    emit("model_loaded", seconds=monotonic() - phase,
         cells=model._sys.cell_count, surfaces=model._sys.surface_count)
    phase = monotonic()
    model._sys.prepare_query_acceleration()
    emit("queries_prepared", seconds=monotonic() - phase)

    local_point, projection = project_receipt_to_plane(model._sys)
    x, y, z = local_point_to_world(model._sys, local_point)
    bounds = (x - args.half_width, x + args.half_width,
              y - args.half_width, y + args.half_width)
    emit("viewport", world_point=(x, y, z), bounds=bounds,
         projection=projection)

    coarse_options = dict(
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
    phase = monotonic()
    coarse = model.analysis.screen_slice_transitions(
        axis="z", value=z, bounds=bounds, **coarse_options)
    emit("coarse_completed", seconds=monotonic() - phase,
         complete=coarse["complete"], findings=coarse["finding_count"],
         components=coarse["component_count"])

    tile_options = dict(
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
    common = dict(
        axis="z", value=z, bounds=bounds,
        max_tile_span=args.page_span, max_tiles=args.batch_size,
        max_findings=4096, tile_options=tile_options,
        max_workers=args.workers,
        max_parallel_scratch_bytes=args.parallel_scratch_mib * 1024 * 1024,
        max_subdivision_depth=4)
    phase = monotonic()
    report = model.analysis.verify_slice_arrangement(
        coarse, **common,
        progress=lambda done, total: emit(
            "arrangement_progress", processed=done, total=total))
    batches = 1
    while report.get("verification_has_more", False):
        report = model.analysis.verify_slice_arrangement(
            report, **common, resume=True,
            progress=lambda done, total: emit(
                "arrangement_progress", processed=done, total=total))
        batches += 1

    matches = target_matches(report)
    receipt = {
        "model": MODEL,
        "world_point": (x, y, z),
        "bounds": bounds,
        "coarse": {
            key: coarse.get(key) for key in (
                "complete", "stop_reason", "executed_rays",
                "finding_count", "component_count")},
        "arrangement": {
            key: report.get(key) for key in (
                "arrangement_complete", "verification_stop_reason",
                "verification_tile_count", "verification_tiles_processed",
                "verification_tiles_queued",
                "verified_arrangement_page_count",
                "subdivided_verification_page_count",
                "incomplete_verification_page_count",
                "verification_peak_parallel_workers",
                "verification_peak_parallel_scratch_bytes",
                "critical_finding_count")},
        "batches": batches,
        "target_matches": matches,
        "total_seconds": monotonic() - started,
    }
    args.output.write_text(json.dumps(receipt, indent=2, default=str) + "\n")
    emit("arrangement_completed", seconds=monotonic() - phase,
         receipt=receipt["arrangement"], target_match_count=len(matches),
         output=str(args.output))
    return 0 if report.get("arrangement_complete", False) and matches else 2


if __name__ == "__main__":
    raise SystemExit(main())
