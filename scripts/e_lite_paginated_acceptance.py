#!/usr/bin/env python3
"""Capped 300-by-300 E-lite coarse screen plus local page verification."""

from __future__ import annotations

import argparse
import json
import pickle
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


OUTPUT = Path("/tmp/e_lite_paginated_acceptance.json")
CHECKPOINT = Path("/tmp/e_lite_paginated_acceptance.checkpoint.pickle")


def emit(stage: str, **values: object) -> None:
    payload = {
        "stage": stage,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        **values,
    }
    print(json.dumps(payload, default=str), flush=True)


def save_checkpoint(coarse, verified, completed_batches: int) -> None:
    temporary = CHECKPOINT.with_suffix(".tmp")
    temporary.write_bytes(pickle.dumps({
        "coarse": coarse,
        "verified": verified,
        "completed_batches": completed_batches,
    }, protocol=pickle.HIGHEST_PROTOCOL))
    temporary.replace(CHECKPOINT)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=1,
                        help="number of batches; 0 continues until complete")
    parser.add_argument("--resume", action="store_true",
                        help="resume the last page checkpoint and skip coarse screening")
    parser.add_argument("--workers", type=int, default=1,
                        help="requested parallel verification workers")
    parser.add_argument("--parallel-scratch-mib", type=int, default=320,
                        help="aggregate parallel scratch ceiling in MiB")
    args = parser.parse_args()
    if (args.batch_size < 1 or args.max_batches < 0 or args.workers < 1 or
            args.parallel_scratch_mib < 1):
        parser.error("batch size must be positive and max batches non-negative")
    started = monotonic()
    phase = monotonic()
    model = ath.load(MODEL, populate_regions=False)
    emit("model_loaded", seconds=monotonic() - phase,
         cells=model._sys.cell_count, surfaces=model._sys.surface_count)
    phase = monotonic()
    model._sys.prepare_query_acceleration()
    emit("queries_prepared", seconds=monotonic() - phase)

    local_point, _ = project_receipt_to_plane(model._sys)
    x, y, z = local_point_to_world(model._sys, local_point)
    bounds = (x - 150.0, x + 150.0, y - 150.0, y + 150.0)
    coarse_options = dict(
        horizontal_rays=121, vertical_rays=121, max_rays=242,
        max_events=65536, max_events_per_ray=512,
        max_findings=2048, max_components=2048,
        max_output_bytes=8 * 1024 * 1024,
        max_scratch_bytes=64 * 1024 * 1024,
        max_coverage_fallbacks=2048, max_coverage_hits=64,
        coverage_uniform_probes_per_ray=2,
        coverage_probe_selected_intervals=False,
        report_unowned_coverage=True,
        max_coverage_probes=512, max_coverage_findings=2048,
        max_coverage_components=2048, max_component_links=2048,
        enable_critical_refinement=False,
        max_refinement_frontiers=64,
    )
    if args.resume:
        if not CHECKPOINT.is_file():
            parser.error(f"checkpoint does not exist: {CHECKPOINT}")
        checkpoint = pickle.loads(CHECKPOINT.read_bytes())
        coarse = checkpoint["coarse"]
        verified = checkpoint["verified"]
        completed_batches = int(checkpoint["completed_batches"])
        batches_this_run = 0
        emit("verification_resumed", completed_batches=completed_batches,
             processed=verified["verification_tiles_processed"],
             total_tiles=verified["verification_tile_count"],
             checkpoint=str(CHECKPOINT))
    else:
        emit("coarse_started", bounds=bounds)
        phase = monotonic()
        coarse = model.analysis.screen_slice_transitions(
            axis="z", value=z, bounds=bounds, **coarse_options)
        coarse_target_candidates = [
            finding for finding in coarse["findings"]
            if finding.get("universe_id") == MCNP_UNIVERSE
            and finding.get("current_cell_id") == MCNP_CURRENT_CELL
            and finding.get("primary_surface_id") == MCNP_SURFACE
        ]
        emit("coarse_completed", seconds=monotonic() - phase,
             complete=coarse["complete"], stop_reason=coarse["stop_reason"],
             executed_rays=coarse["executed_rays"],
             physical_events_seen=coarse["physical_events_seen"],
             finding_count=coarse["finding_count"],
             component_count=coarse["component_count"],
             coverage_component_count=coarse["coverage_component_count"],
             target_candidate_count=len(coarse_target_candidates),
             retained_output_bytes=coarse["retained_output_bytes"])

    tile_options = dict(
        max_events=4096, max_events_per_ray=256,
        max_findings=128, max_components=128,
        max_output_bytes=2 * 1024 * 1024,
        max_scratch_bytes=4 * 1024 * 1024,
        max_coverage_fallbacks=128, max_coverage_hits=64,
        coverage_uniform_probes_per_ray=8,
        coverage_probe_selected_intervals=True,
        report_unowned_coverage=True,
        max_coverage_probes=256, max_coverage_findings=128,
        max_coverage_components=128, max_component_links=128,
        max_refinement_frontiers=16,
        max_critical_tiles=8, max_critical_tile_sources=32,
        max_critical_scratch_bytes=8 * 1024 * 1024,
        max_curves_per_tile=512, max_critical_points=512,
        max_critical_probes=1024, max_critical_findings=128,
        max_curve_pairs=8192, max_critical_sector_witnesses=2048,
        critical_tile_padding=0.02, critical_probe_radius=1e-4,
    )
    emit("verification_started", batch_size=args.batch_size,
         max_batches=args.max_batches, max_tile_span=0.2,
         resumed=args.resume)
    phase = monotonic()
    if not args.resume:
        verified = model.analysis.verify_slice_transition_components(
            coarse, axis="z", value=z, bounds=bounds,
            max_tile_span=0.2,
            max_tiles=args.batch_size, rays_per_tile=8, max_findings=4096,
            max_workers=args.workers,
            max_parallel_scratch_bytes=args.parallel_scratch_mib * 1024 * 1024,
            priority_points=((x, y),),
            tile_options=tile_options,
            progress=lambda done, total: emit(
                "verification_progress", processed=done, total_tiles=total))
        completed_batches = 1
        batches_this_run = 1
        save_checkpoint(coarse, verified, completed_batches)
    while (verified["verification_has_more"] and
           (args.max_batches == 0 or batches_this_run < args.max_batches)):
        verified = model.analysis.verify_slice_transition_components(
            verified, axis="z", value=z, bounds=bounds,
            max_tile_span=0.2, max_tiles=args.batch_size,
            rays_per_tile=8, max_findings=4096,
            max_workers=args.workers,
            max_parallel_scratch_bytes=args.parallel_scratch_mib * 1024 * 1024,
            priority_points=((x, y),), tile_options=tile_options,
            resume=True,
            progress=lambda done, total: emit(
                "verification_progress", processed=done,
                total_tiles=total))
        completed_batches += 1
        batches_this_run += 1
        save_checkpoint(coarse, verified, completed_batches)
    coarse_target_candidates = [
        finding for finding in coarse["findings"]
        if finding.get("universe_id") == MCNP_UNIVERSE
        and finding.get("current_cell_id") == MCNP_CURRENT_CELL
        and finding.get("primary_surface_id") == MCNP_SURFACE
    ]
    matches = [
        finding for finding in verified["critical_findings"]
        if finding["kind"] == "non_adjacent_transition"
        and finding["universe_id"] == MCNP_UNIVERSE
        and finding["current_cell_id"] == MCNP_CURRENT_CELL
        and finding["primary_surface_id"] == MCNP_SURFACE
        and finding["after_cell_id"] == 140583
    ]
    summary = {
        "model": MODEL, "bounds": bounds,
        "completed_batches": completed_batches,
        "total_seconds": monotonic() - started,
        "coarse": {
            key: coarse.get(key) for key in (
                "complete", "stop_reason", "executed_rays",
                "physical_events_seen", "finding_count", "component_count",
                "coverage_component_count", "retained_output_bytes")},
        "verification": {
            key: verified.get(key) for key in (
                "screen_complete", "screen_stop_reason",
                "verification_complete", "verification_stop_reason",
                "verification_component_count", "verification_tile_count",
                "verification_tiles_processed", "verification_tiles_queued",
                "omitted_verification_tile_candidate_count",
                "incomplete_verification_page_count",
                "verification_centered_retry_count",
                "verification_parallel_batch_count",
                "verification_peak_parallel_workers",
                "verification_peak_parallel_scratch_bytes",
                "omitted_critical_finding_count",
                "critical_finding_count")},
        "pages": verified["verification_pages"],
        "tiles": verified["critical_tiles"],
        "coarse_target_candidates": coarse_target_candidates,
        "target_matches": matches,
    }
    OUTPUT.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    emit("verification_completed", seconds=monotonic() - phase,
         receipt=summary["verification"], target_match_count=len(matches),
         output=str(OUTPUT))
    return 0 if matches else 2


if __name__ == "__main__":
    raise SystemExit(main())
