#!/usr/bin/env python3
"""Memory-bounded scaling probe for progressively larger E-Lite slices."""

from __future__ import annotations

import argparse
import gc
import json
import math
import resource
import time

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
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(json.dumps({"stage": stage, "peak_rss_mib": peak_rss, **values},
                     default=str), flush=True)


def options_for_width(width: float, ray_spacing: float,
                      max_rays_per_axis: int) -> tuple[int, dict[str, object]]:
    rays_per_axis = min(
        max_rays_per_axis,
        max(8, int(math.ceil(width / ray_spacing)) + 1),
    )
    options: dict[str, object] = {
        "horizontal_rays": rays_per_axis,
        "vertical_rays": rays_per_axis,
        "max_rays": 2 * rays_per_axis,
        "max_events": 65536,
        "max_events_per_ray": 512,
        "max_findings": 2048,
        "max_components": 2048,
        "max_output_bytes": 8 * 1024 * 1024,
        "max_scratch_bytes": 64 * 1024 * 1024,
        "max_coverage_fallbacks": 2048,
        "max_coverage_hits": 64,
        "coverage_uniform_probes_per_ray": 2,
        # A broad screen samples coverage uniformly. Probing every selected
        # interval is reserved for the later localized pass; on a large view
        # it can consume the probe budget before all coarse rays execute.
        "coverage_probe_selected_intervals": False,
        "report_unowned_coverage": True,
        "max_coverage_probes": 512,
        "max_coverage_findings": 2048,
        "max_coverage_components": 2048,
        "max_component_links": 2048,
        "enable_critical_refinement": True,
        "max_refinement_frontiers": 64,
        "max_critical_tiles": 16,
        "max_critical_tile_sources": 128,
        "max_critical_scratch_bytes": 16 * 1024 * 1024,
        "max_curves_per_tile": 512,
        "max_critical_points": 1024,
        "max_critical_probes": 2048,
        "max_critical_findings": 512,
        "max_curve_pairs": 16384,
        "max_critical_sector_witnesses": 4096,
        "critical_tile_padding": 0.02,
        "critical_probe_radius": 1e-4,
    }
    return rays_per_axis, options


RECEIPT_KEYS = (
    "complete", "converged", "stop_reason", "requested_rays",
    "executed_rays", "events_checked", "physical_events_seen",
    "valid_transitions", "finding_count", "coverage_probe_count",
    "coverage_finding_count", "component_count",
    "coverage_component_count", "refinement_frontier_count",
    "omitted_refinement_frontier_count", "critical_complete",
    "critical_stop_reason", "critical_tile_seed_count",
    "critical_tile_count", "critical_tiles_processed",
    "critical_tiles_saturated", "critical_region_hits",
    "critical_region_candidates_scanned", "critical_curve_count",
    "critical_curves_culled", "critical_ranked_curves_omitted",
    "critical_active_segment_count", "critical_whole_curve_fallback_count",
    "critical_active_boundary_fallback_count",
    "critical_active_capacity_fallback_count",
    "critical_active_test_budget_fallback_count",
    "critical_curve_pair_tested_count", "critical_point_count",
    "critical_finding_count", "omitted_critical_finding_count",
    "peak_live_events", "peak_live_event_bytes", "peak_scratch_bytes",
    "peak_critical_scratch_bytes", "retained_output_bytes",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=float, nargs="+",
                        default=(1.0, 10.0, 100.0, 300.0))
    parser.add_argument("--ray-spacing", type=float, default=2.5)
    parser.add_argument("--max-rays-per-axis", type=int, default=128)
    parser.add_argument("--max-total-seconds", type=float, default=300.0,
                        help="stop before the next viewport after this time")
    args = parser.parse_args()
    if (any(width <= 0.0 for width in args.widths) or
            args.ray_spacing <= 0.0 or args.max_rays_per_axis < 2):
        parser.error("widths, ray spacing, and ray cap must be positive")

    emit("scaling_started", model=MODEL, widths=args.widths,
         ray_spacing=args.ray_spacing,
         max_rays_per_axis=args.max_rays_per_axis)
    started = time.monotonic()
    phase = time.monotonic()
    model = ath.load(MODEL, populate_regions=False)
    emit("model_loaded", seconds=time.monotonic() - phase,
         cells=model._sys.cell_count, surfaces=model._sys.surface_count)
    phase = time.monotonic()
    model._sys.prepare_query_acceleration()
    emit("query_acceleration_prepared", seconds=time.monotonic() - phase)

    local_point, _ = project_receipt_to_plane(model._sys)
    x, y, z = local_point_to_world(model._sys, local_point)
    emit("slice_center", point=(x, y, z))

    for index, width in enumerate(args.widths):
        elapsed = time.monotonic() - started
        if index and elapsed >= args.max_total_seconds:
            emit("scaling_stopped", reason="max_total_seconds",
                 elapsed_seconds=elapsed, next_width=width)
            break
        rays_per_axis, options = options_for_width(
            width, args.ray_spacing, args.max_rays_per_axis)
        half_width = 0.5 * width
        bounds = (x - half_width, x + half_width,
                  y - half_width, y + half_width)
        emit("slice_started", width=width, bounds=bounds,
             rays_per_axis=rays_per_axis, options=options)
        phase = time.monotonic()
        result = model._sys.transition_slice_screen(
            (0.0, 0.0, z), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0),
            *bounds, options=options,
        )
        seconds = time.monotonic() - phase
        target_findings = [
            finding for finding in result["critical_findings"]
            if finding["kind"] == "non_adjacent_transition"
            and finding["universe_id"] == MCNP_UNIVERSE
            and finding["current_cell_id"] == MCNP_CURRENT_CELL
            and finding["primary_surface_id"] == MCNP_SURFACE
        ]
        emit("slice_completed", width=width, seconds=seconds,
             rays_per_axis=rays_per_axis,
             target_finding_count=len(target_findings),
             receipt={key: result.get(key) for key in RECEIPT_KEYS})
        del result
        gc.collect()

    emit("scaling_completed", seconds=time.monotonic() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
