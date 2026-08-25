#!/usr/bin/env python3
"""Bounded Phase-5 acceptance probe for the known E-Lite lost particle."""

from __future__ import annotations

import json
import resource
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

import aleathor as ath
import numpy as np


MODEL = "/home/giovanni/projects/mcnp_files/E-lite_R250630.mcnp"
WORLD_POINT = (-209.2, 742.4, -319.9)
UNIVERSE_LOCAL_POINT = (769.2, 57.32, -319.9)
WORLD_DIRECTION = (-0.8471, -0.2643, -0.4611)
MCNP_UNIVERSE = 167
MCNP_CURRENT_CELL = 139259
MCNP_SURFACE = 140476
MCNP_LOCAL_POINT = (769.201, 57.3249, -319.938)
MCNP_LOCAL_DIRECTION = (0.0413341, -0.886371, -0.461127)
MCNP_CROSSING_DISTANCE = 5.33130e-05


def emit(stage: str, **values: object) -> None:
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; this acceptance target is Linux-only because MODEL is
    # an explicit local E-lite path.
    print(json.dumps({"stage": stage, "peak_rss_mib": peak_rss / 1024.0,
                      **values}, default=str), flush=True)


@contextmanager
def timed_phase(name: str, **values: object) -> Iterator[None]:
    """Emit unbuffered phase boundaries, including failures."""
    emit(f"{name}_started", **values)
    started = time.monotonic()
    try:
        yield
    except BaseException as exc:
        emit(f"{name}_failed", seconds=time.monotonic() - started,
             error_type=type(exc).__name__, error=str(exc))
        raise
    emit(f"{name}_completed", seconds=time.monotonic() - started)


def project_receipt_to_plane(system) -> tuple[tuple[float, float, float], dict]:
    """Intersect the rounded MCNP receipt trajectory with its exact plane."""
    node = system.surface_node(MCNP_SURFACE, 1)
    if node is None:
        node = system.surface_node(MCNP_SURFACE, -1)
    if node is None:
        raise RuntimeError(f"surface {MCNP_SURFACE} has no primitive node")
    primitive = system.node_primitive_data(node)
    if primitive.get("type") != 1:
        raise RuntimeError(f"surface {MCNP_SURFACE} is not a plane")

    normal = (primitive["a"], primitive["b"], primitive["c"])
    residual = (sum(normal[i] * MCNP_LOCAL_POINT[i] for i in range(3))
                + primitive["d"])
    directional_derivative = sum(
        normal[i] * MCNP_LOCAL_DIRECTION[i] for i in range(3)
    )
    if directional_derivative == 0.0:
        raise RuntimeError("MCNP trajectory is parallel to the reported surface")
    parameter = -residual / directional_derivative
    point = tuple(
        MCNP_LOCAL_POINT[i] + parameter * MCNP_LOCAL_DIRECTION[i]
        for i in range(3)
    )
    return point, {
        "surface_node": node,
        "plane": primitive,
        "printed_point_residual": residual,
        "trajectory_parameter": parameter,
    }


def local_point_to_world(system, local_point: tuple[float, float, float]) \
        -> tuple[float, float, float]:
    """Recover the active occurrence's affine frame from bounded queries."""
    def owner_at(point: tuple[float, float, float]) -> dict:
        coverage = system.find_all_cells_coverage(
            *point, max_hits=64, universe_id=0, universe_depth=-1)
        owners = coverage["owners"]
        if coverage["truncated"] or len(owners) != 1:
            raise RuntimeError("cannot recover a unique occurrence transform")
        return owners[0]

    anchor = owner_at(WORLD_POINT)
    local_anchor = np.array([
        anchor["local_x"], anchor["local_y"], anchor["local_z"]])
    epsilon = 1.0e-3
    world_to_local = np.empty((3, 3))
    for axis in range(3):
        shifted = list(WORLD_POINT)
        shifted[axis] += epsilon
        owner = owner_at(tuple(shifted))
        if owner["parent_occurrence_key"] != anchor["parent_occurrence_key"]:
            raise RuntimeError("finite-difference query left the occurrence")
        shifted_local = np.array([
            owner["local_x"], owner["local_y"], owner["local_z"]])
        world_to_local[:, axis] = (shifted_local - local_anchor) / epsilon
    world_delta = np.linalg.solve(
        world_to_local, np.asarray(local_point) - local_anchor)
    return tuple(np.asarray(WORLD_POINT) + world_delta)


def main() -> int:
    emit("acceptance_started", model=MODEL)
    with timed_phase("ath_load", model=MODEL):
        model = ath.load(MODEL, populate_regions=False)
    system = model._sys
    emit("model_loaded", cells=system.cell_count, surfaces=system.surface_count,
         python_regions=len(model._regions))

    with timed_phase("query_acceleration"):
        system.prepare_query_acceleration()

    with timed_phase("receipt_point_queries"):
        for name, point in (("reported_world", WORLD_POINT),
                            ("local_as_world_control", UNIVERSE_LOCAL_POINT)):
            coverage = system.find_all_cells_coverage(
                *point, max_hits=64, universe_id=0, universe_depth=-1)
            emit(name, point=point, kind=coverage["kind"],
                 truncated=coverage["truncated"],
                 hit_count=coverage["hit_count"], owners=coverage["owners"])

    with timed_phase("crossing_side_queries"):
        for distance in (1e-4, 1e-3, 1e-2, 5e-2, 1e-1):
            for sign in (-1.0, 1.0):
                point = tuple(
                    WORLD_POINT[i] + sign * distance * WORLD_DIRECTION[i]
                    for i in range(3)
                )
                coverage = system.find_all_cells_coverage(
                    *point, max_hits=64, universe_id=0, universe_depth=-1)
                emit("crossing_side", distance=sign * distance, point=point,
                     kind=coverage["kind"], truncated=coverage["truncated"],
                     hit_count=coverage["hit_count"], owners=coverage["owners"])

    # MCNP's detailed lost-particle receipt is in the active universe's local
    # frame. Diagnose it there directly, without reconstructing a world point
    # from the separately printed and heavily rounded event-log coordinates.
    with timed_phase("mcnp_printed_local_transition"):
        printed_transition = model.analysis.check_transition(
            universe=MCNP_UNIVERSE,
            current_cell=MCNP_CURRENT_CELL,
            surface=MCNP_SURFACE,
            point=MCNP_LOCAL_POINT,
            direction=MCNP_LOCAL_DIRECTION,
            probe_distance=MCNP_CROSSING_DISTANCE,
            max_probe_distance=8.0 * MCNP_CROSSING_DISTANCE,
            max_coverage_hits=256,
        )
        emit("mcnp_local_transition", receipt={
                 "universe": MCNP_UNIVERSE,
                 "current_cell": MCNP_CURRENT_CELL,
                 "surface": MCNP_SURFACE,
                 "point": MCNP_LOCAL_POINT,
                 "direction": MCNP_LOCAL_DIRECTION,
                 "crossing_distance": MCNP_CROSSING_DISTANCE,
             }, result=printed_transition)

    with timed_phase("mcnp_projected_local_transition"):
        projected_point, projection = project_receipt_to_plane(system)
        projected_transition = model.analysis.check_transition(
            universe=MCNP_UNIVERSE,
            current_cell=MCNP_CURRENT_CELL,
            surface=MCNP_SURFACE,
            point=projected_point,
            direction=MCNP_LOCAL_DIRECTION,
            probe_distance=MCNP_CROSSING_DISTANCE,
            max_probe_distance=8.0 * MCNP_CROSSING_DISTANCE,
            max_coverage_hits=256,
        )
        emit("mcnp_projected_local_transition", point=projected_point,
             projection=projection, result=projected_transition)

    with timed_phase("mcnp_local_coverage_ladder"):
        for distance in (0.0, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5,
                         MCNP_CROSSING_DISTANCE, 1.0e-4, 1.0e-3):
            signs = (0.0,) if distance == 0.0 else (-1.0, 1.0)
            for sign in signs:
                offset = sign * distance
                point = tuple(
                    projected_point[i] + offset * MCNP_LOCAL_DIRECTION[i]
                    for i in range(3)
                )
                coverage = system.find_all_cells_coverage(
                    *point, max_hits=256, universe_id=MCNP_UNIVERSE,
                    universe_depth=-1)
                emit("mcnp_local_coverage", distance=offset, point=point,
                     kind=coverage["kind"], truncated=coverage["truncated"],
                     hit_count=coverage["hit_count"],
                     owners=coverage["owners"])

    # MCNP prints the world-space triplet on the ``sur`` line and the active
    # universe-local triplet on the following continuation line. The point
    # query above independently verifies this transform for this receipt.
    projected_world_point = local_point_to_world(system, projected_point)
    emit("projected_world_point", point=projected_world_point)
    x, y, z = projected_world_point
    options = dict(
        horizontal_rays=8, vertical_rays=8, max_rays=16,
        max_events=4096, max_events_per_ray=256, max_findings=128,
        max_components=128, max_output_bytes=2 * 1024 * 1024,
        max_scratch_bytes=4 * 1024 * 1024, max_coverage_fallbacks=128,
        max_coverage_hits=64, coverage_uniform_probes_per_ray=8,
        coverage_probe_selected_intervals=True, report_unowned_coverage=True,
        max_coverage_probes=256, max_coverage_findings=128,
        max_coverage_components=128, max_component_links=128,
        enable_critical_refinement=True, max_refinement_frontiers=16,
        max_critical_tiles=8, max_critical_tile_sources=32,
        max_critical_scratch_bytes=8 * 1024 * 1024,
        max_curves_per_tile=512,
        max_critical_points=512, max_critical_probes=1024,
        max_critical_findings=128,
        max_curve_pairs=8192, max_critical_sector_witnesses=2048,
        critical_tile_padding=0.02, critical_probe_radius=1e-4,
    )
    half_width = 0.1
    bounds = (x - half_width, x + half_width,
              y - half_width, y + half_width)
    with timed_phase("transition_slice_screen", bounds=bounds,
                     options=options):
        result = system.transition_slice_screen(
            (0.0, 0.0, z), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0),
            *bounds, options=options)
    keys = (
        "complete", "converged", "stop_reason", "critical_complete",
        "critical_stop_reason", "finding_count", "coverage_finding_count",
        "component_count", "coverage_component_count", "critical_tile_count",
        "critical_region_hits", "critical_region_candidates_scanned",
        "critical_curve_count", "critical_curves_culled",
        "critical_ranked_curves_omitted",
        "critical_active_boundary_test_count",
        "critical_active_boundary_fallback_count",
        "critical_active_capacity_fallback_count",
        "critical_active_test_budget_fallback_count",
        "critical_active_unsupported_parabola_fallback_count",
        "critical_active_unsupported_hyperbola_fallback_count",
        "critical_active_unsupported_quartic_fallback_count",
        "critical_active_unsupported_polygon_fallback_count",
        "critical_active_unsupported_point_fallback_count",
        "critical_active_unsupported_other_fallback_count",
        "critical_active_evaluation_line_fallback_count",
        "critical_active_evaluation_closed_conic_fallback_count",
        "critical_active_evaluation_general_conic_fallback_count",
        "critical_active_evaluation_quartic_fallback_count",
        "critical_active_evaluation_polygon_fallback_count",
        "critical_active_evaluation_other_fallback_count",
        "critical_active_open_conic_canonical_fallback_count",
        "critical_active_open_conic_breakpoint_fallback_count",
        "critical_active_segment_count",
        "critical_whole_curve_fallback_count",
        "critical_occurrence_seed_points", "critical_occurrence_paths",
        "critical_occurrence_universe_queries",
        "critical_root_region_fallbacks",
        "critical_unsupported_curve_count",
        "critical_unsupported_parabola_curve_count",
        "critical_unsupported_hyperbola_curve_count",
        "critical_unsupported_quartic_curve_count",
        "critical_unsupported_other_curve_count",
        "critical_unsupported_curve_pair_count",
        "critical_unsupported_general_conic_pair_count",
        "critical_unsupported_quartic_pair_count",
        "critical_unsupported_quartic_line_pair_count",
        "critical_unsupported_quartic_closed_conic_pair_count",
        "critical_unsupported_quartic_general_conic_pair_count",
        "critical_unsupported_quartic_quartic_pair_count",
        "critical_unsupported_quartic_other_pair_count",
        "critical_unsupported_polygon_pair_count",
        "critical_unsupported_other_pair_count",
        "critical_curve_pair_candidate_count",
        "critical_curve_pair_tested_count",
        "critical_pair_intersection_point_count",
        "critical_point_count", "critical_probe_finding_count",
        "critical_finding_count", "omitted_critical_finding_count",
        "critical_sector_gap_witness_count",
        "critical_sector_overlap_witness_count",
        "critical_sector_unresolved_witness_count",
        "peak_scratch_bytes", "peak_critical_scratch_bytes",
    )
    emit("slice", bounds=bounds,
         summary={key: result.get(key) for key in keys},
         findings=result["findings"][:8],
         critical_findings=result["critical_findings"][:8],
         coverage_findings=result["coverage_findings"][:8])
    matches = [finding for finding in result["critical_findings"]
               if finding["kind"] == "non_adjacent_transition"
               and finding["universe_id"] == MCNP_UNIVERSE
               and finding["current_cell_id"] == MCNP_CURRENT_CELL
               and finding["primary_surface_id"] == MCNP_SURFACE
               and finding["after_cell_id"] == 140583]
    if not matches:
        raise RuntimeError("bounded slice did not reproduce the E-Lite defect")
    emit("slice_reproduced_mcnp_defect", finding=matches[0])
    emit("acceptance_completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
