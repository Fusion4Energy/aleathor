# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the transport-style geometry validator (Python side).

These assert structured fields and counts, not rendered images.
"""

import pytest

import aleathor as ath


# ---------------------------------------------------------------------------
# Fixtures: synthetic geometries with known validation outcomes
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_model():
    """Concentric spheres, fully nested, no gaps or overlaps."""
    m = ath.Model("clean")
    a = ath.Sphere(0, 0, 0, radius=3.0)
    b = ath.Sphere(0, 0, 0, radius=6.0)
    m.add_cell(region=-a, material=1, density=1.0, name="core")
    m.add_cell(region=-b & +a, material=2, density=1.0, name="shell")
    return m


@pytest.fixture
def overlap_model():
    """Inner sphere cell not excluded from the outer sphere cell -> overlap."""
    m = ath.Model("overlap")
    big = ath.Sphere(0, 0, 0, radius=8.0)
    small = ath.Sphere(0, 0, 0, radius=3.0)
    m.add_cell(region=-big, material=1, density=1.0, name="big")
    m.add_cell(region=-small, material=2, density=2.0, name="small")
    return m


@pytest.fixture
def gap_model():
    """Core and outer shell with an undefined gap between them."""
    m = ath.Model("gap")
    s2 = ath.Sphere(0, 0, 0, radius=2.0)
    s4 = ath.Sphere(0, 0, 0, radius=4.0)
    s6 = ath.Sphere(0, 0, 0, radius=6.0)
    m.add_cell(region=-s2, material=1, density=1.0, name="core")
    m.add_cell(region=-s6 & +s4, material=2, density=1.0, name="shell")
    return m


# ---------------------------------------------------------------------------
# Return shape and types
# ---------------------------------------------------------------------------

def test_return_shape(clean_model):
    result = clean_model.analysis.validate_geometry(ray_count=200, seed=1)
    assert isinstance(result, ath.ValidationResult)
    # Stats keys present.
    for key in ("crossings_checked", "adjacency_hits", "exact_queries",
                "ambiguous_crossings", "incomplete_rays",
                "incomplete_slice_samples", "truncated"):
        assert key in result.stats
    assert result.incomplete is False
    assert isinstance(result.errors, list)


def test_error_dict_fields(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=200, seed=1, allow_exterior_void=True)
    assert len(result) > 0
    err = result.errors[0]
    for key in ("type", "type_id", "previous_cell_id", "found_cell_id",
                "expected_neighbor_cell_id", "surface_id", "universe_depth",
                "crossing_point", "sample_point", "direction", "t", "offset",
                "flags", "flag_names", "cause", "cause_id"):
        assert key in err
    assert isinstance(err["crossing_point"], tuple) and len(err["crossing_point"]) == 3
    assert isinstance(err["sample_point"], tuple) and len(err["sample_point"]) == 3
    assert isinstance(err["direction"], tuple) and len(err["direction"]) == 3
    assert isinstance(err["flag_names"], list)
    assert err["type"] in ath.ValidationResult.ERROR_TYPES


def test_breakpoint_budget_reports_incomplete_ray(clean_model):
    result = clean_model.analysis.validate_ray(
        (-10.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        t_max=20.0, max_breakpoints=1)
    assert result.incomplete is True
    assert result.stats["incomplete_rays"] == 1
    assert result.stats["incomplete_slice_samples"] == 0
    error = result.filter("incomplete_ray")[0]
    assert error["cause_id"] != 0
    assert isinstance(error["cause"], str) and error["cause"]
    assert result.component_report()["incomplete"] is True


def test_incomplete_status_uses_counters_and_retained_findings():
    assert ath.ValidationResult({"incomplete_rays": 1}).incomplete is True
    assert ath.ValidationResult({"incomplete_slice_samples": 1}).incomplete is True
    assert ath.ValidationResult({"errors": [
        {"type": "incomplete_ray"}]}).incomplete is True
    assert ath.ValidationResult({"errors": [
        {"type": "incomplete_slice_sample"}]}).incomplete is True


# ---------------------------------------------------------------------------
# Error-type detection
# ---------------------------------------------------------------------------

def test_slice_event_provenance(overlap_model):
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    err = res.errors[0]
    assert err["source"] == "slice_curve"
    assert isinstance(err["curve_index"], int)
    assert isinstance(err["component_index"], int)
    assert isinstance(err["uv"], tuple) and len(err["uv"]) == 2
    # The overlap boundary is the r=3 sphere circle: uv lies on radius 3.
    import math
    assert math.isclose(math.hypot(*err["uv"]), 3.0, abs_tol=0.05)


def test_slice_viewport_edge_is_ambiguous_not_overlap(overlap_model):
    # The small sphere touches this viewport at exactly one point. There is no
    # in-viewport extent from which to claim a confirmed overlap.
    result = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(3.0, 10.0, -1.0, 1.0),
        allow_exterior_void=True, max_errors=20)
    assert result.summary.get("overlap_after_crossing", 0) == 0
    assert result.summary.get("ambiguous_boundary", 0) > 0
    assert all("viewport_edge" in error["flag_names"]
               for error in result.errors)


def test_validation_components_cluster_raw_boundary_samples():
    result = ath.ValidationResult({
        "errors": [
            {"type": "overlap_after_crossing", "primitive_id": 9,
             "surface_id": 10, "previous_cell_id": 1,
             "found_cell_id": 2, "secondary_cell_id": 3,
             "expected_neighbor_cell_id": -1,
             "crossing_point": (1.0, 2.0, 3.0)},
            {"type": "overlap_after_crossing", "primitive_id": 9,
             "surface_id": 10, "previous_cell_id": 1,
             "found_cell_id": 2, "secondary_cell_id": 3,
             "expected_neighbor_cell_id": -1,
             "crossing_point": (2.0, 4.0, 3.0)},
            {"type": "non_adjacent_transition", "primitive_id": 11,
             "surface_id": 12, "previous_cell_id": 1,
             "found_cell_id": 2, "secondary_cell_id": -1,
             "expected_neighbor_cell_id": 4,
             "crossing_point": (5.0, 6.0, 7.0)},
        ],
    })
    components = result.components()
    assert len(components) == 2
    overlap = next(component for component in components
                   if component["category"] == "overlap")
    assert overlap["sample_count"] == 2
    assert overlap["owner_cell_ids"] == [1, 2, 3]
    assert overlap["world_bounds"] == (1.0, 2.0, 2.0, 4.0, 3.0, 3.0)
    topology = next(component for component in components
                    if component["subtype"] == "non_adjacent_transition")
    assert topology["evidence_level"] == "topology_evidence"
    report = result.component_report(max_components=1)
    assert report["component_count"] == 2
    assert report["published_component_count"] == 1
    assert report["omitted_component_count"] == 1
    assert report["components"][0]["category"] == "overlap"
    assert report["components"][0]["rank"] == 1
    with pytest.raises(ValueError, match="max_components"):
        result.components(max_components=-1)
    partial = ath.ValidationResult({"sample_limited_curves": 1,
                                    "errors": result.errors[:1]})
    assert partial.components()[0]["validation_incomplete"] is True


def test_coverage_at_preserves_competing_point_owners(overlap_model):
    coverage = overlap_model.analysis.coverage_at(0.0, 0.0, 0.0)
    assert coverage["kind"] == "overlap"
    assert coverage["category"] == "overlap"
    assert sorted(owner["cell_id"] for owner in coverage["owners"]) == [1, 2]
    assert coverage["truncated"] is False
    assert all("occurrence_key" in hit for hit in coverage["hits"])
    capped = overlap_model.analysis.coverage_at(0.0, 0.0, 0.0, max_hits=1)
    assert capped["kind"] == "truncated"
    assert capped["category"] == "inconclusive"


def test_coverage_at_keeps_competing_terminal_owners_at_unequal_depths():
    import aleathor as ath

    model = ath.Model()
    sphere = ath.Sphere(0.0, 0.0, 0.0, radius=2.0)
    model.add_cell(region=-sphere, cell_id=1, material=1)
    model.add_cell(region=-sphere, cell_id=2, fill=8)
    model.add_cell(region=-sphere, cell_id=3, material=2, universe=8)

    coverage = model.analysis.coverage_at(0.0, 0.0, 0.0)
    assert coverage["kind"] == "overlap"
    assert sorted(owner["cell_id"] for owner in coverage["owners"]) == [1, 3]
    assert {hit["cell_id"] for hit in coverage["hits"]} == {1, 2, 3}

    local_scan = model.slice.local_coverage_components(
        axis="z", value=0.0, bounds=(-1.0, 1.0, -1.0, 1.0),
        resolution=(8, 8), required_domain=(-1.0, 1.0, -1.0, 1.0))
    assert local_scan["report"]["incomplete"] is False
    assert local_scan["report"]["incomplete_point_count"] == 0
    assert local_scan["report"]["component_count"] == 1
    assert local_scan["report"]["components"][0]["category"] == "overlap"
    assert local_scan["report"]["components"][0]["owner_cell_ids"] == [1, 3]

    local = model.get_universe(8).coverage_at(0.0, 0.0, 0.0)
    assert local["kind"] == "unique"
    assert [owner["cell_id"] for owner in local["owners"]] == [3]
    assert local["owners"][0]["depth"] == 0
    assert local["owners"][0]["parent_occurrence_key"] == 0
    assert local["starting_universe"] == 8

    outside = model.get_universe(8).coverage_at(3.0, 0.0, 0.0)
    assert outside["kind"] == "gap"
    assert outside["owners"] == []


def test_local_coverage_owner_cap_is_reported_incomplete():
    import aleathor as ath

    model = ath.Model()
    sphere = ath.Sphere(0.0, 0.0, 0.0, radius=2.0)
    for cell_id in range(1, 34):
        model.add_cell(region=-sphere, cell_id=cell_id, material=1)

    report = model.slice.local_coverage_components(
        axis="z", value=0.0, bounds=(-1.0, 1.0, -1.0, 1.0),
        resolution=(4, 4), required_domain=(-1.0, 1.0, -1.0, 1.0))["report"]

    assert report["incomplete"] is True
    assert report["incomplete_point_count"] == 16
    assert report["native_stats"]["truncated_fallbacks"] == 16
    assert report["components"] == []


def test_check_transition_uses_exact_surface_adjacency_and_tied_evidence():
    import aleathor as ath

    model = ath.Model()
    primary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=901)
    tied = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=902)
    model.add_cell(region=-primary, cell_id=91)
    model.add_cell(region=+tied, cell_id=92)

    witness = dict(
        universe=0, current_cell=91, surface=901,
        point=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
    non_adjacent = model.analysis.check_transition(**witness)
    assert non_adjacent["kind"] == "non_adjacent_transition"
    assert non_adjacent["after_cell_id"] == 92
    assert non_adjacent["used_coverage_fallback"] is True
    assert non_adjacent["stable"] is True

    chain_model = ath.Model()
    chain_primary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=903)
    chain_tied = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=904)
    chain_model.add_cell(region=-chain_primary & -chain_tied, cell_id=93)
    chain_model.add_cell(region=+chain_tied, cell_id=94)
    chained = chain_model.analysis.check_transition(
        universe=0, current_cell=93, surface=903,
        point=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
    assert chained["kind"] == "surface_chain_corner"
    assert chained["connecting_surface_id"] == 904
    assert chained["tied_surface_connects"] is True

    valid_model = ath.Model()
    boundary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=911)
    valid_model.add_cell(region=-boundary, cell_id=101)
    valid_model.add_cell(region=+boundary, cell_id=102)
    valid = valid_model.analysis.check_transition(
        universe=0, current_cell=101, surface=911,
        point=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
    assert valid["kind"] == "valid"
    assert valid["after_cell_id"] == 102
    assert valid["coverage_fallbacks"] == 0
    assert valid["evidence_level"] == "exact_adjacency"


def test_check_transition_resolves_both_sense_cell_from_probe_containment():
    import aleathor as ath

    model = ath.Model()
    primary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=915)
    duplicate = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=916)
    gate = ath.Plane(0.0, 1.0, 0.0, 0.0, surface_id=917)
    current = ((-primary & -gate) | (+primary & +gate))
    model.add_cell(region=current, cell_id=105)
    model.add_cell(region=+duplicate & -gate, cell_id=106)

    result = model.analysis.check_transition(
        universe=0, current_cell=105, surface=915,
        point=(0.0, -1.0, 0.0), direction=(1.0, 0.0, 0.0))

    assert result["current_sense"] == 2
    assert result["current_before_contains"] is True
    assert result["current_after_contains"] is False
    assert result["kind"] == "non_adjacent_transition"
    assert result["after_cell_id"] == 106
    assert result["used_coverage_fallback"] is True


def test_critical_refinement_solves_distinct_intersecting_curves():
    model = ath.Model()
    model.add_cell(
        -ath.Sphere(0, 0, 0, radius=2, surface_id=1), cell_id=1)
    model.add_cell(
        -ath.Sphere(1, 0, 0, radius=2, surface_id=2), cell_id=2)

    result = model.analysis.screen_slice_transitions(
        axis="z", value=0, bounds=(-3, 3, -3, 3),
        horizontal_rays=2, vertical_rays=2,
        enable_critical_refinement=True, critical_full_view=True,
        occurrence_discovery="exhaustive",
        max_critical_scratch_bytes=16 * 1024 * 1024)

    assert result["critical_complete"] is True
    assert result["critical_curve_pair_tested_count"] == 1
    # The two radius-2 circles, a unit apart, intersect at two points.
    assert result["critical_pair_intersection_point_count"] == 2
    assert any(finding["category"] == "overlap"
               for finding in result["critical_findings"])


def test_transition_slice_screen_streams_findings_with_explicit_limits():
    valid_model = ath.Model()
    boundary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=921)
    valid_model.add_cell(region=-boundary, cell_id=121)
    valid_model.add_cell(region=+boundary, cell_id=122)
    clean = valid_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-2.0, 2.0, -1.0, 1.0),
        horizontal_rays=4, vertical_rays=3)
    assert clean["complete"] is True
    assert clean["converged"] is False
    assert clean["sampled"] is True
    assert clean["executed_rays"] == 7
    assert clean["valid_transitions"] == 4
    assert clean["findings"] == []
    assert clean["peak_live_event_bytes"] <= 16 * 1024 * 1024

    broken_model = ath.Model()
    left = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=931)
    right = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=932)
    broken_model.add_cell(region=-left, cell_id=131)
    broken_model.add_cell(region=+right, cell_id=132)
    broken = broken_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-2.0, 2.0, -1.0, 1.0),
        horizontal_rays=4, vertical_rays=0)
    assert broken["complete"] is True
    assert len(broken["findings"]) == 4
    assert broken["component_count"] == 1
    assert len(broken["components"]) == 1
    component = broken["components"][0]
    assert component["kind"] == "non_adjacent_transition"
    assert component["category"] == "transition"
    assert component["finding_count"] == 4
    assert component["uv_min"] == pytest.approx((0.0, -0.75))
    assert component["uv_max"] == pytest.approx((0.0, 0.75))
    assert {finding["kind"] for finding in broken["findings"]} == {
        "non_adjacent_transition"}
    assert all(finding["category"] == "transition"
               for finding in broken["findings"])
    assert all(finding["world_point"][0] == pytest.approx(0.0)
               for finding in broken["findings"])

    limited = broken_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-2.0, 2.0, -1.0, 1.0),
        horizontal_rays=4, vertical_rays=0, max_findings=1)
    assert limited["complete"] is False
    assert limited["stop_reason"] == "max_findings"
    assert len(limited["findings"]) == 1

    adaptive = broken_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-2.0, 2.0, -1.0, 1.0),
        horizontal_rays=2, vertical_rays=0, max_rays=8,
        max_refinement_depth=1,
        refine_signals=broken_model.analysis.TRANSITION_REFINE_FINDING)
    assert adaptive["complete"] is True
    assert adaptive["converged"] is False
    assert adaptive["refinement_status"] == "max_depth"
    assert adaptive["executed_rays"] == 3
    assert adaptive["refined_rays_executed"] == 1
    refined = [finding for finding in adaptive["findings"]
               if finding["refinement_depth"] == 1]
    assert len(refined) == 1
    assert refined[0]["base_ray_index"] is None
    assert refined[0]["transverse_coordinate"] == pytest.approx(0.0)

    refinement_limited = broken_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-2.0, 2.0, -1.0, 1.0),
        horizontal_rays=2, vertical_rays=0, max_rays=2,
        max_refinement_depth=1,
        refine_signals=broken_model.analysis.TRANSITION_REFINE_FINDING)
    assert refinement_limited["complete"] is False
    assert refinement_limited["converged"] is False
    assert refinement_limited["stop_reason"] == "max_rays"
    assert refinement_limited["refinement_status"] == "stopped"

    critical = broken_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-2.0, 2.0, -1.0, 1.0),
        horizontal_rays=4, vertical_rays=0,
        enable_critical_refinement=True, critical_tile_padding=0.1)
    assert critical["complete"] is True
    assert critical["critical_enabled"] is True
    assert critical["critical_complete"] is True
    assert critical["critical_scope"] == "suspicious_tiles"
    assert critical["critical_stage"] == "sector_coverage"
    assert critical["critical_stop_reason"] == "none"
    assert critical["critical_tiles_processed"] == 1
    assert critical["critical_region_hits"] > 0
    assert critical["critical_curve_count"] > 0
    assert critical["critical_active_boundary_test_count"] > 0
    assert "critical_active_boundary_fallback_count" in critical
    assert critical["critical_active_segment_count"] > 0
    assert "critical_whole_curve_fallback_count" in critical
    assert "critical_active_unsupported_parabola_fallback_count" in critical
    assert "critical_active_unsupported_hyperbola_fallback_count" in critical
    assert "critical_active_unsupported_quartic_fallback_count" in critical
    assert "critical_active_unsupported_polygon_fallback_count" in critical
    assert "critical_active_unsupported_point_fallback_count" in critical
    assert "critical_active_unsupported_other_fallback_count" in critical
    assert "critical_active_evaluation_line_fallback_count" in critical
    assert "critical_active_evaluation_closed_conic_fallback_count" in critical
    assert "critical_active_evaluation_general_conic_fallback_count" in critical
    assert "critical_active_evaluation_quartic_fallback_count" in critical
    assert "critical_active_evaluation_polygon_fallback_count" in critical
    assert "critical_active_evaluation_other_fallback_count" in critical
    assert "critical_active_open_conic_canonical_fallback_count" in critical
    assert "critical_active_open_conic_breakpoint_fallback_count" in critical
    assert "critical_unsupported_parabola_curve_count" in critical
    assert "critical_unsupported_hyperbola_curve_count" in critical
    assert "critical_unsupported_quartic_curve_count" in critical
    assert "critical_unsupported_other_curve_count" in critical
    assert "critical_unsupported_general_conic_pair_count" in critical
    assert "critical_unsupported_quartic_pair_count" in critical
    assert "critical_unsupported_quartic_line_pair_count" in critical
    assert "critical_unsupported_quartic_closed_conic_pair_count" in critical
    assert "critical_unsupported_quartic_general_conic_pair_count" in critical
    assert "critical_unsupported_quartic_quartic_pair_count" in critical
    assert "critical_unsupported_quartic_other_pair_count" in critical
    assert "critical_unsupported_polygon_pair_count" in critical
    assert "critical_unsupported_other_pair_count" in critical
    assert "critical_ranked_curves_omitted" in critical
    assert critical["peak_critical_curves"] <= 1024
    assert critical["critical_point_count"] > 0
    assert critical["critical_probe_count"] > 0
    assert len(critical["critical_findings"]) == \
        critical["critical_finding_count"]
    if critical["critical_findings"]:
        finding = critical["critical_findings"][0]
        assert {"tile_index", "point_index", "source_cell_id",
                "source_surface_id", "source_occurrence_key",
                "source_universe_occurrence_key", "uv", "world_point",
                "probe_direction", "probe_radius", "boundary_pieces",
                "boundary_evidence_truncated"} <= finding.keys()
        assert finding["boundary_pieces"]
        assert "source" in finding["boundary_pieces"][0]["roles"]
        assert finding["boundary_pieces"][0]["evidence_scope"] == "context"
    assert critical["critical_boundary_evidence_count"] <= \
        critical["critical_finding_count"]
    assert "omitted_critical_boundary_evidence_count" in critical
    assert critical["critical_curve_pair_candidate_count"] > 0
    # Distinct surface IDs on the same physical plane remain a transition
    # defect, but their shared primitive needs no curve-intersection solve.
    assert critical["critical_curve_pair_tested_count"] == 0
    assert "critical_pair_algebraic_point_count" in critical
    assert critical["critical_pair_domain_rejection_count"] <= \
        critical["critical_pair_algebraic_point_count"]
    assert critical["critical_sector_witness_count"] > 0
    assert critical["critical_tile_count"] == 1
    assert critical["critical_tiles"][0]["sources"] == [
        {"kind": "transition_component", "index": 0}]
    assert critical["critical_tiles"][0]["uv_min"] == pytest.approx(
        (-0.1, -0.85))
    assert critical["critical_tiles"][0]["uv_max"] == pytest.approx(
        (0.1, 0.85))

    evidence_limited = broken_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-2.0, 2.0, -1.0, 1.0),
        horizontal_rays=4, vertical_rays=0,
        enable_critical_refinement=True, critical_tile_padding=0.1,
        max_critical_boundary_evidence=1)
    assert evidence_limited["critical_complete"] is True
    assert evidence_limited["critical_finding_count"] == \
        critical["critical_finding_count"]
    assert [finding["kind"] for finding in
            evidence_limited["critical_findings"]] == [
                finding["kind"] for finding in critical["critical_findings"]]
    assert evidence_limited["critical_boundary_evidence_count"] == 1
    assert evidence_limited[
        "omitted_critical_boundary_evidence_count"] == \
        critical["critical_finding_count"] - 1
    assert sum(bool(finding["boundary_pieces"])
               for finding in evidence_limited["critical_findings"]) == 1

    critical_limited = broken_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-2.0, 2.0, -1.0, 1.0),
        horizontal_rays=4, vertical_rays=0,
        enable_critical_refinement=True, max_critical_scratch_bytes=1)
    assert critical_limited["complete"] is False
    assert critical_limited["critical_complete"] is False
    assert critical_limited["critical_stop_reason"] == \
        "max_critical_scratch_bytes"
    assert critical_limited["critical_tiles"] == []


def test_transition_component_verification_is_paginated_and_interruptible():
    model = ath.Model()
    left = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=941)
    right = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=942)
    model.add_cell(region=-left, cell_id=141)
    model.add_cell(region=+right, cell_id=142)
    bounds = (-2.0, 2.0, -1.0, 1.0)
    coarse = model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=bounds,
        horizontal_rays=4, vertical_rays=0)
    original_critical_findings = list(coarse["critical_findings"])
    progress = []

    verified = model.analysis.verify_slice_transition_components(
        coarse, axis="z", value=0.0, bounds=bounds,
        max_tile_span=0.5, max_tiles=16,
        priority_points=((0.0, 0.0),),
        progress=lambda done, total: progress.append((done, total)))

    assert coarse["critical_findings"] == original_critical_findings
    assert verified["screen_complete"] is True
    assert verified["verification_complete"] is True
    assert verified["complete"] is True
    assert verified["verification_stop_reason"] == "none"
    assert verified["verification_component_count"] == 1
    assert verified["verification_priority_point_count"] == 1
    assert verified["verification_tile_count"] == 5
    assert verified["verification_tiles_processed"] == 5
    assert progress == [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]
    first_tile = verified["critical_tiles"][0]
    assert first_tile["sources"] == [{
        "kind": "priority_point", "index": 0,
        "seed_finding_indices": [-1]}]
    assert all(tile["processed"] and tile["complete"]
               for tile in verified["critical_tiles"])
    assert all(tile["uv_max"][0] - tile["uv_min"][0] <= 0.5
               and tile["uv_max"][1] - tile["uv_min"][1] <= 0.5
               for tile in verified["critical_tiles"])
    assert verified["critical_findings"]
    assert all(finding["tile_index"] ==
               finding["verification_tile_index"]
               for finding in verified["critical_findings"])
    assert all("native_tile_index" in finding
               for finding in verified["critical_findings"])

    parallel = model.analysis.verify_slice_transition_components(
        coarse, axis="z", value=0.0, bounds=bounds,
        max_tile_span=0.5, max_tiles=16,
        priority_points=((0.0, 0.0),), max_workers=4,
        max_parallel_scratch_bytes=32 * 1024 * 1024)
    assert parallel["verification_complete"] is True
    assert parallel["verification_parallel_batch_count"] == 1
    assert 1 <= parallel["verification_peak_parallel_workers"] <= 4
    assert parallel["verification_peak_parallel_scratch_bytes"] <= \
        32 * 1024 * 1024
    assert parallel["critical_findings"] == verified["critical_findings"]

    capped = model.analysis.verify_slice_transition_components(
        coarse, axis="z", value=0.0, bounds=bounds,
        max_tile_span=0.5, max_tiles=2)
    assert capped["screen_complete"] is True
    assert capped["verification_complete"] is False
    assert capped["verification_stop_reason"] == "max_tiles"
    assert capped["verification_tile_count"] == 4
    assert len(capped["critical_tiles"]) == 2
    assert capped["verification_next_tile_offset"] == 2
    assert capped["verification_has_more"] is True
    assert capped["omitted_verification_tile_candidate_count"] == 2

    resumed = model.analysis.verify_slice_transition_components(
        capped, axis="z", value=0.0, bounds=bounds,
        max_tile_span=0.5, max_tiles=2, resume=True)
    assert resumed["verification_complete"] is True
    assert resumed["verification_stop_reason"] == "none"
    assert resumed["verification_next_tile_offset"] is None
    assert resumed["verification_has_more"] is False
    assert resumed["verification_tiles_processed"] == 4
    assert len(resumed["critical_tiles"]) == 4
    assert len(resumed["verification_pages"]) == 4

    completed_pages = []
    cancelled = model.analysis.verify_slice_transition_components(
        coarse, axis="z", value=0.0, bounds=bounds,
        max_tile_span=0.5, max_tiles=16,
        cancelled=lambda: bool(completed_pages),
        progress=lambda done, _total: completed_pages.append(done))
    assert cancelled["verification_complete"] is False
    assert cancelled["verification_stop_reason"] == "cancelled"
    assert cancelled["verification_tiles_processed"] == 1
    assert cancelled["verification_next_tile_offset"] == 1
    assert len(cancelled["verification_pages"]) == 1
    assert len(cancelled["critical_tiles"]) == 1


def test_clean_priority_page_is_complete_without_a_suspicious_native_tile():
    model = ath.Model()
    boundary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=951)
    model.add_cell(region=-boundary, cell_id=151)
    model.add_cell(region=+boundary, cell_id=152)
    bounds = (-2.0, 2.0, -1.0, 1.0)
    coarse = model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=bounds,
        horizontal_rays=4, vertical_rays=4)

    verified = model.analysis.verify_slice_transition_components(
        coarse, axis="z", value=0.0, bounds=bounds,
        max_tile_span=0.5, max_tiles=1,
        priority_points=((1.0, 0.0),))

    assert verified["screen_complete"] is True
    assert verified["verification_complete"] is True
    assert verified["verification_stop_reason"] == "none"
    assert verified["verification_tiles_processed"] == 1
    assert verified["verification_pages"][0]["critical_tile_count"] == 0
    assert verified["critical_findings"] == []


def test_full_view_arrangement_finds_defect_between_coarse_rays_and_resumes():
    model = ath.Model()
    primary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=961)
    duplicate = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=962)
    lower = ath.Plane(0.0, 1.0, 0.0, 0.11, surface_id=963)
    upper = ath.Plane(0.0, 1.0, 0.0, 0.13, surface_id=964)
    narrow_band = +lower & -upper
    model.add_cell(region=-primary & narrow_band, cell_id=161)
    model.add_cell(region=+duplicate & narrow_band, cell_id=162)
    bounds = (-1.1, 0.9, -1.0, 1.0)

    coarse = model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=bounds,
        horizontal_rays=2, vertical_rays=0)
    assert coarse["complete"] is True
    assert coarse["findings"] == []
    assert coarse["components"] == []

    first = model.analysis.verify_slice_arrangement(
        coarse, axis="z", value=0.0, bounds=bounds,
        max_tile_span=1.0, max_tiles=2)
    assert first["verification_scope"] == "full_view"
    assert first["critical_scope"] == "paginated_full_view_arrangement"
    assert first["verification_plan"]["grid_shape"] == (2, 2)
    assert first["verification_tile_count"] == 4
    assert first["verification_tiles_processed"] == 2
    assert first["verified_arrangement_page_count"] == 2
    assert first["arrangement_base_tiles_queued"] == 2
    assert first["verification_has_more"] is True
    assert first["arrangement_complete"] is False
    assert all(tile["sources"][0]["kind"] == "full_view"
               for tile in first["critical_tiles"])

    complete = model.analysis.verify_slice_arrangement(
        first, axis="z", value=0.0, bounds=bounds,
        max_tile_span=1.0, max_tiles=2, resume=True)
    assert complete["verification_complete"] is True
    assert complete["arrangement_complete"] is True
    assert complete["verification_stop_reason"] == "none"
    assert complete["verification_tiles_processed"] == 4
    assert complete["verified_arrangement_page_count"] == 4
    assert complete["arrangement_base_tiles_queued"] == 0
    assert complete["incomplete_verification_page_count"] == 0
    assert any(finding["kind"] == "non_adjacent_transition" and
               finding["current_cell_id"] == 161 and
               finding["after_cell_id"] == 162 and
               finding["primary_surface_id"] == 961
               for finding in complete["critical_findings"])

    parallel = model.analysis.verify_slice_arrangement(
        coarse, axis="z", value=0.0, bounds=bounds,
        max_tile_span=1.0, max_tiles=4, max_workers=2,
        max_parallel_scratch_bytes=48 * 1024 * 1024)
    assert parallel["arrangement_complete"] is True
    assert 1 <= parallel["verification_peak_parallel_workers"] <= 2
    assert parallel["critical_findings"] == complete["critical_findings"]


def test_full_view_implicit_plan_visits_centre_rows_and_columns_first():
    from aleathor.model import _FullViewTilePlan

    plan = _FullViewTilePlan((0.0, 4.0, 0.0, 4.0), 1.0)

    assert plan.u_count == plan.v_count == 4
    assert [plan[index]["base_grid_index"] for index in range(8)] == [
        5, 6, 4, 7, 9, 10, 8, 11]
    assert plan[0]["uv_min"] == (1.0, 1.0)
    assert plan[1]["uv_min"] == (2.0, 1.0)
    assert plan[-1]["uv_min"] == (3.0, 3.0)


def test_component_verification_retries_witness_center_and_keeps_incomplete_receipt(
        monkeypatch):
    model = ath.Model()
    analysis = model.analysis
    calls = []

    def fake_screen(_self, **options):
        rays = options["horizontal_rays"]
        calls.append(rays)
        return {
            "complete": True,
            "stop_reason": "none",
            "critical_complete": True,
            "critical_stop_reason": "none",
            "critical_tiles": ([] if rays % 2 == 0 else [{}]),
            "critical_findings": [],
            "peak_critical_scratch_bytes": 0,
        }

    monkeypatch.setattr(type(analysis), "screen_slice_transitions", fake_screen)
    coarse = {
        "complete": True,
        "stop_reason": "none",
        "components": [{
            "uv_min": (0.0, 0.0), "uv_max": (0.5, 0.5),
            "first_finding_index": 0, "finding_count": 2,
            "complete": True, "category": "transition",
        }],
        "findings": [{"uv": (0.0, 0.0)}, {"uv": (0.5, 0.5)}],
        "coverage_components": [],
        "coverage_findings": [],
    }
    verified = analysis.verify_slice_transition_components(
        coarse, axis="z", value=0.0, bounds=(-1.0, 1.0, -1.0, 1.0),
        max_tile_span=0.2, max_tiles=1, rays_per_tile=8)

    assert calls == [8, 9]
    assert verified["verification_complete"] is False
    assert verified["verification_stop_reason"] == "max_tiles"
    assert verified["verification_centered_retry_count"] == 1
    assert verified["verification_pages"][0]["witness_centered_retry"] is True

    # An incompleteness retained by an earlier batch must remain visible when
    # the final batch itself is clean.
    verified["incomplete_verification_page_count"] = 1
    resumed = analysis.verify_slice_transition_components(
        verified, axis="z", value=0.0,
        bounds=(-1.0, 1.0, -1.0, 1.0), max_tile_span=0.2,
        max_tiles=1, rays_per_tile=8, resume=True)
    assert calls == [8, 9, 8, 9]
    assert resumed["verification_complete"] is False
    assert resumed["verification_stop_reason"] == "incomplete_pages"
    assert resumed["verification_centered_retry_count"] == 2


def test_full_view_arrangement_subdivides_resource_saturated_pages(monkeypatch):
    model = ath.Model()
    analysis = model.analysis
    calls = []

    def fake_screen(_self, **options):
        bounds = tuple(options["bounds"])
        calls.append(bounds)
        width = bounds[1] - bounds[0]
        complete = width <= 1.0
        return {
            "complete": True,
            "stop_reason": "none",
            "critical_complete": complete,
            "critical_stop_reason": (
                "none" if complete else "max_curves_per_tile"),
            "critical_tiles": [{}],
            "critical_findings": [],
            "peak_critical_scratch_bytes": 1024,
        }

    monkeypatch.setattr(type(analysis), "screen_slice_transitions", fake_screen)
    coarse = {
        "complete": True, "stop_reason": "none",
        "components": [], "findings": [],
        "coverage_components": [], "coverage_findings": [],
    }
    first = analysis.verify_slice_arrangement(
        coarse, axis="z", value=0.0, bounds=(-1.0, 1.0, -1.0, 1.0),
        max_tile_span=2.0, max_tiles=1,
        max_subdivision_depth=2, min_tile_span=0.25)

    assert calls == [(-1.0, 1.0, -1.0, 1.0)]
    assert first["verification_tiles_processed"] == 1
    assert first["verification_tile_count"] == 5
    assert first["verification_tiles_queued"] == 4
    assert first["arrangement_pending_tile_count"] == 4
    assert first["subdivided_verification_page_count"] == 1
    assert first["verified_arrangement_page_count"] == 0
    assert first["incomplete_verification_page_count"] == 0
    assert first["critical_tiles"][0]["subdivided"] is True
    assert first["arrangement_complete"] is False

    cancelled = analysis.verify_slice_arrangement(
        first, axis="z", value=0.0, bounds=(-1.0, 1.0, -1.0, 1.0),
        max_tile_span=2.0, max_tiles=4, resume=True,
        max_subdivision_depth=2, min_tile_span=0.25,
        cancelled=lambda: True)
    assert cancelled["verification_stop_reason"] == "cancelled"
    assert cancelled["verification_tiles_processed"] == 1
    assert cancelled["arrangement_pending_tile_count"] == 4

    complete = analysis.verify_slice_arrangement(
        cancelled, axis="z", value=0.0,
        bounds=(-1.0, 1.0, -1.0, 1.0),
        max_tile_span=2.0, max_tiles=4, resume=True,
        max_subdivision_depth=2, min_tile_span=0.25)

    assert complete["verification_tiles_processed"] == 5
    assert complete["verification_tile_count"] == 5
    assert complete["verification_tiles_queued"] == 0
    assert complete["arrangement_pending_tiles"] == []
    assert complete["subdivided_verification_page_count"] == 1
    assert complete["verified_arrangement_page_count"] == 4
    assert complete["incomplete_verification_page_count"] == 0
    assert complete["verification_stop_reason"] == "none"
    assert complete["arrangement_complete"] is True
    assert all(page["complete"] or page["subdivided"]
               for page in complete["verification_pages"])


def test_full_view_arrangement_keeps_terminal_incomplete_page(monkeypatch):
    model = ath.Model()
    analysis = model.analysis

    monkeypatch.setattr(type(analysis), "screen_slice_transitions",
                        lambda _self, **_options: {
                            "complete": True,
                            "stop_reason": "none",
                            "critical_complete": False,
                            "critical_stop_reason": "unsupported_curve",
                            "critical_tiles": [{}],
                            "critical_findings": [],
                            "peak_critical_scratch_bytes": 1024,
                        })
    coarse = {
        "complete": True, "stop_reason": "none",
        "components": [], "findings": [],
        "coverage_components": [], "coverage_findings": [],
    }
    result = analysis.verify_slice_arrangement(
        coarse, axis="z", value=0.0, bounds=(-1.0, 1.0, -1.0, 1.0),
        max_tile_span=2.0, max_tiles=1, max_subdivision_depth=4)

    assert result["verification_has_more"] is False
    assert result["subdivided_verification_page_count"] == 0
    assert result["incomplete_verification_page_count"] == 1
    assert result["verification_stop_reason"] == "incomplete_pages"
    assert result["arrangement_complete"] is False


def test_transition_slice_screen_samples_coverage_without_global_sweep(
        overlap_model, gap_model):
    overlap = overlap_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-4.0, 4.0, -1.0, 1.0),
        horizontal_rays=1, vertical_rays=0,
        coverage_uniform_probes_per_ray=17)
    assert overlap["complete"] is True
    assert overlap["coverage_sampled"] is True
    assert overlap["coverage_probe_count"] == 17
    assert overlap["coverage_finding_count"] > 0
    assert overlap["coverage_component_count"] == 1
    assert {finding["kind"] for finding in overlap["coverage_findings"]} == {
        "overlap"}
    assert all(finding["category"] == "overlap"
               for finding in overlap["coverage_findings"])
    assert all(len(finding["owners"]) == 2
               for finding in overlap["coverage_findings"])
    assert overlap["coverage_components"][0]["category"] == "overlap"
    assert overlap["coverage_components"][0]["evidence_level"] == \
        "sampled_points"

    gaps = gap_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-3.0, 3.0, -1.0, 1.0),
        horizontal_rays=1, vertical_rays=0,
        coverage_uniform_probes_per_ray=17,
        report_unowned_coverage=True)
    gap_findings = [finding for finding in gaps["coverage_findings"]
                    if finding["kind"] == "gap"]
    assert gap_findings
    assert all(finding["category"] == "gap" and
               finding["subtype"] == "unowned"
               for finding in gap_findings)

    limited = overlap_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-4.0, 4.0, -1.0, 1.0),
        horizontal_rays=1, vertical_rays=0,
        coverage_uniform_probes_per_ray=17, max_coverage_probes=1)
    assert limited["complete"] is False
    assert limited["stop_reason"] == "max_coverage_probes"
    assert limited["coverage_probe_count"] == 1

    linked_model = ath.Model()
    primary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=951)
    after_a = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=952)
    after_b = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=953)
    linked_model.add_cell(region=-primary, cell_id=151)
    linked_model.add_cell(region=+after_a, cell_id=152)
    linked_model.add_cell(region=+after_b, cell_id=153)
    linked = linked_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=(-4.0, 4.0, -1.0, 1.0),
        horizontal_rays=1, vertical_rays=0,
        coverage_probe_selected_intervals=True)
    assert linked["complete"] is True
    assert linked["component_link_count"] == 1
    link = linked["component_links"][0]
    assert link["transition_component_index"] == 0
    assert link["coverage_component_index"] == 0
    assert link["boundary_sides"] == ("enter",)
    assert link["witness_pair_count"] == 1
    assert link["transition_kind"] == "overlap"
    assert link["coverage_kind"] == "overlap"
    assert linked["components"][0][
        "related_coverage_component_indices"] == [0]
    assert linked["coverage_components"][0][
        "related_transition_component_indices"] == [0]


def test_confirm_witness_requires_off_boundary_overlap(overlap_model):
    confirmation = overlap_model.analysis.confirm_witness(
        (0.0, 0.0, 0.0), scales=(0.1,))
    assert confirmation["status"] == "confirmed_overlap"
    assert confirmation["evidence_level"] == "confirmed_extent"
    assert confirmation["minimum_confirmed_scale"] == 0.1
    assert len(confirmation["probes"]) == 4


def test_confirm_witness_distinguishes_repeated_occurrences(overlap_model,
                                                            monkeypatch):
    center = {"kind": "overlap", "subtype": None,
              "owners": [{"cell_id": 7, "occurrence_key": 101},
                         {"cell_id": 8, "occurrence_key": 102}]}
    different_occurrence = {"kind": "overlap", "subtype": None,
                            "owners": [{"cell_id": 7, "occurrence_key": 201},
                                       {"cell_id": 8, "occurrence_key": 202}]}

    def fake_coverage_at(x, y, z, **kwargs):
        return center if (x, y, z) == (0.0, 0.0, 0.0) else different_occurrence

    analysis = overlap_model.analysis
    monkeypatch.setattr(analysis, "coverage_at", fake_coverage_at)
    confirmation = analysis.confirm_witness(
        (0.0, 0.0, 0.0), scales=(0.1,))
    assert confirmation["status"] == "boundary_only"


def test_confirm_witness_requires_extent_for_gap(gap_model):
    confirmation = gap_model.analysis.confirm_witness(
        (3.0, 0.0, 0.0), scales=(0.1,))
    assert confirmation["status"] == "confirmed_gap"
    assert confirmation["center"]["subtype"] == "unowned"
    assert confirmation["evidence_level"] == "confirmed_extent"


def test_confirm_component_uses_representative_sample(overlap_model):
    component = {
        "subtype": None,
        "representative": {"sample_point": (0.0, 0.0, 0.0)},
    }
    confirmation = overlap_model.analysis.confirm_component(
        component, scales=(0.1,))
    assert confirmation["status"] == "confirmed_overlap"
    assert confirmation["component"] is component


def test_explain_component_is_bounded_to_its_witness(overlap_model):
    component = {
        "owner_cell_ids": [1, 2], "surface_ids": [],
        "representative": {"sample_point": (0.0, 0.0, 0.0)},
    }
    receipt = overlap_model.analysis.explain_component(
        component,
        confirmation={"status": "confirmed_overlap", "center": {
            "kind": "overlap", "hits": [{"cell_id": 1}, {"cell_id": 2}]}})
    assert receipt["confirmation"]["status"] == "confirmed_overlap"
    assert [cell["cell_id"] for cell in receipt["cells"]] == [1, 2]
    assert receipt["surfaces"] == []


def test_component_reproducer_is_json_serializable(overlap_model):
    import json
    component = {
        "category": "overlap", "subtype": None, "primitive_id": 9,
        "surface_ids": [10], "owner_cell_ids": [1, 2],
        "expected_neighbor_cell_id": -1,
        "representative": {"sample_point": (0.0, 0.0, 0.0)},
    }
    payload = overlap_model.analysis.component_reproducer(
        component,
        confirmation={"status": "confirmed_overlap",
                      "evidence_level": "confirmed_extent",
                      "minimum_confirmed_scale": 0.1,
                      "basis": {"u": (1.0, 0.0, 0.0), "v": (0.0, 1.0, 0.0)},
                      "center": {"kind": "overlap", "subtype": None,
                                 "universe_depth": 0, "owners": [
                                     {"cell_id": 1, "occurrence_key": 11},
                                     {"cell_id": 2, "occurrence_key": 12}]}},
        scope={"axis": "z", "value": 60.0})
    assert payload["witness"]["point"] == [0.0, 0.0, 0.0]
    assert payload["confirmation"]["owners"][0]["occurrence_key"] == 11
    assert payload["component"]["validation_incomplete"] is False
    assert json.loads(json.dumps(payload))["scope"]["axis"] == "z"


def test_validator_rejects_removed_hierarchical_option(overlap_model):
    with pytest.raises(TypeError, match="hierarchical"):
        overlap_model.analysis.validate_geometry(hierarchical=True)
    with pytest.raises(ValueError, match="always uses occurrence-aware"):
        overlap_model._sys.validate_geometry(options={"hierarchical": True})


def test_validator_accepts_signature_sample_limit(overlap_model):
    result = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10),
        allow_exterior_void=True, max_samples_per_signature=1)
    assert result.stats["suppressed_samples"] > 0
    with pytest.raises(ValueError, match="non-negative"):
        overlap_model._sys.validate_geometry(
            options={"max_samples_per_signature": -1})


def test_ray_event_provenance(overlap_model):
    res = overlap_model.analysis.validate_ray(
        (-20, 0, 0), (1, 0, 0), allow_exterior_void=True)
    err = res.errors[0]
    assert err["source"] == "ray"
    assert err["curve_index"] is None  # SIZE_MAX sentinel -> None


def test_clean_geometry_no_errors(clean_model):
    result = clean_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=True)
    assert len(result) == 0
    assert result.summary["total"] == 0
    assert not result


def test_overlap_detected(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=True)
    assert result.summary.get("overlap_after_crossing", 0) > 0


def test_undefined_detected(gap_model):
    # Without allowing exterior void, the gap (and exterior exits) report as
    # undefined_after_crossing.
    result = gap_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=False)
    assert result.summary.get("undefined_after_crossing", 0) > 0


def test_allow_exterior_void_suppresses_undefined(clean_model):
    strict_errors = clean_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=False)
    relaxed = clean_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=True)
    assert len(strict_errors) > 0          # exterior exits flagged
    assert len(relaxed) == 0               # ... suppressed when void allowed


# ---------------------------------------------------------------------------
# Determinism and truncation
# ---------------------------------------------------------------------------

def test_deterministic_for_fixed_seed(gap_model):
    a = gap_model.analysis.validate_geometry(ray_count=1000, seed=42)
    b = gap_model.analysis.validate_geometry(ray_count=1000, seed=42)
    assert a.errors == b.errors
    assert a.stats == b.stats


def test_different_seed_changes_rays(clean_model):
    a = clean_model.analysis.validate_geometry(ray_count=1000, seed=1)
    b = clean_model.analysis.validate_geometry(ray_count=1000, seed=2)
    # Crossing geometry differs even if total counts happen to match.
    assert a.errors != b.errors


def test_max_errors_truncation(gap_model):
    result = gap_model.analysis.validate_geometry(
        ray_count=2000, seed=3, max_errors=5)
    assert result.truncated is True
    assert len(result) == 5


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------

def test_summary_and_filter(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=1000, seed=3, allow_exterior_void=True)
    summary = result.summary
    assert summary["total"] == len(result)
    assert sum(v for k, v in summary.items() if k != "total") == len(result)

    overlaps = result.filter(type="overlap_after_crossing")
    assert all(e["type"] == "overlap_after_crossing" for e in overlaps)
    assert len(overlaps) == summary.get("overlap_after_crossing", 0)

    grouped = result.by_type()
    assert set(grouped) <= set(ath.ValidationResult.ERROR_TYPES) | {"unknown"}


def test_iteration_and_len(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=500, seed=3, allow_exterior_void=True)
    assert len(list(result)) == len(result)


# ---------------------------------------------------------------------------
# Single-ray and slice entry points
# ---------------------------------------------------------------------------

def test_validate_ray_shape(overlap_model):
    result = overlap_model.analysis.validate_ray(
        (-20, 0, 0), (1, 0, 0), allow_exterior_void=True)
    assert isinstance(result, ath.ValidationResult)
    assert result.stats["crossings_checked"] > 0
    assert result.summary.get("overlap_after_crossing", 0) > 0


def test_validate_slice_shape(overlap_model):
    result = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    assert isinstance(result, ath.ValidationResult)
    assert result.summary.get("overlap_after_crossing", 0) > 0


def test_validate_slice_requires_bounds(clean_model):
    with pytest.raises(ValueError):
        clean_model.analysis.validate_slice(axis="z", value=0.0)


def test_validate_slice_rejects_axis_and_plane(clean_model):
    with pytest.raises(ValueError):
        clean_model.analysis.validate_slice(
            axis="z", value=0.0, origin=(0, 0, 0), normal=(0, 0, 1),
            bounds=(-10, 10, -10, 10))


# ---------------------------------------------------------------------------
# Plotting overlay (Matplotlib-gated)
# ---------------------------------------------------------------------------

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402


def _count_scatter(ax):
    from matplotlib.collections import PathCollection
    return sum(isinstance(c, PathCollection) for c in ax.collections)


def test_overlay_draws_markers(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=500, seed=3, allow_exterior_void=True)
    fig, ax = plt.subplots()
    ath.plot_validation_overlay(ax, result, axis="z", value=0.0, legend=True)
    assert _count_scatter(ax) >= 1
    plt.close(fig)


def test_overlay_accepts_raw_dict(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=500, seed=3, allow_exterior_void=True)
    fig, ax = plt.subplots()
    # Raw dict, not the wrapper.
    ath.plot_validation_overlay(ax, result.data, axis="z", value=0.0)
    assert _count_scatter(ax) >= 1
    plt.close(fig)


def test_component_overlay_draws_one_marker_per_component(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=500, seed=3, allow_exterior_void=True)
    fig, ax = plt.subplots()
    ath.plot_validation_components(ax, result, axis="z", value=0.0,
                                   max_components=1, legend=True)
    assert _count_scatter(ax) == 1
    plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 5: error_lines reconstructed from validator events
# ---------------------------------------------------------------------------

def test_validation_error_lines_shape(overlap_model):
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    lines = ath.validation_error_lines(res, axis="z", value=0.0)
    assert len(lines) >= 1
    for seg in lines:
        assert seg["evidence_scope"] == "sampled"
        assert seg["curve_type"] == "polygon"
        assert seg["closed"] is False
        assert seg["type"] in ("overlap", "gap")
        assert len(seg["vertices"]) >= 2
        assert seg["t_start"] == 0.0
        assert seg["t_end"] == float(len(seg["vertices"]) - 1)


def test_validation_error_lines_ordered_along_curve(overlap_model):
    # With curve provenance, the overlap circle reconstructs as a single
    # polyline whose vertices walk the curve in order (constant radius 3).
    import math
    import numpy as np
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    lines = ath.validation_error_lines(res)
    assert len(lines) == 1
    verts = lines[0]["vertices"]
    radii = [math.hypot(*v) for v in verts]
    assert max(radii) - min(radii) < 0.1            # all on the same circle
    # Angles advance roughly monotonically (ordered), not random.
    angles = np.unwrap([math.atan2(v[1], v[0]) for v in verts])
    diffs = np.diff(angles)
    assert np.mean(diffs > 0) > 0.95                # nearly all steps forward


def test_validation_error_lines_gap_three_circles(gap_model):
    import math
    res = gap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-7, 7, -7, 7), allow_exterior_void=False)
    lines = ath.validation_error_lines(res)
    radii = sorted(round(sum(math.hypot(*v) for v in seg["vertices"])
                         / len(seg["vertices"])) for seg in lines)
    assert radii == [2, 4, 6]


def test_validation_error_lines_carry_ids(gap_model):
    res = gap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-7, 7, -7, 7), allow_exterior_void=False)
    lines = ath.validation_error_lines(res)
    assert lines
    for seg in lines:
        assert "surface_id" in seg and isinstance(seg["surface_id"], int)
        assert "primitive_id" in seg
        assert "curve_index" in seg and isinstance(seg["curve_index"], int)
    # Three boundary circles -> three distinct surfaces, and every tagged
    # surface_id must correspond to an actual slice event.
    line_surfaces = {seg["surface_id"] for seg in lines}
    event_surfaces = {e["surface_id"] for e in res.errors}
    assert len(line_surfaces) == 3
    assert line_surfaces <= event_surfaces


def test_validation_error_lines_overlap_kind(overlap_model):
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    lines = ath.validation_error_lines(res, axis="z", value=0.0)
    assert all(seg["type"] == "overlap" for seg in lines)


def test_validation_error_lines_gap_kind(gap_model):
    res = gap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-7, 7, -7, 7), allow_exterior_void=False)
    lines = ath.validation_error_lines(res, axis="z", value=0.0)
    assert len(lines) >= 1
    assert all(seg["type"] == "gap" for seg in lines)


def test_validation_error_lines_empty(clean_model):
    res = clean_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-8, 8, -8, 8), allow_exterior_void=True)
    assert ath.validation_error_lines(res, axis="z", value=0.0) == []


def test_validation_error_lines_accepts_raw_dict(overlap_model):
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    lines = ath.validation_error_lines(res.data, axis="z", value=0.0)
    assert len(lines) >= 1


def test_validation_error_lines_do_not_turn_incomplete_or_transition_into_gap():
    events = [
        "incomplete_slice_sample", "incomplete_ray", "missing_neighbor",
        "non_adjacent_transition", "future_diagnostic",
    ]
    result = {"errors": [
        {"type": event, "curve_index": 0, "component_index": 0,
         "uv": (float(index), 0.0), "t": float(index),
         "surface_id": 7}
        for index, event in enumerate(events)]}
    assert ath.validation_error_lines(result) == []


def test_validation_error_lines_keep_ambiguous_samples_unresolved():
    result = {"errors": [
        {"type": "ambiguous_boundary", "curve_index": 0,
         "component_index": 0, "uv": (float(index), 0.0),
         "t": float(index), "surface_id": 7}
        for index in range(3)]}
    assert ath.validation_error_lines(result) == []
    lines = ath.validation_error_lines(result, include_ambiguous=True)
    assert lines
    assert all(line["type"] == "unresolved" and
               line["evidence_scope"] == "sampled" for line in lines)


def test_validation_error_lines_split_at_intervening_evidence():
    event_types = [
        "overlap_after_crossing", "overlap_after_crossing",
        "incomplete_slice_sample", "overlap_after_crossing",
        "overlap_after_crossing", "undefined_after_crossing",
        "overlap_after_crossing", "overlap_after_crossing",
    ]
    result = {"errors": [
        {"type": event_type, "curve_index": 0, "component_index": 0,
         "uv": (float(index), 0.0), "t": float(index),
         "surface_id": 7}
        for index, event_type in enumerate(event_types)]}
    lines = ath.validation_error_lines(result)
    assert [line["vertices"] for line in lines] == [
        [(0.0, 0.0), (1.0, 0.0)],
        [(3.0, 0.0), (4.0, 0.0)],
        [(6.0, 0.0), (7.0, 0.0)],
    ]
    assert all(line["type"] == "overlap" for line in lines)


def test_validation_error_lines_omit_surface_with_unordered_incomplete_event():
    result = {"errors": [
        {"type": "undefined_after_crossing", "surface_id": 7,
         "crossing_point": (float(index), 0.0, 0.0)}
        for index in (0, 1, 2)] + [
        {"type": "incomplete_slice_sample", "surface_id": 7,
         "sample_point": (0.5, 0.0, 0.0)}]}
    assert ath.validation_error_lines(result, axis="z", value=0.0) == []


def test_explicit_validator_overlay_draws_lines(overlap_model):
    from matplotlib.collections import LineCollection
    fig, ax = plt.subplots()
    overlap_model.plot(axis="z", value=0.0, bounds=(-10, 10, -10, 10),
                       ax=ax)
    result = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10))
    ath.plot_validation_error_lines(
        ax, result, axis="z", value=0.0)
    assert any(isinstance(c, LineCollection) for c in ax.collections)
    plt.close(fig)


def test_plot_transition_critical_findings_draws_boundary_markers():
    result = {"critical_findings": [{
        "uv": (1.25, -0.5),
        "category": "transition",
        "complete": True,
        "probe_radius": 0.01,
    }]}
    fig, ax = plt.subplots()
    returned = ath.plot_transition_critical_findings(ax, result)
    assert returned is ax
    assert len(ax.collections) == 1
    assert len(ax.patches) == 1
    assert ax.collections[0].get_offsets().tolist() == [[1.25, -0.5]]
    plt.close(fig)


def test_plot_validation_error_lines_helper(overlap_model):
    from matplotlib.collections import LineCollection
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    fig, ax = plt.subplots()
    ath.plot_validation_error_lines(ax, res, axis="z", value=0.0)
    assert any(isinstance(c, LineCollection) for c in ax.collections)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Explicit validation domain (interior gaps)
# ---------------------------------------------------------------------------

def test_domain_bounds_reports_interior_gaps(gap_model):
    """Unowned space is only a finding once a validation domain says where
    ownership is required; without one it is indistinguishable from exterior."""
    without = gap_model.analysis.validate_geometry(
        ray_count=200, seed=1, allow_exterior_void=True)
    with_domain = gap_model.analysis.validate_geometry(
        ray_count=200, seed=1, allow_exterior_void=True,
        domain_bounds=(-3, 3, -3, 3, -3, 3))

    assert without.summary.get("interior_gap", 0) == 0
    assert with_domain.summary["interior_gap"] > 0
    assert all(e["type"] == "interior_gap"
               for e in with_domain.filter(type="interior_gap"))


def test_domain_bounds_finds_nothing_in_clean_geometry(clean_model):
    result = clean_model.analysis.validate_geometry(
        ray_count=200, seed=1, allow_exterior_void=True,
        domain_bounds=(-3, 3, -3, 3, -3, 3))
    assert result.summary.get("interior_gap", 0) == 0


def test_validate_ray_accepts_domain_bounds(gap_model):
    result = gap_model.analysis.validate_ray(
        (-10, 0, 0), (1, 0, 0), allow_exterior_void=True,
        domain_bounds=(-3, 3, -3, 3, -3, 3))
    assert result.summary["interior_gap"] > 0


def test_invalid_domain_bounds_rejected(clean_model):
    with pytest.raises(ValueError):
        clean_model.analysis.validate_geometry(
            ray_count=10, domain_bounds=(-3, 3, -3, 3))
    with pytest.raises(ValueError):
        clean_model.analysis.validate_geometry(
            ray_count=10, domain_bounds=(3, -3, -3, 3, -3, 3))


# ---------------------------------------------------------------------------
# Complete-coverage ray diagnostics
# ---------------------------------------------------------------------------

def test_ray_coverage_reports_gap_interval_with_no_owner(gap_model):
    result = gap_model.analysis.ray_coverage(
        [[-10.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], 20.0, domain=(4.0, 16.0))

    assert isinstance(result, ath.RayCoverageResult)
    assert result.row_count == 1
    assert result.converged
    findings = result.findings()
    gaps = [f for f in findings if f["kind"] == "gap"]
    assert gaps, result.summary()
    # The undefined shell spans radius 2..4, i.e. t in 6..8 and 12..14.
    assert any(f["t_enter"] == pytest.approx(6.0) and f["t_exit"] == pytest.approx(8.0)
               for f in gaps)
    assert all(f["owners"] == [] for f in gaps)
    assert all(f["category"] == "gap" for f in gaps)
    assert all(f["subtype"] == "unowned" for f in gaps)
    assert all(f["evidence_level"] == "confirmed_extent" for f in gaps)


def test_ray_coverage_publishes_every_claimant_of_an_overlap(overlap_model):
    result = overlap_model.analysis.ray_coverage(
        [[-10.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], 20.0, domain=(4.0, 16.0))

    overlaps = [f for f in result.findings() if f["kind"] == "overlap"]
    assert overlaps, result.summary()
    # An overlap is exactly what a tracer cannot show: more than one claimant.
    assert max(len(f["owners"]) for f in overlaps) >= 2
    assert all(f["owner_count_lower_bound"] >= len(f["owners"]) for f in overlaps)
    assert all(f["category"] == "overlap" for f in overlaps)
    assert all(f["subtype"] is None for f in overlaps)


def test_ray_coverage_uses_gap_taxonomy_for_undefined_fill_and_inconclusive():
    """Native interval kinds remain stable while high-level findings state
    whether a non-unique interval is a geometry gap or merely inconclusive."""
    empty_owner_fields = {
        key: [] for key in ath.RayCoverageResult._OWNER_FIELDS.values()
    }
    result = ath.RayCoverageResult({
        "row_count": 1,
        "interval_count": 3,
        "owner_count": 0,
        "row_offsets": [0, 3],
        "kinds": [4, 5, 6],  # undefined_fill, unresolved, truncated
        "t_enter": [0.0, 1.0, 2.0],
        "t_exit": [1.0, 2.0, 3.0],
        "owner_offsets": [0, 0, 0, 0],
        "owner_count_lower_bounds": [1, 0, 64],
        **empty_owner_fields,
    })

    findings = result.findings()
    assert [(f["kind"], f["category"], f["subtype"], f["evidence_level"])
            for f in findings] == [
                ("undefined_fill", "gap", "undefined_fill", "confirmed_extent"),
                ("unresolved", "inconclusive", "unresolved", "inconclusive"),
                ("truncated", "inconclusive", "truncated", "inconclusive"),
            ]
    assert result.findings(include_unresolved=False) == [findings[0]]


def test_ray_coverage_unique_intervals_carry_one_owner(clean_model):
    result = clean_model.analysis.ray_coverage(
        [[-10.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], 20.0, domain=(4.0, 16.0))

    assert not result.findings(include_unresolved=False)
    assert not result
    names = result.kind_names()
    for interval, name in enumerate(names):
        if name == "unique":
            assert len(result.owners(interval)) == 1


def test_ray_coverage_exterior_needs_a_domain(clean_model):
    assert "allowed_exterior" not in clean_model.analysis.ray_coverage(
        [[-10.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], 20.0).summary()
    with_exterior = clean_model.analysis.ray_coverage(
        [[-10.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], 20.0,
        domain=(4.0, 16.0), report_exterior=True)
    assert with_exterior.summary()["allowed_exterior"] > 0


def test_ray_coverage_csr_indexing_is_consistent(clean_model):
    result = clean_model.analysis.ray_coverage(
        [[-10.0, 0.0, 0.0], [-10.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], 20.0,
        transverse_coordinates=[0.0, 1.0])

    assert result.row_count == 2
    assert len(result.row_offsets) == result.row_count + 1
    assert result.row_offsets[-1] == result.interval_count
    assert len(result.owner_offsets) == result.interval_count + 1
    assert result.owner_offsets[-1] == result.owner_count
    assert result.row_slice(0).stop == result.row_slice(1).start


def test_ray_coverage_rejects_invalid_inputs(clean_model):
    with pytest.raises(ValueError):
        clean_model.analysis.ray_coverage([[0.0, 0.0]], [[1.0, 0.0]], 10.0)
    with pytest.raises(ValueError):
        clean_model.analysis.ray_coverage(
            [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], 10.0)
    with pytest.raises(ValueError):
        clean_model.analysis.ray_coverage(
            [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], 0.0)
    with pytest.raises(ValueError):
        clean_model.analysis.ray_coverage(
            [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], 10.0, report_exterior=True)
