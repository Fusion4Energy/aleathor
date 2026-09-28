# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Acceptance tests for the public 2D diagnostic certification contract."""

import aleathor as ath
import pytest


def test_certification_distinguishes_errors_clean_and_inconclusive():
    incomplete_error = ath.slice_diagnostic_certification(
        {"incomplete": False, "components": []},
        {
            "verification_scope": "full_view",
            "arrangement_complete": False,
            "verification_tiles_queued": 3,
            "critical_findings": [{
                "category": "transition",
                "subtype": "non_adjacent_transition",
                "complete": True,
                "universe_id": 0,
                "current_cell_id": 1,
                "after_cell_id": 2,
                "primary_surface_id": 3,
            }],
        })
    assert incomplete_error["schema"] == \
        "aleathor.slice-diagnostic-certification.v1"
    assert incomplete_error["state"] == "errors_found"
    assert incomplete_error["analysis_complete"] is False
    assert incomplete_error["reasons"] == [
        "confirmed_errors", "arrangement_pending"]

    clean = ath.slice_diagnostic_certification(
        {"incomplete": False, "components": []},
        {
            "verification_scope": "full_view",
            "arrangement_complete": True,
            "occurrence_enumeration_complete": True,
            "critical_findings": [],
        })
    assert clean["state"] == "verified_clean"
    assert clean["analysis_complete"] is True
    assert clean["reasons"] == []

    unresolved = ath.slice_diagnostic_certification(
        {"incomplete": False, "components": [{
            "category": "inconclusive",
            "evidence_level": "inconclusive",
        }]},
        {
            "verification_scope": "full_view",
            "arrangement_complete": True,
            "occurrence_enumeration_complete": True,
            "critical_findings": [],
        })
    assert unresolved["state"] == "inconclusive"
    assert unresolved["analysis_complete"] is False
    assert unresolved["reasons"] == ["unresolved_evidence"]


def test_clean_hierarchical_sampled_arrangement_does_not_overclaim_clean():
    """Completed sampled occurrence paths remain bounded, not negative proof."""
    model = ath.Model("Clean hierarchical certification acceptance")
    shared = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=101)
    model.add_cell(region=-shared, cell_id=11, universe=7)
    model.add_cell(region=+shared, cell_id=12, universe=7)
    container = ath.RPP(-2.0, 2.0, -2.0, 2.0, -2.0, 2.0)
    model.add_cell(region=-container, cell_id=1, fill=7)
    bounds = (-1.0, 1.0, -1.0, 1.0)

    coverage = model.slice.local_coverage_components(
        axis="z", value=0.0, bounds=bounds, resolution=(32, 32),
        max_pixels=32 * 32, max_scratch_bytes=8 * 1024 * 1024,
        required_domain=bounds)
    screen = model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=bounds,
        horizontal_rays=2, vertical_rays=2)
    arrangement = model.analysis.verify_slice_arrangement(
        screen, axis="z", value=0.0, bounds=bounds,
        max_tile_span=1.0, max_tiles=4)
    certification = ath.slice_diagnostic_certification(
        coverage["report"], arrangement)

    assert coverage["report"]["incomplete"] is False
    assert coverage["report"]["components"] == []
    assert arrangement["arrangement_complete"] is True
    assert arrangement["critical_findings"] == []
    assert arrangement["occurrence_enumeration_mode"] == "sampled_seed_paths"
    assert arrangement["occurrence_enumeration_complete"] is False
    assert certification["state"] == "inconclusive"
    assert certification["analysis_complete"] is False
    assert certification["reasons"] == ["occurrence_enumeration_incomplete"]
    assert certification["counts"] == {
        "gap": 0, "overlap": 0, "transition": 0, "unresolved": 0}

    exhaustive = model.analysis.verify_slice_arrangement(
        screen, axis="z", value=0.0, bounds=bounds,
        max_tile_span=1.0, max_tiles=4,
        tile_options={"occurrence_discovery": "exhaustive"})
    exhaustive_certification = ath.slice_diagnostic_certification(
        coverage["report"], exhaustive)
    assert exhaustive["occurrence_enumeration_mode"] == \
        "exhaustive_region_chain_v1"
    assert exhaustive["occurrence_enumeration_complete"] is True
    assert exhaustive_certification["state"] == "verified_clean"

    capped = model.analysis.verify_slice_arrangement(
        screen, axis="z", value=0.0, bounds=bounds,
        max_tile_span=1.0, max_tiles=1,
        tile_options={
            "occurrence_discovery": "exhaustive",
            "max_exhaustive_occurrence_hits": 1,
        })
    assert capped["occurrence_enumeration_complete"] is False
    assert capped["verification_pages"][0]["critical_stop_reason"] == \
        "max_exhaustive_occurrence_hits"

    with pytest.raises(ValueError, match="occurrence_discovery"):
        model.analysis.screen_slice_transitions(
            axis="z", value=0.0, bounds=bounds,
            occurrence_discovery="automatic")


def test_certification_rejects_omitted_coverage_components():
    certification = ath.slice_diagnostic_certification(
        {
            "incomplete": False,
            "component_count": 1,
            "published_component_count": 0,
            "omitted_component_count": 1,
            "components": [],
        },
        {
            "verification_scope": "full_view",
            "arrangement_complete": True,
            "occurrence_enumeration_complete": True,
            "critical_findings": [],
        })

    assert certification["state"] == "inconclusive"
    assert certification["coverage_complete"] is False
    assert certification["reasons"] == ["coverage_incomplete"]


@pytest.mark.parametrize(
    "with_child, occurrence_limit, expected_hits, complete",
    [(False, 1, 1, True), (True, 1, 1, False), (True, 2, 2, True)],
)
def test_exhaustive_occurrence_budget_preserves_overlap_evidence(
        with_child, occurrence_limit, expected_hits, complete):
    model = ath.Model("Capped exhaustive discovery overlap guard")
    first = ath.Sphere(0, 0, 0, radius=2, surface_id=1)
    second = ath.Sphere(1, 0, 0, radius=2, surface_id=2)
    model.add_cell(region=-first, cell_id=1, material=1)
    model.add_cell(region=-second, cell_id=2, material=2)
    if with_child:
        # The root's two cells count as one universe placement. Add a child
        # placement to actually exceed a budget of one, away from the overlap.
        container = ath.Sphere(-2.5, 0, 0, radius=0.2, surface_id=3)
        model.add_cell(region=-container, cell_id=3, fill=7)
        model.add_cell(region=-container, cell_id=4, universe=7)
    bounds = (-3.0, 3.0, -3.0, 3.0)
    assert model.analysis.coverage_at(0.5, 0, 0)["kind"] == "overlap"
    screen = model.analysis.screen_slice_transitions(
        axis="z", value=0, bounds=bounds,
        horizontal_rays=2, vertical_rays=2)

    def verify(mode):
        return model.analysis.verify_slice_arrangement(
            screen, axis="z", value=0, bounds=bounds,
            max_tile_span=6, max_tiles=1,
            tile_options={
                "occurrence_discovery": mode,
                "max_exhaustive_occurrence_hits": occurrence_limit,
                "max_critical_scratch_bytes": 16 * 1024 * 1024,
            })

    sampled = verify("sampled")
    exhaustive = verify("exhaustive")

    def evidence(result):
        return {
            (finding["category"], tuple(finding["uv"]),
             finding["source_surface_id"])
            for finding in result["critical_findings"]
        }

    assert evidence(sampled)
    assert evidence(sampled) <= evidence(exhaustive)
    assert any(finding["category"] == "overlap"
               for finding in exhaustive["critical_findings"])
    assert exhaustive["occurrence_enumeration_complete"] is complete
    assert exhaustive["arrangement_complete"] is complete
    assert exhaustive["critical_exhaustive_chain_hits"] == expected_hits
    assert exhaustive["verification_pages"][0]["critical_stop_reason"] == (
        "none" if complete else "max_exhaustive_occurrence_hits")


def test_unseeded_child_overlap_cannot_receive_clean_certification():
    """Exhaustive discovery finds a child occurrence missed by page seeds."""
    model = ath.Model("Unseeded child occurrence certification guard")
    container = ath.Sphere(1.2, 1.2, 0.0, radius=0.04, surface_id=201)
    tiny = ath.Sphere(1.2, 1.2, 0.0, radius=0.005, surface_id=202)
    broad = ath.Sphere(0.0, 0.0, 0.0, radius=100.0, surface_id=203)
    model.add_cell(region=+container, cell_id=1, material=1)
    model.add_cell(region=-container, cell_id=2, fill=8)
    model.add_cell(region=-broad, cell_id=3, material=2, universe=8)
    model.add_cell(region=-tiny, cell_id=4, material=3, universe=8)
    bounds = (-5.0, 5.0, -5.0, 5.0)

    point = model.analysis.coverage_at(1.2, 1.2, 0.0)
    assert point["kind"] == "overlap"
    assert sorted(owner["cell_id"] for owner in point["owners"]) == [3, 4]
    local = model.slice.local_coverage_components(
        axis="z", value=0.0, bounds=bounds, resolution=(32, 32),
        required_domain=bounds)
    screen = model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=bounds,
        horizontal_rays=2, vertical_rays=2)
    arrangement = model.analysis.verify_slice_arrangement(
        screen, axis="z", value=0.0, bounds=bounds,
        max_tile_span=10.0, max_tiles=1)
    certification = ath.slice_diagnostic_certification(
        local["report"], arrangement)

    assert local["report"]["components"] == []
    assert arrangement["arrangement_complete"] is True
    assert arrangement["critical_findings"] == []
    assert certification["state"] == "inconclusive"
    assert certification["reasons"] == ["occurrence_enumeration_incomplete"]

    exhaustive = model.analysis.verify_slice_arrangement(
        screen, axis="z", value=0.0, bounds=bounds,
        max_tile_span=10.0, max_tiles=1,
        tile_options={
            "occurrence_discovery": "exhaustive",
            "max_exhaustive_occurrence_hits": 256,
            "max_critical_scratch_bytes": 16 * 1024 * 1024,
        })
    exhaustive_certification = ath.slice_diagnostic_certification(
        local["report"], exhaustive)

    assert exhaustive["occurrence_enumeration_mode"] == \
        "exhaustive_region_chain_v1"
    assert exhaustive["occurrence_enumeration_complete"] is True
    assert exhaustive["critical_exhaustive_chain_hits"] > 0
    assert any(
        finding["category"] == "overlap" and
        sorted(finding["owner_cell_ids"]) == [3, 4]
        for finding in exhaustive["critical_findings"])
    assert exhaustive_certification["state"] == "errors_found"
