# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Fast end-to-end regression for the E-Lite lost-particle failure mode."""

import pytest


BOUNDS = (-2.0, 2.0, -1.0, 1.0)
TARGET = {
    "universe_id": 167,
    "current_cell_id": 139259,
    "primary_surface_id": 140476,
    "after_cell_id": 140583,
}


def _is_target(finding):
    return all(finding.get(name) == value for name, value in TARGET.items())


def test_elite_like_defect_survives_hierarchy_screen_and_paginated_verification(
        elite_like_nonadjacent_model):
    model = elite_like_nonadjacent_model

    local = model.get_universe(167).coverage_at(0.001, 0.0, 0.0)
    assert local["kind"] == "unique"
    assert [owner["cell_id"] for owner in local["owners"]] == [140583]

    global_coverage = model.analysis.coverage_at(0.001, 0.0, 0.0)
    assert global_coverage["kind"] == "unique"
    assert [owner["cell_id"] for owner in global_coverage["owners"]] == [140583]
    assert global_coverage["owners"][0]["depth"] == 1

    focused = model.analysis.check_transition(
        universe=167, current_cell=139259, surface=140476,
        point=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
    assert focused["kind"] == "non_adjacent_transition"
    assert focused["after_cell_id"] == 140583
    assert focused["evidence_level"] == "adjacency_plus_coverage"
    assert focused["stable"] is True
    assert focused["complete"] is True

    coarse = model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=BOUNDS,
        horizontal_rays=4, vertical_rays=3)
    assert coarse["complete"] is True
    assert coarse["component_count"] == 1
    assert coarse["findings"]
    assert all(finding["kind"] == "non_adjacent_transition"
               and _is_target(finding) for finding in coarse["findings"])

    verified = model.analysis.verify_slice_transition_components(
        coarse, axis="z", value=0.0, bounds=BOUNDS,
        max_tile_span=0.5, max_tiles=32, rays_per_tile=4)
    assert verified["screen_complete"] is True
    assert verified["verification_complete"] is True
    assert verified["verification_stop_reason"] == "none"
    assert verified["verification_tiles_processed"] == \
        verified["verification_tile_count"]
    assert verified["incomplete_verification_page_count"] == 0
    assert verified["critical_findings"]
    assert all(finding["kind"] == "non_adjacent_transition"
               and _is_target(finding)
               for finding in verified["critical_findings"])
    # The exact selected card must survive canonical primitive deduplication.
    assert {finding["source_surface_id"]
            for finding in verified["critical_findings"]} == {140476}
    assert verified["critical_boundary_evidence_count"] == len(
        verified["critical_findings"])
    assert verified["omitted_critical_boundary_evidence_count"] == 0
    for finding in verified["critical_findings"]:
        source = next(piece for piece in finding["boundary_pieces"]
                      if "source" in piece["roles"])
        assert source["surface_id"] == 140476
        assert "primary" in source["roles"]
        assert len(source["uv_points"]) == 17
        assert max(abs(point[0]) for point in source["uv_points"]) < 1e-10
        assert min(point[1] for point in source["uv_points"]) <= \
            finding["uv"][1] <= max(
                point[1] for point in source["uv_points"])


def test_elite_like_defect_reaches_opinionated_viewer_and_receipt(
        elite_like_nonadjacent_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.presentation import (
        critical_finding_data, diagnostic_result_catalog,
        selected_critical_evidence_data)
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(
        elite_like_nonadjacent_model, bounds=BOUNDS, pixel_size=(32, 16)))
    session.apply(record_history=False)
    session.diagnostic_quality = "Balanced"

    session.run_bounded_diagnostics()

    transitions = session.transition_diagnostic_report
    assert transitions["verification_complete"] is True
    assert transitions["critical_findings"]
    assert all(_is_target(finding)
               for finding in transitions["critical_findings"])
    assert "Geometry errors found · 1 confirmed error group" in \
        session.diagnostic_summary_text
    assert "full 2D arrangement is not yet verified" in \
        session.diagnostic_summary_text
    assert "Non-adjacent transitions: **1**" in session.diagnostic_summary_text
    assert "clean verdict is unavailable" in session.diagnostic_summary_text

    markers = critical_finding_data(transitions)
    assert markers["finding_index"] == [0]
    assert markers["marker"] == ["x"]
    assert markers["color"] == ["#fb8c00"]
    assert markers["support_count"] == [len(transitions["critical_findings"])]

    catalog = diagnostic_result_catalog(
        session.diagnostic_report, transitions,
        finding_filter="Transitions")
    assert catalog["total"] == 1
    row = catalog["rows"][0]
    assert row["source"] == "critical"
    original_bounds = session.committed_config.bounds
    session.select_diagnostic_result(row["source"], row["index"], focus=True)
    assert session.diagnostic_selected_critical_index == 0
    assert session.diagnostic_focus_bounds is not None
    assert session.committed_config.bounds == original_bounds
    assert "Universe:** U167" in session.diagnostic_detail_text
    assert "C139259 → C140583" in session.diagnostic_detail_text
    assert "current cell blue · after cell green" in \
        session.diagnostic_detail_text
    assert "S140476 / S140476" in session.diagnostic_detail_text
    assert "Universe-local boundary point:" in session.diagnostic_detail_text
    assert "World probe direction:" in session.diagnostic_detail_text
    assert "After-side ownership:** `unique`" in session.diagnostic_detail_text
    assert "Offset stability:** stable" in session.diagnostic_detail_text
    assert "Retained evidence truncation:** none" in session.diagnostic_detail_text
    assert "Run completion:** screen complete · verification complete" in \
        session.diagnostic_detail_text
    assert "universe=167" in session.diagnostic_selected_evidence_text
    assert "transition_cell=139259 -> 140583" in \
        session.diagnostic_selected_evidence_text
    assert "# C139259 (current)" in session.diagnostic_selected_cards_text
    assert "# C140583 (after, after owner)" in \
        session.diagnostic_selected_cards_text
    assert "# S140476 (source, primary)" in \
        session.diagnostic_selected_cards_text

    selected = selected_critical_evidence_data(
        transitions, row["index"], session.viewer.plane,
        display_span=max(BOUNDS[1] - BOUNDS[0], BOUNDS[3] - BOUNDS[2]))
    assert selected["witness"]["x"]
    assert len(selected["probe_points"]["x"]) == 2
    assert selected["direction"]["x1"]
    assert selected["tile"]["left"]
    assert selected["boundary"]["xs"]
    assert selected["boundary"]["color"] == ["#d32f2f"]
    assert selected["boundary"]["dash"] == ["dotted"]

    receipt = session.diagnostic_receipt()
    assert receipt["schema"] == "aleathor.slice-diagnostic-receipt.v2"
    assert receipt["certification"]["state"] == "errors_found"
    assert receipt["view"]["bounds"] == pytest.approx(BOUNDS)
    assert receipt["transition_receipt"]["verification_complete"] is True
    assert len(receipt["critical_finding_groups"]) == 1
    retained = receipt["critical_finding_groups"][0]
    assert _is_target(retained)
    assert retained["witness_count"] == len(transitions["critical_findings"])
    assert retained["boundary_pieces"][0]["surface_id"] == 140476
    assert len(retained["boundary_pieces"][0]["uv_points"]) == 17
    assert receipt["transition_receipt"][
        "critical_boundary_evidence_count"] == len(
            transitions["critical_findings"])
