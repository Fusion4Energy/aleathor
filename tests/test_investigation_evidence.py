# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Semantic tests for the shared geometry-investigation verdict."""

import aleathor as ath

from aleathor.viewer.investigation_evidence import (
    diagnostic_snapshot, native_slice_snapshot)
from aleathor.viewer.panel.presentation import investigation_header_text
from aleathor.viewer.panel.presentation import (
    diagnostic_result_catalog, investigation_summary_text, verified_slice_data)


def _native_report(**updates):
    report = {
        "query_id": 1,
        "required_bounds": (-1, 1, -1, 1),
        "pages": [],
        "finished": True,
        "scope_classified": True,
        "certified_clean": True,
        "defect_interval_count": 0,
        "defect_circle_count": 0,
        "defect_region_count": 0,
        "confirmed_gap_witness_count": 0,
        "confirmed_overlap_witness_count": 0,
        "unresolved_page_count": 0,
        "failed_pages": {},
        "presentation_complete": True,
    }
    report.update(updates)
    return report


def test_native_witness_only_defect_blocks_clean_verdict():
    report = _native_report(
        certified_clean=False,
        confirmed_overlap_witness_count=1,
        pages=[{
            "receipt": {"page_index": 0},
            "intervals": [], "circles": [], "regions": [],
            "witnesses": [{
                "evidence_scope": "verified_point", "kind": "overlap",
                "uv": (0.25, -0.5),
                "owners": [{"cell_id": 10}, {"cell_id": 20}],
            }],
        }])

    snapshot = native_slice_snapshot(report)

    assert snapshot.verdict.state == "problems_found"
    assert snapshot.verdict.fully_checked
    assert snapshot.verdict.confirmed_categories == ("overlap",)
    assert snapshot.evidence[0].owner_cell_ids == (10, 20)


def test_incomplete_empty_native_report_never_claims_clear():
    snapshot = native_slice_snapshot(_native_report(
        finished=True, scope_classified=False, certified_clean=False,
        presentation_complete=False))

    assert snapshot.verdict.state == "incomplete"
    assert snapshot.verdict.headline == "Check incomplete"
    assert not snapshot.detail_available


def test_native_unresolved_scope_is_retained_but_not_shown_as_a_finding():
    snapshot = native_slice_snapshot(_native_report(
        scope_classified=False, certified_clean=False,
        unresolved_page_count=1,
        pages=[{
            "receipt": {"page_index": 0},
            "intervals": [], "circles": [], "regions": [], "witnesses": [],
            "unresolved": [{
                "reason": "numerical_unresolved",
                "uv_min": (-0.5, -0.25), "uv_max": (0.5, 0.25),
            }],
        }]))

    catalog = diagnostic_result_catalog(
        None, None, investigation_snapshot=snapshot)

    assert snapshot.verdict.state == "incomplete"
    assert catalog["rows"] == []
    assert investigation_header_text(snapshot) == "**No geometry errors found**"
    assert snapshot.evidence[0].bounds == (-0.5, 0.5, -0.25, 0.25)


def test_clean_claim_conflicting_with_evidence_is_explicit():
    snapshot = native_slice_snapshot(_native_report(
        certified_clean=True,
        confirmed_gap_witness_count=2))

    assert snapshot.verdict.state == "conflict"
    assert snapshot.verdict.confirmed_categories == ("gap",)
    assert "conflicting_clean_claim" in snapshot.verdict.reasons
    assert investigation_header_text(snapshot) == "**Problems found**"
    assert investigation_summary_text(snapshot) == "Found: Gaps."


def test_overlap_only_clear_verdict_says_gaps_were_not_assessed():
    snapshot = native_slice_snapshot(
        _native_report(), require_coverage=False)

    assert snapshot.verdict.state == "verified_clear"
    assert snapshot.verdict.headline == \
        "No overlaps found in the checked area"
    assert not snapshot.verdict.gaps_assessed


def test_native_boundary_categories_do_not_depend_on_region_count():
    report = _native_report(
        certified_clean=False, defect_interval_count=1,
        pages=[{
            "receipt": {"page_index": 0}, "witnesses": [], "circles": [],
            "regions": [],
            "intervals": [{
                "evidence_scope": "verified_interval",
                "negative_side_kind": "overlap",
                "positive_side_kind": "gap",
                "uv_start": (0, -1), "uv_end": (0, 1),
                "negative_owner_cell_ids": (10, 20),
                "positive_owner_cell_ids": (), "surface_id": 7,
            }],
        }])

    snapshot = native_slice_snapshot(report)

    assert snapshot.verdict.state == "problems_found"
    assert snapshot.verdict.confirmed_categories == ("gap", "overlap")
    assert {item.scope for item in snapshot.evidence} == {"boundary"}


def test_confirmed_problem_is_not_described_as_incomplete():
    report = _native_report(
        finished=False, scope_classified=False, certified_clean=False,
        defect_interval_count=1,
        pages=[{
            "receipt": {"query_id": 1, "page_index": 0}, "witnesses": [], "circles": [],
            "regions": [],
            "unresolved": [{
                "reason": "numerical_unresolved",
                "uv_min": (-0.5, -0.25), "uv_max": (0.5, 0.25),
            }],
            "intervals": [{
                "evidence_scope": "verified_interval",
                "negative_side_kind": "overlap",
                "positive_side_kind": "normal",
                "uv_start": (0, -1), "uv_end": (0, 1),
                "endpoint_uncertainty": (0.0, 0.0),
                "negative_owner_cell_ids": (10, 20),
                "positive_owner_cell_ids": (10,), "surface_id": 7,
            }],
        }])

    snapshot = native_slice_snapshot(report)

    assert snapshot.verdict.headline == "Problems found"
    assert not snapshot.verdict.fully_checked
    assert investigation_summary_text(snapshot) == "Found: Overlaps."
    assert investigation_header_text(snapshot) == "**Problems found**"
    assert diagnostic_result_catalog(
        None, None, investigation_snapshot=snapshot)["total"] == 1

    drawing = verified_slice_data(report)
    assert drawing["lines"]["kind"] == ["overlap"]
    assert drawing["lines"]["xs"] == [[0.0, 0.0]]
    assert drawing["boxes"]["left"] == []


def test_existing_diagnostics_enter_the_same_verdict_model():
    coverage = {"incomplete": False, "components": []}
    transitions = {
        "verification_scope": "full_view",
        "arrangement_complete": True,
        "occurrence_enumeration_complete": True,
        "critical_findings": [{
            "category": "overlap", "complete": True,
            "uv": (0.0, 0.0), "owner_cell_ids": (3, 4),
            "source_surface_id": 9,
        }],
    }

    snapshot = diagnostic_snapshot(coverage, transitions)

    assert snapshot.verdict.state == "problems_found"
    assert snapshot.verdict.fully_checked
    assert snapshot.verdict.confirmed_categories == ("overlap",)
    assert snapshot.evidence[0].source == "transition_verification"


def test_notebook_19_geometry_reports_both_problem_categories():
    model = ath.Model("investigation acceptance")
    model.add_cell(region=-ath.XPlane(0.0), cell_id=10, material=0)
    model.add_cell(
        region=-ath.Sphere(0.0, 0.0, 0.0, radius=0.6),
        cell_id=20, material=0)
    with model.analysis.slice_error_scan(
            axis="z", value=0.0, required_bounds=(-1, 1, -1, 1),
            tile_columns=3, tile_rows=1) as scan:
        scan.run_pages(range(scan.page_count), workers=1)
        report = scan.report()

    snapshot = native_slice_snapshot(report)

    assert report["defect_region_count"] == 0
    assert snapshot.verdict.state == "problems_found"
    assert snapshot.verdict.fully_checked
    assert snapshot.verdict.confirmed_categories == ("gap", "overlap")
    assert investigation_header_text(snapshot) == "**Problems found**"
    assert investigation_summary_text(snapshot) == "Found: Gaps, Overlaps."

    catalog = diagnostic_result_catalog(
        None, None, investigation_snapshot=snapshot)
    assert {(row["source"], row["kind"]) for row in catalog["rows"]} == {
        ("native", "gap"), ("native", "overlap")}
    assert len({row["index"] for row in catalog["rows"]}) == len(catalog["rows"])
    assert all("U " in row["label"] for row in catalog["rows"])
    overlap_row = next(row for row in catalog["rows"]
                       if row["kind"] == "overlap")
    assert "cells 10/20" in overlap_row["label"]
    assert catalog["retained_sample_count"] >= 2


def test_connected_example_groups_samples_and_boundaries_into_two_findings():
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model('two connected findings')
    model.add_cell(region=-ath.XPlane(0), cell_id=10, material=0)
    model.add_cell(region=-ath.Sphere(0, 0, 0, radius=0.6), cell_id=20, material=0)
    session = SliceSession(SliceViewer(model, bounds=(-1, 1, -1, 1), pixel_size=(8, 8)))
    try:
        session.start_geometry_investigation()
        while session.verified_slice_running:
            session._run_verified_slice_page()
        snapshot = session.investigation_snapshot
        rows = diagnostic_result_catalog(None, None, investigation_snapshot=snapshot)['rows']
        assert [row['kind'] for row in rows] == ['gap', 'overlap']
        assert [row['record_count'] for row in rows] == [10, 9]
        assert {key for row in rows for key in row['indices']} == {
            item.evidence_id for item in snapshot.evidence}
        # Clicking any supporting sample selects the same region and retains
        # the complete evidence, including boundary pieces, in its details.
        import json
        session.select_diagnostic_result('native', rows[1]['indices'][-1], focus=False)
        assert session.diagnostic_selected_native_kind == rows[1]['index']
        assert '7 point sample(s), 2 boundary piece(s)' in session.diagnostic_detail_text
        assert len(json.loads(session.diagnostic_selected_evidence_text)['supporting_evidence']) == 9
        assert session.diagnostic_selected_bounds[0] <= -0.6
    finally:
        session.close()


def test_disconnected_overlaps_with_the_same_cells_remain_separate():
    model = ath.Model('disconnected overlap')
    model.add_cell(region=-ath.ZPlane(2), cell_id=10, material=0)
    model.add_cell(region=((+ath.XPlane(-2.5) & -ath.XPlane(-1.5)) |
                           (+ath.XPlane(1.5) & -ath.XPlane(2.5))), cell_id=20, material=0)
    with model.analysis.slice_error_scan(
            axis='z', value=0, required_bounds=(-3, 3, -1, 1),
            filter_boundary_overlaps=True) as scan:
        scan.run_page(0)
        snapshot = native_slice_snapshot(scan.report())
    rows = diagnostic_result_catalog(None, None, investigation_snapshot=snapshot)['rows']
    assert len(rows) == 2
    assert all(row['kind'] == 'overlap' and row['cell_ids'] == (10, 20) for row in rows)
    groups = [set(row['indices']) for row in rows]
    assert not groups[0] & groups[1]


def test_classified_neighbors_join_but_unchecked_space_does_not():
    from aleathor.viewer.investigation_evidence import InvestigationEvidence
    from aleathor.viewer.investigation_regions import group_native_regions

    def page(index, left, right):
        return {'receipt': {'page_index': index, 'scope_classified': True,
                           'output_complete': True, 'core_uv_min': (left, -1),
                           'core_uv_max': (right, 1)}}

    evidence = (
        InvestigationEvidence('left', 'native_slice', 'gap', 'confirmed', 'point',
                              page_index=0, uv=(-0.5, 0)),
        InvestigationEvidence('right', 'native_slice', 'gap', 'confirmed', 'point',
                              page_index=1, uv=(0.5, 0)),
    )
    report = {'pages': [page(0, -1, 0), page(1, 0, 1)]}
    grouped = group_native_regions(report, evidence)
    assert grouped[0].region_id == grouped[1].region_id == 'left'
    report['pages'][1] = page(1, 0.25, 1)
    assert all(not item.region_id for item in group_native_regions(report, evidence))
    report['pages'][1] = page(1, 0, 1)
    report['presentation_complete'] = False
    assert group_native_regions(report, evidence) == evidence
