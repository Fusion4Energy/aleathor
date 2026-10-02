# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Semantic tests for the shared geometry-investigation verdict."""

import aleathor as ath

from aleathor.viewer.investigation_evidence import (
    diagnostic_snapshot, native_slice_snapshot)
from aleathor.viewer.panel.presentation import investigation_header_text
from aleathor.viewer.panel.presentation import (
    diagnostic_result_catalog, investigation_summary_text)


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


def test_native_unresolved_scope_is_visible_as_a_needs_review_result():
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
    assert [(row["source"], row["index"], row["kind"])
            for row in catalog["rows"]] == [
                ("native", snapshot.evidence[0].evidence_id, "unresolved")]
    assert snapshot.evidence[0].bounds == (-0.5, 0.5, -0.25, 0.25)


def test_clean_claim_conflicting_with_evidence_is_explicit():
    snapshot = native_slice_snapshot(_native_report(
        certified_clean=True,
        confirmed_gap_witness_count=2))

    assert snapshot.verdict.state == "conflict"
    assert snapshot.verdict.confirmed_categories == ("gap",)
    assert "conflicting_clean_claim" in snapshot.verdict.reasons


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
            "receipt": {"page_index": 0}, "witnesses": [], "circles": [],
            "regions": [],
            "intervals": [{
                "evidence_scope": "verified_interval",
                "negative_side_kind": "overlap",
                "positive_side_kind": "normal",
                "uv_start": (0, -1), "uv_end": (0, 1),
                "negative_owner_cell_ids": (10, 20),
                "positive_owner_cell_ids": (10,), "surface_id": 7,
            }],
        }])

    snapshot = native_slice_snapshot(report)

    assert snapshot.verdict.headline == "Problems found"
    assert not snapshot.verdict.fully_checked
    assert investigation_summary_text(snapshot).startswith(
        "The findings are confirmed, but some of the selected area remains")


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
    assert investigation_summary_text(snapshot).startswith(
        "The selected area was fully checked.")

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
