# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Stable, presentation-independent geometry-diagnostic certification."""

from __future__ import annotations

from typing import Any, Mapping, Optional


CERTIFICATION_SCHEMA = "aleathor.slice-diagnostic-certification.v1"


def _finding_kind(finding: Mapping[str, Any]) -> str:
    """Classify retained evidence without promoting incomplete observations."""
    category = str(finding.get("category", "inconclusive")).lower()
    subtype = str(finding.get("subtype", finding.get("kind", ""))).lower()
    evidence = str(finding.get("evidence_level", "")).lower()
    complete = bool(finding.get("complete", True))
    if (not complete or category in {"inconclusive", "unresolved"} or
            "inconclusive" in evidence or "unresolved" in subtype):
        return "unresolved"
    if category == "gap" or "gap" in subtype:
        return "gap"
    if category == "overlap" or "overlap" in subtype:
        return "overlap"
    return "transition"


def critical_owner_identity(finding: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return the bounded after-side ownership evidence in stable order."""
    owners = []
    for value in finding.get("owner_cell_ids", ()) or ():
        try:
            owners.append(int(value))
        except (TypeError, ValueError):
            owners.append(str(value))
    try:
        count = int(finding.get("after_owner_count", len(owners)) or 0)
    except (TypeError, ValueError):
        count = -1
    return (
        tuple(sorted(set(owners), key=lambda value: (str(type(value)), value))),
        count,
        bool(finding.get("owner_evidence_truncated", False)),
    )


def critical_evidence_identity(
        finding: Mapping[str, Any]) -> tuple[Any, ...]:
    """Collapse repeated witnesses without losing ownership or placement."""
    return tuple(finding.get(name) for name in (
        "category", "subtype", "kind", "universe_id", "current_cell_id",
        "after_cell_id", "primary_surface_id", "source_surface_id",
        "connecting_surface_id", "source_occurrence_key",
        "source_universe_occurrence_key")) + critical_owner_identity(finding) + (
            bool(finding.get("complete", True)),
            str(finding.get("evidence_level", "")),
        )


def critical_family_identity(
        finding: Mapping[str, Any]) -> tuple[Any, ...]:
    """Group related evidence for browsing without claiming connectivity."""
    return tuple(finding.get(name) for name in (
        "category", "subtype", "kind", "universe_id", "current_cell_id",
        "after_cell_id", "primary_surface_id", "source_surface_id",
        "connecting_surface_id")) + critical_owner_identity(finding) + (
            _finding_kind(finding),
        )


def slice_diagnostic_certification(
        coverage_report: Optional[Mapping[str, Any]],
        transition_report: Optional[Mapping[str, Any]],
        ) -> dict[str, Any]:
    """Return the formal verdict for one committed 2D diagnostic.

    ``verified_clean`` requires a complete exact-coverage report, a complete
    full-view arrangement, and complete occurrence enumeration. Concrete gap,
    overlap, or transition evidence yields
    ``errors_found`` even when other work remains. Every other outcome is
    ``inconclusive``; an empty or partially processed result is never clean.

    The returned mapping is JSON-safe and versioned so API consumers do not
    need to infer semantics from viewer prose or individual resource counters.
    """
    coverage_components = list((coverage_report or {}).get("components", ()))
    critical_findings = list((transition_report or {}).get(
        "critical_findings", ()))

    counts = {kind: 0 for kind in ("gap", "overlap", "transition", "unresolved")}
    for component in coverage_components:
        evidence = str(component.get("evidence_level", ""))
        kind = _finding_kind({
            **component,
            "complete": component.get(
                "complete", evidence.startswith("confirmed")),
        })
        counts[kind] += 1
    groups: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for finding in critical_findings:
        groups.setdefault(critical_evidence_identity(finding), finding)
    for finding in groups.values():
        counts[_finding_kind(finding)] += 1

    confirmed = counts["gap"] + counts["overlap"] + counts["transition"]
    unresolved = counts["unresolved"]
    coverage_complete = (
        coverage_report is not None and
        not bool(coverage_report.get("incomplete", True)) and
        int(coverage_report.get("omitted_component_count", 0)) == 0 and
        int(coverage_report.get("incomplete_point_count", 0)) == 0)
    full_view = (
        transition_report is not None and
        transition_report.get("verification_scope") == "full_view")
    arrangement_complete = (
        full_view and bool(transition_report.get("arrangement_complete", False)))
    occurrence_enumeration_complete = bool(
        full_view and transition_report.get(
            "occurrence_enumeration_complete", False))
    analysis_complete = bool(
        coverage_complete and arrangement_complete and
        occurrence_enumeration_complete and unresolved == 0)

    reasons = []
    if confirmed:
        reasons.append("confirmed_errors")
    if coverage_report is None:
        reasons.append("coverage_not_run")
    elif not coverage_complete:
        reasons.append("coverage_incomplete")
    if transition_report is None or not full_view:
        reasons.append("arrangement_not_run")
    elif not arrangement_complete:
        if int(transition_report.get("verification_tiles_queued", 0)) > 0:
            reasons.append("arrangement_pending")
        else:
            reasons.append("arrangement_incomplete")
    elif not occurrence_enumeration_complete:
        reasons.append("occurrence_enumeration_incomplete")
    if unresolved:
        reasons.append("unresolved_evidence")

    if confirmed:
        state = "errors_found"
    elif analysis_complete:
        state = "verified_clean"
    else:
        state = "inconclusive"

    return {
        "schema": CERTIFICATION_SCHEMA,
        "state": state,
        "analysis_complete": analysis_complete,
        "coverage_complete": coverage_complete,
        "arrangement_complete": arrangement_complete,
        "occurrence_enumeration_complete": occurrence_enumeration_complete,
        "confirmed_error_group_count": confirmed,
        "unresolved_group_count": unresolved,
        "counts": counts,
        "reasons": reasons,
    }
