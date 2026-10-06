# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Normalize geometry evidence and derive one conservative slice verdict.

This module is deliberately independent of Panel and Bokeh.  Native slice
pages and the older coverage/transition reports remain authoritative source
records; the immutable objects below describe only what the product may claim
about one captured investigation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

from ..diagnostics import slice_diagnostic_certification


Bounds = Tuple[float, float, float, float]
Point = Tuple[float, float]
CONFIRMED_KINDS = frozenset(("gap", "overlap", "transition", "problem"))


@dataclass(frozen=True)
class InvestigationEvidence:
    """One retained observation with stable provenance inside a check."""

    evidence_id: str
    source: str
    kind: str
    strength: str
    scope: str
    page_index: int = -1
    uv: Optional[Point] = None
    uv_start: Optional[Point] = None
    uv_end: Optional[Point] = None
    radius: Optional[float] = None
    bounds: Optional[Bounds] = None
    owner_cell_ids: Tuple[int, ...] = ()
    context_cell_ids: Tuple[int, ...] = ()
    surface_id: Optional[int] = None
    record_count: int = 1
    polygon_uv: Tuple[Point, ...] = ()
    region_id: str = ""


@dataclass(frozen=True)
class InvestigationCoverage:
    """Classification state for one requested problem category."""

    category: str
    state: str
    bounds: Optional[Bounds] = None
    reason: str = ""

    @property
    def complete(self) -> bool:
        return self.state == "complete"


@dataclass(frozen=True)
class InvestigationVerdict:
    """The complete user-facing conclusion for one evidence snapshot."""

    state: str
    headline: str
    confirmed_categories: Tuple[str, ...]
    fully_checked: bool
    gaps_assessed: bool
    reasons: Tuple[str, ...]


@dataclass(frozen=True)
class InvestigationSnapshot:
    """Immutable normalized evidence, coverage, and its derived verdict."""

    evidence: Tuple[InvestigationEvidence, ...]
    coverage: Tuple[InvestigationCoverage, ...]
    verdict: InvestigationVerdict
    detail_available: bool = True


def _point(value) -> Optional[Point]:
    try:
        point = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None
    return point if len(point) == 2 else None


def _bounds(value) -> Optional[Bounds]:
    try:
        bounds = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None
    return bounds if len(bounds) == 4 else None


def _ids(values) -> Tuple[int, ...]:
    result = []
    for value in values or ():
        try:
            result.append(int(value))
        except (TypeError, ValueError):
            continue
    return tuple(sorted(set(result)))


def derive_investigation_verdict(
        evidence: Tuple[InvestigationEvidence, ...],
        coverage: Tuple[InvestigationCoverage, ...], *,
        source_claimed_clean: bool = False,
        source_incomplete: bool = False) -> InvestigationVerdict:
    """Reduce compatible evidence into a conservative product verdict."""
    confirmed = tuple(sorted({item.kind for item in evidence
                              if item.strength == "confirmed" and
                              item.kind in CONFIRMED_KINDS}))
    requested = tuple(item for item in coverage
                      if item.state != "not_assessed")
    fully_checked = bool(requested) and all(item.complete for item in requested)
    gaps_assessed = any(item.category == "gap" and
                        item.state != "not_assessed" for item in coverage)
    reasons = []
    if confirmed:
        reasons.append("confirmed_problems")
    if source_incomplete or not fully_checked:
        reasons.append("check_incomplete")
    if any(item.state == "unresolved" for item in requested):
        reasons.append("unresolved_scope")
    conflict = bool(source_claimed_clean and
                    (confirmed or source_incomplete or not fully_checked))
    if conflict:
        reasons.append("conflicting_clean_claim")
        return InvestigationVerdict(
            state="conflict",
            headline="Conflicting results · review required",
            confirmed_categories=confirmed,
            fully_checked=False,
            gaps_assessed=gaps_assessed,
            reasons=tuple(reasons))
    if confirmed:
        return InvestigationVerdict(
            state="problems_found",
            headline="Problems found",
            confirmed_categories=confirmed,
            fully_checked=fully_checked,
            gaps_assessed=gaps_assessed,
            reasons=tuple(reasons))
    if not fully_checked:
        return InvestigationVerdict(
            state="incomplete",
            headline="Check incomplete",
            confirmed_categories=(), fully_checked=False,
            gaps_assessed=gaps_assessed, reasons=tuple(reasons))
    return InvestigationVerdict(
        state="verified_clear",
        headline=("No gaps or overlaps found in the checked area"
                  if gaps_assessed else
                  "No overlaps found in the checked area"),
        confirmed_categories=(), fully_checked=True,
        gaps_assessed=gaps_assessed, reasons=())


def _native_evidence(report: Mapping[str, Any], *,
                     require_coverage: bool) -> Tuple[InvestigationEvidence, ...]:
    evidence = []
    retained_counts = {"interval": 0, "circle": 0, "region": 0,
                       "gap_witness": 0, "overlap_witness": 0}
    query_id = report.get("query_id", "pending")
    for page in report.get("pages", ()):
        receipt = page.get("receipt", {})
        page_index = int(receipt.get("page_index", -1))
        prefix = "native:{}:{}".format(query_id, page_index)
        for index, witness in enumerate(page.get("witnesses", ())):
            if witness.get("visualization_status") == "boundary_only":
                continue
            kind = str(witness.get("kind", "unresolved"))
            if kind == "gap" and not require_coverage:
                continue
            if kind not in ("gap", "overlap"):
                continue
            retained_counts[kind + "_witness"] += 1
            owners = _ids(owner.get("cell_id") for owner in
                          witness.get("owners", ()) if isinstance(owner, Mapping))
            evidence.append(InvestigationEvidence(
                evidence_id="{}:witness:{}".format(prefix, index),
                source="native_slice", kind=kind, strength="confirmed",
                scope="point", page_index=page_index,
                uv=_point(witness.get("uv")), owner_cell_ids=owners))
        for index, interval in enumerate(page.get("intervals", ())):
            kinds = {str(interval.get(name, "")) for name in
                     ("negative_side_kind", "positive_side_kind")}
            for kind in sorted(kinds & {"gap", "overlap"}):
                if kind == "gap" and not require_coverage:
                    continue
                retained_counts["interval"] += 1
                negative_ids = _ids(interval.get(
                    "negative_owner_cell_ids", ()))
                positive_ids = _ids(interval.get(
                    "positive_owner_cell_ids", ()))
                negative_matches = interval.get("negative_side_kind") == kind
                positive_matches = interval.get("positive_side_kind") == kind
                owner_ids = _ids(
                    (negative_ids if negative_matches else ()) +
                    (positive_ids if positive_matches else ()))
                context_ids = _ids(
                    (negative_ids if not negative_matches else ()) +
                    (positive_ids if not positive_matches else ()))
                surface = interval.get("surface_id")
                evidence.append(InvestigationEvidence(
                    evidence_id="{}:interval:{}:{}".format(
                        prefix, index, kind),
                    source="native_slice", kind=kind, strength="confirmed",
                    scope="boundary", page_index=page_index,
                    uv_start=_point(interval.get("uv_start")),
                    uv_end=_point(interval.get("uv_end")),
                    owner_cell_ids=owner_ids,
                    context_cell_ids=context_ids,
                    surface_id=int(surface) if surface is not None else None))
        for index, circle in enumerate(page.get("circles", ())):
            kinds = {str(circle.get(name, "")) for name in
                     ("inside_kind", "outside_kind")}
            for kind in sorted(kinds & {"gap", "overlap"}):
                if kind == "gap" and not require_coverage:
                    continue
                retained_counts["circle"] += 1
                inside_ids = _ids(circle.get("inside_owner_cell_ids", ()))
                outside_ids = _ids(circle.get("outside_owner_cell_ids", ()))
                inside_matches = circle.get("inside_kind") == kind
                outside_matches = circle.get("outside_kind") == kind
                owner_ids = _ids(
                    (inside_ids if inside_matches else ()) +
                    (outside_ids if outside_matches else ()))
                context_ids = _ids(
                    (inside_ids if not inside_matches else ()) +
                    (outside_ids if not outside_matches else ()))
                surface = circle.get("surface_id")
                evidence.append(InvestigationEvidence(
                    evidence_id="{}:circle:{}:{}".format(prefix, index, kind),
                    source="native_slice", kind=kind, strength="confirmed",
                    scope="boundary", page_index=page_index,
                    uv=_point(circle.get("center_uv")),
                    radius=(float(circle["radius"])
                            if circle.get("radius") is not None else None),
                    owner_cell_ids=owner_ids,
                    context_cell_ids=context_ids,
                    surface_id=int(surface) if surface is not None else None))
        for index, region in enumerate(page.get("regions", ())):
            kind = str(region.get("kind", "unresolved"))
            if kind == "gap" and not require_coverage:
                continue
            if kind not in ("gap", "overlap", "unresolved"):
                continue
            retained_counts["region"] += int(kind in ("gap", "overlap"))
            low = _point(region.get("uv_min"))
            high = _point(region.get("uv_max"))
            region_bounds = ((low[0], high[0], low[1], high[1])
                             if low is not None and high is not None else
                             _bounds(region.get("bounds")))
            evidence.append(InvestigationEvidence(
                evidence_id="{}:region:{}".format(prefix, index),
                source="native_slice", kind=kind,
                strength=("confirmed" if kind in ("gap", "overlap")
                          else "unresolved"),
                scope="area", page_index=page_index,
                bounds=region_bounds,
                polygon_uv=tuple(tuple(point) for point in region.get("polygon_uv", ())),
                owner_cell_ids=_ids(region.get("owner_cell_ids", ()))))
        for index, unresolved in enumerate(page.get("unresolved", ())):
            low = _point(unresolved.get("uv_min"))
            high = _point(unresolved.get("uv_max"))
            item_bounds = ((low[0], high[0], low[1], high[1])
                           if low is not None and high is not None else None)
            evidence.append(InvestigationEvidence(
                evidence_id="{}:unresolved:{}".format(prefix, index),
                source="native_slice", kind="unresolved",
                strength="unresolved", scope="area", page_index=page_index,
                uv=_point(unresolved.get("uv")), bounds=item_bounds))

    # Receipt counts survive bounded display-record retention.  Preserve their
    # verdict even when exact records were intentionally omitted.
    for kind in ("gap", "overlap"):
        if kind == "gap" and not require_coverage:
            continue
        reported = int(report.get(
            "confirmed_{}_witness_count".format(kind), 0))
        retained = retained_counts[kind + "_witness"]
        if reported > retained:
            evidence.append(InvestigationEvidence(
                evidence_id="native:{}:{}-witness-summary".format(
                    query_id, kind), source="native_slice", kind=kind,
                strength="confirmed", scope="summary",
                record_count=reported - retained))
    reported_boundaries = (int(report.get("defect_interval_count", 0)) +
                           int(report.get("defect_circle_count", 0)) +
                           int(report.get("defect_region_count", 0)))
    retained_boundaries = sum(retained_counts[name] for name in
                              ("interval", "circle", "region"))
    if reported_boundaries > retained_boundaries and not any(
            item.strength == "confirmed" for item in evidence):
        evidence.append(InvestigationEvidence(
            evidence_id="native:{}:problem-summary".format(query_id),
            source="native_slice", kind="problem", strength="confirmed",
            scope="summary",
            record_count=reported_boundaries - retained_boundaries))
    reported_unresolved = int(report.get("unresolved_page_count", 0))
    retained_unresolved = sum(
        item.kind == "unresolved" for item in evidence)
    if reported_unresolved > retained_unresolved:
        evidence.append(InvestigationEvidence(
            evidence_id="native:{}:unresolved-summary".format(query_id),
            source="native_slice", kind="unresolved",
            strength="unresolved", scope="summary",
            record_count=reported_unresolved - retained_unresolved))
    return tuple(evidence)


def native_slice_snapshot(report: Mapping[str, Any], *,
                          require_coverage: bool = True
                          ) -> InvestigationSnapshot:
    """Adapt a native slice-error report without interpreting drawing output."""
    evidence = _native_evidence(report, require_coverage=require_coverage)
    from .investigation_regions import group_native_regions
    evidence = group_native_regions(report, evidence)
    finished = bool(report.get("finished", False))
    classified = bool(report.get("scope_classified", False))
    unresolved = int(report.get("unresolved_page_count", 0)) > 0
    failed = bool(report.get("failed_pages"))
    complete = finished and classified and not unresolved and not failed
    state = "complete" if complete else "unresolved" if unresolved else "partial"
    bounds = _bounds(report.get("required_bounds"))
    coverage = [InvestigationCoverage(
        category="overlap", state=state, bounds=bounds,
        reason="" if complete else "native_scope_incomplete")]
    coverage.append(InvestigationCoverage(
        category="gap", state=state if require_coverage else "not_assessed",
        bounds=bounds,
        reason=("" if complete else "native_scope_incomplete")
        if require_coverage else "coverage_not_required"))
    source_incomplete = not complete
    verdict = derive_investigation_verdict(
        evidence, tuple(coverage),
        source_claimed_clean=bool(report.get("certified_clean", False)),
        source_incomplete=source_incomplete)
    return InvestigationSnapshot(
        evidence=evidence, coverage=tuple(coverage), verdict=verdict,
        detail_available=bool(report.get("presentation_complete", True)))


def diagnostic_snapshot(
        coverage_report: Optional[Mapping[str, Any]],
        transition_report: Optional[Mapping[str, Any]], *,
        require_coverage: bool = True) -> InvestigationSnapshot:
    """Adapt the established coverage/transition diagnostic contract."""
    certification = slice_diagnostic_certification(
        coverage_report, transition_report)
    evidence = []
    for index, component in enumerate((coverage_report or {}).get(
            "components", ())):
        category = str(component.get("category", "unresolved")).lower()
        evidence_level = str(component.get("evidence_level", "")).lower()
        kind = (category if category in ("gap", "overlap") else
                "unresolved")
        if kind == "gap" and not require_coverage:
            continue
        strength = ("confirmed" if evidence_level.startswith("confirmed") and
                    kind in ("gap", "overlap") else "unresolved")
        evidence.append(InvestigationEvidence(
            evidence_id="coverage:{}".format(index), source="coverage_grid",
            kind=kind, strength=strength, scope="sampled_area",
            owner_cell_ids=_ids(component.get("owner_cell_ids", ()))))
    for index, finding in enumerate((transition_report or {}).get(
            "critical_findings", ())):
        category = str(finding.get("category", "transition")).lower()
        subtype = str(finding.get("subtype", finding.get("kind", ""))).lower()
        if category not in ("gap", "overlap"):
            if "gap" in subtype:
                category = "gap"
            elif "overlap" in subtype:
                category = "overlap"
            elif category in ("unresolved", "inconclusive") or not bool(
                    finding.get("complete", True)):
                category = "unresolved"
            else:
                category = "transition"
        if category == "gap" and not require_coverage:
            continue
        evidence.append(InvestigationEvidence(
            evidence_id="transition:{}".format(index),
            source="transition_verification", kind=category,
            strength=("confirmed" if category in CONFIRMED_KINDS and bool(
                finding.get("complete", True)) else "unresolved"),
            scope="point", uv=_point(finding.get("uv")),
            owner_cell_ids=_ids(finding.get("owner_cell_ids", ())),
            surface_id=(int(finding["source_surface_id"])
                        if finding.get("source_surface_id") is not None else None)))
    complete = bool(certification["analysis_complete"])
    state = "complete" if complete else "unresolved" if int(
        certification["unresolved_group_count"]) else "partial"
    coverage = (
        InvestigationCoverage("overlap", state,
                              reason="" if complete else "diagnostic_incomplete"),
        InvestigationCoverage(
            "gap", state if require_coverage else "not_assessed",
            reason=("" if complete else "diagnostic_incomplete")
            if require_coverage else "coverage_not_required"),
    )
    verdict = derive_investigation_verdict(
        tuple(evidence), coverage,
        source_claimed_clean=certification["state"] == "verified_clean",
        source_incomplete=not complete)
    return InvestigationSnapshot(tuple(evidence), coverage, verdict)
