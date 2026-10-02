# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Convert render and inspection values into Bokeh-ready presentation data.

Functions here are pure transformations: RGBA image packing, glyph source
columns, labels, and human-readable status text.  They must not import Panel,
create widgets, mutate sessions, or call the model.  Put a reusable formatting
or source-shaping rule here so it can be tested without a browser document.
"""

from __future__ import annotations

from html import escape
from typing import Tuple

import numpy as np

from ...diagnostics import (critical_evidence_identity,
                            critical_family_identity,
                            slice_diagnostic_certification)
from ...colors import CONTINUOUS_COLOR_STOPS, is_continuous_color_by, normalize_color_by
from ...slice_errors import slice_error_overlay
from ..plane import SlicePlane


LEGEND_PAGE_SIZE = 50
ERROR_BOUNDARY_COLOR = "#d32f2f"


def verified_slice_data(report, finding_filter="All", *, show_details=True):
    """Make separate Bokeh sources for native verified and unresolved evidence."""
    lines = {"xs": [], "ys": [], "color": [], "dash": [],
             "kind": [], "label": [], "evidence_id": []}
    regions = {"xs": [], "ys": [], "color": [], "kind": [], "label": [], "evidence_id": []}
    witnesses = {"x": [], "y": [], "color": [], "marker": [],
                 "kind": [], "label": [], "evidence_id": []}
    boxes = {"left": [], "right": [], "bottom": [], "top": [],
             "color": [], "fill_alpha": [], "line_alpha": [],
             "line_dash": [], "kind": [], "label": [], "evidence_id": []}
    if report is None:
        return {"lines": lines, "regions": regions,
                "witnesses": witnesses, "boxes": boxes}
    overlay = slice_error_overlay(report)
    classified_pages = {page["receipt"]["page_index"] for page in report.get("pages", ())
                        if page["receipt"].get("scope_classified", False)}
    outlined = {(item["page_index"], item["kind"]) for item in overlay["lines"]}
    for item in overlay["lines"]:
        if not diagnostic_filter_matches(item["kind"], finding_filter):
            continue
        lines["evidence_id"].append(item.get("evidence_id", ""))
        start, end = item["uv_start"], item["uv_end"]
        lines["xs"].append([start[0], end[0]])
        lines["ys"].append([start[1], end[1]])
        # Match the familiar MCNP plot convention: every confirmed geometry
        # error boundary is a red dotted line. Category remains available in
        # the marker shape, hover label, result list, and retained evidence.
        lines["color"].append(ERROR_BOUNDARY_COLOR)
        lines["dash"].append("dotted")
        lines["kind"].append(item["kind"])
        lines["label"].append(
            "Verified {} boundary · surface {} · page {}".format(
                item["kind"], item["surface_id"], item["page_index"] + 1))
    for item in overlay["regions"]:
        if (item["kind"] not in ("gap", "overlap") or
                not diagnostic_filter_matches(item["kind"], finding_filter)):
            continue
        regions["evidence_id"].append(item.get("evidence_id", ""))
        polygon = item["polygon_uv"]
        regions["xs"].append([point[0] for point in polygon])
        regions["ys"].append([point[1] for point in polygon])
        regions["color"].append(
            "#d32f2f" if item["kind"] == "gap" else "#8e24aa")
        regions["kind"].append(item["kind"])
        regions["label"].append(
            "Verified {} region · page {}".format(
                item["kind"], item["page_index"] + 1))
    for item in overlay["witnesses"]:
        if not diagnostic_filter_matches(item["kind"], finding_filter):
            continue
        if (not show_details and item["page_index"] in classified_pages and
                (item["page_index"], item["kind"]) in outlined):
            continue
        witnesses["evidence_id"].append(item.get("evidence_id", ""))
        witnesses["x"].append(item["uv"][0])
        witnesses["y"].append(item["uv"][1])
        witnesses["color"].append(
            "#d32f2f" if item["kind"] == "gap" else "#8e24aa")
        witnesses["marker"].append(
            "x" if item["kind"] == "gap" else "diamond")
        witnesses["kind"].append(item["kind"])
        owner_ids = [str(owner.get("cell_id", 0))
                     for owner in item.get("owners", ())]
        owner_text = (" · cells " + ", ".join(owner_ids)) if owner_ids else ""
        witnesses["label"].append(
            "Verified {} point · depth {}{} · page {}".format(
                item["kind"], item.get("target_depth", -1), owner_text,
                item["page_index"] + 1))
    for kind in ("unresolved", "unclassified", "pending"):
        for item in overlay[kind]:
            if not diagnostic_filter_matches("unresolved", finding_filter):
                continue
            boxes["evidence_id"].append(item.get("evidence_id", ""))
            lo, hi = item["uv_min"], item["uv_max"]
            boxes["left"].append(lo[0])
            boxes["right"].append(hi[0])
            boxes["bottom"].append(lo[1])
            boxes["top"].append(hi[1])
            boxes["color"].append(
                "#78909c" if kind == "pending" else "#f9a825")
            boxes["fill_alpha"].append(
                0.12 if kind == "unresolved" else 0.0)
            boxes["line_alpha"].append(0.8 if kind == "unresolved" else 0.7)
            boxes["line_dash"].append(
                "dashed" if kind == "pending" else
                "dotted" if kind == "unclassified" else "solid")
            boxes["kind"].append("unresolved")
            source = ""
            if item.get("scope") == "localized_numerical":
                source = " · cell {} · surface {} · occurrence {}".format(
                    item.get("source_cell_id", 0),
                    item.get("source_surface_id", 0),
                    item.get("source_occurrence_key", 0))
            boxes["label"].append(
                "{} page {}: {}{}".format(
                    "Unclassified" if kind == "unclassified" else
                    kind.capitalize(), item["page_index"] + 1,
                    item.get("reason", kind), source))
    return {"lines": lines, "regions": regions,
            "witnesses": witnesses, "boxes": boxes}


def _visible_diagnostic_component(component):
    """Hide sampled overlap witnesses with no confirmed area support."""
    return not (component.get("category") == "overlap" and
                component.get("status") == "boundary_only")


def _visible_critical_finding(finding):
    return not (finding.get("category") == "overlap" and
                finding.get("visualization_status") == "boundary_only")


DIAGNOSTIC_COLORS = {
    "gap": "#d32f2f",
    "overlap": "#8e24aa",
    "transition": "#fb8c00",
    "unresolved": "#a66a00",
    "provisional": "#1e88e5",
}

DIAGNOSTIC_MARKERS = {
    "gap": "x",
    "overlap": "diamond",
    "transition": "x",
    "unresolved": "circle",
}

LOST_PARTICLE_FILTERS = (
    "All cases", "Confirmed geometry defects", "Needs analyst review",
    "Not reproduced in loaded model")

_LOST_PARTICLE_TITLES = {
    "gap": "Uncovered space after a boundary",
    "overlap": "Multiple cells own the same space",
    "undefined_fill": "Undefined filled region",
    "missing_neighbor": "Missing cell across a boundary",
    "non_adjacent_transition": "NULL",
    "valid": "Transition is coherent",
    "surface_chain_corner": "Coincident surfaces at a corner",
    "reported_cell_contains_neither_side": "Reported cell does not match the crossing",
    "reported_surface_not_active_at_witness": "Reported surface is not the active boundary",
    "direction_enters_reported_cell": "Reported direction is reversed",
    "boundary_evidence_not_stable": "Boundary evidence is unstable",
    "outside_print_precision": "Printed point is not precise enough",
}


_LOST_PARTICLE_ACTIONS = {
    "gap": "Inspect the current cell boundary and the intended receiving cell; look for an uncovered sliver across the reported surface.",
    "overlap": "Compare the Boolean definitions of the cells claiming both sides of the surface and remove the shared volume.",
    "undefined_fill": "Inspect the fill boundary and verify that the destination universe covers this location.",
    "missing_neighbor": "Check whether a receiving cell is missing from this universe or excludes the reported surface incorrectly.",
    "non_adjacent_transition": "Compare the reported receiving cell with the cells that actually share this surface; check signs, transforms, and universe membership.",
    "reported_cell_contains_neither_side": "Verify that the OUTP and loaded model are the same revision, then inspect the reported cell expression near this surface.",
    "reported_surface_not_active_at_witness": "Check whether another surface or a transformed occurrence is the active boundary at the printed point.",
    "direction_enters_reported_cell": "Verify the particle direction, surface sense, and cell sign: the reconstructed crossing enters rather than leaves the reported cell.",
    "boundary_evidence_not_stable": "Repeat with higher MCNP print precision or inspect a local slice; the two-sided probe was not stable enough to classify.",
    "outside_print_precision": "Rerun MCNP with more coordinate precision or use the event log; the printed point cannot be placed on the reported surface reliably.",
    "valid": "The loss was not reproduced. Verify the exact deck revision and hierarchy occurrence, then obtain a higher-precision event log or replay the MCNP history if possible.",
    "surface_chain_corner": "The loss was not reproduced. Inspect coincident/corner tolerances and MCNP surface-selection order, preferably using a higher-precision event log.",
}


def _humanized(value, fallback="Unclassified") -> str:
    text = str(value or "").strip()
    return text.replace("_", " ").capitalize() if text else fallback


def diagnostic_display_label(value, fallback="Unclassified") -> str:
    """Return customer-facing terminology without changing diagnostic IDs."""
    text = str(value or "").strip()
    if text == "non_adjacent_transition":
        return "NULL"
    if "ray" in text.lower() and any(
            token in text.lower() for token in ("disagreement", "inconsisten")):
        return "Ray trace inconsistency"
    return _humanized(text, fallback)


def _lost_particle_priority(group) -> str:
    if group.get("geometry_error") is True:
        return "P1"
    if group.get("geometry_error") is False:
        return "P3"
    return "P2"


def _lost_particle_assessment(group) -> str:
    kind = group.get("diagnosis_kind")
    subtype = _humanized(group.get("diagnosis_subtype") or group.get("kind"))
    if group.get("geometry_error") is True:
        return "aleathor reproduced a {} at the reported crossing; treat this as an actionable geometry defect.".format(subtype.lower())
    if group.get("geometry_error") is False:
        return "aleathor finds a coherent {} in the loaded model from the printed OUTP state. The MCNP loss is not reproduced or explained by this check.".format(subtype.lower())
    if kind == "receipt_rounding_sensitive":
        return "A coherent crossing exists inside the rounding envelope, so the printed OUTP coordinates are not precise enough to confirm a defect."
    if kind == "reported_state_mismatch":
        return "The printed cell, surface, point, and direction do not describe a stable exit in the loaded model."
    if kind == "insufficient_print_precision":
        return "The printed coordinates cannot be projected onto the reported surface within their inferred precision."
    if kind == "model_mismatch":
        return "The reported cell or surface is absent from the loaded model; the run and model revisions may not match."
    return "The available OUTP evidence is insufficient to classify this occurrence as a geometry defect."


def _lost_particle_action(group) -> str:
    subtype = group.get("diagnosis_subtype") or group.get("kind")
    if subtype in _LOST_PARTICLE_ACTIONS:
        return _LOST_PARTICLE_ACTIONS[subtype]
    if group.get("diagnosis_kind") == "model_mismatch":
        return "Load the exact geometry revision used by MCNP and rerun the analysis."
    if group.get("geometry_error") is True:
        return "Inspect the reported cell, surface, and receiving cell together in the indicated universe."
    if group.get("geometry_error") is False:
        return "Treat this as an unresolved MCNP/model discrepancy: verify the exact deck and occurrence, then collect higher-precision tracking evidence."
    return "Inspect the representative occurrence and obtain a higher-precision event log if the local evidence remains ambiguous."


def _lost_particle_record(report, record_index):
    for record in (report or {}).get("records", ()):
        if int(record.get("record_index", -1)) == int(record_index):
            return record
    return None


def _surface_reference_text(reference) -> str:
    sense = int(reference.get("sense", 0))
    side = ("negative" if sense == -1 else
            "positive" if sense == 1 else "both/ambiguous")
    return "C{} (`{:+d}`, {} side)".format(
        reference.get("cell_id", "?"), sense, side)


def _surface_reference_list(references, limit=24) -> str:
    references = list(references)
    text = " · ".join(
        _surface_reference_text(reference) for reference in references[:limit])
    if len(references) > limit:
        text += " · … (+{} more)".format(len(references) - limit)
    return text


def _yes_no(value) -> str:
    return "yes" if value else "no"


def lost_particle_summary_text(report) -> str:
    """Return the compact, user-facing summary for an optional MCNP report."""
    if not report:
        return ""
    summary = report.get("summary", {})
    diagnoses = summary.get("diagnosis_kind_counts", {})
    transitions = summary.get("transition_kind_counts", {})
    review = sum(int(diagnoses.get(name, 0)) for name in (
        "receipt_rounding_sensitive", "reported_state_mismatch",
        "insufficient_print_precision", "inconclusive", "model_mismatch"))
    groups = list(report.get("groups", ()))
    confirmed_groups = sum(group.get("geometry_error") is True for group in groups)
    review_groups = sum(group.get("geometry_error") is None for group in groups)
    consistent_groups = sum(group.get("geometry_error") is False for group in groups)
    source = report.get("source", {})
    skipped = int(source.get("skipped_record_count", 0))
    source_note = ""
    if source.get("path"):
        source_note = "  \n**Source:** `{}`".format(source["path"])
    if skipped:
        source_note += " · **{} incomplete record(s) skipped**".format(skipped)
    return (
        "### Lost-particle triage\n\n"
        "**{confirmed_groups} actionable case(s)** · **{review_groups} case(s) "
        "need review** · {consistent_groups} case(s) not reproduced  \n"
        "{records} OUTP occurrence(s): {confirmed} support confirmed geometry "
        "defects, {review} remain uncertain, and {consistent} were not "
        "reproduced in the loaded model.  \n"
        "Defect evidence: **{non_adjacent} NULL** · **{gaps} gap** · "
        "**{overlaps} overlap**.{source_note}"
    ).format(
        records=int(summary.get("record_count", 0)),
        confirmed_groups=confirmed_groups,
        review_groups=review_groups,
        consistent_groups=consistent_groups,
        confirmed=int(summary.get("confirmed_geometry_error_count", 0)),
        consistent=int(diagnoses.get("consistent_transition", 0)),
        review=review,
        non_adjacent=int(transitions.get("non_adjacent_transition", 0)),
        gaps=int(transitions.get("gap", 0)),
        overlaps=int(transitions.get("overlap", 0)),
        source_note=source_note)


def _lost_particle_group_visible(group, finding_filter):
    kind = group.get("diagnosis_kind")
    if finding_filter in {"Confirmed errors", "Confirmed geometry defects"}:
        return group.get("geometry_error") is True
    if finding_filter in {"Consistent", "Explained / consistent",
                          "Not reproduced in loaded model"}:
        return group.get("geometry_error") is False
    if finding_filter in {"Needs review", "Needs analyst review"}:
        return group.get("geometry_error") is None or kind in {
            "receipt_rounding_sensitive", "reported_state_mismatch",
            "insufficient_print_precision", "inconclusive", "model_mismatch"}
    return True


def lost_particle_group_catalog(report, *, finding_filter="All cases",
                                search=""):
    """Return bounded table columns for grouped lost-particle findings."""
    data = {name: [] for name in (
        "group_index", "priority", "severity", "finding", "title", "count",
        "universe", "transition", "surface", "placement", "action")}
    query = str(search or "").strip().lower()
    groups = sorted(
        (report or {}).get("groups", ()),
        key=lambda item: (
            0 if item.get("geometry_error") is True else
            2 if item.get("geometry_error") is False else 1,
            -int(item.get("record_count", 0)),
            int(item.get("group_index", -1))))
    for group in groups:
        if not _lost_particle_group_visible(group, finding_filter):
            continue
        current = group.get("current_cell_id")
        after = group.get("after_cell_id", -1)
        surface = group.get("surface_id")
        universe = group.get("universe_id")
        subtype_id = str(group.get("diagnosis_subtype") or group.get("kind") or
                         "unclassified")
        subtype = diagnostic_display_label(subtype_id)
        searchable = " ".join(str(value).lower() for value in (
            subtype_id, subtype, universe, current, after, surface))
        if query and query not in searchable:
            continue
        geometry_error = group.get("geometry_error")
        severity = ("Confirmed" if geometry_error is True else
                    "Not reproduced" if geometry_error is False else "Review")
        occurrence = group.get("occurrence_status_counts", {})
        resolved = sum(int(value) for name, value in occurrence.items()
                       if str(name).startswith("resolved_"))
        ambiguous = int(occurrence.get("ambiguous_occurrence", 0))
        unavailable = int(occurrence.get("not_available", 0))
        placement_parts = []
        if resolved:
            placement_parts.append("{} resolved".format(resolved))
        if ambiguous:
            placement_parts.append("{} ambiguous".format(ambiguous))
        if unavailable:
            placement_parts.append("{} local-only".format(unavailable))
        data["group_index"].append(int(group.get("group_index", -1)))
        data["priority"].append(_lost_particle_priority(group))
        data["severity"].append(severity)
        data["finding"].append(subtype)
        data["title"].append(_LOST_PARTICLE_TITLES.get(
            group.get("diagnosis_subtype") or group.get("kind"),
            _humanized(subtype)))
        data["count"].append(int(group.get("record_count", 0)))
        data["universe"].append("—" if universe is None else str(universe))
        data["transition"].append(
            "{} → {}".format(current, after) if after not in (-1, None)
            else "{} → unresolved".format(current))
        data["surface"].append("—" if surface is None else str(surface))
        data["placement"].append(", ".join(placement_parts) or "local-only")
        data["action"].append(_lost_particle_action(group))
    return data


def _lost_particle_selection(report, group_index, record_index=None):
    group = next((item for item in (report or {}).get("groups", ())
                  if int(item.get("group_index", -1)) == int(group_index)), None)
    if group is None:
        return None, None
    record = (_lost_particle_record(report, record_index)
              if record_index is not None else
              lost_particle_selected_record(report, group_index))
    if (record is not None and
            int(record.get("record_index", -1)) not in {
                int(value) for value in group.get("record_indices", ())}):
        record = lost_particle_selected_record(report, group_index)
    return group, record


def _lost_particle_plain_finding(group, record) -> str:
    subtype = group.get("diagnosis_subtype") or group.get("kind")
    current = group.get("current_cell_id", "?")
    after = group.get("after_cell_id", -1)
    surface = group.get("surface_id", "?")
    transition = (record or {}).get("transition") or {}
    if subtype == "non_adjacent_transition":
        return (
            "Cell **C{}** ends at surface **S{}**. Immediately across that "
            "surface aleathor finds **C{}**, but C{} does not declare S{} as "
            "one of its boundaries.".format(
                current, surface, after, after, surface))
    if subtype in {"gap", "undefined_fill", "missing_neighbor"}:
        return (
            "Cell **C{}** ends at surface **S{}**, but no valid receiving cell "
            "owns the point immediately across it.".format(current, surface))
    if subtype == "overlap":
        owners = transition.get("owner_cell_ids", ())
        owner_text = ", ".join("C{}".format(value) for value in owners)
        return (
            "After leaving **C{}** through **S{}**, the point is owned by "
            "multiple cells{}.".format(
                current, surface,
                ": **{}**".format(owner_text) if owner_text else ""))
    if subtype in {"valid", "surface_chain_corner"}:
        return (
            "aleathor finds a coherent transition from **C{}** to **C{}** at "
            "**S{}**. The lost particle was not reproduced in this model.".format(
                current, after, surface))
    return _lost_particle_assessment(group)


def _lost_particle_plain_action(group) -> str:
    subtype = group.get("diagnosis_subtype") or group.get("kind")
    current = group.get("current_cell_id", "?")
    after = group.get("after_cell_id", -1)
    surface = group.get("surface_id", "?")
    if subtype == "non_adjacent_transition":
        return (
            "Inspect **C{}** and **S{}**. Check whether C{} is missing this "
            "surface or uses a different coincident surface.".format(
                after, surface, after))
    if subtype in {"gap", "undefined_fill", "missing_neighbor"}:
        return "Inspect the region immediately across **S{}** from **C{}**.".format(
            surface, current)
    if subtype == "overlap":
        return "Compare the region expressions of the cells listed as owners."
    return _lost_particle_action(group)


def lost_particle_group_detail(report, group_index, record_index=None) -> str:
    """Return the short, plain-language explanation for one selected group."""
    group, record = _lost_particle_selection(report, group_index, record_index)
    if group is None:
        return "Select a grouped finding to inspect its evidence."
    subtype = group.get("diagnosis_subtype") or group.get("kind")
    title = _LOST_PARTICLE_TITLES.get(
        subtype, _humanized(subtype))
    priority = _lost_particle_priority(group)
    priority_text = {
        "P1": "High priority", "P2": "Review needed",
        "P3": "Not reproduced",
    }[priority]
    count = int(group.get("record_count", 0))
    return "  \n".join([
        "#### {} · {}".format(priority_text, title),
        "**Seen in {} particle histor{}.**".format(
            count, "y" if count == 1 else "ies"),
        "**What happened:** {}".format(
            _lost_particle_plain_finding(group, record)),
        "**Inspect next:** {}".format(_lost_particle_plain_action(group)),
    ])


def lost_particle_group_technical_detail(
        report, group_index, record_index=None) -> str:
    """Describe the detailed evidence for one selected defect group."""
    group, record = _lost_particle_selection(report, group_index, record_index)
    if group is None:
        return "No technical evidence is available."
    subtype = diagnostic_display_label(
        group.get("diagnosis_subtype") or group.get("kind") or "unclassified")
    lines = [
        "##### {} evidence".format(subtype),
        "**Universe:** `{}` · **Transition:** `{} → {}` · **Surface:** `{}`".format(
            group.get("universe_id", "?"), group.get("current_cell_id", "?"),
            group.get("after_cell_id", "unresolved"), group.get("surface_id", "?")),
    ]
    histories = list(group.get("history_numbers", ()))
    if histories:
        shown = ", ".join(str(value) for value in histories[:12])
        if len(histories) > 12:
            shown += ", … (+{} more)".format(len(histories) - 12)
        lines.append("**Affected histories:** `{}`".format(shown))
    if record is not None:
        lines.append("##### Selected occurrence")
        lines.append("**Record:** `{}` · **History:** `{}`".format(
            record.get("record_index", "?"), record.get("history_number", "?")))
        point = record.get("point")
        if point is not None:
            lines.append("**Active-universe point:** `{}`".format(_vector_text(point)))
        if record.get("direction") is not None:
            lines.append("**Direction:** `{}`".format(
                _vector_text(record["direction"])))
        occurrence = record.get("occurrence_reconstruction") or {}
        status = occurrence.get("status", "not_available")
        lines.append("**Placement:** `{}`".format(str(status).replace("_", " ")))
        ancestors = occurrence.get("ancestor_cell_ids", ())
        if ancestors:
            lines.append("**Hierarchy:** `{}`".format(
                " → ".join(str(value) for value in ancestors)))
        ancestor_universes = occurrence.get("ancestor_universe_ids", ())
        if ancestor_universes:
            universe_path = list(ancestor_universes) + [
                group.get("universe_id", "?")]
            lines.append("**Universe path:** `{}`".format(
                " → ".join("U{}".format(value) for value in universe_path)))
        resolution_evidence = occurrence.get("resolution_evidence")
        if resolution_evidence:
            consistency = []
            if "point_matches" in occurrence:
                consistency.append("point {}".format(
                    "matches" if occurrence["point_matches"] else "mismatch"))
            if "direction_matches" in occurrence:
                consistency.append("direction {}".format(
                    "matches" if occurrence["direction_matches"] else "mismatch"))
            lines.append("**Placement evidence:** `{}`{}".format(
                str(resolution_evidence).replace("_", " "),
                " · {}".format(" · ".join(consistency))
                if consistency else ""))
        event = record.get("event_log") or {}
        if event.get("world_point") is not None and str(status).startswith("resolved_"):
            lines.append("**World witness:** `{}`".format(
                _vector_text(event["world_point"])))
        elif status == "ambiguous_occurrence":
            lines.append(
                "Global focus is unavailable because multiple hierarchy placements match.")
        elif not event:
            lines.append(
                "Local-universe evidence is available; this record has no global event log.")
        transition = record.get("transition") or {}
        projection = record.get("surface_projection") or {}
        candidates = record.get("candidate_comparison") or {}
        evidence = []
        if transition.get("evidence_level"):
            evidence.append("transition evidence `{}`".format(
                _humanized(transition["evidence_level"]).lower()))
        if projection:
            projection_text = _humanized(projection.get("status")).lower()
            if projection.get("correction") is not None and projection.get("tolerance") is not None:
                projection_text += " (correction {:.4g}, tolerance {:.4g})".format(
                    float(projection["correction"]), float(projection["tolerance"]))
            evidence.append("surface projection `{}`".format(projection_text))
        if candidates.get("relationship"):
            evidence.append("MCNP/model candidates `{}`".format(
                _humanized(candidates["relationship"]).lower()))
        if evidence:
            lines.append("##### Evidence quality")
            lines.append(" · ".join(evidence))
        if transition:
            lines.append("##### Two-sided boundary check")
            before_point = transition.get("before_point")
            after_point = transition.get("after_point")
            if before_point is not None and after_point is not None:
                lines.append("**Probe:** `{}` → `{}` (distance `{:.4g}`)".format(
                    _vector_text(before_point), _vector_text(after_point),
                    float(transition.get("probe_distance", 0.0))))
            current_sense = int(transition.get("current_sense", 0))
            sense_text = ("negative" if current_sense == -1 else
                          "positive" if current_sense == 1 else
                          "both/ambiguous")
            lines.append(
                "**Reported cell C{}:** before `{}` · after `{}` · "
                "surface sense `{:+d}` ({})".format(
                    group.get("current_cell_id", "?"),
                    _yes_no(transition.get("current_before_contains")),
                    _yes_no(transition.get("current_after_contains")),
                    current_sense, sense_text))
            owners = transition.get("owner_cell_ids", ())
            after_coverage = _humanized(
                transition.get("after_coverage_kind"), "Unresolved").lower()
            if (transition.get("used_coverage_fallback") or
                    after_coverage != "unresolved"):
                lines.append("**After crossing:** `{}`; owner(s): `{}`".format(
                    after_coverage,
                    ", ".join("C{}".format(value) for value in owners) or "none"))
            else:
                lines.append(
                    "**After crossing:** full coverage was not needed; "
                    "exact-surface adjacency supplied the receiver.")
            model_candidates = transition.get("candidate_cell_ids", ())
            if model_candidates:
                lines.append("**Model receiving candidates:** `{}`".format(
                    ", ".join("C{}".format(value)
                              for value in model_candidates)))

        surface_context = record.get("surface_context") or {}
        if surface_context:
            lines.append("##### Cells sharing the reported surface")
            same_universe = surface_context.get("same_universe_references", ())
            if same_universe:
                lines.append("**In active universe U{}:** {}".format(
                    surface_context.get("active_universe_id", "?"),
                    _surface_reference_list(same_universe)))
            else:
                lines.append(
                    "**In the active universe:** no cell references this surface.")
            other_universe = surface_context.get("other_universe_references", ())
            if other_universe:
                by_universe = {}
                for reference in other_universe:
                    by_universe.setdefault(
                        reference.get("universe_id", "?"), []).append(reference)
                lines.append(
                    "**Other universes (not direct local neighbours):** {}".format(
                        " · ".join(
                            "U{}: {}".format(
                                universe, _surface_reference_list(values))
                            for universe, values in sorted(
                                by_universe.items(),
                                key=lambda item: str(item[0])))))
        if candidates:
            mcnp_only = candidates.get("mcnp_only_cell_ids", ())
            model_only = candidates.get("model_only_cell_ids", ())
            shared = candidates.get("shared_cell_ids", ())
            comparison = []
            if shared:
                comparison.append("shared: {}".format(", ".join(map(str, shared))))
            if mcnp_only:
                comparison.append("MCNP only: {}".format(", ".join(map(str, mcnp_only))))
            if model_only:
                comparison.append("model only: {}".format(", ".join(map(str, model_only))))
            if comparison:
                lines.append("**Receiving-cell candidates:** {}".format(
                    " · ".join(comparison)))
    return "  \n".join(lines)


def lost_particle_selected_record(report, group_index):
    """Return a focusable representative when available, otherwise the first."""
    group = next((item for item in (report or {}).get("groups", ())
                  if int(item.get("group_index", -1)) == int(group_index)), None)
    if group is None:
        return None
    fallback = _lost_particle_record(
        report, group.get("representative_record_index", -1))
    for record_index in group.get("record_indices", ()):
        record = _lost_particle_record(report, record_index)
        occurrence = (record or {}).get("occurrence_reconstruction") or {}
        event = (record or {}).get("event_log") or {}
        if (str(occurrence.get("status", "")).startswith("resolved_") and
                event.get("world_point") is not None):
            return record
    return fallback


def color_legend_view(result, search: str = "", page: int = 0,
                      page_size: int = LEGEND_PAGE_SIZE):
    """Return bounded, browser-ready legend data for one rendered image.

    Search is deliberately exact-ID lookup. It operates solely on the sampled
    render legend, so inspecting a large cell-coloured slice cannot trigger a
    model query or another render.
    """
    color_by = normalize_color_by(getattr(result, "color_by", "material"))
    if is_continuous_color_by(color_by):
        return {
            "kind": "continuous", "title": _color_title(color_by),
            "html": _continuous_legend_html(result.legend, color_by),
            "total": 0, "page": 0, "pages": 0,
        }
    entries = list(result.legend)
    query = search.strip()
    if query:
        try:
            value = int(query)
        except ValueError:
            entries = []
        else:
            entries = [entry for entry in entries if int(entry.value) == value]
    total = len(entries)
    page_size = max(1, int(page_size))
    pages = max(1, (total + page_size - 1) // page_size)
    page = min(max(0, int(page)), pages - 1)
    shown = entries[page * page_size:(page + 1) * page_size]
    return {
        "kind": "categorical", "title": "{} colors".format(color_by.title()),
        "html": _categorical_legend_html(shown, color_by, query),
        "total": total, "page": page, "pages": pages,
    }


def _categorical_legend_html(entries, color_by: str, query: str) -> str:
    if not entries:
        message = "No matching ID is visible in this slice." if query else "No categories are visible in this slice."
        return '<div class="aleathor-panel-legend-empty">{}</div>'.format(escape(message))
    rows = []
    for entry in entries:
        red, green, blue, alpha = (int(value) for value in entry.color)
        label = _category_label(color_by, int(entry.value))
        rows.append(
            '<div class="aleathor-panel-legend-entry">'
            '<span class="aleathor-panel-legend-swatch" style="background:rgba({},{},{},{:.6g})"></span>'
            '<span>{}</span></div>'.format(red, green, blue, alpha / 255.0, escape(label)))
    return '<div class="aleathor-panel-legend-list">{}</div>'.format("".join(rows))


def _continuous_legend_html(entries, color_by: str) -> str:
    if not entries:
        return '<div class="aleathor-panel-legend-empty">No finite values in this slice.</div>'
    colors = ", ".join("rgb({},{},{})".format(*stop) for stop in CONTINUOUS_COLOR_STOPS)
    title = _color_title(color_by)
    if len(entries) == 1:
        red, green, blue, _alpha = (int(value) for value in entries[0].color)
        value = escape(_continuous_tick_label(entries[0].value))
        return (
            '<div class="aleathor-panel-colorbar aleathor-panel-colorbar-constant" '
            'role="img" aria-label="{} constant value {}">'
            '<div class="aleathor-panel-colorbar-track" '
            'style="background:rgb({},{},{})"></div>'
            '<div class="aleathor-panel-colorbar-constant-value">'
            '<span>{}</span><small>Constant across visible cells</small>'
            '</div></div>'
        ).format(escape(title), value, red, green, blue, value)

    minimum = float(entries[0].value)
    maximum = float(entries[-1].value)
    tick_values = np.linspace(minimum, maximum, 5)
    ticks = "".join('<span></span>' for _value in tick_values)
    labels = "".join(
        '<span>{}</span>'.format(escape(_continuous_tick_label(value)))
        for value in tick_values)
    return (
        '<div class="aleathor-panel-colorbar" role="img" '
        'aria-label="{} color scale from {} to {}">'
        '<div class="aleathor-panel-colorbar-track" '
        'style="background:linear-gradient(to right,{})"></div>'
        '<div class="aleathor-panel-colorbar-ticks" aria-hidden="true">{}</div>'
        '<div class="aleathor-panel-colorbar-labels">{}</div></div>'
    ).format(escape(title), escape(_continuous_tick_label(minimum)),
             escape(_continuous_tick_label(maximum)), colors, ticks, labels)


def _continuous_tick_label(value) -> str:
    """Format a compact color-scale tick without hiding small magnitudes."""
    value = float(value)
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 10_000 or magnitude < 0.001:
        return "{:.3e}".format(value)
    return "{:.4g}".format(value)


def _color_title(color_by: str) -> str:
    return {
        "importance:neutron": "IMP_N",
        "importance:photon": "IMP_P",
        "importance:electron": "IMP_E",
    }.get(color_by, color_by.title())


def _category_label(color_by: str, value: int) -> str:
    if value < 0:
        return "Void"
    prefix = {"material": "M", "cell": "C", "universe": "U"}[color_by]
    return "{}{}".format(prefix, value)


def image_data(result):
    x0, x1, y0, y1 = result.extent
    array = np.array(result.image_rgba, dtype=np.uint8, copy=True, order="C")
    return _rgba_image_data(array, (x0, x1, y0, y1))


def _rgba_image_data(array, extent):
    x0, x1, y0, y1 = extent
    image = array.view(dtype=np.uint32).reshape(array.shape[:2])
    return {"image": [image], "x": [x0], "y": [y0], "dw": [x1 - x0], "dh": [y1 - y0]}


def selected_cell_overlay_data(result, grid, finding):
    """Highlight the source cell and all retained after-side owners."""
    if result is None or grid is None or finding is None:
        return {"image": [], "x": [], "y": [], "dw": [], "dh": []}
    array = np.zeros_like(result.image_rgba, dtype=np.uint8)
    cell_ids = np.asarray(grid.get("cell_ids", ()))
    if cell_ids.size != array.shape[0] * array.shape[1]:
        return {"image": [], "x": [], "y": [], "dw": [], "dh": []}
    cell_ids = cell_ids.reshape(array.shape[:2])
    current = finding.get("current_cell_id")
    after = finding.get("after_cell_id")
    if current not in (None, -1):
        array[cell_ids == int(current)] = (66, 165, 245, 82)
    owners = tuple(finding.get("owner_cell_ids", ()) or ())
    after_cells = owners or (() if after in (None, -1) else (after,))
    for identifier in after_cells:
        if identifier != current:
            array[cell_ids == int(identifier)] = (239, 83, 80, 92)
    return _rgba_image_data(array, result.extent)


def contour_data(result):
    segments = result.contour_segments
    if hasattr(segments, "as_column_data"):
        return segments.as_column_data()
    segments = segments or []
    return {
        "x0": [start[0] for start, _end in segments],
        "y0": [start[1] for start, _end in segments],
        "x1": [end[0] for _start, end in segments],
        "y1": [end[1] for _start, end in segments],
    }


def validation_data(result):
    rectangles = result.validation_intervals or []
    return {
        "left": [item[0] for item in rectangles], "right": [item[1] for item in rectangles],
        "bottom": [item[2] for item in rectangles], "top": [item[3] for item in rectangles],
    }


def diagnostic_data(report, grid, *, tile_size=(16, 16),
                    deep_report=None, deep_grid=None, finding_filter="All"):
    data = _diagnostic_data_single(
        report, grid, tile_size=tile_size, scope="viewport",
        finding_filter=finding_filter)
    if deep_report is None or deep_grid is None:
        return data
    deep = _diagnostic_data_single(
        deep_report, deep_grid, tile_size=tile_size, scope="deep",
        finding_filter=finding_filter)
    for key in data["markers"]:
        data["markers"][key].extend(deep["markers"][key])
    for key in data["provisional"]:
        data["provisional"][key].extend(deep["provisional"][key])
    return data


def sampled_boundary_data(report, grid, *, deep_report=None,
                          deep_grid=None, finding_filter="All",
                          maximum_component_edges=4096,
                          maximum_lines=20000):
    """Trace bounded pixel-edge outlines from retained diagnostic grids.

    The outline is an honest boundary of the sampled component, not an
    inferred CSG curve. Components whose pixel-edge outline exceeds the
    configured bound are left as witness markers instead of being replaced by
    a misleading bounding rectangle.
    """
    data = _diagnostic_boundary_data_single(
        report, grid, scope="viewport", finding_filter=finding_filter,
        maximum_component_edges=maximum_component_edges,
        maximum_lines=maximum_lines)
    remaining = max(0, int(maximum_lines) - len(data["xs"]))
    if deep_report is not None and deep_grid is not None and remaining:
        deep = _diagnostic_boundary_data_single(
            deep_report, deep_grid, scope="deep",
            finding_filter=finding_filter,
            maximum_component_edges=maximum_component_edges,
            maximum_lines=remaining)
        for key in data:
            data[key].extend(deep[key])
    return data


def analytic_boundary_data(transition_report, *, finding_filter="All",
                           maximum_lines=20000):
    """Return retained analytic pieces independently of sampled outlines."""
    return _critical_boundary_data(
        transition_report, finding_filter=finding_filter,
        maximum_lines=maximum_lines)


def diagnostic_boundary_data(report, grid, *, deep_report=None,
                             deep_grid=None, transition_report=None,
                             finding_filter="All",
                             maximum_component_edges=4096,
                             maximum_lines=20000):
    """Return both boundary types for compatibility with existing callers."""
    data = sampled_boundary_data(
        report, grid, deep_report=deep_report, deep_grid=deep_grid,
        finding_filter=finding_filter,
        maximum_component_edges=maximum_component_edges,
        maximum_lines=maximum_lines)
    remaining = max(0, int(maximum_lines) - len(data["xs"]))
    if transition_report is not None and remaining:
        critical = analytic_boundary_data(
            transition_report, finding_filter=finding_filter,
            maximum_lines=remaining)
        for key in data:
            data[key].extend(critical[key])
    return data


def _diagnostic_boundary_data_single(report, grid, *, scope,
                                     finding_filter,
                                     maximum_component_edges,
                                     maximum_lines):
    columns = ("xs", "ys", "color", "alpha", "width", "label", "kind",
               "component_index", "finding_index", "finding_indices",
               "sample_indices", "scope", "complete")
    empty = {name: [] for name in columns}
    components = (report or {}).get("components", ())
    required = {"cell_ids", "coverage", "errors", "secondary_cell_ids"}
    if grid is None or not components or not required.issubset(grid):
        return empty
    try:
        u0, u1, v0, v1, nu, nv = _grid_coordinates(grid)
        primary = np.asarray(grid["cell_ids"]).reshape((nv, nu))
        coverage = np.asarray(grid["coverage"]).reshape((nv, nu))
        errors = np.asarray(grid["errors"]).reshape((nv, nu))
        secondary = np.asarray(grid["secondary_cell_ids"]).reshape((nv, nu))
        provisional = np.asarray(grid.get(
            "provisional_mask", np.zeros(nu * nv, dtype=np.uint8))).reshape(
                (nv, nu))
    except (KeyError, TypeError, ValueError):
        return empty

    retained = {}
    for index, component in enumerate(components):
        if not _visible_diagnostic_component(component):
            continue
        point = component.get("representative", {}).get("pixel")
        if point is None or len(point) != 2:
            continue
        evidence = str(component.get("evidence_level", "inconclusive"))
        kind = diagnostic_finding_kind({
            "category": component.get("category"),
            "evidence_level": evidence,
            "complete": evidence.startswith("confirmed"),
        })
        if diagnostic_filter_matches(kind, finding_filter):
            retained[(int(point[1]), int(point[0]))] = (index, component, kind)

    def signature(py, px):
        if provisional[py, px]:
            return None
        error = int(errors[py, px])
        if error == 1 or int(coverage[py, px]) == 2:
            return ("overlap", None, int(primary[py, px]),
                    int(secondary[py, px]))
        if error == 3:
            return ("gap", "undefined_fill", int(primary[py, px]), -1)
        if error == 2 or int(coverage[py, px]) == 0:
            return ("gap", "unowned", int(primary[py, px]), -1)
        return None

    evidence_mask = ((errors != 0) | (coverage != 1)) & (provisional == 0)
    visited = np.zeros((nv, nu), dtype=bool)
    du, dv = (u1 - u0) / nu, (v1 - v0) / nv
    maximum_component_edges = max(4, int(maximum_component_edges))
    maximum_lines = max(1, int(maximum_lines))

    for py_value, px_value in np.argwhere(evidence_mask):
        py, px = int(py_value), int(px_value)
        if visited[py, px]:
            continue
        component_signature = signature(py, px)
        if component_signature is None:
            visited[py, px] = True
            continue
        metadata = retained.get((py, px))
        stack = [(py, px)]
        visited[py, px] = True
        horizontal, vertical = [], []
        exceeded = False
        while stack:
            cy, cx = stack.pop()
            for dy, dx, edge in (
                    (0, -1, ("v", cx, cy, cy + 1)),
                    (0, 1, ("v", cx + 1, cy, cy + 1)),
                    (-1, 0, ("h", cy, cx, cx + 1)),
                    (1, 0, ("h", cy + 1, cx, cx + 1))):
                ny, nx = cy + dy, cx + dx
                same = (0 <= nx < nu and 0 <= ny < nv and
                        signature(ny, nx) == component_signature)
                if same:
                    if not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
                    continue
                if len(horizontal) + len(vertical) >= maximum_component_edges:
                    exceeded = True
                    continue
                (horizontal if edge[0] == "h" else vertical).append(edge[1:])
        if metadata is None or exceeded:
            continue
        index, component, kind = metadata
        runs = _merge_pixel_edges(horizontal, vertical)
        if len(empty["xs"]) + len(runs) > maximum_lines:
            break
        confirmed = kind != "unresolved"
        color = ERROR_BOUNDARY_COLOR if confirmed else "#f9a825"
        label = "{} sampled {} boundary ({})".format(
            "Confirmed" if confirmed else "Unresolved",
            component.get("category", "diagnostic"), scope)
        for orientation, fixed, start, end in runs:
            if orientation == "h":
                xs = [u0 + start * du, u0 + end * du]
                ys = [v0 + fixed * dv, v0 + fixed * dv]
            else:
                xs = [u0 + fixed * du, u0 + fixed * du]
                ys = [v0 + start * dv, v0 + end * dv]
            empty["xs"].append(xs); empty["ys"].append(ys)
            empty["color"].append(color); empty["alpha"].append(0.95)
            empty["width"].append(2.5 if confirmed else 2.0)
            empty["label"].append(label)
            empty["kind"].append(kind)
            empty["component_index"].append(index)
            empty["finding_index"].append(-1)
            empty["finding_indices"].append(())
            empty["sample_indices"].append(())
            empty["scope"].append(scope); empty["complete"].append(confirmed)
    return empty


def _critical_boundary_data(report, *, finding_filter, maximum_lines):
    """Shape contextual curves near witnesses, without claiming defect extent."""
    columns = ("xs", "ys", "color", "alpha", "width", "label", "kind",
               "component_index", "finding_index", "finding_indices",
               "sample_indices", "scope", "complete")
    data = {name: [] for name in columns}
    findings = list((report or {}).get("critical_findings", ()))
    for indices in critical_finding_groups(findings).values():
        indices = [item for item in indices
                   if _visible_critical_finding(findings[item])]
        if not indices:
            continue
        index = indices[0]
        finding = findings[index]
        kind = diagnostic_finding_kind(finding)
        if not diagnostic_filter_matches(kind, finding_filter):
            continue
        confirmed = kind != "unresolved"
        color = ERROR_BOUNDARY_COLOR if confirmed else "#f9a825"
        retained = {}
        for sample_index in indices:
            sample = findings[sample_index]
            for piece in sample.get("boundary_pieces", ()):
                points = piece.get("uv_points", ())
                if len(points) < 2:
                    continue
                placement = tuple(
                    repr(piece.get(name, sample.get(name))) for name in (
                        "source_occurrence_key", "source_universe_occurrence_key",
                        "occurrence_key", "universe_occurrence_key",
                        "placement_path", "transform"))
                key = (
                    repr(piece.get("surface_id", sample.get(
                        "source_surface_id"))), placement,
                    tuple((float(point[0]), float(point[1])) for point in points))
                if key in retained:
                    retained[key][1].append(sample_index)
                else:
                    retained[key] = [piece, [sample_index], sample]
        for piece, sample_indices, sample in retained.values():
            points = piece.get("uv_points", ())
            if len(data["xs"]) >= max(1, int(maximum_lines)):
                return data
            data["xs"].append([float(point[0]) for point in points])
            data["ys"].append([float(point[1]) for point in points])
            data["color"].append(color); data["alpha"].append(0.95)
            data["width"].append(2.5 if confirmed else 2.0)
            data["label"].append(
                "{} {} boundary context (extent unchecked) · U{} · C{} → C{} · S{}".format(
                    "Confirmed" if confirmed else "Unresolved",
                    diagnostic_display_label(sample.get(
                        "subtype", sample.get("category", "transition"))),
                    sample.get("universe_id", "?"),
                    sample.get("current_cell_id", "?"),
                    sample.get("after_cell_id", "?"),
                    piece.get("surface_id", sample.get(
                        "source_surface_id", "?"))))
            data["kind"].append(kind)
            data["component_index"].append(-1)
            data["finding_index"].append(index)
            data["finding_indices"].append(tuple(indices))
            data["sample_indices"].append(tuple(sample_indices))
            data["scope"].append("critical")
            data["complete"].append(confirmed)
    return data


def filter_diagnostic_boundary_data(data, finding_filter):
    """Filter cached boundary columns without retracing the retained grid."""
    kinds = data.get("kind", ())
    indices = [index for index, kind in enumerate(kinds)
               if diagnostic_filter_matches(kind, finding_filter)]
    return {name: [values[index] for index in indices]
            for name, values in data.items()}


def _merge_pixel_edges(horizontal, vertical):
    """Merge adjacent collinear unit edges into stable line runs."""
    runs = []
    for orientation, edges in (("h", horizontal), ("v", vertical)):
        by_fixed = {}
        for fixed, start, end in edges:
            by_fixed.setdefault(int(fixed), []).append((int(start), int(end)))
        for fixed in sorted(by_fixed):
            ordered = sorted(by_fixed[fixed])
            start, end = ordered[0]
            for next_start, next_end in ordered[1:]:
                if next_start <= end:
                    end = max(end, next_end)
                else:
                    runs.append((orientation, fixed, start, end))
                    start, end = next_start, next_end
            runs.append((orientation, fixed, start, end))
    return runs


def selected_component_outline_data(report, grid, index):
    """Shape one retained coverage component extent without scanning its grid."""
    empty = {"left": [], "right": [], "bottom": [], "top": [],
             "color": [], "label": []}
    components = (report or {}).get("components", ())
    if grid is None or index < 0 or index >= len(components):
        return empty
    component = components[index]
    if not _visible_diagnostic_component(component):
        return empty
    bounds = component.get("pixel_bounds")
    if bounds is None or len(bounds) != 4:
        return empty
    try:
        min_x, max_x, min_y, max_y = (int(value) for value in bounds)
        u0, u1, v0, v1, nu, nv = _grid_coordinates(grid)
    except (KeyError, TypeError, ValueError):
        return empty
    min_x, max_x = max(0, min_x), min(nu - 1, max_x)
    min_y, max_y = max(0, min_y), min(nv - 1, max_y)
    if min_x > max_x or min_y > max_y:
        return empty
    evidence = str(component.get("evidence_level", "inconclusive"))
    kind = diagnostic_finding_kind({
        "category": component.get("category"),
        "evidence_level": evidence,
        "complete": evidence.startswith("confirmed"),
    })
    return {
        "left": [u0 + min_x * (u1 - u0) / nu],
        "right": [u0 + (max_x + 1) * (u1 - u0) / nu],
        "bottom": [v0 + min_y * (v1 - v0) / nv],
        "top": [v0 + (max_y + 1) * (v1 - v0) / nv],
        "color": [DIAGNOSTIC_COLORS[kind]],
        "label": ["Selected {} component extent · {} retained pixel{}".format(
            component.get("category", "diagnostic"),
            int(component.get("pixel_count", 0)),
            "s" if int(component.get("pixel_count", 0)) != 1 else "")],
    }


def critical_finding_data(report, *, finding_filter="All"):
    """Return one selectable marker per exact critical-finding identity."""
    data = {"x": [], "y": [], "color": [], "marker": [], "label": [],
            "finding_index": [], "support_count": []}
    if report is None:
        return data
    findings = report.get("critical_findings", ())
    groups = critical_finding_groups(findings)
    for indices in groups.values():
        indices = [item for item in indices
                   if _visible_critical_finding(findings[item])]
        if not indices:
            continue
        index = indices[0]
        finding = findings[index]
        uv = finding.get("uv")
        if uv is None or len(uv) != 2:
            continue
        kind = diagnostic_finding_kind(finding)
        if not diagnostic_filter_matches(kind, finding_filter):
            continue
        category = diagnostic_display_label(finding.get("category", "inconclusive"))
        subtype = diagnostic_display_label(
            finding.get("subtype", finding.get("kind", "finding")))
        data["x"].append(float(uv[0]))
        data["y"].append(float(uv[1]))
        data["color"].append(DIAGNOSTIC_COLORS[kind])
        data["marker"].append(DIAGNOSTIC_MARKERS[kind])
        count = len(indices)
        data["label"].append("{} · {} · U{} · C{} → C{} · S{}{}".format(
            category, subtype, finding.get("universe_id", "?"),
            finding.get("current_cell_id", "?"),
            finding.get("after_cell_id", "?"),
            finding.get("source_surface_id",
                        finding.get("primary_surface_id", "?")),
            " · {} exact witnesses".format(count) if count > 1 else ""))
        data["finding_index"].append(index)
        data["support_count"].append(count)
    return data


def arrangement_completion_data(report, *, maximum=5000):
    """Shape the compact full-view completion receipt into page overlays."""
    data = {"left": [], "right": [], "bottom": [], "top": [],
            "color": [], "alpha": [], "dash": [], "label": [],
            "status": [], "map_truncated": []}
    if not report or report.get("verification_scope") != "full_view":
        return data

    styles = {
        "verified": ("#43a047", 0.035, "solid"),
        "incomplete": ("#e53935", 0.10, "dashed"),
        "subdivided": ("#f9a825", 0.035, "dotted"),
        "queued": ("#1e88e5", 0.025, "dashed"),
    }
    records = []

    def retain(bounds, status, label):
        try:
            lo = tuple(map(float, bounds[0]))
            hi = tuple(map(float, bounds[1]))
        except (TypeError, ValueError):
            return
        if (len(lo) != 2 or len(hi) != 2 or
                not all(map(np.isfinite, lo + hi)) or
                lo[0] >= hi[0] or lo[1] >= hi[1]):
            return
        records.append((status, lo, hi, label))

    verified = []
    for index, tile in enumerate(report.get("critical_tiles", ())):
        bounds = (tile.get("uv_min", ()), tile.get("uv_max", ()))
        depth = int(tile.get("subdivision_depth", 0))
        if tile.get("subdivided", False):
            retain(bounds, "subdivided",
                   "Arrangement page {} subdivided at depth {}".format(
                       index, depth))
        elif tile.get("complete", False):
            verified.append((bounds, "verified",
                             "Arrangement page {} verified at depth {}".format(
                                 index, depth)))
        else:
            retain(bounds, "incomplete",
                   "Arrangement page {} incomplete: {}".format(
                       index, tile.get("native_stop_reason", "unknown")))

    for tile in report.get("arrangement_pending_tiles", ()):
        retain((tile.get("uv_min", ()), tile.get("uv_max", ())), "queued",
               "Queued arrangement subdivision at depth {}".format(
                   tile.get("subdivision_depth", "?")))

    plan = report.get("verification_plan") or {}
    try:
        bounds = tuple(map(float, plan["bounds"]))
        u_count, v_count = map(int, plan["grid_shape"])
        next_base = int(report.get("arrangement_next_base_tile_offset", 0))
    except (KeyError, TypeError, ValueError):
        bounds = ()
    if (len(bounds) == 4 and u_count > 0 and v_count > 0 and
            0 <= next_base < u_count * v_count):
        u_min, u_max, v_min, v_max = bounds
        u_step = (u_max - u_min) / u_count
        v_step = (v_max - v_min) / v_count
        if plan.get("ordering") == "center_out_rows_then_columns":
            _retain_center_out_base_queue(
                retain, next_base=next_base, u_count=u_count,
                v_count=v_count, u_min=u_min, u_max=u_max,
                v_min=v_min, v_max=v_max,
                u_step=u_step, v_step=v_step)
        else:
            row, column = divmod(next_base, u_count)
            if column == 0:
                retain(((u_min, v_min + row * v_step), (u_max, v_max)),
                       "queued", "Queued implicit base-grid pages")
            else:
                retain(((u_min + column * u_step, v_min + row * v_step),
                        (u_max, v_min + (row + 1) * v_step)),
                       "queued", "Queued implicit base-grid pages")
                if row + 1 < v_count:
                    retain(((u_min, v_min + (row + 1) * v_step),
                            (u_max, v_max)),
                           "queued", "Queued implicit base-grid pages")

    for bounds, status, label in verified:
        retain(bounds, status, label)
    maximum = max(1, int(maximum))
    truncated = len(records) > maximum
    records = records[:maximum]
    for status, lo, hi, label in records:
        color, alpha, dash = styles[status]
        data["left"].append(lo[0]); data["right"].append(hi[0])
        data["bottom"].append(lo[1]); data["top"].append(hi[1])
        data["color"].append(color); data["alpha"].append(alpha)
        data["dash"].append(dash); data["status"].append(status)
        data["label"].append(label)
        data["map_truncated"].append(truncated)
    return data


def _center_out_index(rank, count):
    centre = (count - 1) // 2
    if rank == 0:
        return centre
    distance = (rank + 1) // 2
    return centre + distance if rank % 2 else centre - distance


def _retain_center_out_base_queue(retain, *, next_base, u_count, v_count,
                                  u_min, u_max, v_min, v_max,
                                  u_step, v_step):
    """Represent a centre-out implicit suffix with at most four rectangles."""
    full_rows, partial_columns = divmod(next_base, u_count)
    completed_rows = [
        _center_out_index(rank, v_count) for rank in range(full_rows)]
    partial_row = (_center_out_index(full_rows, v_count)
                   if partial_columns and full_rows < v_count else None)
    active_rows = completed_rows + (
        [partial_row] if partial_row is not None else [])
    label = "Queued implicit centre-out base-grid pages"
    if not active_rows:
        retain(((u_min, v_min), (u_max, v_max)), "queued", label)
        return

    low_row, high_row = min(active_rows), max(active_rows)
    if low_row > 0:
        retain(((u_min, v_min),
                (u_max, v_min + low_row * v_step)), "queued", label)
    if high_row + 1 < v_count:
        retain(((u_min, v_min + (high_row + 1) * v_step),
                (u_max, v_max)), "queued", label)

    if partial_row is None:
        return
    completed_columns = [
        _center_out_index(rank, u_count)
        for rank in range(partial_columns)]
    low_column, high_column = min(completed_columns), max(completed_columns)
    row_bottom = v_min + partial_row * v_step
    row_top = v_min + (partial_row + 1) * v_step
    if low_column > 0:
        retain(((u_min, row_bottom),
                (u_min + low_column * u_step, row_top)), "queued", label)
    if high_column + 1 < u_count:
        retain(((u_min + (high_column + 1) * u_step, row_bottom),
                (u_max, row_top)), "queued", label)


def critical_finding_groups(findings):
    """Group repeated witnesses without using their floating-point position."""
    groups = {}
    for index, finding in enumerate(findings):
        groups.setdefault(critical_finding_identity(finding), []).append(index)
    return groups


def diagnostic_finding_kind(finding):
    """Map native evidence onto the viewer's four user-facing classes."""
    category = str(finding.get("category", "inconclusive")).lower()
    subtype = str(finding.get("subtype", finding.get("kind", ""))).lower()
    evidence = str(finding.get("evidence_level", "")).lower()
    complete = finding.get("complete", True)
    if (not complete or category in {"inconclusive", "unresolved"} or
            "inconclusive" in evidence or "unresolved" in subtype):
        return "unresolved"
    if category == "gap" or "gap" in subtype:
        return "gap"
    if category == "overlap" or "overlap" in subtype:
        return "overlap"
    return "transition"


def diagnostic_filter_matches(kind, finding_filter):
    requested = str(finding_filter or "All").lower()
    return requested == "all" or requested.rstrip("s") == kind.rstrip("s")


def critical_finding_identity(finding):
    """Return the shared owner-aware identity for one evidence group."""
    return critical_evidence_identity(finding)


def selected_critical_evidence_data(report, index, plane, *, display_span):
    """Shape retained witness/probe evidence without querying the geometry."""
    empty = {
        "witness": {"x": [], "y": [], "label": [], "text": []},
        "probe": {"x0": [], "y0": [], "x1": [], "y1": [], "label": []},
        "probe_points": {"x": [], "y": [], "color": [], "label": [],
                         "text": []},
        "direction": {"x0": [], "y0": [], "x1": [], "y1": [], "label": []},
        "tile": {"left": [], "right": [], "bottom": [], "top": [], "label": []},
        "boundary": {"xs": [], "ys": [], "color": [], "dash": [],
                     "width": [], "label": []},
    }
    findings = (report or {}).get("critical_findings", ())
    if index < 0 or index >= len(findings):
        return empty
    finding = findings[index]
    finding_kind = diagnostic_finding_kind(finding)
    boundary_color = (
        "#f9a825" if finding_kind == "unresolved" else
        ERROR_BOUNDARY_COLOR)
    uv = finding.get("uv")
    direction = finding.get("probe_direction")
    if uv is None or len(uv) != 2:
        return empty
    u, v = float(uv[0]), float(uv[1])
    data = {name: {key: list(values) for key, values in source.items()}
            for name, source in empty.items()}
    data["witness"] = {
        "x": [u], "y": [v],
        "label": ["Exact retained boundary witness"],
        "text": ["★"],
    }

    for piece in finding.get("boundary_pieces", ()):
        points = piece.get("uv_points", ())
        if len(points) < 2:
            continue
        roles = tuple(piece.get("roles", ()))
        if not roles:
            flags = int(piece.get("role_flags", 0))
            roles = tuple(name for flag, name in (
                (1 << 0, "source"), (1 << 1, "primary"),
                (1 << 2, "connecting")) if flags & flag)
        data["boundary"]["xs"].append(
            [float(point[0]) for point in points])
        data["boundary"]["ys"].append(
            [float(point[1]) for point in points])
        data["boundary"]["color"].append(boundary_color)
        data["boundary"]["dash"].append("dotted")
        data["boundary"]["width"].append(3.5)
        data["boundary"]["label"].append("S{} · {} active boundary context (extent unchecked)".format(
            piece.get("surface_id", "?"),
            "/".join(roles) if roles else "retained"))

    projected = _world_vector_to_uv(plane, direction)
    if projected is not None:
        du, dv = projected
        magnitude = float(np.hypot(du, dv))
        if magnitude > 1e-15:
            du, dv = du / magnitude, dv / magnitude
            radius = float(finding.get(
                "probe_radius", finding.get("probe_distance", 0.0)) or 0.0)
            if radius > 0.0:
                before = (u - du * radius, v - dv * radius)
                after = (u + du * radius, v + dv * radius)
                data["probe"] = {
                    "x0": [before[0]], "y0": [before[1]],
                    "x1": [after[0]], "y1": [after[1]],
                    "label": ["Exact retained probe diameter"],
                }
                data["probe_points"] = {
                    "x": [before[0], after[0]], "y": [before[1], after[1]],
                    "color": ["#42a5f5", "#66bb6a"],
                    "label": ["Before-side probe", "After-side probe"],
                    "text": ["A", "B"],
                }
            guide = max(float(display_span) * 0.08, radius)
            data["direction"] = {
                "x0": [u], "y0": [v],
                "x1": [u + du * guide], "y1": [v + dv * guide],
                "label": ["Probe direction (display-scaled guide)"],
            }

    tile_index = int(finding.get(
        "verification_tile_index", finding.get("tile_index", -1)))
    tiles = (report or {}).get("critical_tiles", ())
    if 0 <= tile_index < len(tiles):
        tile = tiles[tile_index]
        uv_min, uv_max = tile.get("uv_min"), tile.get("uv_max")
        if uv_min is not None and uv_max is not None:
            data["tile"] = {
                "left": [float(uv_min[0])], "right": [float(uv_max[0])],
                "bottom": [float(uv_min[1])], "top": [float(uv_max[1])],
                "label": ["Retained verification tile {}".format(tile_index)],
            }
    return data


def _world_vector_to_uv(plane, vector):
    if vector is None or len(vector) != 3:
        return None
    origin = plane.to_world(0.0, 0.0)
    along_u = plane.to_world(1.0, 0.0)
    along_v = plane.to_world(0.0, 1.0)
    basis_u = tuple(along_u[index] - origin[index] for index in range(3))
    basis_v = tuple(along_v[index] - origin[index] for index in range(3))
    return (sum(float(vector[index]) * basis_u[index] for index in range(3)),
            sum(float(vector[index]) * basis_v[index] for index in range(3)))


def _diagnostic_data_single(report, grid, *, tile_size=(16, 16), scope="viewport",
                            finding_filter="All"):
    """Return compact Bokeh sources for bounded diagnostic overlays.

    Components are represented by their independently-confirmed witness point.
    Provisional pixels are coalesced to tile rectangles so an incomplete budget
    is visible without creating a million-glyph overlay.
    """
    empty = {
        "markers": {"x": [], "y": [], "color": [], "marker": [], "label": [], "component_index": [], "scope": []},
        "provisional": {"left": [], "right": [], "bottom": [], "top": [], "scope": []},
    }
    if report is None or grid is None:
        return empty
    markers = {"x": [], "y": [], "color": [], "marker": [], "label": [], "component_index": [], "scope": []}
    for component_index, item in enumerate(report.get("components", ())):
        if not _visible_diagnostic_component(item):
            continue
        point = item.get("representative", {}).get("pixel")
        if point is None:
            continue
        px, py = point
        u0, u1, v0, v1, nu, nv = _grid_coordinates(grid)
        u = u0 + (float(px) + 0.5) * (u1 - u0) / nu
        v = v0 + (float(py) + 0.5) * (v1 - v0) / nv
        status = str(item.get("evidence_level", "inconclusive"))
        category = item.get("category", "gap")
        confirmed = status.startswith("confirmed")
        kind = diagnostic_finding_kind({
            "category": category, "evidence_level": status,
            "complete": confirmed})
        if not diagnostic_filter_matches(kind, finding_filter):
            continue
        markers["x"].append(u)
        markers["y"].append(v)
        markers["color"].append(DIAGNOSTIC_COLORS[kind])
        markers["marker"].append(DIAGNOSTIC_MARKERS[kind])
        markers["label"].append("{} · {} ({})".format(
            "confirmed" if confirmed else status, category, scope))
        markers["component_index"].append(component_index)
        markers["scope"].append(scope)

    provisional = {"left": [], "right": [], "bottom": [], "top": [], "scope": []}
    mask = np.asarray(grid.get("provisional_mask", ()), dtype=bool)
    if mask.size:
        u0, u1, v0, v1, nu, nv = _grid_coordinates(grid)
        mask = mask.reshape((nv, nu))
        tile_w, tile_h = (max(1, int(value)) for value in tile_size)
        for y0 in range(0, nv, tile_h):
            for x0 in range(0, nu, tile_w):
                y1, x1 = min(nv, y0 + tile_h), min(nu, x0 + tile_w)
                if not np.any(mask[y0:y1, x0:x1]):
                    continue
                provisional["left"].append(u0 + x0 * (u1 - u0) / nu)
                provisional["right"].append(u0 + x1 * (u1 - u0) / nu)
                provisional["bottom"].append(v0 + y0 * (v1 - v0) / nv)
                provisional["top"].append(v0 + y1 * (v1 - v0) / nv)
                provisional["scope"].append(scope)
    return {"markers": markers, "provisional": provisional}


def diagnostic_summary_text(report, transition_report) -> str:
    """Return a persistent verdict that never conflates empty with complete."""
    if report is None and transition_report is None:
        return "Choose what the area must cover, then select **Check area**."
    certification = slice_diagnostic_certification(report, transition_report)
    counts = certification["counts"]
    coverage_complete = certification["coverage_complete"]
    verification_complete = bool(
        (transition_report or {}).get("verification_complete",
                                      (transition_report or {}).get("critical_complete", False)))
    confirmed = certification["confirmed_error_group_count"]
    full_view = (transition_report or {}).get(
        "verification_scope") == "full_view"
    arrangement_complete = bool(
        (transition_report or {}).get("arrangement_complete", False))
    occurrence_complete = certification["occurrence_enumeration_complete"]
    queued = int((transition_report or {}).get("verification_tiles_queued", 0))
    if certification["state"] == "verified_clean":
        verdict = "**2D arrangement verified · no geometry errors found.**"
    elif (full_view and arrangement_complete and not occurrence_complete and
          certification["state"] == "errors_found"):
        verdict = (
            "**Geometry errors found · {} confirmed evidence group(s); all planned "
            "pages completed with sampled occurrence discovery, so a clean "
            "verdict is unavailable.**".format(confirmed))
    elif (full_view and arrangement_complete and not occurrence_complete):
        verdict = (
            "**Bounded 2D analysis completed · no geometry errors found; "
            "occurrence discovery was sampled, so this is not a clean "
            "certification.**")
    elif (certification["state"] == "errors_found" and
          certification["analysis_complete"]):
        verdict = "**2D arrangement verified · {} confirmed evidence group(s).**".format(
            confirmed)
    elif (certification["state"] == "errors_found" and
          certification["arrangement_complete"]):
        verdict = (
            "**2D arrangement verified · {} confirmed evidence group(s); "
            "unresolved coverage evidence remains, so a clean verdict is "
            "unavailable.**".format(confirmed))
    elif certification["state"] == "errors_found":
        verdict = (
            "**Geometry errors found · {} confirmed evidence group(s); the full "
            "2D arrangement is not yet verified, so a clean verdict is "
            "unavailable.**".format(confirmed))
    elif full_view and arrangement_complete:
        verdict = (
            "**2D arrangement completed · unresolved evidence remains; "
            "a clean verdict is unavailable.**")
    elif full_view and queued:
        verdict = (
            "**Partial 2D arrangement · {} page(s) remain; a clean verdict "
            "is unavailable.**".format(queued))
    elif full_view:
        verdict = (
            "**Incomplete 2D arrangement · a clean verdict is unavailable.** "
            "Completed evidence remains selectable.")
    elif coverage_complete and verification_complete:
        verdict = (
            "**Screen complete · {} diagnostic group(s); full 2D arrangement "
            "not yet verified, so a clean verdict is unavailable.**".format(
                confirmed + counts["unresolved"]))
    else:
        verdict = ("**Incomplete screen · a clean verdict is unavailable.** "
                   "Completed evidence remains selectable.")
    summary = (verdict + "  \n" +
               "Gaps: **{}** · Overlaps: **{}** · NULL transitions: **{}** · "
               "Unresolved: **{}**".format(
                   counts["gap"], counts["overlap"], counts["transition"],
                   counts["unresolved"]))
    occurrence_mode = str((transition_report or {}).get(
        "occurrence_enumeration_mode", "sampled_seed_paths"))
    if occurrence_mode.startswith("exhaustive"):
        discovery_label = "Exhaustive discovery"
        discovery_status = (
            "complete" if occurrence_complete else
            "partial; retained evidence remains valid")
    else:
        discovery_label = "Sampled discovery"
        discovery_status = "finished; full occurrence coverage was not established"
    summary += "  \nOccurrence discovery: **{}** · {}".format(
        discovery_label, discovery_status)
    if (transition_report or {}).get("verification_scope") == "full_view":
        summary += ("  \nArrangement pages: **{} completed** · {} subdivided · "
                    "{} terminal incomplete · {} queued".format(
                        (transition_report or {}).get(
                            "verified_arrangement_page_count", 0),
                        (transition_report or {}).get(
                            "subdivided_verification_page_count", 0),
                        (transition_report or {}).get(
                            "incomplete_verification_page_count", 0),
                        (transition_report or {}).get(
                            "verification_tiles_queued", 0)))
    catalog = diagnostic_result_catalog(
        report, transition_report, maximum=1_000_000)
    summary += (
        "  \nRetained evidence: **{} related finding family(s)** · "
        "{} occurrence-aware group(s) · {} boundary sample(s)"
        .format(catalog["total"], catalog["evidence_group_count"],
                catalog["retained_sample_count"]))
    return summary


def diagnostic_header_text(report, transition_report, *, running=False,
                           stale=False) -> str:
    """Return the compact, certification-backed geometry-issues status."""
    if running:
        return "**Checking geometry…** Completed evidence remains selectable."
    if stale:
        return "**Results stale** · the geometry or displayed slice changed."
    if report is None and transition_report is None:
        return "**Not checked** · no geometry evidence is available."
    certification = slice_diagnostic_certification(report, transition_report)
    confirmed = int(certification["confirmed_error_group_count"])
    unresolved = int(certification["counts"]["unresolved"])
    if certification["state"] == "verified_clean":
        return "**Verified clean** · the complete 2D arrangement passed."
    if confirmed:
        return "**{} confirmed** · {} unresolved".format(
            confirmed, unresolved)
    if unresolved:
        return "**No confirmed errors** · {} unresolved".format(unresolved)
    return "**Incomplete check** · a clean verdict is not yet available."


def investigation_header_text(snapshot, *, running=False, stale=False) -> str:
    """Return the shared product verdict for every geometry-check backend."""
    if running:
        return "**Checking selected area…** Completed evidence remains available."
    if stale:
        return "**Historical result** · the geometry has changed."
    if snapshot is None:
        return "**Not checked** · no geometry evidence is available."
    verdict = snapshot.verdict
    text = "**{}**".format(verdict.headline)
    if not snapshot.detail_available:
        text += " · some retained drawing details are unavailable"
    return text


def investigation_presentation_state(snapshot, *, running=False,
                                     stale=False) -> str:
    """Return the visual state for the geometry-check workspace."""
    if running:
        return "running"
    if stale:
        return "stale"
    if snapshot is None:
        return "idle"
    return {
        "problems_found": "problem",
        "conflict": "problem",
        "incomplete": "review",
        "verified_clear": "clear",
    }.get(snapshot.verdict.state, "review")


def investigation_summary_text(snapshot) -> str:
    """Explain coverage below the headline without repeating the verdict."""
    if snapshot is None:
        return "Choose what the area must cover, then select **Check area**."
    verdict = snapshot.verdict
    if verdict.fully_checked:
        lines = ["The selected area was fully checked."]
    elif verdict.confirmed_categories:
        lines = [
            "The findings are confirmed, but some of the selected area "
            "remains unchecked or unresolved."
        ]
    else:
        lines = [
            "No problems have been confirmed, but some of the selected area "
            "remains unchecked or unresolved."
        ]
    labels = {
        "gap": "Gaps",
        "overlap": "Overlaps",
        "transition": "Transitions needing review",
        "problem": "Confirmed geometry problems",
    }
    if verdict.confirmed_categories:
        lines.append("Confirmed: {}.".format(
            ", ".join(labels.get(kind, kind.replace("_", " ").title())
                      for kind in verdict.confirmed_categories)))
    if not verdict.gaps_assessed:
        lines.append("Gaps were not assessed for this check.")
    if not snapshot.detail_available:
        lines.append("Some retained drawing details are unavailable.")
    return "  \n".join(lines)


def native_evidence_locations(evidence):
    """Attach supporting samples to their verified convex region, never bridge regions."""
    regions = [item for item in evidence
               if item.scope == "area" and item.strength == "confirmed" and item.bounds]
    groups = {item.evidence_id: [item] for item in regions}
    region_index = {}
    for region in regions:
        region_index.setdefault(
            (region.page_index, region.kind, region.owner_cell_ids), []).append(region)

    def contains(region, point):
        u, v = point
        lo_u, hi_u, lo_v, hi_v = region.bounds
        if not (lo_u <= u <= hi_u and lo_v <= v <= hi_v):
            return False
        polygon = region.polygon_uv
        if not polygon:
            return True  # Native regions without a polygon use their rectangular bounds.
        crosses = [(b[0] - a[0]) * (v - a[1]) - (b[1] - a[1]) * (u - a[0])
                   for a, b in zip(polygon, polygon[1:] + polygon[:1])]
        return all(value >= 0 for value in crosses) or all(value <= 0 for value in crosses)

    for item in evidence:
        if item.evidence_id in groups:
            continue
        points = [point for point in (item.uv, item.uv_start, item.uv_end) if point is not None]
        candidates = region_index.get((item.page_index, item.kind, item.owner_cell_ids), ())
        owner = next((region for region in candidates
                      if item.scope in ("point", "boundary") and item.radius is None and points and
                      all(contains(region, point) for point in points)), None)
        if owner is not None:
            groups[owner.evidence_id].append(item)
        else:
            groups[item.evidence_id] = [item]
    return tuple(tuple(group) for group in groups.values())


def diagnostic_result_catalog(report, transition_report, *, finding_filter="All",
                              sort_by="Severity", maximum=100,
                              investigation_snapshot=None):
    """Return a bounded, owner-aware navigator for diagnostic evidence.

    Critical rows are related finding families.  Their ``indices`` preserve
    every retained sample and ``evidence_group_count`` preserves distinct
    occurrence-aware evidence groups; a family is only a browsing container
    and does not claim that its samples form one connected physical defect.
    """
    rows = []
    for index, component in enumerate((report or {}).get("components", ())):
        if not _visible_diagnostic_component(component):
            continue
        evidence = str(component.get("evidence_level", "inconclusive"))
        kind = diagnostic_finding_kind({
            "category": component.get("category"),
            "evidence_level": evidence,
            "complete": evidence.startswith("confirmed")})
        if not diagnostic_filter_matches(kind, finding_filter):
            continue
        owners = tuple(int(value) for value in component.get("owner_cell_ids", ()))
        cards = (component.get("explanation") or {}).get("cells", ())
        universe = component.get("universe_id")
        if universe is None:
            universe = min((int(card["universe_id"]) for card in cards
                            if card.get("universe_id") is not None),
                           default=None)
        cells = owners or tuple(
            int(card["cell_id"]) for card in cards if card.get("cell_id") is not None)
        rows.append({
            "source": "coverage", "index": index, "kind": kind,
            "complete": kind != "unresolved",
            "universe_id": int(universe) if universe is not None else -1,
            "cell_ids": cells, "witness_count": int(component.get("pixel_count", 0)),
            "indices": (index,), "evidence_group_count": 1,
            "record_count": 1, "coverage_pixel_count": int(
                component.get("pixel_count", 0)),
            "label": _coverage_result_label(kind, universe, cells, component),
        })

    findings = list((transition_report or {}).get("critical_findings", ()))
    families = {}
    for indices in critical_finding_groups(findings).values():
        indices = [item for item in indices
                   if _visible_critical_finding(findings[item])]
        if not indices:
            continue
        finding = findings[indices[0]]
        family = families.setdefault(critical_family_identity(finding), {
            "groups": [], "indices": [],
        })
        family["groups"].append(tuple(indices))
        family["indices"].extend(indices)
    for family in families.values():
        indices = tuple(sorted(family["indices"]))
        index = indices[0]
        finding = findings[index]
        kind = diagnostic_finding_kind(finding)
        if not diagnostic_filter_matches(kind, finding_filter):
            continue
        current = finding.get("current_cell_id")
        after = finding.get("after_cell_id")
        owners = tuple(int(value) for value in (
            finding.get("owner_cell_ids", ()) or ()))
        cells = tuple(dict.fromkeys(
            int(value) for value in (current, after, *owners)
            if value not in (None, -1)))
        universe = int(finding.get("universe_id", 0))
        rows.append({
            "source": "critical", "index": index, "kind": kind,
            "complete": all(bool(findings[item].get("complete", False))
                            for item in indices),
            "universe_id": universe, "cell_ids": cells,
            "witness_count": len(indices), "indices": indices,
            "evidence_group_count": len(family["groups"]),
            "record_count": len(indices), "coverage_pixel_count": 0,
            "label": _critical_result_label(
                kind, finding, len(indices), len(family["groups"])),
        })

    native_evidence = (
        tuple(item for item in investigation_snapshot.evidence
              if item.source == "native_slice")
        if investigation_snapshot is not None else ())
    for records in native_evidence_locations(native_evidence):
        item = records[0]
        kind = item.kind
        display_kind = kind if kind in ("gap", "overlap") else "unresolved"
        if (item.strength != "confirmed" and kind != "unresolved") or not diagnostic_filter_matches(
                display_kind, finding_filter):
            continue
        cells = tuple(sorted({cell for record in records for cell in record.owner_cell_ids}))
        context_cells = tuple(sorted({cell for record in records for cell in record.context_cell_ids}))
        title = {
            "gap": "Gap · uncovered space",
            "overlap": "Overlap · multiple cells own space",
            "unresolved": "Needs review · area not fully classified",
            "problem": "Geometry problem · retained native evidence",
        }[kind]
        point = item.uv or item.uv_start
        if point is None and item.bounds is not None:
            point = ((item.bounds[0] + item.bounds[1]) / 2,
                     (item.bounds[2] + item.bounds[3]) / 2)
        location_text = ("U {:.5g}, V {:.5g}".format(*point) if point else
                         "location unavailable")
        relationship = ""
        if kind == "overlap" and cells:
            relationship = " · cells {}".format(
                "/".join(str(cell) for cell in cells))
        elif kind == "gap" and context_cells:
            relationship = " · near cells {}".format(
                "/".join(str(cell) for cell in context_cells))
        rows.append({
            "source": "native", "index": item.evidence_id, "kind": display_kind,
            "complete": item.strength == "confirmed",
            "universe_id": -1,
            "cell_ids": tuple(sorted(set(cells + context_cells))),
            "witness_count": len(records), "indices": tuple(record.evidence_id for record in records),
            "evidence_group_count": 1,
            "record_count": sum(record.record_count for record in records),
            "coverage_pixel_count": 0,
            "label": "{}{} · {}".format(
                title, relationship, location_text),
        })

    equal_labels = {}
    for row in rows:
        equal_labels.setdefault(row["label"], []).append(row)
    for matching_rows in equal_labels.values():
        if len(matching_rows) > 1:
            for variant, row in enumerate(matching_rows, 1):
                row["label"] += " · evidence variant {} of {}".format(
                    variant, len(matching_rows))

    discovery = {id(row): order for order, row in enumerate(rows)}
    severity = {"gap": 0, "overlap": 1, "transition": 2, "unresolved": 3}
    if sort_by == "Verification state":
        key = lambda row: (row["complete"], severity[row["kind"]], discovery[id(row)])
    elif sort_by == "Universe and cells":
        key = lambda row: (row["universe_id"], row["cell_ids"],
                           severity[row["kind"]], discovery[id(row)])
    elif sort_by == "Discovery order":
        key = lambda row: discovery[id(row)]
    else:
        key = lambda row: (severity[row["kind"]], not row["complete"],
                           discovery[id(row)])
    rows.sort(key=key)
    total = len(rows)
    maximum = max(1, int(maximum))
    return {
        "rows": rows[:maximum], "total": total,
        "omitted": max(0, total - maximum),
        "evidence_group_count": sum(
            int(row["evidence_group_count"]) for row in rows),
        "retained_sample_count": sum(
            int(row["record_count"]) for row in rows
            if row["source"] in ("critical", "native")),
        "coverage_pixel_count": sum(
            int(row["coverage_pixel_count"]) for row in rows),
    }


def _coverage_result_label(kind, universe, cells, component):
    title = {"gap": "Gap · uncovered space",
             "overlap": "Overlap",
             "transition": "Boundary mismatch",
             "unresolved": "Needs review"}[kind]
    location = "universe U{}".format(
        universe if universe is not None else "?")
    if kind == "overlap" and cells:
        owners = " and ".join("C{}".format(value) for value in cells)
        return "{} · cells {} · {}".format(title, owners, location)
    return "{} · {}".format(title, location)


def _critical_result_label(kind, finding, count, evidence_groups=1):
    title = {"gap": "Gap", "overlap": "Overlap",
             "transition": diagnostic_display_label(finding.get(
                 "subtype", finding.get("kind", "unexpected_transition"))),
             "unresolved": "Needs review"}[kind]
    current = finding.get("current_cell_id", "?")
    after = finding.get("after_cell_id")
    owners = tuple(finding.get("owner_cell_ids", ()) or ())
    surface = finding.get("source_surface_id",
                          finding.get("primary_surface_id", "?"))
    if kind == "overlap" and owners:
        relationship = "{} after C{} at S{}".format(
            "/".join("C{}".format(value) for value in owners),
            current, surface)
    elif kind == "gap":
        relationship = "after C{} at S{}".format(current, surface)
    elif after not in (None, -1):
        relationship = "C{} → C{} at S{}".format(current, after, surface)
    else:
        relationship = "after C{} at S{} · ownership unknown".format(
            current, surface)
    return "{} · {} · universe U{}".format(
        title, relationship, finding.get("universe_id", "?"))


def diagnostic_row_contains(row, selected):
    """Return whether a catalog family contains the current selection."""
    source, index = selected
    if row["source"] != source:
        return False
    indices = row.get("indices", (row["index"],))
    if source == "native":
        return str(index) in tuple(str(value) for value in indices)
    return int(index) in indices


def diagnostic_component_text(component) -> str:
    """Format one bounded component without exposing unbounded raw evidence."""
    if component is None:
        return "Click a finding marker or boundary to inspect its evidence."
    confirmation = component.get("confirmation", {})
    representative = component.get("representative", {})
    point = representative.get("point")
    point_text = ("({}, {}, {})".format(*( "{:.6g}".format(float(value))
                                           for value in point))
                  if point is not None else "unavailable")
    owners = component.get("owner_cell_ids", ())
    status = component.get("status", component.get("evidence_level", "inconclusive"))
    rows = [
        "**{} · {}**".format(str(status).replace("_", " "), component.get("category", "diagnostic")),
        "**Owners:** {}".format(", ".join("C{}".format(value) for value in owners) or "none"),
        "**Witness:** `{}`".format(point_text),
        "**Support:** {} pixel(s)".format(component.get("pixel_count", 0)),
    ]
    subtype = component.get("subtype")
    if subtype:
        rows.append("**Subtype:** `{}`".format(subtype))
    reason = confirmation.get("reason")
    if reason:
        rows.append("**Limit:** `{}`".format(reason.replace("_", " ")))
    scale = confirmation.get("minimum_confirmed_scale")
    if scale is not None:
        rows.append("**Proven extent scale:** `{:.6g}`".format(float(scale)))
    explanation = component.get("explanation") or {}
    cards = explanation.get("cells", ())
    if cards:
        card_text = []
        for card in cards[:4]:
            detail = "C{} · M{} · U{}".format(
                card.get("cell_id", "?"), card.get("material_id", "?"),
                card.get("universe_id", "?"))
            comment = card.get("inline_comment") or card.get("comments")
            if comment:
                detail += " · {}".format(str(comment).replace("\n", " "))
            occurrences = card.get("occurrences", ())
            if occurrences:
                labels = []
                for occurrence in occurrences[:2]:
                    key = occurrence.get("occurrence_key", 0)
                    parent = occurrence.get("parent_occurrence_key", 0)
                    label = "O{:x}".format(int(key))
                    if parent:
                        label += "/P{:x}".format(int(parent))
                    labels.append(label)
                suffix = " …" if card.get("occurrences_truncated") else ""
                detail += " · {}{}".format(", ".join(labels), suffix)
            card_text.append(detail)
        rows.append("**Source cells:** {}".format("; ".join(card_text)))
        expressions = []
        for card in cards[:2]:
            expression = card.get("csg_expression")
            if expression:
                suffix = " …" if card.get("csg_expression_truncated") else ""
                expressions.append("C{}: `{}`{}".format(
                    card.get("cell_id", "?"), expression, suffix))
        if expressions:
            rows.append("**CSG:** {}".format("; ".join(expressions)))
    shared_surfaces = explanation.get("shared_surface_ids", ())
    if shared_surfaces:
        rows.append("**Shared surfaces:** {}".format(
            ", ".join("S{}".format(surface_id) for surface_id in shared_surfaces[:12])))
    common_parents = explanation.get("common_parent_occurrence_keys", ())
    if common_parents:
        rows.append("**Shared placement parent:** {}".format(
            ", ".join("P{:x}".format(int(key)) for key in common_parents[:4])))
    return "  \n".join(rows)


def diagnostic_component_explanation_text(component) -> str:
    """Explain one sampled coverage component before exposing raw evidence."""
    if component is None:
        return "Select a finding to see what was detected and where."
    kind = diagnostic_finding_kind({
        **component,
        "complete": str(component.get("evidence_level", "")).startswith(
            "confirmed"),
    })
    owners = tuple(component.get("owner_cell_ids", ()) or ())
    title = {"gap": "Gap confirmed", "overlap": "Overlap confirmed",
             "transition": "Boundary mismatch confirmed",
             "unresolved": "Needs review"}[kind]
    if kind == "overlap" and owners:
        explanation = "Cells {} claim the sampled region.".format(
            " and ".join("**C{}**".format(value) for value in owners))
    elif kind == "gap":
        explanation = "No cell covers this location inside the required area."
    else:
        explanation = "The check could not determine whether this location contains an error."
    representative = component.get("representative", {}) or {}
    point = representative.get("point")
    location = ""
    if point is not None and len(point) == 3:
        location = "  \n**World location:** `({})`".format(
            ", ".join("{:.6g}".format(float(value)) for value in point))
    return (
        "### {}\n\n{}  \n**Support:** {} sampled pixel(s){}"
        .format(title, explanation,
                int(component.get("pixel_count", 0)), location))


def critical_finding_explanation_text(finding) -> str:
    """Explain one boundary finding using the same roles as the plot."""
    if finding is None:
        return "Select a finding to see what was detected and where."
    kind = diagnostic_finding_kind(finding)
    complete = bool(finding.get("complete", False)) and kind != "unresolved"
    title = {"gap": "Gap confirmed", "overlap": "Overlap confirmed",
             "transition": diagnostic_display_label(finding.get(
                 "subtype", finding.get("kind", "unexpected_transition"))),
             "unresolved": "Needs review"}[kind]
    if kind == "transition" and complete:
        title += " confirmed"
    current = finding.get("current_cell_id", "?")
    after = finding.get("after_cell_id")
    surface = finding.get(
        "source_surface_id", finding.get("primary_surface_id", "?"))
    owners = tuple(finding.get("owner_cell_ids", ()) or ())
    if kind == "overlap" and owners:
        owner_text = " and ".join(
            "**C{}**".format(value) for value in owners)
        owner_subject = ("Cells {}".format(owner_text) if len(owners) != 1
                         else "Cell {}".format(owner_text))
        explanation = (
            "The probe leaves **C{}** across **S{}**. At sample **B**, {} {} "
            "the point.".format(
                current, surface, owner_subject,
                "claim" if len(owners) != 1 else "claims"))
        relationship = "C{} → multiple owners across S{}".format(
            current, surface)
    elif kind == "gap":
        explanation = (
            "The probe leaves **C{}** across **S{}**, but no cell covers sample "
            "**B** inside the required area.".format(
                current, surface))
        relationship = "C{} → no owner across S{}".format(current, surface)
    elif kind == "transition" and after not in (None, -1):
        explanation = (
            "The probe leaves **C{}** across **S{}** and reaches **C{}**, but "
            "that cell does not declare the crossed boundary as an adjacent "
                "surface.".format(current, surface, after))
        relationship = "C{} → C{} across S{}".format(
            current, after, surface)
    else:
        explanation = (
            "The ownership immediately after **C{}** at **S{}** could not be "
            "classified completely.".format(current, surface))
        relationship = "C{} → ownership unknown across S{}".format(
            current, surface)
    limitations = []
    if finding.get("owner_evidence_truncated"):
        limitations.append("the retained owner list is truncated")
    if not complete:
        limitations.append("the evidence is incomplete")
    limit_text = ("  \n**Limit:** {}.".format("; ".join(limitations))
                  if limitations else "")
    uv = finding.get("uv")
    if uv is not None and len(uv) == 2:
        u_value, v_value = float(uv[0]), float(uv[1])
        u_value = 0.0 if u_value == 0.0 else u_value
        v_value = 0.0 if v_value == 0.0 else v_value
        location = "  \n**Location:** U `{:.6g}`, V `{:.6g}`".format(
            u_value, v_value)
    else:
        location = ""
    matching = tuple(finding.get("matching_finding_indices", ()) or ())
    support = max(1, len(matching))
    return (
        "### {}\n\n{}  \n**Boundary relationship:** {}  \n"
        "**Plot:** A = before · ★ = boundary · B = after  \n"
        "**Cell highlight:** source blue · retained after-side owners red"
        "  \n**Universe:** U{}  \n**Support:** {} retained sample(s){}{}"
        .format(title, explanation, relationship,
                finding.get("universe_id", "?"), support, location,
                limit_text))


def critical_finding_text(finding, *, confirmation=None) -> str:
    """Format one occurrence-aware critical boundary finding for inspection."""
    if finding is None:
        return "Click a geometry finding marker to inspect its transition evidence."
    category = str(finding.get("category", "inconclusive")).replace("_", " ")
    subtype = diagnostic_display_label(
        finding.get("subtype", finding.get("kind", "finding")))
    source_surface = finding.get("source_surface_id", "?")
    primary_surface = finding.get("primary_surface_id", "?")
    rows = [
        "**{} · {}**".format(category, subtype),
        "**Universe:** U{}".format(finding.get("universe_id", "?")),
        "**Transition:** C{} → C{}".format(
            finding.get("current_cell_id", "?"),
            finding.get("after_cell_id", "unresolved")),
        "**Plot cell overlay:** source cell blue · retained after-side owners red",
        "**Source / primary surface:** S{} / S{}".format(
            source_surface, primary_surface),
        "**Evidence:** `{}` · {}".format(
            finding.get("evidence_level", "inconclusive"),
            "complete" if finding.get("complete", False) else "incomplete"),
    ]
    connecting = finding.get("connecting_surface_id", -1)
    if connecting not in (-1, None):
        rows.append("**Connecting surface:** S{}".format(connecting))
    uv = finding.get("uv")
    world = finding.get("world_point")
    if uv is not None:
        rows.append("**Plane-local U/V:** `({:.9g}, {:.9g})`".format(
            float(uv[0]), float(uv[1])))
    if world is not None:
        rows.append("**World point:** `({:.9g}, {:.9g}, {:.9g})`".format(
            *(float(value) for value in world)))
    local_point = finding.get("point")
    if local_point is not None:
        rows.append("**Universe-local boundary point:** `{}`".format(
            _vector_text(local_point)))
    local_direction = finding.get("direction")
    if local_direction is not None:
        rows.append("**Universe-local transition direction:** `{}`".format(
            _vector_text(local_direction)))
    before_point, after_point = (finding.get("before_point"),
                                 finding.get("after_point"))
    if before_point is not None or after_point is not None:
        rows.append("**Universe-local before / after:** `{}` / `{}`".format(
            _vector_text(before_point), _vector_text(after_point)))
    probe_direction = finding.get("probe_direction")
    if probe_direction is not None:
        rows.append("**World probe direction:** `{}`".format(
            _vector_text(probe_direction)))
    probe_radius = finding.get("probe_radius")
    probe_distance = finding.get("probe_distance")
    if probe_radius is not None or probe_distance is not None:
        rows.append("**Critical radius / transition offset:** `{}` / `{}`".format(
            _number_text(probe_radius), _number_text(probe_distance)))
    coverage_kind = finding.get("after_coverage_kind")
    if coverage_kind is not None:
        rows.append("**After-side ownership:** `{}` · {} owner(s)".format(
            coverage_kind, finding.get("after_owner_count", len(
                finding.get("owner_cell_ids", ())))))
    if ("current_before_contains" in finding or
            "current_after_contains" in finding):
        rows.append("**Current-cell containment before / after:** {} / {}".format(
            _yes_no(finding.get("current_before_contains")),
            _yes_no(finding.get("current_after_contains"))))
    topology = []
    if finding.get("primary_missing"):
        topology.append("selected-card neighbor missing")
    if finding.get("tied_surface_connects"):
        topology.append("tied surface connects")
    if finding.get("used_coverage_fallback"):
        topology.append("exact coverage fallback used")
    if topology:
        rows.append("**Topology evidence:** {}".format("; ".join(topology)))
    if (finding.get("offset_attempts") is not None or
            finding.get("coverage_fallbacks") is not None):
        rows.append("**Offset attempts / coverage fallbacks:** {} / {}".format(
            finding.get("offset_attempts", 0),
            finding.get("coverage_fallbacks", 0)))
    if "stable" in finding:
        rows.append("**Offset stability:** {}".format(
            "stable" if finding.get("stable") else "unstable"))
    occurrence = finding.get("source_occurrence_key", 0)
    parent = finding.get("source_universe_occurrence_key", 0)
    if occurrence or parent:
        rows.append("**Occurrence:** O{:x} / UO{:x}".format(
            int(occurrence), int(parent)))
    occurrence_steps = []
    for label, key_name, parent_name in (
            ("current", "current_occurrence_key", "current_parent_occurrence_key"),
            ("before", "before_occurrence_key", "before_parent_occurrence_key"),
            ("after", "selected_after_occurrence_key",
             "selected_after_parent_occurrence_key")):
        key, parent_key = finding.get(key_name, 0), finding.get(parent_name, 0)
        if key or parent_key:
            occurrence_steps.append("{} O{:x}/P{:x}".format(
                label, int(key), int(parent_key)))
    if occurrence_steps:
        rows.append("**Occurrence path evidence:** {}".format(
            " · ".join(occurrence_steps)))
    owners = finding.get("owner_cell_ids", ())
    candidates = finding.get("candidate_cell_ids", ())
    if owners:
        rows.append("**After owners:** {}".format(
            ", ".join("C{}".format(value) for value in owners)))
    if candidates:
        rows.append("**Surface candidates:** {}{}".format(
            ", ".join("C{}".format(value) for value in candidates[:12]),
            " …" if len(candidates) > 12 else ""))
    truncations = [label for field, label in (
        ("candidate_evidence_truncated", "surface candidates"),
        ("owner_evidence_truncated", "after owners"))
        if finding.get(field)]
    rows.append("**Retained evidence truncation:** {}".format(
        ", ".join(truncations) if truncations else "none"))
    matching = finding.get("matching_finding_indices", ())
    if len(matching) > 1:
        rows.append("**Repeated exact-identity witnesses:** {} (records {})".format(
            len(matching), ", ".join(str(index) for index in matching)))
    tile_sources = finding.get("tile_sources", ())
    if tile_sources:
        rows.append("**Critical tile sources:** {}".format(
            ", ".join("{} {}".format(
                str(source.get("kind", "source")).replace("_", " "),
                source.get("index", "?")) for source in tile_sources)))
    if finding.get("verification_tile_index") is not None:
        rows.append("**Verification tile / native tile / point:** {} / {} / {}".format(
            finding.get("verification_tile_index", "?"),
            finding.get("native_tile_index", "?"),
            finding.get("point_index", "?")))
    boundary_pieces = finding.get("boundary_pieces", ())
    if boundary_pieces or finding.get("boundary_evidence_truncated"):
        rows.append("**Retained active boundary:** {} piece(s){}".format(
            len(boundary_pieces),
            " · visualization evidence truncated"
            if finding.get("boundary_evidence_truncated") else ""))
    page = finding.get("verification_page") or {}
    if page:
        rows.append("**Verification page:** {} · {} · {} critical finding(s)".format(
            "complete" if page.get("complete", False) else "incomplete",
            page.get("critical_stop_reason", page.get("stop_reason", "unknown")),
            page.get("critical_finding_count", 0)))
    receipt = finding.get("verification_receipt") or {}
    if receipt:
        rows.append("**Run completion:** screen {} · verification {} ({})".format(
            "complete" if receipt.get("screen_complete", False) else "incomplete",
            "complete" if receipt.get("verification_complete", False) else "incomplete",
            receipt.get("verification_stop_reason", "unknown")))
    if confirmation is not None:
        same = all(confirmation.get(name) == finding.get(name) for name in (
            "kind", "universe_id", "current_cell_id", "primary_surface_id",
            "after_cell_id"))
        rows.extend([
            "---",
            "**Focused recheck:** `{}` · {} · {}".format(
                confirmation.get("kind", "inconclusive"),
                "stable" if confirmation.get("stable", False) else "unstable",
                "complete" if confirmation.get("complete", False) else "incomplete"),
            "**Matches retained classification:** {}".format("yes" if same else "no"),
            "**Recheck after owner:** C{}".format(
                confirmation.get("after_cell_id", "unresolved")),
            "**Recheck evidence:** `{}`".format(
                confirmation.get("evidence_level", "inconclusive")),
        ])
    return "  \n".join(rows)


def _vector_text(value):
    if value is None:
        return "unavailable"
    return "({})".format(", ".join(
        "{:.9g}".format(float(component)) for component in value))


def _number_text(value):
    return "unavailable" if value is None else "{:.9g}".format(float(value))


def _yes_no(value):
    return "yes" if value is True else "no" if value is False else "unknown"


def _grid_coordinates(grid):
    if "u_min" in grid:
        return (float(grid["u_min"]), float(grid["u_max"]),
                float(grid["v_min"]), float(grid["v_max"]),
                int(grid["nu"]), int(grid["nv"]))
    normal = tuple(grid["normal"])
    if normal == (0.0, 0.0, 1.0):
        return (float(grid["x_min"]), float(grid["x_max"]),
                float(grid["y_min"]), float(grid["y_max"]),
                int(grid["nx"]), int(grid["ny"]))
    if normal == (0.0, -1.0, 0.0):
        return (float(grid["x_min"]), float(grid["x_max"]),
                float(grid["z_min"]), float(grid["z_max"]),
                int(grid["nx"]), int(grid["nz"]))
    if normal == (1.0, 0.0, 0.0):
        return (float(grid["y_min"]), float(grid["y_max"]),
                float(grid["z_min"]), float(grid["z_max"]),
                int(grid["ny"]), int(grid["nz"]))
    raise ValueError("grid is missing slice-coordinate bounds")


def label_data(result, kind=None):
    labels = result.labels or []
    if kind is None:
        labels = [item for item in labels if item.get("kind") != "surface"]
    else:
        labels = [item for item in labels if item.get("kind") == kind]
    return {"x": [item["x"] for item in labels], "y": [item["y"] for item in labels],
            "anchor_x": [item.get("anchor_x", item["x"]) for item in labels],
            "anchor_y": [item.get("anchor_y", item["y"]) for item in labels],
            "leader": [item.get("leader", False) for item in labels],
            "text": [item["text"] for item in labels]}


def axis_labels(plane: SlicePlane) -> Tuple[str, str]:
    labels = {"z": ("X", "Y"), "y": ("X", "Z"), "x": ("Y", "Z")}
    return labels.get(plane.axis, ("U offset", "V offset"))


def status_text(result) -> str:
    width, height = result.stats.resolution
    u0, u1, v0, v1 = result.extent
    return "Viewport U {} × V {} · render {} × {} · {:.3f} s".format(
        u1 - u0, v1 - v0, width, height, result.stats.elapsed_s)


def selection_text(info, color_mapper=None) -> str:
    cell = info.get("cell")
    if cell is None:
        return "**Point:** `{}`  \n**Result:** undefined".format(info["point"])
    path = " → ".join("C{}".format(entry["id"]) for entry in info.get("path", ()))
    density_unit = cell.get("density_unit", "g/cm3").replace("g/cm3", "g/cm³")
    rows = [
        "**Point:** `({:.3f}, {:.3f}, {:.3f})`".format(info["point"][0], info["point"][1], info["point"][2]),
        "**Cell:** {} `{}`".format(_selection_swatch(color_mapper, "cell", cell["id"]), cell["id"]),
        "**Material:** {} `{}`".format(
            _selection_swatch(color_mapper, "material", cell["material"]), cell["material"]),
        "**Density:** `{} {}`".format(cell["density"], density_unit),
        "**Universe:** {} `{}`".format(
            _selection_swatch(color_mapper, "universe", cell["universe"]), cell["universe"]),
    ]
    if cell.get("name"):
        rows.append("**Name:** `{}`".format(cell["name"]))
    overlaps = info.get("overlaps", ())
    if overlaps:
        rows.append("**Overlap:** " + "; ".join(
            "depth {}: cells {}".format(
                overlap["depth"], ", ".join(str(item["id"]) for item in overlap["cells"]))
            for overlap in overlaps))
    lattices = info.get("lattices", ())
    if lattices:
        rows.append("**Lattice:** " + " → ".join(_lattice_text(item) for item in lattices))
    if path:
        rows.append("**Path:** {}".format(path))
    return "  \n".join(rows)


def _selection_swatch(color_mapper, category: str, identifier: int) -> str:
    """Return a compact swatch that exactly matches the slice colour registry."""
    if color_mapper is None:
        return ""
    red, green, blue, alpha = (int(value) for value in color_mapper.color_for(category, int(identifier)))
    return (
        '<span style="display:inline-block;width:.8em;height:.8em;vertical-align:-.08em;'
        'margin-right:.2em;border:1px solid #64748b;background:rgba({},{},{},{:.6g});"></span>'
    ).format(red, green, blue, alpha / 255.0)


def _lattice_text(lattice) -> str:
    # The currently exposed volume-path element coordinates are not reliable
    # for every imported lattice (notably repeated E-lite placements). Keep
    # the verified container/fill relationship visible without implying that
    # the selected placement has been identified.
    return "C{} · {} · U{}".format(
        lattice["cell"], lattice["type"], lattice["fill_universe"])


def basis_text(plane: SlicePlane) -> str:
    """Format origin and unit U/V/N vector endpoints for the plane controls."""
    if plane.origin is None or plane.normal is None:
        raise ValueError("basis display requires an arbitrary plane")
    origin = tuple(float(value) for value in plane.origin)
    normal = np.asarray(plane.normal, dtype=float)
    normal_length = np.linalg.norm(normal)
    if normal_length <= 1e-15:
        raise ValueError("normal vector cannot have zero length")
    u_end = plane.to_world(1.0, 0.0)
    v_end = plane.to_world(0.0, 1.0)
    n_end = tuple(origin[index] + normal[index] / normal_length for index in range(3))
    return (
        "Origin = `{}`  \n"
        "U: `{}` → `{}`  \n"
        "V: `{}` → `{}`  \n"
        "N: `{}` → `{}`".format(
            _format_vector(origin), _format_vector(origin), _format_vector(u_end),
            _format_vector(origin), _format_vector(v_end),
            _format_vector(origin), _format_vector(n_end)))


def catalog_detail(kind: str, item, color_mapper) -> str:
    """Format one on-demand catalogue item using portable MCNP-style text."""
    if kind == "cell":
        color = _color_swatch(color_mapper._color_for("cell", int(item.id)))
        density_unit = item.density_unit.replace("g/cm3", "g/cm³")
        rows = [
            "### Cell {}".format(item.id), "**Color:** {}".format(color),
            "**Material:** `{}`".format(item.material),
            "**Density:** `{} {}`".format(item.density, density_unit),
            "**Universe:** `{}`".format(item.universe),
            "**Fill:** `{}`".format(item.fill if item.fill is not None else "none"),
            "**Bounding box:** `{}`".format(_format_bounds(item.bounds)),
        ]
        if item.name:
            rows.append("**Name:** `{}`".format(item.name))
        rows.append("**Definition (MCNP):**  \n```text\n{}\n```".format(mcnp_cell_card(item)))
        return "  \n".join(rows)
    if kind == "material":
        color = _color_swatch(color_mapper._color_for("material", int(item.id)))
        rows = ["### Material {}".format(item.id), "**Color:** {}".format(color)]
        if item.name:
            rows.append("**Name:** `{}`".format(item.name))
        if item.density is not None:
            rows.append("**Density:** `{}`".format(item.density))
        fraction_kind = "Weight" if item.weight_fractions else "Atom"
        rows.extend(("**Composition ({} %):**".format(fraction_kind),
                     _material_composition_table(item)))
        return "  \n".join(rows)
    if kind == "surface":
        return "  \n".join((
            "### Surface {}".format(item.id),
            "**Definition (MCNP):**  \n```text\n{}\n```".format(mcnp_surface_card(item)),
        ))
    raise ValueError("unknown catalogue kind: {}".format(kind))


def _format_vector(vector):
    return "(" + ", ".join("{:.3g}".format(float(value)) for value in vector) + ")"


def _color_swatch(rgba) -> str:
    red, green, blue, alpha = (int(value) for value in rgba)
    return (
        '<span style="display:inline-block;width:1em;height:1em;vertical-align:-0.15em;'
        'border:1px solid #64748b;background:rgba({},{},{},{});"></span> `{}`'
    ).format(red, green, blue, alpha / 255.0, "#{:02X}{:02X}{:02X}".format(red, green, blue))


def mcnp_cell_card(cell) -> str:
    """Return a normalized MCNP-style definition for one loaded cell."""
    density = -abs(float(cell.density)) if cell.density_unit == "g/cm3" else abs(float(cell.density))
    fields = [str(cell.id), str(cell.material)]
    if cell.material:
        fields.append("{:.8g}".format(density))
    fields.append(cell.expr(style="mcnp"))
    if cell.universe:
        fields.append("u={}".format(cell.universe))
    if cell.fill is not None:
        fields.append("fill={}".format(cell.fill))
    if cell.importance["neutron"] != 1.0:
        fields.append("imp:n={:.8g}".format(cell.importance["neutron"]))
    return " ".join(fields)


def _format_bounds(bounds) -> str:
    xmin, xmax, ymin, ymax, zmin, zmax = (float(value) for value in bounds)
    return "x=[{:.6g}, {:.6g}], y=[{:.6g}, {:.6g}], z=[{:.6g}, {:.6g}]".format(
        xmin, xmax, ymin, ymax, zmin, zmax)


def mcnp_surface_card(surface) -> str:
    """Return a normalized MCNP-style definition for one loaded surface."""
    surface_type = surface._get_type()
    parameters = " ".join("{:.8g}".format(float(value)) for value in surface._get_params())
    return "{} {}{}".format(surface.id, surface_type, " " + parameters if parameters else "")


def critical_finding_copy_text(finding) -> str:
    """Return a compact plain-text receipt for copying into an investigation."""
    if finding is None:
        return ""
    lines = [
        "ALEATHOR SLICE GEOMETRY DIAGNOSTIC",
        "classification={} / {}".format(
            finding.get("category", "inconclusive"),
            finding.get("subtype", finding.get("kind", "finding"))),
        "evidence={} complete={}".format(
            finding.get("evidence_level", "inconclusive"),
            str(bool(finding.get("complete", False))).lower()),
        "universe={}".format(finding.get("universe_id", "?")),
        "transition_cell={} -> {}".format(
            finding.get("current_cell_id", "?"),
            finding.get("after_cell_id", "unresolved")),
        "source_surface={} primary_surface={} connecting_surface={}".format(
            finding.get("source_surface_id", "?"),
            finding.get("primary_surface_id", "?"),
            finding.get("connecting_surface_id", "none")),
    ]
    for label, name in (
            ("slice_uv", "uv"), ("world_point", "world_point"),
            ("universe_local_point", "point"),
            ("universe_local_direction", "direction"),
            ("universe_local_before", "before_point"),
            ("universe_local_after", "after_point"),
            ("world_probe_direction", "probe_direction")):
        value = finding.get(name)
        if value is not None:
            lines.append("{}={}".format(label, _vector_text(value)))
    for label, name in (("probe_radius", "probe_radius"),
                        ("probe_distance", "probe_distance")):
        value = finding.get(name)
        if value is not None:
            lines.append("{}={}".format(label, _number_text(value)))
    owners = finding.get("owner_cell_ids", ())
    if owners:
        lines.append("after_owners={}".format(
            ",".join(str(int(value)) for value in owners)))
    lines.append("coordinates_note=universe_local_* values are in the reported active universe")
    return "\n".join(lines)


def critical_finding_cards_text(cell_cards, surface_cards) -> str:
    """Format bounded, role-labelled normalized cards for selected evidence."""
    sections = []
    if cell_cards:
        sections.append("# Involved cells (normalized MCNP-style)")
        for identifier, roles, card in cell_cards:
            sections.extend(("# C{} ({})".format(identifier, ", ".join(roles)),
                             card))
    if surface_cards:
        if sections:
            sections.append("")
        sections.append("# Involved surfaces (normalized MCNP-style)")
        for identifier, roles, card in surface_cards:
            sections.extend(("# S{} ({})".format(identifier, ", ".join(roles)),
                             card))
    return "\n".join(sections)


def _material_composition_table(material) -> str:
    entries = []
    for nuclide in material.nuclides:
        label = str(nuclide["zaid"]) + "." + (nuclide.get("library") or "")
        entries.append((label, float(nuclide["fraction"]) * 100.0))
    for element in material.elements:
        label = "Element Z={}{}".format(int(element["Z"]), element.get("library") or "")
        entries.append((label, float(element["fraction"]) * 100.0))
    if not entries:
        return "No nuclides defined."
    rows = ["| Nuclide | Percentage |", "| --- | ---: |"]
    rows.extend("| `{}` | `{:.5e}%` |".format(label, fraction) for label, fraction in entries)
    return "\n".join(rows)
