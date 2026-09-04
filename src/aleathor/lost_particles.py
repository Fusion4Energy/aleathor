# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Streaming MCNP lost-particle output parsing and focused diagnostics.

MCNP's ``newcel`` lost-particle summary records the active universe's local
coordinates.  The parser deliberately preserves that frame: the bound
analysis calls :meth:`AnalysisApi.check_transition` in the universe belonging
to the reported current cell instead of treating the printed point as world
coordinates.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path
import math
import re
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


MCNP_LOST_PARTICLE_SCHEMA = "aleathor.mcnp-lost-particles.v1"
MCNP_LOST_PARTICLE_ANALYSIS_SCHEMA = "aleathor.mcnp-lost-particle-analysis.v1"
_MCNP_TRANSITION_PROBE_DISTANCE = 1e-6


_HEADER_RE = re.compile(
    r"^\s*1?\s*lost particle no\.\s*(\d+)\s+"
    r"no cell found in subroutine\s+\S+\s+history no\.\s*(\d+)",
    re.IGNORECASE)
_SURFACE_RE = re.compile(r"reached surface\s+(-?\d+)", re.IGNORECASE)
_CURRENT_CELL_RE = re.compile(
    r"other side of the surface from cell\s+(-?\d+)", re.IGNORECASE)
_COORDINATES_RE = re.compile(
    r"x,y,z coordinates:\s+(\S+)\s+(\S+)\s+(\S+)", re.IGNORECASE)
_DIRECTION_RE = re.compile(
    r"u,v,w direction cosines:\s+(\S+)\s+(\S+)\s+(\S+)", re.IGNORECASE)
_DISTANCE_RE = re.compile(
    r"distance to surface\s+(-?\d+)\s+from the last event is\s+(\S+)",
    re.IGNORECASE)
_CANDIDATE_HEADER_RE = re.compile(
    r"cells so far found on the other side of surface\s+(-?\d+)\s+"
    r"of cell\s+(-?\d+)", re.IGNORECASE)
_CANDIDATE_IDS_RE = re.compile(r"^\s*-?\d+(?:\s+-?\d+)*\s*$")
_EVENT_LOG_HEADER_RE = re.compile(
    r"event log for lost particle no\.\s*\d+\s+nps\s*=\s*(\d+)",
    re.IGNORECASE)
_EVENT_WORLD_RE = re.compile(
    r"^\s*sur\*+\s+(\S+)\s+(\S+)\s+(\S+)\s+"
    r"(\S+)\s+(\S+)\s+(\S+).*?surf=\s*(-?\d+)", re.IGNORECASE)
_EVENT_LOCAL_RE = re.compile(
    r"^\s+(?:\*+|-?\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+"
    r"(\S+)\s+(\S+)\s+(\S+)\s*$")
_MCNP_FLOAT_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:[EeDd]([+-]?\d+)|([+-]\d{2,3}))?$")


def _mcnp_float(token: str) -> float:
    """Parse normal Fortran and compact MCNP exponent spellings."""
    match = _MCNP_FLOAT_RE.match(token.strip())
    if not match:
        raise ValueError("invalid MCNP floating-point value {!r}".format(token))
    mantissa, explicit_exponent, compact_exponent = match.groups()
    exponent = explicit_exponent if explicit_exponent is not None else compact_exponent
    return float(mantissa if exponent is None else "{}e{}".format(mantissa, exponent))


def _printed_precision(token: str) -> float:
    """Return one last-printed-place in the value's physical units."""
    match = _MCNP_FLOAT_RE.match(token.strip())
    if not match:
        return math.nan
    mantissa, explicit_exponent, compact_exponent = match.groups()
    exponent = int(explicit_exponent or compact_exponent or "0")
    fractional = mantissa.partition(".")[2]
    return 10.0 ** (exponent - len(fractional))


def _triple(match: re.Match[str]) -> Tuple[Tuple[float, float, float],
                                            Tuple[float, float, float]]:
    tokens = match.group(1), match.group(2), match.group(3)
    return (tuple(_mcnp_float(token) for token in tokens),
            tuple(_printed_precision(token) for token in tokens))


def _event_vectors(match: re.Match[str]) -> Dict[str, Tuple[float, float, float]]:
    point_tokens = tuple(match.group(index) for index in range(1, 4))
    direction_tokens = tuple(match.group(index) for index in range(4, 7))
    return {
        "point": tuple(_mcnp_float(token) for token in point_tokens),
        "point_precision": tuple(
            _printed_precision(token) for token in point_tokens),
        "direction": tuple(_mcnp_float(token) for token in direction_tokens),
        "direction_precision": tuple(
            _printed_precision(token) for token in direction_tokens),
    }


def _finalize_record(current: Optional[Dict[str, Any]], records: list[dict],
                     skipped: list[dict]) -> None:
    if current is None:
        return
    required = ("surface_id", "current_cell_id", "point", "direction")
    missing = [name for name in required if name not in current]
    if missing:
        skipped.append({
            "source_line": current["source_line"],
            "lost_particle_number": current["lost_particle_number"],
            "history_number": current["history_number"],
            "missing_fields": missing,
        })
        return
    current["record_index"] = len(records)
    records.append(current)


def read_mcnp_lost_particles(filename: str | Path) -> Dict[str, Any]:
    """Read MCNP ``newcel`` lost-particle summaries without loading ``outp``.

    The returned points and directions are the active-universe local values
    printed in MCNP's summary block.  A lost-particle number is not globally
    unique in MPI output, so ``record_index`` and ``history_number`` identify
    records in the result.

    Malformed or incomplete summary blocks are counted in ``skipped_records``
    rather than silently being treated as geometry findings.
    """
    path = Path(filename).resolve()
    if not path.is_file():
        raise FileNotFoundError("MCNP output file not found: {}".format(filename))

    records: list[dict] = []
    skipped: list[dict] = []
    current: Optional[Dict[str, Any]] = None
    collecting_candidates = False
    candidate_ids_started = False
    event_history: Optional[int] = None
    pending_world_event: Optional[Dict[str, Any]] = None
    last_event_pair: Optional[Dict[str, Any]] = None
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            event_header = (_EVENT_LOG_HEADER_RE.search(line)
                            if "event log for lost particle no." in line
                            else None)
            if event_header:
                event_history = int(event_header.group(1))
                pending_world_event = None
                last_event_pair = None
                continue
            event_world = (_EVENT_WORLD_RE.match(line)
                           if event_history is not None and "surf=" in line
                           else None)
            if event_world:
                pending_world_event = _event_vectors(event_world)
                pending_world_event["surface_id"] = int(event_world.group(7))
                continue
            event_local = (_EVENT_LOCAL_RE.match(line)
                           if pending_world_event is not None else None)
            if event_local and pending_world_event is not None:
                local_vectors = _event_vectors(event_local)
                last_event_pair = {
                    "surface_id": pending_world_event["surface_id"],
                    "world_point": pending_world_event["point"],
                    "world_direction": pending_world_event["direction"],
                    "local_point": local_vectors["point"],
                    "local_direction": local_vectors["direction"],
                }
                last_event_pair["_world_point_precision"] = \
                    pending_world_event["point_precision"]
                last_event_pair["_world_direction_precision"] = \
                    pending_world_event["direction_precision"]
                last_event_pair["_local_point_precision"] = \
                    local_vectors["point_precision"]
                last_event_pair["_local_direction_precision"] = \
                    local_vectors["direction_precision"]
                pending_world_event = None
                continue
            header = _HEADER_RE.search(line)
            if header:
                _finalize_record(current, records, skipped)
                current = {
                    "source_line": line_number,
                    "lost_particle_number": int(header.group(1)),
                    "history_number": int(header.group(2)),
                }
                if event_history == current["history_number"]:
                    if pending_world_event is not None:
                        current["event_log"] = {
                            "surface_id": pending_world_event["surface_id"],
                            "world_point": pending_world_event["point"],
                            "world_direction": pending_world_event["direction"],
                            "_world_point_precision":
                                pending_world_event["point_precision"],
                            "_world_direction_precision":
                                pending_world_event["direction_precision"],
                        }
                    elif last_event_pair is not None:
                        current["event_log"] = dict(last_event_pair)
                event_history = None
                pending_world_event = None
                last_event_pair = None
                collecting_candidates = False
                candidate_ids_started = False
                continue
            if current is None:
                continue
            if collecting_candidates:
                if _CANDIDATE_IDS_RE.match(line):
                    current["mcnp_candidate_cell_ids"].extend(
                        int(value) for value in line.split())
                    candidate_ids_started = True
                    continue
                if candidate_ids_started:
                    collecting_candidates = False
                elif not line.strip() or line.lstrip().startswith("("):
                    continue
                else:
                    collecting_candidates = False
            match = _SURFACE_RE.search(line)
            if match and "surface_id" not in current:
                current["surface_id"] = int(match.group(1))
                continue
            match = _CURRENT_CELL_RE.search(line)
            if match and "current_cell_id" not in current:
                current["current_cell_id"] = int(match.group(1))
                continue
            match = _COORDINATES_RE.search(line)
            if match and "point" not in current:
                current["point"], current["point_precision"] = _triple(match)
                continue
            match = _DIRECTION_RE.search(line)
            if match and "direction" not in current:
                current["direction"], current["_direction_precision"] = \
                    _triple(match)
                continue
            match = _DISTANCE_RE.search(line)
            if match and "last_event_surface_id" not in current:
                current["last_event_surface_id"] = int(match.group(1))
                current["last_event_surface_distance"] = _mcnp_float(match.group(2))
                continue
            match = _CANDIDATE_HEADER_RE.search(line)
            if match and "mcnp_candidate_cell_ids" not in current:
                current["mcnp_candidate_surface_id"] = int(match.group(1))
                current["mcnp_candidate_source_cell_id"] = int(match.group(2))
                current["mcnp_candidate_cell_ids"] = []
                collecting_candidates = True
                candidate_ids_started = False
                continue
    _finalize_record(current, records, skipped)

    return {
        "schema": MCNP_LOST_PARTICLE_SCHEMA,
        "source_path": str(path),
        "record_count": len(records),
        "skipped_record_count": len(skipped),
        "records": records,
        "skipped_records": skipped,
    }


def _snap_surface_point(system: Any, surface_id: int,
                        point: Sequence[float], direction: Sequence[float],
                        precision: Sequence[float]) -> Dict[str, Any]:
    """Project a rounded MCNP point onto its surface along the trajectory."""
    try:
        native = system.surface_project_along(
            int(surface_id), tuple(point), tuple(direction))
    except ValueError:
        return {"status": "projection_error", "accepted": False,
                "point": tuple(point)}
    if native is None:
        return {"status": "no_line_intersection", "accepted": False,
                "point": tuple(point)}
    projected = tuple(native["point"])
    parameter = float(native["trajectory_parameter"])
    correction = abs(parameter)
    finite_precision = [abs(value) for value in precision if math.isfinite(value)]
    tolerance = max(4.0 * max(finite_precision, default=0.0),
                    1e-12 * max(1.0, *(abs(value) for value in point)))
    accepted = math.isfinite(correction) and correction <= tolerance
    return {
        "status": "projected" if accepted else "outside_print_precision",
        "accepted": accepted,
        "point": projected if accepted else tuple(point),
        "raw_point": tuple(point),
        "trajectory_parameter": parameter,
        "correction": correction,
        "tolerance": tolerance,
        "primitive_type": native["primitive_type"],
    }


def _transition_probe(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Choose a local boundary probe without crossing the previous event.

    MCNP's ``distance ... from the last event`` is the length already
    travelled to the lost-particle surface, not a suitable probe epsilon.
    The native transition checker tests ``probe / 8``, ``probe``, and
    ``8 * probe``.  Keep that entire local consensus interval on this side of
    the previous event when MCNP supplies a matching finite distance.
    """
    probe_distance = _MCNP_TRANSITION_PROBE_DISTANCE
    previous_event_distance = record.get("last_event_surface_distance")
    has_matching_distance = (
        record.get("last_event_surface_id") == record.get("surface_id")
        and isinstance(previous_event_distance, (int, float))
        and not isinstance(previous_event_distance, bool)
        and math.isfinite(previous_event_distance)
        and previous_event_distance > 0.0)
    bounded_by_previous_event = False
    if has_matching_distance:
        bounded_probe = float(previous_event_distance) / 8.0
        if bounded_probe < probe_distance:
            probe_distance = bounded_probe
            bounded_by_previous_event = True

    result = {
        "source": "local_boundary_consensus",
        "probe_distance": probe_distance,
        "max_probe_distance": 8.0 * probe_distance,
        "bounded_by_previous_event": bounded_by_previous_event,
    }
    if has_matching_distance:
        result["previous_event_distance_upper_bound"] = float(
            previous_event_distance)
    return result


def _recover_rounded_witness(
        analysis_api: Any, system: Any, current: Any,
        record: Mapping[str, Any], universe_id: int,
        probe: Mapping[str, Any], max_coverage_hits: int) -> Dict[str, Any]:
    """Look cheaply for an exiting witness inside MCNP's rounding envelope.

    The printed coordinates round all three axes.  Projection along the
    trajectory corrects only the normal/event error, so a point at an
    intersecting boundary can still fall just outside the reported cell in a
    tangential direction.  Test the 26 non-central samples of the printed
    coordinate box with cheap C-side projection and cell-CSG containment.
    Only one plausible candidate receives the full transition check.
    """
    raw_point = tuple(float(value) for value in record["point"])
    precision = tuple(float(value) for value in record.get(
        "point_precision", (math.nan,) * 3))
    if any(not math.isfinite(value) or value <= 0.0 for value in precision):
        return {"status": "precision_unavailable", "tested_candidate_count": 0,
                "exit_candidate_count": 0}
    half_width = tuple(0.5 * value for value in precision)
    direction = tuple(float(value) for value in record["direction"])
    norm = math.sqrt(sum(value * value for value in direction))
    if not math.isfinite(norm) or norm <= 0.0:
        return {"status": "direction_unavailable", "tested_candidate_count": 0,
                "exit_candidate_count": 0}
    unit_direction = tuple(value / norm for value in direction)
    root_node = int(current._get_info()["root_node"])
    distances = (
        float(probe["probe_distance"]) / 8.0,
        float(probe["probe_distance"]),
        float(probe["max_probe_distance"]),
    )
    offsets = sorted(
        (offset for offset in product((-1, 0, 1), repeat=3)
         if offset != (0, 0, 0)),
        key=lambda offset: (sum(value != 0 for value in offset), offset))
    projected_seen: set[Tuple[float, float, float]] = set()
    exiting: list[Tuple[Tuple[float, float, float], Tuple[int, int, int]]] = []
    tested = 0
    for offset in offsets:
        sample = tuple(
            raw_point[axis] + offset[axis] * half_width[axis]
            for axis in range(3))
        try:
            native = system.surface_project_along(
                int(record["surface_id"]), sample, direction)
        except ValueError:
            continue
        if native is None:
            continue
        projected = tuple(float(value) for value in native["point"])
        envelope_tolerance = 1e-12 * max(
            1.0, *(abs(value) for value in raw_point))
        if any(abs(projected[axis] - raw_point[axis]) >
               half_width[axis] + envelope_tolerance for axis in range(3)):
            continue
        if projected in projected_seen:
            continue
        projected_seen.add(projected)
        tested += 1
        expected_at_distance = []
        for distance in distances:
            before = tuple(projected[axis] - distance * unit_direction[axis]
                           for axis in range(3))
            after = tuple(projected[axis] + distance * unit_direction[axis]
                          for axis in range(3))
            expected_at_distance.append(
                system.point_inside(root_node, *before) and
                not system.point_inside(root_node, *after))
        if any(first and second for first, second in zip(
                expected_at_distance, expected_at_distance[1:])):
            exiting.append((projected, offset))

    result: Dict[str, Any] = {
        "status": "candidate_found" if exiting else "no_candidate",
        "tested_candidate_count": tested,
        "exit_candidate_count": len(exiting),
    }
    if not exiting:
        return result
    selected, offset = exiting[0]
    transition = analysis_api.check_transition(
        universe=universe_id, current_cell=int(record["current_cell_id"]),
        surface=int(record["surface_id"]), point=selected,
        direction=direction, probe_distance=float(probe["probe_distance"]),
        max_probe_distance=float(probe["max_probe_distance"]),
        max_coverage_hits=max_coverage_hits)
    result.update(
        selected_point=selected,
        selected_rounding_offset=offset,
        transition_kind=transition["kind"],
        after_cell_id=transition["after_cell_id"],
        complete=transition["complete"],
    )
    return result


def _analysis_group_key(item: Mapping[str, Any]) -> Tuple[Any, ...]:
    transition = item.get("transition") or {}
    diagnosis = item.get("diagnosis") or {}
    return (
        item.get("analysis_status"), diagnosis.get("kind"),
        diagnosis.get("subtype"), item.get("universe_id"),
        item.get("current_cell_id"), item.get("surface_id"),
        transition.get("kind"), transition.get("after_cell_id", -1),
        transition.get("primary_surface_id", -1),
    )


def _group_analysis(items: Iterable[Mapping[str, Any]]) -> list[dict]:
    groups: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for item in items:
        key = _analysis_group_key(item)
        group = groups.get(key)
        if group is None:
            transition = item.get("transition") or {}
            diagnosis = item.get("diagnosis") or {}
            group = {
                "group_index": len(groups),
                "analysis_status": item.get("analysis_status"),
                "diagnosis_kind": diagnosis.get("kind"),
                "diagnosis_subtype": diagnosis.get("subtype"),
                "geometry_error": diagnosis.get("geometry_error"),
                "kind": transition.get("kind", item.get("analysis_status")),
                "universe_id": item.get("universe_id"),
                "current_cell_id": item.get("current_cell_id"),
                "surface_id": item.get("surface_id"),
                "after_cell_id": transition.get("after_cell_id", -1),
                "primary_surface_id": transition.get("primary_surface_id", -1),
                "record_indices": [],
                "history_numbers": [],
                "representative_record_index": item["record_index"],
                "candidate_relationship_counts": {},
                "occurrence_status_counts": {},
            }
            groups[key] = group
        group["record_indices"].append(item["record_index"])
        group["history_numbers"].append(item["history_number"])
        relationship = (item.get("candidate_comparison") or {}).get(
            "relationship", "not_reported")
        relationship_counts = group["candidate_relationship_counts"]
        relationship_counts[relationship] = relationship_counts.get(
            relationship, 0) + 1
        occurrence_status = (item.get("occurrence_reconstruction") or {}).get(
            "status", "not_available")
        occurrence_counts = group["occurrence_status_counts"]
        occurrence_counts[occurrence_status] = occurrence_counts.get(
            occurrence_status, 0) + 1
    result = list(groups.values())
    for group in result:
        group["record_count"] = len(group["record_indices"])
        group["history_numbers"].sort()
    result.sort(key=lambda group: (-group["record_count"], group["group_index"]))
    return result


def _diagnose_analysis(item: Mapping[str, Any]) -> Dict[str, Any]:
    """Interpret transition evidence without promoting uncertain receipts."""
    status = item.get("analysis_status")
    if status and status.startswith("model_mismatch_"):
        return {"kind": "model_mismatch", "subtype": status,
                "geometry_error": None}
    if status != "analyzed":
        return {"kind": "inconclusive", "subtype": status,
                "geometry_error": None}

    projection = item.get("surface_projection") or {}
    projection_status = projection.get("status")
    if projection_status != "projected" or not projection.get("accepted", False):
        return {
            "kind": "insufficient_print_precision",
            "subtype": projection_status or "projection_unavailable",
            "geometry_error": None,
        }

    transition = item.get("transition") or {}
    transition_kind = transition.get("kind")
    if transition_kind in {
            "gap", "overlap", "undefined_fill", "missing_neighbor",
            "non_adjacent_transition"}:
        return {"kind": "confirmed_geometry_error",
                "subtype": transition_kind, "geometry_error": True}
    if transition_kind in {"valid", "surface_chain_corner"}:
        return {"kind": "consistent_transition",
                "subtype": transition_kind, "geometry_error": False}
    if transition_kind == "ambiguous_boundary":
        before = bool(transition.get("current_before_contains"))
        after = bool(transition.get("current_after_contains"))
        if not before and not after:
            subtype = "reported_cell_contains_neither_side"
        elif before and after:
            subtype = "reported_surface_not_active_at_witness"
        elif not before and after:
            subtype = "direction_enters_reported_cell"
        else:
            subtype = "boundary_evidence_not_stable"
        return {"kind": "reported_state_mismatch", "subtype": subtype,
                "geometry_error": None}
    return {"kind": "inconclusive",
            "subtype": transition_kind or "missing_transition",
            "geometry_error": None}


def _compare_surface_candidates(system: Any, record: Mapping[str, Any],
                                universe_id: int) -> Optional[Dict[str, Any]]:
    """Compare MCNP's attempted cells with the exact surface reverse index."""
    reported = record.get("mcnp_candidate_cell_ids")
    if reported is None:
        return None
    current_cell_id = int(record["current_cell_id"])
    model_ids = sorted({
        int(reference["cell_id"])
        for reference in system.surface_cell_references(
            int(record["surface_id"]))
        if int(reference["universe_id"]) == universe_id
        and int(reference["cell_id"]) != current_cell_id
    })
    reported_ids = sorted(set(int(value) for value in reported))
    reported_set = set(reported_ids)
    model_set = set(model_ids)
    shared = sorted(reported_set & model_set)
    if shared:
        relationship = "shared_exact_surface_candidates"
    elif reported_ids and model_ids:
        relationship = "disjoint_candidates"
    elif reported_ids:
        relationship = "mcnp_candidates_only"
    elif model_ids:
        relationship = "model_candidates_only"
    else:
        relationship = "no_candidates"
    return {
        "relationship": relationship,
        "mcnp_cell_ids": reported_ids,
        "model_exact_surface_cell_ids": model_ids,
        "shared_cell_ids": shared,
        "mcnp_only_cell_ids": sorted(reported_set - model_set),
        "model_only_cell_ids": sorted(model_set - reported_set),
    }


def _surface_context(system: Any, record: Mapping[str, Any],
                     universe_id: int) -> Dict[str, Any]:
    """Capture indexed ownership evidence for the reported surface.

    This is deliberately an index lookup rather than another containment or
    coverage query. It lets report consumers explain whether candidate cells
    really use the surface, with which sense, and in which universe.
    """
    surface_id = int(record["surface_id"])
    references = [
        {
            "cell_id": int(reference["cell_id"]),
            "universe_id": int(reference["universe_id"]),
            "sense": int(reference["sense"]),
        }
        for reference in system.surface_cell_references(surface_id)
    ]
    references.sort(key=lambda item: (
        item["universe_id"], item["cell_id"], item["sense"]))
    return {
        "surface_id": surface_id,
        "active_universe_id": int(universe_id),
        "same_universe_references": [
            reference for reference in references
            if reference["universe_id"] == universe_id
        ],
        "other_universe_references": [
            reference for reference in references
            if reference["universe_id"] != universe_id
        ],
    }


def _affine_point(matrix: Sequence[float],
                  point: Sequence[float]) -> Tuple[float, float, float]:
    return tuple(
        sum(matrix[4 * row + axis] * point[axis] for axis in range(3)) +
        matrix[4 * row + 3]
        for row in range(3))


def _affine_direction(matrix: Sequence[float],
                      direction: Sequence[float]) -> Tuple[float, float, float]:
    return tuple(
        sum(matrix[4 * row + axis] * direction[axis] for axis in range(3))
        for row in range(3))


def _structural_occurrence_key(path: Mapping[str, Any]) -> Tuple[Any, ...]:
    lattice = tuple(
        (int(step["lattice_cell_index"]), int(step["fill_universe"]),
         tuple(int(value) for value in step["ijk"]),
         int(step["linear_index"]))
        for step in path["lattice_steps"])
    return (
        int(path["cell_index"]), int(path["universe_id"]), int(path["depth"]),
        tuple(int(value) for value in path["ancestor_cell_indices"]),
        tuple(int(value) for value in path["ancestor_universe_ids"]),
        lattice,
    )


def _prepare_event_occurrence(record: Mapping[str, Any],
                              probe: Mapping[str, Any]
                              ) -> Tuple[Optional[Dict[str, Any]],
                                         Optional[Dict[str, Any]]]:
    """Prepare one rounded event envelope or return its immediate result."""
    event = record.get("event_log")
    if not isinstance(event, Mapping):
        return None, None
    if event.get("surface_id") != record.get("surface_id"):
        return ({"status": "event_surface_mismatch", "tested_point_count": 0,
                 "matching_occurrence_count": 0}, None)

    world_point = tuple(float(value) for value in event["world_point"])
    world_direction = tuple(float(value) for value in event["world_direction"])
    world_precision = tuple(float(value) for value in event.get(
        "_world_point_precision", (math.nan,) * 3))
    if any(not math.isfinite(value) or value <= 0.0
           for value in world_precision):
        return ({"status": "world_precision_unavailable",
                 "tested_point_count": 0, "matching_occurrence_count": 0},
                None)
    direction_norm = math.sqrt(sum(value * value for value in world_direction))
    if not math.isfinite(direction_norm) or direction_norm <= 0.0:
        return ({"status": "world_direction_unavailable",
                 "tested_point_count": 0, "matching_occurrence_count": 0},
                None)
    unit_direction = tuple(value / direction_norm for value in world_direction)
    half_width = tuple(0.5 * value for value in world_precision)
    offsets = [(0, 0, 0)] + sorted(
        (offset for offset in product((-1, 0, 1), repeat=3)
         if offset != (0, 0, 0)),
        key=lambda offset: (sum(value != 0 for value in offset), offset))
    backoff = float(probe["max_probe_distance"])
    points = [
        tuple(
            world_point[axis] + offset[axis] * half_width[axis] -
            backoff * unit_direction[axis]
            for axis in range(3))
        for offset in offsets]
    return None, {
        "event": event,
        "world_point": world_point,
        "world_direction": world_direction,
        "world_precision": world_precision,
        "half_width": half_width,
        "points": points,
    }


def _finish_event_occurrence(system: Any, record: Mapping[str, Any],
                             universe_id: int, prepared: Mapping[str, Any],
                             resolution: Mapping[str, Any]) -> Dict[str, Any]:
    """Combine grouped containment evidence with coordinate-frame evidence."""
    event = prepared["event"]
    world_point = prepared["world_point"]
    world_direction = prepared["world_direction"]
    world_precision = prepared["world_precision"]
    half_width = prepared["half_width"]
    paths: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    path = resolution.get("path")
    if path is not None:
        paths[_structural_occurrence_key(path)] = path
    multiple_at_point = resolution.get("status") == "multiple"

    base = {
        "tested_point_count": int(resolution["tested_point_count"]),
        "matching_occurrence_count": int(
            resolution["matching_occurrence_count"]),
    }
    if not paths:
        if multiple_at_point:
            return dict(base, status="ambiguous_occurrence")
        local_point = tuple(float(value) for value in record["point"])
        local_direction = tuple(float(value) for value in record["direction"])
        world_direction_precision = tuple(float(value) for value in event.get(
            "_world_direction_precision", (math.nan,) * 3))
        local_precision = tuple(float(value) for value in record.get(
            "point_precision", (math.nan,) * 3))
        local_direction_precision = tuple(float(value) for value in record.get(
            "_direction_precision", (math.nan,) * 3))
        precision_vectors = (
            world_precision, world_direction_precision,
            local_precision, local_direction_precision)
        if all(math.isfinite(value) and value > 0.0
               for values in precision_vectors for value in values):
            transform_result = system \
                .volume_path_resolve_cell_from_transform_evidence(
                    int(record["current_cell_id"]), universe_id,
                    world_point, world_direction, local_point, local_direction,
                    world_precision, world_direction_precision,
                    local_precision, local_direction_precision)
            if transform_result["status"] == "multiple":
                return dict(base, status="ambiguous_occurrence",
                            matching_occurrence_count=2,
                            resolution_evidence="transform_evidence")
            if transform_result["status"] == "unique":
                paths[_structural_occurrence_key(transform_result["path"])] = \
                    transform_result["path"]
                base["matching_occurrence_count"] = 1
                base["resolution_evidence"] = "transform_evidence"
        if not paths:
            return dict(base, status="reported_cell_not_recovered")
    else:
        base["resolution_evidence"] = "containment"
    if multiple_at_point or len(paths) > 1:
        return dict(base, status="ambiguous_occurrence")

    path = next(iter(paths.values()))
    matrix = tuple(float(value) for value in path["world_to_local"])
    model_local_point = _affine_point(matrix, world_point)
    model_local_direction = _affine_direction(matrix, world_direction)
    local_point = tuple(float(value) for value in record["point"])
    local_direction = tuple(float(value) for value in record["direction"])
    local_precision = tuple(float(value) for value in record.get(
        "point_precision", (math.nan,) * 3))
    world_direction_precision = tuple(float(value) for value in event.get(
        "_world_direction_precision", (math.nan,) * 3))
    local_direction_precision = tuple(float(value) for value in record.get(
        "_direction_precision", (math.nan,) * 3))
    point_delta = tuple(model_local_point[axis] - local_point[axis]
                        for axis in range(3))
    direction_delta = tuple(model_local_direction[axis] - local_direction[axis]
                            for axis in range(3))
    point_tolerance = tuple(
        sum(abs(matrix[4 * row + axis]) * half_width[axis]
            for axis in range(3)) +
        0.5 * local_precision[row] +
        1e-12 * max(1.0, abs(local_point[row]))
        for row in range(3))
    direction_tolerance = tuple(
        sum(abs(matrix[4 * row + axis]) *
            0.5 * world_direction_precision[axis] for axis in range(3)) +
        0.5 * local_direction_precision[row] + 1e-12
        for row in range(3))
    point_matches = all(abs(point_delta[axis]) <= point_tolerance[axis]
                        for axis in range(3))
    direction_matches = all(
        abs(direction_delta[axis]) <= direction_tolerance[axis]
        for axis in range(3))
    ancestor_cell_ids = [
        int(system.get_cell_by_index(int(index))["cell_id"])
        for index in path["ancestor_cell_indices"]]
    return dict(
        base,
        status=("resolved_consistent" if point_matches and direction_matches
                else "resolved_coordinate_mismatch"),
        depth=int(path["depth"]),
        ancestor_cell_ids=ancestor_cell_ids,
        ancestor_universe_ids=[
            int(value) for value in path["ancestor_universe_ids"]],
        lattice_steps=[dict(step) for step in path["lattice_steps"]],
        model_local_point=model_local_point,
        model_local_direction=model_local_direction,
        local_point_delta=point_delta,
        local_direction_delta=direction_delta,
        point_matches=point_matches,
        direction_matches=direction_matches)


def _resolve_event_occurrences(
        system: Any,
        requests: Sequence[Tuple[int, Mapping[str, Any], int,
                                 Mapping[str, Any]]], *,
        workers: int, max_parallel_scratch_bytes: int
        ) -> Dict[int, Optional[Dict[str, Any]]]:
    """Resolve every eligible event envelope in one bounded native batch."""
    resolved: Dict[int, Optional[Dict[str, Any]]] = {}
    prepared_requests = []
    point_sets = []
    for record_index, record, universe_id, probe in requests:
        immediate, prepared = _prepare_event_occurrence(record, probe)
        if prepared is None:
            resolved[record_index] = immediate
            continue
        prepared_requests.append(
            (record_index, record, universe_id, prepared))
        point_sets.append((prepared["points"],
                           int(record["current_cell_id"]), universe_id))

    if not point_sets:
        return resolved
    native = system.volume_path_resolve_cell_point_sets(
        point_sets, requested_workers=workers,
        max_parallel_scratch_bytes=max_parallel_scratch_bytes)
    native_results = native["results"]
    if len(native_results) != len(prepared_requests):
        raise RuntimeError("native occurrence batch returned the wrong size")
    for request, resolution in zip(prepared_requests, native_results):
        record_index, record, universe_id, prepared = request
        resolved[record_index] = _finish_event_occurrence(
            system, record, universe_id, prepared, resolution)
    return resolved


def analyze_mcnp_lost_particles(analysis_api: Any,
                                source: str | Path | Mapping[str, Any], *,
                                max_coverage_hits: int = 256,
                                workers: int = 0,
                                max_parallel_scratch_bytes: int = 64 * 1024 * 1024
                                ) -> Dict[str, Any]:
    """Run focused local transition diagnostics for parsed MCNP loss records.

    Occurrence reconstruction is submitted as one bounded native batch.
    ``workers=0`` uses the parallel backend maximum; use ``workers=1`` for
    explicitly serial execution.
    """
    if isinstance(source, (str, Path)):
        parsed = read_mcnp_lost_particles(source)
    elif isinstance(source, Mapping):
        parsed = dict(source)
        if parsed.get("schema") != MCNP_LOST_PARTICLE_SCHEMA:
            raise ValueError("source is not an MCNP lost-particle report")
    else:
        raise TypeError("source must be an outp path or parsed lost-particle report")
    if isinstance(max_coverage_hits, bool) or not isinstance(max_coverage_hits, int):
        raise TypeError("max_coverage_hits must be an integer")
    if not 1 <= max_coverage_hits <= 16384:
        raise ValueError("max_coverage_hits must be between 1 and 16384")
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError("workers must be an integer")
    if workers < 0:
        raise ValueError("workers must be non-negative")
    if (isinstance(max_parallel_scratch_bytes, bool) or
            not isinstance(max_parallel_scratch_bytes, int)):
        raise TypeError("max_parallel_scratch_bytes must be an integer")
    if max_parallel_scratch_bytes < 0:
        raise ValueError("max_parallel_scratch_bytes must be non-negative")

    model = analysis_api._model
    model._ensure_query_caches()
    analyzed: list[dict] = []
    occurrence_requests = []
    surface_contexts: Dict[Tuple[int, int], Dict[str, Any]] = {}
    statuses: Counter[str] = Counter()
    for record in parsed.get("records", ()):
        item = dict(record)
        item["coordinate_frame"] = "universe_local"
        try:
            current = model.get_cell(int(record["current_cell_id"]))
        except KeyError:
            item.update(analysis_status="model_mismatch_missing_current_cell",
                        universe_id=None, transition=None)
            item["diagnosis"] = _diagnose_analysis(item)
            statuses[item["analysis_status"]] += 1
            analyzed.append(item)
            continue
        universe_id = current.universe
        item["universe_id"] = universe_id
        if model._sys.surface_find(int(record["surface_id"])) is None:
            item.update(analysis_status="model_mismatch_missing_surface",
                        transition=None)
            item["diagnosis"] = _diagnose_analysis(item)
            statuses[item["analysis_status"]] += 1
            analyzed.append(item)
            continue

        surface_context_key = (int(record["surface_id"]), universe_id)
        if surface_context_key not in surface_contexts:
            surface_contexts[surface_context_key] = _surface_context(
                model._sys, record, universe_id)
        item["surface_context"] = surface_contexts[surface_context_key]
        candidate_comparison = _compare_surface_candidates(
            model._sys, record, universe_id)
        if candidate_comparison is not None:
            item["candidate_comparison"] = candidate_comparison

        probe = _transition_probe(record)
        occurrence_requests.append(
            (len(analyzed), record, universe_id, probe))

        projection = _snap_surface_point(
            model._sys, int(record["surface_id"]), record["point"],
            record["direction"], record.get("point_precision", (math.nan,) * 3))
        item.pop("point_precision", None)
        item.pop("_direction_precision", None)
        item["surface_projection"] = projection
        transition_kwargs: Dict[str, Any] = {
            "max_coverage_hits": max_coverage_hits,
            "probe_distance": probe["probe_distance"],
            "max_probe_distance": probe["max_probe_distance"],
        }
        item["transition_probe"] = probe
        try:
            transition = analysis_api.check_transition(
                universe=universe_id, current_cell=int(record["current_cell_id"]),
                surface=int(record["surface_id"]), point=projection["point"],
                direction=record["direction"], **transition_kwargs)
        except (RuntimeError, ValueError) as exc:
            item.update(analysis_status="analysis_error", transition=None,
                        analysis_error=str(exc))
        else:
            item.update(analysis_status="analyzed", transition=transition)
        item["diagnosis"] = _diagnose_analysis(item)
        if item["diagnosis"]["kind"] == "reported_state_mismatch":
            recovery = _recover_rounded_witness(
                analysis_api, model._sys, current, record, universe_id,
                probe, max_coverage_hits)
            item["rounding_recovery"] = recovery
            if recovery["status"] == "candidate_found":
                item["diagnosis"] = {
                    "kind": "receipt_rounding_sensitive",
                    "subtype": recovery["transition_kind"],
                    "geometry_error": None,
                }
        statuses[item["analysis_status"]] += 1
        analyzed.append(item)

    occurrences = _resolve_event_occurrences(
        model._sys, occurrence_requests, workers=workers,
        max_parallel_scratch_bytes=max_parallel_scratch_bytes)
    for record_index, occurrence in occurrences.items():
        if occurrence is None:
            continue
        analyzed[record_index]["occurrence_reconstruction"] = occurrence
        analyzed[record_index]["event_log"] = {
            key: value
            for key, value in analyzed[record_index]["event_log"].items()
            if not key.startswith("_")}

    groups = _group_analysis(analyzed)
    transition_counts = Counter(
        item["transition"]["kind"] for item in analyzed
        if item.get("transition") is not None)
    diagnosis_counts = Counter(
        item["diagnosis"]["kind"] for item in analyzed)
    candidate_relationship_counts = Counter(
        (item.get("candidate_comparison") or {}).get(
            "relationship", "not_reported") for item in analyzed)
    occurrence_status_counts = Counter(
        (item.get("occurrence_reconstruction") or {}).get(
            "status", "not_available") for item in analyzed)
    return {
        "schema": MCNP_LOST_PARTICLE_ANALYSIS_SCHEMA,
        "source": {
            "path": parsed.get("source_path"),
            "record_count": int(parsed.get("record_count", 0)),
            "skipped_record_count": int(parsed.get("skipped_record_count", 0)),
        },
        "records": analyzed,
        "groups": groups,
        "summary": {
            "record_count": len(analyzed),
            "group_count": len(groups),
            "analysis_status_counts": dict(sorted(statuses.items())),
            "transition_kind_counts": dict(sorted(transition_counts.items())),
            "diagnosis_kind_counts": dict(sorted(diagnosis_counts.items())),
            "confirmed_geometry_error_count": diagnosis_counts.get(
                "confirmed_geometry_error", 0),
            "candidate_relationship_counts": dict(sorted(
                candidate_relationship_counts.items())),
            "occurrence_status_counts": dict(sorted(
                occurrence_status_counts.items())),
        },
    }
