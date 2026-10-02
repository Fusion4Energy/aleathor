# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Bounded native slice error pages and presentation data."""

from __future__ import annotations

from math import acos, atan2, ceil, cos, isfinite, pi, sin, sqrt, ulp
from typing import Any, Dict, Optional


def _bounds(value, name):
    try:
        bounds = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain four finite bounds") from exc
    if (len(bounds) != 4 or not all(isfinite(item) for item in bounds) or
            bounds[0] >= bounds[1] or bounds[2] >= bounds[3]):
        raise ValueError(f"{name} must contain (u_min, u_max, v_min, v_max)")
    return bounds


class SliceErrorScan:
    """Retain one native query while publishing bounded, independent pages.

    The native query ID only identifies pages in this process. Reports are
    snapshots for display and export, not cross-process continuation tokens.
    """

    def __init__(self, system, origin, normal, up, view_bounds,
                 required_bounds, *, tile_columns=1, tile_rows=1,
                 options=None, max_index_bytes=0, max_pages=4096,
                 max_retained_records=20000, workers=0,
                 max_parallel_scratch_bytes=0, filter_boundary_overlaps=False):
        self.view_bounds = _bounds(view_bounds, "view_bounds")
        self.required_bounds = _bounds(required_bounds, "required_bounds")
        self.tile_columns = int(tile_columns)
        self.tile_rows = int(tile_rows)
        self.max_retained_records = int(max_retained_records)
        self._boundary_grid = (getattr(system, "find_cells_grid", None)
                               if filter_boundary_overlaps else None)
        self._plane = (origin, normal, up)
        if isinstance(workers, bool) or not isinstance(workers, int):
            raise TypeError("workers must be an integer")
        if (isinstance(max_parallel_scratch_bytes, bool) or
                not isinstance(max_parallel_scratch_bytes, int)):
            raise TypeError("max_parallel_scratch_bytes must be an integer")
        if workers < 0 or max_parallel_scratch_bytes < 0:
            raise ValueError("parallel limits must be non-negative")
        self.workers = workers
        self.max_parallel_scratch_bytes = max_parallel_scratch_bytes
        if (self.tile_columns < 1 or self.tile_rows < 1 or
                self.tile_columns * self.tile_rows > int(max_pages) or
                self.max_retained_records < 0):
            raise ValueError("slice error page or retained-record limit exceeded")
        factory = getattr(system, "slice_error_query", None)
        if factory is None:
            raise RuntimeError("pyalea must provide System.slice_error_query")
        self._query = factory(
            origin, normal, up, self.view_bounds, self.required_bounds,
            tile_columns=self.tile_columns, tile_rows=self.tile_rows,
            options=options, max_index_bytes=max_index_bytes)
        self.page_count = self._query.page_count
        self._query_id = None
        self._geometry_generation = None
        self._boundary_analysis_policy_version = None
        self._close_crossing_relative_tolerance = None
        self._receipts: Dict[int, Dict[str, Any]] = {}
        self._pages: Dict[int, Dict[str, Any]] = {}
        self._retained_records = 0
        self._omitted_by_page: Dict[int, int] = {}
        self._defect_intervals_by_page: Dict[int, int] = {}
        self._defect_regions_by_page: Dict[int, int] = {}
        self._unresolved_regions_by_page: Dict[int, int] = {}
        self._gap_witnesses_by_page: Dict[int, int] = {}
        self._overlap_witnesses_by_page: Dict[int, int] = {}
        self._failures: Dict[int, str] = {}
        self._parallel_batch_count = 0
        self._peak_parallel_workers = 1
        self._peak_parallel_scratch_bytes = 0
        self._last_batch_stats: Optional[Dict[str, int]] = None

    def _validate_page_index(self, index: int) -> None:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("page index must be an integer")
        if not 0 <= index < self.page_count:
            raise IndexError("slice error page index out of range")

    def run_page(self, index: int) -> Dict[str, Any]:
        if self._query is None:
            raise RuntimeError("slice error scan is closed")
        self._validate_page_index(index)
        try:
            page = self._query.run_page(index)
        except (KeyboardInterrupt, Exception) as exc:
            self._drop_page(index)
            self._failures[index] = str(exc) or type(exc).__name__
            raise
        self._accept_page(index, page)
        return page

    def _accept_page(self, index: int, page: Dict[str, Any]) -> None:
        self._drop_page(index)
        page = self._filter_boundary_witnesses(page)
        receipt = page["receipt"]
        if receipt["page_index"] != index:
            raise RuntimeError("native page ordinal does not match request")
        query_id = receipt["query_id"]
        if self._query_id is None:
            self._query_id = query_id
        elif query_id != self._query_id:
            raise RuntimeError("native query identity changed during scan")
        geometry_generation = receipt["geometry_generation"]
        if self._geometry_generation is None:
            self._geometry_generation = geometry_generation
        elif geometry_generation != self._geometry_generation:
            raise RuntimeError("geometry changed during slice error scan")
        policy_version = receipt.get("boundary_analysis_policy_version")
        if self._boundary_analysis_policy_version is None:
            self._boundary_analysis_policy_version = policy_version
        elif policy_version != self._boundary_analysis_policy_version:
            raise RuntimeError("boundary analysis policy changed during scan")
        relative_tolerance = receipt.get(
            "close_crossing_relative_tolerance")
        if self._close_crossing_relative_tolerance is None:
            self._close_crossing_relative_tolerance = relative_tolerance
        elif relative_tolerance != self._close_crossing_relative_tolerance:
            raise RuntimeError("close-crossing tolerance changed during scan")
        count = sum(len(page.get(key, ())) for key in
                    ("intervals", "circles", "regions", "context_findings",
                     "witnesses"))
        self._defect_intervals_by_page[index] = sum(
            any(interval[side] in ("gap", "overlap") for side in
                ("negative_side_kind", "positive_side_kind"))
            for interval in page["intervals"])
        self._defect_regions_by_page[index] = sum(
            region.get("kind") in ("gap", "overlap")
            for region in page["regions"])
        self._unresolved_regions_by_page[index] = sum(
            region.get("kind") == "unresolved"
            for region in page["regions"])
        self._gap_witnesses_by_page[index] = int(
            receipt.get("confirmed_gap_witness_count", 0))
        self._overlap_witnesses_by_page[index] = int(
            receipt.get("confirmed_overlap_witness_count", 0)) - int(
                page.get("boundary_only_overlap_count", 0))
        if self._retained_records + count <= self.max_retained_records:
            retained = page
            self._retained_records += count
        else:
            retained = {
                "receipt": receipt, "intervals": [], "circles": [], "regions": [],
                "context_findings": [], "witnesses": [],
                "unresolved": page["unresolved"]}
            self._omitted_by_page[index] = count
        self._pages[index] = retained
        self._receipts[index] = receipt
        self._failures.pop(index, None)

    def _filter_boundary_witnesses(self, page):
        """Use libalea's exact-grid ambiguity filter for point-only claims.

        Preserve the native receipt and witnesses for export. Suppressed
        points are annotated; interval and region evidence is untouched.
        Both local scales must resolve to unique ownership before hiding a
        point. Errors or ambiguous samples conservatively retain it.
        """
        if self._boundary_grid is None:
            return page
        span = min((self.required_bounds[1] - self.required_bounds[0]) / self.tile_columns,
                   (self.required_bounds[3] - self.required_bounds[2]) / self.tile_rows)
        witnesses = []
        suppressed = 0
        for witness in page.get("witnesses", ()):
            if witness.get("kind") == "overlap" and witness.get("uv") is not None:
                u, v = witness["uv"]
                radius = max(span * 1e-6, 64 * ulp(max(abs(u), abs(v), 1.0)))
                try:
                    unique = True
                    for scale in (1.0, 0.01):
                        step = max(radius * scale, 8 * ulp(max(abs(u), abs(v), 1.0)))
                        grid = self._boundary_grid(
                            *self._plane, u - step, u + step, v - step, v + step,
                            1, 1, universe_depth=int(witness.get("target_depth", -1)),
                            error_mode="full")
                        if int(grid["coverage"][0]) != 1 or int(grid["errors"][0]) != 0:
                            unique = False
                            break
                    if unique:
                        witness = dict(witness, visualization_status="boundary_only")
                        suppressed += 1
                except (RuntimeError, ValueError, TypeError, KeyError):
                    pass
            witnesses.append(witness)
        return dict(page, witnesses=witnesses, boundary_only_overlap_count=suppressed)

    def run_pages(self, indices, *, workers=None,
                  max_parallel_scratch_bytes=None) -> Dict[str, Any]:
        """Run independent pages in a native, memory-bounded batch.

        Callers choose an explicit, bounded batch because retained output is
        separate from the scratch ceiling. A zero scratch budget forces serial
        execution. Older pyalea builds fall back to serial ``run_page`` calls
        while preserving the same result shape.
        """
        if self._query is None:
            raise RuntimeError("slice error scan is closed")
        try:
            page_indices = list(indices)
        except TypeError as exc:
            raise TypeError("page indices must be an iterable") from exc
        for index in page_indices:
            self._validate_page_index(index)
        if len(set(page_indices)) != len(page_indices):
            raise ValueError("page indices must be unique")
        requested_workers = self.workers if workers is None else workers
        scratch_bytes = (self.max_parallel_scratch_bytes
                         if max_parallel_scratch_bytes is None else
                         max_parallel_scratch_bytes)
        if (isinstance(requested_workers, bool) or
                not isinstance(requested_workers, int)):
            raise TypeError("workers must be an integer")
        if (isinstance(scratch_bytes, bool) or
                not isinstance(scratch_bytes, int)):
            raise TypeError("max_parallel_scratch_bytes must be an integer")
        if requested_workers < 0 or scratch_bytes < 0:
            raise ValueError("parallel limits must be non-negative")

        native_run_pages = getattr(self._query, "run_pages", None)
        try:
            if native_run_pages is not None:
                for index in page_indices:
                    self._drop_page(index)
                batch = native_run_pages(
                    page_indices, workers=requested_workers,
                    max_parallel_scratch_bytes=scratch_bytes)
                pages = list(batch["pages"])
                stats = dict(batch["stats"])
                if len(pages) != len(page_indices):
                    raise RuntimeError("native page batch returned the wrong size")
                for index, page in zip(page_indices, pages):
                    self._accept_page(index, page)
            else:
                pages = [self.run_page(index) for index in page_indices]
                stats = {
                    "page_count": len(page_indices),
                    "completed_page_count": len(pages),
                    "requested_workers": requested_workers,
                    "actual_workers": 1 if page_indices else 0,
                    "reserved_scratch_bytes_per_worker": 0,
                    "reserved_parallel_scratch_bytes": 0,
                }
        except (KeyboardInterrupt, Exception) as exc:
            message = str(exc) or type(exc).__name__
            for index in page_indices:
                if index not in self._receipts:
                    self._failures[index] = message
            raise
        self._last_batch_stats = stats
        self._parallel_batch_count += int(bool(page_indices))
        self._peak_parallel_workers = max(
            self._peak_parallel_workers, int(stats["actual_workers"]))
        self._peak_parallel_scratch_bytes = max(
            self._peak_parallel_scratch_bytes,
            int(stats["reserved_parallel_scratch_bytes"]))
        return {"pages": pages, "stats": stats}

    def _drop_page(self, index: int) -> None:
        previous = self._pages.pop(index, None)
        if previous is not None:
            self._retained_records -= sum(
                len(previous.get(key, ())) for key in
                ("intervals", "circles", "regions", "context_findings",
                 "witnesses"))
        self._receipts.pop(index, None)
        self._omitted_by_page.pop(index, None)
        self._defect_intervals_by_page.pop(index, None)
        self._defect_regions_by_page.pop(index, None)
        self._unresolved_regions_by_page.pop(index, None)
        self._gap_witnesses_by_page.pop(index, None)
        self._overlap_witnesses_by_page.pop(index, None)

    def report(self) -> Dict[str, Any]:
        receipts = [self._receipts[index] for index in sorted(self._receipts)]
        finished = len(receipts) == self.page_count
        classified = finished and all(
            item["requested_work_complete"] and item["scope_classified"] and
            item["output_complete"] for item in receipts)
        defects = sum(self._defect_regions_by_page.values())
        unresolved_regions = sum(self._unresolved_regions_by_page.values())
        gap_witnesses = sum(self._gap_witnesses_by_page.values())
        overlap_witnesses = sum(self._overlap_witnesses_by_page.values())
        defect_circles = sum(int(item.get("verified_circle_count", 0))
                             for item in receipts)
        defect_intervals = sum(self._defect_intervals_by_page.values())
        unresolved_pages = sum(not item["scope_classified"] for item in receipts)
        close_crossing_observations = sum(int(item.get(
            "close_crossing_observations", 0)) for item in receipts)
        symbolic_one_sided_intervals = sum(int(item.get(
            "symbolic_one_sided_intervals", 0)) for item in receipts)
        numerical_small_probes = sum(int(item.get(
            "numerical_unsafe_probe_intervals", 0)) for item in receipts)
        numerical_unrepresentable_probes = sum(int(item.get(
            "numerical_unrepresentable_probe_intervals", 0))
            for item in receipts)
        numerical_inconsistent_probes = sum(int(item.get(
            "numerical_inconsistent_probe_intervals", 0))
            for item in receipts)
        omitted = sum(self._omitted_by_page.values())
        return {
            "view_bounds": self.view_bounds,
            "required_bounds": self.required_bounds,
            "tile_columns": self.tile_columns,
            "tile_rows": self.tile_rows,
            "page_count": self.page_count,
            "query_id": self._query_id,
            "geometry_generation": self._geometry_generation,
            "boundary_analysis_policy_version":
                self._boundary_analysis_policy_version,
            "close_crossing_relative_tolerance":
                self._close_crossing_relative_tolerance,
            "pages": [self._pages[index] for index in sorted(self._pages)],
            "completed_page_indices": sorted(self._receipts),
            "failed_pages": dict(self._failures),
            "finished": finished,
            "scope_classified": classified,
            "certified_clean": (classified and defects == 0 and
                                defect_circles == 0 and defect_intervals == 0 and
                                gap_witnesses == 0 and overlap_witnesses == 0),
            "defect_region_count": defects,
            "unresolved_region_count": unresolved_regions,
            "confirmed_gap_witness_count": gap_witnesses,
            "confirmed_overlap_witness_count": overlap_witnesses,
            "interior_probe_count": sum(int(item.get(
                "interior_probe_count", 0)) for item in receipts),
            "confirmation_attempt_count": sum(int(item.get(
                "confirmation_attempt_count", 0)) for item in receipts),
            "confirmation_failure_count": sum(int(item.get(
                "confirmation_failure_count", 0)) for item in receipts),
            "confirmation_seconds": sum(float(item.get(
                "confirmation_seconds", 0.0)) for item in receipts),
            "page_elapsed_seconds": sum(float(item.get(
                "elapsed_seconds", 0.0)) for item in receipts),
            "defect_circle_count": defect_circles,
            "defect_interval_count": defect_intervals,
            "unresolved_page_count": unresolved_pages,
            "close_crossing_observations": close_crossing_observations,
            "symbolic_one_sided_intervals": symbolic_one_sided_intervals,
            "numerical_unsafe_probe_intervals": numerical_small_probes,
            "numerical_unrepresentable_probe_intervals":
                numerical_unrepresentable_probes,
            "numerical_inconsistent_probe_intervals":
                numerical_inconsistent_probes,
            "omitted_display_records": omitted,
            "presentation_complete": omitted == 0,
            "parallel_batch_count": self._parallel_batch_count,
            "peak_parallel_workers": self._peak_parallel_workers,
            "peak_parallel_scratch_bytes": self._peak_parallel_scratch_bytes,
            "last_batch_stats": (dict(self._last_batch_stats)
                                 if self._last_batch_stats is not None else None),
        }

    def close(self) -> None:
        if self._query is not None:
            self._query.close()
            self._query = None
        self._boundary_grid = None

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()


def slice_error_overlay(report: Dict[str, Any],
                        *, maximum_lines=20000,
                        max_circle_error=0.002) -> Dict[str, Any]:
    """Shape only retained native evidence; never bridge separate intervals."""
    maximum_lines = int(maximum_lines)
    if maximum_lines < 0:
        raise ValueError("maximum_lines must be non-negative")
    max_circle_error = float(max_circle_error)
    if not isfinite(max_circle_error) or max_circle_error <= 0:
        raise ValueError("max_circle_error must be finite and positive")
    lines, regions, witnesses, unresolved, unclassified = [], [], [], [], []
    omitted_lines = 0
    query_id = report.get("query_id")
    for page in report.get("pages", ()):
        receipt = page["receipt"]
        if receipt["query_id"] != query_id:
            raise ValueError("mixed slice error query identities")
        index = receipt["page_index"]
        for witness_index, witness in enumerate(page.get("witnesses", ())):
            if (witness.get("evidence_scope") != "verified_point" or
                    witness.get("visualization_status") == "boundary_only" or
                    witness.get("kind") not in ("gap", "overlap")):
                continue
            uv = tuple(map(float, witness["uv"]))
            if len(uv) != 2 or not all(map(isfinite, uv)):
                raise ValueError("invalid verified point witness")
            witnesses.append({
                **witness,
                "evidence_id": f"native:{query_id}:{index}:witness:{witness_index}",
                "uv": uv,
                "owners": [dict(owner) for owner in witness.get("owners", ())],
                "page_index": index,
                "scope": "verified_point",
            })
        for interval_index, interval in enumerate(page["intervals"]):
            if interval["evidence_scope"] != "verified_interval":
                continue
            kind = next((side for side in (
                interval["negative_side_kind"],
                interval["positive_side_kind"]) if side in ("gap", "overlap")),
                None)
            if kind is None:
                continue
            if len(lines) >= maximum_lines:
                omitted_lines += 1
                continue
            lines.append({
                "evidence_id": f"native:{query_id}:{index}:interval:{interval_index}:{kind}",
                "kind": kind, "scope": "verified_interval",
                "uv_start": tuple(interval["uv_start"]),
                "uv_end": tuple(interval["uv_end"]),
                "endpoint_uncertainty":
                    tuple(interval["endpoint_uncertainty"]),
                "surface_id": interval["surface_id"],
                "negative_owner_cell_ids":
                    list(interval["negative_owner_cell_ids"]),
                "positive_owner_cell_ids":
                    list(interval["positive_owner_cell_ids"]),
                "page_index": index,
            })
        for circle_index, circle in enumerate(page.get("circles", ())):
            if circle.get("evidence_scope") != "verified_circle":
                continue
            kind = next((side for side in (
                circle["inside_kind"], circle["outside_kind"])
                if side in ("gap", "overlap")), None)
            if kind is None:
                continue
            radius = float(circle["radius"])
            center_u, center_v = map(float, circle["center_uv"])
            uncertainty = float(circle["geometry_uncertainty"])
            if (not all(map(isfinite, (radius, center_u, center_v,
                                      uncertainty))) or radius <= 0 or
                    uncertainty < 0):
                raise ValueError("invalid verified circle geometry")
            core_lo, core_hi = receipt["core_uv_min"], receipt["core_uv_max"]
            tau = 2.0 * pi
            start_angle = float(circle.get("start_angle", 0.0))
            end_angle = float(circle.get("end_angle", tau))
            if (not isfinite(start_angle) or not isfinite(end_angle) or
                    start_angle < 0 or end_angle <= start_angle or
                    end_angle - start_angle > tau + 1e-12):
                raise ValueError("invalid verified circle arc")
            events = [start_angle, end_angle]
            def add_event(theta):
                theta %= tau
                if theta < start_angle:
                    theta += tau
                if start_angle < theta < end_angle:
                    events.append(theta)
            for edge in core_lo[0], core_hi[0]:
                offset = float(edge) - center_u
                if abs(offset) < radius:
                    height = sqrt(max(0.0, radius * radius - offset * offset))
                    add_event(atan2(height, offset))
                    add_event(atan2(-height, offset))
            for edge in core_lo[1], core_hi[1]:
                offset = float(edge) - center_v
                if abs(offset) < radius:
                    width = sqrt(max(0.0, radius * radius - offset * offset))
                    add_event(atan2(offset, width))
                    add_event(atan2(offset, -width))
            events = sorted(set(events))
            arcs = []
            for start, end in zip(events, events[1:]):
                midpoint = (start + end) * 0.5
                u = center_u + radius * cos(midpoint)
                v = center_v + radius * sin(midpoint)
                if (core_lo[0] < u < core_hi[0] and
                        core_lo[1] < v < core_hi[1]):
                    arcs.append((start, end))
            if not arcs:
                continue
            def point(theta):
                u = center_u + radius * cos(theta)
                v = center_v + radius * sin(theta)
                return (min(max(u, core_lo[0]), core_hi[0]),
                        min(max(v, core_lo[1]), core_hi[1]))
            angle = acos(max(0.0,
                1.0 - min(max_circle_error / radius, 1.0)))
            counts = [max(1, ceil((end - start) / (2.0 * angle)))
                      if angle > 0 else maximum_lines + 1
                      for start, end in arcs]
            if len(arcs) == 1 and arcs[0] == (0.0, tau):
                counts[0] = max(12, counts[0])
            if sum(counts) > maximum_lines - len(lines):
                omitted_lines += sum(counts)
                continue
            for (start, end), segments in zip(arcs, counts):
                drawing_error = radius * (
                    1.0 - cos((end - start) / (2.0 * segments)))
                for segment in range(segments):
                    a = start + (end - start) * segment / segments
                    b = start + (end - start) * (segment + 1) / segments
                    lines.append({
                        "evidence_id": f"native:{query_id}:{index}:circle:{circle_index}:{kind}",
                        "kind": kind, "scope": "verified_circle_drawing",
                        "uv_start": point(a), "uv_end": point(b),
                        "endpoint_uncertainty": (uncertainty, uncertainty),
                        "drawing_error": drawing_error + 2 * uncertainty,
                        "surface_id": circle["surface_id"],
                        "inside_owner_cell_ids":
                            list(circle["inside_owner_cell_ids"]),
                        "outside_owner_cell_ids":
                            list(circle["outside_owner_cell_ids"]),
                        "page_index": index,
                    })
        localized_unresolved = 0
        for region_index, region in enumerate(page["regions"]):
            polygon = region["polygon_uv"] or [
                (region["uv_min"][0], region["uv_min"][1]),
                (region["uv_max"][0], region["uv_min"][1]),
                (region["uv_max"][0], region["uv_max"][1]),
                (region["uv_min"][0], region["uv_max"][1]),
            ]
            shaped_region = {
                "evidence_id": f"native:{query_id}:{index}:region:{region_index}",
                "kind": region["kind"], "polygon_uv": polygon,
                "owner_cell_ids": list(region["owner_cell_ids"]),
                "page_index": index,
                "numerical_cause": region.get("numerical_cause", "none"),
                "source_cell_id": region.get("source_cell_id", 0),
                "source_surface_id": region.get("source_surface_id", 0),
                "source_primitive_id": region.get("source_primitive_id", 0),
                "source_occurrence_key":
                    region.get("source_occurrence_key", 0),
                "source_universe_occurrence_key":
                    region.get("source_universe_occurrence_key", 0),
            }
            regions.append(shaped_region)
            if (region["kind"] == "unresolved" and
                    shaped_region["numerical_cause"] != "none"):
                localized_unresolved += 1
                unresolved.append({
                    **shaped_region,
                    "scope": "localized_numerical",
                    "reason": shaped_region["numerical_cause"],
                    "uv_min": tuple(region["uv_min"]),
                    "uv_max": tuple(region["uv_max"]),
                    "uv_min_uncertainty": tuple(
                        region.get("uv_min_uncertainty", (0.0, 0.0))),
                    "uv_max_uncertainty": tuple(
                        region.get("uv_max_uncertainty", (0.0, 0.0))),
                })
        for unresolved_index, item in enumerate(page["unresolved"]):
            page_item = {
                "evidence_id": f"native:{query_id}:{index}:unresolved:{unresolved_index}",
                **item, "page_index": index,
                "scope": "unclassified_page",
            }
            unclassified.append(page_item)
            if not localized_unresolved:
                unresolved.append(page_item)
    pending = []
    completed = set(report.get("completed_page_indices", ()))
    domain = report.get("required_bounds")
    columns = report.get("tile_columns", 0)
    rows = report.get("tile_rows", 0)
    if domain is not None and columns and rows:
        du = (domain[1] - domain[0]) / columns
        dv = (domain[3] - domain[2]) / rows
        for index in range(report["page_count"]):
            if index in completed:
                continue
            col, row = index % columns, index // columns
            pending.append({
                "page_index": index,
                "uv_min": (domain[0] + col * du, domain[2] + row * dv),
                "uv_max": (domain[0] + (col + 1) * du,
                           domain[2] + (row + 1) * dv),
                "reason": report.get("failed_pages", {}).get(index, "pending"),
            })
    return {
        "lines": lines, "regions": regions, "witnesses": witnesses,
        "unresolved": unresolved,
        "unclassified": unclassified, "pending": pending,
        "omitted_lines": omitted_lines,
        "omitted_display_records": report.get("omitted_display_records", 0),
    }
