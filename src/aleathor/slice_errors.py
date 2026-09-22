# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Bounded native slice error pages and presentation data."""

from __future__ import annotations

from math import acos, atan2, ceil, cos, isfinite, pi, sin, sqrt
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
                 max_retained_records=20000):
        self.view_bounds = _bounds(view_bounds, "view_bounds")
        self.required_bounds = _bounds(required_bounds, "required_bounds")
        self.tile_columns = int(tile_columns)
        self.tile_rows = int(tile_rows)
        self.max_retained_records = int(max_retained_records)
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
        self._receipts: Dict[int, Dict[str, Any]] = {}
        self._pages: Dict[int, Dict[str, Any]] = {}
        self._retained_records = 0
        self._omitted_by_page: Dict[int, int] = {}
        self._defect_intervals_by_page: Dict[int, int] = {}
        self._failures: Dict[int, str] = {}

    def run_page(self, index: int) -> Dict[str, Any]:
        if self._query is None:
            raise RuntimeError("slice error scan is closed")
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("page index must be an integer")
        if not 0 <= index < self.page_count:
            raise IndexError("slice error page index out of range")
        try:
            page = self._query.run_page(index)
        except (KeyboardInterrupt, Exception) as exc:
            self._drop_page(index)
            self._failures[index] = str(exc) or type(exc).__name__
            raise
        self._drop_page(index)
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
        count = sum(len(page.get(key, ())) for key in
                    ("intervals", "circles", "regions", "context_findings"))
        self._defect_intervals_by_page[index] = sum(
            any(interval[side] in ("gap", "overlap") for side in
                ("negative_side_kind", "positive_side_kind"))
            for interval in page["intervals"])
        if self._retained_records + count <= self.max_retained_records:
            retained = page
            self._retained_records += count
        else:
            retained = {
                "receipt": receipt, "intervals": [], "circles": [], "regions": [],
                "context_findings": [], "unresolved": page["unresolved"]}
            self._omitted_by_page[index] = count
        self._pages[index] = retained
        self._receipts[index] = receipt
        self._failures.pop(index, None)
        return page

    def _drop_page(self, index: int) -> None:
        previous = self._pages.pop(index, None)
        if previous is not None:
            self._retained_records -= sum(
                len(previous.get(key, ())) for key in
                ("intervals", "circles", "regions", "context_findings"))
        self._receipts.pop(index, None)
        self._omitted_by_page.pop(index, None)
        self._defect_intervals_by_page.pop(index, None)

    def report(self) -> Dict[str, Any]:
        receipts = [self._receipts[index] for index in sorted(self._receipts)]
        finished = len(receipts) == self.page_count
        classified = finished and all(
            item["requested_work_complete"] and item["scope_classified"] and
            item["output_complete"] for item in receipts)
        defects = sum(int(item["region_count"]) for item in receipts)
        defect_circles = sum(int(item.get("verified_circle_count", 0))
                             for item in receipts)
        defect_intervals = sum(self._defect_intervals_by_page.values())
        unresolved_pages = sum(not item["scope_classified"] for item in receipts)
        omitted = sum(self._omitted_by_page.values())
        return {
            "view_bounds": self.view_bounds,
            "required_bounds": self.required_bounds,
            "tile_columns": self.tile_columns,
            "tile_rows": self.tile_rows,
            "page_count": self.page_count,
            "query_id": self._query_id,
            "geometry_generation": self._geometry_generation,
            "pages": [self._pages[index] for index in sorted(self._pages)],
            "completed_page_indices": sorted(self._receipts),
            "failed_pages": dict(self._failures),
            "finished": finished,
            "scope_classified": classified,
            "certified_clean": (classified and defects == 0 and
                                defect_circles == 0 and defect_intervals == 0),
            "defect_region_count": defects,
            "defect_circle_count": defect_circles,
            "defect_interval_count": defect_intervals,
            "unresolved_page_count": unresolved_pages,
            "omitted_display_records": omitted,
            "presentation_complete": omitted == 0,
        }

    def close(self) -> None:
        if self._query is not None:
            self._query.close()
            self._query = None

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
    lines, regions, unresolved = [], [], []
    omitted_lines = 0
    query_id = report.get("query_id")
    for page in report.get("pages", ()):
        receipt = page["receipt"]
        if receipt["query_id"] != query_id:
            raise ValueError("mixed slice error query identities")
        index = receipt["page_index"]
        for interval in page["intervals"]:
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
        for circle in page.get("circles", ()):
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
                omitted_lines += 1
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
        for region in page["regions"]:
            polygon = region["polygon_uv"] or [
                (region["uv_min"][0], region["uv_min"][1]),
                (region["uv_max"][0], region["uv_min"][1]),
                (region["uv_max"][0], region["uv_max"][1]),
                (region["uv_min"][0], region["uv_max"][1]),
            ]
            regions.append({
                "kind": region["kind"], "polygon_uv": polygon,
                "owner_cell_ids": list(region["owner_cell_ids"]),
                "page_index": index,
            })
        for item in page["unresolved"]:
            unresolved.append({**item, "page_index": index})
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
        "lines": lines, "regions": regions, "unresolved": unresolved,
        "pending": pending,
        "omitted_lines": omitted_lines,
        "omitted_display_records": report.get("omitted_display_records", 0),
    }
