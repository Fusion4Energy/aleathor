# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Viewer-side point inspection."""

from __future__ import annotations

from typing import Any, Dict


def serialize_cell(cell) -> Dict[str, Any]:
    """Return a small UI-friendly representation of a Cell."""
    return {
        "id": cell.id,
        "material": cell.material,
        "density": cell.density,
        "density_unit": getattr(cell, "density_unit", "g/cm3"),
        "universe": cell.universe,
        "fill": cell.fill,
        "name": cell.name,
        "depth": cell.depth,
    }


class InspectionService:
    """Map viewer coordinates to exact model cell path queries."""

    def __init__(self, model):
        self.model = model

    def inspect(self, plane, u: float, v: float) -> Dict[str, Any]:
        point = plane.to_world(u, v)
        return self.inspect_point(point)

    def inspect_point(self, point) -> Dict[str, Any]:
        """Inspect an already-known world-space point."""
        point = tuple(float(value) for value in point)
        cells = self.model.cell_path_at(*point)
        path = [serialize_cell(cell) for cell in cells]
        by_depth = {}
        for cell in path:
            by_depth.setdefault(cell["depth"], []).append(cell)
        overlaps = [
            {"depth": depth, "cells": claims}
            for depth, claims in by_depth.items() if len(claims) > 1
        ]
        return {
            "type": "point",
            "point": point,
            "cell": path[-1] if path else None,
            "path": path,
            "overlaps": overlaps,
            "lattices": self._lattice_context(cells, point),
        }

    def _lattice_context(self, cells, point):
        """Describe concrete lattice placements traversed by an inspected point."""
        # Model does not expose a ``geometry`` facade. This is the same
        # prepared query path used by the existing Model geometry helpers.
        prepare_query = getattr(self.model, "_ensure_query_caches", None)
        system = getattr(self.model, "_sys", None)
        resolve_path = getattr(system, "volume_path_at_point", None)
        if resolve_path is None:
            return []
        try:
            if prepare_query is not None:
                prepare_query()
            volume_path = resolve_path(*point)
        except (RuntimeError, ValueError):
            return []
        if not volume_path:
            return []
        lattice_cells = {cell._index: cell for cell in cells if cell.is_lattice}
        context = []
        for step in volume_path.get("lattice_steps", ()):
            lattice_cell = lattice_cells.get(step["lattice_cell_index"])
            if lattice_cell is None:
                continue
            context.append({
                "cell": lattice_cell.id,
                "type": {1: "rectangular", 2: "hexagonal"}.get(
                    lattice_cell.lattice_type, "lattice"),
                "element": tuple(int(value) for value in step["ijk"]),
                "fill_universe": int(step["fill_universe"]),
            })
        return context
