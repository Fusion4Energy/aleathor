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
        path = self.model.cell_path_at(*point)
        return {
            "type": "point",
            "point": point,
            "cell": serialize_cell(path[-1]) if path else None,
            "path": [serialize_cell(cell) for cell in path],
        }
