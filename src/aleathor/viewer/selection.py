# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Collected point selections for the interactive viewer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class SelectedPoint:
    """One inspected point on a slice."""

    point: Tuple[float, float, float]
    uv: Tuple[float, float]
    cell_id: Optional[int]
    material: Optional[Any]
    density: Optional[float]
    info: Dict[str, Any]


class SelectionSet:
    """Ordered collection of selected points with named groups."""

    def __init__(self):
        self._points: List[SelectedPoint] = []
        self.groups: Dict[str, List[SelectedPoint]] = {}

    def add(self, selected: SelectedPoint) -> None:
        self._points.append(selected)

    def clear(self) -> None:
        self._points.clear()

    def save(self, name: str) -> List[SelectedPoint]:
        selected = list(self._points)
        self.groups[name] = selected
        return selected

    def __len__(self) -> int:
        return len(self._points)

    def __iter__(self) -> Iterator[SelectedPoint]:
        return iter(self._points)

    def __getitem__(self, index):
        return self._points[index]

    @property
    def points(self):
        """(N, 3) numpy array of world coordinates (empty (0, 3) if none)."""
        return np.array([p.point for p in self._points], dtype=float).reshape(-1, 3)

    @property
    def cells(self) -> List[Optional[int]]:
        """Cell id per selected point."""
        return [point.cell_id for point in self._points]

    def to_records(self) -> List[Dict[str, Any]]:
        """List of plain dicts: x, y, z, u, v, cell, material, density."""
        records = []
        for selected in self._points:
            x, y, z = selected.point
            u, v = selected.uv
            records.append({
                "x": x,
                "y": y,
                "z": z,
                "u": u,
                "v": v,
                "cell": selected.cell_id,
                "material": selected.material,
                "density": selected.density,
            })
        return records
