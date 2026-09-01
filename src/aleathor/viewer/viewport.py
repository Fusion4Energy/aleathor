# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""World-space viewport state for a two-dimensional slice."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Tuple

from .plane import SlicePlane, Vec3


Bounds2D = Tuple[float, float, float, float]
Extent2D = Tuple[float, float]


def _finite_tuple(values: Iterable[float], length: int, name: str) -> tuple:
    result = tuple(float(value) for value in values)
    if len(result) != length:
        raise ValueError("{} must contain {} values".format(name, length))
    if not all(isfinite(value) for value in result):
        raise ValueError("{} must be finite".format(name))
    return result


@dataclass(frozen=True)
class Viewport2D:
    """A world-space view center and full in-plane U/V extent."""

    center: Vec3 = (0.0, 0.0, 0.0)
    extent: Extent2D = (20.0, 20.0)

    def __post_init__(self) -> None:
        center = _finite_tuple(self.center, 3, "viewport center")
        extent = _finite_tuple(self.extent, 2, "viewport extent")
        if extent[0] <= 0.0 or extent[1] <= 0.0:
            raise ValueError("viewport extent values must be positive")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "extent", extent)

    @classmethod
    def from_bounds(cls, plane: SlicePlane, bounds: Iterable[float]) -> "Viewport2D":
        values = _finite_tuple(bounds, 4, "bounds")
        u_min, u_max, v_min, v_max = values
        if u_min >= u_max or v_min >= v_max:
            raise ValueError("bounds must have positive extents")
        return cls(
            center=plane.to_world(
                0.5 * (u_min + u_max), 0.5 * (v_min + v_max)),
            extent=(u_max - u_min, v_max - v_min),
        )

    def center_uv(self, plane: SlicePlane, *, tolerance: float = 1e-9) -> Tuple[float, float]:
        """Project the center into ``plane`` and require it to lie on it."""
        u, v, distance = plane.from_world(self.center)
        scale = max(1.0, abs(u), abs(v), self.extent[0], self.extent[1])
        if abs(distance) > float(tolerance) * scale:
            raise ValueError("viewport center must lie on the slice plane")
        return float(u), float(v)

    def bounds_for(self, plane: SlicePlane) -> Bounds2D:
        """Return render bounds in the plane's stable display coordinates."""
        u, v = self.center_uv(plane)
        width, height = self.extent
        return (
            u - 0.5 * width, u + 0.5 * width,
            v - 0.5 * height, v + 0.5 * height,
        )

    def projected_to(self, plane: SlicePlane) -> "Viewport2D":
        """Return the same view centered on the closest point of ``plane``."""
        u, v, _distance = plane.from_world(self.center)
        return Viewport2D(plane.to_world(u, v), self.extent)

    def panned(self, plane: SlicePlane, du: float, dv: float) -> "Viewport2D":
        """Return a viewport translated along the plane's display axes."""
        right, up, _normal = plane.basis()
        du, dv = float(du), float(dv)
        return Viewport2D(
            center=tuple(
                self.center[index] + du * right[index] + dv * up[index]
                for index in range(3)),
            extent=self.extent,
        )

    def zoomed(self, factor: float) -> "Viewport2D":
        factor = float(factor)
        if not isfinite(factor) or factor <= 0.0:
            raise ValueError("zoom factor must be finite and positive")
        return Viewport2D(
            center=self.center,
            extent=(self.extent[0] * factor, self.extent[1] * factor),
        )
