# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Slice plane helpers for viewer coordinate transforms."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Optional, Tuple


Vec3 = Tuple[float, float, float]


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: Vec3) -> float:
    return sqrt(_dot(v, v))


def _normalize(v: Vec3) -> Vec3:
    n = _norm(v)
    if n <= 1e-15:
        raise ValueError("zero-length vector is not valid for a slice plane")
    return (v[0] / n, v[1] / n, v[2] / n)


@dataclass(frozen=True)
class SlicePlane:
    """A 2D slice plane and its mapping to world coordinates."""

    axis: Optional[str] = "z"
    value: float = 0.0
    origin: Optional[Vec3] = None
    normal: Optional[Vec3] = None
    up: Optional[Vec3] = None

    @classmethod
    def from_axis(cls, axis: str = "z", value: float = 0.0) -> "SlicePlane":
        axis = str(axis).lower()
        if axis not in ("x", "y", "z"):
            raise ValueError("axis must be 'x', 'y', or 'z'")
        return cls(axis=axis, value=float(value))

    @classmethod
    def from_arbitrary(
        cls,
        origin: Vec3,
        normal: Vec3,
        up: Optional[Vec3] = None,
    ) -> "SlicePlane":
        return cls(axis=None, origin=origin, normal=normal, up=up or (0.0, 0.0, 1.0))

    def to_world(self, u: float, v: float) -> Vec3:
        """Map slice coordinates to world coordinates."""
        if self.axis == "z":
            return (float(u), float(v), self.value)
        if self.axis == "y":
            return (float(u), self.value, float(v))
        if self.axis == "x":
            return (self.value, float(u), float(v))

        if self.origin is None or self.normal is None:
            raise ValueError("arbitrary plane requires origin and normal")

        origin = self.origin
        right, up, _normal = self.basis()
        return (
            origin[0] + float(u) * right[0] + float(v) * up[0],
            origin[1] + float(u) * right[1] + float(v) * up[1],
            origin[2] + float(u) * right[2] + float(v) * up[2],
        )

    def from_world(self, point: Vec3) -> Tuple[float, float, float]:
        """Return slice ``(u, v, normal_distance)`` for a world point."""
        x, y, z = (float(value) for value in point)
        if self.axis == "z":
            return x, y, z - self.value
        if self.axis == "y":
            return x, z, y - self.value
        if self.axis == "x":
            return y, z, x - self.value
        if self.origin is None or self.normal is None:
            raise ValueError("arbitrary plane requires origin and normal")
        right, up, normal = self.basis()
        relative = (x - self.origin[0], y - self.origin[1], z - self.origin[2])
        return _dot(relative, right), _dot(relative, up), _dot(relative, normal)

    def basis(self) -> Tuple[Vec3, Vec3, Vec3]:
        """Return normalized world-space ``(right, up, normal)`` vectors."""
        if self.axis == "z":
            return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        if self.axis == "y":
            # Match the public X/Z display convention.  The negative normal
            # keeps right = up x normal for this basis.
            return (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)
        if self.axis == "x":
            return (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
        if self.origin is None or self.normal is None:
            raise ValueError("arbitrary plane requires origin and normal")
        normal = _normalize(self.normal)
        up = _normalize(self.up or (0.0, 0.0, 1.0))
        right = _cross(up, normal)
        if _norm(right) <= 1e-15:
            raise ValueError("up vector cannot be parallel to normal")
        right = _normalize(right)
        up = _normalize(_cross(normal, right))
        return right, up, normal
