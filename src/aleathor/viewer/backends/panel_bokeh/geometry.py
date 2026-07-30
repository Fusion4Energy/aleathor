# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Panel-independent geometry helpers for slice controls and rendering."""

from __future__ import annotations

from math import cos, floor, radians, sin, sqrt
from typing import Tuple

import numpy as np

from ...plane import SlicePlane


Vec3 = Tuple[float, float, float]
Bounds = Tuple[float, float, float, float]


def data_aspect(bounds: Bounds) -> float:
    """Return the positive U/V ratio required for equal data units on screen."""
    u0, u1, v0, v1 = (float(value) for value in bounds)
    du, dv = abs(u1 - u0), abs(v1 - v0)
    if not np.isfinite((du, dv)).all() or du <= 0 or dv <= 0:
        raise ValueError("viewport bounds must have finite, non-zero extents")
    return du / dv


def _dot(first: Vec3, second: Vec3) -> float:
    return sum(a * b for a, b in zip(first, second))


def _cross(first: Vec3, second: Vec3) -> Vec3:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _normalize(vector: Vec3) -> Vec3:
    length = sqrt(_dot(vector, vector))
    if length <= 1e-15:
        raise ValueError("zero-length vector is not valid")
    return tuple(value / length for value in vector)  # type: ignore[return-value]


def vertical_angle_plane(origin: Vec3, vertical_axis: str, angle: float) -> SlicePlane:
    """Create a plane with screen-V along X, Y, or Z and rotated screen-U."""
    axis = str(vertical_axis).lower()
    vertical = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    reference = {"x": (0.0, 1.0, 0.0), "y": (1.0, 0.0, 0.0), "z": (1.0, 0.0, 0.0)}
    if axis not in vertical:
        raise ValueError("vertical axis must be 'x', 'y', or 'z'")
    up, right0 = vertical[axis], reference[axis]
    theta = radians(float(angle))
    cross = _cross(up, right0)
    right = _normalize(tuple(
        right0[index] * cos(theta) + cross[index] * sin(theta)
        for index in range(3)))
    normal = _normalize(_cross(right, up))
    return SlicePlane.from_arbitrary(origin, normal, up)


def frame_size(bounds: Bounds, maximum: Tuple[int, int]) -> Tuple[int, int]:
    """Fit the viewport ratio in a maximum display or sample box."""
    ratio = data_aspect(bounds)
    max_width, max_height = max(1, int(maximum[0])), max(1, int(maximum[1]))
    if ratio >= max_width / max_height:
        return max_width, max(1, int(round(max_width / ratio)))
    return max(1, int(round(max_height * ratio))), max_height


def render_size(bounds: Bounds, maximum: Tuple[int, int], max_pixels: int) -> Tuple[int, int]:
    width, height = frame_size(bounds, maximum)
    if width * height <= max_pixels:
        return width, height
    scale = sqrt(max(1, int(max_pixels)) / (width * height))
    return max(1, floor(width * scale)), max(1, floor(height * scale))


def constrain_aspect(bounds: Bounds, target_aspect: float) -> Bounds:
    """Expand a proposed viewport around its center to a fixed U/V ratio."""
    u0, u1, v0, v1 = (float(value) for value in bounds)
    width, height = abs(u1 - u0), abs(v1 - v0)
    if target_aspect <= 0 or not np.isfinite(target_aspect):
        raise ValueError("target aspect must be finite and positive")
    if width <= 0 or height <= 0:
        raise ValueError("viewport bounds must have non-zero extents")
    center_u, center_v = (u0 + u1) / 2.0, (v0 + v1) / 2.0
    if width / height >= target_aspect:
        height = width / target_aspect
    else:
        width = height * target_aspect
    return (center_u - width / 2.0, center_u + width / 2.0,
            center_v - height / 2.0, center_v + height / 2.0)


def axis_basis_for_manual(axis: str) -> Tuple[Vec3, Vec3]:
    """Return the public axis-plane normal/up orientation for Manual mode."""
    axis = str(axis).lower()
    normals = {"x": (1.0, 0.0, 0.0), "y": (0.0, -1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    ups = {"x": (0.0, 0.0, 1.0), "y": (0.0, 0.0, 1.0), "z": (0.0, 1.0, 0.0)}
    if axis not in normals:
        raise ValueError("axis must be 'x', 'y', or 'z'")
    return normals[axis], ups[axis]
