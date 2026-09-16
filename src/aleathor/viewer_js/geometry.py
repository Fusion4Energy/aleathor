# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Pure viewport and plane helpers used by the Panel/Bokeh interaction.

These functions encode UI conventions such as equal on-screen data units,
viewport expansion, and the ``Rotate about axis`` control's plane orientation.
They do not sample geometry or touch session state.  Keep Panel-specific
conventions here; move a helper to the core viewer package only when a
non-Panel consumer genuinely needs it.  Scalar sizing uses ``math`` and the
small 3D vector operations use NumPy directly.
"""

from __future__ import annotations

from math import atan2, cos, degrees, floor, radians, sin, sqrt
from typing import Tuple

import numpy as np

from ..viewer.plane import SlicePlane


Vec3 = Tuple[float, float, float]
Bounds = Tuple[float, float, float, float]


def data_aspect(bounds: Bounds) -> float:
    """Return the positive U/V ratio required for equal data units on screen."""
    u0, u1, v0, v1 = (float(value) for value in bounds)
    du, dv = abs(u1 - u0), abs(v1 - v0)
    if not np.isfinite((du, dv)).all() or du <= 0 or dv <= 0:
        raise ValueError("viewport bounds must have finite, non-zero extents")
    return du / dv


def axis_rotation_plane(origin: Vec3, rotation_axis: str, angle: float) -> SlicePlane:
    """Create a plane with screen-V along a selected axis and rotated screen-U."""
    axis = str(rotation_axis).lower()
    vertical = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    reference = {"x": (0.0, 1.0, 0.0), "y": (1.0, 0.0, 0.0), "z": (1.0, 0.0, 0.0)}
    if axis not in vertical:
        raise ValueError("vertical axis must be 'x', 'y', or 'z'")
    up = np.asarray(vertical[axis], dtype=float)
    right0 = np.asarray(reference[axis], dtype=float)
    theta = radians(float(angle))
    right = right0 * cos(theta) + np.cross(up, right0) * sin(theta)
    right_length = np.linalg.norm(right)
    if right_length <= 1e-15:
        raise ValueError("zero-length vector is not valid")
    right /= right_length
    normal = np.cross(right, up)
    normal_length = np.linalg.norm(normal)
    if normal_length <= 1e-15:
        raise ValueError("zero-length vector is not valid")
    normal /= normal_length
    return SlicePlane.from_arbitrary(
        origin,
        tuple(float(value) for value in normal),
        tuple(float(value) for value in up),
    )


def axis_rotation_angle_from_points(origin: Vec3, point: Vec3, rotation_axis: str) -> float:
    """Return the angle from the standard axis reference to ``origin`` → ``point``.

    The selected axis passes through ``origin``.  The point is projected onto
    the plane perpendicular to that axis, so its component along the axis does
    not affect the rotation.
    """
    axis = str(rotation_axis).lower()
    vertical = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    reference = {"x": (0.0, 1.0, 0.0), "y": (1.0, 0.0, 0.0), "z": (1.0, 0.0, 0.0)}
    if axis not in vertical:
        raise ValueError("rotation axis must be 'x', 'y', or 'z'")
    direction = np.asarray(point, dtype=float) - np.asarray(origin, dtype=float)
    up = np.asarray(vertical[axis], dtype=float)
    direction -= np.dot(direction, up) * up
    length = np.linalg.norm(direction)
    if length <= 1e-15:
        raise ValueError("the two points must not lie on the rotation axis")
    right0 = np.asarray(reference[axis], dtype=float)
    positive = np.cross(up, right0)
    return degrees(atan2(float(np.dot(direction, positive)), float(np.dot(direction, right0))))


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
