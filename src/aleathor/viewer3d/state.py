# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""State and validation for the lightweight 3D viewer."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Iterable, Optional, Tuple


Vector3 = Tuple[float, float, float]
# Air mass density in g/cm³, matching the example shielding model.
DEFAULT_MIN_DENSITY = 0.00129


def _vector(value, name: str) -> Vector3:
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain three finite values") from error
    if len(result) != 3 or not all(isfinite(component) for component in result):
        raise ValueError(f"{name} must contain three finite values")
    return result


@dataclass(frozen=True)
class ClipPlane:
    """World-space clipping plane retaining one of its two half-spaces."""

    point: Vector3 = (0.0, 0.0, 0.0)
    normal: Vector3 = (1.0, 0.0, 0.0)
    keep: str = "positive"
    enabled: bool = True

    def __post_init__(self) -> None:
        point = _vector(self.point, "clip point")
        normal = _vector(self.normal, "clip normal")
        length = sqrt(sum(component * component for component in normal))
        if length <= 1e-15:
            raise ValueError("clip normal must be non-zero")
        keep = str(self.keep).lower()
        if keep not in ("positive", "negative"):
            raise ValueError("clip keep must be 'positive' or 'negative'")
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "keep", keep)
        object.__setattr__(self, "enabled", bool(self.enabled))

    @property
    def coefficients(self) -> Tuple[float, float, float, float]:
        """Return normalized native coefficients, visible where n·x+d >= 0."""
        length = sqrt(sum(component * component for component in self.normal))
        sign = 1.0 if self.keep == "positive" else -1.0
        normal = tuple(sign * component / length for component in self.normal)
        d = -sum(component * coordinate
                 for component, coordinate in zip(normal, self.point))
        return normal[0], normal[1], normal[2], d

    def flipped(self) -> "ClipPlane":
        return ClipPlane(
            point=self.point, normal=self.normal,
            keep="negative" if self.keep == "positive" else "positive",
            enabled=self.enabled)


def _clip_planes(values: Iterable[ClipPlane]) -> Tuple[ClipPlane, ...]:
    try:
        result = tuple(values)
    except TypeError as error:
        raise ValueError("clip_planes must be an iterable of ClipPlane values") from error
    if len(result) > 16:
        raise ValueError("at most 16 clip planes are supported")
    if not all(isinstance(value, ClipPlane) for value in result):
        raise ValueError("clip_planes must contain ClipPlane values")
    return result


def _choice(value, name: str, choices) -> str:
    result = str(value).lower()
    if result not in choices:
        expected = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"{name} must be one of {expected}")
    return result


def _filter_ids(values, name: str) -> Tuple[int, ...]:
    try:
        result = tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} must be an iterable of integers") from error
    if any(isinstance(value, bool) or not isinstance(value, int)
           for value in result):
        raise ValueError(f"{name} must contain only integers")
    return tuple(sorted(set(result)))


def _density_bound(value, name: str) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite non-negative number") from error
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


@dataclass
class Viewer3DState:
    """Mutable configuration passed to :meth:`Model.render_3d`."""

    width: int = 640
    height: int = 480
    eye: Optional[Vector3] = None
    target: Optional[Vector3] = None
    up: Vector3 = (0.0, 0.0, 1.0)
    fov: float = 45.0
    # Match native appearance defaults; the viewer adds a density cutoff below.
    background: Vector3 = (0.95, 0.95, 0.95)
    shadows: bool = False
    edges: bool = False
    aa_samples: int = 1
    clip_planes: Tuple[ClipPlane, ...] = ()
    clip_mode: str = "and"
    material_filter_mode: str = "all"
    material_ids: Tuple[int, ...] = ()
    cell_filter_mode: str = "all"
    cell_ids: Tuple[int, ...] = ()
    density_min: Optional[float] = DEFAULT_MIN_DENSITY
    density_max: Optional[float] = None

    def render_kwargs(self):
        """Return validated keyword arguments for the native renderer."""
        width, height = int(self.width), int(self.height)
        if width < 1 or height < 1:
            raise ValueError("width and height must be positive")
        aa_samples = int(self.aa_samples)
        if aa_samples < 1 or aa_samples > 8:
            raise ValueError("aa_samples must be in [1, 8]")
        fov = float(self.fov)
        if not isfinite(fov) or not 0.0 < fov < 180.0:
            raise ValueError("fov must be between 0 and 180 degrees")

        kwargs = {
            "width": width,
            "height": height,
            "up": _vector(self.up, "up"),
            "fov": fov,
            "ortho_height": 0.0,
            "color_by": "material",
            "mode": "solid",
            "background": _vector(self.background, "background"),
            "shadows": bool(self.shadows),
            "edges": bool(self.edges),
            "aa_samples": aa_samples,
            # The first viewer uses this only to derive the visible-material
            # legend. It is intentionally not part of the public signature.
            "auxiliary": True,
            "clip_mode": _choice(
                self.clip_mode, "clip_mode", ("and", "or")),
            "material_filter_mode": _choice(
                self.material_filter_mode, "material_filter_mode",
                ("all", "include", "exclude")),
            "material_ids": _filter_ids(self.material_ids, "material_ids"),
            "cell_filter_mode": _choice(
                self.cell_filter_mode, "cell_filter_mode",
                ("all", "include", "exclude")),
            "cell_ids": _filter_ids(self.cell_ids, "cell_ids"),
        }
        if self.eye is not None:
            kwargs["eye"] = _vector(self.eye, "eye")
        if self.target is not None:
            kwargs["target"] = _vector(self.target, "target")
        if (self.eye is not None and self.target is not None
                and kwargs["eye"] == kwargs["target"]):
            raise ValueError("eye and target must be different")
        if kwargs["up"] == (0.0, 0.0, 0.0):
            raise ValueError("up must be non-zero")
        density_min = _density_bound(self.density_min, "density_min")
        density_max = _density_bound(self.density_max, "density_max")
        if (density_min is not None and density_max is not None and
                density_min > density_max):
            raise ValueError("density_min must not exceed density_max")
        if density_min is not None:
            kwargs["density_min"] = density_min
        if density_max is not None:
            kwargs["density_max"] = density_max
        clips = _clip_planes(self.clip_planes)
        coefficients = tuple(plane.coefficients for plane in clips if plane.enabled)
        if coefficients:
            kwargs["clips"] = coefficients
        return kwargs
