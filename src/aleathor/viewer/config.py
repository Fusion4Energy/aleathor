# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Immutable canonical configuration objects for committed viewer state."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Dict, Iterable, Optional, Tuple, TYPE_CHECKING

from ..colors import normalize_color_by
from .plane import SlicePlane
from .render import RenderRequest
from .state import Bounds2D
from .viewport import Viewport2D

if TYPE_CHECKING:
    from .viewer import SliceViewer


_COLOR_FIELDS = frozenset((
    "cell", "material", "density", "universe",
    "importance:neutron", "importance:photon", "importance:electron"))
_LINE_FIELDS = frozenset(("cell", "material", "universe", "fill"))
_RENDER_METHODS = frozenset(("grid", "ray"))
_RAY_VALIDATIONS = frozenset(("none", "fast_bidirectional"))
_ERROR_MODES = frozenset(("none", "fast", "full"))
_LABEL_FIELDS = frozenset(("none", "cell", "material"))
_SURFACE_LABEL_METHODS = frozenset(("curves", "sparse", "boundary"))
_FILTER_CATEGORIES = frozenset(("Cell", "Material", "Universe"))
_FILTER_ACTIONS = frozenset(("Include", "Exclude"))


def _finite_bounds(values: Iterable[Any]) -> Bounds2D:
    bounds = tuple(float(value) for value in values)
    if len(bounds) != 4:
        raise ValueError("bounds must contain four values")
    if not all(isfinite(value) for value in bounds):
        raise ValueError("bounds must be finite")
    if bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
        raise ValueError("bounds must have positive extents")
    return bounds  # type: ignore[return-value]


def _triple(values: Any, name: str) -> Tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError("{} must contain three values".format(name))
    triple = tuple(float(value) for value in values)
    if not all(isfinite(value) for value in triple):
        raise ValueError("{} must be finite".format(name))
    return triple  # type: ignore[return-value]


def _positive_max_pixels(value: Any) -> int:
    max_pixels = int(value)
    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    return max_pixels


@dataclass(frozen=True)
class FilterConfig:
    """Committed presentation-only category filter."""

    category: str = "Cell"
    action: str = "Include"
    ids: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        category, action = str(self.category), str(self.action)
        if category not in _FILTER_CATEGORIES:
            raise ValueError("unsupported filter category")
        if action not in _FILTER_ACTIONS:
            raise ValueError("unsupported filter action")
        try:
            identifiers = tuple(int(value) for value in self.ids)
        except (TypeError, ValueError) as exc:
            raise ValueError("filter ids must be integers") from exc
        object.__setattr__(self, "category", category)
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "ids", identifiers)

    @classmethod
    def from_text(cls, category: str = "Cell", action: str = "Include", value: str = "") -> "FilterConfig":
        identifiers = tuple(int(item.strip()) for item in str(value).split(",") if item.strip())
        return cls(category=category, action=action, ids=identifiers)

    @classmethod
    def from_dict(cls, value: Any, *, default: Optional["FilterConfig"] = None) -> "FilterConfig":
        if value is None:
            return default or cls()
        if not isinstance(value, dict):
            raise ValueError("filter must be an object")
        fallback = default or cls()
        raw_ids = value.get("ids", fallback.ids)
        if isinstance(raw_ids, str):
            ids = tuple(int(item.strip()) for item in raw_ids.split(",") if item.strip())
        elif isinstance(raw_ids, (list, tuple)):
            ids = tuple(int(item) for item in raw_ids)
        else:
            raise ValueError("filter ids must be a string or list")
        return cls(value.get("category", fallback.category), value.get("action", fallback.action), ids)

    def to_dict(self) -> Dict[str, Any]:
        return {"category": self.category, "action": self.action, "ids": list(self.ids)}

    def to_text(self) -> str:
        return ", ".join(str(identifier) for identifier in self.ids)


@dataclass(frozen=True)
class ViewConfig:
    """Complete immutable configuration for a committed viewer render."""

    plane: SlicePlane
    bounds: Bounds2D
    pixel_size: Tuple[int, int]
    max_pixels: int
    color_by: str
    line_by: str
    universe_depth: int
    render_method: str
    ray_rows: int
    ray_max_segments: int
    ray_validation: str
    error_mode: str
    show_contours: bool
    label_by: str
    label_min_pixels: int
    show_surface_labels: bool
    label_font_size: int
    surface_label_method: str = "sparse"
    filter: FilterConfig = field(default_factory=FilterConfig)
    viewport: Optional[Viewport2D] = None

    def __post_init__(self) -> None:
        bounds = _finite_bounds(self.bounds)
        viewport = self.viewport
        if viewport is not None and not isinstance(viewport, Viewport2D):
            if not isinstance(viewport, dict):
                raise ValueError("viewport must be a Viewport2D or object")
            viewport = Viewport2D(
                center=_triple(viewport.get("center"), "viewport center"),
                extent=tuple(viewport.get("extent", ())),
            )
        try:
            viewport_matches = (
                viewport is not None and viewport.bounds_for(self.plane) == bounds)
        except ValueError:
            viewport_matches = False
        if not viewport_matches:
            # A differing explicit bounds value is the legacy compatibility
            # path used by dataclasses.replace(config, bounds=...).
            viewport = Viewport2D.from_bounds(self.plane, bounds)
        pixel_size = tuple(int(value) for value in self.pixel_size)
        if len(pixel_size) != 2:
            raise ValueError("pixel_size must contain two values")
        if min(pixel_size) < 1:
            raise ValueError("pixel_size values must be positive")
        color_by = normalize_color_by(self.color_by)
        if color_by == "importance":
            color_by = "importance:neutron"
        if color_by not in _COLOR_FIELDS:
            raise ValueError("unsupported color category")
        line_by = "cell" if self.line_by is None else str(self.line_by)
        if line_by not in _LINE_FIELDS:
            raise ValueError("unsupported line category")
        if self.render_method not in _RENDER_METHODS:
            raise ValueError("render_method must be 'grid' or 'ray'")
        if self.ray_validation not in _RAY_VALIDATIONS:
            raise ValueError("unsupported ray_validation mode")
        if self.error_mode not in _ERROR_MODES:
            raise ValueError("unsupported error mode")
        if self.label_by not in _LABEL_FIELDS:
            raise ValueError("unsupported label category")
        if self.surface_label_method not in _SURFACE_LABEL_METHODS:
            raise ValueError(
                "surface_label_method must be 'curves', 'sparse', or 'boundary'")
        max_pixels = int(self.max_pixels)
        ray_rows = int(self.ray_rows)
        ray_max_segments = int(self.ray_max_segments)
        label_min_pixels = int(self.label_min_pixels)
        label_font_size = int(self.label_font_size)
        if max_pixels < 1:
            raise ValueError("max_pixels must be positive")
        if ray_rows < 1:
            raise ValueError("ray_rows must be positive")
        if ray_max_segments < 0:
            raise ValueError("ray_max_segments cannot be negative")
        if label_min_pixels < 0:
            raise ValueError("label_min_pixels cannot be negative")
        if label_font_size < 1:
            raise ValueError("label_font_size must be positive")
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "color_by", color_by)
        object.__setattr__(self, "viewport", viewport)
        object.__setattr__(self, "pixel_size", pixel_size)
        object.__setattr__(self, "max_pixels", max_pixels)
        object.__setattr__(self, "line_by", line_by)
        object.__setattr__(self, "universe_depth", int(self.universe_depth))
        object.__setattr__(self, "ray_rows", ray_rows)
        object.__setattr__(self, "ray_max_segments", ray_max_segments)
        object.__setattr__(self, "show_contours", bool(self.show_contours))
        object.__setattr__(self, "label_min_pixels", label_min_pixels)
        object.__setattr__(self, "show_surface_labels", bool(self.show_surface_labels))
        object.__setattr__(self, "label_font_size", label_font_size)
        if not isinstance(self.filter, FilterConfig):
            object.__setattr__(self, "filter", FilterConfig.from_dict(self.filter))

    @classmethod
    def from_viewer(cls, viewer: "SliceViewer", *, filter: Optional[FilterConfig] = None) -> "ViewConfig":
        state = viewer.state
        return cls(
            plane=viewer.plane,
            bounds=state.normalized_bounds(viewer.plane),
            viewport=state.normalized_viewport(viewer.plane),
            pixel_size=state.normalized_pixel_size(),
            max_pixels=state.normalized_max_pixels(),
            color_by=state.color_by,
            line_by=state.line_by,
            universe_depth=state.universe_depth,
            render_method=state.render_method,
            ray_rows=state.ray_rows,
            ray_max_segments=state.ray_max_segments,
            ray_validation=state.ray_validation,
            error_mode=state.error_mode,
            show_contours=state.show_contours,
            label_by=state.label_by,
            label_min_pixels=state.label_min_pixels,
            show_surface_labels=state.show_surface_labels,
            surface_label_method=state.surface_label_method,
            label_font_size=state.label_font_size,
            filter=filter or FilterConfig(),
        )

    def apply_to(self, viewer: "SliceViewer") -> None:
        """Apply this complete committed configuration to a viewer facade."""
        state = viewer.state
        viewer._plane = self.plane
        state.axis = self.plane.axis or state.axis
        state.value = self.plane.value
        state.set_viewport(self.viewport, self.plane)
        state.pixel_size = self.pixel_size
        state.max_pixels = self.max_pixels
        state.color_by = self.color_by
        state.line_by = self.line_by
        state.universe_depth = self.universe_depth
        state.render_method = self.render_method
        state.ray_rows = self.ray_rows
        state.ray_max_segments = self.ray_max_segments
        state.ray_validation = self.ray_validation
        state.error_mode = self.error_mode
        state.show_contours = self.show_contours
        state.label_by = self.label_by
        state.label_min_pixels = self.label_min_pixels
        state.show_surface_labels = self.show_surface_labels
        state.surface_label_method = self.surface_label_method
        state.label_font_size = self.label_font_size

    def to_render_request(self, *, request_id: int = 0, pixel_size: Optional[Tuple[int, int]] = None,
                          max_pixels: Optional[int] = None) -> RenderRequest:
        """Build an immutable request, optionally overriding export dimensions."""
        return RenderRequest(
            plane=self.plane,
            bounds=self.bounds,
            pixel_size=pixel_size or self.pixel_size,
            color_by=self.color_by,
            line_by=self.line_by,
            universe_depth=self.universe_depth,
            render_method=self.render_method,
            ray_rows=self.ray_rows,
            ray_max_segments=self.ray_max_segments,
            ray_validation=self.ray_validation,
            error_mode=self.error_mode,
            max_pixels=self.max_pixels if max_pixels is None else _positive_max_pixels(max_pixels),
            show_contours=self.show_contours,
            label_by=self.label_by,
            label_min_pixels=self.label_min_pixels,
            show_surface_labels=self.show_surface_labels,
            surface_label_method=self.surface_label_method,
            label_font_size=self.label_font_size,
            request_id=request_id,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Encode a versioned, JSON-serializable configuration document."""
        plane = self.plane
        return {
            "schema_version": 2,
            "view": {
                "plane": {
                    "axis": plane.axis,
                    "value": plane.value,
                    "origin": plane.origin,
                    "normal": plane.normal,
                    "up": plane.up,
                },
                "viewport": {
                    "center": self.viewport.center,
                    "extent": self.viewport.extent,
                },
                "pixel_size": self.pixel_size,
                "max_pixels": self.max_pixels,
                "color_by": self.color_by,
                "line_by": self.line_by,
                "universe_depth": self.universe_depth,
                "render_method": self.render_method,
                "ray_rows": self.ray_rows,
                "ray_max_segments": self.ray_max_segments,
                "ray_validation": self.ray_validation,
                "error_mode": self.error_mode,
                "show_contours": self.show_contours,
                "label_by": self.label_by,
                "label_min_pixels": self.label_min_pixels,
                "show_surface_labels": self.show_surface_labels,
                "surface_label_method": self.surface_label_method,
                "label_font_size": self.label_font_size,
                "filter": self.filter.to_dict(),
            },
        }

    @classmethod
    def from_dict(cls, document: Any, *, defaults: "ViewConfig") -> "ViewConfig":
        """Decode a saved view, migrating legacy bounds-only documents."""
        if not isinstance(document, dict):
            raise ValueError("configuration root must be an object")
        schema_version = document.get("schema_version")
        if schema_version not in (1, 2):
            raise ValueError("configuration requires schema_version 1 or 2")
        configuration = document.get("view")
        if not isinstance(configuration, dict):
            raise ValueError("versioned configuration requires a view object")

        plane_config = configuration.get("plane")
        if not isinstance(plane_config, dict):
            raise ValueError("configuration requires a plane object")
        axis = plane_config.get("axis")
        if axis in {"x", "y", "z"}:
            plane = SlicePlane.from_axis(axis, float(plane_config.get("value", 0.0)))
        else:
            plane = SlicePlane.from_arbitrary(
                _triple(plane_config.get("origin"), "plane origin"),
                _triple(plane_config.get("normal"), "plane normal"),
                _triple(plane_config.get("up"), "plane up"),
            )

        pixel_size = configuration.get("pixel_size", defaults.pixel_size)
        if not isinstance(pixel_size, (list, tuple)) or len(pixel_size) != 2:
            raise ValueError("pixel_size must contain two values")
        if schema_version == 1:
            bounds = _finite_bounds(configuration.get("bounds", defaults.bounds))
            viewport = Viewport2D.from_bounds(plane, bounds)
        else:
            raw_viewport = configuration.get("viewport")
            if not isinstance(raw_viewport, dict):
                raise ValueError("schema version 2 requires a viewport object")
            viewport = Viewport2D(
                center=_triple(raw_viewport.get("center"), "viewport center"),
                extent=tuple(raw_viewport.get("extent", ())),
            )
            bounds = viewport.bounds_for(plane)
        return cls(
            plane=plane,
            bounds=bounds,
            viewport=viewport,
            pixel_size=(int(pixel_size[0]), int(pixel_size[1])),
            max_pixels=configuration.get("max_pixels", defaults.max_pixels),
            color_by=configuration.get("color_by", defaults.color_by),
            line_by=configuration.get("line_by", defaults.line_by),
            universe_depth=configuration.get("universe_depth", defaults.universe_depth),
            render_method=configuration.get("render_method", defaults.render_method),
            ray_rows=configuration.get("ray_rows", defaults.ray_rows),
            ray_max_segments=configuration.get("ray_max_segments", defaults.ray_max_segments),
            ray_validation=configuration.get("ray_validation", defaults.ray_validation),
            error_mode=configuration.get("error_mode", defaults.error_mode),
            show_contours=configuration.get("show_contours", defaults.show_contours),
            label_by=configuration.get("label_by", defaults.label_by),
            label_min_pixels=configuration.get("label_min_pixels", defaults.label_min_pixels),
            show_surface_labels=configuration.get("show_surface_labels", defaults.show_surface_labels),
            surface_label_method=configuration.get(
                "surface_label_method", defaults.surface_label_method),
            label_font_size=configuration.get("label_font_size", defaults.label_font_size),
            filter=FilterConfig.from_dict(configuration.get("filter"), default=defaults.filter),
        )
