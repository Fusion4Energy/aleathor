# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Viewer state objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

from .plane import SlicePlane
from .viewport import Viewport2D


Bounds2D = Tuple[float, float, float, float]


@dataclass
class ViewerState:
    """Mutable state for a 2D slice viewer."""

    axis: str = "z"
    value: float = 0.0
    bounds: Union[Bounds2D, str] = "auto"
    viewport: Optional[Viewport2D] = None
    pixel_size: Tuple[int, int] = (700, 520)
    max_pixels: int = 1_000_000
    color_by: str = "material"
    line_by: str = "cell"
    universe_depth: int = -1
    render_method: str = "grid"
    ray_rows: int = 200
    ray_max_segments: int = 0
    ray_validation: str = "none"
    error_mode: str = "none"
    show_contours: bool = True
    label_by: str = "none"
    label_min_pixels: int = 100
    show_surface_labels: bool = False
    surface_label_method: str = "sparse"
    label_font_size: int = 10
    selection: Optional[Dict[str, Any]] = None
    selected_cell_id: Optional[int] = None
    selected_point: Optional[Tuple[float, float, float]] = None

    def normalized_viewport(self, plane: Optional[SlicePlane] = None) -> Viewport2D:
        """Return canonical center/extent state, importing legacy bounds."""
        plane = plane or SlicePlane.from_axis(self.axis, self.value)
        if self.bounds == "auto" and self.viewport is not None:
            self.viewport.bounds_for(plane)
            return self.viewport
        concrete_bounds = self._concrete_bounds()
        if self.viewport is not None:
            try:
                if self.viewport.bounds_for(plane) == concrete_bounds:
                    return self.viewport
            except ValueError:
                pass
        return Viewport2D.from_bounds(plane, concrete_bounds)

    def normalized_bounds(self, plane: Optional[SlicePlane] = None) -> Bounds2D:
        """Return concrete render bounds derived from the viewport.

        Automatic geometry bounds are intentionally conservative for the first
        implementation. A later pass can use model bounding boxes to derive
        axis-specific defaults.
        """
        plane = plane or SlicePlane.from_axis(self.axis, self.value)
        return self.normalized_viewport(plane).bounds_for(plane)

    def set_viewport(self, viewport: Viewport2D, plane: SlicePlane) -> None:
        """Synchronize canonical viewport state and its legacy bounds mirror."""
        if not isinstance(viewport, Viewport2D):
            raise TypeError("viewport must be a Viewport2D")
        self.viewport = viewport
        self.bounds = viewport.bounds_for(plane)

    def _concrete_bounds(self) -> Bounds2D:
        if self.bounds == "auto":
            return (-10.0, 10.0, -10.0, 10.0)
        if not isinstance(self.bounds, tuple) or len(self.bounds) != 4:
            raise ValueError("bounds must be 'auto' or a 4-tuple")
        return tuple(float(v) for v in self.bounds)

    def normalized_pixel_size(self) -> Tuple[int, int]:
        width, height = self.pixel_size
        width = max(1, int(width))
        height = max(1, int(height))
        return width, height

    def normalized_max_pixels(self) -> int:
        return max(1, int(self.max_pixels))
