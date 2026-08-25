# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Viewer state objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union


Bounds2D = Tuple[float, float, float, float]


@dataclass
class ViewerState:
    """Mutable state for a 2D slice viewer."""

    axis: str = "z"
    value: float = 0.0
    bounds: Union[Bounds2D, str] = "auto"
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
    surface_label_method: str = "curves"
    label_font_size: int = 10
    selection: Optional[Dict[str, Any]] = None
    selected_cell_id: Optional[int] = None
    selected_point: Optional[Tuple[float, float, float]] = None

    def normalized_bounds(self) -> Bounds2D:
        """Return concrete bounds for v1.

        Automatic geometry bounds are intentionally conservative for the first
        implementation. A later pass can use model bounding boxes to derive
        axis-specific defaults.
        """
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
