# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Viewport-driven slice rendering for the interactive viewer."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .cache import GridCache
from .colors import ColorMapper, LegendEntry
from .plane import SlicePlane


@dataclass(frozen=True)
class RenderRequest:
    plane: SlicePlane
    bounds: Tuple[float, float, float, float]
    pixel_size: Tuple[int, int]
    device_pixel_ratio: float = 1.0
    color_by: str = "material"
    universe_depth: int = -1
    error_mode: str = "none"
    max_pixels: int = 1_000_000
    request_id: int = 0


@dataclass(frozen=True)
class RenderStats:
    elapsed_s: float
    resolution: Tuple[int, int]
    cells_sampled: int


@dataclass
class RenderResult:
    request_id: int
    image_rgba: np.ndarray
    extent: Tuple[float, float, float, float]
    legend: List[LegendEntry]
    stats: RenderStats
    grid_ref: Optional[str] = None


class SliceRenderService:
    """Render 2D model slices into RGBA images."""

    def __init__(self, model, cache: Optional[GridCache] = None,
                 color_mapper: Optional[ColorMapper] = None):
        self.model = model
        self.cache = cache or GridCache()
        self.color_mapper = color_mapper or ColorMapper()

    def render(self, request: RenderRequest) -> RenderResult:
        started = perf_counter()
        resolution = _capped_resolution(
            request.pixel_size,
            request.device_pixel_ratio,
            request.max_pixels,
        )
        grid = self._sample_grid(request, resolution)
        image, legend = self.color_mapper.map_grid(
            self.model, grid, color_by=request.color_by)
        if request.error_mode != "none":
            image = self.color_mapper.apply_errors(image, grid)
        grid_ref = self.cache.put(grid)
        return RenderResult(
            request_id=request.request_id,
            image_rgba=image,
            extent=request.bounds,
            legend=legend,
            stats=RenderStats(
                elapsed_s=perf_counter() - started,
                resolution=resolution,
                cells_sampled=resolution[0] * resolution[1],
            ),
            grid_ref=grid_ref,
        )

    def _sample_grid(
        self,
        request: RenderRequest,
        resolution: Tuple[int, int],
    ) -> Dict[str, Any]:
        plane = request.plane
        if plane.axis is not None:
            return self.model.slice.grid(
                axis=plane.axis,
                value=plane.value,
                bounds=request.bounds,
                resolution=resolution,
                universe_depth=request.universe_depth,
                error_mode=request.error_mode,
            )
        if plane.origin is None or plane.normal is None:
            raise ValueError("arbitrary render request requires origin and normal")
        return self.model.slice.grid(
            origin=plane.origin,
            normal=plane.normal,
            up=plane.up,
            bounds=request.bounds,
            resolution=resolution,
            universe_depth=request.universe_depth,
            error_mode=request.error_mode,
        )


def _capped_resolution(
    pixel_size: Tuple[int, int],
    device_pixel_ratio: float = 1.0,
    max_pixels: int = 1_000_000,
) -> Tuple[int, int]:
    width, height = pixel_size
    scale = max(float(device_pixel_ratio), 0.1)
    width = max(1, int(width * scale))
    height = max(1, int(height * scale))
    max_pixels = max(1, int(max_pixels))
    pixels = width * height
    if pixels <= max_pixels:
        return width, height
    factor = (max_pixels / pixels) ** 0.5
    return max(1, int(width * factor)), max(1, int(height * factor))
