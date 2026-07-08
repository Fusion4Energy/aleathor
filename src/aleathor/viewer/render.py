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
    line_by: Optional[str] = None
    universe_depth: int = -1
    error_mode: str = "none"
    max_pixels: int = 1_000_000
    show_contours: bool = True
    label_by: str = "none"
    label_min_pixels: int = 100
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
    contour_segments: Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = None
    labels: Optional[List[Dict[str, Any]]] = None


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
        contour_segments = []
        if request.show_contours:
            contour_segments = _grid_contour_segments(
                grid, _normalized_line_by(request.line_by, request.color_by), self.model)
        labels = _grid_labels(
            self.model, grid, request.label_by, request.label_min_pixels)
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
            contour_segments=contour_segments,
            labels=labels,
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


def grid_array(grid: Dict[str, Any], key: str) -> np.ndarray:
    """Return ``grid[key]`` as an ndarray, converting and caching it in place.

    The sampler returns per-pixel fields as Python lists. The color mapper and
    the contour pass both consume them; converting on first access and storing
    the array back means each field is turned into an ndarray at most once,
    only when actually used (e.g. coloring by cell never converts material_ids).
    """
    value = grid[key]
    if not isinstance(value, np.ndarray):
        value = np.asarray(value)
        grid[key] = value
    return value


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


def _grid_contour_segments(
    grid: Dict[str, Any],
    color_by: str,
    model=None,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    n_horiz, n_vert, h_min, h_max, v_min, v_max = _grid_geometry(grid)
    contour_ids = _contour_ids(grid, color_by, model)
    ids = np.asarray(contour_ids).reshape(n_vert, n_horiz)  # already an ndarray
    dx = (h_max - h_min) / n_horiz
    dy = (v_max - v_min) / n_vert
    segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

    # Horizontal boundary segments between vertically adjacent cells. np.nonzero
    # returns indices in row-major (y, x) order, matching the original loops.
    if n_vert > 1:
        yb, xb = np.nonzero(ids[:-1, :] != ids[1:, :])
        x0 = (h_min + xb * dx).tolist()
        x1 = (h_min + (xb + 1) * dx).tolist()
        yv = (v_min + (yb + 1) * dy).tolist()
        segments.extend(zip(zip(x0, yv), zip(x1, yv)))

    # Vertical boundary segments between horizontally adjacent cells.
    if n_horiz > 1:
        yb, xb = np.nonzero(ids[:, :-1] != ids[:, 1:])
        xh = (h_min + (xb + 1) * dx).tolist()
        y0 = (v_min + yb * dy).tolist()
        y1 = (v_min + (yb + 1) * dy).tolist()
        segments.extend(zip(zip(xh, y0), zip(xh, y1)))

    return segments


def _grid_geometry(grid: Dict[str, Any]) -> Tuple[int, int, float, float, float, float]:
    if "nu" in grid and "nv" in grid:
        return (
            int(grid["nu"]), int(grid["nv"]),
            float(grid["u_min"]), float(grid["u_max"]),
            float(grid["v_min"]), float(grid["v_max"]),
        )
    if "nx" in grid and "ny" in grid:
        return (
            int(grid["nx"]), int(grid["ny"]),
            float(grid["x_min"]), float(grid["x_max"]),
            float(grid["y_min"]), float(grid["y_max"]),
        )
    if "nx" in grid and "nz" in grid:
        return (
            int(grid["nx"]), int(grid["nz"]),
            float(grid["x_min"]), float(grid["x_max"]),
            float(grid["z_min"]), float(grid["z_max"]),
        )
    if "ny" in grid and "nz" in grid:
        return (
            int(grid["ny"]), int(grid["nz"]),
            float(grid["y_min"]), float(grid["y_max"]),
            float(grid["z_min"]), float(grid["z_max"]),
        )
    raise ValueError("cannot determine grid geometry")


def _contour_ids(grid: Dict[str, Any], color_by: str, model=None):
    if color_by == "material":
        return grid_array(grid, "material_ids")
    if color_by == "universe":
        _ensure_line_fields(grid, model)
        return grid_array(grid, "universe_ids")
    if color_by == "fill":
        _ensure_line_fields(grid, model)
        return grid_array(grid, "fill_universe_ids")
    return grid_array(grid, "cell_ids")


def _ensure_line_fields(grid: Dict[str, Any], model) -> None:
    if "universe_ids" in grid and "fill_universe_ids" in grid:
        return
    cell_ids = grid.get("cell_ids")
    if cell_ids is None or model is None:
        return

    universe_ids = []
    fill_universe_ids = []
    cache = {}
    for cell_id in cell_ids:
        if cell_id < 0:
            universe_ids.append(-1)
            fill_universe_ids.append(0)
            continue
        if cell_id not in cache:
            try:
                cell = model.get_cell(cell_id)
                cache[cell_id] = (cell.universe, cell.fill or 0)
            except Exception:
                cache[cell_id] = (-1, 0)
        universe_id, fill_universe_id = cache[cell_id]
        universe_ids.append(universe_id)
        fill_universe_ids.append(fill_universe_id)

    grid.setdefault("universe_ids", universe_ids)
    grid.setdefault("fill_universe_ids", fill_universe_ids)


def _grid_labels(
    model,
    grid: Dict[str, Any],
    label_by: str,
    min_pixels: int,
) -> List[Dict[str, Any]]:
    label_by = _normalized_label_by(label_by)
    if label_by == "none":
        return []
    n_horiz, n_vert, h_min, h_max, v_min, v_max = _grid_geometry(grid)
    try:
        raw_labels = model.slice.labels(
            grid, min_pixels=int(min_pixels), label_by=label_by)
    except Exception:
        return []
    prefix = "C" if label_by == "cell" else "M"
    labels = []
    for label in raw_labels:
        x = h_min + (float(label["px"]) + 0.5) / n_horiz * (h_max - h_min)
        y = v_min + (float(label["py"]) + 0.5) / n_vert * (v_max - v_min)
        value = label["id"]
        labels.append({
            "x": x,
            "y": y,
            "text": f"{prefix}{value}",
            "id": value,
            "kind": label_by,
        })
    return labels


def _normalized_label_by(label_by: Optional[str]) -> str:
    if label_by is None:
        return "none"
    key = str(label_by).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "none": "none",
        "off": "none",
        "false": "none",
        "cell": "cell",
        "cells": "cell",
        "cell_id": "cell",
        "material": "material",
        "materials": "material",
        "mat": "material",
        "material_id": "material",
    }
    if key not in aliases:
        raise ValueError("label_by must be 'none', 'cell', or 'material'")
    return aliases[key]


def _normalized_line_by(line_by: Optional[str], color_by: str) -> str:
    if line_by is None or line_by == "auto":
        return "cell"
    key = str(line_by).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "cell": "cell",
        "cells": "cell",
        "cell_id": "cell",
        "material": "material",
        "materials": "material",
        "mat": "material",
        "material_id": "material",
        "universe": "universe",
        "universes": "universe",
        "universe_id": "universe",
        "fill": "fill",
        "fill_universe": "fill",
        "fill_universe_id": "fill",
    }
    if key not in aliases:
        raise ValueError("line_by must be 'auto', 'cell', 'material', 'universe', or 'fill'")
    return aliases[key]
