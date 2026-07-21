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
from .colors import ColorMapper, LegendEntry, ensure_cell_fields
from .plane import SlicePlane
from .ray_slice import RaySliceResult, trace_ray_slice


@dataclass(frozen=True)
class RenderRequest:
    plane: SlicePlane
    bounds: Tuple[float, float, float, float]
    pixel_size: Tuple[int, int]
    device_pixel_ratio: float = 1.0
    color_by: str = "material"
    line_by: Optional[str] = None
    universe_depth: int = -1
    render_method: str = "grid"
    ray_rows: int = 200
    ray_max_segments: int = 0
    error_mode: str = "none"
    max_pixels: int = 1_000_000
    show_contours: bool = True
    contour_mode: str = "auto"
    label_by: str = "none"
    label_min_pixels: int = 100
    request_id: int = 0


@dataclass(frozen=True)
class RenderStats:
    elapsed_s: float
    resolution: Tuple[int, int]
    cells_sampled: int
    sample_s: float = 0.0
    color_s: float = 0.0
    contours_s: float = 0.0
    labels_s: float = 0.0
    contour_segments: int = 0
    contour_mode: str = "none"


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
    contour_mode: str = "none"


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
        phase_started = perf_counter()
        grid = self._sample_grid(request, resolution)
        sample_s = perf_counter() - phase_started
        sampled_resolution = _grid_resolution(grid, resolution)
        phase_started = perf_counter()
        image, legend = self.color_mapper.map_grid(
            self.model, grid, color_by=request.color_by)
        if request.error_mode != "none":
            image = self.color_mapper.apply_errors(image, grid)
        color_s = perf_counter() - phase_started
        grid_ref = self.cache.put(grid)
        contour_segments = []
        contour_mode = "none"
        phase_started = perf_counter()
        if request.show_contours:
            contour_segments, contour_mode = _render_contours(
                image, grid, _normalized_line_by(request.line_by, request.color_by),
                self.model, request.contour_mode)
        contours_s = perf_counter() - phase_started
        phase_started = perf_counter()
        labels = _grid_labels(
            self.model, grid, request.label_by, request.label_min_pixels)
        labels_s = perf_counter() - phase_started
        return RenderResult(
            request_id=request.request_id,
            image_rgba=image,
            extent=request.bounds,
            legend=legend,
            stats=RenderStats(
                elapsed_s=perf_counter() - started,
                resolution=sampled_resolution,
                cells_sampled=sampled_resolution[0] * sampled_resolution[1],
                sample_s=sample_s,
                color_s=color_s,
                contours_s=contours_s,
                labels_s=labels_s,
                contour_segments=len(contour_segments),
                contour_mode=contour_mode,
            ),
            grid_ref=grid_ref,
            contour_segments=contour_segments,
            labels=labels,
            contour_mode=contour_mode,
        )

    def _sample_grid(
        self,
        request: RenderRequest,
        resolution: Tuple[int, int],
    ) -> Dict[str, Any]:
        if request.render_method == "ray":
            ray_rows = max(1, int(request.ray_rows))
            ray_result = trace_ray_slice(
                self.model, request.plane, request.bounds, n_rays=ray_rows,
                universe_depth=request.universe_depth,
                max_segments=max(0, int(request.ray_max_segments)))
            return ray_slice_grid(ray_result, resolution[0])
        if request.render_method != "grid":
            raise ValueError("render_method must be 'grid' or 'ray'")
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


def ray_slice_grid(result: RaySliceResult, n_u: int) -> Dict[str, Any]:
    """Rasterize compact U intervals for the shared viewer presentation path."""
    n_u = int(n_u)
    if n_u < 1:
        raise ValueError("ray-slice raster width must be positive")
    n_v = result.row_count
    u_min, u_max, v_min, v_max = result.bounds
    shape = (n_v, n_u)
    fields = {
        "cell_ids": np.full(shape, -1, dtype=np.intc),
        "material_ids": np.zeros(shape, dtype=np.intc),
        "densities": np.zeros(shape, dtype=float),
        "universe_ids": np.full(shape, -1, dtype=np.intc),
        "fill_universe_ids": np.zeros(shape, dtype=np.intc),
        "importances": np.zeros(shape, dtype=float),
        "errors": np.zeros(shape, dtype=np.uint8),
    }
    interval_fields = {
        "cell_ids": result.projected_cell_ids,
        "material_ids": result.projected_material_ids,
        "densities": result.densities,
        "universe_ids": result.projected_universe_ids,
        "fill_universe_ids": result.projected_fill_universes,
        "importances": result.importances,
    }
    du = (u_max - u_min) / n_u
    for row in range(n_v):
        for index in range(*result.row_slice(row).indices(result.segment_count)):
            left, right = result.u_enter[index], result.u_exit[index]
            lo = max(0, int(np.ceil((left - u_min) / du - 0.5)))
            hi = min(n_u, int(np.ceil((right - u_min) / du - 0.5)))
            if hi <= lo:
                continue
            for name, values in interval_fields.items():
                fields[name][row, lo:hi] = values[index]
            if result.resolution_flags[index] & 0x1:
                fields["errors"][row, lo:hi] = 3
    return {
        "nu": n_u, "nv": n_v,
        "u_min": u_min, "u_max": u_max, "v_min": v_min, "v_max": v_max,
        **{name: values.reshape(-1) for name, values in fields.items()},
    }


def _grid_resolution(grid: Dict[str, Any], fallback: Tuple[int, int]) -> Tuple[int, int]:
    if "nu" in grid and "nv" in grid:
        return int(grid["nu"]), int(grid["nv"])
    if "nx" in grid and "ny" in grid:
        return int(grid["nx"]), int(grid["ny"])
    if "nx" in grid and "nz" in grid:
        return int(grid["nx"]), int(grid["nz"])
    if "ny" in grid and "nz" in grid:
        return int(grid["ny"]), int(grid["nz"])
    return fallback


def grid_array(grid: Dict[str, Any], key: str) -> np.ndarray:
    """Return ``grid[key]`` as an ndarray, converting and caching it in place.

    Grid fields are normally NumPy arrays. The fallback also accepts external
    list-based grids used by callers and tests.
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


_VECTOR_CONTOUR_SEGMENT_LIMIT = 10_000


def _grid_boundary_masks(
    grid: Dict[str, Any], color_by: str, model=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return horizontal and vertical boundary masks for a sampled grid."""
    n_horiz, n_vert, h_min, h_max, v_min, v_max = _grid_geometry(grid)
    contour_ids = _contour_ids(grid, color_by, model)
    ids = np.asarray(contour_ids).reshape(n_vert, n_horiz)
    horizontal = ids[:-1, :] != ids[1:, :]
    vertical = ids[:, :-1] != ids[:, 1:]
    return horizontal, vertical


def _boundary_masks_to_segments(
    horizontal: np.ndarray,
    vertical: np.ndarray,
    h_min: float, h_max: float, v_min: float, v_max: float,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Convert boundary masks to Bokeh's small-vector contour format."""
    n_vert = horizontal.shape[0] + 1
    n_horiz = horizontal.shape[1] if horizontal.ndim == 2 else vertical.shape[1] + 1
    dx = (h_max - h_min) / n_horiz
    dy = (v_max - v_min) / n_vert
    segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

    # Horizontal boundary segments between vertically adjacent cells. np.nonzero
    # returns indices in row-major (y, x) order, matching the original loops.
    if horizontal.size:
        yb, xb = np.nonzero(horizontal)
        x0 = (h_min + xb * dx).tolist()
        x1 = (h_min + (xb + 1) * dx).tolist()
        yv = (v_min + (yb + 1) * dy).tolist()
        segments.extend(zip(zip(x0, yv), zip(x1, yv)))

    # Vertical boundary segments between horizontally adjacent cells.
    if vertical.size:
        yb, xb = np.nonzero(vertical)
        xh = (h_min + (xb + 1) * dx).tolist()
        y0 = (v_min + yb * dy).tolist()
        y1 = (v_min + (yb + 1) * dy).tolist()
        segments.extend(zip(zip(xh, y0), zip(xh, y1)))

    return segments


def _grid_contour_segments(
    grid: Dict[str, Any],
    color_by: str,
    model=None,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Return vector contour segments for a sampled grid."""
    _, _, h_min, h_max, v_min, v_max = _grid_geometry(grid)
    horizontal, vertical = _grid_boundary_masks(grid, color_by, model)
    return _boundary_masks_to_segments(
        horizontal, vertical, h_min, h_max, v_min, v_max)


def _composite_raster_contours(
    image: np.ndarray, horizontal: np.ndarray, vertical: np.ndarray,
) -> None:
    """Overlay grid boundaries in-place without creating Bokeh line objects."""
    edge = np.zeros(image.shape[:2], dtype=bool)
    if horizontal.size:
        edge[1:, :] |= horizontal
    if vertical.size:
        edge[:, 1:] |= vertical
    image[edge] = (0, 0, 0, 255)


def _render_contours(
    image: np.ndarray, grid: Dict[str, Any], color_by: str, model,
    mode: str,
) -> Tuple[List[Tuple[Tuple[float, float], Tuple[float, float]]], str]:
    """Render contours as Bokeh vectors or raster pixels according to policy."""
    mode = str(mode).lower()
    if mode not in {"auto", "vector", "raster"}:
        raise ValueError("contour_mode must be 'auto', 'vector', or 'raster'")
    horizontal, vertical = _grid_boundary_masks(grid, color_by, model)
    count = int(horizontal.sum() + vertical.sum())
    if mode == "auto":
        mode = "raster" if count > _VECTOR_CONTOUR_SEGMENT_LIMIT else "vector"
    if mode == "raster":
        _composite_raster_contours(image, horizontal, vertical)
        return [], "raster"
    _, _, h_min, h_max, v_min, v_max = _grid_geometry(grid)
    return _boundary_masks_to_segments(
        horizontal, vertical, h_min, h_max, v_min, v_max), "vector"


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
    if model is not None:
        ensure_cell_fields(model, grid)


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
