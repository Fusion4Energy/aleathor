# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Viewport-driven slice rendering for the interactive viewer."""

from __future__ import annotations

from dataclasses import InitVar, dataclass
from time import perf_counter
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from .cache import GridCache
from ..colors import ColorMapper, LegendEntry, ensure_cell_fields, model_color_mapper
from .plane import SlicePlane
from .ray_slice import RaySliceResult, trace_ray_slice, trace_ray_slice_grid, validate_ray_slice


@dataclass(frozen=True)
class RenderRequest:
    plane: SlicePlane
    bounds: Tuple[float, float, float, float]
    pixel_size: Tuple[int, int]
    device_pixel_ratio: float = 1.0
    color_by: str = "material"
    line_by: Optional[str] = "cell"
    universe_depth: int = -1
    render_method: str = "grid"
    ray_rows: int = 200
    ray_max_segments: int = 0
    ray_validation: str = "none"
    show_contours: bool = True
    contour_mode: str = "auto"
    label_by: str = "none"
    label_min_pixels: int = 100
    show_surface_labels: bool = False
    surface_label_method: str = "sparse"
    label_font_size: int = 10
    request_id: int = 0


@dataclass(frozen=True)
class RenderStats:
    elapsed_s: float
    resolution: Tuple[int, int]
    cells_sampled: int
    sample_s: float = 0.0
    color_s: float = 0.0
    cache_s: float = 0.0
    contours_s: float = 0.0
    labels_s: float = 0.0
    contour_segments: int = 0
    contour_mode: str = "none"


ContourSegment = Tuple[Tuple[float, float], Tuple[float, float]]


@dataclass(frozen=True, eq=False)
class ContourSegments:
    """Vector contours stored as binary-serializable coordinate columns."""

    x0: np.ndarray
    y0: np.ndarray
    x1: np.ndarray
    y1: np.ndarray
    _copy: InitVar[bool] = True

    def __post_init__(self, _copy: bool) -> None:
        columns = []
        for value in (self.x0, self.y0, self.x1, self.y1):
            # Public construction copies because publication may outlive its
            # caller. Internal extraction transfers newly allocated buffers.
            column = np.array(
                value, dtype=np.float64, copy=_copy, order="C").reshape(-1)
            column.setflags(write=False)
            columns.append(column)
        if len({column.size for column in columns}) != 1:
            raise ValueError("contour coordinate columns must have equal lengths")
        for name, column in zip(("x0", "y0", "x1", "y1"), columns):
            object.__setattr__(self, name, column)

    @classmethod
    def empty(cls) -> "ContourSegments":
        """Return an empty set with the same column representation."""
        empty = np.empty(0, dtype=np.float64)
        return cls(empty, empty, empty, empty, _copy=False)

    def __len__(self) -> int:
        return int(self.x0.size)

    def __iter__(self) -> Iterator[ContourSegment]:
        """Retain the previous iterable segment interface for callers."""
        for index in range(len(self)):
            yield ((float(self.x0[index]), float(self.y0[index])),
                   (float(self.x1[index]), float(self.y1[index])))

    def __getitem__(self, index):
        """Support the indexing behavior of the former segment list."""
        if isinstance(index, slice):
            return [self[item] for item in range(len(self))[index]]
        return ((float(self.x0[index]), float(self.y0[index])),
                (float(self.x1[index]), float(self.y1[index])))

    def as_line_array(self) -> np.ndarray:
        """Return the Matplotlib-compatible ``(segments, 2, 2)`` form."""
        lines = np.empty((len(self), 2, 2), dtype=np.float64)
        lines[:, 0, 0], lines[:, 0, 1] = self.x0, self.y0
        lines[:, 1, 0], lines[:, 1, 1] = self.x1, self.y1
        return lines

    def as_column_data(self) -> Dict[str, np.ndarray]:
        """Expose the owned contiguous columns directly to Bokeh."""
        return {"x0": self.x0, "y0": self.y0,
                "x1": self.x1, "y1": self.y1}


@dataclass
class RenderResult:
    request_id: int
    image_rgba: np.ndarray
    extent: Tuple[float, float, float, float]
    legend: List[LegendEntry]
    stats: RenderStats
    color_by: str = "material"
    grid_ref: Optional[str] = None
    contour_segments: Optional[Union[ContourSegments, List[ContourSegment]]] = None
    labels: Optional[List[Dict[str, Any]]] = None
    contour_mode: str = "none"
    validation_intervals: Optional[List[Tuple[float, float, float, float]]] = None
    label_font_size: int = 10


class SliceRenderService:
    """Render 2D model slices into RGBA images."""

    def __init__(self, model, cache: Optional[GridCache] = None,
                 color_mapper: Optional[ColorMapper] = None, profiler=None):
        self.model = model
        self.cache = cache or GridCache()
        self.color_mapper = color_mapper or model_color_mapper(model)
        self.profiler = profiler

    def render(self, request: RenderRequest) -> RenderResult:
        started = perf_counter()
        resolution = effective_sample_resolution(request)
        sample_started = perf_counter()
        grid, validation_intervals = self._sample_grid(request, resolution)
        sample_s = perf_counter() - sample_started
        sampled_resolution = _grid_resolution(grid, resolution)
        color_started = perf_counter()
        image, legend = self.color_mapper.map_grid(
            self.model, grid, color_by=request.color_by)
        color_s = perf_counter() - color_started
        cache_started = perf_counter()
        grid_ref = self.cache.put(grid)
        cache_s = perf_counter() - cache_started
        contour_segments = []
        contour_mode = "none"
        contours_started = perf_counter()
        if request.show_contours:
            contour_segments, contour_mode = _render_contours(
                image, grid, _normalized_line_by(request.line_by, request.color_by),
                self.model, request.contour_mode)
        contours_s = perf_counter() - contours_started
        labels_started = perf_counter()
        labels = _grid_labels(
            self.model, grid, request.label_by, request.label_min_pixels,
            request.show_surface_labels and request.show_contours,
            _surface_label_boundary_by(request.line_by, request.color_by),
            request.surface_label_method)
        labels_s = perf_counter() - labels_started
        result = RenderResult(
            request_id=request.request_id,
            image_rgba=image,
            extent=request.bounds,
            legend=legend,
            stats=RenderStats(
                elapsed_s=perf_counter() - started,
                resolution=sampled_resolution,
                cells_sampled=sampled_resolution[0] * sampled_resolution[1],
                sample_s=sample_s, color_s=color_s, cache_s=cache_s,
                contours_s=contours_s,
                labels_s=labels_s,
                contour_segments=len(contour_segments),
                contour_mode=contour_mode,
            ),
            color_by=request.color_by,
            grid_ref=grid_ref,
            contour_segments=contour_segments,
            labels=labels,
            contour_mode=contour_mode,
            validation_intervals=validation_intervals,
            label_font_size=max(1, int(request.label_font_size)),
        )
        profiler = self.profiler
        if profiler is not None and profiler.enabled:
            details = {
                "resolution": list(sampled_resolution),
                "cells_sampled": sampled_resolution[0] * sampled_resolution[1],
            }
            for phase, duration, timestamp in (
                    ("sample", sample_s, sample_started),
                    ("color", color_s, color_started),
                    ("cache", cache_s, cache_started),
                    ("contours", contours_s, contours_started),
                    ("labels", labels_s, labels_started),
                    ("render_total", result.stats.elapsed_s, started)):
                profiler.record(
                    phase, duration, request_id=request.request_id,
                    operation="render", details=details,
                    timestamp_s=timestamp)
        return result

    def _sample_grid(
        self,
        request: RenderRequest,
        resolution: Tuple[int, int],
    ) -> Tuple[Dict[str, Any], List[Tuple[float, float, float, float]]]:
        if request.render_method == "ray":
            ray_rows = max(1, int(request.ray_rows))
            if request.ray_validation == "fast_bidirectional":
                validation = validate_ray_slice(
                    self.model, request.plane, request.bounds, n_rays=ray_rows,
                    universe_depth=request.universe_depth,
                    max_trace_intervals=max(0, int(request.ray_max_segments)))
                return (ray_slice_grid(validation.render, resolution[0]),
                        ray_validation_intervals(validation))
            if request.ray_validation != "none":
                raise ValueError("ray_validation must be 'none' or 'fast_bidirectional'")
            if hasattr(getattr(self.model, "_sys", None), "trace_ray_slice_grid"):
                return trace_ray_slice_grid(
                    self.model, request.plane, request.bounds, nu=resolution[0], nv=ray_rows,
                    universe_depth=request.universe_depth,
                    max_segments=max(0, int(request.ray_max_segments))), []
            # Retain the compact/Python rasterizer for extension-version
            # compatibility and as a reference implementation during rollout.
            ray_result = trace_ray_slice(
                self.model, request.plane, request.bounds, n_rays=ray_rows,
                universe_depth=request.universe_depth,
                max_segments=max(0, int(request.ray_max_segments)))
            return ray_slice_grid(ray_result, resolution[0]), []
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
            ), []
        if plane.origin is None or plane.normal is None:
            raise ValueError("arbitrary render request requires origin and normal")
        return self.model.slice.grid(
            origin=plane.origin,
            normal=plane.normal,
            up=plane.up,
            bounds=request.bounds,
            resolution=resolution,
            universe_depth=request.universe_depth,
        ), []


def ray_validation_intervals(validation) -> List[Tuple[float, float, float, float]]:
    """Convert native CSR findings to viewport rectangles for an overlay."""
    render = validation.render
    half_height = render.row_height / 2.0
    rectangles = []
    for row in range(validation.row_count):
        bottom = render.row_v_centers[row] - half_height
        top = render.row_v_centers[row] + half_height
        for index in range(*validation.row_slice(row).indices(validation.interval_count)):
            rectangles.append((float(validation.u_enter[index]), float(validation.u_exit[index]),
                               float(bottom), float(top)))
    return rectangles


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
    origin, normal, up = _ray_slice_native_plane(result.plane)
    return {
        "nu": n_u, "nv": n_v,
        "u_min": u_min, "u_max": u_max, "v_min": v_min, "v_max": v_max,
        "origin": origin, "normal": normal, "up": up,
        **{name: values.reshape(-1) for name, values in fields.items()},
    }


def _ray_slice_native_plane(plane: SlicePlane):
    """Match the native compact ray-slice orientation for surface labels."""
    if plane.axis == "z":
        return (0.0, 0.0, float(plane.value)), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)
    if plane.axis == "y":
        return (0.0, float(plane.value), 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)
    if plane.axis == "x":
        return (float(plane.value), 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    if plane.origin is None or plane.normal is None:
        raise ValueError("arbitrary ray slice requires plane origin and normal")
    return plane.origin, plane.normal, plane.up or (0.0, 0.0, 1.0)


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


def _render_resolution(
    pixel_size: Tuple[int, int],
    device_pixel_ratio: float = 1.0,
) -> Tuple[int, int]:
    """Apply display scaling without reducing the requested pixel count."""
    width, height = pixel_size
    scale = max(float(device_pixel_ratio), 0.1)
    width = max(1, int(width * scale))
    height = max(1, int(height * scale))
    return width, height


def effective_sample_resolution(request: RenderRequest) -> Tuple[int, int]:
    """Return the raster shape sampled for one immutable render request."""
    width, height = _render_resolution(
        request.pixel_size, request.device_pixel_ratio)
    if request.render_method == "ray":
        height = max(1, int(request.ray_rows))
    return width, height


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
) -> ContourSegments:
    """Convert boundary masks to compact, geometry-equivalent line runs.

    A sampled contour commonly contains hundreds of adjacent pixel edges on
    the same straight boundary.  Keeping every edge as a separate glyph is
    needlessly expensive in browser renderers.  Joining consecutive true
    mask entries preserves the exact sampled contour while greatly reducing
    the number of vector segments sent to Bokeh.
    """
    n_vert = horizontal.shape[0] + 1
    n_horiz = horizontal.shape[1] if horizontal.ndim == 2 else vertical.shape[1] + 1
    dx = (h_max - h_min) / n_horiz
    dy = (v_max - v_min) / n_vert
    # Treat rows as independent sequences. Transposing the vertical mask makes
    # columns the leading dimension and preserves the former deterministic
    # ordering: all horizontal runs, then vertical runs ordered by column.
    h_rows, h_starts, h_stops = _mask_run_indices(horizontal)
    v_columns, v_starts, v_stops = _mask_run_indices(vertical.T)
    horizontal_count = h_starts.size
    count = horizontal_count + v_starts.size
    if count == 0:
        return ContourSegments.empty()

    x0 = np.empty(count, dtype=np.float64)
    y0 = np.empty(count, dtype=np.float64)
    x1 = np.empty(count, dtype=np.float64)
    y1 = np.empty(count, dtype=np.float64)

    x0[:horizontal_count] = h_min + h_starts * dx
    x1[:horizontal_count] = h_min + h_stops * dx
    y0[:horizontal_count] = y1[:horizontal_count] = (
        v_min + (h_rows + 1) * dy)

    x0[horizontal_count:] = x1[horizontal_count:] = (
        h_min + (v_columns + 1) * dx)
    y0[horizontal_count:] = v_min + v_starts * dy
    y1[horizontal_count:] = v_min + v_stops * dy
    # These buffers were allocated for this result and have no other owner.
    return ContourSegments(x0, y0, x1, y1, _copy=False)


def _mask_run_indices(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return row, start and exclusive-stop indices for all true runs."""
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 2:
        raise ValueError("boundary masks must be two-dimensional")
    if not values.size or not np.any(values):
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, empty

    starts = values.copy()
    starts[:, 1:] &= ~values[:, :-1]
    rows, start_indices = np.nonzero(starts)
    del starts

    stops = values.copy()
    stops[:, :-1] &= ~values[:, 1:]
    stop_rows, stop_indices = np.nonzero(stops)
    if not np.array_equal(rows, stop_rows):
        raise RuntimeError("contour run boundary mismatch")
    return rows, start_indices, stop_indices + 1


def _grid_contour_segments(
    grid: Dict[str, Any],
    color_by: str,
    model=None,
) -> ContourSegments:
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
) -> Tuple[Union[ContourSegments, List[ContourSegment]], str]:
    """Render contours as vectors unless raster output is explicitly requested.

    The former automatic 10,000-edge cutoff embedded one-pixel contour marks
    in the RGBA image.  Browser resampling could then erase parts of those
    marks.  Compact collinear runs keep the vector path practical without a
    representation change that depends on model complexity.
    """
    mode = str(mode).lower()
    if mode not in {"auto", "vector", "raster"}:
        raise ValueError("contour_mode must be 'auto', 'vector', or 'raster'")
    horizontal, vertical = _grid_boundary_masks(grid, color_by, model)
    if mode == "auto":
        mode = "vector"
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
    show_surface_labels: bool = False,
    surface_boundary_by: Optional[str] = "cell",
    surface_label_method: str = "sparse",
) -> List[Dict[str, Any]]:
    label_by = _normalized_label_by(label_by)
    if label_by == "none" and not show_surface_labels:
        return []
    n_horiz, n_vert, h_min, h_max, v_min, v_max = _grid_geometry(grid)
    labels = []
    surface_boxes = []

    def cluster_surfaces(raw_labels):
        """Keep coincident provenance participants as one readable label."""
        clusters = {}
        for label in raw_labels:
            # Pixel coincidence alone does not prove a common physical
            # crossing: dense, distinct curves can quantize to the same cell.
            # Native provenance may supply an explicit causal-group key; only
            # that key authorizes a stacked label.
            group = label.get("coincident_group")
            key = ("group", group) if group is not None else (
                "label", int(label["id"]), int(label["px"]),
                int(label["py"]))
            clusters.setdefault(key, []).append(label)
        clustered = []
        for group in clusters.values():
            group = sorted(group, key=lambda item: item["id"])
            if len(group) == 1:
                clustered.append(group[0])
                continue
            label = dict(group[0])
            label["surface_ids"] = [item["id"] for item in group]
            label["text"] = "\n".join(f"S{item['id']}" for item in group)
            clustered.append(label)
        return clustered

    def add(raw_labels, prefix: str, kind: str) -> None:
        for label in raw_labels:
            px, py = float(label["px"]), float(label["py"])
            anchor_x = h_min + (px + 0.5) / n_horiz * (h_max - h_min)
            anchor_y = v_min + (py + 0.5) / n_vert * (v_max - v_min)
            value = label["id"]
            text = label.get("text", f"{prefix}{value}")
            display_px, display_py = px, py
            if kind == "surface":
                # Conservative glyph estimate in image pixels. Native code owns
                # contour correctness; this layer owns text-box separation.
                half_w = max(18.0, 4.0 * max(map(len, text.splitlines())) + 6.0)
                half_h = 9.0 * len(text.splitlines())
                placed = False
                for ox, oy in ((0, 0), (0, 18), (0, -18), (18, 0), (-18, 0),
                               (0, 36), (0, -36)):
                    tx, ty = px + ox, py + oy
                    if all(abs(tx - bx) >= half_w + bw or abs(ty - by) >= half_h + bh
                           for bx, by, bw, bh in surface_boxes):
                        display_px, display_py = tx, ty
                        surface_boxes.append((tx, ty, half_w, half_h))
                        placed = True
                        break
                if not placed:
                    # A bounded presentation policy is preferable to drawing
                    # unreadable overprinted IDs. The native anchor remains
                    # available through selection/hover paths.
                    continue
            x = h_min + (display_px + 0.5) / n_horiz * (h_max - h_min)
            y = v_min + (display_py + 0.5) / n_vert * (v_max - v_min)
            labels.append({
                "x": x, "y": y, "anchor_x": anchor_x, "anchor_y": anchor_y,
                "leader": kind == "surface" and (display_px != px or display_py != py),
                "text": text, "id": value, "kind": kind,
            })
    if label_by != "none":
        try:
            add(model.slice.labels(grid, min_pixels=int(min_pixels), label_by=label_by),
                "C" if label_by == "cell" else "M", label_by)
        except Exception:
            pass
    if show_surface_labels and surface_boundary_by is not None:
        try:
            add(cluster_surfaces(model.slice.surface_labels(
                    grid, margin=20, boundary_by=surface_boundary_by,
                    method=surface_label_method)),
                "S", "surface")
        except Exception:
            pass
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


def _surface_label_boundary_by(line_by: Optional[str], color_by: str) -> str:
    """Return the closest native surface-label visibility filter.

    libalea currently filters surface labels by cell or material boundaries;
    for universe/fill contours we retain the useful cell-boundary fallback.
    """
    contour_by = _normalized_line_by(line_by, color_by)
    return contour_by if contour_by in {"cell", "material"} else "cell"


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
