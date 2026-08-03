# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Color mapping for viewer render results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


RGBA = Tuple[int, int, int, int]


@dataclass(frozen=True)
class LegendEntry:
    value: Any
    label: str
    color: RGBA


_COLOR_BY_GRID_KEYS = {
    "cell": "cell_ids",
    "material": "material_ids",
    "density": "densities",
    "universe": "universe_ids",
    "fill": "fill_universe_ids",
    "importance": "importances",
}

_ALIASES = {
    "cell": "cell",
    "cells": "cell",
    "cell_id": "cell",
    "material": "material",
    "materials": "material",
    "mat": "material",
    "material_id": "material",
    "density": "density",
    "densities": "density",
    "universe": "universe",
    "universes": "universe",
    "fill": "fill",
    "fill_universe": "fill",
    "importance": "importance",
    "importances": "importance",
}

_CONTINUOUS = {"density", "importance"}

# Keep this public: the Panel colorbar must use the same gradient as the
# renderer's RGBA image rather than a look-alike palette defined in CSS.
CONTINUOUS_COLOR_STOPS = (
    (68, 1, 84),
    (59, 82, 139),
    (33, 145, 140),
    (94, 201, 98),
    (253, 231, 37),
)


def normalize_color_by(color_by: Optional[str]) -> str:
    if color_by is None:
        return "material"
    key = str(color_by).strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return _ALIASES[key]
    except KeyError as exc:
        allowed = ", ".join(sorted(set(_ALIASES.values())))
        raise ValueError(f"color_by must be one of: {allowed}; got {color_by!r}") from exc


def color_grid_key(color_by: Optional[str]) -> str:
    """Return the sampled-grid field used by one colour mode."""
    return _COLOR_BY_GRID_KEYS[normalize_color_by(color_by)]


def is_continuous_color_by(color_by: Optional[str]) -> bool:
    return normalize_color_by(color_by) in _CONTINUOUS


def _tab_colors() -> List[RGBA]:
    base = [
        (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
        (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
        (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120),
        (152, 223, 138), (255, 152, 150), (197, 176, 213), (196, 156, 148),
        (247, 182, 210), (199, 199, 199), (219, 219, 141), (158, 218, 229),
    ]
    return [(r, g, b, 255) for r, g, b in base]


# Built once; the palette is constant at runtime.
_PALETTE = _tab_colors()

# Reserved colors for special ids (never consume a palette slot).
_VOID_COLOR: RGBA = (235, 235, 235, 255)   # id < 0
_ZERO_COLOR: RGBA = (250, 250, 250, 255)   # id == 0

# Only build a dense direct-index LUT when the id span is this compact relative
# to the number of distinct ids; otherwise fall back to np.unique inverse map.
_DENSE_LUT_MAX_SPAN = 1 << 20


def _legend(values: List[int], colors: List[RGBA]) -> List[LegendEntry]:
    return [
        LegendEntry(value=value, label=str(value), color=color)
        for value, color in zip(values, colors)
    ]


def _grid_shape(grid: Dict[str, Any]) -> Tuple[int, int]:
    if "nx" in grid and "ny" in grid:
        return int(grid["ny"]), int(grid["nx"])
    if "nx" in grid and "nz" in grid:
        return int(grid["nz"]), int(grid["nx"])
    if "ny" in grid and "nz" in grid:
        return int(grid["nz"]), int(grid["ny"])
    if "nu" in grid and "nv" in grid:
        return int(grid["nv"]), int(grid["nu"])
    raise ValueError("cannot determine grid shape")


def ensure_cell_fields(model, grid: Dict[str, Any]) -> None:
    """Add derived fields by looking up each distinct cell only once."""
    required = ("densities", "universe_ids", "fill_universe_ids", "importances")
    if all(key in grid for key in required):
        return
    cell_ids = grid.get("cell_ids")
    if cell_ids is None:
        return
    ids = np.asarray(cell_ids)
    unique, inverse = np.unique(ids, return_inverse=True)
    densities = np.zeros(unique.size, dtype=float)
    universe_ids = np.full(unique.size, -1, dtype=np.intc)
    fill_ids = np.zeros(unique.size, dtype=np.intc)
    importances = np.zeros(unique.size, dtype=float)
    for index, cell_id in enumerate(unique):
        if cell_id < 0:
            continue
        try:
            cell = model.get_cell(int(cell_id))
            densities[index] = getattr(cell, "density", 0.0)
            universe_ids[index] = getattr(cell, "universe", -1)
            fill_ids[index] = getattr(cell, "fill", 0) or 0
            importances[index] = getattr(cell, "importance", 1.0)
        except KeyError:
            continue
    grid.setdefault("densities", densities[inverse])
    grid.setdefault("universe_ids", universe_ids[inverse])
    grid.setdefault("fill_universe_ids", fill_ids[inverse])
    grid.setdefault("importances", importances[inverse])


def _ensure_color_fields(model, grid: Dict[str, Any]) -> None:
    """Backward-compatible private alias for derived viewer fields."""
    ensure_cell_fields(model, grid)


class ColorMapper:
    """Convert slice grid fields into RGBA images and legends.

    Categorical color assignment is cached per ``color_by`` category: an id is
    assigned a palette color the first time it is ever seen and keeps that color
    for the lifetime of the mapper. This keeps a given cell/material the same
    color across zoom/pan/re-renders regardless of which ids happen to be
    visible, and lets each render paint the image with a single vectorized
    lookup instead of a per-value mask loop.
    """

    def __init__(self) -> None:
        self._registry: Dict[str, Dict[int, RGBA]] = {}
        self._next_index: Dict[str, int] = {}

    def map_grid(
        self,
        model,
        grid: Dict[str, Any],
        color_by: Optional[str] = "material",
    ) -> Tuple[np.ndarray, List[LegendEntry]]:
        color_by = normalize_color_by(color_by)
        if color_by not in ("cell", "material"):
            _ensure_color_fields(model, grid)
        key = _COLOR_BY_GRID_KEYS[color_by]
        # Convert the list field to an ndarray once and cache it back into the
        # grid so the contour pass reuses it instead of re-converting.
        values = grid[key]
        if not isinstance(values, np.ndarray):
            values = np.asarray(values)
            grid[key] = values
        shape = _grid_shape(grid)
        if values.size != shape[0] * shape[1]:
            raise ValueError("grid field size does not match grid dimensions")
        data = values.reshape(shape)
        if color_by in _CONTINUOUS:
            cell_ids = grid.get("cell_ids")
            valid = None
            if cell_ids is not None:
                valid = np.asarray(cell_ids).reshape(shape) >= 0
            return self._continuous(data, valid)
        return self._categorical(data, color_by)

    def _color_for(self, color_by: str, value: int) -> RGBA:
        """Return the cached color for ``value``, assigning one on first sight."""
        registry = self._registry.setdefault(color_by, {})
        color = registry.get(value)
        if color is not None:
            return color
        if value < 0:
            color = _VOID_COLOR
        elif value == 0:
            color = _ZERO_COLOR
        else:
            index = self._next_index.get(color_by, 0)
            color = _PALETTE[index % len(_PALETTE)]
            self._next_index[color_by] = index + 1
        registry[value] = color
        return color

    def color_for(self, color_by: str, value: int) -> RGBA:
        """Return the stable categorical colour assigned to one identifier."""
        color_by = normalize_color_by(color_by)
        if color_by in _CONTINUOUS:
            raise ValueError("continuous quantities do not have one identifier colour")
        return self._color_for(color_by, int(value))

    def apply_errors(self, image: np.ndarray, grid: Dict[str, Any]) -> np.ndarray:
        errors = grid.get("errors")
        if errors is None:
            return image
        shape = _grid_shape(grid)
        err = np.asarray(errors).reshape(shape)
        out = image.copy()
        out[err == 1] = (220, 30, 30, 255)
        out[err == 2] = (255, 160, 30, 255)
        return out

    def _categorical(
        self, data: np.ndarray, color_by: str = "cell"
    ) -> Tuple[np.ndarray, List[LegendEntry]]:
        if np.issubdtype(data.dtype, np.integer):
            lo = int(data.min())
            span = int(data.max()) - lo + 1
            if 0 < span <= _DENSE_LUT_MAX_SPAN:
                return self._categorical_dense(data, color_by, lo, span)
        return self._categorical_sparse(data, color_by)

    def _categorical_dense(
        self, data: np.ndarray, color_by: str, lo: int, span: int
    ) -> Tuple[np.ndarray, List[LegendEntry]]:
        """Compact-id path: bincount discovery + direct-index LUT gather, O(N)."""
        shifted = (data.astype(np.intp, copy=False) - lo).reshape(-1)
        present_idx = np.flatnonzero(np.bincount(shifted, minlength=span))
        present = (present_idx + lo).tolist()
        colors = [self._color_for(color_by, v) for v in present]
        lut = np.zeros((span, 4), dtype=np.uint8)
        lut[present_idx] = np.asarray(colors, dtype=np.uint8)
        image = lut[shifted].reshape(data.shape[0], data.shape[1], 4)
        return image, _legend(present, colors)

    def _categorical_sparse(
        self, data: np.ndarray, color_by: str
    ) -> Tuple[np.ndarray, List[LegendEntry]]:
        """Sparse/huge-id path: np.unique + searchsorted rank gather."""
        unique = np.unique(data)
        present = unique.tolist()
        colors = [self._color_for(color_by, int(v)) for v in present]
        small = np.asarray(colors, dtype=np.uint8).reshape(-1, 4)
        inv = np.searchsorted(unique, data.reshape(-1))
        image = small[inv].reshape(data.shape[0], data.shape[1], 4)
        return image, _legend([int(v) for v in present], colors)

    def _continuous(
        self, data: np.ndarray, valid: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List[LegendEntry]]:
        finite = np.isfinite(data)
        if valid is not None:
            finite &= valid
        if not finite.any():
            image = np.zeros((data.shape[0], data.shape[1], 4), dtype=np.uint8)
            return image, []
        vmin = float(np.nanmin(data[finite]))
        vmax = float(np.nanmax(data[finite]))
        if vmax <= vmin:
            norm = np.zeros_like(data, dtype=float)
        else:
            norm = (data - vmin) / (vmax - vmin)
        norm = np.clip(norm, 0.0, 1.0)
        # Small viridis-like approximation to avoid importing matplotlib in the
        # viewer core just to colorize scalar data.
        stops = np.asarray(CONTINUOUS_COLOR_STOPS, dtype=float)
        scaled = norm * (len(stops) - 1)
        lo = np.floor(scaled).astype(int)
        hi = np.clip(lo + 1, 0, len(stops) - 1)
        frac = scaled - lo
        rgb = stops[lo] * (1.0 - frac[..., None]) + stops[hi] * frac[..., None]
        image = np.zeros((data.shape[0], data.shape[1], 4), dtype=np.uint8)
        image[..., :3] = rgb.astype(np.uint8)
        image[..., 3] = 255
        image[~finite] = (0, 0, 0, 0)  # void and non-finite values
        endpoint_colours = [tuple(stops[0].astype(np.uint8)) + (255,),
                            tuple(stops[-1].astype(np.uint8)) + (255,)]
        if vmax <= vmin:
            colour = tuple(rgb[finite][0].astype(np.uint8)) + (255,)
            legend = [LegendEntry(value=vmin, label=f"{vmin:g}", color=colour)]
        else:
            legend = [
                LegendEntry(value=vmin, label=f"{vmin:g}", color=endpoint_colours[0]),
                LegendEntry(value=vmax, label=f"{vmax:g}", color=endpoint_colours[1]),
            ]
        return image, legend
