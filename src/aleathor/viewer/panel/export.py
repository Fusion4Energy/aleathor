# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Export committed Panel-viewer data without depending on a browser canvas.

PNG export renders the saved ``ViewConfig`` again at the requested resolution,
then applies its presentation filter.  This makes exports deterministic and
independent of Bokeh's toolbar screenshot.  Selection CSV export serializes the
viewer selection model.  Add export formats here when they are based on a
committed configuration; keep button handling and status messages in the
session and controls layers.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ..config import ViewConfig
from .config_io import write_json
from .filtering import apply_filter
from .geometry import render_size
from .presentation import axis_labels


@dataclass(frozen=True)
class PNGExport:
    filename: str
    resolution: Tuple[int, int]
    metadata_filename: Optional[str] = None


def filename_with_suffix(filename: str, default: str, suffix: str) -> str:
    value = filename.strip() or default
    return value if value.lower().endswith(suffix) else value + suffix


def png_resolution(config: ViewConfig, *, mode: str, maximum_dimension: int,
                   width: int, height: int) -> Tuple[int, int]:
    if mode == "Exact size":
        resolution = int(width), int(height)
    else:
        dimension = int(maximum_dimension)
        resolution = render_size(
            config.bounds, (dimension, dimension), dimension * dimension)
    if resolution[0] <= 0 or resolution[1] <= 0:
        raise ValueError("export dimensions must be positive")
    return resolution


def export_png(render_service, config: ViewConfig, *, filename: str,
               resolution: Tuple[int, int], write_metadata: bool) -> PNGExport:
    """Render a committed configuration and write its PNG and optional metadata."""
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection

    request = config.to_render_request(pixel_size=resolution)
    result = render_service.render(request)
    result = apply_filter(result, config.filter, render_service.cache.get(result.grid_ref))
    image = _export_background(_validation_overlay_image(result.image_rgba, result), "White")
    background, foreground = "white", "black"
    center_u, center_v = (config.viewport.center_uv(config.plane)
                          if config.plane.axis is None else (0.0, 0.0))
    bounds = (config.bounds[0] - center_u, config.bounds[1] - center_u,
              config.bounds[2] - center_v, config.bounds[3] - center_v)
    figure, axes = plt.subplots(figsize=(resolution[0] / 100.0, resolution[1] / 100.0), dpi=100)
    try:
        figure.patch.set_facecolor(background)
        axes.set_facecolor(background)
        axes.imshow(image, origin="lower", extent=bounds, interpolation="nearest", aspect="equal")
        if result.contour_mode == "vector" and result.contour_segments:
            segments = result.contour_segments
            line_array = (segments.as_line_array()
                          if hasattr(segments, "as_line_array")
                          else np.asarray(segments))
            axes.add_collection(LineCollection(
                line_array - (center_u, center_v),
                colors=foreground, linewidths=0.6, zorder=2))
        axes.set_xlim(bounds[:2])
        axes.set_ylim(bounds[2:])
        axes.set_xlabel(axis_labels(config.plane)[0], color=foreground)
        axes.set_ylabel(axis_labels(config.plane)[1], color=foreground)
        axes.tick_params(axis="both", colors=foreground)
        axes.grid(True, color=foreground, linestyle=":", linewidth=0.5, alpha=0.3, zorder=3)
        figure.subplots_adjust(left=0.12, right=0.98, bottom=0.11, top=0.98)
        figure.savefig(filename, dpi=100, facecolor=background, transparent=False)
    finally:
        plt.close(figure)

    metadata_filename = None
    if write_metadata:
        metadata_filename = str(Path(filename).with_suffix(".json"))
        metadata = config.to_dict()
        metadata["export"] = {
            "filename": filename, "resolution": resolution, "background": "White",
        }
        write_json(metadata_filename, metadata)
    return PNGExport(filename, resolution, metadata_filename)


def export_selection_csv(selections, filename: str) -> int:
    """Write collected selections and return the number of records written."""
    records = selections.to_records()
    if not records:
        raise ValueError("there are no collected points to export")
    with open(filename, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    return len(records)


def _export_background(image, background):
    if background == "Transparent":
        return image
    color = 255 if background == "White" else 0
    output = image.copy()
    alpha = output[..., 3:4].astype(float) / 255.0
    output[..., :3] = (output[..., :3] * alpha + color * (1.0 - alpha)).round().astype("uint8")
    output[..., 3] = 255
    return output


def _validation_overlay_image(image, result):
    """Composite the same red validation rectangles used by the Bokeh view."""
    rectangles = result.validation_intervals or []
    if not rectangles:
        return image
    output = image.copy()
    height, width = output.shape[:2]
    u_min, u_max, v_min, v_max = result.extent
    du, dv = (u_max - u_min) / width, (v_max - v_min) / height
    for left, right, bottom, top in rectangles:
        x0 = max(0, int(np.floor((left - u_min) / du)))
        x1 = min(width, int(np.ceil((right - u_min) / du)))
        y0 = max(0, int(np.floor((bottom - v_min) / dv)))
        y1 = min(height, int(np.ceil((top - v_min) / dv)))
        if x1 <= x0 or y1 <= y0:
            continue
        region = output[y0:y1, x0:x1, :3].astype(float)
        output[y0:y1, x0:x1, :3] = (
            region * 0.58 + np.array([255, 61, 61]) * 0.42).round().astype(np.uint8)
    return output
