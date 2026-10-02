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
from ..investigation_evidence import native_slice_snapshot
from .config_io import write_json
from .filtering import apply_filter
from .geometry import render_size
from .presentation import (analytic_boundary_data, arrangement_completion_data,
                           axis_labels, critical_finding_data, diagnostic_data,
                           diagnostic_result_catalog,
                           sampled_boundary_data, selected_cell_overlay_data,
                           selected_component_outline_data,
                           selected_critical_evidence_data,
                           verified_slice_data)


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
               resolution: Tuple[int, int], write_metadata: bool,
               diagnostic_context=None) -> PNGExport:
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
        if diagnostic_context:
            _draw_diagnostic_overlays(
                axes, result, render_service, diagnostic_context,
                offset=(center_u, center_v))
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
            "diagnostic_layers": bool(diagnostic_context),
            "diagnostic_check_id": (
                diagnostic_context.get("check_id") if diagnostic_context else None),
        }
        write_json(metadata_filename, metadata)
    return PNGExport(filename, resolution, metadata_filename)


def _draw_diagnostic_overlays(axes, result, render_service, context, *, offset):
    """Draw retained diagnostic evidence without rerunning a diagnostic check."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    ox, oy = offset

    native_report = context.get("native_slice_report")
    native = verified_slice_data(
        native_report, context.get("finding_filter", "All"),
        show_details=bool(context.get("show_advanced", False)))
    if not context.get("show_advanced", False):
        native["regions"] = {}
    if not context.get("show_unchecked", False):
        native["boxes"] = {}
    selected_native = str(context.get("selected_native_kind", ""))
    catalog = diagnostic_result_catalog(
        None, None, investigation_snapshot=native_slice_snapshot(native_report) if native_report else None,
        maximum=1_000_000)
    selected_keys = next((row["indices"] for row in catalog["rows"]
                          if row["index"] == selected_native), (selected_native,))
    native_segments = []
    native_colors = []
    native_widths = []
    native_styles = []
    for xs, ys, color, dash, key in zip(
            native["lines"].get("xs", ()), native["lines"].get("ys", ()),
            native["lines"].get("color", ()),
            native["lines"].get("dash", ()),
            native["lines"].get("evidence_id", ())):
        native_segments.append([(float(x) - ox, float(y) - oy)
                                for x, y in zip(xs, ys)])
        native_colors.append(color)
        native_widths.append(3.6 if key in selected_keys else 2.0)
        native_styles.append("--" if dash == "dashed" else ":")
    if native_segments:
        axes.add_collection(LineCollection(
            native_segments, colors=native_colors, linewidths=native_widths,
            linestyles=native_styles, zorder=7))

    for xs, ys, color, key in zip(
            native["regions"].get("xs", ()),
            native["regions"].get("ys", ()),
            native["regions"].get("color", ()),
            native["regions"].get("evidence_id", ())):
        axes.fill(
            [float(x) - ox for x in xs], [float(y) - oy for y in ys],
            facecolor=color, edgecolor=color,
            alpha=0.3 if key in selected_keys else 0.16,
            linewidth=2.4 if key in selected_keys else 1.0, zorder=6)

    marker_names = {"x": "x", "diamond": "D"}
    for x, y, color, marker, key in zip(
            native["witnesses"].get("x", ()),
            native["witnesses"].get("y", ()),
            native["witnesses"].get("color", ()),
            native["witnesses"].get("marker", ()),
            native["witnesses"].get("evidence_id", ())):
        axes.scatter(
            [float(x) - ox], [float(y) - oy], color=color,
            marker=marker_names.get(marker, "o"),
            s=100 if key in selected_keys else 62,
            linewidths=2.2, zorder=8)

    for left, right, bottom, top, color in zip(
            native["boxes"].get("left", ()),
            native["boxes"].get("right", ()),
            native["boxes"].get("bottom", ()),
            native["boxes"].get("top", ()),
            native["boxes"].get("color", ())):
        axes.add_patch(Rectangle(
            (float(left) - ox, float(bottom) - oy),
            float(right) - float(left), float(top) - float(bottom),
            facecolor=color, edgecolor=color, alpha=0.12,
            hatch="///", linewidth=1.0, zorder=5))

    def lines(data, *, width_scale=1.0, zorder=5):
        segments, colors, widths = [], [], []
        for xs, ys, color, width in zip(
                data.get("xs", ()), data.get("ys", ()),
                data.get("color", ()), data.get("width", ())):
            segments.append([(float(x) - ox, float(y) - oy)
                             for x, y in zip(xs, ys)])
            colors.append(color)
            widths.append(float(width) * width_scale)
        if segments:
            axes.add_collection(LineCollection(
                segments, colors=colors, linewidths=widths,
                linestyles=":", zorder=zorder))

    def markers(data, *, zorder=6):
        marker_names = {
            "triangle": "^", "diamond": "D", "x": "x", "circle": "o"}
        for x, y, color, marker in zip(
                data.get("x", ()), data.get("y", ()),
                data.get("color", ()), data.get("marker", ())):
            matplotlib_marker = marker_names.get(marker, "o")
            style = ({"color": color} if matplotlib_marker == "x" else
                     {"c": [color], "edgecolors": "white"})
            axes.scatter(
                [float(x) - ox], [float(y) - oy],
                marker=matplotlib_marker, s=54, linewidths=1.4,
                zorder=zorder, **style)

    finding_filter = context.get("finding_filter", "All")
    transition_report = context.get("transition_report")
    lines(analytic_boundary_data(
        transition_report, finding_filter=finding_filter))
    marker_data = diagnostic_data(
        context.get("report"), context.get("grid"),
        deep_report=context.get("deep_report"),
        deep_grid=context.get("deep_grid"), finding_filter=finding_filter)
    markers(marker_data["markers"])
    markers(critical_finding_data(
        transition_report, finding_filter=finding_filter))

    selected = selected_critical_evidence_data(
        transition_report, int(context.get("selected_critical_index", -1)),
        context.get("plane"), display_span=max(
            abs(result.extent[1] - result.extent[0]),
            abs(result.extent[3] - result.extent[2])))
    lines(selected["boundary"], width_scale=1.35, zorder=7)

    if context.get("show_advanced", False):
        lines(sampled_boundary_data(
            context.get("report"), context.get("grid"),
            deep_report=context.get("deep_report"),
            deep_grid=context.get("deep_grid"), finding_filter=finding_filter),
            width_scale=0.85, zorder=4)
    unchecked = marker_data["provisional"] if context.get(
        "show_unchecked", False) else {}
    for left, right, bottom, top in zip(
            unchecked.get("left", ()), unchecked.get("right", ()),
            unchecked.get("bottom", ()), unchecked.get("top", ())):
        axes.add_patch(Rectangle(
            (float(left) - ox, float(bottom) - oy),
            float(right) - float(left), float(top) - float(bottom),
            facecolor="#78909c", edgecolor="#546e7a", alpha=0.12,
            hatch="///", linewidth=0.8, zorder=3))
    if not context.get("show_advanced", False):
        return
    completion = arrangement_completion_data(transition_report)
    for left, right, bottom, top, color, alpha in zip(
            completion.get("left", ()), completion.get("right", ()),
            completion.get("bottom", ()), completion.get("top", ()),
            completion.get("color", ()), completion.get("alpha", ())):
        axes.add_patch(Rectangle(
            (float(left) - ox, float(bottom) - oy),
            float(right) - float(left), float(top) - float(bottom),
            facecolor=color, edgecolor=color, alpha=float(alpha),
            linewidth=0.8, zorder=3))

    for left, right, bottom, top in zip(
            selected["tile"].get("left", ()), selected["tile"].get("right", ()),
            selected["tile"].get("bottom", ()), selected["tile"].get("top", ())):
        axes.add_patch(Rectangle(
            (float(left) - ox, float(bottom) - oy),
            float(right) - float(left), float(top) - float(bottom),
            fill=False, edgecolor="#fb8c00", linestyle="--",
            linewidth=1.8, zorder=7))

    findings = list((transition_report or {}).get("critical_findings", ()))
    selected_index = int(context.get("selected_critical_index", -1))
    finding = (findings[selected_index]
               if 0 <= selected_index < len(findings) else None)
    grid = (render_service.cache.get(result.grid_ref)
            if result.grid_ref is not None else None)
    cell_overlay = selected_cell_overlay_data(result, grid, finding)
    if cell_overlay.get("image"):
        axes.imshow(
            cell_overlay["image"][0], origin="lower",
            extent=(result.extent[0] - ox, result.extent[1] - ox,
                    result.extent[2] - oy, result.extent[3] - oy),
            interpolation="nearest", aspect="equal", zorder=3)
    component = selected_component_outline_data(
        context.get("report"), context.get("grid"),
        int(context.get("selected_component_index", -1)))
    for left, right, bottom, top, color in zip(
            component.get("left", ()), component.get("right", ()),
            component.get("bottom", ()), component.get("top", ()),
            component.get("color", ())):
        axes.add_patch(Rectangle(
            (float(left) - ox, float(bottom) - oy),
            float(right) - float(left), float(top) - float(bottom),
            fill=False, edgecolor=color, linewidth=2.0, zorder=7))
    for name in ("probe", "direction"):
        data = selected[name]
        for x0, y0, x1, y1 in zip(
                data.get("x0", ()), data.get("y0", ()),
                data.get("x1", ()), data.get("y1", ())):
            axes.plot(
                [float(x0) - ox, float(x1) - ox],
                [float(y0) - oy, float(y1) - oy],
                color="#fb8c00", linestyle=":" if name == "direction" else "-",
                linewidth=1.8, zorder=8)
    for name, marker, size in (("probe_points", "o", 36),
                               ("witness", "*", 100)):
        source = selected[name]
        colors = source.get("color", ())
        for index, (x, y) in enumerate(zip(
                source.get("x", ()), source.get("y", ()))):
            color = colors[index] if index < len(colors) else "#fb8c00"
            axes.scatter(
                [float(x) - ox], [float(y) - oy], color=color,
                marker=marker, s=size, edgecolors="white",
                linewidths=1.2, zorder=9)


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
