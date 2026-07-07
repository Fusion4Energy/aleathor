# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Simple ipywidgets image backend for the v1 viewer."""

from __future__ import annotations

from io import BytesIO

import numpy as np

from ..plane import SlicePlane


class JupyterCanvasBackend:
    """Display render results as PNG images in an ipywidgets layout.

    This is the first stepping stone for the canvas backend. It already follows
    the image-first transport model; custom pan/zoom event handling can be
    layered on top without changing the render core.
    """

    single_document = False

    def __init__(self):
        self.image = None
        self.status = None
        self.controls = None
        self.container = None
        self._viewer = None

    def show(self, viewer):
        try:
            import ipywidgets as widgets
        except ImportError as exc:
            raise ImportError(
                "The canvas viewer backend requires ipywidgets. "
                "Install with: pip install 'aleathor[jupyter-canvas]'"
            ) from exc

        self._viewer = viewer
        self.image = widgets.Image(format="png")
        self.status = widgets.HTML(value="")
        self.controls = self._build_controls(widgets, viewer)
        self.container = widgets.VBox([self.controls, self.image, self.status])
        result = viewer.render()
        self.update_image(result)
        return self.container

    def update_image(self, result):
        if self.image is None:
            return
        self.image.value = _png_bytes(_image_with_contours(result))
        if self.status is not None:
            w, h = result.stats.resolution
            self.status.value = (
                f"{w} x {h} samples, {result.stats.elapsed_s:.3f} s"
            )

    def update_legend(self, legend):
        return None

    def set_busy(self, busy: bool) -> None:
        if self.status is not None and busy:
            self.status.value = "Rendering..."

    def _build_controls(self, widgets, viewer):
        axis = widgets.Dropdown(
            description="Axis",
            value=viewer.plane.axis or "z",
            options=["x", "y", "z"],
        )
        value = widgets.FloatText(description="Value", value=viewer.plane.value)
        color_by = widgets.Dropdown(
            description="Color",
            value=viewer.state.color_by,
            options=["cell", "material", "density", "universe", "fill", "importance"],
        )
        line_by = widgets.Dropdown(
            description="Line",
            value=viewer.state.line_by or "auto",
            options=["auto", "cell", "material", "universe", "fill"],
        )
        universe_depth = widgets.IntText(
            description="Depth", value=viewer.state.universe_depth)
        error_mode = widgets.Dropdown(
            description="Errors",
            value=viewer.state.error_mode,
            options=["none", "fast", "full"],
        )
        max_pixels = widgets.IntText(
            description="Max px", value=viewer.state.max_pixels)
        label_by = widgets.Dropdown(
            description="Labels",
            value=viewer.state.label_by,
            options=["none", "cell", "material"],
        )
        label_min_pixels = widgets.IntText(
            description="Label px", value=viewer.state.label_min_pixels)
        u_min, u_max, v_min, v_max = viewer.state.normalized_bounds()
        bound_style = {"description_width": "42px"}
        xmin = widgets.FloatText(description="U min", value=u_min, layout=widgets.Layout(width="140px"), style=bound_style)
        xmax = widgets.FloatText(description="U max", value=u_max, layout=widgets.Layout(width="140px"), style=bound_style)
        ymin = widgets.FloatText(description="V min", value=v_min, layout=widgets.Layout(width="140px"), style=bound_style)
        ymax = widgets.FloatText(description="V max", value=v_max, layout=widgets.Layout(width="140px"), style=bound_style)
        refresh = widgets.Button(description="Refresh", button_style="primary")
        zoom_in = widgets.Button(description="Zoom in")
        zoom_out = widgets.Button(description="Zoom out")
        reset_aspect = widgets.Button(description="Reset aspect")
        pan_left = widgets.Button(description="<")
        pan_right = widgets.Button(description=">")
        pan_up = widgets.Button(description="^")
        pan_down = widgets.Button(description="v")
        inspect_u = widgets.FloatText(description="U", value=0.0, layout=widgets.Layout(width="130px"))
        inspect_v = widgets.FloatText(description="V", value=0.0, layout=widgets.Layout(width="130px"))
        inspect = widgets.Button(description="Inspect")
        collect_points = widgets.ToggleButton(
            description="Collect points", value=viewer.collect_mode)
        group_name = widgets.Text(description="Group", value="group1")
        save_group = widgets.Button(description="Save group")
        clear_selection = widgets.Button(description="Clear")

        def _sync_bounds_from_state():
            u0, u1, v0, v1 = viewer.state.normalized_bounds()
            xmin.value, xmax.value, ymin.value, ymax.value = u0, u1, v0, v1

        def _apply(_event=None, *, update_bounds=True):
            if self._viewer is None:
                return
            self.set_busy(True)
            viewer.state.color_by = color_by.value
            viewer.state.line_by = None if line_by.value == "auto" else line_by.value
            viewer.state.universe_depth = int(universe_depth.value)
            viewer.state.error_mode = error_mode.value
            viewer.state.max_pixels = int(max_pixels.value)
            viewer.state.label_by = label_by.value
            viewer.state.label_min_pixels = int(label_min_pixels.value)
            if update_bounds:
                viewer.state.bounds = (xmin.value, xmax.value, ymin.value, ymax.value)
            viewer.state.axis = axis.value
            viewer.state.value = float(value.value)
            viewer._plane = SlicePlane.from_axis(axis.value, float(value.value))
            result = viewer.refresh()
            _sync_bounds_from_state()
            return result

        def _zoom(factor):
            viewer.state.color_by = color_by.value
            viewer.state.line_by = None if line_by.value == "auto" else line_by.value
            viewer.state.universe_depth = int(universe_depth.value)
            viewer.state.error_mode = error_mode.value
            viewer.state.max_pixels = int(max_pixels.value)
            viewer.state.label_by = label_by.value
            viewer.state.label_min_pixels = int(label_min_pixels.value)
            viewer.state.axis = axis.value
            viewer.state.value = float(value.value)
            viewer.state.bounds = (xmin.value, xmax.value, ymin.value, ymax.value)
            viewer._plane = SlicePlane.from_axis(axis.value, float(value.value))
            viewer.zoom(factor)
            _sync_bounds_from_state()

        def _pan(fu, fv):
            viewer.state.color_by = color_by.value
            viewer.state.line_by = None if line_by.value == "auto" else line_by.value
            viewer.state.universe_depth = int(universe_depth.value)
            viewer.state.error_mode = error_mode.value
            viewer.state.max_pixels = int(max_pixels.value)
            viewer.state.label_by = label_by.value
            viewer.state.label_min_pixels = int(label_min_pixels.value)
            viewer.state.axis = axis.value
            viewer.state.value = float(value.value)
            viewer.state.bounds = (xmin.value, xmax.value, ymin.value, ymax.value)
            viewer._plane = SlicePlane.from_axis(axis.value, float(value.value))
            u0, u1, v0, v1 = viewer.state.normalized_bounds()
            viewer.pan((u1 - u0) * fu, (v1 - v0) * fv)
            _sync_bounds_from_state()

        def _reset_aspect(_event=None):
            viewer.state.color_by = color_by.value
            viewer.state.line_by = None if line_by.value == "auto" else line_by.value
            viewer.state.universe_depth = int(universe_depth.value)
            viewer.state.error_mode = error_mode.value
            viewer.state.max_pixels = int(max_pixels.value)
            viewer.state.label_by = label_by.value
            viewer.state.label_min_pixels = int(label_min_pixels.value)
            viewer.state.axis = axis.value
            viewer.state.value = float(value.value)
            viewer.state.bounds = (xmin.value, xmax.value, ymin.value, ymax.value)
            viewer._plane = SlicePlane.from_axis(axis.value, float(value.value))
            viewer.state.pixel_size = _aspect_pixel_size(
                viewer.state.normalized_bounds(), viewer.state.pixel_size)
            viewer.refresh()
            _sync_bounds_from_state()

        def _inspect(_event=None):
            info = viewer.inspect(inspect_u.value, inspect_v.value)
            self._set_inspection_status(info)

        def _set_collect_mode(change):
            viewer.collect(change["new"])

        def _save_group(_event=None):
            name = _widget_text_value(group_name, default="group1")
            viewer.save_selection(name)
            if self.status is not None:
                self.status.value = (
                    f"Saved {len(viewer.selections.groups[name])} "
                    f"point(s) to {name}"
                )

        def _clear_selection(_event=None):
            viewer.clear_selection()
            if self.status is not None:
                self.status.value = "Selection cleared."

        collect_points.observe(_set_collect_mode, names="value")
        save_group.on_click(_save_group)
        clear_selection.on_click(_clear_selection)

        refresh.on_click(_apply)
        zoom_in.on_click(lambda _event: _zoom(0.5))
        zoom_out.on_click(lambda _event: _zoom(2.0))
        reset_aspect.on_click(_reset_aspect)
        pan_left.on_click(lambda _event: _pan(-0.25, 0.0))
        pan_right.on_click(lambda _event: _pan(0.25, 0.0))
        pan_up.on_click(lambda _event: _pan(0.0, 0.25))
        pan_down.on_click(lambda _event: _pan(0.0, -0.25))
        inspect.on_click(_inspect)

        return widgets.VBox([
            widgets.HBox([axis, value, color_by, line_by, universe_depth, error_mode, max_pixels, refresh]),
            widgets.HBox([label_by, label_min_pixels]),
            widgets.HBox([xmin, xmax]),
            widgets.HBox([ymin, ymax]),
            widgets.HBox([zoom_in, zoom_out, reset_aspect, pan_left, pan_right, pan_up, pan_down]),
            widgets.HBox([inspect_u, inspect_v, inspect]),
            widgets.HBox([collect_points, group_name, save_group, clear_selection]),
        ])

    def clear_selection_markers(self) -> None:
        return None

    def _set_inspection_status(self, info) -> None:
        if self.status is None:
            return
        cell = info["cell"]
        collected = ""
        if self._viewer is not None and len(self._viewer.selections) > 0:
            collected = f"; collected {len(self._viewer.selections)} point(s)"
        if cell is None:
            self.status.value = f"{_point_text(info['point'])}: void{collected}"
            return
        path = " -> ".join(str(entry["id"]) for entry in info["path"])
        self.status.value = (
            f"{_point_text(info['point'])}: "
            f"cell {cell['id']}, material {cell['material']}, "
            f"density {cell['density']:g}; path {path}{collected}"
        )


def _png_bytes(image_rgba):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "The canvas viewer backend requires pillow. "
            "Install with: pip install 'aleathor[jupyter-canvas]'"
        ) from exc
    buf = BytesIO()
    Image.fromarray(image_rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _image_with_contours(result):
    if not result.contour_segments and not result.labels:
        return result.image_rgba
    image = result.image_rgba.copy()
    height, width = image.shape[:2]
    x0, x1, y0, y1 = result.extent

    def _pixel(point):
        x, y = point
        px = int(round((x - x0) / (x1 - x0) * width))
        py = height - int(round((y - y0) / (y1 - y0) * height))
        return px, py

    for p0, p1 in result.contour_segments or []:
        _draw_line_rgba(image, _pixel(p0), _pixel(p1), (0, 0, 0, 255))
    if result.labels:
        image = _draw_labels_rgba(image, result.labels, result.extent)
    return image


def _draw_labels_rgba(image, labels, extent):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return image
    height, width = image.shape[:2]
    x0, x1, y0, y1 = extent
    pil_image = Image.fromarray(image, mode="RGBA")
    draw = ImageDraw.Draw(pil_image)
    font = ImageFont.load_default()
    for label in labels:
        x = int(round((label["x"] - x0) / (x1 - x0) * width))
        y = height - int(round((label["y"] - y0) / (y1 - y0) * height))
        text = str(label["text"])
        bbox = draw.textbbox((x, y), text, font=font, anchor="mm")
        pad = 2
        box = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        draw.rounded_rectangle(box, radius=2, fill=(0, 0, 0, 150))
        draw.text((x, y), text, fill=(255, 255, 255, 255), font=font, anchor="mm")
    return np.asarray(pil_image, dtype=np.uint8)


def _aspect_pixel_size(extent, fallback):
    fallback_width = max(1, int(fallback[0]))
    fallback_height = max(1, int(fallback[1]))
    x0, x1, y0, y1 = extent
    x_span = abs(float(x1) - float(x0))
    y_span = abs(float(y1) - float(y0))
    if x_span <= 0 or y_span <= 0:
        return fallback_width, fallback_height

    target = x_span / y_span
    available = fallback_width / fallback_height
    if target >= available:
        width = fallback_width
        height = max(1, int(round(width / target)))
    else:
        height = fallback_height
        width = max(1, int(round(height * target)))
    return width, height


def _widget_text_value(widget, default: str = "") -> str:
    value = getattr(widget, "value_input", None)
    if value is None:
        value = getattr(widget, "value", "")
    value = str(value).strip()
    return value or default


def _draw_line_rgba(image, p0, p1, color):
    height, width = image.shape[:2]
    x0, y0 = p0
    x1, y1 = p1
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        if 0 <= x0 < width and 0 <= y0 < height:
            image[y0, x0] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _point_text(point) -> str:
    x, y, z = point
    return f"({x:.6g}, {y:.6g}, {z:.6g})"
