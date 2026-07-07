# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Panel/Bokeh backend for the v1 viewer."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ..plane import SlicePlane


class PanelBokehBackend:
    """Display render results with Panel and Bokeh.

    The backend still consumes the shared image-first ``RenderResult``. Bokeh is
    used for viewport interaction, not for sending raw cell/material grids to
    the browser.
    """

    # Bokeh models cannot be attached to more than one document. Keep only the
    # latest Panel backend live for a SliceViewer; call viewer.show() again to
    # create a fresh display in another notebook cell.
    single_document = True

    def __init__(self):
        self.figure = None
        self.source = None
        self.contour_source = None
        self.selection_source = None
        self.collected_source = None
        self.right_click_source = None
        self.label_source = None
        self.status = None
        self.legend = None
        self.inspection = None
        self.layout = None
        self.controls = None
        self._viewer = None
        self._updating_ranges = False
        self._syncing_controls = False
        self._bounds_widgets = None

    def show(self, viewer):
        try:
            import panel as pn
            from bokeh.models import BasicTickFormatter, ColumnDataSource, CustomJS
            from bokeh.plotting import figure
            from bokeh.events import Press, RangesUpdate, Tap
        except ImportError as exc:
            raise ImportError(
                "The panel viewer backend requires panel and bokeh. "
                "Install with: pip install 'aleathor[panel]'"
            ) from exc

        pn.extension()
        self._viewer = viewer
        result = viewer.render()

        x0, x1, y0, y1 = result.extent
        width, height = _plot_dimensions(result.extent, viewer.state.pixel_size)
        self.source = ColumnDataSource(_source_data(result))
        self.contour_source = ColumnDataSource(_contour_source_data(result))
        self.label_source = ColumnDataSource(_label_source_data(result))
        self.selection_source = ColumnDataSource({"x": [], "y": []})
        self.collected_source = ColumnDataSource({"x": [], "y": []})
        self.right_click_source = ColumnDataSource({"x": [], "y": [], "serial": []})
        self.figure = figure(
            title="aleathor viewer",
            x_range=(x0, x1),
            y_range=(y0, y1),
            match_aspect=True,
            width=width,
            height=height,
            sizing_mode="scale_width",
            tools="pan,wheel_zoom,box_zoom,tap,reset,save",
            active_scroll="wheel_zoom",
        )
        image_renderer = self.figure.image_rgba(
            image="image",
            x="x",
            y="y",
            dw="dw",
            dh="dh",
            source=self.source,
        )
        self.figure.multi_line(
            xs="xs",
            ys="ys",
            source=self.contour_source,
            line_color="black",
            line_width=1,
            line_alpha=0.85,
        )
        self.figure.text(
            x="x",
            y="y",
            text="text",
            source=self.label_source,
            text_align="center",
            text_baseline="middle",
            text_color="white",
            text_font_style="bold",
        )
        self.figure.scatter(
            x="x",
            y="y",
            source=self.selection_source,
            size=13,
            marker="cross",
            line_color="black",
            line_width=3,
        )
        self.figure.scatter(
            x="x",
            y="y",
            source=self.selection_source,
            size=9,
            marker="cross",
            line_color="white",
            line_width=2,
        )
        self.figure.scatter(
            x="x",
            y="y",
            source=self.collected_source,
            size=8,
            marker="circle",
            fill_color="#ffcc00",
            line_color="black",
            line_width=1,
        )
        image_renderer.level = "image"
        self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = _axis_labels(viewer)
        self.figure.grid.grid_line_color = "#888888"
        self.figure.grid.grid_line_alpha = 0.35
        self.figure.grid.grid_line_dash = "dotted"
        self.figure.axis.minor_tick_line_color = "#888888"
        formatter = BasicTickFormatter(use_scientific=False)
        self.figure.xaxis.formatter = formatter
        self.figure.yaxis.formatter = formatter

        self.status = pn.pane.Markdown(_status(result))
        self.legend = pn.pane.Markdown(_legend_text(result.legend))
        self.inspection = pn.pane.Markdown("No point selected.")
        self.controls = self._build_controls(pn, viewer)
        main = pn.Row(
            pn.Column(self.controls, self.status, self.inspection, width=300),
            pn.pane.Bokeh(self.figure, sizing_mode="scale_width"),
            sizing_mode="scale_width",
        )
        self.layout = pn.Column(main, self.legend, sizing_mode="scale_width")
        self.figure.on_event(RangesUpdate, self._ranges_updated)
        self.figure.on_event(Tap, self._tap)
        self.figure.on_event(Press, self._press)
        self.right_click_source.on_change("data", self._right_click_source_updated)
        self.figure.js_on_event("document_ready", CustomJS(
            args={"plot": self.figure, "source": self.right_click_source},
            code=_right_click_bridge_js(),
        ))
        return self.layout

    def update_image(self, result):
        if self.source is not None:
            self.source.data = _source_data(result)
        if self.contour_source is not None:
            self.contour_source.data = _contour_source_data(result)
        if self.label_source is not None:
            self.label_source.data = _label_source_data(result)
        if self.figure is not None:
            self._set_dimensions(result.extent)
            self._set_ranges(result.extent)
            self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = _axis_labels(self._viewer)
        if self.status is not None:
            self.status.object = _status(result)
        if self.legend is not None:
            self.legend.object = _legend_text(result.legend)

    def update_legend(self, legend):
        return None

    def set_busy(self, busy: bool) -> None:
        if busy and self.status is not None:
            self.status.object = "Rendering..."

    def _render_current_view(self):
        if self._viewer is None:
            return None
        result = self._viewer.render()
        self.update_image(result)
        return result

    def _build_controls(self, pn, viewer):
        axis = pn.widgets.RadioButtonGroup(
            name="Axis", value=viewer.plane.axis or "z", options=["x", "y", "z"])
        value = pn.widgets.FloatInput(name="Slice value", value=viewer.plane.value)
        color_by = pn.widgets.Select(
            name="Color by",
            value=viewer.state.color_by,
            options=["cell", "material", "density", "universe", "fill", "importance"],
        )
        line_by = pn.widgets.Select(
            name="Line by",
            value=viewer.state.line_by or "auto",
            options=["auto", "cell", "material", "universe", "fill"],
        )
        universe_depth = pn.widgets.IntInput(
            name="Universe depth", value=viewer.state.universe_depth)
        error_mode = pn.widgets.Select(
            name="Error mode", value=viewer.state.error_mode,
            options=["none", "fast", "full"],
        )
        max_pixels = pn.widgets.IntInput(
            name="Max pixels", value=viewer.state.max_pixels, step=100_000)
        label_by = pn.widgets.Select(
            name="Labels",
            value=viewer.state.label_by,
            options=["none", "cell", "material"],
        )
        label_min_pixels = pn.widgets.IntInput(
            name="Label min px", value=viewer.state.label_min_pixels, step=50)
        u_min, u_max, v_min, v_max = viewer.state.normalized_bounds()
        xmin = pn.widgets.FloatInput(name="U min", value=u_min)
        xmax = pn.widgets.FloatInput(name="U max", value=u_max)
        ymin = pn.widgets.FloatInput(name="V min", value=v_min)
        ymax = pn.widgets.FloatInput(name="V max", value=v_max)
        refresh = pn.widgets.Button(name="Refresh", button_type="primary")
        zoom_in = pn.widgets.Button(name="Zoom in")
        zoom_out = pn.widgets.Button(name="Zoom out")
        reset_aspect = pn.widgets.Button(name="Reset aspect")
        pan_left = pn.widgets.Button(name="<")
        pan_right = pn.widgets.Button(name=">")
        pan_up = pn.widgets.Button(name="^")
        pan_down = pn.widgets.Button(name="v")
        inspect_u = pn.widgets.FloatInput(name="U", value=0.0)
        inspect_v = pn.widgets.FloatInput(name="V", value=0.0)
        inspect = pn.widgets.Button(name="Inspect")
        collect_points = pn.widgets.Toggle(name="Collect points", value=viewer.collect_mode)
        group_name = pn.widgets.TextInput(name="Group name", value="group1")
        save_group = pn.widgets.Button(name="Save group")
        clear_selection = pn.widgets.Button(name="Clear")
        self._bounds_widgets = (xmin, xmax, ymin, ymax)

        def _sync_state(update_bounds=True):
            viewer.state.color_by = color_by.value
            viewer.state.line_by = None if line_by.value == "auto" else line_by.value
            viewer.state.universe_depth = int(universe_depth.value)
            viewer.state.error_mode = error_mode.value
            viewer.state.max_pixels = int(max_pixels.value)
            viewer.state.label_by = label_by.value
            viewer.state.label_min_pixels = int(label_min_pixels.value)
            viewer.state.axis = axis.value
            viewer.state.value = float(value.value)
            if update_bounds:
                viewer.state.bounds = (xmin.value, xmax.value, ymin.value, ymax.value)
            viewer._plane = SlicePlane.from_axis(axis.value, float(value.value))

        def _sync_bounds_from_state():
            u0, u1, v0, v1 = viewer.state.normalized_bounds()
            self._set_bounds_widgets(u0, u1, v0, v1)

        def _apply(_event=None, *, update_bounds=True):
            if self._viewer is None:
                return
            if self._syncing_controls:
                return
            self.set_busy(True)
            _sync_state(update_bounds=update_bounds)
            result = self._render_current_view()
            _sync_bounds_from_state()
            return result

        def _zoom(factor):
            _sync_state()
            _apply_zoom(viewer, factor)
            self._render_current_view()
            _sync_bounds_from_state()

        def _pan(fu, fv):
            _sync_state()
            u0, u1, v0, v1 = viewer.state.normalized_bounds()
            viewer.state.bounds = (
                u0 + (u1 - u0) * fu,
                u1 + (u1 - u0) * fu,
                v0 + (v1 - v0) * fv,
                v1 + (v1 - v0) * fv,
            )
            self._render_current_view()
            _sync_bounds_from_state()

        def _reset_aspect(_event=None):
            _sync_state()
            viewer.state.pixel_size = _plot_dimensions(
                viewer.state.normalized_bounds(), viewer.state.pixel_size)
            self._render_current_view()
            _sync_bounds_from_state()

        def _inspect(_event=None):
            self._pick_point(inspect_u.value, inspect_v.value, collect=viewer.collect_mode)

        def _set_collect_mode(event):
            viewer.collect(event.new)

        def _save_group(_event=None):
            name = _widget_text_value(group_name, default="group1")
            saved = viewer.save_selection(name)
            if self.inspection is not None:
                self.inspection.object = (
                    f"Saved `{len(saved)}` point(s) to `{name}`."
                )

        def _clear_selection(_event=None):
            viewer.clear_selection()
            if self.inspection is not None:
                self.inspection.object = "No point selected."

        for widget in (
            axis, value, color_by, line_by, universe_depth, error_mode,
            max_pixels, label_by, label_min_pixels,
        ):
            widget.param.watch(_apply, "value")
        collect_points.param.watch(_set_collect_mode, "value")
        refresh.on_click(_apply)
        zoom_in.on_click(lambda _event: _zoom(0.5))
        zoom_out.on_click(lambda _event: _zoom(2.0))
        reset_aspect.on_click(_reset_aspect)
        pan_left.on_click(lambda _event: _pan(-0.25, 0.0))
        pan_right.on_click(lambda _event: _pan(0.25, 0.0))
        pan_up.on_click(lambda _event: _pan(0.0, 0.25))
        pan_down.on_click(lambda _event: _pan(0.0, -0.25))
        inspect.on_click(_inspect)
        save_group.on_click(_save_group)
        clear_selection.on_click(_clear_selection)

        plane_section = _control_section(pn, "Plane", axis, value)
        display_section = _control_section(
            pn, "Display",
            color_by, line_by, universe_depth, error_mode, max_pixels)
        viewport_section = _control_section(
            pn, "Viewport",
            xmin,
            xmax,
            ymin,
            ymax,
            pn.Row(zoom_in, zoom_out, reset_aspect),
            pn.Row(pan_left, pan_right, pan_up, pan_down))
        labels_section = _control_section(
            pn, "Labels", label_by, label_min_pixels)
        inspect_section = _control_section(
            pn, "Inspect",
            pn.Row(inspect_u, inspect_v), inspect,
            collect_points, group_name, pn.Row(save_group, clear_selection))
        return pn.Column(
            plane_section, display_section, viewport_section,
            labels_section, inspect_section, refresh)

    def _ranges_updated(self, event):
        if self._updating_ranges or self._viewer is None or self.figure is None:
            return
        bounds = (float(event.x0), float(event.x1), float(event.y0), float(event.y1))
        width, height = _plot_pixel_size(self.figure, self._viewer.state.pixel_size)
        self.set_busy(True)
        self._viewer.state.bounds = bounds
        self._viewer.state.pixel_size = (width, height)
        self._render_current_view()
        self._set_bounds_widgets(*bounds)

    def _set_bounds_widgets(self, u0, u1, v0, v1) -> None:
        if self._bounds_widgets is None:
            return
        xmin, xmax, ymin, ymax = self._bounds_widgets
        self._syncing_controls = True
        try:
            xmin.value, xmax.value, ymin.value, ymax.value = u0, u1, v0, v1
        finally:
            self._syncing_controls = False

    def _set_ranges(self, extent: Tuple[float, float, float, float]) -> None:
        if self.figure is None:
            return
        x0, x1, y0, y1 = extent
        self._updating_ranges = True
        try:
            self.figure.x_range.start = x0
            self.figure.x_range.end = x1
            self.figure.y_range.start = y0
            self.figure.y_range.end = y1
        finally:
            self._updating_ranges = False

    def _set_dimensions(self, extent: Tuple[float, float, float, float]) -> None:
        if self.figure is None or self._viewer is None:
            return
        width, height = _plot_dimensions(extent, self._viewer.state.pixel_size)
        self.figure.width = width
        self.figure.height = height

    def _tap(self, event):
        if self._viewer is None:
            return
        self._pick_point(float(event.x), float(event.y), collect=self._viewer.collect_mode)

    def _press(self, event):
        if self._viewer is None:
            return
        if _is_secondary_button_event(event):
            self._pick_point(float(event.x), float(event.y), collect=True)

    def _right_click_source_updated(self, attr, old, new) -> None:
        if self._viewer is None:
            return
        xs = new.get("x", [])
        ys = new.get("y", [])
        if not xs or not ys:
            return
        self._pick_point(float(xs[-1]), float(ys[-1]), collect=True)

    def _pick_point(self, u: float, v: float, *, collect: bool) -> None:
        if self._viewer is None:
            return
        old_collect_mode = self._viewer.collect_mode
        try:
            self._viewer.collect_mode = bool(collect)
            info = self._viewer.inspect(float(u), float(v))
        finally:
            self._viewer.collect_mode = old_collect_mode
        self._set_selection_marker(float(u), float(v))
        if collect:
            self._sync_collected_markers()
        self._set_inspection_status(info)

    def _set_inspection_status(self, info) -> None:
        if self.inspection is None:
            return
        cell = info["cell"]
        if cell is None:
            self.inspection.object = (
                f"### Selection\n\n{_point_text(info['point'])}: void"
                f"{self._collected_count_text()}"
            )
            return
        path = " -> ".join(str(entry["id"]) for entry in info["path"])
        self.inspection.object = (
            "### Selection\n\n"
            f"- Point: `{_point_text(info['point'])}`\n"
            f"- Cell: `{cell['id']}`\n"
            f"- Material: `{cell['material']}`\n"
            f"- Density: `{cell['density']:g}`\n"
            f"- Universe: `{cell['universe']}`\n"
            f"- Fill: `{cell['fill']}`\n"
            f"- Path: `{path}`"
            f"{self._collected_count_text()}"
        )

    def _set_selection_marker(self, u: float, v: float) -> None:
        if self.selection_source is not None:
            self.selection_source.data = {"x": [float(u)], "y": [float(v)]}

    def _sync_collected_markers(self) -> None:
        if self._viewer is None or self.collected_source is None:
            return
        uvs = [point.uv for point in self._viewer.selections]
        self.collected_source.data = {
            "x": [uv[0] for uv in uvs],
            "y": [uv[1] for uv in uvs],
        }

    def clear_selection_markers(self) -> None:
        if self.collected_source is not None:
            self.collected_source.data = {"x": [], "y": []}
        if self.selection_source is not None:
            self.selection_source.data = {"x": [], "y": []}

    def _collected_count_text(self) -> str:
        if self._viewer is None:
            return ""
        count = len(self._viewer.selections)
        if count <= 0:
            return ""
        return f"\n- Collected: `{count}` point(s)"


def _status(result) -> str:
    w, h = result.stats.resolution
    return f"{w} x {h} samples, {result.stats.elapsed_s:.3f} s"


def _legend_text(legend) -> str:
    if not legend:
        return "### Legend\n\nNo legend."
    lines = ["### Legend"]
    for entry in legend[:30]:
        r, g, b, a = entry.color
        lines.append(
            f"<span style='display:inline-block;width:0.9em;height:0.9em;"
            f"background:rgba({r},{g},{b},{a / 255:.3g});"
            f"border:1px solid #999;margin-right:0.4em'></span>"
            f"`{entry.label}`"
        )
    if len(legend) > 30:
        lines.append(f"... {len(legend) - 30} more")
    return "\n\n".join(lines)


def _control_section(pn, title, *items):
    return pn.Column(
        pn.pane.Markdown(f"### {title}", margin=(8, 0, 2, 0)),
        *items,
        margin=(0, 0, 8, 0),
    )


def _source_data(result):
    x0, x1, y0, y1 = result.extent
    return {
        "image": [_as_bokeh_rgba(result.image_rgba)],
        "x": [x0],
        "y": [y0],
        "dw": [x1 - x0],
        "dh": [y1 - y0],
    }


def _contour_source_data(result):
    segments = result.contour_segments or []
    return {
        "xs": [[p0[0], p1[0]] for p0, p1 in segments],
        "ys": [[p0[1], p1[1]] for p0, p1 in segments],
    }


def _label_source_data(result):
    labels = result.labels or []
    return {
        "x": [label["x"] for label in labels],
        "y": [label["y"] for label in labels],
        "text": [label["text"] for label in labels],
    }


def _as_bokeh_rgba(image_rgba):
    arr = np.ascontiguousarray(image_rgba, dtype=np.uint8)
    return arr.view(dtype=np.uint32).reshape(arr.shape[:2])


def _axis_labels(viewer):
    if viewer is None:
        return "U", "V"
    axis = viewer.plane.axis
    if axis == "z":
        return "X", "Y"
    if axis == "y":
        return "X", "Z"
    if axis == "x":
        return "Y", "Z"
    return "U", "V"


def _plot_pixel_size(figure, fallback):
    width = getattr(figure, "width", None) or fallback[0]
    height = getattr(figure, "height", None) or fallback[1]
    return max(1, int(width)), max(1, int(height))


def _plot_dimensions(extent, fallback):
    """Return plot dimensions whose pixel ratio matches data extent ratio."""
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


def _apply_zoom(viewer, factor: float) -> None:
    factor = float(factor)
    if factor <= 0:
        raise ValueError("zoom factor must be positive")
    u_min, u_max, v_min, v_max = viewer.state.normalized_bounds()
    cu = 0.5 * (u_min + u_max)
    cv = 0.5 * (v_min + v_max)
    half_u = 0.5 * (u_max - u_min) * factor
    half_v = 0.5 * (v_max - v_min) * factor
    viewer.state.bounds = (cu - half_u, cu + half_u, cv - half_v, cv + half_v)


def _is_secondary_button_event(event) -> bool:
    button = getattr(event, "button", None)
    if button in (2, "right", "secondary"):
        return True
    buttons = getattr(event, "buttons", None)
    if buttons == 2:
        return True
    event_values = getattr(event, "event_values", None)
    if isinstance(event_values, dict):
        button = event_values.get("button")
        buttons = event_values.get("buttons")
        return button in (2, "right", "secondary") or buttons == 2
    return False


def _right_click_bridge_js() -> str:
    return """
const install = () => {
    const view = Bokeh.index[plot.id]
    if (view == null || view.canvas_view == null) {
        setTimeout(install, 50)
        return
    }
    const el = view.canvas_view.events_el
    if (el == null || el.dataset.aleathorRightClick == "1") {
        return
    }
    el.dataset.aleathorRightClick = "1"
    el.addEventListener("contextmenu", (event) => {
        event.preventDefault()
        const rect = el.getBoundingClientRect()
        const sx = event.clientX - rect.left
        const sy = event.clientY - rect.top
        const x = view.frame.x_scale.invert(sx)
        const y = view.frame.y_scale.invert(sy)
        const serials = source.data.serial || []
        const serial = serials.length == 0 ? 1 : serials[serials.length - 1] + 1
        source.data = {x: [x], y: [y], serial: [serial]}
        source.change.emit()
    })
}
install()
"""


def _widget_text_value(widget, default: str = "") -> str:
    value = getattr(widget, "value_input", None)
    if value is None:
        value = getattr(widget, "value", "")
    value = str(value).strip()
    return value or default


def _point_text(point) -> str:
    x, y, z = point
    return f"({x:.6g}, {y:.6g}, {z:.6g})"
