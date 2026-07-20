# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Responsive Panel/Bokeh viewer backend.

This is an intentionally separate implementation from :mod:`panel_bokeh`.
It establishes the V2 layout and plane conventions while the original backend
remains available as ``backend="panel"``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, floor, radians, sin, sqrt
from types import SimpleNamespace
from typing import Optional, Tuple

import numpy as np

from ..plane import SlicePlane


Vec3 = Tuple[float, float, float]
Bounds = Tuple[float, float, float, float]


def _dot(a: Vec3, b: Vec3) -> float:
    return sum(x * y for x, y in zip(a, b))


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(vector: Vec3) -> float:
    return sqrt(_dot(vector, vector))


def _normalize(vector: Vec3) -> Vec3:
    length = _norm(vector)
    if length <= 1e-15:
        raise ValueError("zero-length vector is not valid")
    return tuple(component / length for component in vector)  # type: ignore[return-value]


def _axis_vector(axis: str) -> Vec3:
    vectors = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    try:
        return vectors[str(axis).lower()]
    except KeyError as exc:
        raise ValueError("vertical axis must be 'x', 'y', or 'z'") from exc


def _vertical_reference(axis: str) -> Vec3:
    """Return the documented positive-U direction at zero vertical angle."""
    references = {"z": (1.0, 0.0, 0.0), "y": (1.0, 0.0, 0.0), "x": (0.0, 1.0, 0.0)}
    try:
        return references[str(axis).lower()]
    except KeyError as exc:
        raise ValueError("vertical axis must be 'x', 'y', or 'z'") from exc


def _rotate_about_axis(vector: Vec3, axis: Vec3, angle_degrees: float) -> Vec3:
    """Rotate ``vector`` about unit ``axis`` using the right-hand rule."""
    theta = radians(float(angle_degrees))
    parallel = _dot(axis, vector)
    return tuple(
        vector[index] * cos(theta)
        + _cross(axis, vector)[index] * sin(theta)
        + axis[index] * parallel * (1.0 - cos(theta))
        for index in range(3)
    )  # type: ignore[return-value]


@dataclass(frozen=True)
class VerticalAnglePlane:
    """Derived basis for a vertical-angle plane."""

    plane: SlicePlane
    right: Vec3
    up: Vec3
    normal: Vec3
    vertical_axis: str
    angle_degrees: float


@dataclass(frozen=True)
class ViewSnapshot:
    """Committed view values needed by Reset view."""

    plane: SlicePlane
    bounds: Bounds
    color_by: str
    line_by: Optional[str]
    universe_depth: int
    label_by: str
    label_min_pixels: int


def vertical_angle_plane(
    origin: Vec3, vertical_axis: str, angle_degrees: float,
) -> VerticalAnglePlane:
    """Build a plane whose screen-V direction is a selected world axis.

    At zero degrees screen-U follows ``+X`` for Y/Z vertical axes and ``+Y``
    for an X vertical axis. Positive angles follow the right-hand rule about
    the selected positive vertical axis.
    """
    axis = str(vertical_axis).lower()
    up = _axis_vector(axis)
    right = _normalize(_rotate_about_axis(
        _vertical_reference(axis), up, float(angle_degrees)))
    normal = _normalize(_cross(right, up))
    plane = SlicePlane.from_arbitrary(
        tuple(float(value) for value in origin), normal, up)
    return VerticalAnglePlane(
        plane=plane,
        right=right,
        up=up,
        normal=normal,
        vertical_axis=axis,
        angle_degrees=float(angle_degrees) % 360.0,
    )


def viewport_frame_size(bounds: Bounds, maximum: Tuple[int, int]) -> Tuple[int, int]:
    """Fit an aspect-correct inner plot frame inside a maximum size box."""
    u0, u1, v0, v1 = (float(value) for value in bounds)
    width_limit = max(1, int(maximum[0]))
    height_limit = max(1, int(maximum[1]))
    du, dv = abs(u1 - u0), abs(v1 - v0)
    if not np.isfinite((du, dv)).all() or du <= 0.0 or dv <= 0.0:
        raise ValueError("viewport bounds must have finite, non-zero U and V extents")
    ratio = du / dv
    if ratio >= width_limit / height_limit:
        width = width_limit
        height = max(1, int(round(width / ratio)))
    else:
        height = height_limit
        width = max(1, int(round(height * ratio)))
    return width, height


def viewport_resolution(
    bounds: Bounds, maximum: Tuple[int, int], max_pixels: int,
) -> Tuple[int, int]:
    """Return an aspect-correct sample resolution constrained by pixel budget."""
    width, height = viewport_frame_size(bounds, maximum)
    budget = max(1, int(max_pixels))
    pixels = width * height
    if pixels <= budget:
        return width, height
    scale = sqrt(budget / pixels)
    return max(1, int(floor(width * scale))), max(1, int(floor(height * scale)))


class PanelBokehV2Backend:
    """A compact, responsive Panel/Bokeh frontend for ``SliceViewer``.

    V2 starts with synchronous render application deliberately. That keeps the
    notebook comm path observable while the existing backend remains the
    comparison implementation for progressive rendering.
    """

    single_document = True

    def __init__(self):
        self.figure = None
        self.source = None
        self.contour_source = None
        self.label_source = None
        self.selection_source = None
        self.contour_renderer = None
        self.status = None
        self.inspection = None
        self.legend = None
        self.plot_pane = None
        self.controls_rail = None
        self.controls = None
        self.layout = None
        self._viewer = None
        self._pn = None
        self._frame_box = (1000, 1000)
        self._render_box = (1000, 1000)
        self._initial_view = None
        self._syncing = False
        self._plane_mode_content = None
        self._bounds_viewport_controls = None
        self._extents_viewport_controls = None
        self._history = []
        self._history_index = -1
        self._history_back_button = None
        self._history_forward_button = None
        self._updating_ranges = False
        self._closed = False

    def show(self, viewer):
        try:
            import panel as pn
            from bokeh.events import RangesUpdate, Tap
            from bokeh.models import BasicTickFormatter, ColumnDataSource, WheelZoomTool
            from bokeh.plotting import figure
        except ImportError as exc:
            raise ImportError(
                "The Panel V2 viewer backend requires panel and bokeh. "
                "Install with: pip install 'aleathor[panel]'") from exc

        pn.extension(raw_css=[_v2_css()])
        self._pn = pn
        self._viewer = viewer
        self._frame_box = viewer.state.normalized_pixel_size()
        self._render_box = viewer.state.normalized_pixel_size()
        self._initial_view = _snapshot_view(viewer)
        self._history = [self._initial_view]
        self._history_index = 0
        self._set_aspect_resolution()
        result = viewer.render()

        self.source = ColumnDataSource(_image_source_data(result))
        self.contour_source = ColumnDataSource(_contour_source_data(result))
        self.label_source = ColumnDataSource(_label_source_data(result))
        self.selection_source = ColumnDataSource({"x": [], "y": []})
        self.figure = self._build_figure(figure, WheelZoomTool, result)
        self._add_renderers()
        self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = _axis_labels(viewer)
        formatter = BasicTickFormatter(use_scientific=False)
        self.figure.xaxis.formatter = formatter
        self.figure.yaxis.formatter = formatter
        self.figure.grid.grid_line_alpha = 0.25
        self.figure.grid.grid_line_dash = "dotted"
        self.figure.on_event(RangesUpdate, self._ranges_updated)
        self.figure.on_event(Tap, self._tap)

        self.status = pn.pane.Markdown(_status_text(result, viewer), css_classes=["aleathor-v2-status"])
        self.inspection = pn.pane.Markdown("No point selected.", css_classes=["aleathor-v2-inspection"])
        self.legend = pn.pane.Markdown(_legend_text(result.legend), css_classes=["aleathor-v2-legend"])
        self.controls = self._make_controls(pn, viewer)
        self.controls_rail = self._build_controls_rail(pn)
        top_bar = self._build_top_bar(pn)
        self.plot_pane = pn.pane.Bokeh(
            self.figure, css_classes=["aleathor-v2-plot"], sizing_mode="fixed")
        selection_bar = pn.Row(
            pn.pane.Markdown("**Selection**", width=80), self.inspection,
            css_classes=["aleathor-v2-selection"], sizing_mode="stretch_width",
        )
        plot_stage = pn.Column(
            self.plot_pane, self.status, selection_bar,
            css_classes=["aleathor-v2-plot-stage"],
            sizing_mode="stretch_width",
            min_width=0,
        )
        main = pn.FlexBox(
            self.controls_rail, plot_stage,
            flex_wrap="nowrap", align_items="flex-start", gap="12px",
            css_classes=["aleathor-v2-main"],
            sizing_mode="stretch_width",
        )
        details = pn.Accordion(
            ("Legend", self.legend),
            active=[], css_classes=["aleathor-v2-details"],
        )
        self.layout = pn.Column(
            top_bar, main, details,
            css_classes=["aleathor-v2-root"],
            sizing_mode="stretch_width",
        )
        return self.layout

    def _build_figure(self, figure, WheelZoomTool, result):
        frame_width, frame_height = viewport_frame_size(result.extent, self._frame_box)
        x0, x1, y0, y1 = result.extent
        plot = figure(
            title="viewer",
            x_range=(x0, x1), y_range=(y0, y1),
            frame_width=frame_width, frame_height=frame_height,
            tools="pan,wheel_zoom,box_zoom,tap,reset,save",
            active_scroll="wheel_zoom", active_tap="tap",
            toolbar_location="above",
        )
        wheel = plot.select_one(WheelZoomTool)
        if wheel is not None:
            wheel.zoom_on_axis = False
        return plot

    def _add_renderers(self) -> None:
        image = self.figure.image_rgba(
            image="image", x="x", y="y", dw="dw", dh="dh", source=self.source)
        image.level = "image"
        self.contour_renderer = self.figure.multi_line(
            xs="xs", ys="ys", source=self.contour_source,
            line_color="black", line_width=1.25, level="overlay")
        self.figure.text(
            x="x", y="y", text="text", source=self.label_source,
            text_align="center", text_baseline="middle", text_color="white",
            background_fill_color="black", background_fill_alpha=0.45,
        )
        self.figure.scatter(
            x="x", y="y", source=self.selection_source, marker="cross",
            size=12, line_color="white", line_width=2)

    def _make_controls(self, pn, viewer) -> SimpleNamespace:
        widgets = pn.widgets
        u0, u1, v0, v1 = viewer.state.normalized_bounds()
        origin = _view_origin(viewer)
        plane_mode = "Axis" if viewer.plane.axis is not None else "Manual"
        controls = SimpleNamespace(
            plane_mode=widgets.Select(name="Plane mode", options=["Axis", "Vertical angle", "Manual"], value=plane_mode),
            axis=widgets.Select(name="Axis", options=["x", "y", "z"], value=viewer.plane.axis or "z"),
            origin_x=widgets.FloatInput(name="Origin X", value=origin[0], width=74),
            origin_y=widgets.FloatInput(name="Origin Y", value=origin[1], width=74),
            origin_z=widgets.FloatInput(name="Origin Z", value=origin[2], width=74),
            vertical_axis=widgets.Select(name="Vertical axis", options=["x", "y", "z"], value="z"),
            vertical_angle=widgets.FloatInput(name="Angle (°)", value=0.0),
            derived_plane=pn.pane.Markdown("Vertical angle: choose an axis and apply."),
            normal_x=widgets.FloatInput(name="Normal X", value=_component(viewer.plane.normal, 0, 0.0), width=74),
            normal_y=widgets.FloatInput(name="Normal Y", value=_component(viewer.plane.normal, 1, 0.0), width=74),
            normal_z=widgets.FloatInput(name="Normal Z", value=_component(viewer.plane.normal, 2, 1.0), width=74),
            up_x=widgets.FloatInput(name="Up X", value=_component(viewer.plane.up, 0, 0.0), width=74),
            up_y=widgets.FloatInput(name="Up Y", value=_component(viewer.plane.up, 1, 1.0), width=74),
            up_z=widgets.FloatInput(name="Up Z", value=_component(viewer.plane.up, 2, 0.0), width=74),
            apply_plane=widgets.Button(name="Apply plane", button_type="primary"),
            slice_step=widgets.FloatInput(name="Slice step", value=1.0, start=0.0),
            color_by=widgets.Select(name="Color by", value=viewer.state.color_by, options=["cell", "material", "density", "universe", "fill", "importance"]),
            line_by=widgets.Select(name="Line by", value=viewer.state.line_by or "auto", options=["auto", "cell", "material", "universe", "fill"]),
            universe_depth=widgets.IntInput(name="Universe depth", value=viewer.state.universe_depth),
            viewport_mode=widgets.RadioButtonGroup(
                name="Edit viewport as", options=["Bounds", "Extents around center"],
                value="Bounds"),
            xmin=widgets.FloatInput(name="U min", value=u0), xmax=widgets.FloatInput(name="U max", value=u1),
            ymin=widgets.FloatInput(name="V min", value=v0), ymax=widgets.FloatInput(name="V max", value=v1),
            extend_u=widgets.FloatInput(name="U span", value=u1-u0), extend_v=widgets.FloatInput(name="V span", value=v1-v0),
            apply_viewport=widgets.Button(name="Apply viewport"),
            zoom_in=widgets.Button(name="Zoom in"), zoom_out=widgets.Button(name="Zoom out"),
            label_by=widgets.Select(name="Labels", value=viewer.state.label_by, options=["none", "cell", "material"]),
            label_min_pixels=widgets.IntInput(name="Label min px", value=viewer.state.label_min_pixels),
            inspect_u=widgets.FloatInput(name="U", value=0.0, width=110),
            inspect_v=widgets.FloatInput(name="V", value=0.0, width=110),
            inspect=widgets.Button(name="Inspect"),
            collect=widgets.Toggle(name="Collect points", value=viewer.collect_mode),
            group_name=widgets.TextInput(name="Group", value="group1"),
            save_group=widgets.Button(name="Save group"), clear_selection=widgets.Button(name="Clear"),
            slice_previous=widgets.Button(name="Slice −"),
            slice_next=widgets.Button(name="Slice +"),
            history_back=widgets.Button(name="Back"),
            history_forward=widgets.Button(name="Forward"),
            refresh=widgets.Button(name="Refresh", button_type="primary"),
            reset=widgets.Button(name="Reset view"),
            fullscreen=widgets.Button(name="Fullscreen"),
            controls_toggle=widgets.Toggle(name="Controls", value=True),
            export_filename=widgets.TextInput(name="PNG file", value="slice.png"),
            export_max_dimension=widgets.IntInput(name="Export max px", value=3000, start=1),
            save_png=widgets.Button(name="Save high-quality PNG", button_type="primary"),
        )
        for name in (
            "plane_mode", "axis", "vertical_axis", "vertical_angle",
            "slice_step", "color_by", "line_by", "universe_depth", "viewport_mode",
            "xmin", "xmax", "ymin", "ymax", "extend_u", "extend_v", "label_by",
            "label_min_pixels", "group_name", "export_filename", "export_max_dimension",
        ):
            getattr(controls, name).width = 230
        return controls

    def _build_controls_rail(self, pn):
        c = self.controls
        self._plane_mode_content = pn.Column()
        plane = pn.Column(
            c.plane_mode, self._plane_mode_content, c.apply_plane,
        )
        display = pn.Column(
            c.color_by, c.line_by, c.universe_depth,
            pn.pane.Markdown("#### Export"), c.export_filename, c.export_max_dimension,
            c.save_png,
        )
        self._bounds_viewport_controls = pn.Column(c.xmin, c.xmax, c.ymin, c.ymax)
        self._extents_viewport_controls = pn.Column(
            pn.pane.Markdown("The current viewport center is retained."),
            c.extend_u, c.extend_v,
        )
        viewport = pn.Column(
            c.viewport_mode, self._bounds_viewport_controls,
            self._extents_viewport_controls,
            pn.Row(c.zoom_in, c.zoom_out), c.apply_viewport,
        )
        labels = pn.Column(c.label_by, c.label_min_pixels)
        inspect = pn.Column(
            pn.Row(c.inspect_u, c.inspect_v), c.inspect, c.collect, c.group_name,
            pn.Row(c.save_group, c.clear_selection),
        )
        accordion = pn.Accordion(
            ("Plane", plane), ("Display", display), ("Viewport", viewport),
            ("Labels", labels), ("Inspect & collect", inspect),
            active=[0], toggle=True, width=270,
        )
        rail = pn.Column(accordion, css_classes=["aleathor-v2-rail"], width=270)
        self._wire_controls()
        self._update_derived_plane()
        self._update_plane_mode_visibility()
        self._update_viewport_mode_visibility()
        return rail

    def _build_top_bar(self, pn):
        c = self.controls
        c.controls_toggle.param.watch(
            lambda event: self._set_rail_visible(event.new), "value")
        return pn.FlexBox(
            c.controls_toggle, c.slice_previous, c.slice_next, c.slice_step,
            c.history_back, c.history_forward, c.refresh, c.reset, c.fullscreen,
            flex_wrap="wrap", gap="6px", css_classes=["aleathor-v2-topbar"],
        )

    def _wire_controls(self) -> None:
        c = self.controls
        c.plane_mode.param.watch(lambda _event: self._update_plane_mode_visibility(), "value")
        c.viewport_mode.param.watch(lambda _event: self._update_viewport_mode_visibility(), "value")
        for widget in (c.vertical_axis, c.vertical_angle):
            widget.param.watch(lambda _event: self._update_derived_plane(), "value")
        c.apply_plane.on_click(lambda _event: self._apply_view(update_plane=True))
        c.apply_viewport.on_click(lambda _event: self._apply_view(update_plane=False))
        c.zoom_in.on_click(lambda _event: self._zoom(0.5))
        c.zoom_out.on_click(lambda _event: self._zoom(2.0))
        c.inspect.on_click(lambda _event: self._inspect(c.inspect_u.value, c.inspect_v.value))
        c.collect.param.watch(lambda event: self._viewer.collect(event.new), "value")
        c.save_group.on_click(lambda _event: self._save_group())
        c.clear_selection.on_click(lambda _event: self._clear_selection())
        c.slice_previous.on_click(lambda _event: self._step_slice(-1.0))
        c.slice_next.on_click(lambda _event: self._step_slice(1.0))
        c.history_back.on_click(lambda _event: self._navigate_history(-1))
        c.history_forward.on_click(lambda _event: self._navigate_history(1))
        c.refresh.on_click(lambda _event: self._apply_view(update_plane=False))
        c.reset.on_click(lambda _event: self._reset_view())
        c.fullscreen.js_on_click(code=_fullscreen_js())
        c.save_png.on_click(lambda _event: self._save_high_quality_png())
        self._history_back_button = c.history_back
        self._history_forward_button = c.history_forward
        self._update_history_buttons()
    def _update_plane_mode_visibility(self) -> None:
        if self.controls is None or self._plane_mode_content is None:
            return
        c = self.controls
        mode = c.plane_mode.value
        if mode == "Axis":
            fields = [
                c.axis,
                _vector_row(self._pn, "Origin", c.origin_x, c.origin_y, c.origin_z),
                self._pn.pane.Markdown("The selected axis uses its matching Origin component."),
            ]
        elif mode == "Vertical angle":
            fields = [
                _vector_row(self._pn, "Origin", c.origin_x, c.origin_y, c.origin_z),
                c.vertical_axis, c.vertical_angle, c.derived_plane,
            ]
        else:
            fields = [
                _vector_row(self._pn, "Origin", c.origin_x, c.origin_y, c.origin_z),
                _vector_row(self._pn, "Normal", c.normal_x, c.normal_y, c.normal_z),
                _vector_row(self._pn, "Up", c.up_x, c.up_y, c.up_z),
            ]
        self._plane_mode_content.objects = fields

    def _update_viewport_mode_visibility(self) -> None:
        if self.controls is None:
            return
        use_extents = self.controls.viewport_mode.value == "Extents around center"
        self._bounds_viewport_controls.visible = not use_extents
        self._extents_viewport_controls.visible = use_extents

    def _set_rail_visible(self, visible: bool) -> None:
        if self.controls_rail is not None:
            self.controls_rail.visible = bool(visible)

    def _reset_view(self) -> None:
        if self._viewer is None or self._initial_view is None:
            return
        initial = self._initial_view
        self._viewer._plane = initial.plane
        self._viewer.state.bounds = initial.bounds
        self._viewer.state.color_by = initial.color_by
        self._viewer.state.line_by = initial.line_by
        self._viewer.state.universe_depth = initial.universe_depth
        self._viewer.state.label_by = initial.label_by
        self._viewer.state.label_min_pixels = initial.label_min_pixels
        self._load_plane_controls(initial.plane)
        self.controls.color_by.value = initial.color_by
        self.controls.line_by.value = initial.line_by or "auto"
        self.controls.universe_depth.value = initial.universe_depth
        self.controls.label_by.value = initial.label_by
        self.controls.label_min_pixels.value = initial.label_min_pixels
        self._sync_bounds_widgets()
        self._apply_view(update_plane=False)

    def _step_slice(self, direction: float) -> None:
        """Move the current plane by one draft slice step along its normal."""
        try:
            step = float(self.controls.slice_step.value)
            if not np.isfinite(step) or step <= 0.0:
                raise ValueError("slice step must be finite and positive")
            plane = self._viewer.plane
            if plane.axis is not None:
                self.controls.plane_mode.value = "Axis"
                self._load_plane_controls(plane)
                origin_widgets = (
                    self.controls.origin_x, self.controls.origin_y, self.controls.origin_z)
                axis_index = {"x": 0, "y": 1, "z": 2}[plane.axis]
                origin_widgets[axis_index].value += direction * step
            else:
                normal = _normalize(tuple(float(value) for value in plane.normal))
                origin = tuple(
                    float(plane.origin[index]) + direction * step * normal[index]
                    for index in range(3))
                if self.controls.plane_mode.value != "Vertical angle":
                    self._load_plane_controls(plane)
                self.controls.origin_x.value, self.controls.origin_y.value, self.controls.origin_z.value = origin
            self._apply_view(update_plane=True)
        except (TypeError, ValueError) as exc:
            self.status.object = f"Slice step failed: `{exc}`"
            self._flush_notebook()

    def _zoom(self, factor: float) -> None:
        bounds = _bounds_from_widgets(self.controls)
        u0, u1, v0, v1 = bounds
        cu, cv = (u0 + u1) / 2.0, (v0 + v1) / 2.0
        self._set_bounds_widgets((
            cu + (u0 - cu) * factor, cu + (u1 - cu) * factor,
            cv + (v0 - cv) * factor, cv + (v1 - cv) * factor,
        ))
        self._apply_view(update_plane=False)

    def _update_derived_plane(self) -> None:
        if self.controls is None:
            return
        c = self.controls
        try:
            derived = vertical_angle_plane(
                (float(c.origin_x.value), float(c.origin_y.value), float(c.origin_z.value)),
                c.vertical_axis.value, c.vertical_angle.value)
        except (TypeError, ValueError) as exc:
            c.derived_plane.object = f"Invalid vertical plane: `{exc}`"
            return
        c.derived_plane.object = (
            f"U = `{_format_vec(derived.right)}`  \n"
            f"V = `{_format_vec(derived.up)}`  \n"
            f"N = `{_format_vec(derived.normal)}`"
        )

    def _apply_view(self, *, update_plane: bool, record_history: bool = True) -> None:
        if self._viewer is None or self._closed:
            return
        c = self.controls
        try:
            bounds = _bounds_from_widgets(
                c, use_extents=c.viewport_mode.value == "Extents around center")
            self._viewer.state.bounds = bounds
            self._viewer.state.color_by = c.color_by.value
            self._viewer.state.line_by = None if c.line_by.value == "auto" else c.line_by.value
            self._viewer.state.universe_depth = int(c.universe_depth.value)
            self._viewer.state.label_by = c.label_by.value
            self._viewer.state.label_min_pixels = int(c.label_min_pixels.value)
            if update_plane:
                self._viewer._plane = self._plane_from_controls()
            self._set_aspect_resolution()
            result = self._viewer.render()
        except (RuntimeError, TypeError, ValueError) as exc:
            self.status.object = f"Render failed: `{exc}`"
            self._flush_notebook()
            return
        self.update_image(result)
        self._sync_bounds_widgets()
        if record_history:
            self._record_history()

    def _record_history(self) -> None:
        """Append a changed committed view, discarding any forward branch."""
        snapshot = _snapshot_view(self._viewer)
        if self._history and snapshot == self._history[self._history_index]:
            return
        self._history = self._history[:self._history_index + 1]
        self._history.append(snapshot)
        if len(self._history) > 30:
            self._history.pop(0)
        self._history_index = len(self._history) - 1
        self._update_history_buttons()

    def _navigate_history(self, direction: int) -> None:
        target = self._history_index + int(direction)
        if target < 0 or target >= len(self._history):
            return
        self._history_index = target
        self._restore_snapshot(self._history[target])
        self._update_history_buttons()

    def _restore_snapshot(self, snapshot: ViewSnapshot) -> None:
        self._viewer._plane = snapshot.plane
        self._viewer.state.bounds = snapshot.bounds
        self._viewer.state.color_by = snapshot.color_by
        self._viewer.state.line_by = snapshot.line_by
        self._viewer.state.universe_depth = snapshot.universe_depth
        self._viewer.state.label_by = snapshot.label_by
        self._viewer.state.label_min_pixels = snapshot.label_min_pixels
        self._load_plane_controls(snapshot.plane)
        self.controls.color_by.value = snapshot.color_by
        self.controls.line_by.value = snapshot.line_by or "auto"
        self.controls.universe_depth.value = snapshot.universe_depth
        self.controls.label_by.value = snapshot.label_by
        self.controls.label_min_pixels.value = snapshot.label_min_pixels
        self._sync_bounds_widgets()
        self._apply_view(update_plane=False, record_history=False)

    def _update_history_buttons(self) -> None:
        if self._history_back_button is not None:
            self._history_back_button.disabled = self._history_index <= 0
        if self._history_forward_button is not None:
            self._history_forward_button.disabled = self._history_index >= len(self._history) - 1

    def _plane_from_controls(self) -> SlicePlane:
        c = self.controls
        mode = c.plane_mode.value
        if mode == "Axis":
            origin = (float(c.origin_x.value), float(c.origin_y.value), float(c.origin_z.value))
            axis_index = {"x": 0, "y": 1, "z": 2}[c.axis.value]
            return SlicePlane.from_axis(c.axis.value, origin[axis_index])
        origin = (float(c.origin_x.value), float(c.origin_y.value), float(c.origin_z.value))
        if mode == "Vertical angle":
            return vertical_angle_plane(origin, c.vertical_axis.value, c.vertical_angle.value).plane
        return SlicePlane.from_arbitrary(
            origin,
            (float(c.normal_x.value), float(c.normal_y.value), float(c.normal_z.value)),
            (float(c.up_x.value), float(c.up_y.value), float(c.up_z.value)),
        )

    def _load_plane_controls(self, plane: SlicePlane) -> None:
        """Reflect a committed plane in the draft controls without rendering."""
        c = self.controls
        self._syncing = True
        try:
            if plane.axis is not None:
                c.plane_mode.value, c.axis.value = "Axis", plane.axis
                origin = _view_origin(self._viewer)
                c.origin_x.value, c.origin_y.value, c.origin_z.value = origin
            else:
                c.plane_mode.value = "Manual"
                c.origin_x.value, c.origin_y.value, c.origin_z.value = plane.origin
                c.normal_x.value, c.normal_y.value, c.normal_z.value = plane.normal
                c.up_x.value, c.up_y.value, c.up_z.value = plane.up
        finally:
            self._syncing = False
        self._update_plane_mode_visibility()

    def _set_aspect_resolution(self) -> None:
        bounds = self._viewer.state.normalized_bounds()
        self._viewer.state.pixel_size = viewport_resolution(
            bounds, self._render_box, self._viewer.state.normalized_max_pixels())

    def update_image(self, result) -> None:
        if self._closed:
            return
        self.source.data = _image_source_data(result)
        self.contour_source.data = _contour_source_data(result)
        self.label_source.data = _label_source_data(result)
        self.contour_renderer.visible = result.contour_mode == "vector"
        frame_width, frame_height = viewport_frame_size(result.extent, self._frame_box)
        self.figure.frame_width, self.figure.frame_height = frame_width, frame_height
        self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = _axis_labels(self._viewer)
        self._set_ranges(result.extent)
        self.status.object = _status_text(result, self._viewer)
        self.legend.object = _legend_text(result.legend)
        self._flush_notebook()

    def update_legend(self, legend):
        if self.legend is not None:
            self.legend.object = _legend_text(legend)
            self._flush_notebook()

    def set_busy(self, busy: bool) -> None:
        """Implement the backend protocol and expose synchronous render state."""
        if self.status is not None and busy:
            self.status.object = "Rendering…"
            self._flush_notebook()

    def _set_ranges(self, bounds: Bounds) -> None:
        if self.figure is None:
            return
        self._updating_ranges = True
        try:
            self.figure.x_range.start, self.figure.x_range.end = bounds[0], bounds[1]
            self.figure.y_range.start, self.figure.y_range.end = bounds[2], bounds[3]
        finally:
            self._updating_ranges = False

    def _ranges_updated(self, event) -> None:
        if self._updating_ranges or self._closed:
            return
        self._set_bounds_widgets((float(event.x0), float(event.x1), float(event.y0), float(event.y1)))
        self._apply_view(update_plane=False)

    def _tap(self, event) -> None:
        self._inspect(float(event.x), float(event.y))

    def _inspect(self, u: float, v: float) -> None:
        if self._viewer is None or self._closed:
            return
        try:
            self._viewer.collect_mode = bool(self.controls.collect.value)
            info = self._viewer.inspect(u, v)
        except (RuntimeError, ValueError) as exc:
            self.inspection.object = f"Inspection failed: `{exc}`"
            self._flush_notebook()
            return
        self.selection_source.data = {"x": [u], "y": [v]}
        self.inspection.object = _inspection_text(info)
        self._flush_notebook()

    def _save_group(self) -> None:
        name = str(self.controls.group_name.value).strip() or "group1"
        saved = self._viewer.save_selection(name)
        self.inspection.object = f"Saved `{len(saved)}` point(s) to `{name}`."
        self._flush_notebook()

    def _save_high_quality_png(self) -> None:
        """Render and save a standalone PNG without changing the displayed view."""
        c = self.controls
        try:
            from matplotlib.image import imsave

            dimension = int(c.export_max_dimension.value)
            if dimension <= 0:
                raise ValueError("export max px must be positive")
            filename = str(c.export_filename.value).strip() or "slice.png"
            if not filename.lower().endswith(".png"):
                filename += ".png"
            bounds = self._viewer.state.normalized_bounds()
            resolution = viewport_resolution(bounds, (dimension, dimension), dimension * dimension)
            request = self._viewer.build_render_request(pixel_size=resolution)
            result = self._viewer.render_service.render(
                replace(request, max_pixels=dimension * dimension))
            imsave(filename, result.image_rgba)
            self.status.object = f"Saved `{filename}` at `{resolution[0]} × {resolution[1]}` pixels."
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.status.object = f"PNG export failed: `{exc}`"
        self._flush_notebook()

    def _clear_selection(self) -> None:
        self._viewer.clear_selection()
        self.selection_source.data = {"x": [], "y": []}
        self.inspection.object = "No point selected."
        self._flush_notebook()

    def _set_bounds_widgets(self, bounds: Bounds) -> None:
        c = self.controls
        self._syncing = True
        try:
            c.xmin.value, c.xmax.value, c.ymin.value, c.ymax.value = bounds
            c.extend_u.value, c.extend_v.value = bounds[1] - bounds[0], bounds[3] - bounds[2]
        finally:
            self._syncing = False

    def _sync_bounds_widgets(self) -> None:
        self._set_bounds_widgets(self._viewer.state.normalized_bounds())

    def _flush_notebook(self) -> None:
        """Push direct Bokeh changes in an inline Panel notebook when required."""
        if self.plot_pane is None or self._pn is None:
            return
        try:
            self._pn.io.push_notebook(self.plot_pane)
        except Exception:
            # A server document manages patches itself; notebook comm setup may
            # also still be opening during initial display.
            return

    def close(self) -> None:
        self._closed = True


def _component(vector, index: int, default: float) -> float:
    return float(default if vector is None else vector[index])


def _snapshot_view(viewer) -> ViewSnapshot:
    state = viewer.state
    return ViewSnapshot(
        plane=viewer.plane,
        bounds=state.normalized_bounds(),
        color_by=state.color_by,
        line_by=state.line_by,
        universe_depth=state.universe_depth,
        label_by=state.label_by,
        label_min_pixels=state.label_min_pixels,
    )


def _view_origin(viewer) -> Vec3:
    plane = viewer.plane
    if plane.axis is None:
        return tuple(float(value) for value in plane.origin)
    u0, u1, v0, v1 = viewer.state.normalized_bounds()
    return plane.to_world((u0 + u1) / 2.0, (v0 + v1) / 2.0)


def _vector_row(pn, title, x, y, z):
    return pn.Column(pn.pane.Markdown(f"#### {title}"), pn.Row(x, y, z))


def _bounds_from_widgets(controls, *, use_extents: bool = False) -> Bounds:
    if use_extents:
        u0, u1 = float(controls.xmin.value), float(controls.xmax.value)
        v0, v1 = float(controls.ymin.value), float(controls.ymax.value)
        center_u, center_v = (u0 + u1) / 2.0, (v0 + v1) / 2.0
        extent_u, extent_v = float(controls.extend_u.value), float(controls.extend_v.value)
        bounds = (
            center_u - extent_u / 2.0, center_u + extent_u / 2.0,
            center_v - extent_v / 2.0, center_v + extent_v / 2.0,
        )
    else:
        bounds = tuple(float(value) for value in (
            controls.xmin.value, controls.xmax.value, controls.ymin.value, controls.ymax.value))
    viewport_frame_size(bounds, (1, 1))
    return bounds  # type: ignore[return-value]


def _image_source_data(result):
    x0, x1, y0, y1 = result.extent
    return {"image": [_as_bokeh_rgba(result.image_rgba)], "x": [x0], "y": [y0], "dw": [x1-x0], "dh": [y1-y0]}


def _contour_source_data(result):
    segments = result.contour_segments or []
    return {"xs": [[a[0], b[0]] for a, b in segments], "ys": [[a[1], b[1]] for a, b in segments]}


def _label_source_data(result):
    labels = result.labels or []
    return {"x": [label["x"] for label in labels], "y": [label["y"] for label in labels], "text": [label["text"] for label in labels]}


def _as_bokeh_rgba(image_rgba):
    array = np.ascontiguousarray(image_rgba, dtype=np.uint8)
    return array.view(dtype=np.uint32).reshape(array.shape[:2])


def _axis_labels(viewer):
    labels = {"z": ("X", "Y"), "y": ("X", "Z"), "x": ("Y", "Z")}
    return labels.get(viewer.plane.axis, ("U", "V"))


def _status_text(result, viewer) -> str:
    u0, u1, v0, v1 = result.extent
    width, height = result.stats.resolution
    return (
        f"**Viewport:** U `{u1-u0:g}` × V `{v1-v0:g}`  \n"
        f"**Render:** `{width}` × `{height}` samples · `{result.stats.elapsed_s:.3f}` s"
    )


def _legend_text(legend) -> str:
    if not legend:
        return "No legend."
    entries = []
    for entry in legend[:30]:
        red, green, blue, alpha = entry.color
        entries.append(
            f"<span style='white-space:nowrap;margin-right:0.8em'>"
            f"<span style='display:inline-block;width:0.8em;height:0.8em;"
            f"background:rgba({red},{green},{blue},{alpha/255:.3g});border:1px solid #888'></span> "
            f"<code>{entry.label}</code></span>")
    suffix = f" … {len(legend)-30} more" if len(legend) > 30 else ""
    return "### Legend\n\n<div>" + "".join(entries) + suffix + "</div>"


def _inspection_text(info) -> str:
    point = info["point"]
    cell = info["cell"]
    if cell is None:
        return f"Point `{_format_vec(point)}`: void"
    path = " → ".join(str(entry["id"]) for entry in info["path"])
    return (
        f"Point: `{_format_vec(point)}`  \n"
        f"Cell: `{cell['id']}` · Material: `{cell['material']}` · Density: `{cell['density']}`  \n"
        f"Path: `{path}`"
    )


def _format_vec(vector) -> str:
    return "(" + ", ".join(f"{float(value):.6g}" for value in vector) + ")"


def _v2_css() -> str:
    return """
.aleathor-v2-root {
  max-width: 100%; padding: 10px; box-sizing: border-box;
  background: #f7f8fa; color: #1f2933;
}
.aleathor-v2-root:fullscreen, .aleathor-v2-root:-webkit-full-screen {
  width: 100%; height: 100%; overflow: auto;
}
.aleathor-v2-topbar {
  padding: 0 0 10px 0; align-items: center; justify-content: flex-start;
  border-bottom: 1px solid #d9dde3;
}
.aleathor-v2-main { align-items: flex-start; justify-content: flex-start; }
.aleathor-v2-rail {
  max-height: min(78vh, 900px); overflow-y: auto; overflow-x: hidden;
  background: #ffffff; border: 1px solid #d9dde3; border-radius: 4px;
}
.aleathor-v2-plot-stage {
  flex: 1 1 480px; min-width: 0; overflow: auto; max-width: 100%;
  align-items: center;
}
.aleathor-v2-plot { width: fit-content; max-width: 100%; }
.aleathor-v2-status { margin-top: 4px; color: #334155; }
.aleathor-v2-selection {
  margin-top: 4px; padding: 4px 8px; background: #ffffff;
  border: 1px solid #d9dde3; border-radius: 4px; color: #334155;
}
.aleathor-v2-details { margin-top: 8px; }
@media screen and (max-width: 900px) {
  .aleathor-v2-rail { width: 100% !important; max-height: none; }
  .aleathor-v2-main { flex-direction: column !important; flex-wrap: wrap !important; }
  .aleathor-v2-plot-stage { flex-basis: auto; align-items: flex-start; }
}
"""


def _fullscreen_js() -> str:
    return """
const root = document.querySelector('.aleathor-v2-root')
if (root == null || document.fullscreenEnabled === false) return
if (document.fullscreenElement === root) document.exitFullscreen()
else root.requestFullscreen().catch(() => {})
"""
