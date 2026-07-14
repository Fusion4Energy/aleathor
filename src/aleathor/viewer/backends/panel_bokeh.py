# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Panel/Bokeh backend for the v1 viewer."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from html import escape
from math import cos, radians, sin
from types import SimpleNamespace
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
    _RANGE_RENDER_DEBOUNCE_MS = 100

    def __init__(self):
        self.figure = None
        self.source = None
        self.contour_source = None
        self.contour_renderer = None
        self.selection_source = None
        self.collected_source = None
        self.right_click_source = None
        self.right_click_pos = None
        self.label_source = None
        self.label_renderer = None
        self.status = None
        self.legend = None
        self.inspection = None
        self.fullscreen_button = None
        self.layout = None
        self.controls = None
        self.plane_controls = None
        self._viewer = None
        self._updating_ranges = False
        self._syncing_controls = False
        self._bounds_widgets = None
        self._controls = None
        self._pn = None
        self._pending_range_callback = None
        self._programmatic_bounds = None
        self._render_executor = None
        self._latest_render_id = 0
        self._closed = False

    def show(self, viewer):
        try:
            import panel as pn
            from bokeh.models import (
                BasicTickFormatter, ColumnDataSource, CustomJS, WheelZoomTool,
            )
            from bokeh.plotting import figure
            from bokeh.events import RangesUpdate, Tap
        except ImportError as exc:
            raise ImportError(
                "The panel viewer backend requires panel and bokeh. "
                "Install with: pip install 'aleathor[panel]'"
            ) from exc

        pn.extension(raw_css=[_fullscreen_css()])
        self._pn = pn
        self._viewer = viewer
        result = viewer.render()

        self._make_sources(ColumnDataSource, result)
        self.figure = self._build_figure(figure, WheelZoomTool, result, viewer)
        self._add_renderers()
        self._style_figure(BasicTickFormatter, viewer)
        self._make_panes(pn, result)
        self.controls = self._build_controls(pn, viewer)
        self.layout = self._build_layout(pn)
        self._wire_figure_events(RangesUpdate, Tap, CustomJS)
        return self.layout

    def _make_sources(self, ColumnDataSource, result) -> None:
        self.source = ColumnDataSource(_source_data(result))
        self.contour_source = ColumnDataSource(_contour_source_data(result))
        self.label_source = ColumnDataSource(_label_source_data(result))
        self.selection_source = ColumnDataSource({"x": [], "y": []})
        self.collected_source = ColumnDataSource({"x": [], "y": []})
        # right_click_pos is written by the contextmenu capture listener (JS only,
        # no Python callback); right_click_source is the action channel written by
        # the context-menu item callbacks and observed by Python.
        self.right_click_pos = ColumnDataSource({"x": [], "y": []})
        self.right_click_source = ColumnDataSource(
            {"x": [], "y": [], "serial": [], "action": []})

    def _update_sources(self, result) -> None:
        if self.source is not None:
            self.source.data = _source_data(result)
        if self.contour_source is not None:
            self.contour_source.data = _contour_source_data(result)
        if self.label_source is not None:
            self.label_source.data = _label_source_data(result)

    def _build_figure(self, figure, WheelZoomTool, result, viewer):
        x0, x1, y0, y1 = result.extent
        width, height = _plot_dimensions(result.extent, viewer.state.pixel_size)
        plot = figure(
            title="viewer",
            x_range=(x0, x1),
            y_range=(y0, y1),
            match_aspect=True,
            width=width,
            height=height,
            sizing_mode="scale_width",
            tools="pan,wheel_zoom,box_zoom,tap,reset,save",
            active_scroll="wheel_zoom",
            active_tap="tap",
        )
        # Bokeh otherwise interprets a wheel event over an axis as a
        # one-dimensional scale operation, which distorts an equal-aspect
        # geometry slice. Keep wheel zoom available inside the plot only.
        wheel_zoom = plot.select_one(WheelZoomTool)
        if wheel_zoom is not None:
            wheel_zoom.zoom_on_axis = False
        return plot

    def _add_renderers(self) -> None:
        image_renderer = self.figure.image_rgba(
            image="image",
            x="x",
            y="y",
            dw="dw",
            dh="dh",
            source=self.source,
        )
        image_renderer.level = "image"
        self.contour_renderer = self.figure.multi_line(
            xs="xs",
            ys="ys",
            source=self.contour_source,
            line_color="black",
            line_width=1.5,
            line_alpha=1.0,
            level="overlay",
        )
        self.label_renderer = self.figure.text(
            x="x",
            y="y",
            text="text",
            source=self.label_source,
            text_align="center",
            text_baseline="middle",
            text_color="white",
            text_font_style="bold",
            background_fill_color="black",
            background_fill_alpha=0.45,
            border_line_color="black",
            border_line_alpha=0.25,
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

    def _style_figure(self, BasicTickFormatter, viewer) -> None:
        self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = _axis_labels(viewer)
        self.figure.grid.grid_line_color = "#888888"
        self.figure.grid.grid_line_alpha = 0.35
        self.figure.grid.grid_line_dash = "dotted"
        self.figure.axis.minor_tick_line_color = "#888888"
        formatter = BasicTickFormatter(use_scientific=False)
        self.figure.xaxis.formatter = formatter
        self.figure.yaxis.formatter = formatter

    def _make_panes(self, pn, result) -> None:
        self.status = pn.pane.Markdown(_status(result, self._viewer))
        self.legend = pn.pane.Markdown(_legend_text(result.legend))
        self.inspection = pn.pane.Markdown("No point selected.")

    def _build_layout(self, pn):
        main = pn.Row(
            pn.Column(self.controls, self.status, self.inspection, width=320),
            pn.pane.Bokeh(self.figure, sizing_mode="scale_width"),
            sizing_mode="scale_width",
            css_classes=["aleathor-panel-viewer-main"],
        )
        return pn.Column(
            main,
            self.legend,
            sizing_mode="scale_width",
            css_classes=["aleathor-panel-viewer-root"],
        )

    def _wire_figure_events(self, RangesUpdate, Tap, CustomJS) -> None:
        self.figure.on_event(RangesUpdate, self._ranges_updated)
        self.figure.on_event(Tap, self._tap)
        self.right_click_source.on_change("data", self._right_click_source_updated)
        # Capture the right-click position into right_click_pos (JS only). The
        # actual action is chosen from the context menu below, whose item
        # callbacks read that position and write to right_click_source.
        self.figure.js_on_event("document_ready", CustomJS(
            args={"plot": self.figure, "pos": self.right_click_pos},
            code=_right_click_capture_js(),
        ))
        self.figure.context_menu = self._build_context_menu(CustomJS)

    def _build_context_menu(self, CustomJS):
        from bokeh.models import DividerItem, Menu, MenuItem

        def _item(label, action):
            return MenuItem(label=label, action=CustomJS(
                args={"pos": self.right_click_pos, "out": self.right_click_source},
                code=_menu_action_js(action),
            ))

        return Menu(items=[
            _item("Inspect here", "inspect"),
            _item("Collect point here", "collect"),
            DividerItem(),
            _item("Clear collected points", "clear"),
        ])

    def update_image(self, result):
        self._update_sources(result)
        if self.contour_renderer is not None:
            self.contour_renderer.visible = result.contour_mode == "vector"
        if self.figure is not None:
            self._set_dimensions(result.extent)
            if not self._ranges_match(result.extent):
                self._set_ranges(result.extent)
            self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = _axis_labels(self._viewer)
        if self.status is not None:
            self.status.object = _status(result, self._viewer)
        if self.legend is not None:
            self.legend.object = _legend_text(result.legend)

    def update_legend(self, legend):
        return None

    def close(self) -> None:
        self._closed = True
        self._latest_render_id += 1
        self._cancel_pending_range_render()
        executor = self._render_executor
        self._render_executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def _request_progressive_render(self):
        """Render a preview and final image without blocking Panel's event loop."""
        self._cancel_pending_range_render()
        if self._viewer is None:
            return None

        # Unit tests and direct backend use do not have a Panel event loop.
        # Keep that path deterministic and return the final result directly.
        execute = getattr(getattr(self._pn, "state", None), "execute", None)
        if execute is None:
            return self._render_current_view()

        request = self._viewer.build_render_request()
        self._latest_render_id = request.request_id
        self._closed = False

        async def _render_in_background():
            await self._render_progressively(request)

        execute(_render_in_background)
        return None

    async def _render_progressively(self, request):
        if self._closed or request.request_id != self._latest_render_id:
            return None
        executor = self._ensure_render_executor()
        loop = asyncio.get_running_loop()
        preview_size = _preview_pixel_size(request.pixel_size)
        requests = []
        if preview_size != request.pixel_size:
            requests.append(replace(request, pixel_size=preview_size))
        requests.append(request)

        try:
            for current in requests:
                result = await loop.run_in_executor(
                    executor, self._viewer.render_service.render, current)
                if self._closed or request.request_id != self._latest_render_id:
                    return None
                self.update_image(result)
        except (RuntimeError, ValueError) as exc:
            if request.request_id == self._latest_render_id and self.status is not None:
                self.status.object = f"Render failed: `{exc}`"
            return None
        return result

    def _ensure_render_executor(self):
        if self._render_executor is None:
            self._render_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="aleathor-panel-render")
        return self._render_executor

    def _render_current_view(self):
        self._cancel_pending_range_render()
        if self._viewer is None:
            return None
        try:
            result = self._viewer.render()
        except (RuntimeError, ValueError) as exc:
            if self.status is not None:
                self.status.object = f"Render failed: `{exc}`"
            return None
        self.update_image(result)
        return result

    def _build_controls(self, pn, viewer):
        controls = self._make_control_widgets(pn, viewer)
        self._controls = controls
        self._bounds_widgets = (
            controls.xmin, controls.xmax, controls.ymin, controls.ymax,
            controls.extend_u, controls.extend_v)
        self._wire_control_events(controls, viewer)
        self.plane_controls = None
        return self._build_control_layout(pn, controls)

    def _make_control_widgets(self, pn, viewer) -> SimpleNamespace:
        widgets = pn.widgets
        u_min, u_max, v_min, v_max = viewer.state.normalized_bounds()
        origin = _view_origin(viewer)
        return SimpleNamespace(
            preset_x=widgets.Button(name="X"),
            preset_y=widgets.Button(name="Y"),
            preset_z=widgets.Button(name="Z"),
            origin_x=widgets.FloatInput(
                name="Origin X", value=origin[0], width=110),
            origin_y=widgets.FloatInput(
                name="Origin Y", value=origin[1], width=110),
            origin_z=widgets.FloatInput(
                name="Origin Z", value=origin[2], width=110),
            vertical_angle=widgets.FloatInput(name="Vertical angle (°)", value=0.0),
            normal_x=widgets.FloatInput(
                name="Normal X", value=_vec_component(viewer.plane.normal, 0, 0.0), width=110),
            normal_y=widgets.FloatInput(
                name="Normal Y", value=_vec_component(viewer.plane.normal, 1, 0.0), width=110),
            normal_z=widgets.FloatInput(
                name="Normal Z", value=_vec_component(viewer.plane.normal, 2, 1.0), width=110),
            up_x=widgets.FloatInput(
                name="Up X", value=_vec_component(viewer.plane.up, 0, 0.0), width=110),
            up_y=widgets.FloatInput(
                name="Up Y", value=_vec_component(viewer.plane.up, 1, 1.0), width=110),
            up_z=widgets.FloatInput(
                name="Up Z", value=_vec_component(viewer.plane.up, 2, 0.0), width=110),
            replot_plane=widgets.Button(name="Update view", button_type="primary"),
            color_by=widgets.Select(
                name="Color by",
                value=viewer.state.color_by,
                options=["cell", "material", "density", "universe", "fill", "importance"],
            ),
            line_by=widgets.Select(
                name="Line by",
                value=viewer.state.line_by or "auto",
                options=["auto", "cell", "material", "universe", "fill"],
            ),
            universe_depth=widgets.IntInput(
                name="Universe depth", value=viewer.state.universe_depth),
            # error_mode=widgets.Select(
            #     name="Error mode",
            #     value=viewer.state.error_mode,
            #     options=["none", "fast", "full"],
            # ),
            # max_pixels=widgets.IntInput(
            #     name="Max pixels", value=viewer.state.max_pixels, step=100_000),
            label_by=widgets.Select(
                name="Labels",
                value=viewer.state.label_by,
                options=["none", "cell", "material"],
            ),
            label_min_pixels=widgets.IntInput(
                name="Label min px", value=viewer.state.label_min_pixels, step=50),
            xmin=widgets.FloatInput(name="U min", value=u_min),
            xmax=widgets.FloatInput(name="U max", value=u_max),
            ymin=widgets.FloatInput(name="V min", value=v_min),
            ymax=widgets.FloatInput(name="V max", value=v_max),
            extend_u=widgets.FloatInput(name="Extend U", value=u_max - u_min),
            extend_v=widgets.FloatInput(name="Extend V", value=v_max - v_min),
            refresh=widgets.Button(name="Refresh", button_type="primary"),
            fullscreen=widgets.Button(name="Fullscreen", button_type="default"),
            zoom_in=widgets.Button(name="Zoom in"),
            zoom_out=widgets.Button(name="Zoom out"),
            reset_aspect=widgets.Button(name="Reset aspect"),
            # pan_left=widgets.Button(name="<"),
            # pan_right=widgets.Button(name=">"),
            # pan_up=widgets.Button(name="^"),
            # pan_down=widgets.Button(name="v"),
            inspect_u=widgets.FloatInput(name="U", value=0.0, width=120),
            inspect_v=widgets.FloatInput(name="V", value=0.0, width=120),
            inspect=widgets.Button(name="Inspect"),
            collect_points=widgets.Toggle(
                name="Collect points", value=viewer.collect_mode),
            group_name=widgets.TextInput(name="Group name", value="group1"),
            save_group=widgets.Button(name="Save group"),
            clear_selection=widgets.Button(name="Clear"),
        )

    def _sync_state_from_controls(
        self, controls: SimpleNamespace, viewer, update_bounds=True,
        use_extents=False, update_plane=True,
    ) -> None:
        viewer.state.color_by = controls.color_by.value
        viewer.state.line_by = (
            None if controls.line_by.value == "auto" else controls.line_by.value)
        viewer.state.universe_depth = int(controls.universe_depth.value)
        # viewer.state.error_mode = controls.error_mode.value
        # viewer.state.max_pixels = int(controls.max_pixels.value)
        viewer.state.label_by = controls.label_by.value
        viewer.state.label_min_pixels = int(controls.label_min_pixels.value)
        if update_bounds:
            viewer.state.bounds = _bounds_from_controls(controls, use_extents=use_extents)
        if update_plane:
            viewer._plane = _plane_from_controls(controls)

    def _wire_control_events(self, controls: SimpleNamespace, viewer) -> None:
        def _apply(event):
            self._apply_controls(
                controls, viewer, event,
                update_plane=getattr(event, "obj", None) is controls.replot_plane)

        def _set_collect_mode(event):
            viewer.collect(event.new)

        self.fullscreen_button = controls.fullscreen
        controls.fullscreen.js_on_click(code=_fullscreen_toggle_js())

        for name in (
            "color_by", "line_by", "universe_depth", # "error_mode", "max_pixels", 
            "label_by", "label_min_pixels",
            "extend_u", "extend_v",
        ):
            getattr(controls, name).param.watch(_apply, "value")
        def _vertical_angle(event):
            angle = radians(float(event.new) % 360.0)
            self._syncing_controls = True
            try:
                controls.normal_x.value = -sin(angle)
                controls.normal_y.value = cos(angle)
                controls.normal_z.value = 0.0
                controls.up_x.value, controls.up_y.value, controls.up_z.value = 0.0, 0.0, 1.0
            finally:
                self._syncing_controls = False
            self._apply_controls(controls, viewer, update_plane=True)
        controls.vertical_angle.param.watch(_vertical_angle, "value")
        controls.collect_points.param.watch(_set_collect_mode, "value")
        for button, callback in (
            (controls.replot_plane, _apply),
            (controls.refresh, _apply),
            (controls.zoom_in, lambda _event: self._zoom_from_controls(controls, viewer, 0.5)),
            (controls.zoom_out, lambda _event: self._zoom_from_controls(controls, viewer, 2.0)),
            (controls.reset_aspect, lambda _event: self._reset_aspect_from_controls(controls, viewer)),
            (controls.preset_x, lambda _event: self._set_plane_preset_from_controls(controls, viewer, "x")),
            (controls.preset_y, lambda _event: self._set_plane_preset_from_controls(controls, viewer, "y")),
            (controls.preset_z, lambda _event: self._set_plane_preset_from_controls(controls, viewer, "z")),
            # (controls.pan_left, lambda _event: self._pan_from_controls(controls, viewer, -0.25, 0.0)),
            # (controls.pan_right, lambda _event: self._pan_from_controls(controls, viewer, 0.25, 0.0)),
            # (controls.pan_up, lambda _event: self._pan_from_controls(controls, viewer, 0.0, 0.25)),
            # (controls.pan_down, lambda _event: self._pan_from_controls(controls, viewer, 0.0, -0.25)),
            (controls.inspect, lambda _event: self._inspect_from_controls(controls, viewer)),
            (controls.save_group, lambda _event: self._save_group_from_controls(controls, viewer)),
            (controls.clear_selection, lambda _event: self._clear_selection_from_controls(viewer)),
        ):
            button.on_click(callback)

    def _build_control_layout(self, pn, controls: SimpleNamespace):
        return pn.Column(
            _control_section(
                pn, "Plane",
                pn.Row(controls.preset_x, controls.preset_y, controls.preset_z),
                _vector_control_group(
                    pn, "Origin", controls.origin_x, controls.origin_y, controls.origin_z),
                controls.vertical_angle,
                _vector_control_group(
                    pn, "Normal", controls.normal_x, controls.normal_y, controls.normal_z),
                _vector_control_group(
                    pn, "Up", controls.up_x, controls.up_y, controls.up_z),
                controls.replot_plane),
            _control_section(
                pn, "Display", controls.color_by, controls.line_by,
                controls.universe_depth, # controls.error_mode, controls.max_pixels
                ),
            _control_section(
                pn, "Viewport", controls.xmin, controls.xmax, controls.ymin,
                controls.ymax, controls.extend_u, controls.extend_v,
                pn.Row(controls.zoom_in, controls.zoom_out, controls.reset_aspect),
                # pn.Row(controls.pan_left, controls.pan_right, controls.pan_up, controls.pan_down)
                ),
            _control_section(pn, "Labels", controls.label_by, controls.label_min_pixels),
            _control_section(
                pn, "Inspect", controls.inspect_u, controls.inspect_v,
                controls.inspect, controls.collect_points, controls.group_name,
                pn.Row(controls.save_group, controls.clear_selection)),
            pn.Row(controls.refresh, controls.fullscreen),
        )

    def _apply_controls(
        self, controls: SimpleNamespace, viewer, _event=None, *,
        update_bounds=True, update_plane=True,
    ):
        if self._viewer is None or self._syncing_controls:
            return None
        event_obj = getattr(_event, "obj", None)
        use_extents = event_obj is controls.extend_u or event_obj is controls.extend_v
        self._sync_state_from_controls(
            controls, viewer, update_bounds=update_bounds, use_extents=use_extents,
            update_plane=update_plane)
        result = self._request_progressive_render()
        self._sync_bounds_from_state(viewer)
        return result

    def _zoom_from_controls(
        self, controls: SimpleNamespace, viewer, factor: float
    ) -> None:
        self._sync_state_from_controls(controls, viewer, update_plane=False)
        _apply_zoom(viewer, factor)
        _recenter_arbitrary_plane_viewport(viewer)
        self._request_progressive_render()
        self._sync_viewport_controls_from_state(viewer)

    def _set_plane_preset_from_controls(
        self, controls: SimpleNamespace, viewer, axis: str
    ) -> None:
        normal, up = _plane_preset_vectors(axis)
        self._syncing_controls = True
        try:
            controls.normal_x.value, controls.normal_y.value, controls.normal_z.value = normal
            controls.up_x.value, controls.up_y.value, controls.up_z.value = up
        finally:
            self._syncing_controls = False
        self._apply_controls(controls, viewer, update_plane=True)

    def _pan_from_controls(
        self, controls: SimpleNamespace, viewer, fu: float, fv: float
    ) -> None:
        self._sync_state_from_controls(controls, viewer, update_plane=False)
        u0, u1, v0, v1 = viewer.state.normalized_bounds()
        viewer.state.bounds = (
            u0 + (u1 - u0) * fu,
            u1 + (u1 - u0) * fu,
            v0 + (v1 - v0) * fv,
            v1 + (v1 - v0) * fv,
        )
        _recenter_arbitrary_plane_viewport(viewer)
        self._request_progressive_render()
        self._sync_viewport_controls_from_state(viewer)

    def _reset_aspect_from_controls(self, controls: SimpleNamespace, viewer) -> None:
        self._sync_state_from_controls(controls, viewer, update_plane=False)
        self._set_dimensions(viewer.state.normalized_bounds())
        self._request_progressive_render()
        self._sync_bounds_from_state(viewer)

    def _inspect_from_controls(self, controls: SimpleNamespace, viewer) -> None:
        self._pick_point(
            controls.inspect_u.value,
            controls.inspect_v.value,
            collect=viewer.collect_mode,
        )

    def _save_group_from_controls(self, controls: SimpleNamespace, viewer) -> None:
        name = _widget_text_value(controls.group_name, default="group1")
        saved = viewer.save_selection(name)
        if self.inspection is not None:
            self.inspection.object = f"Saved `{len(saved)}` point(s) to `{name}`."

    def _clear_selection_from_controls(self, viewer) -> None:
        viewer.clear_selection()
        if self.inspection is not None:
            self.inspection.object = "No point selected."

    def _sync_bounds_from_state(self, viewer) -> None:
        u0, u1, v0, v1 = viewer.state.normalized_bounds()
        self._set_bounds_widgets(u0, u1, v0, v1)

    def _sync_viewport_controls_from_state(self, viewer) -> None:
        self._sync_bounds_from_state(viewer)
        self._set_origin_widgets_from_viewer(viewer)

    def _ranges_updated(self, event):
        if self._updating_ranges or self._viewer is None or self.figure is None:
            return
        bounds = (float(event.x0), float(event.x1), float(event.y0), float(event.y1))
        if self._programmatic_bounds is not None:
            expected = self._programmatic_bounds
            if all(abs(actual - wanted) <= 1e-12 for actual, wanted in zip(bounds, expected)):
                self._programmatic_bounds = None
                return
            self._programmatic_bounds = None
        self._viewer.state.bounds = bounds
        _recenter_arbitrary_plane_viewport(self._viewer)
        self._sync_viewport_controls_from_state(self._viewer)
        self._schedule_range_render()

    def _cancel_pending_range_render(self) -> None:
        callback = self._pending_range_callback
        if callback is None:
            return
        doc = getattr(getattr(self._pn, "state", None), "curdoc", None)
        if doc is not None:
            try:
                doc.remove_timeout_callback(callback)
            except (KeyError, ValueError):
                pass
        self._pending_range_callback = None

    def _schedule_range_render(self) -> None:
        """Coalesce noisy Bokeh range events into one settled render."""
        self._cancel_pending_range_render()
        doc = getattr(getattr(self._pn, "state", None), "curdoc", None)
        if doc is None:
            # Preserve deterministic behavior in non-Panel contexts and tests.
            self._request_progressive_render()
            return

        def _render_when_settled():
            self._pending_range_callback = None
            self._request_progressive_render()

        self._pending_range_callback = doc.add_timeout_callback(
            _render_when_settled, self._RANGE_RENDER_DEBOUNCE_MS)

    def _set_bounds_widgets(self, u0, u1, v0, v1) -> None:
        if self._bounds_widgets is None:
            return
        xmin, xmax, ymin, ymax, *extent_widgets = self._bounds_widgets
        self._syncing_controls = True
        try:
            xmin.value, xmax.value, ymin.value, ymax.value = u0, u1, v0, v1
            if len(extent_widgets) >= 2:
                extent_widgets[0].value = float(u1) - float(u0)
                extent_widgets[1].value = float(v1) - float(v0)
        finally:
            self._syncing_controls = False

    def _set_origin_widgets_from_viewer(self, viewer) -> None:
        if self._controls is None:
            return
        origin = _view_origin(viewer)
        self._syncing_controls = True
        try:
            self._controls.origin_x.value = origin[0]
            self._controls.origin_y.value = origin[1]
            self._controls.origin_z.value = origin[2]
        finally:
            self._syncing_controls = False

    def _set_ranges(self, extent: Tuple[float, float, float, float]) -> None:
        if self.figure is None:
            return
        x0, x1, y0, y1 = extent
        self._programmatic_bounds = (x0, x1, y0, y1)
        self._updating_ranges = True
        try:
            self.figure.x_range.start = x0
            self.figure.x_range.end = x1
            self.figure.y_range.start = y0
            self.figure.y_range.end = y1
        finally:
            self._updating_ranges = False

    def _ranges_match(self, extent: Tuple[float, float, float, float]) -> bool:
        if self.figure is None:
            return False
        current = (
            self.figure.x_range.start,
            self.figure.x_range.end,
            self.figure.y_range.start,
            self.figure.y_range.end,
        )
        if any(value is None for value in current):
            return False
        return bool(np.allclose(current, extent, rtol=1e-12, atol=1e-12))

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

    def _right_click_source_updated(self, attr, old, new) -> None:
        if self._viewer is None:
            return
        actions = new.get("action", [])
        action = actions[-1] if actions else "collect"
        if action == "clear":
            self._viewer.clear_selection()
            if self.inspection is not None:
                self.inspection.object = "### Selection\n\nCollected points cleared."
            return
        xs = new.get("x", [])
        ys = new.get("y", [])
        if not xs or not ys:
            return
        self._pick_point(float(xs[-1]), float(ys[-1]), collect=(action == "collect"))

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


def _fullscreen_css() -> str:
    return """
.aleathor-panel-viewer-root:fullscreen {
    box-sizing: border-box;
    width: 100vw;
    height: 100vh;
    overflow: auto;
    padding: 8px;
    background: white;
}

.aleathor-panel-viewer-root:fullscreen .aleathor-panel-viewer-main {
    min-height: calc(100vh - 150px);
}
"""


def _fullscreen_toggle_js() -> str:
    return """
function find_view(model) {
    const index = (window.Bokeh && window.Bokeh.index) || {}
    for (const id in index) {
        const view = index[id]
        if (view.model === model || (view.model && view.model.id === model.id)) {
            return view
        }
    }
    return null
}

function request_resize() {
    setTimeout(() => window.dispatchEvent(new Event("resize")), 50)
    setTimeout(() => window.dispatchEvent(new Event("resize")), 250)
}

const view = find_view(cb_obj)
let root = null
if (view != null && view.el != null && view.el.closest != null) {
    root = view.el.closest(".aleathor-panel-viewer-root")
}
if (root == null) {
    root = document.querySelector(".aleathor-panel-viewer-root")
}
if (root == null || document.fullscreenEnabled === false) {
    return
}

if (root.dataset.aleathorFullscreenBound !== "1") {
    root.dataset.aleathorFullscreenBound = "1"
    document.addEventListener("fullscreenchange", () => {
        const active = document.fullscreenElement === root
        if ("label" in cb_obj) {
            cb_obj.label = active ? "Exit fullscreen" : "Fullscreen"
        }
        request_resize()
    })
}

if (document.fullscreenElement === root) {
    document.exitFullscreen()
} else {
    root.requestFullscreen().then(request_resize).catch(() => {})
}
"""


def _status(result, viewer=None) -> str:
    w, h = result.stats.resolution
    plane_text = ""
    if viewer is not None:
        plane_text = f"\n\n{_plane_status_text(viewer.plane)}"
    return f"{w} x {h} samples, {result.stats.elapsed_s:.3f} s{plane_text}"


def _plane_status_text(plane: SlicePlane) -> str:
    if plane.axis is not None:
        return f"Plane: `Axis {plane.axis} = {plane.value:g}`"
    return (
        "Plane: `Custom` "
        f"origin=`{_format_vec3(plane.origin)}` "
        f"normal=`{_format_vec3(plane.normal)}` "
        f"up=`{_format_vec3(plane.up)}`"
    )


def _format_vec3(vec) -> str:
    if vec is None:
        return "None"
    return f"({float(vec[0]):.6g}, {float(vec[1]):.6g}, {float(vec[2]):.6g})"


def _legend_text(legend) -> str:
    if not legend:
        return "### Legend\n\nNo legend."
    items = []
    for entry in legend[:30]:
        r, g, b, a = entry.color
        items.append(
            "<span style='display:inline-flex;align-items:center;"
            "gap:0.35em;margin:0 1em 0.35em 0;white-space:nowrap'>"
            f"<span style='display:inline-block;width:0.9em;height:0.9em;"
            f"background:rgba({r},{g},{b},{a / 255:.3g});"
            f"border:1px solid #999'></span>"
            f"<code>{escape(str(entry.label))}</code>"
            "</span>"
        )
    more = ""
    if len(legend) > 30:
        more = (
            "<span style='margin:0 1em 0.35em 0;white-space:nowrap'>"
            f"... {len(legend) - 30} more</span>"
        )
    return (
        "### Legend\n\n"
        "<div style='display:flex;flex-wrap:wrap;align-items:center'>"
        f"{''.join(items)}{more}</div>"
    )


def _control_section(pn, title, *items):
    return pn.Column(
        pn.pane.Markdown(f"### {title}", margin=(8, 0, 2, 0)),
        *items,
        margin=(0, 0, 8, 0),
    )


def _vector_control_group(pn, title, x, y, z):
    return pn.Column(
        pn.pane.Markdown(f"#### {title}", margin=(0, 0, 2, 0)),
        pn.Row(x, y, z, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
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


def _vec_component(vec, index: int, default: float) -> float:
    if vec is None:
        return float(default)
    return float(vec[index])


def _plane_origin_component(plane: SlicePlane, index: int) -> float:
    if plane.origin is not None:
        return _vec_component(plane.origin, index, 0.0)
    if plane.axis == ("x", "y", "z")[index]:
        return float(plane.value)
    return 0.0


def _view_origin(viewer) -> Tuple[float, float, float]:
    """Return the plane point at the center of the current viewport."""
    plane = viewer.plane
    if plane.axis is None:
        return tuple(float(value) for value in plane.origin)
    u0, u1, v0, v1 = viewer.state.normalized_bounds()
    return plane.to_world(0.5 * (u0 + u1), 0.5 * (v0 + v1))


def _plane_from_controls(controls: SimpleNamespace) -> SlicePlane:
    return SlicePlane.from_arbitrary(
        origin=(
            float(controls.origin_x.value),
            float(controls.origin_y.value),
            float(controls.origin_z.value),
        ),
        normal=(
            float(controls.normal_x.value),
            float(controls.normal_y.value),
            float(controls.normal_z.value),
        ),
        up=(
            float(controls.up_x.value),
            float(controls.up_y.value),
            float(controls.up_z.value),
        )
    )


def _plane_preset_vectors(axis: str):
    axis = str(axis).lower()
    if axis == "x":
        return (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    if axis == "y":
        return (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    if axis == "z":
        return (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)
    raise ValueError("axis preset must be 'x', 'y', or 'z'")


def _bounds_from_controls(
    controls: SimpleNamespace, *, use_extents: bool = False
) -> Tuple[float, float, float, float]:
    u0 = float(controls.xmin.value)
    u1 = float(controls.xmax.value)
    v0 = float(controls.ymin.value)
    v1 = float(controls.ymax.value)
    if not use_extents:
        return u0, u1, v0, v1

    du = max(1e-15, abs(float(controls.extend_u.value)))
    dv = max(1e-15, abs(float(controls.extend_v.value)))
    cu = 0.5 * (u0 + u1)
    cv = 0.5 * (v0 + v1)
    return cu - 0.5 * du, cu + 0.5 * du, cv - 0.5 * dv, cv + 0.5 * dv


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


def _preview_pixel_size(pixel_size: Tuple[int, int]) -> Tuple[int, int]:
    """Return a preview with one quarter of the final pixel count."""
    width, height = pixel_size
    return max(1, int(width) // 2), max(1, int(height) // 2)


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


def _recenter_arbitrary_plane_viewport(viewer) -> None:
    plane = viewer.plane
    if plane.axis is not None:
        return

    u_min, u_max, v_min, v_max = viewer.state.normalized_bounds()
    cu = 0.5 * (u_min + u_max)
    cv = 0.5 * (v_min + v_max)
    width = float(u_max) - float(u_min)
    height = float(v_max) - float(v_min)
    viewer._plane = SlicePlane.from_arbitrary(
        plane.to_world(cu, cv),
        plane.normal,
        plane.up,
    )
    viewer.state.bounds = (-0.5 * width, 0.5 * width, -0.5 * height, 0.5 * height)


def _right_click_capture_js() -> str:
    """Capture the right-click position (in data coords) into the ``pos`` source.

    This only records where the user right-clicked; it does not trigger any
    action. Bokeh shows ``Plot.context_menu`` on the same event, and the menu
    item callbacks (see ``_menu_action_js``) read this position. The
    ``Bokeh.index`` / ``frame.x_scale.invert`` access is the same pattern
    BokehJS uses internally and is current in Bokeh 3.x.
    """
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
        pos.data = {x: [view.frame.x_scale.invert(sx)], y: [view.frame.y_scale.invert(sy)]}
        pos.change.emit()
    })
}
install()
"""


def _menu_action_js(action: str) -> str:
    """CustomJS for a context-menu item: emit the captured position + action.

    Reads the last right-click position from ``pos`` and writes it, with the
    chosen ``action`` and a bumped serial, to ``out`` (observed by Python in
    ``_right_click_source_updated``). The serial guarantees a ``data`` change
    even when the same point/action is chosen twice.
    """
    return """
const xs = pos.data.x || []
const ys = pos.data.y || []
const x = xs.length ? xs[xs.length - 1] : 0
const y = ys.length ? ys[ys.length - 1] : 0
const serials = out.data.serial || []
const serial = serials.length == 0 ? 1 : serials[serials.length - 1] + 1
out.data = {x: [x], y: [y], serial: [serial], action: ["__ACTION__"]}
out.change.emit()
""".replace("__ACTION__", action)


def _widget_text_value(widget, default: str = "") -> str:
    value = getattr(widget, "value_input", None)
    if value is None:
        value = getattr(widget, "value", "")
    value = str(value).strip()
    return value or default


def _point_text(point) -> str:
    x, y, z = point
    return f"({x:.6g}, {y:.6g}, {z:.6g})"
