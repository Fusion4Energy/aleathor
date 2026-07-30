# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Imperative Bokeh plot adapter for a Panel slice session."""

from __future__ import annotations

from .geometry import data_aspect
from .presentation import axis_labels, contour_data, image_data, label_data, validation_data


class BokehSlicePlot:
    """Own stable Bokeh sources and translate plot events into session commands."""

    def __init__(self, session, context=None):
        self.session = session
        self.context = context
        self.figure = None
        self.source = self.contours = self.validation = None
        self.labels = self.surface_labels = self.selection = None
        self.image_renderer = self.contour_renderer = self.validation_renderer = None
        self.label_renderer = self.surface_label_renderer = None
        self._pane = None
        self._ranges_updating = False
        self._event_callbacks = []
        self._closed = False

    @property
    def panel(self):
        return self._pane

    def show(self):
        import panel as pn
        from bokeh.events import RangesUpdate, Tap
        from bokeh.models import (BasicTickFormatter, BoxZoomTool, ColumnDataSource,
                                  DataRange1d, WheelZoomTool)
        from bokeh.plotting import figure

        result = self.session.render_result
        self.source = ColumnDataSource(image_data(result))
        self.contours = ColumnDataSource(contour_data(result))
        self.validation = ColumnDataSource(validation_data(result))
        self.labels = ColumnDataSource(label_data(result))
        self.surface_labels = ColumnDataSource(label_data(result, kind="surface"))
        self.selection = ColumnDataSource({"x": [], "y": []})
        x_range = DataRange1d(range_padding=0, only_visible=True)
        y_range = DataRange1d(range_padding=0, only_visible=True)
        self.figure = figure(
            title="viewer", x_range=x_range, y_range=y_range,
            match_aspect=True, aspect_scale=1, aspect_ratio=data_aspect(result.extent),
            sizing_mode="scale_width",
            tools="pan,wheel_zoom,box_zoom,tap,reset,save",
            active_scroll="wheel_zoom", active_tap="tap", toolbar_location="above")
        wheel = self.figure.select_one(WheelZoomTool)
        if wheel is not None:
            wheel.zoom_on_axis = False
        box_zoom = self.figure.select_one(BoxZoomTool)
        if box_zoom is not None:
            box_zoom.match_aspect = True
        self.figure.xaxis.formatter = BasicTickFormatter(use_scientific=False)
        self.figure.yaxis.formatter = BasicTickFormatter(use_scientific=False)
        self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = axis_labels(self.session.viewer.plane)
        self.figure.grid.grid_line_alpha, self.figure.grid.grid_line_dash = 0.25, "dotted"
        self.image_renderer = self.figure.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=self.source)
        self.image_renderer.level = "image"
        # Labels, markers, and diagnostics are presentation overlays. Only
        # the slice image determines the fitted data range.
        self.figure.x_range.renderers = [self.image_renderer]
        self.figure.y_range.renderers = [self.image_renderer]
        self.contour_renderer = self.figure.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=self.contours,
                                                    line_color="black", line_width=1.25, line_cap="square")
        self.validation_renderer = self.figure.quad(left="left", right="right", bottom="bottom", top="top", source=self.validation,
                                                     fill_color="#ff3d3d", fill_alpha=0.42, line_color="#ff3d3d", line_alpha=0.9)
        self.label_renderer = self.figure.text(x="x", y="y", text="text", source=self.labels, text_color="white", text_align="center", text_baseline="middle")
        self.surface_label_renderer = self.figure.text(x="x", y="y", text="text", source=self.surface_labels, text_color="white", text_align="center", text_baseline="middle")
        self.figure.scatter(x="x", y="y", source=self.selection, marker="cross", size=12, line_color="white", line_width=2)
        self.figure.on_event(RangesUpdate, self._ranges_changed)
        self.figure.on_event(Tap, self._tap)
        self._event_callbacks = [
            (RangesUpdate.event_name, self._ranges_changed),
            (Tap.event_name, self._tap),
        ]
        # Bokeh owns responsive width-to-height calculation. The Panel pane
        # only embeds the model; overriding its sizing would duplicate that
        # responsibility and can leave the surrounding Column with a stale
        # child height after native fullscreen transitions.
        self._pane = pn.pane.Bokeh(
            self.figure, css_classes=["aleathor-panel-plot"])
        return self._pane

    def apply_result(self, result):
        if self._closed or result is None or self.source is None:
            return
        self._deliver(lambda: self._apply_result(result))

    def _apply_result(self, result):
        self.source.data, self.contours.data = image_data(result), contour_data(result)
        self.validation.data = validation_data(result)
        self.labels.data, self.surface_labels.data = label_data(result), label_data(result, kind="surface")
        self.label_renderer.glyph.text_font_size = "{}pt".format(result.label_font_size)
        self.surface_label_renderer.glyph.text_font_size = "{}pt".format(result.label_font_size)
        self.contour_renderer.visible = result.contour_mode == "vector"
        self.figure.aspect_ratio = data_aspect(result.extent)
        # DataRange1d recomputes from the stable image renderer. Do not assign
        # explicit ranges here: that would turn a browser resize into a
        # configuration mutation and defeat match_aspect.
        self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = axis_labels(self.session.viewer.plane)

    def clear_selection_markers(self):
        if self.selection is not None:
            self._deliver(lambda: setattr(self.selection, "data", {"x": [], "y": []}))

    def sync_selection_markers(self, fallback=None):
        if self._closed or self.selection is None:
            return
        points = list(self.session.viewer.selections)
        if points:
            data = {"x": [point.uv[0] for point in points], "y": [point.uv[1] for point in points]}
        elif fallback is not None:
            data = {"x": [fallback[0]], "y": [fallback[1]]}
        else:
            self.clear_selection_markers()
            return
        self._deliver(lambda: setattr(self.selection, "data", data))

    def _deliver(self, operation):
        if self._closed:
            return False
        if self.context is None:
            operation()
            return True
        return self.context.deliver(operation)

    def _tap(self, event):
        if self._closed:
            return
        self.session.inspect(event.x, event.y)
        self.sync_selection_markers((event.x, event.y))

    def _ranges_changed(self, event):
        # Bokeh emits RangesUpdate from interactive tools once a complete user
        # gesture finishes. DataRange fitting and responsive layout updates do
        # not travel through this event, so they stay presentation-only.
        if not self._closed and not self._ranges_updating:
            self.session.set_viewport_draft((event.x0, event.x1, event.y0, event.y1))
            self.session.apply(plane=False)

    def close(self) -> None:
        """Detach owned callbacks and release references to the displayed plot."""
        if self._closed:
            return
        self._closed = True
        if self.figure is not None:
            callbacks_by_event = getattr(self.figure, "event_callbacks", {})
            for event_name, callback in self._event_callbacks:
                callbacks = callbacks_by_event.get(event_name, ())
                if callback in callbacks:
                    callbacks.remove(callback)
        self._event_callbacks.clear()
        self.session = None
        self.context = None
        self._pane = None
