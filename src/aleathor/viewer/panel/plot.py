# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Own the imperative Bokeh figure, sources, tools, and browser callbacks.

The rest of the Panel viewer works with values; this is the one module that
turns them into Bokeh glyphs.  Sources and renderers are intentionally stable
so a new render updates data instead of rebuilding the document.  Tap and
range events become session commands, while Bokeh alone owns responsive plot
layout.  Customize Bokeh toolbar tools in ``show()``; add new application
commands to the Panel controls, not as hidden Bokeh callbacks.  Every callback
registered here must be detached in ``close()``.
"""

from __future__ import annotations

from .geometry import data_aspect
from .presentation import axis_labels, contour_data, image_data, label_data, validation_data


class BokehSlicePlot:
    """Own stable Bokeh sources and translate plot events into session commands."""

    def __init__(self, session, context=None):
        self.session = session
        self.context = context
        self.figure = None
        self.ticker = None
        self.source = self.contours = self.validation = None
        self.labels = self.surface_labels = self.selection = None
        self.image_renderer = self.contour_renderer = self.validation_renderer = None
        self.label_renderer = self.surface_label_renderer = None
        self._pane = None
        self._ranges_updating = False
        self._event_callbacks = []
        self._resize_callback = None
        self._tick_callback = None
        self._tick_callback_properties = []
        self._closed = False

    @property
    def panel(self):
        return self._pane

    def show(self):
        import panel as pn
        from bokeh.events import RangesUpdate, Tap
        from bokeh.models import (BasicTickFormatter, BoxZoomTool, ColumnDataSource,
                                  CustomJS, DataRange1d, SingleIntervalTicker,
                                  WheelZoomTool)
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
            tools="pan,wheel_zoom,box_zoom,tap,save",
            active_scroll="wheel_zoom", active_tap="tap", toolbar_location="above")
        wheel = self.figure.select_one(WheelZoomTool)
        if wheel is not None:
            wheel.zoom_on_axis = False
        box_zoom = self.figure.select_one(BoxZoomTool)
        if box_zoom is not None:
            box_zoom.match_aspect = True
        self.figure.xaxis.formatter = BasicTickFormatter(use_scientific=False)
        self.figure.yaxis.formatter = BasicTickFormatter(use_scientific=False)
        # A single ticker model makes the X/Y numeric interval structural: the
        # browser coordinator below can adapt one interval, but cannot give
        # the two axes different major or minor spacings.
        self.ticker = SingleIntervalTicker(interval=1.0, num_minor_ticks=5)
        self.figure.xaxis.ticker = self.ticker
        self.figure.yaxis.ticker = self.ticker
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
        # Some notebook/webview combinations do not invalidate a text glyph
        # when its initially empty source receives its first rows.  Start the
        # renderers hidden and make the empty -> populated transition explicit
        # in ``_apply_result`` so that first-time cell labels repaint too.
        self.label_renderer.visible = bool(self.labels.data["text"])
        self.surface_label_renderer.visible = bool(self.surface_labels.data["text"])
        self.figure.scatter(x="x", y="y", source=self.selection, marker="cross", size=12, line_color="white", line_width=2)
        self.figure.on_event(RangesUpdate, self._ranges_changed)
        self.figure.on_event(Tap, self._tap)
        self._event_callbacks = [
            (RangesUpdate.event_name, self._ranges_changed),
            (Tap.event_name, self._tap),
        ]
        # Panel owns the available box and Bokeh owns the frame inside it.  Be
        # explicit about both sides of the normal-flow contract: Panel's
        # wrapper needs its own flex constraints rather than inheriting them
        # implicitly from the figure.
        self._pane = pn.pane.Bokeh(
            self.figure, css_classes=["aleathor-panel-plot"],
            sizing_mode="scale_width", min_width=0)
        self._install_resize_reconciliation(CustomJS)
        self._install_shared_tick_coordinator(CustomJS)
        return self._pane

    def _install_resize_reconciliation(self, CustomJS) -> None:
        """Keep an interactive viewport physically square after frame resize.

        ``DataRange1d`` normally refits itself when Bokeh lays out the plot,
        while a pan or zoom deliberately freezes that auto-range state.  This
        callback runs after either path and makes equal units unconditional.
        It has no application/session channel: it changes Bokeh ranges
        directly and therefore cannot create history or start a render.
        """
        callback = CustomJS(args={"plot": self.figure}, code="""
const state = plot._aleathor_resize_state ??= {width: null, height: null, frame: null}
if (state.frame != null)
  cancelAnimationFrame(state.frame)
state.frame = requestAnimationFrame(() => {
  state.frame = null
  const width = plot.inner_width
  const height = plot.inner_height
  const previousWidth = state.width
  const previousHeight = state.height
  state.width = width
  state.height = height
  if (!(Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0))
    return

  const x = plot.x_range
  const y = plot.y_range
  const values = [x.start, x.end, y.start, y.end]
  if (!values.every(Number.isFinite) || x.start === x.end || y.start === y.end)
    return

  const xCenter = (x.start + x.end) / 2
  const yCenter = (y.start + y.end) / 2
  const xSpan = Math.abs(x.end - x.start)
  const ySpan = Math.abs(y.end - y.start)
  const scale = Number.isFinite(plot.aspect_scale) && plot.aspect_scale > 0 ? plot.aspect_scale : 1
  const interactive = x.have_updated_interactively || y.have_updated_interactively
  const havePreviousFrame = Number.isFinite(previousWidth) && Number.isFinite(previousHeight) &&
    previousWidth > 0 && previousHeight > 0
  const scaleWidth = interactive && havePreviousFrame ? previousWidth : width
  const scaleHeight = interactive && havePreviousFrame ? previousHeight : height
  // Interactive ranges retain their prior physical zoom. Auto-ranged values
  // use Bokeh's fitted result as input. max() contains both incoming spans if
  // they disagree instead of cropping either dimension.
  const unitsPerPixel = Math.max(xSpan / scaleWidth, ySpan / (scaleHeight * scale))
  if (!(Number.isFinite(unitsPerPixel) && unitsPerPixel > 0))
    return
  const nextXSpan = unitsPerPixel * width
  const nextYSpan = unitsPerPixel * height * scale
  const tolerance = 1e-9
  const xChanged = Math.abs(nextXSpan - xSpan) > tolerance * Math.max(nextXSpan, xSpan, 1)
  const yChanged = Math.abs(nextYSpan - ySpan) > tolerance * Math.max(nextYSpan, ySpan, 1)
  if (xChanged) {
    const direction = x.end >= x.start ? 1 : -1
    x.setv({start: xCenter - direction * nextXSpan / 2, end: xCenter + direction * nextXSpan / 2})
  }
  if (yChanged) {
    const direction = y.end >= y.start ? 1 : -1
    y.setv({start: yCenter - direction * nextYSpan / 2, end: yCenter + direction * nextYSpan / 2})
  }
})
""")
        self._resize_callback = callback
        self.figure.js_on_change("inner_width", callback)
        self.figure.js_on_change("inner_height", callback)

    def _install_shared_tick_coordinator(self, CustomJS) -> None:
        """Adapt one shared major/minor tick scale from the physical zoom."""
        callback = CustomJS(args={"plot": self.figure, "ticker": self.ticker}, code="""
const state = plot._aleathor_tick_state ??= {frame: null}
if (state.frame != null)
  cancelAnimationFrame(state.frame)
state.frame = requestAnimationFrame(() => {
  state.frame = null
  const width = plot.inner_width
  const height = plot.inner_height
  const x = plot.x_range
  const y = plot.y_range
  const values = [width, height, x.start, x.end, y.start, y.end]
  if (!values.every(Number.isFinite) || width <= 0 || height <= 0 ||
      x.start === x.end || y.start === y.end)
    return

  const aspectScale = Number.isFinite(plot.aspect_scale) && plot.aspect_scale > 0
    ? plot.aspect_scale : 1
  // Equal-unit range reconciliation should make these equivalent. max() is
  // conservative during a transient frame and avoids overcrowding labels.
  const unitsPerPixel = Math.max(
    Math.abs(x.end - x.start) / width,
    Math.abs(y.end - y.start) / (height * aspectScale),
  )
  if (!(Number.isFinite(unitsPerPixel) && unitsPerPixel > 0))
    return

  const currentInterval = ticker.interval
  const currentPixels = currentInterval / unitsPerPixel
  // Hysteresis prevents a tiny zoom or browser rounding change from making
  // the labels oscillate between adjacent nice intervals.
  if (Number.isFinite(currentInterval) && currentInterval > 0 &&
      currentPixels >= 60 && currentPixels <= 130)
    return

  const rawInterval = unitsPerPixel * 90
  const exponent = Math.floor(Math.log10(rawInterval))
  const normalized = rawInterval / 10 ** exponent
  let mantissa
  if (normalized <= 1.5)
    mantissa = 1
  else if (normalized <= 3.5)
    mantissa = 2
  else if (normalized <= 7.5)
    mantissa = 5
  else
    mantissa = 10
  const interval = mantissa * 10 ** exponent
  if (!(Number.isFinite(interval) && interval > 0))
    return
  // 1/2/5 major values retain pleasant minor intervals of 0.2/0.5/1 times
  // the same decimal power. Both values belong to the one shared ticker.
  const subdivisions = mantissa === 2 ? 4 : 5
  if (ticker.interval !== interval)
    ticker.interval = interval
  if (ticker.num_minor_ticks !== subdivisions)
    ticker.num_minor_ticks = subdivisions
})
""")
        self._tick_callback = callback
        callback_properties = [
            (self.figure, "inner_width"),
            (self.figure, "inner_height"),
            (self.figure.x_range, "start"),
            (self.figure.x_range, "end"),
            (self.figure.y_range, "start"),
            (self.figure.y_range, "end"),
        ]
        for model, property_name in callback_properties:
            model.js_on_change(property_name, callback)
        self._tick_callback_properties = callback_properties

    def apply_result(self, result):
        if self._closed or result is None or self.source is None:
            return
        self._deliver(lambda: self._apply_result(result))

    def _apply_result(self, result):
        self.source.data, self.contours.data = image_data(result), contour_data(result)
        self.validation.data = validation_data(result)
        labels = label_data(result)
        surface_labels = label_data(result, kind="surface")
        self.labels.data, self.surface_labels.data = labels, surface_labels
        # Besides avoiding work for empty overlays, the visibility event
        # forces older Bokeh notebook frontends to redraw a text renderer whose
        # ColumnDataSource was empty when the document was first constructed.
        self.label_renderer.visible = bool(labels["text"])
        self.surface_label_renderer.visible = bool(surface_labels["text"])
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
        # A point-picker button temporarily gives the next tap to the Plane
        # panel. All other taps retain their normal inspection behaviour.
        capture_plane_point = getattr(self.session, "capture_plane_point", None)
        if capture_plane_point is not None and capture_plane_point(event.x, event.y):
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
            if self._resize_callback is not None:
                callbacks_by_property = getattr(self.figure, "js_property_callbacks", {})
                for property_name in ("change:inner_width", "change:inner_height"):
                    callbacks = callbacks_by_property.get(property_name, ())
                    if self._resize_callback in callbacks:
                        callbacks.remove(self._resize_callback)
            if self._tick_callback is not None:
                for model, property_name in self._tick_callback_properties:
                    callbacks_by_property = getattr(model, "js_property_callbacks", {})
                    callbacks = callbacks_by_property.get("change:{}".format(property_name), ())
                    if self._tick_callback in callbacks:
                        callbacks.remove(self._tick_callback)
        self._event_callbacks.clear()
        self._resize_callback = None
        self._tick_callback = None
        self._tick_callback_properties.clear()
        self.session = None
        self.context = None
        self._pane = None
