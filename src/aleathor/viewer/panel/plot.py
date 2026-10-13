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

from time import perf_counter

from .geometry import data_aspect
from .presentation import (analytic_boundary_data, arrangement_completion_data, axis_labels,
                           contour_data, critical_finding_data,
                           diagnostic_data,
                           diagnostic_result_catalog,
                           filter_diagnostic_boundary_data, image_data,
                           sampled_boundary_data,
                           label_data,
                           selected_cell_overlay_data,
                           selected_component_outline_data,
                           selected_critical_evidence_data, validation_data)
from .presentation import verified_slice_data


class BokehSlicePlot:
    """Own stable Bokeh sources and translate plot events into session commands."""

    def __init__(self, session, context=None):
        self.session = session
        self.context = context
        self.figure = None
        self.ticker = None
        self.source = self.contours = self.validation = self.diagnostics = self.provisional = None
        self.diagnostic_boundaries = self.sampled_diagnostic_boundaries = None
        self.verified_slice_lines = self.verified_slice_regions = None
        self.verified_slice_witnesses = None
        self.verified_slice_boxes = None
        self.verified_slice_renderers = []
        self.verified_boxes_renderer = None
        self.critical_diagnostics = None
        self.arrangement_completion = None
        self.selected_evidence_witness = self.selected_evidence_probe = None
        self.selected_evidence_points = self.selected_evidence_direction = None
        self.selected_evidence_tile = self.selected_evidence_boundary = None
        self.selected_component_outline = None
        self.selected_cell_overlay = None
        self.labels = self.surface_labels = self.surface_leaders = self.selection = None
        self.external_points = None
        self.display_layout = None
        self.navigation_state = None
        self.refresh_request = None
        self.publication_state = None
        self.browser_timing = None
        self.image_renderer = self.contour_renderer = self.validation_renderer = None
        self.diagnostic_renderer = self.provisional_renderer = None
        self.diagnostic_boundary_halo_renderer = None
        self.diagnostic_boundary_renderer = None
        self.sampled_boundary_halo_renderer = None
        self.sampled_boundary_renderer = None
        self.critical_diagnostic_renderer = None
        self.arrangement_completion_renderer = None
        self.selected_evidence_renderers = []
        self.selected_boundary_renderers = []
        self.advanced_evidence_renderers = []
        self.diagnostic_overlay_renderers = []
        self.diagnostic_context_renderers = []
        self._all_diagnostics_visible = bool(getattr(
            session, "diagnostic_advanced_visible", False))
        self._unchecked_areas_visible = bool(getattr(
            session, "diagnostic_unchecked_visible", False))
        self.selected_cell_overlay_renderer = None
        self.label_renderer = self.surface_label_renderer = self.surface_leader_renderer = None
        self._pane = None
        self._ranges_updating = False
        self._event_callbacks = []
        self._js_event_callbacks = []
        self._publication_callback = None
        self._resize_callback = None
        self._tick_callback = None
        self._tick_callback_properties = []
        self._diagnostic_selection_callback = None
        self._diagnostic_boundary_selection_callback = None
        self._sampled_boundary_selection_callback = None
        self._critical_diagnostic_selection_callback = None
        self._provisional_selection_callback = None
        self._verified_line_selection_callback = None
        self._verified_region_selection_callback = None
        self._verified_witness_selection_callback = None
        self._verified_box_selection_callback = None
        self._closed = False
        self.display_request = None
        self._diagnostics_visible = bool(getattr(
            session, "diagnostic_overlays_visible", True))
        self._diagnostic_boundary_cache = None
        self._diagnostic_boundary_cache_key = None
        self._sampled_boundary_cache = None
        self._sampled_boundary_cache_key = None
        self._external_point_data = {
            "x": [], "y": [], "marker": [], "size": [], "color": [],
            "alpha": [], "label": [],
        }

    @property
    def panel(self):
        return self._pane

    def _sync_coordinate_axes(self):
        """Format offsets without changing stable glyph/picking coordinates."""
        from bokeh.models import BasicTickFormatter, CustomJSTickFormatter, FixedTicker

        plane = self.session.viewer.plane
        self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = axis_labels(plane)
        for axes, plot_range in ((self.figure.xaxis, self.figure.x_range),
                                 (self.figure.yaxis, self.figure.y_range)):
            if plane.axis is not None:
                axes.ticker = self.ticker
                axes.formatter = BasicTickFormatter(use_scientific=False)
            else:
                axes.ticker = FixedTicker()
                axes.formatter = CustomJSTickFormatter(
                    args={"plot_range": plot_range, "ticker": self.ticker},
                    code="""
const center = (plot_range.start + plot_range.end) / 2;
const offset = Math.round((tick - center) / ticker.interval) * ticker.interval;
return Number(offset.toPrecision(12)).toString();
""")

    def show(self):
        import panel as pn
        from bokeh.events import MouseWheel, PanEnd, PanStart, RangesUpdate, Tap
        from bokeh.models import (BoxZoomTool, ColumnDataSource,
                                  CustomJS, DataRange1d, HoverTool, SingleIntervalTicker,
                                  WheelZoomTool)
        from bokeh.plotting import figure

        result = self.session.render_result
        self.display_request = ColumnDataSource(data={"width": [], "height": []})
        self.display_request.on_change("data", self._display_size_changed)
        self.navigation_state = ColumnDataSource(data={"token": [""]})
        self.navigation_state.on_change("data", self._navigation_state_changed)
        self.refresh_request = ColumnDataSource(data={"bounds": [], "token": []})
        self.refresh_request.on_change("data", self._refresh_requested)
        self.publication_state = ColumnDataSource(data={
            "sequence": [0], "request_id": [0], "image_bytes": [0],
            "navigation_token": [""], "operation": ["initial"]})
        self.browser_timing = ColumnDataSource(data={
            "sequence": [], "request_id": [], "receive_ms": [],
            "paint_ms": [], "interaction_ms": [], "operation": []})
        self.browser_timing.on_change("data", self._browser_timing_changed)
        self.source = ColumnDataSource(image_data(result))
        self.contours = ColumnDataSource(contour_data(result))
        self.validation = ColumnDataSource(validation_data(result))
        diagnostic = diagnostic_data(
            self.session.diagnostic_report, self.session.diagnostic_grid,
            deep_report=self.session.deep_diagnostic_report,
            deep_grid=self.session.deep_diagnostic_grid,
            finding_filter=self.session.diagnostic_finding_filter)
        self.diagnostics = ColumnDataSource(diagnostic["markers"])
        self.provisional = ColumnDataSource(diagnostic["provisional"])
        self.diagnostic_boundaries = ColumnDataSource(self._boundary_data(
            self.session.transition_diagnostic_report,
            self.session.diagnostic_finding_filter))
        self.sampled_diagnostic_boundaries = ColumnDataSource(
            self._sampled_boundary_data(
            self.session.diagnostic_report, self.session.diagnostic_grid,
            self.session.deep_diagnostic_report,
            self.session.deep_diagnostic_grid,
            self.session.diagnostic_finding_filter))
        verified = verified_slice_data(
            self.session.verified_slice_report,
            self.session.diagnostic_finding_filter,
            show_details=self._all_diagnostics_visible)
        self.verified_slice_lines = ColumnDataSource(verified["lines"])
        self.verified_slice_regions = ColumnDataSource(verified["regions"])
        self.verified_slice_witnesses = ColumnDataSource(verified["witnesses"])
        self.verified_slice_boxes = ColumnDataSource(verified["boxes"])
        self.critical_diagnostics = ColumnDataSource(critical_finding_data(
            self.session.transition_diagnostic_report,
            finding_filter=self.session.diagnostic_finding_filter))
        self.arrangement_completion = ColumnDataSource(
            arrangement_completion_data(
                self.session.transition_diagnostic_report))
        selected = selected_critical_evidence_data(
            self.session.transition_diagnostic_report,
            self.session.diagnostic_selected_critical_index,
            self.session.viewer.plane,
            display_span=max(
                abs(self.session.committed_config.bounds[1] -
                    self.session.committed_config.bounds[0]),
                abs(self.session.committed_config.bounds[3] -
                    self.session.committed_config.bounds[2])))
        self.selected_evidence_witness = ColumnDataSource(selected["witness"])
        self.selected_evidence_probe = ColumnDataSource(selected["probe"])
        self.selected_evidence_points = ColumnDataSource(selected["probe_points"])
        self.selected_evidence_direction = ColumnDataSource(selected["direction"])
        self.selected_evidence_tile = ColumnDataSource(selected["tile"])
        self.selected_evidence_boundary = ColumnDataSource(selected["boundary"])
        self.selected_component_outline = ColumnDataSource(
            selected_component_outline_data(
                self.session.diagnostic_report, self.session.diagnostic_grid,
                self.session.diagnostic_selected_component_index))
        selected_finding = self._selected_critical_finding()
        selected_grid = self.session.viewer.render_service.cache.get(
            result.grid_ref) if result.grid_ref is not None else None
        self.selected_cell_overlay = ColumnDataSource(
            selected_cell_overlay_data(result, selected_grid, selected_finding))
        self.labels = ColumnDataSource(label_data(result))
        self.surface_labels = ColumnDataSource(label_data(result, kind="surface"))
        self.surface_leaders = ColumnDataSource({"x0": [], "y0": [], "x1": [], "y1": []})
        self.selection = ColumnDataSource({"x": [], "y": []})
        self.external_points = ColumnDataSource(self._external_point_data)
        initial_width = int(self.session.plot_width)
        initial_height = self._fixed_display_height(
            initial_width, data_aspect(result.extent))
        self.display_layout = ColumnDataSource({
            "mode": ["fill"], "width": [initial_width],
            "height": [initial_height], "revision": [0],
            "navigation_token": [self.session._result_navigation_token],
            "x0": [result.extent[0]], "x1": [result.extent[1]],
            "y0": [result.extent[2]], "y1": [result.extent[3]]})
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
        # A single ticker model makes the X/Y numeric interval structural: the
        # browser coordinator below can adapt one interval, but cannot give
        # the two axes different major or minor spacings.
        self.ticker = SingleIntervalTicker(interval=1.0, num_minor_ticks=5)
        self.figure.xaxis.ticker = self.ticker
        self.figure.yaxis.ticker = self.ticker
        self._sync_coordinate_axes()
        self.figure.grid.grid_line_alpha, self.figure.grid.grid_line_dash = 0.25, "dotted"
        self.image_renderer = self.figure.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=self.source)
        self.image_renderer.level = "image"
        self.selected_cell_overlay_renderer = self.figure.image_rgba(
            image="image", x="x", y="y", dw="dw", dh="dh",
            source=self.selected_cell_overlay)
        self.selected_cell_overlay_renderer.level = "image"
        # Labels, markers, and diagnostics are presentation overlays. Only
        # the slice image determines the fitted data range.
        self.figure.x_range.renderers = [self.image_renderer]
        self.figure.y_range.renderers = [self.image_renderer]
        self.contour_renderer = self.figure.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=self.contours,
                                                    line_color="black", line_width=1.25, line_cap="square")
        self.validation_renderer = self.figure.quad(left="left", right="right", bottom="bottom", top="top", source=self.validation,
                                                     fill_color="#ff3d3d", fill_alpha=0.42, line_color="#ff3d3d", line_alpha=0.9)
        self.provisional_renderer = self.figure.quad(
            left="left", right="right", bottom="bottom", top="top", source=self.provisional,
            fill_color="#78909c", fill_alpha=0.08,
            line_color="#546e7a", line_alpha=0.55,
            line_dash="dashed", hatch_pattern="/", hatch_alpha=0.18,
            hatch_color="#546e7a")
        self.arrangement_completion_renderer = self.figure.quad(
            left="left", right="right", bottom="bottom", top="top",
            source=self.arrangement_completion,
            fill_color="color", fill_alpha="alpha",
            line_color="color", line_alpha=0.8, line_dash="dash",
            line_width=1.5)
        self.figure.add_tools(HoverTool(
            renderers=[self.arrangement_completion_renderer],
            tooltips=[("Arrangement coverage", "@label")]))
        self.diagnostic_renderer = self.figure.scatter(
            x="x", y="y", source=self.diagnostics, marker="marker", size=12,
            fill_color="color", line_color="white", line_width=1.5)
        self.figure.add_tools(HoverTool(
            renderers=[self.diagnostic_renderer],
            tooltips=[("Bounded diagnostic", "@label")]))
        self.diagnostic_boundary_halo_renderer = self.figure.multi_line(
            xs="xs", ys="ys", source=self.diagnostic_boundaries,
            line_color="white", line_width=5.0, line_alpha=0.82,
            line_dash="dotted")
        self.diagnostic_boundary_renderer = self.figure.multi_line(
            xs="xs", ys="ys", source=self.diagnostic_boundaries,
            line_color="color", line_width="width", line_alpha="alpha",
            line_dash="dotted")
        self.figure.add_tools(HoverTool(
            renderers=[self.diagnostic_boundary_renderer],
            tooltips=[("Geometry issue boundary", "@label")]))
        self.sampled_boundary_halo_renderer = self.figure.multi_line(
            xs="xs", ys="ys", source=self.sampled_diagnostic_boundaries,
            line_color="white", line_width=4.0, line_alpha=0.7,
            line_dash="dotted")
        self.sampled_boundary_renderer = self.figure.multi_line(
            xs="xs", ys="ys", source=self.sampled_diagnostic_boundaries,
            line_color="color", line_width="width", line_alpha="alpha",
            line_dash="dotted")
        verified_regions = self.figure.patches(
            xs="xs", ys="ys", source=self.verified_slice_regions,
            fill_color="color", fill_alpha=0.16,
            line_color="color", line_alpha=0.6)
        verified_boxes = self.figure.quad(
            left="left", right="right", bottom="bottom", top="top",
            source=self.verified_slice_boxes,
            fill_color="color", fill_alpha="fill_alpha",
            line_color="color", line_alpha="line_alpha",
            line_dash="line_dash")
        self.verified_boxes_renderer = verified_boxes
        self.figure.add_tools(HoverTool(
            renderers=[verified_boxes], tooltips=[("Scan coverage", "@label")]))
        verified_lines = self.figure.multi_line(
            xs="xs", ys="ys", source=self.verified_slice_lines,
            line_color="color", line_width=2.5, line_dash="dash")
        verified_witnesses = self.figure.scatter(
            x="x", y="y", source=self.verified_slice_witnesses,
            marker="marker", size=13, fill_color="color", fill_alpha=0.12,
            line_color="color", line_width=2.2)
        self.verified_slice_renderers = [
            verified_regions, verified_boxes, verified_lines,
            verified_witnesses]
        self.figure.add_tools(HoverTool(
            renderers=[verified_lines],
            tooltips=[("Native boundary evidence", "@label")]))
        self.figure.add_tools(HoverTool(
            renderers=[verified_witnesses],
            tooltips=[("Confirmed point defect", "@label")]))
        self.figure.add_tools(HoverTool(
            renderers=[self.sampled_boundary_renderer],
            tooltips=[("Sampled diagnostic outline", "@label")]))
        self.critical_diagnostic_renderer = self.figure.scatter(
            x="x", y="y", source=self.critical_diagnostics, marker="marker", size=14,
            fill_color="color", fill_alpha=0.15, line_color="color", line_width=3)
        self.figure.add_tools(HoverTool(
            renderers=[self.critical_diagnostic_renderer],
            tooltips=[("Geometry finding", "@label")]))
        tile_renderer = self.figure.quad(
            left="left", right="right", bottom="bottom", top="top",
            source=self.selected_evidence_tile, fill_alpha=0.0,
            line_color="#fb8c00", line_width=2.5, line_dash="dashed")
        selected_boundary_halo_renderer = self.figure.multi_line(
            xs="xs", ys="ys", source=self.selected_evidence_boundary,
            line_color="white", line_dash="dotted", line_width=6.0,
            line_alpha=0.9)
        boundary_renderer = self.figure.multi_line(
            xs="xs", ys="ys", source=self.selected_evidence_boundary,
            line_color="color", line_dash="dotted", line_width=3.5,
            line_alpha=1.0)
        component_outline_renderer = self.figure.quad(
            left="left", right="right", bottom="bottom", top="top",
            source=self.selected_component_outline, fill_alpha=0.04,
            fill_color="color", line_color="color", line_width=3.0)
        probe_renderer = self.figure.segment(
            x0="x0", y0="y0", x1="x1", y1="y1",
            source=self.selected_evidence_probe, line_color="white",
            line_width=4, line_alpha=0.95)
        direction_renderer = self.figure.segment(
            x0="x0", y0="y0", x1="x1", y1="y1",
            source=self.selected_evidence_direction, line_color="#fb8c00",
            line_width=2.5, line_dash="dotted")
        points_renderer = self.figure.scatter(
            x="x", y="y", source=self.selected_evidence_points,
            marker="circle", size=9, fill_color="color", line_color="white",
            line_width=1.5)
        witness_renderer = self.figure.scatter(
            x="x", y="y", source=self.selected_evidence_witness,
            marker="star", size=18, fill_color="#fb8c00",
            line_color="white", line_width=2)
        probe_text_renderer = self.figure.text(
            x="x", y="y", text="text", source=self.selected_evidence_points,
            x_offset=8, y_offset=8, text_font_style="bold",
            text_color="#263238", text_font_size="11px",
            background_fill_color="white", background_fill_alpha=0.82,
            padding=2)
        self.selected_evidence_renderers = [
            tile_renderer, selected_boundary_halo_renderer, boundary_renderer,
            component_outline_renderer,
            probe_renderer, direction_renderer, points_renderer,
            witness_renderer, probe_text_renderer]
        self.selected_boundary_renderers = [
            selected_boundary_halo_renderer, boundary_renderer]
        self.advanced_evidence_renderers = [
            tile_renderer, component_outline_renderer, probe_renderer,
            direction_renderer, points_renderer, witness_renderer,
            probe_text_renderer]
        self.figure.add_tools(HoverTool(
            renderers=self.selected_evidence_renderers,
            tooltips=[("Selected evidence", "@label")]))
        self._diagnostic_selection_callback = self._diagnostic_selected
        self.diagnostics.selected.on_change(
            "indices", self._diagnostic_selection_callback)
        self._diagnostic_boundary_selection_callback = self._diagnostic_boundary_selected
        self.diagnostic_boundaries.selected.on_change(
            "indices", self._diagnostic_boundary_selection_callback)
        self._sampled_boundary_selection_callback = self._sampled_boundary_selected
        self.sampled_diagnostic_boundaries.selected.on_change(
            "indices", self._sampled_boundary_selection_callback)
        self._critical_diagnostic_selection_callback = self._critical_diagnostic_selected
        self.critical_diagnostics.selected.on_change(
            "indices", self._critical_diagnostic_selection_callback)
        self._provisional_selection_callback = self._provisional_selected
        self.provisional.selected.on_change(
            "indices", self._provisional_selection_callback)
        self._verified_line_selection_callback = self._verified_line_selected
        self.verified_slice_lines.selected.on_change(
            "indices", self._verified_line_selection_callback)
        self._verified_region_selection_callback = self._verified_region_selected
        self.verified_slice_regions.selected.on_change(
            "indices", self._verified_region_selection_callback)
        self._verified_witness_selection_callback = self._verified_witness_selected
        self.verified_slice_witnesses.selected.on_change(
            "indices", self._verified_witness_selection_callback)
        self._verified_box_selection_callback = self._verified_box_selected
        self.verified_slice_boxes.selected.on_change(
            "indices", self._verified_box_selection_callback)
        self.diagnostic_overlay_renderers = [
            self.provisional_renderer, self.arrangement_completion_renderer,
            self.diagnostic_boundary_halo_renderer,
            self.diagnostic_boundary_renderer, self.diagnostic_renderer,
            self.sampled_boundary_halo_renderer,
            self.sampled_boundary_renderer,
            self.critical_diagnostic_renderer,
            self.selected_cell_overlay_renderer,
            *self.selected_evidence_renderers,
            *self.verified_slice_renderers,
        ]
        self.diagnostic_context_renderers = [
            verified_regions,
            self.provisional_renderer, self.arrangement_completion_renderer,
            self.sampled_boundary_halo_renderer,
            self.sampled_boundary_renderer, self.selected_cell_overlay_renderer,
            *self.advanced_evidence_renderers,
        ]
        for renderer in self.diagnostic_context_renderers:
            renderer.visible = False
        self.set_diagnostics_visible(self._diagnostics_visible)
        # A small translucent plate keeps IDs legible over both light and dark
        # material colours without hiding much of the underlying geometry.
        self.label_renderer = self.figure.text(
            x="x", y="y", text="text", source=self.labels,
            text_color="white", text_align="center", text_baseline="middle",
            background_fill_color="black", background_fill_alpha=0.48,
            padding=2, border_radius=3)
        # Surface labels sit on the contours themselves, so they carry the same
        # dark red plate as the matplotlib plots: it separates them from the
        # geometry underneath and from the cell/material labels.
        self.surface_label_renderer = self.figure.text(x="x", y="y", text="text", source=self.surface_labels, text_color="white", text_align="center", text_baseline="middle",
                                                       background_fill_color="darkred", background_fill_alpha=0.6, padding=2, border_radius=3)
        self.surface_leader_renderer = self.figure.segment(
            x0="x0", y0="y0", x1="x1", y1="y1", source=self.surface_leaders,
            line_color="darkred", line_width=1.25, line_alpha=0.9)
        # Some notebook/webview combinations do not invalidate a text glyph
        # when its initially empty source receives its first rows.  Start the
        # renderers hidden and make the empty -> populated transition explicit
        # in ``_apply_result`` so that first-time cell labels repaint too.
        self.label_renderer.visible = bool(self.labels.data["text"])
        self.surface_label_renderer.visible = bool(self.surface_labels.data["text"])
        self.figure.scatter(x="x", y="y", source=self.selection, marker="cross", size=12, line_color="white", line_width=2)
        external_renderer = self.figure.scatter(
            x="x", y="y", source=self.external_points, marker="marker",
            size="size", fill_color="color", fill_alpha="alpha",
            line_color="white", line_alpha="alpha", line_width=2)
        self.figure.add_tools(HoverTool(
            renderers=[external_renderer],
            tooltips=[("Lost particle", "@label")]))
        self.figure.on_event(RangesUpdate, self._ranges_changed)
        self.figure.on_event(Tap, self._tap)
        self._event_callbacks = [
            (RangesUpdate.event_name, self._ranges_changed),
            (Tap.event_name, self._tap),
        ]
        gesture_start = CustomJS(args={
            "plot": self.figure,
            "navigation_state": self.navigation_state}, code="""
plot._aleathor_gesture_active = true
plot._aleathor_navigation_started_ms = performance.now()
plot._aleathor_navigation_revision =
  (plot._aleathor_navigation_revision ?? 0) + 1
plot.x_range.have_updated_interactively = true
plot.y_range.have_updated_interactively = true
navigation_state.data = {
  token: [`${plot.id}:${plot._aleathor_navigation_revision}`],
}
""")
        gesture_end = CustomJS(args={"plot": self.figure}, code="""
plot._aleathor_gesture_active = false
""")
        self.figure.js_on_event(PanStart, gesture_start)
        self.figure.js_on_event(PanEnd, gesture_end)
        wheel_start = CustomJS(args={
            "plot": self.figure,
            "navigation_state": self.navigation_state}, code="""
if (!plot._aleathor_wheel_active) {
  plot._aleathor_wheel_active = true
  plot._aleathor_gesture_active = true
  plot._aleathor_navigation_started_ms = performance.now()
  plot._aleathor_navigation_revision =
    (plot._aleathor_navigation_revision ?? 0) + 1
  plot.x_range.have_updated_interactively = true
  plot.y_range.have_updated_interactively = true
  navigation_state.data = {
    token: [`${plot.id}:${plot._aleathor_navigation_revision}`],
  }
}
if (plot._aleathor_wheel_timer != null)
  clearTimeout(plot._aleathor_wheel_timer)
plot._aleathor_wheel_timer = setTimeout(() => {
  plot._aleathor_wheel_timer = null
  plot._aleathor_wheel_active = false
  plot._aleathor_gesture_active = false
}, 150)
""")
        self.figure.js_on_event(MouseWheel, wheel_start)
        self._js_event_callbacks = [
            (PanStart.event_name, gesture_start),
            (PanEnd.event_name, gesture_end),
            (MouseWheel.event_name, wheel_start),
        ]
        publication_callback = CustomJS(args={
            "plot": self.figure,
            "navigation_state": self.navigation_state,
            "publication_state": self.publication_state,
            "browser_timing": self.browser_timing}, code="""
const received = performance.now()
setTimeout(() => {
  const sequence = publication_state.data.sequence[0]
  if (!sequence || publication_state._aleathor_last_sequence === sequence)
    return
  publication_state._aleathor_last_sequence = sequence
  const requestId = publication_state.data.request_id[0]
  const operation = publication_state.data.operation[0]
  const publicationToken = publication_state.data.navigation_token[0]
  const browserToken = navigation_state.data.token[0]
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const painted = performance.now()
    const interactionMs = publicationToken === browserToken &&
      Number.isFinite(plot._aleathor_navigation_started_ms)
      ? painted - plot._aleathor_navigation_started_ms : NaN
    browser_timing.data = {
      sequence: [sequence], request_id: [requestId],
      receive_ms: [received], paint_ms: [painted - received],
      interaction_ms: [interactionMs], operation: [operation],
    }
  }))
}, 0)
""")
        self.source.js_on_change("data", publication_callback)
        self.publication_state.js_on_change("data", publication_callback)
        self._publication_callback = publication_callback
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

    def set_display_width(self, mode, width):
        """Switch between responsive width and a user-selected fixed width."""
        if self._closed or self.figure is None or self._pane is None:
            return
        fixed = mode == "Fixed width"
        width = max(320, min(4000, int(width)))
        height = self._fixed_display_height(
            width, data_aspect(self.session.render_result.extent))

        def apply():
            extent = self.session.render_result.extent
            self.display_layout.data = {
                "mode": ["fixed" if fixed else "fill"],
                "width": [width], "height": [height],
                "revision": self.display_layout.data["revision"],
                "navigation_token": self.display_layout.data["navigation_token"],
                "x0": [extent[0]], "x1": [extent[1]],
                "y0": [extent[2]], "y1": [extent[3]]}
            sizing_mode = "fixed" if fixed else "scale_width"
            self.figure.sizing_mode = sizing_mode
            self._pane.sizing_mode = sizing_mode
            self.figure.width = self.figure.height = None
            self._pane.width = self._pane.height = None
            self.figure.frame_width = width if fixed else None
            self.figure.frame_height = height if fixed else None
            ranges = (
                self.figure.x_range.start, self.figure.x_range.end,
                self.figure.y_range.start, self.figure.y_range.end)
            if not all(value == value and abs(value) < float("inf")
                       for value in ranges):
                self.figure.x_range.start, self.figure.x_range.end = extent[:2]
                self.figure.y_range.start, self.figure.y_range.end = extent[2:]

        self._deliver(apply)

    @staticmethod
    def _fixed_display_height(width, aspect_ratio):
        """Derive canvas height from its X/Y data aspect ratio."""
        try:
            aspect_ratio = float(aspect_ratio)
        except (TypeError, ValueError):
            aspect_ratio = 1.0
        if not 0.0 < aspect_ratio < float("inf"):
            aspect_ratio = 1.0
        return max(1, int(round(float(width) / aspect_ratio)))

    def _install_resize_reconciliation(self, CustomJS) -> None:
        """Keep an interactive viewport physically square after frame resize.

        ``DataRange1d`` normally refits itself when Bokeh lays out the plot,
        while a pan or zoom deliberately freezes that auto-range state.  This
        callback runs after either path and makes equal units unconditional.
        Fullscreen preserves committed bounds and requests a debounced
        display-resolution render. Normal resize stays presentation-only.
        """
        callback = CustomJS(args={
            "plot": self.figure,
            "display_layout": self.display_layout,
            "display_request": self.display_request}, code="""
const state = plot._aleathor_resize_state ??= {
  width: null, height: null, frame: null, layoutRevision: null,
  fullscreen: false,
}
if (state.frame != null)
  cancelAnimationFrame(state.frame)
state.frame = requestAnimationFrame(() => {
  state.frame = null
  if (state.timer != null) {
    clearTimeout(state.timer)
    state.timer = null
  }
  if (plot._aleathor_fullscreen) {
    // Python may publish fixed sizing after the fullscreen transition (a
    // width edit or a completed render). Restore the entire sizing contract
    // before measuring; clearing frame sizes alone collapses a fixed plot.
    let changed = false
    const fixed = display_layout.data.mode[0] === 'fixed'
    const sizing = fixed ? 'fixed' : 'scale_width'
    for (const model of [plot, plot._aleathor_plot_pane].filter(Boolean)) {
      if (model.sizing_mode !== sizing) {
        model.sizing_mode = sizing
        changed = true
      }
    }
    for (const [property, field] of [['frame_width', 'width'], ['frame_height', 'height']]) {
      const size = fixed ? display_layout.data[field][0] : null
      if (plot[property] !== size) {
        plot[property] = size
        changed = true
      }
    }
    if (changed)
      return // Measure only after Bokeh has laid out the restored contract.
  }
  const width = plot.inner_width
  const height = plot.inner_height
  const previousWidth = state.width
  const previousHeight = state.height
  const enteredFullscreen = plot._aleathor_fullscreen && !state.fullscreen
  state.fullscreen = Boolean(plot._aleathor_fullscreen)
  if (!(Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0))
    return
  state.width = width
  state.height = height

  const x = plot.x_range
  const y = plot.y_range
  if (state.timer != null)
    clearTimeout(state.timer)
  if (plot._aleathor_fullscreen) {
    const data = display_layout.data
    const bounds = [data.x0[0], data.x1[0], data.y0[0], data.y1[0]]
    const aspect = (bounds[1] - bounds[0]) / (bounds[3] - bounds[2])
    if (enteredFullscreen && !plot._aleathor_gesture_active) {
      x.have_updated_interactively = y.have_updated_interactively = true
      x.setv({start: bounds[0], end: bounds[1]})
      y.setv({start: bounds[2], end: bounds[3]})
    }
    // Correct the outer aspect for axes/toolbars so the inner frame has
    // equal world units without expanding the requested geometry bounds.
    const outerAspect = plot.outer_width / (width / aspect + plot.outer_height - height)
    const fixed = data.mode[0] === 'fixed'
    if (!fixed && Number.isFinite(outerAspect) && outerAspect > 0 &&
        Math.abs(plot.aspect_ratio - outerAspect) > 1e-4)
      plot.aspect_ratio = outerAspect
    state.timer = setTimeout(() => {
      if (!plot._aleathor_fullscreen)
        return
      // A layout change may have invalidated the measured frame since this
      // timer was scheduled. Never turn an empty frame into a 1-pixel render.
      if (plot.inner_width !== width || plot.inner_height !== height ||
          display_layout.data.mode[0] !== data.mode[0] ||
          plot.sizing_mode !== (fixed ? 'fixed' : 'scale_width') ||
          plot.frame_width !== (fixed ? data.width[0] : null) ||
          plot.frame_height !== (fixed ? data.height[0] : null))
        return
      const ratio = window.devicePixelRatio || 1
      const w = Math.max(1, Math.round(plot.inner_width * ratio))
      const h = Math.max(1, Math.round(plot.inner_height * ratio))
      if (display_request.data.width[0] !== w || display_request.data.height[0] !== h)
        display_request.data = {width: [w], height: [h]}
    }, 250)
    if (enteredFullscreen)
      return
  } else if (display_request.data.width.length) {
    display_request.data = {width: [], height: []}
  }
  const layoutRevision = display_layout.data.revision[0]
  if (state.layoutRevision !== layoutRevision) {
    state.layoutRevision = layoutRevision
    // A gesture which began after the server command owns the ranges. The
    // completed image may still be adopted at its true extent, but cannot
    // reposition the mouse interaction underneath the user.
    if (plot._aleathor_gesture_active)
      return
    const commandToken = display_layout.data.navigation_token[0] ?? ''
    const browserToken = plot._aleathor_navigation_revision == null
      ? '' : `${plot.id}:${plot._aleathor_navigation_revision}`
    if (commandToken !== browserToken)
      return
    const values = [
      display_layout.data.x0[0], display_layout.data.x1[0],
      display_layout.data.y0[0], display_layout.data.y1[0],
    ]
    if (values.every(Number.isFinite) && values[0] < values[1] && values[2] < values[3]) {
      // These are authoritative committed bounds. Leaving auto-fit enabled
      // lets DataRange1d restore its original start/end on the next layout.
      x.have_updated_interactively = true
      y.have_updated_interactively = true
      x.setv({start: values[0], end: values[1]})
      y.setv({start: values[2], end: values[3]})
    }
    return
  }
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
        for property_name in ("sizing_mode", "frame_width", "frame_height"):
            self.figure.js_on_change(property_name, callback)
        self.display_layout.js_on_change("data", callback)
        self.source.js_on_change("data", callback)

    def _install_shared_tick_coordinator(self, CustomJS) -> None:
        """Adapt one shared major/minor tick scale from the physical zoom."""
        callback = CustomJS(args={"plot": self.figure, "ticker": self.ticker,
                                  "x_axis": self.figure.xaxis[0],
                                  "y_axis": self.figure.yaxis[0]}, code="""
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
  if (!(Number.isFinite(currentInterval) && currentInterval > 0 &&
      currentPixels >= 60 && currentPixels <= 130)) {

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
    // the same decimal power. Both axes use the same spacing.
    const subdivisions = mantissa === 2 ? 4 : 5
    if (ticker.interval !== interval)
      ticker.interval = interval
    if (ticker.num_minor_ticks !== subdivisions)
      ticker.num_minor_ticks = subdivisions
  }
  // Keep the shared spacing, but anchor each offset axis at its own center.
  // Fixed ticks move the grid lines too; rounding labels alone is incorrect.
  for (const [axis, range] of [[x_axis, x], [y_axis, y]]) {
    if (axis.ticker === ticker)
      continue
    const center = (range.start + range.end) / 2
    const halfSpan = Math.abs(range.end - range.start) / 2
    const interval = ticker.interval
    const subdivisions = ticker.num_minor_ticks
    const count = Math.floor(halfSpan / interval + 1e-10)
    const minorCount = Math.floor(halfSpan / (interval / subdivisions) + 1e-10)
    const major = [], minor = []
    for (let i = -count; i <= count; i++)
      major.push(center + i * interval)
    for (let i = -minorCount; i <= minorCount; i++) {
      if (i % subdivisions !== 0)
        minor.push(center + i * interval / subdivisions)
    }
    axis.ticker.setv({ticks: major, minor_ticks: minor})
  }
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
            (self.figure.xaxis[0], "ticker"),
            (self.figure.yaxis[0], "ticker"),
        ]
        for model, property_name in callback_properties:
            model.js_on_change(property_name, callback)
        self._tick_callback_properties = callback_properties

    def _display_size_changed(self, _attr, _old, data):
        if self._closed:
            return
        size = ((data["width"][0], data["height"][0]) if data.get("width") else None)
        self.session.render_display(size)

    def _navigation_state_changed(self, _attr, _old, data):
        if self._closed:
            return
        tokens = data.get("token", ())
        if tokens:
            self.session.note_browser_navigation(tokens[0])

    def _refresh_requested(self, _attr, _old, data):
        if self._closed or not data.get("bounds"):
            return
        self.session.navigate(
            tuple(data["bounds"][0]), browser_token=data["token"][0])

    def _browser_timing_changed(self, _attr, _old, data):
        if self._closed or not data.get("request_id"):
            return
        profiler = getattr(self.session, "performance_profiler", None)
        if profiler is None:
            return
        profiler.record(
            "browser_paint", float(data["paint_ms"][0]) / 1000.0,
            request_id=int(data["request_id"][0]),
            operation=str(data["operation"][0]),
            details={
                "browser_receive_ms": float(data["receive_ms"][0]),
                "publication_sequence": int(data["sequence"][0]),
            })
        interaction_ms = float(data["interaction_ms"][0])
        if interaction_ms == interaction_ms:
            profiler.record(
                "browser_interaction", interaction_ms / 1000.0,
                request_id=int(data["request_id"][0]),
                operation=str(data["operation"][0]),
                details={
                    "browser_clock": "performance.now",
                    "publication_sequence": int(data["sequence"][0]),
                })

    def apply_result(self, result, *, reset_view=None, navigation_token=None,
                     operation=None):
        if self._closed or result is None or self.source is None:
            return
        def apply():
            resolved_operation = operation
            if resolved_operation is None:
                resolved_operation = getattr(
                    self.session, "_result_operation", "publication")
            profiler = getattr(self.session, "performance_profiler", None)
            if profiler is None or not profiler.enabled:
                self._apply_result(
                    result, reset_view=reset_view,
                    navigation_token=navigation_token,
                    operation=resolved_operation)
                return
            with profiler.measure(
                    "python_frontend_prepare",
                    request_id=int(getattr(result, "request_id", 0)),
                    operation=resolved_operation,
                    details={"image_bytes": int(result.image_rgba.nbytes)}):
                self._apply_result(
                    result, reset_view=reset_view,
                    navigation_token=navigation_token,
                    operation=resolved_operation)

        self._deliver(apply)

    def _apply_result(self, result, *, reset_view, navigation_token,
                      operation):
        previous_extent = None
        if self.display_layout is not None:
            previous_extent = tuple(
                self.display_layout.data[key][0]
                for key in ("x0", "x1", "y0", "y1"))
        if reset_view is None:
            reset_view = previous_extent != tuple(result.extent)
        if navigation_token is None:
            navigation_token = getattr(
                self.session, "_result_navigation_token", "")
        if operation is None:
            operation = getattr(self.session, "_result_operation", "publication")
        self.source.data, self.contours.data = image_data(result), contour_data(result)
        self.validation.data = validation_data(result)
        labels = label_data(result)
        surface_labels = label_data(result, kind="surface")
        if self.surface_leaders is not None:
            self.surface_leaders.data = {
                "x0": [x for x, leader in zip(surface_labels["anchor_x"], surface_labels["leader"]) if leader],
                "y0": [y for y, leader in zip(surface_labels["anchor_y"], surface_labels["leader"]) if leader],
                "x1": [x for x, leader in zip(surface_labels["x"], surface_labels["leader"]) if leader],
                "y1": [y for y, leader in zip(surface_labels["y"], surface_labels["leader"]) if leader],
            }
        self.labels.data, self.surface_labels.data = labels, surface_labels
        # Besides avoiding work for empty overlays, the visibility event
        # forces older Bokeh notebook frontends to redraw a text renderer whose
        # ColumnDataSource was empty when the document was first constructed.
        self.label_renderer.visible = bool(labels["text"])
        self.surface_label_renderer.visible = bool(surface_labels["text"])
        if self.surface_leader_renderer is not None and self.surface_leaders is not None:
            self.surface_leader_renderer.visible = bool(self.surface_leaders.data["x0"])
        self.label_renderer.glyph.text_font_size = "{}pt".format(result.label_font_size)
        self.surface_label_renderer.glyph.text_font_size = "{}pt".format(result.label_font_size)
        self.contour_renderer.visible = result.contour_mode == "vector"
        aspect_ratio = data_aspect(result.extent)
        self.figure.aspect_ratio = aspect_ratio
        if self.display_layout is not None and self._pane is not None:
            layout = self.display_layout.data
            width = int(self.display_layout.data["width"][0])
            height = self._fixed_display_height(width, aspect_ratio)
            previous_extent = tuple(layout[key][0] for key in ("x0", "x1", "y0", "y1"))
            extent_changed = previous_extent != tuple(result.extent)
            if layout["mode"][0] == "fixed" or extent_changed or reset_view:
                self.display_layout.data = {
                    "mode": layout["mode"], "width": [width], "height": [height],
                    "revision": [int(layout["revision"][0]) +
                                 (1 if reset_view else 0)],
                    "navigation_token": [str(navigation_token)],
                    "x0": [result.extent[0]], "x1": [result.extent[1]],
                    "y0": [result.extent[2]], "y1": [result.extent[3]]}
            if layout["mode"][0] == "fixed":
                self.figure.frame_height = height
        # A changed rendered viewport explicitly refits even interactive
        # DataRange1d ranges. The browser layout callback owns that reset;
        # ordinary responsive resizing remains presentation-only.
        self._sync_coordinate_axes()
        self.apply_selected_evidence()
        if (self.publication_state is not None and
                getattr(self.session, "performance_profiler", None) is not None and
                self.session.performance_profiler.enabled):
            sequence = int(self.publication_state.data["sequence"][0]) + 1
            self.publication_state.data = {
                "sequence": [sequence],
                "request_id": [int(getattr(result, "request_id", 0))],
                "image_bytes": [int(result.image_rgba.nbytes)],
                "navigation_token": [str(navigation_token or "")],
                "operation": [str(operation)]}

    def apply_verified_slice_report(self, report):
        if self.verified_slice_lines is None:
            return
        data = verified_slice_data(
            report, self.session.diagnostic_finding_filter,
            show_details=self._all_diagnostics_visible)
        self.verified_slice_lines.data = data["lines"]
        self.verified_slice_regions.data = data["regions"]
        self.verified_slice_witnesses.data = data["witnesses"]
        self.verified_slice_boxes.data = data["boxes"]
        self.set_diagnostics_visible(self._diagnostics_visible)
        self.sync_diagnostic_selection()

    def apply_diagnostics(self, report, grid, deep_report=None, deep_grid=None,
                          transition_report=None, finding_filter="All"):
        """Update bounded-diagnostic overlays without resampling the image."""
        if self._closed or self.diagnostics is None:
            return
        self._deliver(lambda: self._apply_diagnostics(
            report, grid, deep_report, deep_grid, transition_report,
            finding_filter))

    def _apply_diagnostics(self, report, grid, deep_report, deep_grid,
                           transition_report, finding_filter):
        data = diagnostic_data(report, grid, deep_report=deep_report,
                               deep_grid=deep_grid,
                               finding_filter=finding_filter)
        self.diagnostics.data = data["markers"]
        self.provisional.data = data["provisional"]
        self.diagnostic_boundaries.data = self._boundary_data(
            transition_report, finding_filter)
        self.sampled_diagnostic_boundaries.data = self._sampled_boundary_data(
            report, grid, deep_report, deep_grid, finding_filter)
        self.critical_diagnostics.data = critical_finding_data(
            transition_report, finding_filter=finding_filter)
        self.arrangement_completion.data = arrangement_completion_data(
            transition_report)
        self.sync_diagnostic_selection()

    def _boundary_data(self, transition_report, finding_filter):
        """Shape retained analytic pieces once, then filter without sampling."""
        key = id(transition_report)
        if key != self._diagnostic_boundary_cache_key:
            self._diagnostic_boundary_cache = analytic_boundary_data(
                transition_report, finding_filter="All")
            self._diagnostic_boundary_cache_key = key
        return filter_diagnostic_boundary_data(
            self._diagnostic_boundary_cache, finding_filter)

    def _sampled_boundary_data(self, report, grid, deep_report, deep_grid,
                               finding_filter):
        """Trace sampled component outlines independently of analytic pieces."""
        key = tuple(id(value) for value in (
            report, grid, deep_report, deep_grid))
        if key != self._sampled_boundary_cache_key:
            self._sampled_boundary_cache = sampled_boundary_data(
                report, grid, deep_report=deep_report, deep_grid=deep_grid,
                finding_filter="All")
            self._sampled_boundary_cache_key = key
        return filter_diagnostic_boundary_data(
            self._sampled_boundary_cache, finding_filter)

    def _diagnostic_selected(self, _attribute, _old, indices):
        """Map a Bokeh marker selection back to the bounded component list."""
        if self._closed or not indices or self.diagnostics is None:
            return
        marker_index = int(indices[0])
        component_indices = self.diagnostics.data.get("component_index", ())
        if marker_index >= len(component_indices):
            return
        scopes = self.diagnostics.data.get("scope", ())
        self.session.select_diagnostic_component(
            int(component_indices[marker_index]),
            deep=marker_index < len(scopes) and scopes[marker_index] == "deep")

    def _diagnostic_boundary_selected(self, _attribute, _old, indices):
        """Map a retained analytic piece to its grouped finding."""
        if self._closed or not indices or self.diagnostic_boundaries is None:
            return
        line_index = int(indices[0])
        finding_indices = self.diagnostic_boundaries.data.get(
            "finding_index", ())
        if (line_index < len(finding_indices) and
                int(finding_indices[line_index]) >= 0):
            self.session.select_critical_finding(
                int(finding_indices[line_index]))
            return

    def _sampled_boundary_selected(self, _attribute, _old, indices):
        """Map a sampled outline run to its retained component."""
        if self._closed or not indices or self.sampled_diagnostic_boundaries is None:
            return
        line_index = int(indices[0])
        component_indices = self.sampled_diagnostic_boundaries.data.get(
            "component_index", ())
        if line_index >= len(component_indices):
            return
        scopes = self.sampled_diagnostic_boundaries.data.get("scope", ())
        self.session.select_diagnostic_component(
            int(component_indices[line_index]),
            deep=line_index < len(scopes) and scopes[line_index] == "deep")

    def _critical_diagnostic_selected(self, _attribute, _old, indices):
        if self._closed or not indices or self.critical_diagnostics is None:
            return
        marker_index = int(indices[0])
        finding_indices = self.critical_diagnostics.data.get("finding_index", ())
        if marker_index >= len(finding_indices):
            return
        self.session.select_critical_finding(int(finding_indices[marker_index]))

    def _provisional_selected(self, _attribute, _old, indices):
        if self._closed or not indices or self.provisional is None:
            return
        index = int(indices[0])
        data = self.provisional.data
        if index >= len(data.get("left", ())):
            return
        scopes = data.get("scope", ())
        if index < len(scopes) and scopes[index] != "viewport":
            return
        self.session.select_diagnostic_region((
            data["left"][index], data["right"][index],
            data["bottom"][index], data["top"][index]))

    def _verified_source_selected(self, source, indices):
        if self._closed or not indices or source is None:
            return
        index = int(indices[0])
        keys = source.data.get("evidence_id", source.data.get("kind", ()))
        if index < len(keys) and keys[index]:
            current = self.session.diagnostic_selected_native_kind
            catalog = diagnostic_result_catalog(
                None, None, investigation_snapshot=self.session.investigation_snapshot,
                maximum=1_000_000)
            if keys[index] == current or any(
                    row["index"] == current and keys[index] in row["indices"]
                    for row in catalog["rows"]):
                return
            self.session.select_diagnostic_result(
                "native", str(keys[index]), focus=False)

    def _verified_line_selected(self, _attribute, _old, indices):
        self._verified_source_selected(self.verified_slice_lines, indices)

    def _verified_region_selected(self, _attribute, _old, indices):
        self._verified_source_selected(self.verified_slice_regions, indices)

    def _verified_witness_selected(self, _attribute, _old, indices):
        self._verified_source_selected(self.verified_slice_witnesses, indices)

    def _verified_box_selected(self, _attribute, _old, indices):
        self._verified_source_selected(self.verified_slice_boxes, indices)

    def sync_diagnostic_selection(self):
        """Mirror a navigator selection into the stable diagnostic sources."""
        if self._closed or self.diagnostics is None:
            return
        component = self.session.diagnostic_selected_component_index
        critical = self.session.diagnostic_selected_critical_index
        native = self.session.diagnostic_selected_native_kind
        catalog = diagnostic_result_catalog(
            None, None, investigation_snapshot=self.session.investigation_snapshot,
            maximum=1_000_000)
        native_keys = next((row["indices"] for row in catalog["rows"]
                            if row["index"] == native), (native,))

        def source_index(source, column, value):
            values = source.data.get(column, ())
            return next((index for index, item in enumerate(values)
                         if int(item) == value), None)

        diagnostic_index = source_index(
            self.diagnostics, "component_index", component)
        critical_index = source_index(
            self.critical_diagnostics, "finding_index", critical)
        boundary_components = self.diagnostic_boundaries.data.get(
            "component_index", ())
        boundary_findings = self.diagnostic_boundaries.data.get(
            "finding_indices", ())
        boundary_indices = [
            index for index, _item in enumerate(boundary_components)
            if critical >= 0 and index < len(boundary_findings) and
            critical in tuple(int(value) for value in boundary_findings[index])]
        sampled_components = self.sampled_diagnostic_boundaries.data.get(
            "component_index", ())
        sampled_scopes = self.sampled_diagnostic_boundaries.data.get("scope", ())
        sampled_indices = [
            index for index, item in enumerate(sampled_components)
            if critical < 0 and int(item) == component and
            index < len(sampled_scopes) and sampled_scopes[index] == "viewport"]

        def native_indices(source):
            return [index for index, key in enumerate(
                    source.data.get("evidence_id", ())) if native and key in native_keys]

        def apply():
            self.diagnostics.selected.indices = (
                [diagnostic_index] if diagnostic_index is not None else [])
            self.critical_diagnostics.selected.indices = (
                [critical_index] if critical_index is not None else [])
            self.diagnostic_boundaries.selected.indices = boundary_indices
            self.sampled_diagnostic_boundaries.selected.indices = sampled_indices
            self.verified_slice_lines.selected.indices = native_indices(
                self.verified_slice_lines)
            self.verified_slice_regions.selected.indices = native_indices(
                self.verified_slice_regions)
            self.verified_slice_witnesses.selected.indices = native_indices(
                self.verified_slice_witnesses)
            self.verified_slice_boxes.selected.indices = native_indices(
                self.verified_slice_boxes)

        self._deliver(apply)
        self.apply_selected_evidence()

    def set_diagnostics_visible(self, visible):
        """Show or hide every issue overlay without touching diagnostic data."""
        self._diagnostics_visible = bool(visible)
        if self._closed or not self.diagnostic_overlay_renderers:
            return

        def apply():
            for renderer in self.diagnostic_overlay_renderers:
                if renderer is not None:
                    if renderer in (self.provisional_renderer, self.verified_boxes_renderer):
                        renderer.visible = (
                            self._diagnostics_visible and
                            self._unchecked_areas_visible)
                    else:
                        renderer.visible = (
                            self._diagnostics_visible and
                            (self._all_diagnostics_visible or
                             renderer not in self.diagnostic_context_renderers) and
                            (self.session.verified_slice_report is None or
                             renderer not in (
                                 self.diagnostic_boundary_halo_renderer,
                                 self.diagnostic_boundary_renderer,
                                 self.sampled_boundary_halo_renderer,
                                 self.sampled_boundary_renderer)))

        self._deliver(apply)

    def set_all_diagnostics_visible(self, visible):
        """Toggle contextual maps while retaining the selected explanation."""
        self._all_diagnostics_visible = bool(visible)
        if self._closed:
            return
        self.apply_verified_slice_report(self.session.verified_slice_report)
        self.set_diagnostics_visible(self._diagnostics_visible)

    def set_unchecked_areas_visible(self, visible):
        """Toggle neutral unchecked-area context independently of page maps."""
        self._unchecked_areas_visible = bool(visible)
        if not self._closed:
            self.set_diagnostics_visible(self._diagnostics_visible)

    def apply_selected_evidence(self, bounds=None):
        """Publish retained probe geometry for the selected critical finding."""
        if self._closed or self.selected_evidence_witness is None:
            return
        if bounds is None:
            bounds = self.session.committed_config.bounds
        display_span = max(abs(bounds[1] - bounds[0]),
                           abs(bounds[3] - bounds[2]))
        data = selected_critical_evidence_data(
            self.session.transition_diagnostic_report,
            self.session.diagnostic_selected_critical_index,
            self.session.viewer.plane, display_span=display_span)
        finding = self._selected_critical_finding()
        result = self.session.render_result
        grid = (self.session.viewer.render_service.cache.get(result.grid_ref)
                if result is not None and result.grid_ref is not None else None)
        cells = selected_cell_overlay_data(result, grid, finding)
        component_outline = selected_component_outline_data(
            self.session.diagnostic_report, self.session.diagnostic_grid,
            self.session.diagnostic_selected_component_index)

        def apply():
            self.selected_evidence_witness.data = data["witness"]
            self.selected_evidence_probe.data = data["probe"]
            self.selected_evidence_points.data = data["probe_points"]
            self.selected_evidence_direction.data = data["direction"]
            self.selected_evidence_tile.data = data["tile"]
            self.selected_evidence_boundary.data = data["boundary"]
            self.selected_component_outline.data = component_outline
            self.selected_cell_overlay.data = cells

        self._deliver(apply)

    def _selected_critical_finding(self):
        report = self.session.transition_diagnostic_report or {}
        findings = report.get("critical_findings", ())
        index = self.session.diagnostic_selected_critical_index
        return findings[index] if 0 <= index < len(findings) else None

    def focus_bounds(self, bounds):
        """Zoom the Bokeh presentation without changing the diagnostic viewport."""
        if self._closed or self.figure is None or bounds is None:
            return
        u_min, u_max, v_min, v_max = (float(value) for value in bounds)
        if not (u_min < u_max and v_min < v_max):
            return

        def apply():
            self._ranges_updating = True
            try:
                self.figure.x_range.start = u_min
                self.figure.x_range.end = u_max
                self.figure.y_range.start = v_min
                self.figure.y_range.end = v_max
            finally:
                self._ranges_updating = False

        self._deliver(apply)
        self.apply_selected_evidence((u_min, u_max, v_min, v_max))

    def clear_selection_markers(self):
        if self.selection is not None:
            self._deliver(lambda: setattr(self.selection, "data", {"x": [], "y": []}))

    def set_external_points(self, data):
        """Set a caller-owned point overlay without affecting plot fitting."""
        columns = {
            name: list(data.get(name, ()))
            for name in ("x", "y", "marker", "size", "color", "alpha", "label")
        }
        lengths = {len(values) for values in columns.values()}
        if len(lengths) > 1:
            raise ValueError("external point overlay columns must have equal lengths")
        self._external_point_data = columns
        if self.external_points is not None:
            self._deliver(lambda: setattr(self.external_points, "data", columns))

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
        # or Viewport panel. All other taps retain their normal inspection
        # behaviour.
        capture_plane_point = getattr(self.session, "capture_plane_point", None)
        if capture_plane_point is not None and capture_plane_point(event.x, event.y):
            return
        capture_view_center = getattr(self.session, "capture_view_center", None)
        if capture_view_center is not None and capture_view_center(event.x, event.y):
            return
        self.session.inspect(event.x, event.y)
        self.sync_selection_markers((event.x, event.y))

    def _ranges_changed(self, event):
        # Bokeh emits RangesUpdate from interactive tools once a complete user
        # gesture finishes. DataRange fitting and responsive layout updates do
        # not travel through this event, so they stay presentation-only.
        if not self._closed and not self._ranges_updating:
            tokens = (
                self.navigation_state.data.get("token", ())
                if self.navigation_state is not None else ())
            bounds = (event.x0, event.x1, event.y0, event.y1)
            if tokens and tokens[0]:
                self.session.navigate(bounds, browser_token=tokens[0])
            else:
                self.session.navigate(bounds)

    def close(self) -> None:
        """Detach owned callbacks and release references to the displayed plot."""
        if self._closed:
            return
        self._closed = True
        if self.refresh_request is not None:
            try:
                self.refresh_request.remove_on_change("data", self._refresh_requested)
            except ValueError:
                pass
        if self.display_request is not None:
            try:
                self.display_request.remove_on_change("data", self._display_size_changed)
            except ValueError:
                pass  # Panel standalone export may already have removed it.
        if self.navigation_state is not None:
            try:
                self.navigation_state.remove_on_change(
                    "data", self._navigation_state_changed)
            except ValueError:
                pass
        if self.browser_timing is not None:
            try:
                self.browser_timing.remove_on_change(
                    "data", self._browser_timing_changed)
            except ValueError:
                pass
        if self.figure is not None:
            callbacks_by_event = getattr(self.figure, "event_callbacks", {})
            for event_name, callback in self._event_callbacks:
                callbacks = callbacks_by_event.get(event_name, ())
                if callback in callbacks:
                    callbacks.remove(callback)
            callbacks_by_js_event = getattr(
                self.figure, "js_event_callbacks", {})
            for event_name, callback in self._js_event_callbacks:
                callbacks = callbacks_by_js_event.get(event_name, ())
                if callback in callbacks:
                    callbacks.remove(callback)
            if self._publication_callback is not None:
                for source in (self.source, self.publication_state):
                    callbacks = getattr(
                        source, "js_property_callbacks", {}).get(
                            "change:data", ())
                    if self._publication_callback in callbacks:
                        callbacks.remove(self._publication_callback)
            if self._resize_callback is not None:
                callbacks_by_property = getattr(self.figure, "js_property_callbacks", {})
                for property_name in ("change:inner_width", "change:inner_height",
                                      "change:sizing_mode", "change:frame_width",
                                      "change:frame_height"):
                    callbacks = callbacks_by_property.get(property_name, ())
                    if self._resize_callback in callbacks:
                        callbacks.remove(self._resize_callback)
                callbacks = getattr(
                    self.display_layout, "js_property_callbacks", {}).get(
                        "change:data", ())
                if self._resize_callback in callbacks:
                    callbacks.remove(self._resize_callback)
                callbacks = self.source.js_property_callbacks.get("change:data", ())
                if self._resize_callback in callbacks:
                    callbacks.remove(self._resize_callback)
            if self._tick_callback is not None:
                for model, property_name in self._tick_callback_properties:
                    callbacks_by_property = getattr(model, "js_property_callbacks", {})
                    callbacks = callbacks_by_property.get("change:{}".format(property_name), ())
                    if self._tick_callback in callbacks:
                        callbacks.remove(self._tick_callback)
        self._event_callbacks.clear()
        self._js_event_callbacks.clear()
        self._publication_callback = None
        self._resize_callback = None
        self._tick_callback = None
        self._tick_callback_properties.clear()

        def remove_selection_callback(source, callback):
            if source is None or callback is None:
                return
            try:
                source.selected.remove_on_change("indices", callback)
            except ValueError:
                # Panel/Bokeh document teardown may have detached Python
                # callbacks before the owning viewer is explicitly closed.
                pass

        remove_selection_callback(
            self.diagnostics, self._diagnostic_selection_callback)
        self._diagnostic_selection_callback = None
        remove_selection_callback(
            self.diagnostic_boundaries,
            self._diagnostic_boundary_selection_callback)
        self._diagnostic_boundary_selection_callback = None
        remove_selection_callback(
            self.sampled_diagnostic_boundaries,
            self._sampled_boundary_selection_callback)
        self._sampled_boundary_selection_callback = None
        remove_selection_callback(
            self.critical_diagnostics,
            self._critical_diagnostic_selection_callback)
        self._critical_diagnostic_selection_callback = None
        remove_selection_callback(
            self.provisional, self._provisional_selection_callback)
        self._provisional_selection_callback = None
        remove_selection_callback(
            self.verified_slice_lines, self._verified_line_selection_callback)
        self._verified_line_selection_callback = None
        remove_selection_callback(
            self.verified_slice_regions, self._verified_region_selection_callback)
        self._verified_region_selection_callback = None
        remove_selection_callback(
            self.verified_slice_witnesses,
            self._verified_witness_selection_callback)
        self._verified_witness_selection_callback = None
        remove_selection_callback(
            self.verified_slice_boxes, self._verified_box_selection_callback)
        self._verified_box_selection_callback = None
        self.session = None
        self.context = None
        self._pane = None
        self._diagnostic_boundary_cache = None
        self._diagnostic_boundary_cache_key = None
        self._sampled_boundary_cache = None
        self._sampled_boundary_cache_key = None
