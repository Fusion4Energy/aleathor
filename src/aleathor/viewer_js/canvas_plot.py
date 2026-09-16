# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Canvas plot owned by the independent JavaScript viewer frontend."""

from __future__ import annotations

from math import isclose

from .panel import (_CANVAS_HORIZONTAL_MARGIN, _CANVAS_VERTICAL_MARGIN,
                    _frame_message)
from .presentation import (analytic_boundary_data, arrangement_completion_data,
                           critical_finding_data, diagnostic_data,
                           sampled_boundary_data,
                           selected_component_outline_data,
                           selected_critical_evidence_data)
from .viewport import CanvasSliceViewport


class CanvasSlicePlot:
    """Bind a duplicated slice session directly to a Canvas viewport."""

    def __init__(self, session, context=None):
        self.session = session
        self.context = context
        self.figure = None
        self.display_layout = None
        self._closed = False
        self._watchers = []
        self._external_points = {}
        self._last_display_request = None
        self._diagnostics_visible = bool(getattr(
            session, "diagnostic_overlays_visible", True))
        self._advanced_diagnostics_visible = bool(getattr(
            session, "diagnostic_advanced_visible", False))
        self._unchecked_areas_visible = bool(getattr(
            session, "diagnostic_unchecked_visible", False))
        self._diagnostic_inputs = (None, None, None, None, None, "All")
        result = session.render_result
        width, height = result.stats.resolution
        self.viewport = CanvasSliceViewport(
            canvas_width=width + _CANVAS_HORIZONTAL_MARGIN,
            canvas_height=height + _CANVAS_VERTICAL_MARGIN,
            initial_bounds=list(result.extent),
            frame=_frame_message(
                result, navigation_id=0, operation="initial",
                geometry_revision=self._geometry_revision(),
                plane=session.committed_config.plane),
            sizing_mode="stretch_width",
            max_width=width + _CANVAS_HORIZONTAL_MARGIN)
        self._watchers.extend((
            self.viewport.param.watch(
                self._navigate, "navigation_events", onlychanged=True),
            self.viewport.param.watch(
                self._inspect, "inspection_events", onlychanged=True),
            self.viewport.param.watch(
                self._diagnostic_selected, "diagnostic_selection_events",
                onlychanged=True),
            self.viewport.param.watch(
                self._browser_timing, "timing_events", onlychanged=True),
        ))
        self.apply_diagnostics(
            session.diagnostic_report, session.diagnostic_grid,
            session.deep_diagnostic_report, session.deep_diagnostic_grid,
            session.transition_diagnostic_report,
            session.diagnostic_finding_filter)

    def show(self):
        return self.viewport

    def _geometry_revision(self):
        return int(getattr(self.session.viewer.model, "geometry_revision", 0))

    def _navigate(self, _event=None):
        if self._closed:
            return
        message = self.viewport.navigation
        if message.get("schema") != "aleathor.canvas-navigation/v1":
            return
        width = max(1, min(8192, int(message.get("width") or 1)))
        height = max(1, min(8192, int(message.get("height") or 1)))
        pixel_size = (width, height)
        bounds = tuple(float(value) for value in message["bounds"])
        operation = str(message.get("operation", "navigation"))
        if operation == "resize":
            committed_bounds = tuple(self.session.committed_config.bounds)
            bounds_changed = any(
                not isclose(current, committed, rel_tol=1e-12, abs_tol=1e-12)
                for current, committed in zip(bounds, committed_bounds))
            resize_request = (pixel_size, bounds)
            if resize_request == self._last_display_request:
                return
            self._last_display_request = resize_request
            if not bounds_changed:
                self.session.render_display(pixel_size)
                return
        else:
            self._last_display_request = pixel_size
        self.session._display_pixel_size = pixel_size
        self.session.navigate(
            bounds,
            browser_token=str(message.get("id", "")))

    def _inspect(self, _event=None):
        if self._closed:
            return
        message = self.viewport.inspection
        if message.get("schema") != "aleathor.canvas-inspection/v1":
            return
        u, v = float(message["u"]), float(message["v"])
        # Match the established plot click contract: an armed point-picker
        # consumes the next click; otherwise the click performs inspection.
        capture_plane_point = getattr(
            self.session, "capture_plane_point", None)
        if capture_plane_point is not None and capture_plane_point(u, v):
            return
        capture_view_center = getattr(
            self.session, "capture_view_center", None)
        if capture_view_center is not None and capture_view_center(u, v):
            return
        self.session.inspect(u, v)
        self.sync_selection_markers(fallback=(u, v))

    def _browser_timing(self, _event=None):
        timing = self.viewport.timing
        if timing.get("schema") != "aleathor.canvas-timing/v1":
            return
        profiler = self.session.performance_profiler
        profiler.record(
            "browser_paint", float(timing.get("paint_ms", 0.0)) / 1000.0,
            request_id=int(timing.get("request_id", 0)),
            operation=str(timing.get("operation", "")),
            details={"frontend": "canvas"})
        interaction = timing.get("interaction_ms")
        if interaction is not None:
            profiler.record(
                "browser_interaction", float(interaction) / 1000.0,
                request_id=int(timing.get("request_id", 0)),
                operation=str(timing.get("operation", "")),
                details={"frontend": "canvas",
                         "browser_clock": "performance.now"})

    def apply_result(self, result, *, reset_view=None, navigation_token=None,
                     operation="render"):
        if self._closed or result is None:
            return
        width, height = result.stats.resolution
        # In responsive mode the ResizeObserver owns the backing-store size.
        # Publishing every native render resolution back as a Canvas dimension
        # creates a browser -> Python -> browser resize/render feedback loop.
        if not self.viewport.responsive:
            self.viewport.canvas_width = width + _CANVAS_HORIZONTAL_MARGIN
            self.viewport.canvas_height = height + _CANVAS_VERTICAL_MARGIN
        try:
            navigation_id = int(navigation_token or self.viewport.navigation["id"])
        except (KeyError, TypeError, ValueError):
            navigation_id = int(self.viewport.navigation.get("id", 0))
        navigation_id = max(
            navigation_id, int(self.viewport.navigation.get("id", 0)))
        if reset_view:
            self.viewport.initial_bounds = list(result.extent)
        self.viewport.frame = _frame_message(
            result, navigation_id=navigation_id, operation=operation,
            geometry_revision=self._geometry_revision(),
            plane=self.session.committed_config.plane)
        self.sync_selection_markers()

    def set_display_width(self, mode, width):
        fixed = mode == "Fixed width"
        self._last_display_request = None
        self.viewport.max_width = (
            int(width) + _CANVAS_HORIZONTAL_MARGIN if fixed else None)
        self.viewport.responsive = not fixed

    def clear_selection_markers(self):
        self.viewport.selection = []

    def sync_selection_markers(self, fallback=None):
        points = list(self.session.viewer.selections)
        if points:
            point = points[-1].uv
        else:
            point = fallback
        self.viewport.selection = (
            [float(point[0]), float(point[1])] if point is not None else [])

    def set_external_points(self, data):
        self._external_points = {
            name: list(values) for name, values in data.items()}

    def apply_diagnostics(self, report, grid, deep_report=None, deep_grid=None,
                          transition_report=None, finding_filter="All"):
        """Publish retained diagnostic evidence without resampling geometry."""
        self._diagnostic_inputs = (
            report, grid, deep_report, deep_grid, transition_report,
            finding_filter)
        self._publish_diagnostics()

    def sync_diagnostic_selection(self):
        self._publish_diagnostics()

    def set_diagnostics_visible(self, visible):
        self._diagnostics_visible = bool(visible)
        self._publish_diagnostics()

    def set_all_diagnostics_visible(self, visible):
        self._advanced_diagnostics_visible = bool(visible)
        self._publish_diagnostics()

    def set_unchecked_areas_visible(self, visible):
        self._unchecked_areas_visible = bool(visible)
        self._publish_diagnostics()

    def _publish_diagnostics(self):
        if self._closed:
            return
        report, grid, deep_report, deep_grid, transition_report, finding_filter = \
            self._diagnostic_inputs
        selected_critical = int(getattr(
            self.session, "diagnostic_selected_critical_index", -1))
        selected_component = int(getattr(
            self.session, "diagnostic_selected_component_index", -1))
        bounds = self.session.committed_config.bounds
        selected = selected_critical_evidence_data(
            transition_report, selected_critical, self.session.viewer.plane,
            display_span=max(abs(bounds[1] - bounds[0]),
                             abs(bounds[3] - bounds[2])))
        diagnostic = diagnostic_data(
            report, grid, deep_report=deep_report, deep_grid=deep_grid,
            finding_filter=finding_filter)
        self.viewport.diagnostics = {
            "schema": "aleathor.canvas-diagnostics/v1",
            "visible": self._diagnostics_visible,
            "advanced": self._advanced_diagnostics_visible,
            "show_unchecked": self._unchecked_areas_visible,
            "markers": diagnostic["markers"],
            "critical_markers": critical_finding_data(
                transition_report, finding_filter=finding_filter),
            "analytic_boundaries": analytic_boundary_data(
                transition_report, finding_filter=finding_filter),
            "sampled_boundaries": sampled_boundary_data(
                report, grid, deep_report=deep_report, deep_grid=deep_grid,
                finding_filter=finding_filter),
            "unchecked": diagnostic["provisional"],
            "coverage": arrangement_completion_data(transition_report),
            "selected": selected,
            "component_outline": selected_component_outline_data(
                report, grid, selected_component),
            "selected_critical_index": selected_critical,
            "selected_component_index": selected_component,
        }

    def _diagnostic_selected(self, _event=None):
        if self._closed:
            return
        target = self.viewport.diagnostic_selection
        if target.get("schema") != "aleathor.canvas-diagnostic-selection/v1":
            return
        source = target.get("source")
        index = int(target.get("index", -1))
        if source == "critical" and index >= 0:
            self.session.select_critical_finding(index)
        elif source == "coverage" and index >= 0:
            self.session.select_diagnostic_component(
                index, deep=target.get("scope") == "deep")
        else:
            return
        self.sync_diagnostic_selection()

    def focus_bounds(self, bounds):
        if bounds is None:
            return
        self.viewport.command = {
            "action": "set_bounds", "bounds": list(bounds),
            "sequence": self.viewport.command.get("sequence", 0) + 1}

    def close(self):
        if self._closed:
            return
        self._closed = True
        for watcher in self._watchers:
            self.viewport.param.unwatch(watcher)
        self._watchers.clear()
