# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Panel notebook adapter for the dedicated Canvas slice viewer."""

from __future__ import annotations

from asyncio import get_running_loop
from base64 import b64encode
from dataclasses import replace
from io import BytesIO
from math import isfinite
from threading import Thread
from time import perf_counter
from uuid import uuid4

import numpy as np
import panel as pn

from aleathor.viewer.config import ViewConfig
from aleathor.viewer.plane import SlicePlane
from aleathor.viewer.viewport import Viewport2D
from .context import FrontendContext
from .presentation import (
    axis_labels, color_legend_view, contour_data, selection_text, status_text)

from .viewport import CanvasSliceViewport


_CONTROL_WIDTH = 238
_SIDEBAR_WIDTH = 270
_CANVAS_HORIZONTAL_MARGIN = 74
_CANVAS_VERTICAL_MARGIN = 60
_COLOR_OPTIONS = {
    "Material": "material",
    "Cell": "cell",
    "Universe": "universe",
    "Density": "density",
    "Neutron importance": "importance:neutron",
    "Photon importance": "importance:photon",
    "Electron importance": "importance:electron",
}


def _extension_options(context):
    comms = context.panel_notebook_comms if context is not None else None
    return {"comms": comms} if comms is not None else {}


def _frame_image(result):
    """Encode bottom-up render rows as a conventional top-down PNG."""
    from PIL import Image

    image = Image.fromarray(np.flipud(result.image_rgba))
    output = BytesIO()
    image.save(output, format="PNG")
    encoded = b64encode(output.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def _frame_contours(result):
    """Encode vector segments compactly for a browser-owned Path2D."""
    columns = contour_data(result)
    count = len(columns["x0"])
    if not count:
        return {"schema": "aleathor.canvas-contours/v1", "count": 0,
                "encoding": "float32-le/base64",
                "coordinate_space": "frame-pixels", "data": ""}
    x0, x1, y0, y1 = result.extent
    width, height = result.stats.resolution
    x_scale = float(width) / (x1 - x0)
    y_scale = float(height) / (y1 - y0)
    packed = np.column_stack((
        (np.asarray(columns["x0"], dtype=np.float64) - x0) * x_scale,
        (y1 - np.asarray(columns["y0"], dtype=np.float64)) * y_scale,
        (np.asarray(columns["x1"], dtype=np.float64) - x0) * x_scale,
        (y1 - np.asarray(columns["y1"], dtype=np.float64)) * y_scale,
    )).astype("<f4")
    return {
        "schema": "aleathor.canvas-contours/v1", "count": count,
        "encoding": "float32-le/base64",
        "coordinate_space": "frame-pixels",
        "data": b64encode(packed.tobytes(order="C")).decode("ascii"),
    }


def _frame_message(result, *, navigation_id, operation, geometry_revision=0,
                   plane=None):
    """Build the versioned Python-to-browser frame contract."""
    width, height = result.stats.resolution
    return {
        "schema": "aleathor.canvas-frame/v1",
        "request_id": int(result.request_id),
        "navigation_id": int(navigation_id),
        "operation": str(operation),
        "geometry_revision": int(geometry_revision),
        "bounds": [float(value) for value in result.extent],
        "width": int(width),
        "height": int(height),
        "image": _frame_image(result),
        "contours": _frame_contours(result),
        "labels": [
            {
                "x": float(label["x"]), "y": float(label["y"]),
                "anchor_x": float(label.get("anchor_x", label["x"])),
                "anchor_y": float(label.get("anchor_y", label["y"])),
                "leader": bool(label.get("leader", False)),
                "text": str(label["text"]),
            }
            for label in (getattr(result, "labels", None) or ())
        ],
        "label_font_size": int(getattr(result, "label_font_size", 10)),
        "axis_labels": list(axis_labels(plane)) if plane is not None else ["U", "V"],
    }


def _navigation_config(config, bounds):
    values = tuple(float(value) for value in bounds)
    if (len(values) != 4 or not all(isfinite(value) for value in values) or
            values[0] >= values[1] or values[2] >= values[3]):
        raise ValueError("navigation bounds must be four ordered finite values")
    viewport = Viewport2D.from_bounds(config.plane, values)
    return replace(config, bounds=values, viewport=viewport)


class PanelJavaScriptSliceViewer(pn.viewable.Viewer):
    """Notebook component whose plot area is owned by vanilla JavaScript."""

    def __init__(self, viewer, config, result, context=None, **params):
        super().__init__(**params)
        self.viewer = viewer
        self.context = context or FrontendContext()
        self._config = config
        self._initial_config = config
        self._result = result
        self._closed = False
        self._rendering = False
        self._pending = None
        self._generation = 0
        self._cancel_requested = set()
        self._command_sequence = 0
        self._watchers = []
        self._root_class = "aleathor-js-viewer-{}".format(uuid4().hex)
        self._dispatcher = self._capture_dispatcher()

        self.axis = pn.widgets.Select(
            label="Slice axis", options=["x", "y", "z"],
            value=config.plane.axis or "z", width=_CONTROL_WIDTH)
        self.position = pn.widgets.FloatInput(
            label="Position", value=float(config.plane.value),
            width=_CONTROL_WIDTH)
        self.render_width = pn.widgets.IntInput(
            label="Render width", value=int(config.pixel_size[0]), start=1,
            width=115)
        self.render_height = pn.widgets.IntInput(
            label="Render height", value=int(config.pixel_size[1]), start=1,
            width=115)
        self.color_by = pn.widgets.Select(
            label="Color by", options=_COLOR_OPTIONS,
            value=config.color_by, width=_CONTROL_WIDTH)
        self.show_contours = pn.widgets.Checkbox(
            label="Show contours", value=bool(config.show_contours),
            width=_CONTROL_WIDTH)
        self.interaction_mode = pn.widgets.Select(
            label="Drag tool", options={"Pan": "pan", "Box zoom": "box_zoom"},
            value="pan", width=_CONTROL_WIDTH)
        self.show_grid = pn.widgets.Checkbox(
            label="Canvas axes and grid", value=True, width=_CONTROL_WIDTH)
        self.responsive_canvas = pn.widgets.Checkbox(
            label="Responsive / HiDPI canvas", value=False, width=_CONTROL_WIDTH)
        self.render_button = pn.widgets.Button(
            label="Render", color="primary", width=110)
        self.reset_button = pn.widgets.Button(label="Reset view", width=110)
        self.back_button = pn.widgets.Button(label="Back", width=72)
        self.forward_button = pn.widgets.Button(label="Forward", width=72)
        self.fullscreen_button = pn.widgets.Button(label="Fullscreen", width=100)
        self.controls_button = pn.widgets.Toggle(
            label="Controls", value=True, width=82)
        self.stop_button = pn.widgets.Button(
            label="Stop", color="danger", width=65, disabled=True)
        self.save_button = pn.widgets.Button(
            label="Save PNG", color="primary", width=_CONTROL_WIDTH)
        self.busy = pn.indicators.LoadingSpinner(
            value=False, size=22, width=22, height=22)
        self.status = pn.pane.Markdown(status_text(result), min_height=28)
        self.inspection = pn.pane.Markdown(
            "Click the slice to inspect its exact geometry ownership.",
            sizing_mode="stretch_width")
        self.legend = pn.pane.HTML(
            color_legend_view(result)["html"], sizing_mode="stretch_width")

        width, height = result.stats.resolution
        self.viewport = CanvasSliceViewport(
            name=self._root_class + "-viewport",
            canvas_width=width + _CANVAS_HORIZONTAL_MARGIN,
            canvas_height=height + _CANVAS_VERTICAL_MARGIN,
            frame=_frame_message(
                result, navigation_id=0, operation="initial",
                geometry_revision=self._geometry_revision(), plane=config.plane),
            initial_bounds=list(result.extent),
            interaction_mode=self.interaction_mode.value,
            show_grid=self.show_grid.value,
            sizing_mode="stretch_width",
            max_width=width + _CANVAS_HORIZONTAL_MARGIN)
        self._watchers.extend((
            self.viewport.param.watch(
                self._navigate, "navigation_events", onlychanged=True),
            self.viewport.param.watch(
                self._inspect, "inspection_events", onlychanged=True),
            self.viewport.param.watch(
                self._browser_timing, "timing_events", onlychanged=True),
        ))
        self.render_button.on_click(self._apply_controls)
        self.reset_button.on_click(self._reset)
        self.save_button.on_click(self._save)
        self.back_button.on_click(lambda _event: self._canvas_command("back"))
        self.forward_button.on_click(lambda _event: self._canvas_command("forward"))
        self.fullscreen_button.js_on_click(
            code="""
const findRoot = node => {
  const match = node.querySelector?.('.%s')
  if (match) return match
  for (const element of node.querySelectorAll?.('*') || []) {
    if (element.shadowRoot) {
      const nested = findRoot(element.shadowRoot)
      if (nested) return nested
    }
  }
  return null
}
const root = findRoot(document)
if (!root || !root.requestFullscreen) return
if (document.fullscreenElement === root) document.exitFullscreen()
else root.requestFullscreen()
""" % self._root_class)
        self.stop_button.on_click(self._stop)
        self.interaction_mode.param.watch(
            lambda event: setattr(self.viewport, "interaction_mode", event.new),
            "value")
        self.show_grid.param.watch(
            lambda event: setattr(self.viewport, "show_grid", event.new), "value")
        self.responsive_canvas.param.watch(self._responsive_changed, "value")

        probe = self.context.attach(".{}".format(self._root_class))
        sidebar_items = [
            "### JavaScript slice viewer", self.axis, self.position,
            pn.Row(self.render_width, self.render_height),
            self.color_by, self.show_contours,
            self.interaction_mode, self.show_grid, self.responsive_canvas,
            pn.Row(self.back_button, self.forward_button),
            pn.Row(self.reset_button, self.render_button),
            pn.Row(self.fullscreen_button, self.stop_button), self.save_button,
            self.busy, self.status,
        ]
        if probe is not None:
            sidebar_items.append(probe)
        self.sidebar = pn.WidgetBox(
            *sidebar_items, width=_SIDEBAR_WIDTH, min_width=_SIDEBAR_WIDTH,
            max_width=_SIDEBAR_WIDTH, sizing_mode="fixed")
        self._layout = pn.Row(
            self.sidebar,
            pn.Column(self.viewport, self.inspection,
                      pn.pane.Markdown("**Color legend**"), self.legend,
                      sizing_mode="stretch_width", min_width=0),
            sizing_mode="stretch_width", css_classes=[self._root_class])
        self.controls_button.param.watch(
            lambda event: setattr(self.sidebar, "visible", event.new), "value")
        self._layout.insert(0, pn.Column(self.controls_button, width=90))

    @classmethod
    def from_viewer(cls, viewer):
        context = FrontendContext()
        pn.extension(**_extension_options(context))
        config = ViewConfig.from_viewer(viewer)
        viewer._request_id += 1
        request = replace(
            config.to_render_request(request_id=viewer._request_id),
            contour_mode="vector")
        result = viewer.render_service.render(request)
        return cls(viewer, config, result, context=context)

    def __panel__(self):
        return self._layout

    @staticmethod
    def _capture_dispatcher():
        document = pn.state.curdoc
        if document is not None:
            return lambda operation: document.add_next_tick_callback(operation)
        try:
            loop = get_running_loop()
        except RuntimeError:
            return lambda operation: operation()
        return loop.call_soon_threadsafe

    def _config_from_controls(self):
        axis = str(self.axis.value)
        value = float(self.position.value)
        plane = SlicePlane.from_axis(axis, value)
        current = self._config.viewport.projected_to(plane)
        center = list(current.center)
        center[{"x": 0, "y": 1, "z": 2}[axis]] = value
        viewport = Viewport2D(tuple(center), current.extent)
        pixel_size = (
            int(self.render_width.value), int(self.render_height.value))
        return replace(
            self._config, plane=plane, viewport=viewport,
            bounds=viewport.bounds_for(plane),
            pixel_size=pixel_size,
            color_by=str(self.color_by.value),
            show_contours=bool(self.show_contours.value))

    def _apply_controls(self, _event=None):
        if self._closed:
            return
        try:
            config = self._config_from_controls()
        except (TypeError, ValueError) as error:
            self.status.object = "**Invalid view:** {}".format(error)
            return
        self._submit(config, self.viewport.navigation["id"], "controls")

    def _reset(self, _event=None):
        if self._closed:
            return
        config = self._initial_config
        self.axis.value = config.plane.axis or "z"
        self.position.value = float(config.plane.value)
        self.render_width.value = int(config.pixel_size[0])
        self.render_height.value = int(config.pixel_size[1])
        self.color_by.value = config.color_by
        self.show_contours.value = config.show_contours
        self.viewport.selection = []
        self._submit(config, self.viewport.navigation["id"], "reset")

    def _save(self, _event=None):
        if not self._closed:
            self.viewport.download_requests += 1

    def _canvas_command(self, action):
        if self._closed:
            return
        self._command_sequence += 1
        self.viewport.command = {
            "action": str(action), "sequence": self._command_sequence}

    def _responsive_changed(self, event):
        self.viewport.max_width = (
            None if event.new else
            int(self.render_width.value) + _CANVAS_HORIZONTAL_MARGIN)
        self.viewport.responsive = bool(event.new)

    def _stop(self, _event=None):
        """Request cooperative native cancellation and discard queued work."""
        if self._closed or not self._rendering:
            return
        self._cancel_requested.add(self._generation)
        self._pending = None
        try:
            self.viewer.model._sys.request_interrupt()
        except (AttributeError, RuntimeError):
            self.status.object = "Cancellation requested; waiting for native work to return."
        else:
            self.status.object = "Cancelling native render…"

    def _navigate(self, _event=None):
        if self._closed:
            return
        try:
            navigation = self.viewport.navigation
            if navigation.get("schema") != "aleathor.canvas-navigation/v1":
                raise ValueError("unsupported navigation message")
            config = _navigation_config(self._config, navigation["bounds"])
            width = int(navigation.get("width") or config.pixel_size[0])
            height = int(navigation.get("height") or config.pixel_size[1])
            if width < 1 or height < 1 or width > 8192 or height > 8192:
                raise ValueError("canvas resolution is outside 1..8192")
            config = replace(config, pixel_size=(width, height))
        except (TypeError, ValueError) as error:
            self.status.object = "**Navigation failed:** {}".format(error)
            return
        operation = str(navigation.get("operation", "navigation"))
        self._submit(config, navigation["id"], operation)

    def _inspect(self, _event=None):
        if self._closed:
            return
        try:
            inspection = self.viewport.inspection
            if inspection.get("schema") != "aleathor.canvas-inspection/v1":
                raise ValueError("unsupported inspection message")
            info = self.viewer.inspect(
                float(inspection["u"]), float(inspection["v"]))
        except (RuntimeError, TypeError, ValueError) as error:
            self.inspection.object = "**Inspection failed:** {}".format(error)
            return
        self.viewport.selection = [
            float(inspection["u"]), float(inspection["v"])]
        self.inspection.object = selection_text(
            info, self.viewer.color_mapper)

    def _browser_timing(self, _event=None):
        timing = self.viewport.timing
        if timing.get("schema") != "aleathor.canvas-timing/v1":
            return
        profiler = self.viewer.performance_profiler
        profiler.record(
            "browser_paint", float(timing.get("paint_ms", 0.0)) / 1000.0,
            request_id=int(timing.get("request_id", 0)),
            operation=str(timing.get("operation", "")))
        interaction = timing.get("interaction_ms")
        if interaction is not None:
            profiler.record(
                "browser_interaction", float(interaction) / 1000.0,
                request_id=int(timing.get("request_id", 0)),
                operation=str(timing.get("operation", "")),
                details={"browser_clock": "performance.now",
                         "frontend": "canvas"})

    def _submit(self, config, navigation_id, operation, submitted_at=None):
        item = (config, int(navigation_id), str(operation),
                perf_counter() if submitted_at is None else submitted_at)
        if self._rendering:
            self._pending = item
            self.status.object = "Rendering… latest view queued."
            return
        self._start_render(*item)

    def _start_render(self, config, navigation_id, operation, submitted_at):
        self._rendering = True
        self._generation += 1
        generation = self._generation
        geometry_revision = self._geometry_revision()
        scheduled_at = perf_counter()
        self.viewer._request_id += 1
        request = replace(
            config.to_render_request(request_id=self.viewer._request_id),
            contour_mode="vector")
        self.busy.value = True
        self.render_button.disabled = True
        self.reset_button.disabled = True
        self.stop_button.disabled = False
        self.status.object = "Rendering…"
        self.viewer.performance_profiler.record(
            "queue_wait", scheduled_at - submitted_at,
            request_id=self.viewer._request_id, operation=operation)

        def worker():
            try:
                payload = ("completed", self.viewer.render_service.render(request))
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except Exception as error:
                payload = ("failed", "{}: {}".format(
                    type(error).__name__, error))
            completed_at = perf_counter()
            self._dispatcher(lambda: self._finish_render(
                generation, geometry_revision, config, navigation_id,
                operation, payload, completed_at))

        Thread(target=worker, name="aleathor-js-slice-render", daemon=True).start()

    def _finish_render(self, generation, geometry_revision, config,
                       navigation_id, operation, payload, completed_at):
        if self._closed or generation != self._generation:
            return
        request_id = int(getattr(payload[1], "request_id", 0))
        self.viewer.performance_profiler.record(
            "document_dispatch", perf_counter() - completed_at,
            request_id=request_id, operation=operation)
        self._rendering = False
        state, value = payload
        cancelled = generation in self._cancel_requested or state == "cancelled"
        self._cancel_requested.discard(generation)
        pending, self._pending = self._pending, None
        if pending is not None and not cancelled:
            self._start_render(*pending)
            return
        self.busy.value = False
        self.render_button.disabled = False
        self.reset_button.disabled = False
        self.stop_button.disabled = True
        if cancelled:
            self.status.object = "Render cancelled."
            return
        if state != "completed":
            self.status.object = "**Render failed:** {}".format(value)
            return
        if geometry_revision != self._geometry_revision():
            self.status.object = "**Render discarded:** geometry changed while rendering."
            return
        self._config = config
        config.apply_to(self.viewer)
        self._publish(value, navigation_id, operation)

    def _geometry_revision(self):
        return int(getattr(self.viewer.model, "geometry_revision", 0))

    def _publish(self, result, navigation_id, operation):
        self._result = result
        width, height = result.stats.resolution
        self.viewport.canvas_width = width + _CANVAS_HORIZONTAL_MARGIN
        self.viewport.canvas_height = height + _CANVAS_VERTICAL_MARGIN
        with self.viewer.performance_profiler.measure(
                "python_frontend_prepare", request_id=result.request_id,
                operation=operation,
                details={"frontend": "canvas",
                         "image_bytes": int(result.image_rgba.nbytes)}):
            self.viewport.frame = _frame_message(
                result, navigation_id=navigation_id, operation=operation,
                geometry_revision=self._geometry_revision(),
                plane=self._config.plane)
        self.legend.object = color_legend_view(result)["html"]
        self.status.object = status_text(result)

    def set_external_result(self, result):
        """Publish a result created through the programmatic facade."""
        if self._closed:
            return
        self._config = ViewConfig.from_viewer(self.viewer)
        if tuple(result.extent) != self._config.bounds:
            self._config = _navigation_config(self._config, result.extent)
        if self._config.plane.axis is not None:
            self.axis.value = self._config.plane.axis
            self.position.value = float(self._config.plane.value)
        self.render_width.value = int(self._config.pixel_size[0])
        self.render_height.value = int(self._config.pixel_size[1])
        self.color_by.value = self._config.color_by
        self.show_contours.value = self._config.show_contours
        self._publish(result, self.viewport.navigation["id"], "external")

    def clear_selection_markers(self):
        if not self._closed:
            self.viewport.selection = []

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._generation += 1
        self._pending = None
        if self._rendering:
            try:
                self.viewer.model._sys.request_interrupt()
            except (AttributeError, RuntimeError):
                pass
        for watcher in self._watchers:
            self.viewport.param.unwatch(watcher)
        self._watchers.clear()
        self.context.close()
