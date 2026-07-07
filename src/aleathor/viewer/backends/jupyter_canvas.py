# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Simple ipywidgets image backend for the v1 viewer."""

from __future__ import annotations

from io import BytesIO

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
        self.image.value = _png_bytes(result.image_rgba)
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
        universe_depth = widgets.IntText(
            description="Depth", value=viewer.state.universe_depth)
        error_mode = widgets.Dropdown(
            description="Errors",
            value=viewer.state.error_mode,
            options=["none", "fast", "full"],
        )
        max_pixels = widgets.IntText(
            description="Max px", value=viewer.state.max_pixels)
        u_min, u_max, v_min, v_max = viewer.state.normalized_bounds()
        bound_style = {"description_width": "42px"}
        xmin = widgets.FloatText(description="U min", value=u_min, layout=widgets.Layout(width="140px"), style=bound_style)
        xmax = widgets.FloatText(description="U max", value=u_max, layout=widgets.Layout(width="140px"), style=bound_style)
        ymin = widgets.FloatText(description="V min", value=v_min, layout=widgets.Layout(width="140px"), style=bound_style)
        ymax = widgets.FloatText(description="V max", value=v_max, layout=widgets.Layout(width="140px"), style=bound_style)
        refresh = widgets.Button(description="Refresh", button_style="primary")
        zoom_in = widgets.Button(description="Zoom in")
        zoom_out = widgets.Button(description="Zoom out")
        pan_left = widgets.Button(description="<")
        pan_right = widgets.Button(description=">")
        pan_up = widgets.Button(description="^")
        pan_down = widgets.Button(description="v")
        inspect_u = widgets.FloatText(description="U", value=0.0, layout=widgets.Layout(width="130px"))
        inspect_v = widgets.FloatText(description="V", value=0.0, layout=widgets.Layout(width="130px"))
        inspect = widgets.Button(description="Inspect")

        def _sync_bounds_from_state():
            u0, u1, v0, v1 = viewer.state.normalized_bounds()
            xmin.value, xmax.value, ymin.value, ymax.value = u0, u1, v0, v1

        def _apply(_event=None, *, update_bounds=True):
            if self._viewer is None:
                return
            self.set_busy(True)
            viewer.state.color_by = color_by.value
            viewer.state.universe_depth = int(universe_depth.value)
            viewer.state.error_mode = error_mode.value
            viewer.state.max_pixels = int(max_pixels.value)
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
            viewer.state.universe_depth = int(universe_depth.value)
            viewer.state.error_mode = error_mode.value
            viewer.state.max_pixels = int(max_pixels.value)
            viewer.state.axis = axis.value
            viewer.state.value = float(value.value)
            viewer.state.bounds = (xmin.value, xmax.value, ymin.value, ymax.value)
            viewer._plane = SlicePlane.from_axis(axis.value, float(value.value))
            viewer.zoom(factor)
            _sync_bounds_from_state()

        def _pan(fu, fv):
            viewer.state.color_by = color_by.value
            viewer.state.universe_depth = int(universe_depth.value)
            viewer.state.error_mode = error_mode.value
            viewer.state.max_pixels = int(max_pixels.value)
            viewer.state.axis = axis.value
            viewer.state.value = float(value.value)
            viewer.state.bounds = (xmin.value, xmax.value, ymin.value, ymax.value)
            viewer._plane = SlicePlane.from_axis(axis.value, float(value.value))
            u0, u1, v0, v1 = viewer.state.normalized_bounds()
            viewer.pan((u1 - u0) * fu, (v1 - v0) * fv)
            _sync_bounds_from_state()

        def _inspect(_event=None):
            info = viewer.inspect(inspect_u.value, inspect_v.value)
            cell = info["cell"]
            if cell is None:
                self.status.value = f"{_point_text(info['point'])}: void"
                return
            path = " -> ".join(str(entry["id"]) for entry in info["path"])
            self.status.value = (
                f"{_point_text(info['point'])}: "
                f"cell {cell['id']}, material {cell['material']}, "
                f"density {cell['density']:g}; path {path}"
            )

        refresh.on_click(_apply)
        zoom_in.on_click(lambda _event: _zoom(0.5))
        zoom_out.on_click(lambda _event: _zoom(2.0))
        pan_left.on_click(lambda _event: _pan(-0.25, 0.0))
        pan_right.on_click(lambda _event: _pan(0.25, 0.0))
        pan_up.on_click(lambda _event: _pan(0.0, 0.25))
        pan_down.on_click(lambda _event: _pan(0.0, -0.25))
        inspect.on_click(_inspect)

        return widgets.VBox([
            widgets.HBox([axis, value, color_by, universe_depth, error_mode, max_pixels, refresh]),
            widgets.HBox([xmin, xmax, ymin, ymax]),
            widgets.HBox([zoom_in, zoom_out, pan_left, pan_right, pan_up, pan_down]),
            widgets.HBox([inspect_u, inspect_v, inspect]),
        ])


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


def _point_text(point) -> str:
    x, y, z = point
    return f"({x:.6g}, {y:.6g}, {z:.6g})"
