# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""High-level viewer objects."""

from __future__ import annotations

from typing import Optional, Tuple

from .inspection import InspectionService
from .plane import SlicePlane
from .render import RenderRequest, SliceRenderService
from .selection import SelectionSet, SelectedPoint
from .state import ViewerState


class SliceViewer:
    """Interactive 2D slice viewer facade."""

    def __init__(
        self,
        model,
        backend: str = "canvas",
        axis: str = "z",
        value: float = 0.0,
        bounds="auto",
        pixel_size: Tuple[int, int] = (1000, 1000),
        max_pixels: int = 1_000_000,
        color_by: str = "material",
        line_by: Optional[str] = None,
        universe_depth: int = -1,
        error_mode: str = "none",
        label_by: str = "none",
        label_min_pixels: int = 100,
    ):
        self.model = model
        self.backend_name = backend
        self.state = ViewerState(
            axis=axis,
            value=value,
            bounds=bounds,
            pixel_size=pixel_size,
            max_pixels=max_pixels,
            color_by=color_by,
            line_by=line_by,
            universe_depth=universe_depth,
            error_mode=error_mode,
            label_by=label_by,
            label_min_pixels=label_min_pixels,
        )
        self.render_service = SliceRenderService(model)
        self.inspection_service = InspectionService(model)
        self._request_id = 0
        self._plane = SlicePlane.from_axis(axis, value)
        self._backends = []
        self.selections = SelectionSet()
        self.collect_mode = False

    @property
    def plane(self) -> SlicePlane:
        return self._plane

    def show(self):
        backend = self._make_backend()
        displayable = backend.show(self)
        if getattr(backend, "single_document", False):
            for item in self._backends:
                if getattr(item, "single_document", False):
                    close = getattr(item, "close", None)
                    if close is not None:
                        close()
            self._backends = [
                item for item in self._backends
                if not getattr(item, "single_document", False)
            ]
        self._backends.append(backend)
        return displayable

    def close(self) -> None:
        for backend in self._backends:
            close = getattr(backend, "close", None)
            if close is not None:
                close()
        self._backends.clear()

    def build_render_request(self, pixel_size: Optional[Tuple[int, int]] = None):
        """Capture the current viewer state in an immutable render request."""
        self._request_id += 1
        return RenderRequest(
            plane=self._plane,
            bounds=self.state.normalized_bounds(),
            pixel_size=(pixel_size or self.state.normalized_pixel_size()),
            color_by=self.state.color_by,
            line_by=self.state.line_by,
            universe_depth=self.state.universe_depth,
            error_mode=self.state.error_mode,
            max_pixels=self.state.normalized_max_pixels(),
            show_contours=self.state.show_contours,
            label_by=self.state.label_by,
            label_min_pixels=self.state.label_min_pixels,
            request_id=self._request_id,
        )

    def render(self):
        return self.render_service.render(self.build_render_request())

    def refresh(self):
        result = self.render()
        for backend in list(self._backends):
            backend.update_image(result)
        return result

    def set_plane(self, axis: str = "z", value: float = 0.0):
        self.state.axis = axis
        self.state.value = float(value)
        self._plane = SlicePlane.from_axis(axis, value)
        return self.refresh()

    def set_arbitrary_plane(self, origin, normal, up=None):
        self._plane = SlicePlane.from_arbitrary(origin, normal, up)
        return self.refresh()

    def set_bounds(self, bounds):
        self.state.bounds = bounds
        return self.refresh()

    def set_viewport(self, bounds, pixel_size: Optional[Tuple[int, int]] = None):
        """Set visible slice bounds and optionally the render pixel size."""
        self.state.bounds = bounds
        if pixel_size is not None:
            self.state.pixel_size = pixel_size
        return self.refresh()

    def set_pixel_size(self, pixel_size: Tuple[int, int]):
        self.state.pixel_size = pixel_size
        return self.refresh()

    def set_max_pixels(self, max_pixels: int):
        self.state.max_pixels = int(max_pixels)
        return self.refresh()

    def pan(self, du: float, dv: float):
        """Pan the current viewport by a slice-coordinate offset."""
        u_min, u_max, v_min, v_max = self.state.normalized_bounds()
        return self.set_bounds((
            u_min + float(du),
            u_max + float(du),
            v_min + float(dv),
            v_max + float(dv),
        ))

    def zoom(self, factor: float, center: Optional[Tuple[float, float]] = None):
        """Zoom the current viewport around a slice-coordinate center.

        ``factor < 1`` zooms in, ``factor > 1`` zooms out.
        """
        factor = float(factor)
        if factor <= 0:
            raise ValueError("zoom factor must be positive")
        u_min, u_max, v_min, v_max = self.state.normalized_bounds()
        if center is None:
            cu = 0.5 * (u_min + u_max)
            cv = 0.5 * (v_min + v_max)
        else:
            cu, cv = center
        half_u = 0.5 * (u_max - u_min) * factor
        half_v = 0.5 * (v_max - v_min) * factor
        return self.set_bounds((cu - half_u, cu + half_u, cv - half_v, cv + half_v))

    def set_color_by(self, color_by: str):
        self.state.color_by = color_by
        return self.refresh()

    def set_line_by(self, line_by: Optional[str]):
        self.state.line_by = line_by
        return self.refresh()

    def set_universe_depth(self, universe_depth: int):
        self.state.universe_depth = int(universe_depth)
        return self.refresh()

    def set_error_mode(self, error_mode: str):
        if error_mode not in ("none", "fast", "full"):
            raise ValueError("error_mode must be 'none', 'fast', or 'full'")
        self.state.error_mode = error_mode
        return self.refresh()

    def inspect(self, u: float, v: float):
        info = self.inspection_service.inspect(self._plane, u, v)
        self.state.selection = info
        self.state.selected_point = info["point"]
        cell = info.get("cell")
        self.state.selected_cell_id = cell["id"] if cell is not None else None
        selected = SelectedPoint(
            point=tuple(info["point"]),
            uv=(float(u), float(v)),
            cell_id=cell["id"] if cell else None,
            material=cell["material"] if cell else None,
            density=cell["density"] if cell else None,
            info=info,
        )
        if self.collect_mode:
            self.selections.add(selected)
        return info

    def collect(self, on: bool = True):
        self.collect_mode = bool(on)

    def save_selection(self, name: str):
        return self.selections.save(name)

    def clear_selection(self):
        self.selections.clear()
        for backend in list(self._backends):
            clear = getattr(backend, "clear_selection_markers", None)
            if clear is not None:
                clear()

    @property
    def selection(self):
        """Current viewer selection, or ``None``."""
        return self.state.selection

    @property
    def selected_cell(self):
        """Cell ID from the most recent inspection, or ``None``."""
        return self.state.selected_cell_id

    @property
    def selected_point(self):
        """World point from the most recent inspection, or ``None``."""
        return self.state.selected_point

    def select_cell(self, cell_id: Optional[int]):
        self.state.selected_cell_id = cell_id

    def export_grid(self, grid_ref: Optional[str] = None):
        if grid_ref is None:
            result = self.render()
            grid_ref = result.grid_ref
        return self.render_service.cache.get(grid_ref)

    def export_png(self, filename: str) -> None:
        """Render the current view and save it as a PNG image."""
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "PNG export requires pillow. Install with: "
                "pip install 'aleathor[jupyter-canvas]'"
            ) from exc
        result = self.render()
        Image.fromarray(result.image_rgba, mode="RGBA").save(filename)

    def _make_backend(self):
        name = str(self.backend_name).lower().replace("-", "_")
        if name in ("canvas", "jupyter", "jupyter_canvas"):
            from .backends.jupyter_canvas import JupyterCanvasBackend
            return JupyterCanvasBackend()
        if name in ("panel", "bokeh", "panel_bokeh"):
            from .backends.panel_bokeh import PanelBokehBackend
            return PanelBokehBackend()
        if name in ("panel_v2", "panel_bokeh_v2", "bokeh_v2"):
            from .backends.panel_bokeh_v2 import PanelBokehV2Backend
            return PanelBokehV2Backend()
        if name in ("panel_v3", "panel_bokeh_v3", "bokeh_v3"):
            from .backends.panel_bokeh_v3 import PanelBokehV3Backend
            return PanelBokehV3Backend()
        raise ValueError("backend must be 'canvas', 'panel', 'panel_v2', or 'panel_v3'")


def viewer(model, **kwargs) -> SliceViewer:
    """Create a 2D slice viewer for a model."""
    return SliceViewer(model, **kwargs)
