# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""High-level viewer objects."""

from __future__ import annotations

from typing import Optional, Tuple

from .config import ViewConfig
from ..colors import model_color_mapper
from .inspection import InspectionService
from .plane import SlicePlane
from .profiling import ViewerPerformanceProfiler
from .render import SliceRenderService
from .selection import SelectionSet, SelectedPoint
from .state import ViewerState
from .viewport import Viewport2D


class SliceViewer:
    """Interactive 2D slice viewer facade."""

    def __init__(
        self,
        model,
        axis: str = "z",
        value: float = 0.0,
        bounds="auto",
        center: Optional[Tuple[float, float, float]] = None,
        extent: Optional[Tuple[float, float]] = None,
        pixel_size: Tuple[int, int] = (1000, 1000),
        color_by: str = "material",
        line_by: Optional[str] = "cell",
        universe_depth: int = -1,
        render_method: str = "grid",
        ray_rows: int = 200,
        ray_max_segments: int = 0,
        ray_validation: str = "none",
        label_by: str = "none",
        label_min_pixels: int = 100,
        show_surface_labels: bool = False,
        surface_label_method: str = "sparse",
        label_font_size: int = 10,
    ):
        self.model = model
        plane = SlicePlane.from_axis(axis, value)
        if bounds != "auto" and (center is not None or extent is not None):
            raise ValueError("bounds cannot be combined with center or extent")
        if center is not None:
            center = tuple(float(component) for component in center)
            if len(center) != 3:
                raise ValueError("center must contain three values")
            # For coordinate planes the world-space center is authoritative
            # for the slice position.
            value = center[{"x": 0, "y": 1, "z": 2}[str(axis).lower()]]
            plane = SlicePlane.from_axis(axis, value)
        if center is not None or extent is not None:
            viewport = Viewport2D(
                center=center or plane.to_world(0.0, 0.0),
                extent=extent or (20.0, 20.0),
            )
            concrete_bounds = viewport.bounds_for(plane)
        else:
            concrete_bounds = (-10.0, 10.0, -10.0, 10.0) if bounds == "auto" else bounds
            viewport = Viewport2D.from_bounds(plane, concrete_bounds)
        self.state = ViewerState(
            axis=axis,
            value=value,
            bounds=tuple(concrete_bounds),
            viewport=viewport,
            pixel_size=pixel_size,
            color_by=color_by,
            line_by=line_by,
            universe_depth=universe_depth,
            render_method=render_method,
            ray_rows=ray_rows,
            ray_max_segments=ray_max_segments,
            ray_validation=ray_validation,
            label_by=label_by,
            label_min_pixels=label_min_pixels,
            show_surface_labels=show_surface_labels,
            surface_label_method=surface_label_method,
            label_font_size=label_font_size,
        )
        self.color_mapper = model_color_mapper(model)
        self.performance_profiler = ViewerPerformanceProfiler()
        self.render_service = SliceRenderService(
            model, color_mapper=self.color_mapper,
            profiler=self.performance_profiler)
        self.inspection_service = InspectionService(model)
        self._request_id = 0
        self._plane = plane
        self._component = None
        self.selections = SelectionSet()
        self.collect_mode = False

    @property
    def plane(self) -> SlicePlane:
        return self._plane

    def show(self):
        """Create and return this viewer's Panel/Bokeh component."""
        from .panel import PanelSliceViewer

        # A notebook may evaluate the same display expression more than once.
        # Rebuilding here used to close the already-displayed widget and repeat
        # the complete initial slice render, which is especially surprising for
        # large hierarchical models.  ``close()`` remains the explicit way to
        # discard the live component and request a fresh one.
        if self._component is None:
            self._component = PanelSliceViewer.from_viewer(self)
        return self._component

    def close(self) -> None:
        if self._component is not None:
            self._component.close()
            self._component = None

    def enable_performance_profiling(
            self, *, max_events: int = 2048, clear: bool = True) -> None:
        """Record bounded render, publication, and browser-paint timings."""
        self.performance_profiler.enable(
            max_events=max_events, clear=clear)

    def disable_performance_profiling(self) -> None:
        """Stop recording while retaining the current timing report."""
        self.performance_profiler.disable()

    def performance_profile(self, *, clear: bool = False):
        """Return a JSON-safe timing report for this viewer."""
        return self.performance_profiler.report(clear=clear)

    def build_render_request(self, pixel_size: Optional[Tuple[int, int]] = None):
        """Capture the current viewer state in an immutable render request."""
        self._request_id += 1
        return ViewConfig.from_viewer(self).to_render_request(
            request_id=self._request_id, pixel_size=pixel_size)

    def render(self):
        return self.render_service.render(self.build_render_request())

    def refresh(self):
        result = self.render()
        if self._component is not None:
            self._component.set_external_result(result)
        return result

    def set_plane(self, axis: str = "z", value: float = 0.0):
        viewport = self.state.normalized_viewport(self._plane)
        self.state.axis = axis
        self.state.value = float(value)
        self._plane = SlicePlane.from_axis(axis, value)
        center = list(viewport.center)
        center[{"x": 0, "y": 1, "z": 2}[self._plane.axis]] = float(value)
        self.state.set_viewport(
            Viewport2D(tuple(center), viewport.extent), self._plane)
        return self.refresh()

    def set_arbitrary_plane(self, origin, normal, up=None, *, center=None, extent=None):
        current = self.state.normalized_viewport(self._plane)
        self._plane = SlicePlane.from_arbitrary(origin, normal, up)
        if center is None and extent is None:
            viewport = current.projected_to(self._plane)
        else:
            viewport = Viewport2D(
                center=center or current.projected_to(self._plane).center,
                extent=extent or current.extent)
        self.state.set_viewport(viewport, self._plane)
        return self.refresh()

    def set_bounds(self, bounds):
        if bounds == "auto":
            bounds = (-10.0, 10.0, -10.0, 10.0)
        self.state.set_viewport(Viewport2D.from_bounds(self._plane, bounds), self._plane)
        return self.refresh()

    def set_viewport(self, center, extent=None, pixel_size: Optional[Tuple[int, int]] = None):
        """Set the world center and U/V extent, accepting legacy bounds."""
        values = tuple(center)
        if len(values) == 4:
            # The former signature was set_viewport(bounds, pixel_size=None),
            # so a second positional pair remains a pixel-size override.
            if extent is not None:
                if pixel_size is not None:
                    raise ValueError("pixel_size was supplied twice")
                pixel_size = extent
            viewport = Viewport2D.from_bounds(self._plane, values)
        else:
            if extent is None:
                raise ValueError("extent is required with a three-value center")
            viewport = Viewport2D(values, extent)
            if self._plane.axis is not None:
                index = {"x": 0, "y": 1, "z": 2}[self._plane.axis]
                self.state.value = viewport.center[index]
                self._plane = SlicePlane.from_axis(self._plane.axis, self.state.value)
        self.state.set_viewport(viewport, self._plane)
        if pixel_size is not None:
            self.state.pixel_size = pixel_size
        return self.refresh()

    def set_pixel_size(self, pixel_size: Tuple[int, int]):
        self.state.pixel_size = pixel_size
        return self.refresh()

    def pan(self, du: float, dv: float):
        """Pan the current viewport by a slice-coordinate offset."""
        viewport = self.state.normalized_viewport(self._plane).panned(
            self._plane, du, dv)
        self.state.set_viewport(viewport, self._plane)
        return self.refresh()

    def zoom(self, factor: float, center: Optional[Tuple[float, float]] = None):
        """Zoom the current viewport around a slice-coordinate center.

        ``factor < 1`` zooms in, ``factor > 1`` zooms out.
        """
        factor = float(factor)
        if factor <= 0:
            raise ValueError("zoom factor must be positive")
        viewport = self.state.normalized_viewport(self._plane)
        if center is None:
            next_viewport = viewport.zoomed(factor)
        else:
            cu, cv = center
            current_u, current_v = viewport.center_uv(self._plane)
            next_center = self._plane.to_world(
                float(cu) + (current_u - float(cu)) * factor,
                float(cv) + (current_v - float(cv)) * factor)
            next_viewport = Viewport2D(
                next_center,
                (viewport.extent[0] * factor, viewport.extent[1] * factor))
        self.state.set_viewport(next_viewport, self._plane)
        return self.refresh()

    def set_color_by(self, color_by: str):
        self.state.color_by = color_by
        return self.refresh()

    def set_line_by(self, line_by: Optional[str]):
        self.state.line_by = "cell" if line_by is None else line_by
        return self.refresh()

    def set_universe_depth(self, universe_depth: int):
        self.state.universe_depth = int(universe_depth)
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
        if self._component is not None:
            self._component.clear_selection_markers()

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
        from matplotlib.image import imsave

        result = self.render()
        imsave(filename, result.image_rgba)

def viewer(model, **kwargs) -> SliceViewer:
    """Create a 2D slice viewer for a model."""
    return SliceViewer(model, **kwargs)
