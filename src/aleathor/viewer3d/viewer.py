# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Public facade for the lightweight 3D Panel viewer."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite, pi, sqrt, tan
from typing import Optional, Tuple

from aleathor.colors import model_color_mapper
from aleathor.viewer.inspection import InspectionService

from .state import (
    DEFAULT_MIN_DENSITY, ClipPlane, Vector3, Viewer3DState, _clip_planes, _vector,
)


_UNSET = object()


class Viewer3D:
    """Render and display a model using libalea's exact 3D ray renderer.

    The minimum density defaults to 0.00129 (air density in g/cm³).
    Bounds use each cell's configured density unit. Pass ``density_min=0``
    to include lower densities, or ``None`` to disable the lower bound.
    """

    def __init__(
        self,
        model,
        width: int = 640,
        height: int = 480,
        eye: Optional[Vector3] = None,
        target: Optional[Vector3] = None,
        up: Vector3 = (0.0, 0.0, 1.0),
        fov: float = 45.0,
        background: Vector3 = (0.95, 0.95, 0.95),
        shadows: bool = False,
        edges: bool = False,
        aa_samples: int = 1,
        clip_planes: Tuple[ClipPlane, ...] = (),
        clip_mode: str = "and",
        material_filter_mode: str = "all",
        material_ids: Tuple[int, ...] = (),
        cell_filter_mode: str = "all",
        cell_ids: Tuple[int, ...] = (),
        density_min: Optional[float] = DEFAULT_MIN_DENSITY,
        density_max: Optional[float] = None,
    ):
        self.model = model
        self.color_mapper = model_color_mapper(model)
        self.inspection_service = InspectionService(model)
        self.state = Viewer3DState(
            width=width,
            height=height,
            eye=eye,
            target=target,
            up=up,
            fov=fov,
            background=background,
            shadows=shadows,
            edges=edges,
            aa_samples=aa_samples,
            clip_planes=_clip_planes(clip_planes),
            clip_mode=clip_mode,
            material_filter_mode=material_filter_mode,
            material_ids=tuple(material_ids),
            cell_filter_mode=cell_filter_mode,
            cell_ids=tuple(cell_ids),
            density_min=density_min,
            density_max=density_max,
        )
        self._component = None
        self.last_result = None
        self._last_state = None

    def render(self):
        """Synchronously render the current camera and appearance state."""
        result = self.model.render_3d(**self.state.render_kwargs())
        self.last_result = result
        self._last_state = deepcopy(self.state)
        return result

    def inspect_pixel(self, x: int, y: int) -> dict:
        """Describe the rendered hit at image pixel ``(x, y)``.

        The returned world point is reconstructed from the native depth buffer
        with the same pixel-center perspective ray used by ``render_3d``.
        """
        if self.last_result is None:
            raise RuntimeError("render the viewer before inspecting a pixel")
        rgb = self.last_result["rgb"]
        height, width = rgb.shape[:2]
        x, y = int(x), int(y)
        if not 0 <= x < width or not 0 <= y < height:
            raise ValueError(
                f"pixel ({x}, {y}) is outside the {width}x{height} image")

        def sample(name, default):
            values = self.last_result.get(name)
            return default if values is None else values[y, x]

        cell_id = int(sample("cell_ids", -1))
        material_id = int(sample("material_ids", 0))
        depth = float(sample("depth", float("inf")))
        normal_value = sample("normals", None)
        normal = (None if normal_value is None else
                  tuple(float(component) for component in normal_value))
        point = None
        direction = None
        if cell_id >= 0 and isfinite(depth) and depth < 1e29:
            frame_state = self._last_state
            if (frame_state is None or frame_state.eye is None or
                    frame_state.target is None):
                raise RuntimeError(
                    "pixel inspection requires an explicit or fitted camera")
            direction = self._pixel_direction(
                x, y, width, height, state=frame_state)
            point = tuple(
                float(origin) + depth * component
                for origin, component in zip(frame_state.eye, direction))
        hit = {
            "pixel": (x, y),
            "rgb": tuple(int(component) for component in rgb[y, x]),
            "cell_id": cell_id,
            "material_id": material_id,
            "depth": depth,
            "point": point,
            "normal": normal,
        }
        ownership = self._inspect_path(point, direction, depth)
        if (ownership.get("cell") is not None and
                ownership["cell"]["id"] != cell_id):
            ownership = {
                "cell": None, "path": [], "overlaps": [],
                "lattices": [], "ownership_ambiguous": True,
            }
        hit.update(ownership)
        return hit

    def _inspect_path(self, point, direction, depth) -> dict:
        """Resolve the complete ownership hierarchy just inside a 3D hit."""
        empty = {"cell": None, "path": [], "overlaps": [], "lattices": []}
        if point is None or direction is None:
            return empty
        # Depth identifies the entry surface. Probe a tiny distance along the
        # camera ray so an exact boundary point resolves to the rendered side.
        epsilon = max(1e-8, abs(float(depth)) * 1e-9)
        witness = tuple(coordinate + epsilon * component
                        for coordinate, component in zip(point, direction))
        try:
            info = self.inspection_service.inspect_point(witness)
        except (AttributeError, KeyError, RuntimeError, ValueError):
            return empty
        # Keep the exact surface hit as the reported point; the offset is only
        # an ownership witness used to avoid boundary ambiguity.
        info.pop("point", None)
        return info

    def _pixel_direction(self, x: int, y: int,
                         width: int, height: int, *, state=None) -> Vector3:
        """Return the native renderer's perspective ray direction."""
        state = self.state if state is None else state
        eye = _vector(state.eye, "eye")
        target = _vector(state.target, "target")
        up = _vector(state.up, "up")

        def normalized(vector):
            length = sqrt(sum(component * component for component in vector))
            return tuple(component / length for component in vector)

        def cross(left, right):
            return (
                left[1] * right[2] - left[2] * right[1],
                left[2] * right[0] - left[0] * right[2],
                left[0] * right[1] - left[1] * right[0],
            )

        forward = normalized(tuple(t - e for e, t in zip(eye, target)))
        right = cross(forward, up)
        if sqrt(sum(component * component for component in right)) < 1e-10:
            fallback_up = ((1.0, 0.0, 0.0)
                           if abs(forward[1]) > 0.9 else (0.0, 1.0, 0.0))
            right = cross(forward, fallback_up)
        right = normalized(right)
        true_up = normalized(cross(right, forward))
        half_height = tan(float(state.fov) * pi / 360.0)
        half_width = half_height * width / height
        u = (2.0 * (x + 0.5) / width - 1.0) * half_width
        v = (1.0 - 2.0 * (y + 0.5) / height) * half_height
        return normalized(tuple(
            forward[index] + u * right[index] + v * true_up[index]
            for index in range(3)))

    def show(self):
        """Return a notebook-composable Panel component (no Bokeh plot)."""
        from .panel import Panel3DViewer

        if self._component is None:
            self._component = Panel3DViewer.from_viewer(self)
        return self._component

    def refresh(self):
        """Render now and update the displayed component, if any."""
        result = self.render()
        if self._component is not None:
            self._component.set_result(result)
        return result

    def set_camera(self, *, eye=None, target=None, up=None):
        """Set any supplied camera vectors and render the new view."""
        if eye is not None:
            self.state.eye = _vector(eye, "eye")
        if target is not None:
            self.state.target = _vector(target, "target")
        if up is not None:
            self.state.up = _vector(up, "up")
        return self.refresh()

    def set_clip_planes(self, clip_planes: Tuple[ClipPlane, ...]):
        """Replace the presentation-only clipping planes and render."""
        self.state.clip_planes = _clip_planes(clip_planes)
        return self.refresh()

    def set_filters(self, *, material_mode=None, material_ids=None,
                    cell_mode=None, cell_ids=None,
                    density_min=_UNSET, density_max=_UNSET):
        """Set supplied ID or inclusive density-magnitude filters and render."""
        if material_mode is not None:
            self.state.material_filter_mode = material_mode
        if material_ids is not None:
            self.state.material_ids = tuple(material_ids)
        if cell_mode is not None:
            self.state.cell_filter_mode = cell_mode
        if cell_ids is not None:
            self.state.cell_ids = tuple(cell_ids)
        if density_min is not _UNSET:
            self.state.density_min = density_min
        if density_max is not _UNSET:
            self.state.density_max = density_max
        return self.refresh()

    def clear_filters(self):
        """Disable cell, material, and density filters and render."""
        self.state.material_filter_mode = "all"
        self.state.cell_filter_mode = "all"
        self.state.density_min = None
        self.state.density_max = None
        return self.refresh()

    def clear_clip_planes(self):
        """Disable all clipping planes and render the complete model."""
        return self.set_clip_planes(())

    def fit(self, *, render: bool = True):
        """Fit a perspective camera to the model's bounding sphere."""
        x, y, z, radius = self.model.analysis.bounding_sphere()
        radius = max(float(radius), 1.0)
        direction = (1.0, -1.0, 0.75)
        length = sqrt(sum(component * component for component in direction))
        distance = 2.8 * radius
        self.state.target = (float(x), float(y), float(z))
        self.state.eye = tuple(
            center + distance * component / length
            for center, component in zip(self.state.target, direction))
        self.state.up = (0.0, 0.0, 1.0)
        if render:
            return self.refresh()
        return self.state.eye, self.state.target

    def export_png(self, filename) -> None:
        """Save the current render as a PNG image."""
        from matplotlib.image import imsave

        result = self.render()
        imsave(filename, result["rgb"])

    def close(self) -> None:
        """Dispose the Panel component; safe to call repeatedly."""
        if self._component is not None:
            self._component.close()
            self._component = None


def viewer3d(
    model,
    width: int = 640,
    height: int = 480,
    eye: Optional[Vector3] = None,
    target: Optional[Vector3] = None,
    up: Vector3 = (0.0, 0.0, 1.0),
    fov: float = 45.0,
    background: Vector3 = (0.95, 0.95, 0.95),
    shadows: bool = False,
    edges: bool = False,
    aa_samples: int = 1,
    clip_planes: Tuple[ClipPlane, ...] = (),
    clip_mode: str = "and",
    material_filter_mode: str = "all",
    material_ids: Tuple[int, ...] = (),
    cell_filter_mode: str = "all",
    cell_ids: Tuple[int, ...] = (),
    density_min: Optional[float] = DEFAULT_MIN_DENSITY,
    density_max: Optional[float] = None,
) -> Viewer3D:
    """Create a lightweight Panel-ready 3D viewer for ``model``.

    ``density_min`` defaults to 0.00129 (air density in g/cm³); pass zero
    to include lower densities or ``None`` to disable the lower bound.
    Density bounds use each cell's configured unit.
    """
    return Viewer3D(
        model=model,
        width=width,
        height=height,
        eye=eye,
        target=target,
        up=up,
        fov=fov,
        background=background,
        shadows=shadows,
        edges=edges,
        aa_samples=aa_samples,
        clip_planes=clip_planes,
        clip_mode=clip_mode,
        material_filter_mode=material_filter_mode,
        material_ids=material_ids,
        cell_filter_mode=cell_filter_mode,
        cell_ids=cell_ids,
        density_min=density_min,
        density_max=density_max,
    )
