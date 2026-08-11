# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Own one editable Panel viewer session and its transactional commands.

``SliceSession`` separates draft Param values shown in controls from the last
committed ``ViewConfig`` and render result.  ``apply()`` is the commit point:
it applies a complete configuration, renders once, and restores the previous
committed state if rendering fails.  Add user-facing commands and state
transitions here, not in widgets or Bokeh callbacks.  This object owns only its
own Param watchers; its containing component owns and closes the session.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Tuple

import param

from ..config import FilterConfig, ViewConfig
from ..plane import SlicePlane
from .config_io import load_view_config, save_view_config
from .export import (export_png, export_selection_csv, filename_with_suffix,
                     png_resolution)
from .filtering import apply_filter
from .geometry import (Bounds, axis_rotation_angle_from_points,
                       axis_rotation_plane, constrain_aspect)
from .presentation import catalog_detail, selection_text, status_text


class SliceSession(param.Parameterized):
    """Editable draft, committed configuration, and runtime state for one slice viewer."""

    plane_mode = param.Selector(
        default="Coordinate plane",
        objects=["Coordinate plane", "Rotate about axis", "Plane from 2 points", "Plane from 3 points", "MCNP basis", "Custom plane"],
    )
    axis = param.Selector(default="z", objects=["x", "y", "z"])
    origin_x = param.Number(default=0.0)
    origin_y = param.Number(default=0.0)
    origin_z = param.Number(default=0.0)
    rotation_axis = param.Selector(default="z", objects=["x", "y", "z"])
    rotation_angle = param.Number(default=0.0)
    normal_x = param.Number(default=0.0)
    normal_y = param.Number(default=0.0)
    normal_z = param.Number(default=1.0)
    up_x = param.Number(default=0.0)
    up_y = param.Number(default=1.0)
    up_z = param.Number(default=0.0)
    mcnp_u_x = param.Number(default=1.0)
    mcnp_u_y = param.Number(default=0.0)
    mcnp_u_z = param.Number(default=0.0)
    mcnp_v_x = param.Number(default=0.0)
    mcnp_v_y = param.Number(default=1.0)
    mcnp_v_z = param.Number(default=0.0)
    point1_x = param.Number(default=0.0)
    point1_y = param.Number(default=0.0)
    point1_z = param.Number(default=0.0)
    point2_x = param.Number(default=1.0)
    point2_y = param.Number(default=0.0)
    point2_z = param.Number(default=0.0)
    point3_x = param.Number(default=0.0)
    point3_y = param.Number(default=1.0)
    point3_z = param.Number(default=0.0)
    u_min = param.Number(default=-10.0)
    u_max = param.Number(default=10.0)
    v_min = param.Number(default=-10.0)
    v_max = param.Number(default=10.0)
    viewport_mode = param.Selector(default="Bounds", objects=["Bounds", "Extents around center"])
    u_span = param.Number(default=20.0, bounds=(0, None))
    v_span = param.Number(default=20.0, bounds=(0, None))
    color_by = param.Selector(default="material", objects=["cell", "material", "density", "universe", "importance"])
    line_by = param.Selector(default="cell", objects=["cell", "material", "universe", "fill"])
    universe_depth = param.Integer(default=-1)
    render_method = param.Selector(default="Grid", objects=["Grid", "Ray trace"])
    # Grid sampling is intentionally square in the Panel display.  The
    # canonical ViewConfig still retains two dimensions for API compatibility.
    grid_resolution = param.Integer(default=1000, bounds=(1, None))
    grid_width = param.Integer(default=1000, bounds=(1, None))
    grid_height = param.Integer(default=1000, bounds=(1, None))
    ray_rows = param.Integer(default=200, bounds=(1, None))
    ray_max_segments = param.Integer(default=0, bounds=(0, None))
    ray_validation = param.Selector(default="None", objects=["None", "Fast bidirectional (experimental)"])
    label_by = param.Selector(default="none", objects=["none", "cell", "material"])
    label_min_pixels = param.Integer(default=100, bounds=(0, None))
    show_surface_labels = param.Boolean(default=False)
    label_font_size = param.Integer(default=10, bounds=(1, 72))
    collect_points = param.Boolean(default=False)
    slice_step = param.Number(default=1.0, bounds=(0, None))
    export_filename = param.String(default="slice.png")
    export_size_mode = param.Selector(default="Maximum dimension", objects=["Maximum dimension", "Exact size"])
    export_max_dimension = param.Integer(default=3000, bounds=(1, None))
    export_width = param.Integer(default=3000, bounds=(1, None))
    export_height = param.Integer(default=3000, bounds=(1, None))
    export_metadata = param.Boolean(default=True)
    filter_mode = param.Selector(default="Cell", objects=["Cell", "Material", "Universe"])
    filter_action = param.Selector(default="Include", objects=["Include", "Exclude"])
    filter_ids = param.String(default="")
    selection_group = param.String(default="group1")
    selection_export_filename = param.String(default="selection.csv")
    view_name = param.String(default="view1")
    view_config_filename = param.String(default="slice_view.json")
    status_text = param.String(default="")
    selection_text = param.String(default="No point selected.")
    collection_text = param.String(default="Collected: 0 points · Groups: none")
    catalog_detail_text = param.String(default="No catalogue item selected.")
    saved_views_text = param.String(default="Saved views: none")
    selection_revision = param.Integer(default=0, precedence=-1)
    render_result = param.Parameter(default=None, precedence=-1)
    is_rendering = param.Boolean(default=False, precedence=-1)
    can_go_back = param.Boolean(default=False, precedence=-1)
    can_go_forward = param.Boolean(default=False, precedence=-1)
    picking_plane_point = param.Integer(default=0, bounds=(0, 3), precedence=-1)

    def __init__(self, viewer, **params):
        super().__init__(**params)
        self.viewer = viewer
        self.grid_width, self.grid_height = viewer.state.normalized_pixel_size()
        self._applied_filter = self._draft_filter()
        self.committed_config = ViewConfig.from_viewer(viewer, filter=self._applied_filter)
        self.initial = self.committed_config
        self.history: List[ViewConfig] = [self.initial]
        self.history_index = 0
        self.saved_views = {}
        self._raw_result = None
        self._loading_draft = False
        self.load_draft(self.initial)
        self._watchers = [
            self.param.watch(self._refresh_surface_labels, "show_surface_labels"),
            self.param.watch(self._sync_grid_resolution, "grid_resolution"),
        ]
        self._closed = False
        self._refresh_collection_text()

    def _current_config(self) -> ViewConfig:
        return self.committed_config

    def close(self) -> None:
        """Release session-owned watchers; safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        for watcher in self._watchers:
            self.param.unwatch(watcher)
        self._watchers.clear()

    def draft_config(self) -> ViewConfig:
        """Build one complete committed configuration from editable controls."""
        current = self._current_config()
        return ViewConfig(
            plane=self.draft_plane(),
            bounds=self.bounds,
            pixel_size=(int(self.grid_width), int(self.grid_height)),
            max_pixels=current.max_pixels,
            color_by=self.color_by,
            line_by=self.line_by,
            universe_depth=self.universe_depth,
            render_method="ray" if self.render_method == "Ray trace" else "grid",
            ray_rows=self.ray_rows,
            ray_max_segments=self.ray_max_segments,
            ray_validation=("fast_bidirectional"
                            if self.ray_validation == "Fast bidirectional (experimental)" else "none"),
            error_mode=current.error_mode,
            show_contours=current.show_contours,
            label_by=self.label_by,
            label_min_pixels=self.label_min_pixels,
            show_surface_labels=self.show_surface_labels,
            label_font_size=self.label_font_size,
            filter=self._draft_filter(),
        )

    def load_draft(self, config: ViewConfig) -> None:
        """Load a canonical configuration into editable controls only."""
        self._loading_draft = True
        try:
            self._sync_bounds(config.bounds)
            self.grid_resolution = config.pixel_size[0]
            self.grid_width, self.grid_height = config.pixel_size
            self.color_by = config.color_by
            self.line_by = config.line_by
            self.universe_depth = config.universe_depth
            self.render_method = "Ray trace" if config.render_method == "ray" else "Grid"
            self.ray_rows, self.ray_max_segments = config.ray_rows, config.ray_max_segments
            self.ray_validation = ("Fast bidirectional (experimental)"
                                   if config.ray_validation == "fast_bidirectional" else "None")
            self.label_by, self.label_min_pixels = config.label_by, config.label_min_pixels
            self.show_surface_labels, self.label_font_size = config.show_surface_labels, config.label_font_size
            self.filter_mode, self.filter_action, self.filter_ids = (
                config.filter.category, config.filter.action, config.filter.to_text())
            plane = config.plane
            if plane.axis is not None:
                self.plane_mode, self.axis = "Coordinate plane", plane.axis
                self.origin_x, self.origin_y, self.origin_z = _axis_origin(plane, config.bounds)
            else:
                self.plane_mode = "Custom plane"
                self.origin_x, self.origin_y, self.origin_z = plane.origin
                self.normal_x, self.normal_y, self.normal_z = plane.normal
                self.up_x, self.up_y, self.up_z = plane.up
        finally:
            self._loading_draft = False

    def _sync_grid_resolution(self, event) -> None:
        """Apply the Display section's square grid-resolution control."""
        if not self._loading_draft:
            self.grid_width = self.grid_height = int(event.new)

    @property
    def bounds(self) -> Bounds:
        if self.viewport_mode == "Extents around center":
            center_u = (self.u_min + self.u_max) / 2.0
            center_v = (self.v_min + self.v_max) / 2.0
            return (center_u - self.u_span / 2.0, center_u + self.u_span / 2.0,
                    center_v - self.v_span / 2.0, center_v + self.v_span / 2.0)
        return (float(self.u_min), float(self.u_max), float(self.v_min), float(self.v_max))

    @property
    def origin(self) -> Tuple[float, float, float]:
        return float(self.origin_x), float(self.origin_y), float(self.origin_z)

    def draft_plane(self) -> SlicePlane:
        if self.plane_mode == "Coordinate plane":
            index = {"x": 0, "y": 1, "z": 2}[self.axis]
            return SlicePlane.from_axis(self.axis, self.origin[index])
        if self.plane_mode == "Rotate about axis":
            return axis_rotation_plane(self.origin, self.rotation_axis, self.rotation_angle)
        if self.plane_mode == "Plane from 2 points":
            return axis_rotation_plane(
                self.plane_points[0], self.rotation_axis,
                axis_rotation_angle_from_points(
                    self.plane_points[0], self.plane_points[1], self.rotation_axis))
        if self.plane_mode == "MCNP basis":
            return _plane_from_mcnp_basis(
                self.origin,
                (self.mcnp_u_x, self.mcnp_u_y, self.mcnp_u_z),
                (self.mcnp_v_x, self.mcnp_v_y, self.mcnp_v_z))
        if self.plane_mode == "Plane from 3 points":
            return _plane_from_three_points(self.plane_points)
        return SlicePlane.from_arbitrary(
            self.origin, (self.normal_x, self.normal_y, self.normal_z),
            (self.up_x, self.up_y, self.up_z))

    @property
    def plane_points(self) -> Tuple[Tuple[float, float, float], ...]:
        """The three world-space points used by the three-point plane mode."""
        return tuple(
            tuple(float(getattr(self, "point{}_{}".format(index, axis)))
                  for axis in ("x", "y", "z"))
            for index in range(1, 4))

    def pick_plane_point(self, index: int) -> None:
        """Arm a three-point input so its next plot tap supplies a world point."""
        if index not in (1, 2, 3):
            raise ValueError("plane point index must be 1, 2, or 3")
        self.picking_plane_point = index
        self.status_text = "Click the slice to set point {}.".format(index)

    def capture_plane_point(self, u: float, v: float) -> bool:
        """Store an armed plot click as a world-space point, if one is armed."""
        index = self.picking_plane_point
        if not index:
            return False
        try:
            point = self.viewer.plane.to_world(float(u), float(v))
        except (TypeError, ValueError) as exc:
            self.status_text = "Point selection failed: {}".format(exc)
            return True
        for axis, value in zip(("x", "y", "z"), point):
            setattr(self, "point{}_{}".format(index, axis), value)
        self.picking_plane_point = 0
        self.status_text = "Point {} set to ({:.6g}, {:.6g}, {:.6g}).".format(index, *point)
        return True

    def flip_custom_plane_normal(self) -> None:
        """Reverse the custom plane normal without moving its geometric plane."""
        self.normal_x, self.normal_y, self.normal_z = (
            -self.normal_x, -self.normal_y, -self.normal_z)
        self.status_text = "Custom plane normal reversed; apply changes to render it."

    def apply(self, *, plane: bool = True, record_history: bool = True) -> None:
        """Commit the draft only after a successful render.

        Rendering requires applying a configuration to the viewer facade first.
        Retain every committed runtime value so a render failure restores the
        previous viewer/config/result state while leaving the user's draft
        controls available for correction.
        """
        previous_config = self.committed_config
        previous_filter = self._applied_filter
        previous_raw_result = self._raw_result
        previous_result = self.render_result
        self.is_rendering = True
        try:
            config = self.draft_config()
            if not plane:
                config = replace(config, plane=self.viewer.plane)
            config.apply_to(self.viewer)
            raw_result = self.viewer.render()
        except (RuntimeError, TypeError, ValueError) as exc:
            previous_config.apply_to(self.viewer)
            self.committed_config = previous_config
            self._applied_filter = previous_filter
            self._raw_result = previous_raw_result
            self.render_result = previous_result
            self.status_text = "Render failed: {}".format(exc)
        else:
            self._raw_result = raw_result
            self.committed_config = config
            self._applied_filter = config.filter
            self._apply_filter()
            self.status_text = status_text(raw_result)
            if record_history:
                self._record_history()
            self._sync_bounds(self.bounds)
        finally:
            self.is_rendering = False

    def refresh(self) -> None:
        """Re-render the committed view without applying draft control edits."""
        self.is_rendering = True
        try:
            self._raw_result = self.viewer.render()
            self._apply_filter()
            self.status_text = status_text(self._raw_result)
        except (RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "Render failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def _refresh_surface_labels(self, event) -> None:
        """Surface-label visibility is a presentation toggle, not a draft edit."""
        if self._loading_draft:
            return
        self.viewer.state.show_surface_labels = bool(event.new)
        self.committed_config = replace(
            self.committed_config, show_surface_labels=bool(event.new))
        self.refresh()

    def reset(self) -> None:
        self.load_draft(self.initial)
        self.apply()

    def step_slice(self, direction: float) -> None:
        if self.slice_step <= 0:
            self.status_text = "Slice step must be positive."
            return
        plane = self.viewer.plane
        if plane.axis is not None:
            self.load_draft(self._current_config())
            values = list(self.origin)
            values[{"x": 0, "y": 1, "z": 2}[plane.axis]] += direction * self.slice_step
            self.origin_x, self.origin_y, self.origin_z = values
        else:
            normal = plane.normal
            self.origin_x = plane.origin[0] + direction * self.slice_step * normal[0]
            self.origin_y = plane.origin[1] + direction * self.slice_step * normal[1]
            self.origin_z = plane.origin[2] + direction * self.slice_step * normal[2]
        self.apply(plane=True)

    def zoom(self, factor: float) -> None:
        """Adjust the viewport draft; Apply changes commits and renders it."""
        if factor <= 0:
            self.status_text = "Zoom factor must be positive."
            return
        u0, u1, v0, v1 = self.bounds
        center_u, center_v = (u0 + u1) / 2.0, (v0 + v1) / 2.0
        self.viewport_mode = "Bounds"
        self._sync_bounds((
            center_u + (u0 - center_u) * factor, center_u + (u1 - center_u) * factor,
            center_v + (v0 - center_v) * factor, center_v + (v1 - center_v) * factor,
        ))
        self.status_text = "Viewport draft updated; apply changes to render it."

    def set_viewport_draft(self, bounds: Bounds, *, constrain_to_current_aspect: bool = False) -> None:
        """Set Bounds-mode draft values, optionally retaining current U/V aspect."""
        if constrain_to_current_aspect:
            current = self.bounds
            target_aspect = abs((current[1] - current[0]) / (current[3] - current[2]))
            bounds = constrain_aspect(bounds, target_aspect)
        self.viewport_mode = "Bounds"
        self._sync_bounds(bounds)

    def go_history(self, direction: int) -> None:
        target = self.history_index + direction
        if target < 0 or target >= len(self.history):
            return
        self.history_index = target
        self.load_draft(self.history[target])
        self.apply(record_history=False)
        self._update_history_availability()

    def inspect(self, u: float, v: float) -> None:
        u, v = float(u), float(v)
        try:
            self.viewer.collect_mode = self.collect_points
            info = self.viewer.inspect(u, v)
            self.selection_text = selection_text(info, self.viewer.render_service.color_mapper)
            self._refresh_collection_text()
        except (RuntimeError, ValueError) as exc:
            self.selection_text = "Inspection failed: {}".format(exc)

    def catalog_match(self, kind: str, text: str):
        """Return at most one exact ID match without exposing a catalogue."""
        value = text.strip()
        if not value:
            return None
        try:
            identifier = int(value)
            self._catalog_item(kind, identifier)
        except (KeyError, TypeError, ValueError):
            return None
        return identifier

    def select_catalog_item(self, kind: str, identifier: int) -> None:
        """Load and format exactly one requested model definition."""
        try:
            item = self._catalog_item(kind, int(identifier))
            self.catalog_detail_text = catalog_detail(
                kind, item, self.viewer.render_service.color_mapper)
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            self.catalog_detail_text = "Lookup failed: {}".format(exc)

    def _catalog_item(self, kind: str, identifier: int):
        model = self.viewer.model
        if kind == "cell":
            return model.get_cell(identifier)
        if kind == "material":
            return model.get_material(identifier)
        if kind == "surface":
            surface = model._surfaces.get(identifier)
            if surface is not None:
                return surface
            model._ensure_sys()
            from ...io import _build_surface_from_node
            surface = _build_surface_from_node(model._sys, identifier)
            if surface is None:
                raise KeyError("Surface {} not found".format(identifier))
            model._surfaces[identifier] = surface
            return surface
        raise ValueError("unknown catalogue kind: {}".format(kind))

    def export_png(self) -> None:
        self.is_rendering = True
        try:
            config = self._current_config()
            filename = filename_with_suffix(self.export_filename, "slice.png", ".png")
            resolution = png_resolution(
                config, mode=self.export_size_mode, maximum_dimension=self.export_max_dimension,
                width=self.export_width, height=self.export_height)
            exported = export_png(
                self.viewer.render_service, config, filename=filename, resolution=resolution,
                write_metadata=self.export_metadata)
            self.status_text = "Saved {} at {} × {} pixels.".format(
                exported.filename, *exported.resolution)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "PNG export failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def set_external_result(self, result) -> None:
        """Accept a facade refresh result while retaining presentation filters."""
        self.committed_config = ViewConfig.from_viewer(
            self.viewer, filter=self._applied_filter)
        self._raw_result = result
        self._apply_filter()
        self.status_text = status_text(result)

    def save_selection_group(self) -> None:
        name = self.selection_group.strip() or "group1"
        saved = self.viewer.save_selection(name)
        self.selection_text = "Saved {} point(s) to {}.".format(len(saved), name)
        self._refresh_collection_text()

    def delete_selection_group(self) -> None:
        name = self.selection_group.strip()
        if not name:
            self.selection_text = "Enter a selection group name to delete."
            return
        if self.viewer.selections.groups.pop(name, None) is None:
            self.selection_text = "No selection group named {}.".format(name)
        else:
            self.selection_text = "Deleted selection group {}.".format(name)
        self._refresh_collection_text()

    def clear_selection(self) -> None:
        self.viewer.clear_selection()
        self.selection_text = "No point selected."
        self._refresh_collection_text()

    def export_selection_csv(self) -> None:
        try:
            filename = filename_with_suffix(self.selection_export_filename, "selection.csv", ".csv")
            count = export_selection_csv(self.viewer.selections, filename)
            self.status_text = "Saved {} collected point(s) to {}.".format(count, filename)
        except (OSError, ValueError) as exc:
            self.status_text = "CSV export failed: {}".format(exc)

    def save_named_view(self) -> None:
        name = self.view_name.strip() or "view1"
        self.saved_views[name] = self._current_config()
        self.status_text = "Saved view {}.".format(name)
        self._refresh_saved_views_text()

    def restore_named_view(self) -> None:
        name = self.view_name.strip()
        snapshot = self.saved_views.get(name)
        if snapshot is None:
            self.status_text = "No saved view named {}.".format(name or "(empty)")
            return
        self.load_draft(snapshot)
        self.apply()
        self.status_text = "Restored view {}.".format(name)

    def delete_named_view(self) -> None:
        name = self.view_name.strip()
        if self.saved_views.pop(name, None) is None:
            self.status_text = "No saved view named {}.".format(name or "(empty)")
        else:
            self.status_text = "Deleted view {}.".format(name)
        self._refresh_saved_views_text()

    def export_view_config(self) -> None:
        try:
            filename = filename_with_suffix(self.view_config_filename, "slice_view.json", ".json")
            save_view_config(filename, self._current_config())
            self.status_text = "Saved view configuration to {}.".format(filename)
        except OSError as exc:
            self.status_text = "View configuration export failed: {}".format(exc)

    def load_view_config(self) -> None:
        """Load, validate, and then apply a JSON configuration atomically."""
        try:
            filename = filename_with_suffix(self.view_config_filename, "slice_view.json", ".json")
            config = load_view_config(filename, defaults=self._current_config())
            self.load_draft(config)
            self.apply()
            self.status_text = "Loaded view configuration from {}.".format(filename)
        except (OSError, TypeError, ValueError) as exc:
            self.status_text = "Load JSON configuration failed: {}".format(exc)

    def _apply_filter(self) -> None:
        """Mask a cached final grid for material/universe focus without sampling."""
        if self._raw_result is None:
            return
        try:
            self.render_result = apply_filter(
                self._raw_result, self._applied_filter,
                self.viewer.render_service.cache.get(self._raw_result.grid_ref))
            allowed = self._applied_filter.ids
            if allowed:
                self.status_text = "Focus filter: {} {} {}.".format(
                    self._applied_filter.action.lower(), self._applied_filter.category.lower(),
                    ", ".join(str(value) for value in allowed))
        except (KeyError, TypeError, ValueError) as exc:
            self.status_text = "Filter failed: {}".format(exc)

    def _draft_filter(self) -> FilterConfig:
        """Normalize editable filter controls without mutating committed state."""
        return FilterConfig.from_text(self.filter_mode, self.filter_action, self.filter_ids)

    def _record_history(self) -> None:
        config = self._current_config()
        if config == self.history[self.history_index]:
            return
        self.history = self.history[:self.history_index + 1] + [config]
        self.history = self.history[-30:]
        self.history_index = len(self.history) - 1
        self._update_history_availability()

    def _sync_bounds(self, bounds: Bounds) -> None:
        self.u_min, self.u_max, self.v_min, self.v_max = bounds
        self.u_span, self.v_span = bounds[1] - bounds[0], bounds[3] - bounds[2]

    def _update_history_availability(self) -> None:
        self.can_go_back = self.history_index > 0
        self.can_go_forward = self.history_index < len(self.history) - 1

    def _refresh_collection_text(self) -> None:
        groups = self.viewer.selections.groups
        group_text = ", ".join("{} ({})".format(name, len(points)) for name, points in groups.items())
        self.collection_text = "Collected: {} point(s) · Groups: {}".format(
            len(self.viewer.selections), group_text or "none")
        self.selection_revision += 1

    def refresh_selection_summary(self) -> None:
        """Refresh presentation after a selection change initiated outside the view."""
        self._refresh_collection_text()

    def _refresh_saved_views_text(self) -> None:
        self.saved_views_text = "Saved views: " + (", ".join(sorted(self.saved_views)) or "none")


def _axis_origin(plane: SlicePlane, bounds: Bounds) -> Tuple[float, float, float]:
    u, v = (bounds[0] + bounds[1]) / 2.0, (bounds[2] + bounds[3]) / 2.0
    return plane.to_world(u, v)


def _plane_from_three_points(points: Tuple[Tuple[float, float, float], ...]) -> SlicePlane:
    """Build an oriented slice plane through three non-collinear world points."""
    first, second, third = points
    first_to_second = tuple(second[i] - first[i] for i in range(3))
    first_to_third = tuple(third[i] - first[i] for i in range(3))
    normal = (
        first_to_second[1] * first_to_third[2] - first_to_second[2] * first_to_third[1],
        first_to_second[2] * first_to_third[0] - first_to_second[0] * first_to_third[2],
        first_to_second[0] * first_to_third[1] - first_to_second[1] * first_to_third[0],
    )
    if sum(component * component for component in normal) <= 1e-30:
        raise ValueError("the three plane points must be distinct and non-collinear")
    # SlicePlane constructs U as up × normal. Choosing normal × (P2 - P1) as
    # its input up vector therefore makes P1→P2 the displayed U (horizontal)
    # direction; its V direction is derived from the third point.
    up = (
        normal[1] * first_to_second[2] - normal[2] * first_to_second[1],
        normal[2] * first_to_second[0] - normal[0] * first_to_second[2],
        normal[0] * first_to_second[1] - normal[1] * first_to_second[0],
    )
    return SlicePlane.from_arbitrary(first, normal, up)


def _plane_from_mcnp_basis(origin, u, v) -> SlicePlane:
    """Create a slice from direct MCNP-style in-plane U and V basis vectors."""
    u, v = tuple(float(value) for value in u), tuple(float(value) for value in v)
    normal = (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )
    if sum(component * component for component in normal) <= 1e-30:
        raise ValueError("MCNP U and V basis vectors must be non-zero and non-parallel")
    # SlicePlane performs the same normalization and V orthogonalization that
    # MCNP-style plotting expects, while preserving the supplied U direction.
    return SlicePlane.from_arbitrary(origin, normal, v)
