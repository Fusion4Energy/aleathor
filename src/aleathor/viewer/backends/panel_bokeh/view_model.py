# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Panel-facing view model; it owns actions, never widget layout."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import param

from ...plane import SlicePlane
from .model import Bounds, ViewSnapshot, constrain_aspect, frame_size, render_size, vertical_angle_plane


class SliceViewModel(param.Parameterized):
    """Editable draft plus committed renderer state for one slice viewer."""

    plane_mode = param.Selector(default="Axis", objects=["Axis", "Vertical angle", "Manual"])
    axis = param.Selector(default="z", objects=["x", "y", "z"])
    origin_x = param.Number(default=0.0)
    origin_y = param.Number(default=0.0)
    origin_z = param.Number(default=0.0)
    vertical_axis = param.Selector(default="z", objects=["x", "y", "z"])
    vertical_angle = param.Number(default=0.0)
    normal_x = param.Number(default=0.0)
    normal_y = param.Number(default=0.0)
    normal_z = param.Number(default=1.0)
    up_x = param.Number(default=0.0)
    up_y = param.Number(default=1.0)
    up_z = param.Number(default=0.0)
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

    def __init__(self, viewer, **params):
        super().__init__(**params)
        self.viewer = viewer
        self.frame_box = viewer.state.normalized_pixel_size()
        self.grid_width, self.grid_height = viewer.state.normalized_pixel_size()
        self.initial = self._snapshot()
        self.history: List[ViewSnapshot] = [self.initial]
        self.history_index = 0
        self.saved_views = {}
        self._raw_result = None
        self._applied_filter = self._filter_configuration()
        self._load_snapshot(self.initial)
        self.param.watch(self._refresh_surface_labels, "show_surface_labels")
        self._refresh_collection_text()

    def _snapshot(self) -> ViewSnapshot:
        state = self.viewer.state
        return ViewSnapshot(self.viewer.plane, state.normalized_bounds(), state.color_by,
                            state.line_by, state.universe_depth, state.render_method,
                            state.ray_rows, state.ray_max_segments, state.label_by,
                            state.label_min_pixels, state.ray_validation,
                            state.show_surface_labels, state.label_font_size)

    def _load_snapshot(self, snapshot: ViewSnapshot) -> None:
        self.viewer._plane = snapshot.plane
        self.viewer.state.bounds = snapshot.bounds
        self.viewer.state.color_by = snapshot.color_by
        self.viewer.state.line_by = snapshot.line_by
        self.viewer.state.universe_depth = snapshot.universe_depth
        self.viewer.state.render_method = snapshot.render_method
        self.viewer.state.ray_rows = snapshot.ray_rows
        self.viewer.state.ray_max_segments = snapshot.ray_max_segments
        self.viewer.state.ray_validation = snapshot.ray_validation
        self.viewer.state.label_by = snapshot.label_by
        self.viewer.state.label_min_pixels = snapshot.label_min_pixels
        self.viewer.state.show_surface_labels = snapshot.show_surface_labels
        self.viewer.state.label_font_size = snapshot.label_font_size
        self._sync_bounds(snapshot.bounds)
        self.color_by = snapshot.color_by
        self.line_by = snapshot.line_by or "cell"
        self.universe_depth = snapshot.universe_depth
        self.render_method = "Ray trace" if snapshot.render_method == "ray" else "Grid"
        self.ray_rows, self.ray_max_segments = snapshot.ray_rows, snapshot.ray_max_segments
        self.ray_validation = ("Fast bidirectional (experimental)"
                               if snapshot.ray_validation == "fast_bidirectional" else "None")
        self.label_by, self.label_min_pixels = snapshot.label_by, snapshot.label_min_pixels
        self.show_surface_labels, self.label_font_size = snapshot.show_surface_labels, snapshot.label_font_size
        plane = snapshot.plane
        if plane.axis is not None:
            self.plane_mode, self.axis = "Axis", plane.axis
            self.origin_x, self.origin_y, self.origin_z = _axis_origin(plane, snapshot.bounds)
        else:
            self.plane_mode = "Manual"
            self.origin_x, self.origin_y, self.origin_z = plane.origin
            self.normal_x, self.normal_y, self.normal_z = plane.normal
            self.up_x, self.up_y, self.up_z = plane.up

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
        if self.plane_mode == "Axis":
            index = {"x": 0, "y": 1, "z": 2}[self.axis]
            return SlicePlane.from_axis(self.axis, self.origin[index])
        if self.plane_mode == "Vertical angle":
            return vertical_angle_plane(self.origin, self.vertical_axis, self.vertical_angle)
        return SlicePlane.from_arbitrary(
            self.origin, (self.normal_x, self.normal_y, self.normal_z),
            (self.up_x, self.up_y, self.up_z))

    def apply(self, *, plane: bool = True, record_history: bool = True) -> None:
        self.is_rendering = True
        try:
            applied_filter = self._filter_configuration()
            _parse_ids(applied_filter["ids"])
            frame_size(self.bounds, self.frame_box)
            self.viewer.state.bounds = self.bounds
            self.viewer.state.color_by = self.color_by
            self.viewer.state.line_by = self.line_by
            self.viewer.state.universe_depth = self.universe_depth
            self.viewer.state.render_method = "ray" if self.render_method == "Ray trace" else "grid"
            self.viewer.state.ray_rows = self.ray_rows
            self.viewer.state.ray_max_segments = self.ray_max_segments
            self.viewer.state.ray_validation = ("fast_bidirectional"
                                                if self.ray_validation == "Fast bidirectional (experimental)"
                                                else "none")
            self.viewer.state.label_by = self.label_by
            self.viewer.state.label_min_pixels = self.label_min_pixels
            self.viewer.state.show_surface_labels = self.show_surface_labels
            self.viewer.state.label_font_size = self.label_font_size
            if plane:
                self.viewer._plane = self.draft_plane()
            self.viewer.state.pixel_size = int(self.grid_width), int(self.grid_height)
            self._raw_result = self.viewer.render()
            self._applied_filter = applied_filter
            self._apply_filter()
            self.status_text = _status(self._raw_result)
            if record_history:
                self._record_history()
            self._sync_bounds(self.bounds)
        except (RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "Render failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def refresh(self) -> None:
        """Re-render the committed view without applying draft control edits."""
        self.is_rendering = True
        try:
            self._raw_result = self.viewer.render()
            self._apply_filter()
            self.status_text = _status(self._raw_result)
        except (RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "Render failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def _refresh_surface_labels(self, event) -> None:
        """Surface-label visibility is a presentation toggle, not a draft edit."""
        self.viewer.state.show_surface_labels = bool(event.new)
        self.refresh()

    def reset(self) -> None:
        self._load_snapshot(self.initial)
        self.apply(plane=False)

    def step_slice(self, direction: float) -> None:
        if self.slice_step <= 0:
            self.status_text = "Slice step must be positive."
            return
        plane = self.viewer.plane
        if plane.axis is not None:
            self._load_snapshot(self._snapshot())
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
        self._load_snapshot(self.history[target])
        self.apply(plane=False, record_history=False)
        self._update_history_availability()

    def inspect(self, u: float, v: float) -> None:
        u, v = float(u), float(v)
        try:
            self.viewer.collect_mode = self.collect_points
            info = self.viewer.inspect(u, v)
            self.selection_text = _selection_text(info)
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
            self.catalog_detail_text = _catalog_detail(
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
            from matplotlib import pyplot as plt
            from matplotlib.collections import LineCollection

            filename = self.export_filename.strip() or "slice.png"
            if not filename.lower().endswith(".png"):
                filename += ".png"
            bounds = self.viewer.state.normalized_bounds()
            if self.export_size_mode == "Exact size":
                resolution = int(self.export_width), int(self.export_height)
            else:
                dimension = int(self.export_max_dimension)
                resolution = render_size(bounds, (dimension, dimension), dimension * dimension)
            if resolution[0] <= 0 or resolution[1] <= 0:
                raise ValueError("export dimensions must be positive")
            request = self.viewer.build_render_request(pixel_size=resolution)
            result = self.viewer.render_service.render(replace(request, max_pixels=resolution[0] * resolution[1]))
            result = self._presentation_result(result, self._applied_filter)
            image = _export_background(_validation_overlay_image(result.image_rgba, result), "White")
            background, foreground = "white", "black"
            figure, axes = plt.subplots(
                figsize=(resolution[0] / 100.0, resolution[1] / 100.0), dpi=100)
            try:
                figure.patch.set_facecolor(background)
                axes.set_facecolor(background)
                axes.imshow(image, origin="lower", extent=bounds, interpolation="nearest", aspect="equal")
                if result.contour_mode == "vector" and result.contour_segments:
                    axes.add_collection(LineCollection(
                        result.contour_segments, colors=foreground, linewidths=0.6, zorder=2))
                axes.set_xlim(bounds[:2])
                axes.set_ylim(bounds[2:])
                axes.set_xlabel(_export_axis_labels(self.viewer.plane)[0], color=foreground)
                axes.set_ylabel(_export_axis_labels(self.viewer.plane)[1], color=foreground)
                axes.tick_params(axis="both", colors=foreground)
                axes.grid(True, color=foreground, linestyle=":", linewidth=0.5, alpha=0.3, zorder=3)
                figure.subplots_adjust(left=0.12, right=0.98, bottom=0.11, top=0.98)
                figure.savefig(filename, dpi=100, facecolor=background,
                               transparent=False)
            finally:
                plt.close(figure)
            if self.export_metadata:
                metadata_filename = str(Path(filename).with_suffix(".json"))
                metadata = self._configuration()
                metadata["export"] = {
                    "filename": filename, "resolution": resolution,
                    "background": "White",
                }
                with open(metadata_filename, "w", encoding="utf-8") as output:
                    json.dump(metadata, output, indent=2, sort_keys=True)
                    output.write("\n")
            self.status_text = "Saved {} at {} × {} pixels.".format(filename, *resolution)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "PNG export failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def set_external_result(self, result) -> None:
        """Accept a facade refresh result while retaining presentation filters."""
        self._raw_result = result
        self._apply_filter()
        self.status_text = _status(result)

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
            import csv

            filename = self.selection_export_filename.strip() or "selection.csv"
            if not filename.lower().endswith(".csv"):
                filename += ".csv"
            records = self.viewer.selections.to_records()
            if not records:
                raise ValueError("there are no collected points to export")
            with open(filename, "w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
            self.status_text = "Saved {} collected point(s) to {}.".format(len(records), filename)
        except (OSError, ValueError) as exc:
            self.status_text = "CSV export failed: {}".format(exc)

    def save_named_view(self) -> None:
        name = self.view_name.strip() or "view1"
        self.saved_views[name] = self._snapshot()
        self.status_text = "Saved view {}.".format(name)
        self._refresh_saved_views_text()

    def restore_named_view(self) -> None:
        name = self.view_name.strip()
        snapshot = self.saved_views.get(name)
        if snapshot is None:
            self.status_text = "No saved view named {}.".format(name or "(empty)")
            return
        self._load_snapshot(snapshot)
        self.apply(plane=False)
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
            filename = self.view_config_filename.strip() or "slice_view.json"
            if not filename.lower().endswith(".json"):
                filename += ".json"
            with open(filename, "w", encoding="utf-8") as output:
                json.dump(self._configuration(), output, indent=2, sort_keys=True)
                output.write("\n")
            self.status_text = "Saved view configuration to {}.".format(filename)
        except OSError as exc:
            self.status_text = "View configuration export failed: {}".format(exc)

    def load_view_config(self) -> None:
        """Load, validate, and then apply a JSON configuration atomically."""
        try:
            filename = self.view_config_filename.strip() or "slice_view.json"
            if not filename.lower().endswith(".json"):
                filename += ".json"
            with open(filename, encoding="utf-8") as source:
                configuration = json.load(source)
            snapshot, filter_config = self._snapshot_from_configuration(configuration)
            self._load_snapshot(snapshot)
            self.filter_mode = filter_config["category"]
            self.filter_action = filter_config["action"]
            self.filter_ids = filter_config["ids"]
            self.apply(plane=False)
            self.status_text = "Loaded view configuration from {}.".format(filename)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self.status_text = "Load JSON configuration failed: {}".format(exc)

    def _snapshot_from_configuration(self, configuration):
        if not isinstance(configuration, dict):
            raise ValueError("configuration root must be an object")
        current = self._snapshot()
        plane_config = configuration.get("plane")
        if not isinstance(plane_config, dict):
            raise ValueError("configuration requires a plane object")
        axis = plane_config.get("axis")
        if axis in {"x", "y", "z"}:
            plane = SlicePlane.from_axis(axis, float(plane_config.get("value", 0.0)))
        else:
            origin, normal, up = (plane_config.get(name) for name in ("origin", "normal", "up"))
            if not all(isinstance(vector, (list, tuple)) and len(vector) == 3
                       for vector in (origin, normal, up)):
                raise ValueError("arbitrary plane requires origin, normal, and up triples")
            plane = SlicePlane.from_arbitrary(tuple(float(value) for value in origin),
                                              tuple(float(value) for value in normal),
                                              tuple(float(value) for value in up))
        bounds = tuple(float(value) for value in configuration.get("bounds", current.bounds))
        if len(bounds) != 4:
            raise ValueError("bounds must contain four values")
        frame_size(bounds, self.frame_box)
        render_method = configuration.get("render_method", current.render_method)
        if render_method not in {"grid", "ray"}:
            raise ValueError("render_method must be 'grid' or 'ray'")
        ray_validation = configuration.get("ray_validation", current.ray_validation)
        if ray_validation not in {"none", "fast_bidirectional"}:
            raise ValueError("unsupported ray_validation mode")
        color_by = configuration.get("color_by", current.color_by)
        line_by = configuration.get("line_by", current.line_by)
        if color_by not in self.param.color_by.objects or line_by not in self.param.line_by.objects:
            raise ValueError("unsupported color or line category")
        filter_config = configuration.get("filter", {})
        if not isinstance(filter_config, dict):
            raise ValueError("filter must be an object")
        category = filter_config.get("category", self.filter_mode)
        action = filter_config.get("action", self.filter_action)
        if category not in self.param.filter_mode.objects or action not in self.param.filter_action.objects:
            raise ValueError("unsupported filter category or action")
        snapshot = ViewSnapshot(
            plane, bounds, color_by, line_by, int(configuration.get("universe_depth", current.universe_depth)),
            render_method, max(1, int(configuration.get("ray_rows", current.ray_rows))),
            max(0, int(configuration.get("ray_max_segments", current.ray_max_segments))),
            configuration.get("label_by", current.label_by),
            max(0, int(configuration.get("label_min_pixels", current.label_min_pixels))), ray_validation,
            bool(configuration.get("show_surface_labels", current.show_surface_labels)),
            max(1, int(configuration.get("label_font_size", current.label_font_size))))
        if snapshot.label_by not in self.param.label_by.objects:
            raise ValueError("unsupported label category")
        return snapshot, {"category": category, "action": action,
                          "ids": str(filter_config.get("ids", self.filter_ids))}

    def _apply_filter(self) -> None:
        """Mask a cached final grid for material/universe focus without sampling."""
        if self._raw_result is None:
            return
        try:
            self.render_result = self._presentation_result(self._raw_result, self._applied_filter)
            allowed = _parse_ids(self._applied_filter["ids"])
            if allowed:
                self.status_text = "Focus filter: {} {} {}.".format(
                    self._applied_filter["action"].lower(), self._applied_filter["category"].lower(),
                    ", ".join(str(value) for value in allowed))
        except (KeyError, TypeError, ValueError) as exc:
            self.status_text = "Filter failed: {}".format(exc)

    def _presentation_result(self, result, filter_configuration):
        """Apply presentation-only filtering to a fresh or cached render."""
        allowed = _parse_ids(filter_configuration["ids"])
        if not allowed:
            return result
        key = {
            "Cell": "cell_ids",
            "Material": "material_ids",
            "Universe": "universe_ids",
        }[filter_configuration["category"]]
        grid = self.viewer.render_service.cache.get(result.grid_ref)
        identifiers = np.asarray(grid[key]).reshape(result.image_rgba.shape[:2])
        keep = np.isin(identifiers, allowed)
        if filter_configuration["action"] == "Exclude":
            keep = ~keep
        image = result.image_rgba.copy()
        image[..., 3] = np.where(keep, image[..., 3], 0)
        return replace(result, image_rgba=image)

    def _filter_configuration(self):
        """Return the current filter controls as a configuration dictionary."""
        return {
            "category": self.filter_mode,
            "action": self.filter_action,
            "ids": self.filter_ids,
        }

    def _record_history(self) -> None:
        snapshot = self._snapshot()
        if snapshot == self.history[self.history_index]:
            return
        self.history = self.history[:self.history_index + 1] + [snapshot]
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

    def _configuration(self):
        snapshot = self._snapshot()
        plane = snapshot.plane
        return {
            "plane": {
                "axis": plane.axis, "value": plane.value, "origin": plane.origin,
                "normal": plane.normal, "up": plane.up,
            },
            "bounds": snapshot.bounds,
            "color_by": snapshot.color_by,
            "line_by": snapshot.line_by,
            "universe_depth": snapshot.universe_depth,
            "render_method": self.viewer.state.render_method,
            "ray_rows": self.viewer.state.ray_rows,
            "ray_max_segments": self.viewer.state.ray_max_segments,
            "ray_validation": self.viewer.state.ray_validation,
            "label_by": snapshot.label_by,
            "label_min_pixels": snapshot.label_min_pixels,
            "show_surface_labels": snapshot.show_surface_labels,
            "label_font_size": snapshot.label_font_size,
            "filter": {
                "category": self.filter_mode, "action": self.filter_action, "ids": self.filter_ids,
            },
        }


def _axis_origin(plane: SlicePlane, bounds: Bounds) -> Tuple[float, float, float]:
    u, v = (bounds[0] + bounds[1]) / 2.0, (bounds[2] + bounds[3]) / 2.0
    return plane.to_world(u, v)


def _export_axis_labels(plane: SlicePlane) -> Tuple[str, str]:
    labels = {"z": ("X", "Y"), "y": ("X", "Z"), "x": ("Y", "Z")}
    return labels.get(plane.axis, ("U", "V"))


def _status(result) -> str:
    width, height = result.stats.resolution
    u0, u1, v0, v1 = result.extent
    return "Viewport U {} × V {} · render {} × {} · {:.3f} s".format(
        u1 - u0, v1 - v0, width, height, result.stats.elapsed_s)


def _selection_text(info) -> str:
    cell = info.get("cell")
    if cell is None:
        return "**Point:** `{}`  \n**Result:** void".format(info["point"])
    path = " → ".join("C{}".format(entry["id"]) for entry in info.get("path", ()))
    density_unit = cell.get("density_unit", "g/cm3").replace("g/cm3", "g/cm³")
    rows = [
        "**Point:** `{}`".format(info["point"]),
        "**Cell:** `{}`".format(cell["id"]),
        "**Material:** `{}`".format(cell["material"]),
        "**Density:** `{} {}`".format(cell["density"], density_unit),
        "**Universe:** `{}`".format(cell["universe"]),
    ]
    if cell.get("name"):
        rows.append("**Name:** `{}`".format(cell["name"]))
    overlaps = info.get("overlaps", ())
    if overlaps:
        rows.append("**Overlap:** " + "; ".join(
            "depth {}: cells {}".format(
                overlap["depth"], ", ".join(str(item["id"]) for item in overlap["cells"]))
            for overlap in overlaps))
    if path:
        rows.append("**Path:** {}".format(path))
    return "  \n".join(rows)


def _catalog_detail(kind: str, item, color_mapper) -> str:
    """Format one on-demand catalogue item using portable MCNP-style text."""
    if kind == "cell":
        color = _color_swatch(color_mapper._color_for("cell", int(item.id)))
        density_unit = item.density_unit.replace("g/cm3", "g/cm³")
        card = _mcnp_cell_card(item)
        rows = [
            "### Cell {}".format(item.id),
            "**Color:** {}".format(color),
            "**Material:** `{}`".format(item.material),
            "**Density:** `{} {}`".format(item.density, density_unit),
            "**Universe:** `{}`".format(item.universe),
            "**Fill:** `{}`".format(item.fill if item.fill is not None else "none"),
            "**Bounding box:** `{}`".format(_format_bounds(item.bounds)),
        ]
        if item.name:
            rows.append("**Name:** `{}`".format(item.name))
        rows.append("**Definition (MCNP):**  \n```text\n{}\n```".format(card))
        return "  \n".join(rows)
    if kind == "material":
        color = _color_swatch(color_mapper._color_for("material", int(item.id)))
        rows = [
            "### Material {}".format(item.id),
            "**Color:** {}".format(color),
        ]
        if item.name:
            rows.append("**Name:** `{}`".format(item.name))
        if item.density is not None:
            rows.append("**Density:** `{}`".format(item.density))
        fraction_kind = "Weight" if item.weight_fractions else "Atom"
        rows.extend((
            "**Composition ({} %):**".format(fraction_kind),
            _material_composition_table(item),
        ))
        return "  \n".join(rows)
    if kind == "surface":
        return "  \n".join((
            "### Surface {}".format(item.id),
            "**Definition (MCNP):**  \n```text\n{}\n```".format(_mcnp_surface_card(item)),
        ))
    raise ValueError("unknown catalogue kind: {}".format(kind))


def _color_swatch(rgba) -> str:
    red, green, blue, alpha = (int(value) for value in rgba)
    return (
        '<span style="display:inline-block;width:1em;height:1em;vertical-align:-0.15em;'
        'border:1px solid #64748b;background:rgba({},{},{},{});"></span> `{}`'
    ).format(red, green, blue, alpha / 255.0, "#{:02X}{:02X}{:02X}".format(red, green, blue))


def _mcnp_cell_card(cell) -> str:
    """Return the selected cell as a compact, standard MCNP cell card."""
    density = -abs(float(cell.density)) if cell.density_unit == "g/cm3" else abs(float(cell.density))
    fields = [str(cell.id), str(cell.material)]
    if cell.material:
        fields.append("{:.8g}".format(density))
    fields.append(cell.expr(style="mcnp"))
    if cell.universe:
        fields.append("u={}".format(cell.universe))
    if cell.fill is not None:
        fields.append("fill={}".format(cell.fill))
    if float(cell.importance) != 1.0:
        fields.append("imp:n={:.8g}".format(cell.importance))
    return " ".join(fields)


def _format_bounds(bounds) -> str:
    """Format an axis-aligned 3D bounding box compactly for the details pane."""
    xmin, xmax, ymin, ymax, zmin, zmax = (float(value) for value in bounds)
    return "x=[{:.6g}, {:.6g}], y=[{:.6g}, {:.6g}], z=[{:.6g}, {:.6g}]".format(
        xmin, xmax, ymin, ymax, zmin, zmax)


def _mcnp_surface_card(surface) -> str:
    surface_type = surface._get_type()
    parameters = " ".join("{:.8g}".format(float(value)) for value in surface._get_params())
    return "{} {}{}".format(surface.id, surface_type, " " + parameters if parameters else "")


def _material_composition_table(material) -> str:
    """Return a compact Markdown composition table for one selected material."""
    entries = []
    for nuclide in material.nuclides:
        label = str(nuclide["zaid"]) + "." + (nuclide.get("library") or "")
        entries.append((label, float(nuclide["fraction"]) * 100.0))
    for element in material.elements:
        label = "Element Z={}{}".format(int(element["Z"]), element.get("library") or "")
        entries.append((label, float(element["fraction"]) * 100.0))
    if not entries:
        return "No nuclides defined."
    rows = ["| Nuclide | Percentage |", "| --- | ---: |"]
    rows.extend("| `{}` | `{:.5e}%` |".format(label, fraction) for label, fraction in entries)
    return "\n".join(rows)


def _parse_ids(value: str) -> Tuple[int, ...]:
    values = [item.strip() for item in str(value).split(",") if item.strip()]
    return tuple(int(item) for item in values)


def _export_background(image, background):
    if background == "Transparent":
        return image
    color = 255 if background == "White" else 0
    output = image.copy()
    alpha = output[..., 3:4].astype(float) / 255.0
    output[..., :3] = (output[..., :3] * alpha + color * (1.0 - alpha)).round().astype("uint8")
    output[..., 3] = 255
    return output


def _validation_overlay_image(image, result):
    """Composite the same red validation rectangles used by the Bokeh view."""
    rectangles = result.validation_intervals or []
    if not rectangles:
        return image
    output = image.copy()
    height, width = output.shape[:2]
    u_min, u_max, v_min, v_max = result.extent
    du, dv = (u_max - u_min) / width, (v_max - v_min) / height
    for left, right, bottom, top in rectangles:
        x0 = max(0, int(np.floor((left - u_min) / du)))
        x1 = min(width, int(np.ceil((right - u_min) / du)))
        y0 = max(0, int(np.floor((bottom - v_min) / dv)))
        y1 = min(height, int(np.ceil((top - v_min) / dv)))
        if x1 <= x0 or y1 <= y0:
            continue
        region = output[y0:y1, x0:x1, :3].astype(float)
        output[y0:y1, x0:x1, :3] = (region * 0.58 + np.array([255, 61, 61]) * 0.42).round().astype(np.uint8)
    return output
