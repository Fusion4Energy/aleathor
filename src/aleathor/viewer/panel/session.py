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
import math
from time import perf_counter
from threading import Thread
from typing import List, Tuple

import param

from ..config import FilterConfig, ViewConfig
from ..plane import SlicePlane
from ..render import _grid_labels, _surface_label_boundary_by
from .config_io import load_view_config, save_view_config
from .export import (export_png, export_selection_csv, filename_with_suffix,
                     png_resolution)
from .filtering import apply_filter
from .geometry import (Bounds, axis_rotation_angle_from_points,
                       axis_rotation_plane, constrain_aspect)
from .presentation import (catalog_detail, diagnostic_component_text,
                           critical_finding_identity, critical_finding_text,
                           selection_text, status_text)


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
    diagnostic_max_tiles = param.Integer(default=32, bounds=(1, None))
    diagnostic_max_components = param.Integer(default=16, bounds=(1, None))
    diagnostic_transition_rays = param.Integer(default=8, bounds=(1, None))
    diagnostic_max_critical_tiles = param.Integer(default=8, bounds=(1, None))
    diagnostic_max_curves_per_tile = param.Integer(default=512, bounds=(1, None))
    diagnostic_critical_scratch_bytes = param.Integer(
        default=8 * 1024 * 1024, bounds=(1, None))
    diagnostic_max_pixels = param.Integer(default=65_536, bounds=(1, None))
    diagnostic_deep_max_pixels = param.Integer(default=262_144, bounds=(1, None))
    diagnostic_deep_max_scratch_bytes = param.Integer(default=16 * 1024 * 1024,
                                                       bounds=(1, None))
    diagnostic_deep_max_workers = param.Integer(default=1, bounds=(1, None))
    diagnostic_deep_max_tiles = param.Integer(default=256, bounds=(1, None))
    diagnostic_deep_mode = param.Selector(
        default="Path-conditioned tile refinement",
        objects=["Path-conditioned tile refinement", "Exact local coverage"])
    diagnostic_required_domain = param.Selector(
        default="No required domain (gaps inconclusive)",
        objects=["No required domain (gaps inconclusive)",
                 "Displayed viewport is required", "Custom U/V domain is required"])
    diagnostic_domain_u_min = param.Number(default=-10.0)
    diagnostic_domain_u_max = param.Number(default=10.0)
    diagnostic_domain_v_min = param.Number(default=-10.0)
    diagnostic_domain_v_max = param.Number(default=10.0)
    label_by = param.Selector(default="none", objects=["none", "cell", "material"])
    label_min_pixels = param.Integer(default=100, bounds=(0, None))
    show_surface_labels = param.Boolean(default=False)
    surface_label_method = param.Selector(
        default="Analytical curves",
        objects=["Analytical curves", "Bounded sparse", "Traced boundaries"])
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
    diagnostic_report = param.Parameter(default=None, precedence=-1)
    diagnostic_grid = param.Parameter(default=None, precedence=-1)
    transition_diagnostic_report = param.Parameter(default=None, precedence=-1)
    diagnostic_critical_confirmation = param.Parameter(default=None, precedence=-1)
    deep_diagnostic_report = param.Parameter(default=None, precedence=-1)
    deep_diagnostic_grid = param.Parameter(default=None, precedence=-1)
    diagnostic_selected_component_index = param.Integer(default=-1, precedence=-1)
    diagnostic_selected_critical_index = param.Integer(default=-1, precedence=-1)
    diagnostic_selected_bounds = param.Parameter(default=None, precedence=-1)
    diagnostic_detail_text = param.String(
        default="Click a coverage diamond or critical boundary cross to inspect its evidence.")
    is_rendering = param.Boolean(default=False, precedence=-1)
    diagnostic_running = param.Boolean(default=False, precedence=-1)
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
        self._diagnostic_dispatcher = None
        self._diagnostic_generation = 0
        self.load_draft(self.initial)
        self._watchers = [
            self.param.watch(self._refresh_surface_labels,
                             ["show_surface_labels", "surface_label_method"]),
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
        self.cancel_bounded_diagnostics(silent=True)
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
            surface_label_method=_surface_label_method(self.surface_label_method),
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
            self.surface_label_method = _surface_label_method_label(config.surface_label_method)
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
            self._clear_diagnostics()
        finally:
            self.is_rendering = False

    def refresh(self) -> None:
        """Re-render the committed view without applying draft control edits."""
        self.is_rendering = True
        try:
            self._raw_result = self.viewer.render()
            self._apply_filter()
            self.status_text = status_text(self._raw_result)
            self._clear_diagnostics()
        except (RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "Render failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def _refresh_surface_labels(self, *events) -> None:
        """Surface labelling is a presentation choice, not a draft edit.

        Watching two parameters means a batched change delivers one event per
        parameter, so the current values are read from the session rather than
        from the events.
        """
        if self._loading_draft:
            return
        method = _surface_label_method(self.surface_label_method)
        self.viewer.state.show_surface_labels = bool(self.show_surface_labels)
        self.viewer.state.surface_label_method = method
        self.committed_config = replace(
            self.committed_config,
            show_surface_labels=bool(self.show_surface_labels),
            surface_label_method=method)

        # This control changes presentation only. Reuse the exact cached grid
        # behind the committed render instead of allocating and sampling a new
        # million-pixel grid. Surface attribution is cached on that grid too,
        # so off/on toggles after the first result are immediate.
        raw = self._raw_result
        grid = (self.viewer.render_service.cache.get(raw.grid_ref)
                if raw is not None and raw.grid_ref else None)
        if raw is None or grid is None:
            self.refresh()
            return
        self.is_rendering = True
        try:
            started = perf_counter()
            config = self.committed_config
            labels = _grid_labels(
                self.viewer.model, grid, config.label_by,
                config.label_min_pixels,
                config.show_surface_labels and config.show_contours,
                _surface_label_boundary_by(config.line_by, config.color_by),
                config.surface_label_method)
            elapsed = perf_counter() - started
            stats = replace(
                raw.stats, labels_s=elapsed,
                elapsed_s=raw.stats.elapsed_s + elapsed)
            self._raw_result = replace(raw, labels=labels, stats=stats)
            self._apply_filter()
            self.status_text = status_text(self._raw_result)
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "Surface labels failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def reset(self) -> None:
        self.load_draft(self.initial)
        self.apply()

    def run_bounded_diagnostics(self) -> None:
        """Refine the displayed slice and publish bounded diagnostic evidence.

        This is deliberately an explicit command: a normal render samples only
        ownership, whereas the fast grid and exact tile refinement can be
        substantial on imported models.  Gaps are left inconclusive here
        because a viewport is not proof that material is required there.
        """
        work = self._diagnostic_work()
        if work is None:
            return
        self.is_rendering = True
        try:
            result = self._compute_bounded_diagnostics(*work)
            self._publish_bounded_diagnostics(*result)
        except KeyboardInterrupt:
            self._clear_diagnostics()
            self.status_text = "Bounded diagnostics cancelled."
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            self._clear_diagnostics()
            self.status_text = "Bounded diagnostics failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def set_diagnostic_dispatcher(self, dispatcher) -> None:
        """Install a document-thread delivery function owned by the Panel view."""
        self._diagnostic_dispatcher = dispatcher

    def start_bounded_diagnostics(self) -> None:
        """Run bounded diagnostics in a worker when a Panel document supports it."""
        if self.diagnostic_running:
            return
        work = self._diagnostic_work()
        if work is None:
            return
        dispatcher = self._diagnostic_dispatcher
        if dispatcher is None:
            self.run_bounded_diagnostics()
            return
        self._diagnostic_generation += 1
        generation = self._diagnostic_generation
        self.diagnostic_running = True
        self.is_rendering = True
        self.status_text = "Bounded diagnostics running…"

        def worker():
            try:
                payload = ("completed", self._compute_bounded_diagnostics(*work))
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except (KeyError, RuntimeError, TypeError, ValueError) as exc:
                payload = ("failed", str(exc))
            dispatcher(lambda: self._finish_bounded_diagnostics(generation, payload))

        Thread(target=worker, name="aleathor-bounded-diagnostics", daemon=True).start()

    def cancel_bounded_diagnostics(self, *, silent: bool = False) -> None:
        """Request cancellation of the active cooperative native diagnostic call."""
        if not self.diagnostic_running:
            return
        self._diagnostic_generation += 1
        try:
            self.viewer.model._ensure_sys()
            self.viewer.model._sys.request_interrupt()
        except (AttributeError, RuntimeError):
            pass
        self.diagnostic_running = False
        self.is_rendering = False
        if not silent:
            self.status_text = "Cancelling bounded diagnostics…"

    def _finish_bounded_diagnostics(self, generation, payload) -> None:
        if self._closed:
            return
        if generation != self._diagnostic_generation:
            # A cancellation advances the generation before signalling native
            # work. Once that worker returns, acknowledge it only if another
            # run has not already started; stale completion must not touch a
            # newer run's result or status.
            if not self.diagnostic_running:
                self.status_text = "Bounded diagnostics cancelled."
            return
        self.diagnostic_running = False
        self.is_rendering = False
        state, value = payload
        if state == "completed":
            self._publish_bounded_diagnostics(*value)
        elif state == "cancelled":
            self._clear_diagnostics()
            self.status_text = "Bounded diagnostics cancelled."
        else:
            self._clear_diagnostics()
            self.status_text = "Bounded diagnostics failed: {}".format(value)

    def _finish_deep_scan(self, generation, payload) -> None:
        if self._closed:
            return
        if generation != self._diagnostic_generation:
            if not self.diagnostic_running:
                self.status_text = "Deep scan cancelled."
            return
        self.diagnostic_running = False
        self.is_rendering = False
        state, value = payload
        if state == "completed":
            self._publish_deep_diagnostics(*value)
        elif state == "cancelled":
            self.status_text = "Deep scan cancelled."
        else:
            self.status_text = "Deep scan failed: {}".format(value)

    def _diagnostic_work(self):
        raw = self._raw_result
        if raw is None:
            self.status_text = "Render a slice before running diagnostics."
            return None
        config = self._current_config()
        return (config, self._diagnostic_resolution(raw.stats.resolution),
                int(self.diagnostic_max_tiles), int(self.diagnostic_max_components),
                self._diagnostic_required_domain(config))

    def _compute_bounded_diagnostics(self, config, resolution, max_tiles,
                                     max_components, required_domain):
        grid = self._diagnostic_fast_grid(config, resolution)
        refined = self.viewer.model.slice.refine_tile_coverage(grid, max_tiles=max_tiles)
        report = self.viewer.model.slice.diagnostic_components(
            refined, max_components=max_components, required_domain=required_domain)
        transitions = self._compute_transition_diagnostics(config, max_components)
        return refined, report, resolution, transitions

    def _compute_transition_diagnostics(self, config, max_components):
        """Run the finite, diagnostic-only critical-boundary screen."""
        plane = config.plane
        ray_count = int(self.diagnostic_transition_rays)
        span = min(abs(config.bounds[1] - config.bounds[0]),
                   abs(config.bounds[3] - config.bounds[2]))
        kwargs = dict(
            bounds=config.bounds,
            horizontal_rays=ray_count, vertical_rays=ray_count,
            max_rays=2 * ray_count, max_events=4096,
            max_events_per_ray=256, max_findings=128,
            max_components=max(1, int(max_components)),
            max_output_bytes=2 * 1024 * 1024,
            max_scratch_bytes=4 * 1024 * 1024,
            max_coverage_fallbacks=128, max_coverage_hits=64,
            coverage_uniform_probes_per_ray=8,
            coverage_probe_selected_intervals=True,
            max_coverage_probes=256, max_coverage_findings=128,
            max_coverage_components=max(1, int(max_components)),
            max_component_links=128, enable_critical_refinement=True,
            max_refinement_frontiers=16,
            max_critical_tiles=int(self.diagnostic_max_critical_tiles),
            max_critical_tile_sources=32,
            max_critical_scratch_bytes=int(self.diagnostic_critical_scratch_bytes),
            max_curves_per_tile=int(self.diagnostic_max_curves_per_tile),
            max_critical_points=512, max_critical_probes=1024,
            max_critical_findings=128, max_curve_pairs=8192,
            max_critical_sector_witnesses=2048,
            critical_tile_padding=0.1 * span,
            critical_probe_radius=5e-4 * span,
        )
        if plane.axis is not None:
            return self.viewer.model.analysis.screen_slice_transitions(
                axis=plane.axis, value=plane.value, **kwargs)
        return self.viewer.model.analysis.screen_slice_transitions(
            origin=plane.origin, normal=plane.normal, up=plane.up, **kwargs)

    def _compute_deep_diagnostics(self, config, resolution, max_tiles,
                                  max_components, required_domain, *, exact_local):
        if not exact_local:
            refined, report, resolution, _transitions = self._compute_bounded_diagnostics(
                config, resolution, max_tiles, max_components, required_domain)
            return refined, report, resolution
        plane = config.plane
        kwargs = dict(bounds=config.bounds, resolution=resolution,
                      universe_depth=config.universe_depth,
                      max_pixels=int(self.diagnostic_deep_max_pixels),
                      max_scratch_bytes=int(self.diagnostic_deep_max_scratch_bytes),
                      max_workers=int(self.diagnostic_deep_max_workers),
                      max_components=max_components, required_domain=required_domain)
        if plane.axis is not None:
            findings = self.viewer.model.slice.local_coverage_components(
                axis=plane.axis, value=plane.value, **kwargs)
        else:
            findings = self.viewer.model.slice.local_coverage_components(
                origin=plane.origin, normal=plane.normal, up=plane.up, **kwargs)
        return findings["grid"], findings["report"], resolution

    def _publish_bounded_diagnostics(self, refined, report, resolution,
                                     transitions) -> None:
        self.diagnostic_grid = refined
        self.diagnostic_report = report
        self.transition_diagnostic_report = transitions
        self.diagnostic_critical_confirmation = None
        self.deep_diagnostic_grid = None
        self.deep_diagnostic_report = None
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = -1
        self.diagnostic_selected_bounds = None
        self.diagnostic_detail_text = diagnostic_component_text(None)
        components = report["published_component_count"]
        confirmed = sum(str(item["evidence_level"]).startswith("confirmed")
                        for item in report["components"])
        critical_count = len(transitions.get("critical_findings", ()))
        critical_suffix = ("; critical incomplete ({})".format(
            transitions.get("critical_stop_reason", "unknown"))
            if not transitions.get("critical_complete", False) else "")
        self.status_text = (
            "Bounded diagnostics: {} component(s), {} confirmed, {} critical "
            "boundary finding(s), {} provisional pixel(s), fast grid {} × {}{}{}."
            .format(components, confirmed, critical_count,
                    report["provisional_pixels"], *resolution,
                    "; coverage incomplete" if report["incomplete"] else "",
                    critical_suffix))

    def _publish_deep_diagnostics(self, refined, report, resolution) -> None:
        self.deep_diagnostic_grid = refined
        self.deep_diagnostic_report = report
        self.diagnostic_detail_text = (
            "Deep scan completed for the selected component bounds. The viewport "
            "diagnostic remains available separately.")
        self.status_text = (
            "Deep scan: {} component(s), {} provisional pixel(s), local grid {} × {}{}."
            .format(report["published_component_count"], report["provisional_pixels"],
                    *resolution, "; incomplete" if report["incomplete"] else ""))

    def clear_bounded_diagnostics(self) -> None:
        """Remove diagnostic overlays without changing the committed render."""
        self._clear_diagnostics()
        self.status_text = "Bounded diagnostic overlays cleared."

    def select_diagnostic_component(self, index: int, *, deep: bool = False) -> None:
        """Publish details for one already-bounded component witness."""
        report = self.deep_diagnostic_report if deep else self.diagnostic_report
        components = report.get("components", ()) if report is not None else ()
        if index < 0 or index >= len(components):
            return
        if not deep:
            self.diagnostic_selected_component_index = index
            self.diagnostic_selected_critical_index = -1
            self.diagnostic_critical_confirmation = None
            self.diagnostic_selected_bounds = None
        self.diagnostic_detail_text = diagnostic_component_text(components[index])

    def select_critical_finding(self, index: int) -> None:
        """Publish exact transition evidence for one critical boundary marker."""
        report = self.transition_diagnostic_report
        findings = report.get("critical_findings", ()) if report is not None else ()
        if index < 0 or index >= len(findings):
            return
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = index
        self.diagnostic_selected_bounds = None
        self.diagnostic_critical_confirmation = None
        self.diagnostic_detail_text = critical_finding_text(
            self._critical_finding_with_context(index))

    def rerun_selected_critical_finding(self) -> None:
        """Reclassify one retained universe-local transition witness."""
        report = self.transition_diagnostic_report
        findings = report.get("critical_findings", ()) if report is not None else ()
        index = self.diagnostic_selected_critical_index
        if index < 0 or index >= len(findings):
            self.status_text = "Select a critical boundary finding before rechecking it."
            return
        finding = self._critical_finding_with_context(index)
        required = ("universe_id", "current_cell_id", "primary_surface_id",
                    "point", "direction")
        if any(finding.get(name) is None for name in required):
            self.status_text = "Selected finding lacks its focused transition witness."
            return
        self.is_rendering = True
        try:
            confirmation = self.viewer.model.analysis.check_transition(
                universe=int(finding["universe_id"]),
                current_cell=int(finding["current_cell_id"]),
                surface=int(finding["primary_surface_id"]),
                point=tuple(finding["point"]), direction=tuple(finding["direction"]),
                probe_distance=float(finding.get("probe_distance", 0.0)),
                max_coverage_hits=64)
            self.diagnostic_critical_confirmation = confirmation
            self.diagnostic_detail_text = critical_finding_text(
                finding, confirmation=confirmation)
            self.status_text = "Focused transition check: {} · {} · {}.".format(
                confirmation["kind"],
                "stable" if confirmation.get("stable", False) else "unstable",
                "complete" if confirmation.get("complete", False) else "incomplete")
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "Focused transition check failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def _critical_finding_with_context(self, index: int):
        """Attach exact repetition and native tile-source links for display."""
        report = self.transition_diagnostic_report or {}
        findings = report.get("critical_findings", ())
        finding = dict(findings[index])
        identity = critical_finding_identity(finding)
        finding["matching_finding_indices"] = [
            other_index for other_index, other in enumerate(findings)
            if critical_finding_identity(other) == identity]
        tile_index = int(finding.get("tile_index", -1))
        tiles = report.get("critical_tiles", ())
        finding["tile_sources"] = (
            list(tiles[tile_index].get("sources", ()))
            if 0 <= tile_index < len(tiles) else [])
        return finding

    def select_diagnostic_region(self, bounds) -> None:
        """Select one provisional tile as a bounded local deep-scan target."""
        if len(bounds) != 4:
            return
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = -1
        self.diagnostic_critical_confirmation = None
        self.diagnostic_selected_bounds = tuple(float(value) for value in bounds)
        self.diagnostic_detail_text = (
            "**Provisional tile selected**  \n"
            "Run a deep scan to resolve this bounded local region. It was omitted "
            "from the viewport refinement budget and is not clean evidence.")

    def start_deep_scan_selected_component(self) -> None:
        """Run a higher-density bounded scan only around the selected component."""
        if self.diagnostic_running:
            return
        report, grid = self.diagnostic_report, self.diagnostic_grid
        index = self.diagnostic_selected_component_index
        selected_bounds = self.diagnostic_selected_bounds
        components = report.get("components", ()) if report is not None else ()
        if grid is None or (index < 0 and selected_bounds is None):
            self.status_text = "Select a diagnostic component or provisional tile before deep scanning."
            return
        config = self._current_config()
        bounds = (self._component_bounds(components[index], grid)
                  if 0 <= index < len(components) else selected_bounds)
        local_config = replace(config, bounds=bounds)
        resolution = self._local_diagnostic_resolution(
            bounds, int(self.diagnostic_deep_max_pixels))
        work = (local_config, resolution, int(self.diagnostic_deep_max_tiles),
                int(self.diagnostic_max_components), self._diagnostic_required_domain(config))
        dispatcher = self._diagnostic_dispatcher
        if dispatcher is None:
            self.is_rendering = True
            try:
                self._publish_deep_diagnostics(*self._compute_deep_diagnostics(
                    *work, exact_local=self.diagnostic_deep_mode == "Exact local coverage"))
            except KeyboardInterrupt:
                self.status_text = "Deep scan cancelled."
            except (KeyError, RuntimeError, TypeError, ValueError) as exc:
                self.status_text = "Deep scan failed: {}".format(exc)
            finally:
                self.is_rendering = False
            return
        self._diagnostic_generation += 1
        generation = self._diagnostic_generation
        self.diagnostic_running = True
        self.is_rendering = True
        self.status_text = "Deep scan running in selected component bounds…"

        def worker():
            try:
                payload = ("completed", self._compute_deep_diagnostics(
                    *work, exact_local=self.diagnostic_deep_mode == "Exact local coverage"))
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except (KeyError, RuntimeError, TypeError, ValueError) as exc:
                payload = ("failed", str(exc))
            dispatcher(lambda: self._finish_deep_scan(generation, payload))

        Thread(target=worker, name="aleathor-deep-diagnostics", daemon=True).start()

    def _component_bounds(self, component, grid):
        u0, u1, v0, v1, nu, nv = self._grid_coordinates(grid)
        min_x, max_x, min_y, max_y = component["pixel_bounds"]
        min_x, max_x = max(0, min_x - 2), min(nu - 1, max_x + 2)
        min_y, max_y = max(0, min_y - 2), min(nv - 1, max_y + 2)
        return (u0 + min_x * (u1 - u0) / nu,
                u0 + (max_x + 1) * (u1 - u0) / nu,
                v0 + min_y * (v1 - v0) / nv,
                v0 + (max_y + 1) * (v1 - v0) / nv)

    @staticmethod
    def _local_diagnostic_resolution(bounds, maximum):
        u_span, v_span = abs(bounds[1] - bounds[0]), abs(bounds[3] - bounds[2])
        if u_span == 0.0 or v_span == 0.0:
            raise ValueError("selected component has empty local bounds")
        scale = math.sqrt(maximum / (u_span * v_span))
        return max(1, int(u_span * scale)), max(1, int(v_span * scale))

    @staticmethod
    def _grid_coordinates(grid):
        if "u_min" in grid:
            return (float(grid["u_min"]), float(grid["u_max"]),
                    float(grid["v_min"]), float(grid["v_max"]),
                    int(grid["nu"]), int(grid["nv"]))
        normal = tuple(grid["normal"])
        fields = (("x_min", "x_max", "y_min", "y_max", "nx", "ny"),
                  ("x_min", "x_max", "z_min", "z_max", "nx", "nz"),
                  ("y_min", "y_max", "z_min", "z_max", "ny", "nz"))
        normals = ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
        for expected, keys in zip(normals, fields):
            if normal == expected:
                return tuple(float(grid[key]) if index < 4 else int(grid[key])
                             for index, key in enumerate(keys))
        raise ValueError("diagnostic grid is missing slice-coordinate bounds")

    def _diagnostic_fast_grid(self, config: ViewConfig, resolution):
        """Sample exactly the committed plane at the displayed resolution."""
        return self._diagnostic_grid(config, resolution, error_mode="fast")

    def _diagnostic_grid(self, config: ViewConfig, resolution, *, error_mode: str):
        """Sample exactly the committed plane using a bounded diagnostic mode."""
        plane = config.plane
        if plane.axis is not None:
            return self.viewer.model.slice.grid(
                axis=plane.axis, value=plane.value, bounds=config.bounds,
                resolution=resolution, universe_depth=config.universe_depth,
                error_mode=error_mode)
        return self.viewer.model.slice.grid(
            origin=plane.origin, normal=plane.normal, up=plane.up,
            bounds=config.bounds, resolution=resolution,
            universe_depth=config.universe_depth, error_mode=error_mode)

    def _diagnostic_resolution(self, display_resolution):
        """Cap fast diagnostic sampling without changing the displayed image."""
        width, height = (max(1, int(value)) for value in display_resolution)
        maximum = int(self.diagnostic_max_pixels)
        pixels = width * height
        if pixels <= maximum:
            return width, height
        scale = math.sqrt(maximum / pixels)
        return max(1, int(width * scale)), max(1, int(height * scale))

    def _diagnostic_required_domain(self, config: ViewConfig):
        """Return an explicitly declared domain; never infer one from a view."""
        if self.diagnostic_required_domain == "Displayed viewport is required":
            return config.bounds
        if self.diagnostic_required_domain == "Custom U/V domain is required":
            return (float(self.diagnostic_domain_u_min),
                    float(self.diagnostic_domain_u_max),
                    float(self.diagnostic_domain_v_min),
                    float(self.diagnostic_domain_v_max))
        return None

    def _clear_diagnostics(self) -> None:
        self.diagnostic_grid = None
        self.diagnostic_report = None
        self.transition_diagnostic_report = None
        self.diagnostic_critical_confirmation = None
        self.deep_diagnostic_grid = None
        self.deep_diagnostic_report = None
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = -1
        self.diagnostic_selected_bounds = None
        self.diagnostic_detail_text = diagnostic_component_text(None)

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
        self._clear_diagnostics()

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


_SURFACE_LABEL_METHOD_LABELS = {
    "Analytical curves": "curves",
    "Bounded sparse": "sparse",
    "Traced boundaries": "boundary",
}


def _surface_label_method(label: str) -> str:
    return _SURFACE_LABEL_METHOD_LABELS.get(label, "curves")


def _surface_label_method_label(method: str) -> str:
    for label, value in _SURFACE_LABEL_METHOD_LABELS.items():
        if value == method:
            return label
    return "Analytical curves"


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
