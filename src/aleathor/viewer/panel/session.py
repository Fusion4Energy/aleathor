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

from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from threading import Thread
from typing import List, Tuple

import param

from ...diagnostics import slice_diagnostic_certification
from ..config import FilterConfig, ViewConfig
from ..investigation import (DiagnosticCheckRecord, DiagnosticFollowUpRecord,
                             same_diagnostic_plane)
from ..investigation_evidence import (diagnostic_snapshot,
                                      native_slice_snapshot)
from ..plane import SlicePlane
from ..render import (effective_sample_resolution, _grid_labels,
                      _surface_label_boundary_by)
from ..viewport import Viewport2D
from .config_io import load_view_config, read_json, save_view_config, write_json
from .export import (export_png, export_selection_csv, filename_with_suffix,
                     png_resolution)
from .filtering import apply_filter
from .geometry import (Bounds, axis_rotation_angle_from_points,
                       axis_rotation_plane, constrain_aspect)
from .presentation import (catalog_detail, critical_finding_cards_text,
                           critical_finding_copy_text, diagnostic_component_text,
                           diagnostic_component_explanation_text,
                           critical_finding_groups, critical_finding_identity,
                           critical_finding_explanation_text,
                           diagnostic_display_label,
                           diagnostic_result_catalog,
                           diagnostic_row_contains, diagnostic_summary_text,
                           investigation_summary_text,
                           mcnp_cell_card, mcnp_surface_card, selection_text,
                           status_text)


def _model_universe_depths(model) -> Tuple[int, ...]:
    """Return leaf plus every concrete placement depth in the model."""
    try:
        model._ensure_sys()
        stats = model._sys.query_acceleration_stats()
        maximum = max(0, int(stats["hier_max_placement_depth"]))
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        maximum = 0
    return (-1,) + tuple(range(maximum + 1))


def _worker_failure_text(error: Exception) -> str:
    """Keep otherwise-empty failures, such as MemoryError, actionable."""
    detail = str(error).strip()
    return detail or type(error).__name__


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
    center_x = param.Number(default=0.0)
    center_y = param.Number(default=0.0)
    center_z = param.Number(default=0.0)
    extent_u = param.Number(default=20.0, bounds=(0, None))
    extent_v = param.Number(default=20.0, bounds=(0, None))
    color_by = param.Selector(
        default="material", objects=[
            "cell", "material", "density", "universe",
            "importance:neutron", "importance:photon", "importance:electron"])
    line_by = param.Selector(default="cell", objects=["cell", "material", "universe", "fill"])
    universe_depth = param.Selector(default=-1, objects=[-1, 0])
    render_method = param.Selector(default="Grid", objects=["Grid", "Ray trace"])
    plot_size_mode = param.Selector(
        default="Fill available width",
        objects=["Fill available width", "Fixed width"])
    plot_width = param.Integer(default=900, bounds=(320, 4000))
    # Grid sampling is intentionally square in the Panel display.  The
    # canonical ViewConfig still retains two dimensions for API compatibility.
    grid_resolution = param.Integer(default=1000, bounds=(1, None))
    grid_width = param.Integer(default=1000, bounds=(1, None))
    grid_height = param.Integer(default=1000, bounds=(1, None))
    ray_rows = param.Integer(default=200, bounds=(1, None))
    ray_max_segments = param.Integer(default=0, bounds=(0, None))
    ray_validation = param.Selector(default="None", objects=["None", "Fast bidirectional (experimental)"])
    diagnostic_quality = param.Selector(
        default="Fast", objects=["Fast", "Balanced", "Thorough"])
    diagnostic_occurrence_discovery = param.Selector(
        default="Sampled discovery (current)",
        objects=["Sampled discovery (current)",
                 "Exhaustive discovery (experimental)"])
    diagnostic_finding_filter = param.Selector(
        default="All",
        objects=["All", "Gaps", "Overlaps", "Transitions"])
    diagnostic_result_sort = param.Selector(
        default="Severity",
        objects=["Severity", "Verification state", "Discovery order",
                 "Universe and cells"])
    diagnostic_max_results = param.Integer(default=100, bounds=(1, 1000))
    diagnostic_retained_grid_bytes = param.Integer(
        default=64 * 1024 * 1024, bounds=(0, None))
    diagnostic_max_tiles = param.Integer(default=256, bounds=(1, None))
    diagnostic_max_components = param.Integer(default=2048, bounds=(1, None))
    diagnostic_transition_rays = param.Integer(default=512, bounds=(1, None))
    diagnostic_max_critical_tiles = param.Integer(default=0, bounds=(0, None))
    diagnostic_verification_batches = param.Integer(default=0, bounds=(0, None))
    diagnostic_critical_tile_span = param.Number(
        default=1.0, bounds=(1e-12, None))
    diagnostic_arrangement_tile_span = param.Number(
        default=10.0, bounds=(1e-12, None))
    diagnostic_relative_distance_tolerance = param.Number(
        default=1e-6, bounds=(0.0, None))
    diagnostic_arrangement_batches = param.Integer(default=0, bounds=(0, None))
    diagnostic_arrangement_subdivision_depth = param.Integer(
        default=4, bounds=(0, 12))
    diagnostic_max_curves_per_tile = param.Integer(default=1024, bounds=(1, None))
    diagnostic_max_exhaustive_occurrence_hits = param.Integer(
        default=256, bounds=(1, None))
    diagnostic_critical_scratch_bytes = param.Integer(
        default=16 * 1024 * 1024, bounds=(1, None))
    diagnostic_max_workers = param.Integer(default=0, bounds=(0, None))
    diagnostic_parallel_scratch_bytes = param.Integer(
        default=320 * 1024 * 1024, bounds=(1, None))
    diagnostic_max_pixels = param.Integer(default=65_536, bounds=(1, None))
    diagnostic_deep_max_pixels = param.Integer(default=262_144, bounds=(1, None))
    diagnostic_deep_max_scratch_bytes = param.Integer(default=16 * 1024 * 1024,
                                                       bounds=(1, None))
    diagnostic_deep_max_workers = param.Integer(default=0, bounds=(0, None))
    diagnostic_deep_max_tiles = param.Integer(default=256, bounds=(1, None))
    diagnostic_deep_mode = param.Selector(
        default="Path-conditioned tile refinement",
        objects=["Path-conditioned tile refinement", "Exact local coverage"])
    diagnostic_required_domain = param.Selector(
        default="Displayed viewport is required",
        objects=["No required domain (gaps inconclusive)",
                 "Displayed viewport is required", "Custom U/V domain is required"])
    diagnostic_domain_u_min = param.Number(default=-10.0)
    diagnostic_domain_u_max = param.Number(default=10.0)
    diagnostic_domain_v_min = param.Number(default=-10.0)
    diagnostic_domain_v_max = param.Number(default=10.0)
    diagnostic_export_filename = param.String(
        default="geometry_diagnostics.json")
    verified_slice_export_filename = param.String(
        default="geometry_verified_slice.json")
    diagnostic_checkpoint_filename = param.String(
        default="geometry_arrangement_checkpoint.json")
    diagnostic_checkpoint_autosave_seconds = param.Number(
        default=30.0, bounds=(1.0, None))
    label_by = param.Selector(default="none", objects=["none", "cell", "material"])
    label_min_pixels = param.Integer(default=100, bounds=(0, None))
    show_surface_labels = param.Boolean(default=False)
    surface_label_method = param.Selector(
        default="Fast (bounded sparse)",
        objects=["Fast (bounded sparse)", "Analytical curves", "Traced boundaries"])
    label_font_size = param.Integer(default=10, bounds=(1, 72))
    collect_points = param.Boolean(default=False)
    slice_step = param.Number(default=1.0, bounds=(0, None))
    export_filename = param.String(default="slice.png")
    export_size_mode = param.Selector(default="Maximum dimension", objects=["Maximum dimension", "Exact size"])
    export_max_dimension = param.Integer(default=3000, bounds=(1, None))
    export_width = param.Integer(default=3000, bounds=(1, None))
    export_height = param.Integer(default=3000, bounds=(1, None))
    export_metadata = param.Boolean(default=True)
    export_diagnostic_overlays = param.Boolean(default=False)
    diagnostic_overlays_visible = param.Boolean(default=True)
    diagnostic_advanced_visible = param.Boolean(default=False)
    diagnostic_unchecked_visible = param.Boolean(default=False)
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
    investigation_snapshot = param.Parameter(default=None, precedence=-1)
    verified_slice_report = param.Parameter(default=None, precedence=-1)
    verified_slice_running = param.Boolean(default=False, precedence=-1)
    verified_slice_page_running = param.Boolean(default=False, precedence=-1)
    verified_slice_status = param.String(default="No verified slice scan.", precedence=-1)
    diagnostic_critical_confirmation = param.Parameter(default=None, precedence=-1)
    deep_diagnostic_report = param.Parameter(default=None, precedence=-1)
    deep_diagnostic_grid = param.Parameter(default=None, precedence=-1)
    diagnostic_selected_component_index = param.Integer(default=-1, precedence=-1)
    diagnostic_selected_critical_index = param.Integer(default=-1, precedence=-1)
    diagnostic_selected_native_kind = param.String(default="", precedence=-1)
    diagnostic_selected_bounds = param.Parameter(default=None, precedence=-1)
    diagnostic_focus_bounds = param.Parameter(default=None, precedence=-1)
    diagnostic_focus_revision = param.Integer(default=0, precedence=-1)
    diagnostic_detail_text = param.String(
        default="Click a finding marker or boundary to inspect its evidence.")
    diagnostic_selected_evidence_text = param.String(default="", precedence=-1)
    diagnostic_selected_cards_text = param.String(default="", precedence=-1)
    diagnostic_summary_text = param.String(
        default="Choose what the area must cover, then select **Check area**.")
    is_rendering = param.Boolean(default=False, precedence=-1)
    diagnostic_running = param.Boolean(default=False, precedence=-1)
    diagnostic_execution_state = param.Selector(
        default="idle",
        objects=["idle", "ready", "running", "pausing", "paused", "completed",
                 "stopped", "failed"], precedence=-1)
    diagnostic_stale = param.Boolean(default=False, precedence=-1)
    diagnostic_active_check_id = param.String(default="", precedence=-1)
    diagnostic_check_revision = param.Integer(default=0, precedence=-1)
    diagnostic_navigator_text = param.String(default="", precedence=-1)
    diagnostic_review_status = param.Selector(
        default="Unreviewed",
        objects=["Unreviewed", "Reviewed", "Needs investigation"],
        precedence=-1)
    diagnostic_followup_text = param.String(default="", precedence=-1)
    diagnostic_workspace_filename = param.String(
        default="geometry_investigation.json")
    investigation_export_filename = param.String(
        default="geometry_investigation")
    can_go_back = param.Boolean(default=False, precedence=-1)
    can_go_forward = param.Boolean(default=False, precedence=-1)
    picking_plane_point = param.Integer(default=0, bounds=(0, 3), precedence=-1)
    picking_view_center = param.Boolean(default=False, precedence=-1)

    def __init__(self, viewer, **params):
        super().__init__(**params)
        self.viewer = viewer
        self.performance_profiler = viewer.performance_profiler
        depths = _model_universe_depths(viewer.model)
        self.param.universe_depth.objects = list(depths)
        if viewer.state.universe_depth not in depths:
            viewer.state.universe_depth = -1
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
        self._verified_slice_scan = None
        self._verified_slice_config = None
        self._verified_slice_revision = None
        self._verified_slice_generation = 0
        self._verified_slice_attempted = set()
        self._verified_slice_batch_size = 1
        self._diagnostic_generation = 0
        self._diagnostic_cancel_requested = False
        self._arrangement_run = None
        self._render_generation = 0
        self._render_cancel_requested = False
        self._render_running = False
        self._active_render_config = None
        self._active_render_kind = None
        self._pending_navigation = None
        self._result_repositions_view = True
        self._browser_navigation_token = ""
        self._result_navigation_token = ""
        self._result_operation = "initial"
        self._arrangement_checkpoint_armed = False
        self._arrangement_autosave_error = None
        self._automatic_checkpoint_filename = None
        self._arrangement_checkpoint_name_error = None
        self._diagnostic_geometry_revision = None
        self._verified_slice_check_id = None
        self.diagnostic_checks = []
        self._diagnostic_check_sequence = 0
        self._diagnostic_followup_sequence = 0
        self._removed_diagnostic_checks = []
        self._diagnostic_hidden_explicitly = False
        self._pending_diagnostic_focus = None
        self._render_geometry_revision = self._current_geometry_revision()
        add_revision_listener = getattr(
            self.viewer.model, "_add_geometry_revision_listener", None)
        self._geometry_revision_listener = (
            add_revision_listener(self._on_model_geometry_changed)
            if callable(add_revision_listener) else None)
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
        self.clear_verified_slice_scan()
        self._pending_navigation = None
        self.cancel_bounded_diagnostics(silent=True)
        if self._render_running:
            self._render_cancel_requested = True
            try:
                self.viewer.model._sys.request_interrupt()
            except (AttributeError, RuntimeError):
                pass
        remove_revision_listener = getattr(
            self.viewer.model, "_remove_geometry_revision_listener", None)
        if (self._geometry_revision_listener is not None and
                callable(remove_revision_listener)):
            remove_revision_listener(self._geometry_revision_listener)
        self._geometry_revision_listener = None
        for watcher in self._watchers:
            self.param.unwatch(watcher)
        self._watchers.clear()

    def _current_geometry_revision(self) -> int:
        return int(getattr(self.viewer.model, "geometry_revision", 0))

    def _diagnostics_are_stale(self) -> bool:
        revision = self._diagnostic_geometry_revision
        return bool(self.diagnostic_stale or (
            revision is not None and revision != self._current_geometry_revision()))

    def diagnostic_check_choices(self):
        """Return display labels mapped to stable retained check identifiers."""
        choices = {"Current view (unchecked)": ""}
        for check in reversed(self.diagnostic_checks):
            plane = check.config.plane
            if plane.axis is not None:
                location = "{} = {:.6g}".format(
                    plane.axis.upper(), plane.value)
            else:
                location = "Arbitrary plane at ({:.4g}, {:.4g}, {:.4g})".format(
                    *plane.origin)
            catalog = diagnostic_result_catalog(
                check.diagnostic_report, check.transition_report,
                maximum=1_000_000,
                investigation_snapshot=check.investigation_snapshot)
            count = catalog["total"]
            suffix = " · old geometry" if check.stale else ""
            if check.execution_state in {"running", "pausing", "paused",
                                         "stopped"}:
                suffix += " · {}".format(
                    check.execution_state.replace("_", " "))
            if check.heavy_data_evicted:
                suffix += " · compact evidence"
            discovery = (check.resolved_policy or {}).get(
                "occurrence_discovery", "sampled")
            if discovery == "exhaustive":
                suffix += " · exhaustive discovery"
            if check.parent_check_id is not None:
                parent = next((item for item in self.diagnostic_checks
                               if item.check_id == check.parent_check_id), None)
                suffix += " · child of check {}".format(
                    parent.sequence if parent is not None else "?")
            choices["Check {} · {} · {} related finding(s){}".format(
                check.sequence, location, count, suffix)] = check.check_id
        return choices

    def _active_diagnostic_check(self):
        identifier = self.diagnostic_active_check_id
        return next((item for item in self.diagnostic_checks
                     if item.check_id == identifier), None)

    def _touch_diagnostic_checks(self) -> None:
        self.diagnostic_check_revision += 1

    @staticmethod
    def _grid_storage_bytes(value, seen=None) -> int:
        """Estimate retained native/NumPy grid payload without double counting."""
        if value is None:
            return 0
        seen = set() if seen is None else seen
        identifier = id(value)
        if identifier in seen:
            return 0
        seen.add(identifier)
        if isinstance(value, dict):
            return sum(SliceSession._grid_storage_bytes(item, seen)
                       for item in value.values())
        if isinstance(value, (list, tuple)):
            return sum(SliceSession._grid_storage_bytes(item, seen)
                       for item in value)
        nbytes = getattr(value, "nbytes", None)
        if nbytes is not None:
            try:
                return max(0, int(nbytes))
            except (TypeError, ValueError):
                return 0
        return 0

    @staticmethod
    def _compact_diagnostic_grid(grid):
        """Retain coordinates needed for finding focus after raster eviction."""
        if not isinstance(grid, dict):
            return None
        keys = {
            "u_min", "u_max", "v_min", "v_max", "nu", "nv", "normal",
            "x_min", "x_max", "y_min", "y_max", "z_min", "z_max",
            "nx", "ny", "nz",
        }
        return {key: value for key, value in grid.items() if key in keys}

    def _enforce_diagnostic_grid_budget(self) -> None:
        """Evict old raster arrays while keeping their compact finding records."""
        maximum = int(self.diagnostic_retained_grid_bytes)
        seen = set()
        retained = sum(
            self._grid_storage_bytes(check.diagnostic_grid, seen) +
            self._grid_storage_bytes(check.deep_grid, seen)
            for check in self.diagnostic_checks)
        if retained <= maximum:
            return
        active = self._active_diagnostic_check()
        changed = False
        for check in self.diagnostic_checks:
            if check is active:
                continue
            if check.diagnostic_grid is not None:
                check.diagnostic_grid = self._compact_diagnostic_grid(
                    check.diagnostic_grid)
                check.heavy_data_evicted = True
                changed = True
            if check.deep_grid is not None:
                check.deep_grid = self._compact_diagnostic_grid(check.deep_grid)
                check.heavy_data_evicted = True
                changed = True
            seen = set()
            retained = sum(
                self._grid_storage_bytes(item.diagnostic_grid, seen) +
                self._grid_storage_bytes(item.deep_grid, seen)
                for item in self.diagnostic_checks)
            if retained <= maximum:
                break
        if changed:
            self._touch_diagnostic_checks()

    def _capture_active_diagnostic_check(self) -> None:
        check = self._active_diagnostic_check()
        if check is None:
            return
        check.diagnostic_grid = self.diagnostic_grid
        check.diagnostic_report = self.diagnostic_report
        check.transition_report = self.transition_diagnostic_report
        check.critical_confirmation = self.diagnostic_critical_confirmation
        check.deep_grid = self.deep_diagnostic_grid
        check.deep_report = self.deep_diagnostic_report
        check.selected_component_index = self.diagnostic_selected_component_index
        check.selected_critical_index = self.diagnostic_selected_critical_index
        check.selected_native_kind = self.diagnostic_selected_native_kind
        check.selected_bounds = self.diagnostic_selected_bounds
        check.detail_text = self.diagnostic_detail_text
        check.evidence_text = self.diagnostic_selected_evidence_text
        check.cards_text = self.diagnostic_selected_cards_text
        check.summary_text = self.diagnostic_summary_text
        if (self.verified_slice_report is not None and
                check.check_id == self._verified_slice_check_id):
            check.native_slice_report = self.verified_slice_report
            check.native_slice_status = self.verified_slice_status
            check.investigation_snapshot = native_slice_snapshot(
                self.verified_slice_report, require_coverage=True)
            self.investigation_snapshot = check.investigation_snapshot
        if (self.diagnostic_report is not None or
                self.transition_diagnostic_report is not None):
            check.investigation_snapshot = diagnostic_snapshot(
                self.diagnostic_report, self.transition_diagnostic_report,
                require_coverage=check.required_domain is not None)
            self.investigation_snapshot = check.investigation_snapshot
        check.stale = bool(
            check.stale or
            check.geometry_revision != self._current_geometry_revision() or
            self._diagnostics_are_stale())
        check.execution_state = self.diagnostic_execution_state

    def _selected_diagnostic_source_index(self):
        if self.diagnostic_selected_component_index >= 0:
            return "coverage", self.diagnostic_selected_component_index
        if self.diagnostic_selected_critical_index >= 0:
            return "critical", self.diagnostic_selected_critical_index
        if self.diagnostic_selected_native_kind:
            return "native", self.diagnostic_selected_native_kind
        return None

    def _diagnostic_finding_key(self, source, index):
        """Build a stable check-local identity independent of list ordering."""
        if source == "coverage":
            components = (self.diagnostic_report or {}).get("components", ())
            if index < 0 or index >= len(components):
                return None
            item = components[index]
            identity = {
                "category": item.get("category"),
                "subtype": item.get("subtype"),
                "evidence_level": item.get("evidence_level"),
                "pixel_bounds": item.get("pixel_bounds"),
                "representative": item.get("representative"),
            }
        elif source == "critical":
            findings = (self.transition_diagnostic_report or {}).get(
                "critical_findings", ())
            if index < 0 or index >= len(findings):
                return None
            identity = critical_finding_identity(findings[index])
        elif source == "native":
            identity = {"kind": str(index)}
        else:
            return None
        encoded = json.dumps(
            _json_safe(identity), sort_keys=True,
            separators=(",", ":")).encode("utf-8")
        return "{}:{}".format(source, hashlib.sha256(encoded).hexdigest()[:20])

    def _selected_diagnostic_finding_key(self):
        selected = self._selected_diagnostic_source_index()
        return (None if selected is None else
                self._diagnostic_finding_key(*selected))

    def _sync_diagnostic_review_and_followups(self) -> None:
        check = self._active_diagnostic_check()
        finding_key = self._selected_diagnostic_finding_key()
        if check is None or finding_key is None:
            self.diagnostic_review_status = "Unreviewed"
            self.diagnostic_followup_text = ""
            return
        self.diagnostic_review_status = check.review_annotations.get(
            finding_key, "Unreviewed")
        followups = [item for item in check.followups
                     if item.finding_key == finding_key]
        children = [item for item in self.diagnostic_checks
                    if item.parent_check_id == check.check_id and
                    item.parent_finding_key == finding_key]
        lines = []
        if followups:
            lines.append("#### Follow-up history")
            lines.extend(
                "- {} — {}".format(item.created_at[:19], item.summary)
                for item in followups)
        if children:
            if not lines:
                lines.append("#### Follow-up history")
            lines.extend(
                "- Check {} — verified local area".format(item.sequence)
                for item in children)
        self.diagnostic_followup_text = "\n".join(lines)

    def set_selected_diagnostic_review(self, status: str) -> None:
        """Annotate one finding without changing its computed evidence."""
        if status not in self.param.diagnostic_review_status.objects:
            raise ValueError("unsupported review status")
        check = self._active_diagnostic_check()
        finding_key = self._selected_diagnostic_finding_key()
        if check is None or finding_key is None:
            self.status_text = "Select a geometry finding before reviewing it."
            return
        if status == "Unreviewed":
            check.review_annotations.pop(finding_key, None)
        else:
            check.review_annotations[finding_key] = status
        self.diagnostic_review_status = status
        self._update_diagnostic_navigator()
        self._touch_diagnostic_checks()
        self.status_text = (
            "Finding marked {}. Computed evidence was not changed."
            .format(status.lower()))

    def _diagnostic_check_settings(self, config):
        """Snapshot settings that define a check and any later continuation."""
        return {
            "quality": str(self.diagnostic_quality),
            "required_domain": self._diagnostic_required_domain(config),
            "resolved_policy": self._transition_diagnostic_policy(config),
            "arrangement_batches": int(self.diagnostic_arrangement_batches),
            "arrangement_tile_span": float(
                self.diagnostic_arrangement_tile_span),
            "arrangement_subdivision_depth": int(
                self.diagnostic_arrangement_subdivision_depth),
        }

    def _new_diagnostic_check(
            self, config, settings=None, *,
            continuation_settings_captured=True, parent_check_id=None,
            parent_finding_key=None) -> DiagnosticCheckRecord:
        settings = (self._diagnostic_check_settings(config) if settings is None
                    else settings)
        try:
            model_identity = _diagnostic_model_identity(self.viewer.model)
        except (OSError, TypeError, ValueError):
            model_identity = None
        self._diagnostic_check_sequence += 1
        check = DiagnosticCheckRecord.create(
            "check-{}".format(self._diagnostic_check_sequence),
            self._diagnostic_check_sequence, config,
            self._current_geometry_revision(), settings["quality"],
            settings["required_domain"],
            resolved_policy=settings["resolved_policy"],
            arrangement_batches=settings["arrangement_batches"],
            arrangement_tile_span=settings["arrangement_tile_span"],
            arrangement_subdivision_depth=
                settings["arrangement_subdivision_depth"],
            continuation_settings_captured=
                continuation_settings_captured,
            model_identity=model_identity,
            parent_check_id=parent_check_id,
            parent_finding_key=parent_finding_key)
        self.diagnostic_checks.append(check)
        parent = next((item for item in self.diagnostic_checks
                       if item.check_id == parent_check_id), None)
        if parent is not None:
            parent.child_check_ids += (check.check_id,)
        self.diagnostic_active_check_id = check.check_id
        self._diagnostic_hidden_explicitly = False
        self._touch_diagnostic_checks()
        return check

    def _restore_active_diagnostic_projection(self) -> None:
        """Restore retained evidence after a replacement check did not finish."""
        check = self._active_diagnostic_check()
        if check is None:
            self._clear_diagnostics()
        else:
            self._load_diagnostic_check_projection(check)

    def _resume_pending_diagnostic_focus(self) -> None:
        """Render the latest focus request once the current render has settled."""
        if self.is_rendering or self._pending_diagnostic_focus is None:
            return
        bounds = self._pending_diagnostic_focus
        self._pending_diagnostic_focus = None
        check = self._active_diagnostic_check()
        if check is None or self.diagnostic_stale:
            return
        self.diagnostic_focus_bounds = bounds
        check.inspection_bounds = bounds
        self.render_diagnostic_focus()

    def _resume_arrangement_after_render(self) -> None:
        """Continue an automatic run after queued inspection rendering settles."""
        run = self._arrangement_run
        if (run is None or not run.get("waiting_for_render") or
                self._render_running or self.is_rendering or
                self.diagnostic_execution_state != "running"):
            return
        run["waiting_for_render"] = False
        dispatcher = self._diagnostic_dispatcher
        if dispatcher is not None:
            dispatcher(lambda: self._start_next_arrangement_batch(
                run["generation"]))

    def _load_diagnostic_check_projection(self, check) -> None:
        self._diagnostic_geometry_revision = check.geometry_revision
        self.diagnostic_stale = bool(
            check.stale or check.geometry_revision != self._current_geometry_revision())
        check.stale = self.diagnostic_stale
        self.diagnostic_grid = check.diagnostic_grid
        self.diagnostic_report = check.diagnostic_report
        self.transition_diagnostic_report = check.transition_report
        self.diagnostic_critical_confirmation = check.critical_confirmation
        self.deep_diagnostic_grid = check.deep_grid
        self.deep_diagnostic_report = check.deep_report
        self.diagnostic_selected_component_index = check.selected_component_index
        self.diagnostic_selected_critical_index = check.selected_critical_index
        self.diagnostic_selected_native_kind = check.selected_native_kind
        self.diagnostic_selected_bounds = check.selected_bounds
        self.diagnostic_detail_text = check.detail_text
        self.diagnostic_selected_evidence_text = check.evidence_text
        self.diagnostic_selected_cards_text = check.cards_text
        self.diagnostic_summary_text = check.summary_text
        self.verified_slice_report = check.native_slice_report
        self.verified_slice_status = (
            check.native_slice_status or "No verified slice scan.")
        self.investigation_snapshot = check.investigation_snapshot
        self.diagnostic_execution_state = check.execution_state
        self.diagnostic_active_check_id = check.check_id
        self._sync_diagnostic_review_and_followups()
        self._update_diagnostic_navigator()

    def _detach_diagnostic_projection(self, *, explicit: bool = False) -> None:
        self._capture_active_diagnostic_check()
        self._clear_diagnostics(forget_active=False)
        self.diagnostic_active_check_id = ""
        self._diagnostic_hidden_explicitly = bool(explicit)
        self._touch_diagnostic_checks()

    def _reconcile_diagnostics_with_view(self, config) -> None:
        check = self._active_diagnostic_check()
        if check is None:
            if not self._diagnostic_hidden_explicitly:
                revision = self._current_geometry_revision()
                check = next((item for item in reversed(self.diagnostic_checks)
                              if item.geometry_revision == revision and
                              same_diagnostic_plane(item.config, config)), None)
                if check is not None:
                    self._load_diagnostic_check_projection(check)
                    check.inspection_bounds = tuple(config.bounds)
                    self._capture_active_diagnostic_check()
            return
        if (check.geometry_revision != self._current_geometry_revision() or
                not same_diagnostic_plane(check.config, config)):
            self._detach_diagnostic_projection()
        else:
            check.inspection_bounds = tuple(config.bounds)
            self._capture_active_diagnostic_check()

    def activate_diagnostic_check(self, check_id: str) -> None:
        """Restore one retained check and render its remembered inspection view."""
        if (self.diagnostic_running or self._render_running or
                self.verified_slice_running or
                self.verified_slice_page_running):
            self.status_text = "Wait for the current operation before changing checks."
            return
        self._capture_active_diagnostic_check()
        check = next((item for item in self.diagnostic_checks
                      if item.check_id == str(check_id)), None)
        if check is None:
            if not check_id:
                self._detach_diagnostic_projection(explicit=True)
                self.status_text = (
                    "Current view shown without geometry-check overlays; "
                    "retained checks remain available.")
            return
        self._diagnostic_hidden_explicitly = False
        self._load_diagnostic_check_projection(check)
        if self.diagnostic_stale:
            self.status_text = (
                "Showing check {} as read-only evidence from an older geometry; "
                "the current plot was not changed.".format(check.sequence))
            return
        bounds = check.inspection_bounds or check.config.bounds
        viewport = Viewport2D.from_bounds(check.config.plane, bounds)
        config = replace(check.config, viewport=viewport, bounds=tuple(bounds))
        self.load_draft(config)
        self.apply(record_history=True)

    def remove_active_diagnostic_check(self) -> None:
        """Explicitly remove the selected retained check from this session."""
        check = self._active_diagnostic_check()
        if check is None:
            if (self.diagnostic_report is not None or
                    self.transition_diagnostic_report is not None):
                self._clear_diagnostics()
                self.status_text = "Geometry results cleared."
            return
        index = self.diagnostic_checks.index(check)
        self._removed_diagnostic_checks.append((index, check))
        self.diagnostic_checks.remove(check)
        self._clear_diagnostics(forget_active=False)
        self.diagnostic_active_check_id = ""
        self._diagnostic_hidden_explicitly = True
        self._touch_diagnostic_checks()
        self.status_text = "Geometry check {} removed.".format(check.sequence)

    def can_undo_remove_diagnostic_check(self) -> bool:
        return bool(self._removed_diagnostic_checks)

    def undo_remove_diagnostic_check(self) -> None:
        """Restore the most recently removed session check."""
        if not self._removed_diagnostic_checks:
            self.status_text = "No removed geometry check is available to restore."
            return
        index, check = self._removed_diagnostic_checks.pop()
        if any(item.check_id == check.check_id for item in self.diagnostic_checks):
            self.status_text = "The removed geometry check is already present."
            return
        self.diagnostic_checks.insert(min(index, len(self.diagnostic_checks)), check)
        self._diagnostic_check_sequence = max(
            self._diagnostic_check_sequence, check.sequence)
        self._touch_diagnostic_checks()
        self.activate_diagnostic_check(check.check_id)
        self.status_text = "Geometry check {} restored{}.".format(
            check.sequence, " as read-only historical evidence" if check.stale
            else "")

    def _on_model_geometry_changed(self, revision: int) -> None:
        """Invalidate trust in rendered/diagnostic evidence after an edit."""
        if self._closed:
            return
        self.clear_verified_slice_scan()
        self._pending_navigation = None
        self._diagnostic_generation += 1
        self._diagnostic_cancel_requested = True
        was_running = self.diagnostic_running or self._render_running
        if self._render_running:
            self._render_cancel_requested = True
        if was_running:
            try:
                self.viewer.model._sys.request_interrupt()
            except (AttributeError, RuntimeError):
                pass
        # Keep an asynchronous command visibly busy until its worker actually
        # exits. This prevents a second native diagnostic from starting while
        # the interrupted call is still unwinding.
        if not was_running:
            self.is_rendering = False
        for check in self.diagnostic_checks:
            check.stale = True
        if self.diagnostic_checks:
            self._touch_diagnostic_checks()
        if (self._raw_result is None and self.diagnostic_report is None and
                self.transition_diagnostic_report is None):
            return
        self.diagnostic_stale = True
        self._arrangement_checkpoint_armed = False
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = -1
        self.diagnostic_selected_native_kind = ""
        self.diagnostic_selected_bounds = None
        self.diagnostic_critical_confirmation = None
        self._clear_selected_critical_artifacts()
        self.diagnostic_detail_text = (
            "Results are stale because geometry changed. Run the geometry "
            "check again before inspecting evidence.")
        self.diagnostic_summary_text = (
            "**Results stale · geometry changed; run the check again.**  \n"
            "Retained markers describe the previous geometry and are not a "
            "current clean verdict.")
        self.status_text = (
            "Results stale · geometry changed; render and run the check again.")

    def _refresh_stale_render(self) -> bool:
        """Refresh an obsolete render before starting a new diagnostic lineage."""
        if self._render_geometry_revision == self._current_geometry_revision():
            return True
        self.refresh()
        return self._render_geometry_revision == self._current_geometry_revision()

    def _require_current_diagnostics(self, action: str) -> bool:
        if not self._diagnostics_are_stale():
            return True
        self.diagnostic_stale = True
        self.status_text = (
            "Cannot {}: results are stale because geometry changed; run the "
            "check again.".format(action))
        return False

    def draft_config(self) -> ViewConfig:
        """Build one complete committed configuration from editable controls."""
        current = self._current_config()
        plane = self.draft_plane()
        # A plane edit can move or rotate the slice away from the existing
        # world-space center. Preserve the nearest in-plane location instead
        # of rejecting otherwise valid two/three-point and custom planes.
        viewport = self.viewport.projected_to(plane)
        return ViewConfig(
            plane=plane,
            bounds=viewport.bounds_for(plane),
            viewport=viewport,
            pixel_size=(int(self.grid_width), int(self.grid_height)),
            color_by=self.color_by,
            line_by=self.line_by,
            universe_depth=self.universe_depth,
            render_method="ray" if self.render_method == "Ray trace" else "grid",
            ray_rows=self.ray_rows,
            ray_max_segments=self.ray_max_segments,
            ray_validation=("fast_bidirectional"
                            if self.ray_validation == "Fast bidirectional (experimental)" else "none"),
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
            self.center_x, self.center_y, self.center_z = config.viewport.center
            self.extent_u, self.extent_v = config.viewport.extent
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
                self.origin_x, self.origin_y, self.origin_z = plane.to_world(0.0, 0.0)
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
        plane = self.draft_plane()
        return self.viewport.projected_to(plane).bounds_for(plane)

    @property
    def viewport(self) -> Viewport2D:
        return Viewport2D(
            (self.center_x, self.center_y, self.center_z),
            (self.extent_u, self.extent_v))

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
        self.picking_view_center = False
        self.picking_plane_point = index
        self.status_text = "Click the slice to set point {}.".format(index)

    def pick_view_center(self) -> None:
        """Arm the viewport center so its next plot tap supplies a world point."""
        self.picking_plane_point = 0
        self.picking_view_center = True
        self.status_text = "Click the slice to set the view center."

    def capture_view_center(self, u: float, v: float) -> bool:
        """Store an armed plot click as the draft viewport center."""
        if not self.picking_view_center:
            return False
        try:
            point = self.viewer.plane.to_world(float(u), float(v))
        except (TypeError, ValueError) as exc:
            self.status_text = "View center selection failed: {}".format(exc)
            return True
        self.center_x, self.center_y, self.center_z = point
        self.picking_view_center = False
        self.status_text = (
            "View center set to ({:.6g}, {:.6g}, {:.6g}); "
            "apply changes to render it.".format(*point))
        return True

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
        if self._diagnostic_dispatcher is not None:
            self._start_apply(plane=plane, record_history=record_history)
            return
        self._apply_synchronously(plane=plane, record_history=record_history)

    def note_browser_navigation(self, token: str) -> None:
        """Retain the latest browser gesture identity observed by Python."""
        self._browser_navigation_token = str(token or "")

    def navigate(self, bounds: Bounds, *, record_history: bool = True,
                 browser_token: str = "") -> None:
        """Render the latest interactive viewport without dropping busy input."""
        submitted_at = (perf_counter()
                        if self.performance_profiler.enabled else None)
        if browser_token:
            self.note_browser_navigation(browser_token)
        base = self._active_render_config or self.committed_config
        viewport = Viewport2D.from_bounds(base.plane, bounds)
        config = replace(
            base, viewport=viewport, bounds=viewport.bounds_for(base.plane))
        self.center_x, self.center_y, self.center_z = viewport.center
        self.extent_u, self.extent_v = viewport.extent
        if self._diagnostic_dispatcher is None:
            self._apply_synchronously(
                plane=False, record_history=record_history, config=config)
            return
        if self.is_rendering or self._render_running:
            self._pending_navigation = (
                config, record_history, self._browser_navigation_token,
                submitted_at)
            self.status_text = "Rendering… latest view queued."
            return
        self._start_config_render(
            config, plane=False, record_history=record_history,
            kind="navigation",
            navigation_token=self._browser_navigation_token,
            submitted_at=submitted_at)

    def _apply_synchronously(self, *, plane: bool, record_history: bool,
                             config=None) -> None:
        """Retain the direct path for programmatic, non-document sessions."""
        previous_config = self.committed_config
        previous_filter = self._applied_filter
        previous_raw_result = self._raw_result
        previous_result = self.render_result
        self.is_rendering = True
        try:
            render_geometry_revision = self._current_geometry_revision()
            if config is None:
                config = self.draft_config()
                if not plane:
                    viewport = self.viewport.projected_to(self.viewer.plane)
                    config = replace(
                        config, plane=self.viewer.plane, viewport=viewport,
                        bounds=viewport.bounds_for(self.viewer.plane))
            config.apply_to(self.viewer)
            raw_result = self.viewer.render()
            if render_geometry_revision != self._current_geometry_revision():
                raise RuntimeError("geometry changed while the slice was rendering")
        except KeyboardInterrupt:
            previous_config.apply_to(self.viewer)
            self.committed_config = previous_config
            self._applied_filter = previous_filter
            self._raw_result = previous_raw_result
            self.render_result = previous_result
            self.status_text = "Render cancelled."
        except (RuntimeError, TypeError, ValueError) as exc:
            previous_config.apply_to(self.viewer)
            self.committed_config = previous_config
            self._applied_filter = previous_filter
            self._raw_result = previous_raw_result
            self.render_result = previous_result
            self.status_text = "Render failed: {}".format(exc)
        else:
            self._raw_result = raw_result
            self._render_geometry_revision = self._current_geometry_revision()
            self.committed_config = config
            self._applied_filter = config.filter
            if plane:
                # Keep the visible draft fields consistent with the projected
                # center that was actually committed and rendered.
                self.center_x, self.center_y, self.center_z = config.viewport.center
            self._apply_filter(
                reposition_view=plane,
                navigation_token=self._browser_navigation_token,
                operation="apply")
            self.status_text = status_text(raw_result)
            if record_history:
                self._record_history()
            self._reconcile_diagnostics_with_view(config)
        finally:
            self.is_rendering = False

        if self._raw_result is not previous_raw_result:
            self.render_display(getattr(self, "_display_pixel_size", None))
        self._resume_pending_diagnostic_focus()

    def _start_apply(self, *, plane: bool, record_history: bool) -> None:
        """Render a draft off-thread so Panel can deliver a Stop click."""
        if self.is_rendering or self._closed:
            return
        try:
            config = self.draft_config()
            if not plane:
                viewport = self.viewport.projected_to(self.viewer.plane)
                config = replace(
                    config, plane=self.viewer.plane, viewport=viewport,
                    bounds=viewport.bounds_for(self.viewer.plane))
        except (RuntimeError, TypeError, ValueError) as exc:
            self.committed_config.apply_to(self.viewer)
            self.status_text = "Render failed: {}".format(exc)
            return

        self._start_config_render(
            config, plane=plane, record_history=record_history, kind="apply")

    def _start_config_render(
            self, config, *, plane, record_history, kind,
            navigation_token=None, submitted_at=None) -> None:
        """Start one captured configuration on the sole render worker slot."""
        if self.is_rendering or self._closed:
            return
        previous = (
            self.committed_config, self._applied_filter,
            self._raw_result, self.render_result)
        render_geometry_revision = self._current_geometry_revision()
        try:
            config.apply_to(self.viewer)
        except (RuntimeError, TypeError, ValueError) as exc:
            previous[0].apply_to(self.viewer)
            self.status_text = "Render failed: {}".format(exc)
            return

        self._render_generation += 1
        generation = self._render_generation
        self._render_cancel_requested = False
        self._render_running = True
        self._active_render_config = config
        self._active_render_kind = kind
        self.is_rendering = True
        self.status_text = "Rendering…"
        dispatcher = self._diagnostic_dispatcher
        if navigation_token is None:
            navigation_token = self._browser_navigation_token
        scheduled_at = (perf_counter()
                        if self.performance_profiler.enabled else None)
        if submitted_at is not None and scheduled_at is not None:
            self.performance_profiler.record(
                "queue_wait", scheduled_at - submitted_at,
                operation=kind)

        def worker():
            if scheduled_at is not None:
                worker_started = perf_counter()
                self.performance_profiler.record(
                    "worker_start_delay", worker_started - scheduled_at,
                    operation=kind)
            try:
                payload = ("completed", self.viewer.render())
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except Exception as exc:
                payload = ("failed", _worker_failure_text(exc))
            completed_at = (perf_counter()
                            if scheduled_at is not None else None)
            dispatcher(lambda: self._finish_apply(
                generation, payload, previous, config,
                render_geometry_revision, plane, record_history, kind,
                navigation_token, completed_at))

        Thread(target=worker, name="aleathor-slice-render", daemon=True).start()

    def _finish_apply(self, generation, payload, previous, config,
                      render_geometry_revision, plane, record_history,
                      kind="apply", navigation_token="",
                      worker_completed_at=None) -> None:
        """Publish or roll back one worker render on the document thread."""
        if self._closed or generation != self._render_generation:
            return
        self._render_running = False
        self.is_rendering = False
        self._active_render_config = None
        self._active_render_kind = None
        state, value = payload
        request_id = int(getattr(value, "request_id", 0))
        if worker_completed_at is not None:
            self.performance_profiler.record(
                "document_dispatch", perf_counter() - worker_completed_at,
                request_id=request_id, operation=kind)
        cancelled = self._render_cancel_requested or state == "cancelled"
        self._render_cancel_requested = False
        if (state == "completed" and not cancelled and
                render_geometry_revision != self._current_geometry_revision()):
            state, value = "failed", "geometry changed while the slice was rendering"
        if not cancelled and self._resume_pending_navigation():
            return
        if state != "completed" or cancelled:
            previous_config, previous_filter, previous_raw, previous_result = previous
            previous_config.apply_to(self.viewer)
            self.committed_config = previous_config
            self._applied_filter = previous_filter
            self._raw_result = previous_raw
            self.render_result = previous_result
            self.status_text = (
                "Render cancelled." if cancelled else
                "Render failed: {}".format(value))
            self._resume_pending_diagnostic_focus()
            self._resume_arrangement_after_render()
            return

        raw_result = value
        with self.performance_profiler.measure(
                "session_publish", request_id=request_id, operation=kind):
            self._raw_result = raw_result
            self._render_geometry_revision = self._current_geometry_revision()
            self.committed_config = config
            self._applied_filter = config.filter
            if plane:
                self.center_x, self.center_y, self.center_z = config.viewport.center
            self._apply_filter(
                reposition_view=plane and kind != "navigation",
                navigation_token=navigation_token, operation=kind)
            self.status_text = status_text(raw_result)
            if record_history:
                self._record_history()
            self._reconcile_diagnostics_with_view(config)
        self.render_display(getattr(self, "_display_pixel_size", None))
        self._resume_pending_diagnostic_focus()
        self._resume_arrangement_after_render()

    def _resume_pending_navigation(self) -> bool:
        """Start the most recent queued viewport after the active worker exits."""
        if (self._closed or self.is_rendering or self._render_running or
                self._pending_navigation is None):
            return False
        config, record_history, navigation_token, submitted_at = \
            self._pending_navigation
        self._pending_navigation = None
        self._start_config_render(
            config, plane=False, record_history=record_history,
            kind="navigation", navigation_token=navigation_token,
            submitted_at=submitted_at)
        return True

    def refresh(self) -> None:
        """Re-render the committed view without applying draft control edits."""
        if self._diagnostic_dispatcher is not None:
            self._start_refresh()
            return
        previous_raw = self._raw_result
        self.is_rendering = True
        try:
            render_geometry_revision = self._current_geometry_revision()
            raw_result = self.viewer.render()
            if render_geometry_revision != self._current_geometry_revision():
                raise RuntimeError("geometry changed while the slice was rendering")
            self._raw_result = raw_result
            self._render_geometry_revision = self._current_geometry_revision()
            self._apply_filter()
            self.status_text = status_text(self._raw_result)
        except KeyboardInterrupt:
            self.status_text = "Render cancelled."
        except (RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "Render failed: {}".format(exc)
        finally:
            self.is_rendering = False

        if self._raw_result is not previous_raw:
            self.render_display(getattr(self, "_display_pixel_size", None))

    def render_display(self, pixel_size) -> None:
        """Resample committed geometry for the browser, without editing its view."""
        self._display_pixel_size = pixel_size
        if pixel_size is None or self._closed or self.is_rendering:
            return
        pixel_size = tuple(max(1, int(value)) for value in pixel_size)
        request = self.committed_config.to_render_request(pixel_size=pixel_size)
        target_resolution = effective_sample_resolution(request)
        if (self._raw_result is not None and
                self._raw_result.stats.resolution == target_resolution):
            return
        revision = self._current_geometry_revision()
        self._render_generation += 1
        generation = self._render_generation
        self._render_cancel_requested = False
        self._render_running = True
        self._active_render_config = self.committed_config
        self._active_render_kind = "display"
        self.is_rendering = True
        self.status_text = "Rendering display resolution…"
        scheduled_at = (perf_counter()
                        if self.performance_profiler.enabled else None)

        def worker():
            if scheduled_at is not None:
                worker_started = perf_counter()
                self.performance_profiler.record(
                    "worker_start_delay", worker_started - scheduled_at,
                    request_id=request.request_id, operation="display")
            try:
                payload = ("completed", self.viewer.render_service.render(request))
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except Exception as exc:
                payload = ("failed", _worker_failure_text(exc))
            completed_at = (perf_counter()
                            if scheduled_at is not None else None)
            finish = lambda: self._finish_refresh(
                generation, payload, revision, "display", completed_at)
            if self._diagnostic_dispatcher is None:
                finish()
            else:
                self._diagnostic_dispatcher(finish)

        if self._diagnostic_dispatcher is None:
            worker()
        else:
            Thread(target=worker, name="aleathor-display-render", daemon=True).start()

    def _start_refresh(self) -> None:
        """Refresh off-thread while preserving the current completed result."""
        if self.is_rendering or self._closed:
            return
        render_geometry_revision = self._current_geometry_revision()
        self._render_generation += 1
        generation = self._render_generation
        self._render_cancel_requested = False
        self._render_running = True
        self._active_render_config = self.committed_config
        self._active_render_kind = "refresh"
        self.is_rendering = True
        self.status_text = "Rendering…"
        dispatcher = self._diagnostic_dispatcher
        scheduled_at = (perf_counter()
                        if self.performance_profiler.enabled else None)

        def worker():
            if scheduled_at is not None:
                worker_started = perf_counter()
                self.performance_profiler.record(
                    "worker_start_delay", worker_started - scheduled_at,
                    operation="refresh")
            try:
                payload = ("completed", self.viewer.render())
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except Exception as exc:
                payload = ("failed", _worker_failure_text(exc))
            completed_at = (perf_counter()
                            if scheduled_at is not None else None)
            dispatcher(lambda: self._finish_refresh(
                generation, payload, render_geometry_revision,
                "refresh", completed_at))

        Thread(target=worker, name="aleathor-slice-refresh", daemon=True).start()

    def _finish_refresh(self, generation, payload,
                        render_geometry_revision, operation="refresh",
                        worker_completed_at=None) -> None:
        if self._closed or generation != self._render_generation:
            return
        self._render_running = False
        self.is_rendering = False
        self._active_render_config = None
        self._active_render_kind = None
        state, value = payload
        request_id = int(getattr(value, "request_id", 0))
        if worker_completed_at is not None:
            self.performance_profiler.record(
                "document_dispatch", perf_counter() - worker_completed_at,
                request_id=request_id, operation=operation)
        cancelled = self._render_cancel_requested or state == "cancelled"
        self._render_cancel_requested = False
        if (state == "completed" and not cancelled and
                render_geometry_revision != self._current_geometry_revision()):
            state, value = "failed", "geometry changed while the slice was rendering"
        if not cancelled and self._resume_pending_navigation():
            return
        if cancelled:
            self._display_pixel_size = None
            self.status_text = "Render cancelled."
        elif state == "failed":
            self._display_pixel_size = None
            self.status_text = "Render failed: {}".format(value)
        else:
            with self.performance_profiler.measure(
                    "session_publish", request_id=request_id,
                    operation=operation):
                self._raw_result = value
                self._render_geometry_revision = self._current_geometry_revision()
                self._apply_filter(operation=operation)
                self.status_text = status_text(self._raw_result)
            self.render_display(getattr(self, "_display_pixel_size", None))
        self._resume_pending_diagnostic_focus()
        self._resume_arrangement_after_render()

    def _refresh_surface_labels(self, *events) -> None:
        """Surface labelling is a presentation choice, not a draft edit.

        Watching two parameters means a batched change delivers one event per
        parameter, so the current values are read from the session rather than
        from the events.
        """
        if self._loading_draft:
            return
        method = _surface_label_method(self.surface_label_method)
        previous_config = self.committed_config
        config = replace(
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
            config.apply_to(self.viewer)
            self.committed_config = config
            self.refresh()
            return
        if self._diagnostic_dispatcher is not None and config.show_surface_labels:
            self._start_surface_labels(
                raw, grid, config, previous_config,
                self._current_geometry_revision())
            return
        self._refresh_surface_labels_synchronously(
            raw, grid, config, previous_config)

    def _refresh_surface_labels_synchronously(
            self, raw, grid, config, previous_config) -> None:
        """Retain direct label extraction outside a live Panel document."""
        config.apply_to(self.viewer)
        self.committed_config = config
        self.is_rendering = True
        try:
            started = perf_counter()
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
        except KeyboardInterrupt:
            previous_config.apply_to(self.viewer)
            self.committed_config = previous_config
            self.status_text = "Surface labels cancelled."
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            previous_config.apply_to(self.viewer)
            self.committed_config = previous_config
            self.status_text = "Surface labels failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def _start_surface_labels(
            self, raw, grid, config, previous_config,
            geometry_revision) -> None:
        """Extract surface labels off-thread so Stop remains actionable."""
        if self.is_rendering or self._closed:
            return
        self._render_generation += 1
        generation = self._render_generation
        self._render_cancel_requested = False
        self._render_running = True
        self._active_render_config = config
        self._active_render_kind = "surface_labels"
        self.is_rendering = True
        self.status_text = "Producing surface labels…"
        dispatcher = self._diagnostic_dispatcher

        def worker():
            started = perf_counter()
            try:
                labels = _grid_labels(
                    self.viewer.model, grid, config.label_by,
                    config.label_min_pixels,
                    config.show_surface_labels and config.show_contours,
                    _surface_label_boundary_by(config.line_by, config.color_by),
                    config.surface_label_method)
                payload = ("completed", (labels, perf_counter() - started))
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except Exception as exc:
                payload = ("failed", _worker_failure_text(exc))
            dispatcher(lambda: self._finish_surface_labels(
                generation, payload, raw, config, previous_config,
                geometry_revision))

        Thread(target=worker, name="aleathor-surface-labels", daemon=True).start()

    def _finish_surface_labels(
            self, generation, payload, raw, config, previous_config,
            geometry_revision) -> None:
        if self._closed or generation != self._render_generation:
            return
        self._render_running = False
        self.is_rendering = False
        self._active_render_config = None
        self._active_render_kind = None
        state, value = payload
        cancelled = self._render_cancel_requested or state == "cancelled"
        self._render_cancel_requested = False
        if (state == "completed" and not cancelled and
                geometry_revision != self._current_geometry_revision()):
            state, value = "failed", "geometry changed while labels were produced"
        if not cancelled and self._resume_pending_navigation():
            return
        if state != "completed" or cancelled:
            previous_config.apply_to(self.viewer)
            self.committed_config = previous_config
            self._loading_draft = True
            try:
                self.show_surface_labels = previous_config.show_surface_labels
                self.surface_label_method = _surface_label_method_label(
                    previous_config.surface_label_method)
            finally:
                self._loading_draft = False
            self.status_text = (
                "Surface labels cancelled." if cancelled else
                "Surface labels failed: {}".format(value))
            return

        labels, elapsed = value
        config.apply_to(self.viewer)
        self.committed_config = config
        stats = replace(
            raw.stats, labels_s=elapsed,
            elapsed_s=raw.stats.elapsed_s + elapsed)
        self._raw_result = replace(raw, labels=labels, stats=stats)
        self._apply_filter()
        self.status_text = status_text(self._raw_result)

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
        if not self._refresh_stale_render():
            return
        work = self._diagnostic_work()
        if work is None:
            return
        self._capture_active_diagnostic_check()
        check_settings = self._diagnostic_check_settings(work[0])
        geometry_revision = self._current_geometry_revision()
        self.is_rendering = True
        self.diagnostic_summary_text = "**Screening viewport…**"
        try:
            result = self._compute_bounded_diagnostics(
                *work, transition_policy=check_settings["resolved_policy"])
            if geometry_revision == self._current_geometry_revision():
                self._publish_bounded_diagnostics(
                    *result, config=work[0], check_settings=check_settings)
            else:
                self._restore_active_diagnostic_projection()
                self.status_text = (
                    "Bounded diagnostics discarded because geometry changed.")
        except KeyboardInterrupt:
            self._restore_active_diagnostic_projection()
            self.status_text = "Bounded diagnostics cancelled."
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            self._restore_active_diagnostic_projection()
            self.status_text = "Bounded diagnostics failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def set_diagnostic_dispatcher(self, dispatcher) -> None:
        """Install a document-thread delivery function owned by the Panel view."""
        self._diagnostic_dispatcher = dispatcher

    def clear_verified_slice_scan(self) -> None:
        """Discard a query and every page tied to its geometry and plane."""
        self._capture_active_diagnostic_check()
        self._verified_slice_generation += 1
        self.verified_slice_running = False
        scan, self._verified_slice_scan = self._verified_slice_scan, None
        if scan is not None and not self.verified_slice_page_running:
            scan.close()
        self._verified_slice_config = None
        self._verified_slice_revision = None
        self._verified_slice_check_id = None
        self._verified_slice_attempted = set()
        self.verified_slice_report = None
        self.verified_slice_status = "No verified slice scan."
        if (self.diagnostic_report is not None or
                self.transition_diagnostic_report is not None):
            self.investigation_snapshot = diagnostic_snapshot(
                self.diagnostic_report, self.transition_diagnostic_report,
                require_coverage=self._diagnostic_required_domain(
                    self.committed_config) is not None)
        else:
            self.investigation_snapshot = None

    def export_verified_slice_report(self) -> None:
        """Export retained native evidence with page and model identity."""
        check = self._active_diagnostic_check()
        report = (check.native_slice_report if check is not None else
                  self.verified_slice_report)
        if report is None or check is None:
            self.verified_slice_status = "Run a verified slice scan before export."
            return
        config = check.config
        historical = bool(
            check.stale or
            check.geometry_revision != self._current_geometry_revision())
        try:
            filename = filename_with_suffix(
                self.verified_slice_export_filename,
                "geometry_verified_slice.json", ".json")
            write_json(filename, _json_safe({
                "schema": "aleathor.verified-slice-errors.v1",
                "model": check.model_identity,
                "geometry_revision": check.geometry_revision,
                "historical": historical,
                "plane": {
                    "axis": config.plane.axis,
                    "value": config.plane.value,
                    "origin": config.plane.origin,
                    "normal": config.plane.normal,
                    "up": config.plane.up,
                },
                "checked_bounds": check.required_domain,
                "report": report,
            }))
        except (OSError, TypeError, ValueError) as exc:
            self.verified_slice_status = (
                "Verified evidence export failed: {}".format(exc))
            return
        self.verified_slice_status = (
            "Verified evidence exported to {}.".format(filename))

    def _diagnostic_worker_limit(self):
        """Resolve automatic concurrency against the native runtime limit."""
        from ... import parallel_max_threads

        available = max(1, parallel_max_threads())
        cap = int(self.diagnostic_max_workers)
        return min(cap, available) if cap else available

    def start_verified_slice_scan(self) -> None:
        """Open a bounded query and schedule small parallel page batches."""
        if (self.diagnostic_running or self._render_running or
                self.verified_slice_page_running):
            self.verified_slice_status = "Wait for the current geometry operation."
            return
        config = self.committed_config
        domain = self._diagnostic_required_domain(config)
        if domain is None:
            self.verified_slice_status = "Choose a required gap domain first."
            return
        self.clear_verified_slice_scan()
        span = float(self.diagnostic_arrangement_tile_span)
        columns = max(1, math.ceil((domain[1] - domain[0]) / span))
        rows = max(1, math.ceil((domain[3] - domain[2]) / span))
        if columns * rows > 4096:
            self.verified_slice_status = (
                "This area is too large to check at once. Zoom in, or increase "
                "Area per check step in More → Advanced diagnostic safety caps.")
            return
        plane = config.plane
        kwargs = ({"axis": plane.axis, "value": plane.value}
                  if plane.axis is not None else
                  {"origin": plane.origin, "normal": plane.normal,
                   "up": plane.up})
        try:
            workers = self._diagnostic_worker_limit()
            scan = self.viewer.model.analysis.slice_error_scan(
                required_bounds=domain, view_bounds=config.bounds,
                tile_columns=columns, tile_rows=rows,
                options={"critical_relative_distance_tolerance": float(
                    self.diagnostic_relative_distance_tolerance)},
                workers=workers,
                max_parallel_scratch_bytes=int(
                    self.diagnostic_parallel_scratch_bytes),
                max_retained_records=20000, filter_boundary_overlaps=True, **kwargs)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            self.verified_slice_status = "Verified scan unavailable: {}".format(exc)
            return
        self._capture_active_diagnostic_check()
        self._clear_diagnostics(forget_active=False)
        check = self._new_diagnostic_check(config)
        self._verified_slice_scan = scan
        # One wave of work keeps pause latency bounded and avoids queuing
        # several serial pages behind each worker. Native code also applies
        # the aggregate scratch cap before starting the batch.
        batch_cap = int(self.diagnostic_max_critical_tiles)
        self._verified_slice_batch_size = min(
            workers, scan.page_count, batch_cap or workers)
        self._verified_slice_check_id = check.check_id
        self._verified_slice_attempted = set()
        self._verified_slice_config = config
        self._verified_slice_revision = self._current_geometry_revision()
        self.verified_slice_report = scan.report()
        check.native_slice_report = self.verified_slice_report
        check.native_slice_status = "Verified scan: 0/{} pages.".format(
            scan.page_count)
        check.investigation_snapshot = native_slice_snapshot(
            self.verified_slice_report, require_coverage=True)
        check.summary_text = investigation_summary_text(
            check.investigation_snapshot)
        check.execution_state = "running"
        self.investigation_snapshot = check.investigation_snapshot
        self.diagnostic_summary_text = check.summary_text
        self.verified_slice_running = True
        self.verified_slice_status = check.native_slice_status
        self._touch_diagnostic_checks()
        self._schedule_verified_slice_page()

    def pause_verified_slice_scan(self) -> None:
        self.verified_slice_running = False
        if self._verified_slice_scan is not None:
            waiting = self.verified_slice_page_running
            self.verified_slice_status = (
                "Pause requested; the current check step will finish safely."
                if waiting else
                "Verified scan paused; completed pages retained.")
            check = self._verified_slice_check()
            if check is not None:
                check.native_slice_status = self.verified_slice_status
                check.execution_state = "pausing" if waiting else "paused"

    def resume_verified_slice_scan(self) -> None:
        if self.verified_slice_page_running:
            self.verified_slice_status = (
                "Wait for the current check step to finish before resuming.")
            return
        if self._verified_slice_scan is None:
            self.start_verified_slice_scan()
            return
        check = self._verified_slice_check()
        active = self._active_diagnostic_check()
        if check is None or active is None or active.check_id != check.check_id:
            self.verified_slice_status = (
                "This retained check has no live continuation; run it again.")
            return
        if check.native_slice_report["finished"]:
            return
        self._verified_slice_attempted.intersection_update(
            check.native_slice_report["completed_page_indices"])
        self.verified_slice_running = True
        check.execution_state = "running"
        self._schedule_verified_slice_page()

    def _verified_slice_check(self):
        identifier = self._verified_slice_check_id
        return next((item for item in self.diagnostic_checks
                     if item.check_id == identifier), None)

    def _publish_verified_slice_state(self, report, status, *, state=None):
        """Publish native progress to its retained check and active projection."""
        snapshot = native_slice_snapshot(report, require_coverage=True)
        check = self._verified_slice_check()
        if check is not None:
            check.native_slice_report = report
            check.native_slice_status = status
            check.investigation_snapshot = snapshot
            check.summary_text = investigation_summary_text(snapshot)
            if state is not None:
                check.execution_state = state
            self._touch_diagnostic_checks()
        if (check is None or
                self.diagnostic_active_check_id == check.check_id):
            self.verified_slice_report = report
            self.verified_slice_status = status
            self.investigation_snapshot = snapshot
            self.diagnostic_summary_text = investigation_summary_text(snapshot)
            self._update_diagnostic_navigator()
        return snapshot

    def _schedule_verified_slice_page(self) -> None:
        if self._diagnostic_dispatcher is not None:
            generation = self._verified_slice_generation
            self._diagnostic_dispatcher(
                lambda: self._start_verified_slice_page_worker(generation))

    def _start_verified_slice_page_worker(self, generation) -> None:
        """Start one bounded native batch off the document thread."""
        if (generation != self._verified_slice_generation or
                self.verified_slice_page_running or
                not self.verified_slice_running):
            return
        scan = self._verified_slice_scan
        if scan is None:
            return
        if self._verified_slice_revision != self._current_geometry_revision():
            self.clear_verified_slice_scan()
            self.verified_slice_status = (
                "Verified scan stopped after geometry changed.")
            return
        indices = self._next_verified_slice_pages(scan)
        if not indices:
            self.verified_slice_running = False
            report = scan.report()
            if not report["finished"]:
                self._publish_verified_slice_state(
                    report,
                    "Verified scan has failed pages; resume to retry them.",
                    state="stopped")
            return
        self._verified_slice_attempted.update(indices)
        self.verified_slice_page_running = True

        def worker():
            try:
                self._run_verified_slice_batch(scan, indices)
                payload = ("completed", None)
            except KeyboardInterrupt:
                payload = ("interrupted", None)
            except Exception as exc:
                payload = ("failed", _worker_failure_text(exc))
            dispatcher = self._diagnostic_dispatcher
            if dispatcher is None:
                scan.close()
                return
            dispatcher(lambda: self._finish_verified_slice_page_worker(
                generation, scan, payload))

        Thread(target=worker, name="aleathor-slice-check", daemon=True).start()

    def _next_verified_slice_pages(self, scan):
        indices = []
        for index in range(scan.page_count):
            if index not in self._verified_slice_attempted:
                indices.append(index)
                if len(indices) >= self._verified_slice_batch_size:
                    break
        return indices

    @staticmethod
    def _run_verified_slice_batch(scan, indices):
        """Retain independent successes even if a native batch fails."""
        if len(indices) == 1:
            scan.run_page(indices[0])
            return
        try:
            scan.run_pages(indices)
            return
        except Exception:
            # Native batch errors may omit otherwise successful page results.
            # Isolate failures serially; completed pages must not be rerun.
            completed = set(scan.report()["completed_page_indices"])
        failures = []
        for index in indices:
            if index in completed:
                continue
            try:
                scan.run_page(index)
            except Exception as exc:
                failures.append("page {}: {}".format(
                    index + 1, _worker_failure_text(exc)))
        if failures:
            raise RuntimeError("; ".join(failures))

    def _finish_verified_slice_page_worker(
            self, generation, scan, payload) -> None:
        """Publish one batch result on the owning document thread."""
        self.verified_slice_page_running = False
        if (self._closed or generation != self._verified_slice_generation or
                scan is not self._verified_slice_scan):
            scan.close()
            return
        state, detail = payload
        if state == "interrupted":
            self.verified_slice_running = False
            self._publish_verified_slice_state(
                scan.report(), "Verified scan interrupted; resume to retry.",
                state="paused")
            return
        if state == "failed":
            has_unattempted = len(self._verified_slice_attempted) < scan.page_count
            if self.verified_slice_running and has_unattempted:
                status = (
                    "Verified scan step failed: {}; scanning other pages."
                    .format(detail))
                next_state = "running"
            else:
                self.verified_slice_running = False
                status = (
                    "Verified scan has failed pages; resume to retry them.")
                next_state = "stopped"
            self._publish_verified_slice_state(
                scan.report(), status, state=next_state)
            if self.verified_slice_running and has_unattempted:
                self._schedule_verified_slice_page()
            return
        self._finish_verified_slice_page(scan)

    def _finish_verified_slice_page(self, scan) -> None:
        """Publish a completed batch and decide the next lifecycle transition."""
        report = scan.report()
        stats = report.get("last_batch_stats")
        if stats:
            # Memory caps or older serial backends can reduce concurrency.
            # Keep subsequent steps to one actual worker wave for quick pauses.
            self._verified_slice_batch_size = min(
                self._verified_slice_batch_size, max(1, stats["actual_workers"]))
        snapshot = native_slice_snapshot(report, require_coverage=True)
        progress_note = (
            "problems found so far" if snapshot.verdict.confirmed_categories
            else "no problems found so far")
        status = (
            "Checking selected area: {}/{} pages · {}."
            .format(len(report["completed_page_indices"]), scan.page_count,
                    progress_note))
        state = "running"
        if report["finished"]:
            self.verified_slice_running = False
            status = snapshot.verdict.headline + "."
            state = "completed"
        elif not self.verified_slice_running:
            status = "Verified scan paused; completed pages retained."
            state = "paused"
        elif len(self._verified_slice_attempted) < scan.page_count:
            self._schedule_verified_slice_page()
        else:
            self.verified_slice_running = False
            status = "Verified scan has failed pages; resume to retry them."
            state = "stopped"
        self._publish_verified_slice_state(report, status, state=state)

    def _run_verified_slice_page(self, generation=None) -> None:
        """Process one bounded batch; native calls block until they return."""
        if generation is not None and generation != self._verified_slice_generation:
            return
        scan = self._verified_slice_scan
        if scan is None or not self.verified_slice_running:
            return
        if self._verified_slice_revision != self._current_geometry_revision():
            self.clear_verified_slice_scan()
            self.verified_slice_status = "Verified scan stopped after geometry changed."
            return
        indices = self._next_verified_slice_pages(scan)
        if not indices:
            self.verified_slice_running = False
            if not scan.report()["finished"]:
                self.verified_slice_status = (
                    "Verified scan has failed pages; resume to retry them.")
            return
        self._verified_slice_attempted.update(indices)
        try:
            self._run_verified_slice_batch(scan, indices)
        except KeyboardInterrupt:
            self.verified_slice_running = False
            self._publish_verified_slice_state(
                scan.report(), "Verified scan interrupted; resume to retry.",
                state="paused")
            return
        except Exception as exc:
            status = (
                "Verified scan step failed: {}; scanning other pages."
                .format(_worker_failure_text(exc)))
            self._publish_verified_slice_state(scan.report(), status)
            self._schedule_verified_slice_page()
            return
        self._finish_verified_slice_page(scan)

    def diagnostic_primary_action(self):
        """Describe the single next action in the guided 2D workflow."""
        if self.diagnostic_running:
            if self._arrangement_run is not None:
                return {
                    "action": "pause", "label": "Pause verification",
                    "disabled": self.diagnostic_execution_state == "pausing",
                }
            return {
                "action": "running", "label": "Geometry check running…",
                "disabled": True,
            }
        if self._diagnostics_are_stale():
            return {
                "action": "scan",
                "label": "Geometry changed · run check again",
                "disabled": False,
            }
        report = self.transition_diagnostic_report or {}
        if not report:
            return {
                "action": "scan", "label": "Check visible slice for errors",
                "disabled": False,
            }
        if report.get("verification_scope") != "full_view":
            return {
                "action": "verify",
                "label": "Verify full 2D arrangement",
                "disabled": False,
            }
        if report.get("arrangement_complete", False):
            return {
                "action": "scan", "label": "Run geometry check again",
                "disabled": False,
            }
        if report.get("verification_has_more", False):
            if self.diagnostic_execution_state == "paused":
                return {
                    "action": "resume", "label": "Resume paused verification",
                    "disabled": False,
                }
            return {
                "action": "resume", "label": "Continue full verification",
                "disabled": False,
            }
        return {
            "action": "retry", "label": "Retry incomplete 2D verification",
            "disabled": False,
        }

    def investigation_primary_action(self):
        """Describe the one product action across supported check backends."""
        active = self._active_diagnostic_check()
        native = (active is not None and
                  active.native_slice_report is not None)
        if native:
            report = active.native_slice_report
            owns_live_query = active.check_id == self._verified_slice_check_id
            if (self.verified_slice_page_running and owns_live_query and
                    not self.verified_slice_running):
                return {"action": "waiting_native",
                        "label": "Pause requested…",
                        "disabled": True}
            if self.verified_slice_running and owns_live_query:
                return {"action": "pause_native", "label": "Pause check",
                        "disabled": False}
            if (self._verified_slice_scan is not None and
                    owns_live_query and
                    not report.get("finished", False)):
                return {"action": "resume_native", "label": "Resume check",
                        "disabled": False}
            return {"action": ("start_native" if self._diagnostic_required_domain(
                self.committed_config) is not None else "scan"), "label": "Run check again",
                    "disabled": False}
        if (self.diagnostic_report is not None or
                self.transition_diagnostic_report is not None):
            action = dict(self.diagnostic_primary_action())
            action["label"] = {
                "scan": "Run check again",
                "verify": "Continue checking area",
                "resume": "Resume check",
                "retry": "Retry incomplete check",
                "pause": "Pause check",
                "running": "Checking area…",
            }.get(action["action"], action["label"])
            return action
        if self._diagnostic_required_domain(self.committed_config) is not None:
            return {"action": "start_native", "label": "Check area",
                    "disabled": False}
        action = dict(self.diagnostic_primary_action())
        if action["action"] == "scan":
            action["label"] = "Check area"
        return action

    def investigation_scope_text(self) -> str:
        """Describe the captured scope, or the scope configured for the next check."""
        check = self._active_diagnostic_check()
        config = check.config if check is not None else self.committed_config
        required = (check.required_domain if check is not None else
                    self._diagnostic_required_domain(config))
        bounds = tuple(required or config.bounds)
        plane = config.plane
        if plane.axis is not None:
            plane_text = "{} = {:.6g}".format(
                plane.axis.upper(), float(plane.value))
        else:
            plane_text = "Oblique slice at ({:.4g}, {:.4g}, {:.4g})".format(
                *plane.origin)
        coverage = ("cell coverage required" if required is not None else
                    "overlaps checked · gaps not assessed")
        validity = " · historical" if check is not None and check.stale else ""
        return (
            "{} · U [{:.6g}, {:.6g}] · V [{:.6g}, {:.6g}] · {}{}"
            .format(plane_text, *bounds, coverage, validity))

    def start_geometry_investigation(self) -> None:
        """Execute the primary geometry-check action without exposing routing."""
        action = self.investigation_primary_action()["action"]
        if action == "start_native":
            self.start_verified_slice_scan()
        elif action == "pause_native":
            self.pause_verified_slice_scan()
        elif action == "resume_native":
            self.resume_verified_slice_scan()
        elif action == "waiting_native":
            return
        elif action == "scan":
            self.start_bounded_diagnostics()
        else:
            self.start_guided_geometry_check()

    def start_guided_geometry_check(self) -> None:
        """Run the screen or arrangement step selected by current evidence."""
        action = self.diagnostic_primary_action()["action"]
        if action == "scan":
            self.start_bounded_diagnostics()
        elif action in {"verify", "resume", "retry"}:
            self.start_slice_arrangement_verification()
        elif action == "pause":
            self.pause_arrangement_verification()

    def start_bounded_diagnostics(self) -> None:
        """Run bounded diagnostics in a worker when a Panel document supports it."""
        if self.diagnostic_running:
            return
        if not self._refresh_stale_render():
            return
        work = self._diagnostic_work()
        if work is None:
            return
        dispatcher = self._diagnostic_dispatcher
        if dispatcher is None:
            self.run_bounded_diagnostics()
            return
        self._capture_active_diagnostic_check()
        config = work[0]
        check_settings = self._diagnostic_check_settings(config)
        self._diagnostic_generation += 1
        generation = self._diagnostic_generation
        self._diagnostic_cancel_requested = False
        self.diagnostic_running = True
        self.is_rendering = True
        self.status_text = "Bounded diagnostics running…"
        self.diagnostic_summary_text = "**Screening viewport…**"

        def worker():
            try:
                def progress(done, total):
                    dispatcher(lambda done=done, total=total:
                               self._publish_diagnostic_progress(
                                   generation, done, total))

                payload = ("completed", self._compute_bounded_diagnostics(
                    *work, transition_policy=check_settings["resolved_policy"],
                    transition_progress=progress,
                    transition_cancelled=lambda:
                        self._diagnostic_cancel_requested or
                        generation != self._diagnostic_generation))
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except Exception as exc:
                payload = ("failed", _worker_failure_text(exc))
            dispatcher(lambda: self._finish_bounded_diagnostics(
                generation, payload, config, check_settings))

        Thread(target=worker, name="aleathor-bounded-diagnostics", daemon=True).start()

    def run_slice_arrangement_verification(self) -> None:
        """Start or resume bounded full-view analytical verification."""
        work = self._arrangement_work()
        if work is None:
            return
        self._capture_active_diagnostic_check()
        check = self._active_diagnostic_check()
        geometry_revision = self._current_geometry_revision()
        self.is_rendering = True
        self.diagnostic_execution_state = "running"
        if check is not None:
            check.execution_state = "running"
            check.execution_stop_reason = None
        self.diagnostic_summary_text = "**Verifying the full visible arrangement…**"
        try:
            result = self._compute_arrangement_verification(
                *work, batch_complete=self._publish_arrangement_progress)
            if geometry_revision == self._current_geometry_revision():
                self._publish_arrangement_diagnostics(result)
                complete = bool(result.get("arrangement_complete", False))
                self.diagnostic_execution_state = (
                    "completed" if complete else
                    "paused" if result.get("verification_stop_reason") == "cancelled"
                    else "stopped")
                if check is not None:
                    check.execution_state = self.diagnostic_execution_state
                    check.execution_stop_reason = result.get(
                        "verification_stop_reason")
            else:
                self._restore_active_diagnostic_projection()
                self.status_text = (
                    "Arrangement verification discarded because geometry changed.")
        except KeyboardInterrupt:
            self.diagnostic_execution_state = "paused"
            self._restore_active_diagnostic_projection()
            self.status_text = "Full-view arrangement verification cancelled."
        except Exception as exc:
            self.diagnostic_execution_state = "failed"
            self._restore_active_diagnostic_projection()
            self.status_text = (
                "Full-view arrangement verification failed: {}".format(exc))
        finally:
            self.is_rendering = False

    def start_slice_arrangement_verification(self) -> None:
        """Run full-view verification as responsive, automatically continued batches."""
        if self.diagnostic_running:
            return
        work = self._arrangement_work()
        if work is None:
            return
        dispatcher = self._diagnostic_dispatcher
        if dispatcher is None:
            self.run_slice_arrangement_verification()
            return
        self._capture_active_diagnostic_check()
        check = self._active_diagnostic_check()
        if check is None:
            return
        self._diagnostic_generation += 1
        generation = self._diagnostic_generation
        self._diagnostic_cancel_requested = False
        configured_batches = int(check.arrangement_batches)
        self._arrangement_run = {
            "generation": generation,
            "check_id": check.check_id,
            "check": check,
            "config": work[0],
            "report": work[1],
            "geometry_revision": self._current_geometry_revision(),
            "remaining_batches": configured_batches or None,
            "waiting_for_render": False,
            "native_active": False,
        }
        self.diagnostic_running = True
        self.diagnostic_execution_state = "running"
        check.execution_state = "running"
        check.execution_stop_reason = None
        self.status_text = "Full-view arrangement verification running…"
        self.diagnostic_summary_text = "**Verifying the full visible arrangement…**"
        self._start_next_arrangement_batch(generation)

    @staticmethod
    def _arrangement_progress_signature(report):
        """Return progress fields that may change after work or subdivision."""
        return tuple(int(report.get(name, 0) or 0) for name in (
            "verification_tiles_processed", "verification_tiles_queued",
            "verified_arrangement_page_count",
            "subdivided_verification_page_count",
            "incomplete_verification_page_count"))

    def _start_next_arrangement_batch(self, generation) -> None:
        """Start one native batch after pending view work has released the model."""
        run = self._arrangement_run
        if (self._closed or run is None or generation != run["generation"] or
                generation != self._diagnostic_generation or
                self.diagnostic_execution_state != "running"):
            return
        if self._render_running or self.is_rendering:
            run["waiting_for_render"] = True
            return
        run["waiting_for_render"] = False
        run["native_active"] = True
        self.is_rendering = True
        prior_signature = self._arrangement_progress_signature(run["report"])
        dispatcher = self._diagnostic_dispatcher

        def worker():
            try:
                def progress(done, total):
                    dispatcher(lambda done=done, total=total:
                               self._publish_arrangement_page_progress(
                                   generation, done, total))

                payload = ("completed", self._compute_arrangement_verification(
                    run["config"], run["report"], progress=progress,
                    cancelled=lambda:
                        self._diagnostic_cancel_requested or
                        generation != self._diagnostic_generation,
                    check=run["check"], batch_limit_override=1))
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except Exception as exc:
                payload = ("failed", _worker_failure_text(exc))
            run["native_active"] = False
            dispatcher(lambda: self._finish_arrangement_batch(
                generation, payload, prior_signature))

        Thread(target=worker, name="aleathor-arrangement-verification",
               daemon=True).start()

    def pause_arrangement_verification(self) -> None:
        """Request a cooperative pause while retaining completed evidence."""
        if not self.diagnostic_running or self._arrangement_run is None:
            return
        self.diagnostic_execution_state = "pausing"
        self._arrangement_run["check"].execution_state = "pausing"
        self._diagnostic_cancel_requested = True
        if self._arrangement_run.get("native_active", False):
            try:
                self.viewer.model._ensure_sys()
                self.viewer.model._sys.request_interrupt()
            except (AttributeError, RuntimeError):
                pass
        self.status_text = "Pausing full verification…"
        if (not self._arrangement_run.get("native_active", False) and
                (not self.is_rendering or
                 self._arrangement_run.get("waiting_for_render", False))):
            check = self._arrangement_run["check"]
            self.diagnostic_running = False
            self.diagnostic_execution_state = "paused"
            check.execution_state = "paused"
            check.execution_stop_reason = "paused_by_user"
            self._arrangement_run = None
            self.status_text = "Paused by you · completed evidence was retained."

    def _finish_arrangement_batch(
            self, generation, payload, prior_signature) -> None:
        """Publish one safe-boundary snapshot and decide the next action."""
        run = self._arrangement_run
        if self._closed or run is None or generation != run["generation"]:
            return
        if generation != self._diagnostic_generation:
            self.is_rendering = False
            self.diagnostic_running = False
            self.diagnostic_execution_state = "stopped"
            run["check"].execution_state = "stopped"
            run["check"].execution_stop_reason = "run_invalidated"
            self._arrangement_run = None
            return
        self.is_rendering = False
        state, value = payload
        pause_requested = bool(
            self._diagnostic_cancel_requested or
            self.diagnostic_execution_state == "pausing")
        self._diagnostic_cancel_requested = False
        check = run["check"]

        if (state == "completed" and
                run["geometry_revision"] != self._current_geometry_revision()):
            state, value = "failed", "geometry changed while verification was running"
        if state == "failed":
            self.diagnostic_running = False
            self.diagnostic_execution_state = "failed"
            check.execution_state = "failed"
            check.execution_stop_reason = str(value)
            self._arrangement_run = None
            self._restore_active_diagnostic_projection()
            self.status_text = "Full-view arrangement verification failed: {}".format(
                value)
            if self._resume_pending_navigation():
                return
            self._resume_pending_diagnostic_focus()
            return
        if state == "cancelled" or value is None:
            self.diagnostic_running = False
            self.diagnostic_execution_state = "paused"
            check.execution_state = "paused"
            check.execution_stop_reason = "paused_by_user"
            self._arrangement_run = None
            self._restore_active_diagnostic_projection()
            self.status_text = "Paused by you · completed evidence was retained."
            if self._resume_pending_navigation():
                return
            self._resume_pending_diagnostic_focus()
            return

        run["report"] = value
        self._publish_arrangement_progress(value, generation=generation)
        remaining = run["remaining_batches"]
        if remaining is not None:
            remaining -= 1
            run["remaining_batches"] = remaining

        has_more = bool(value.get("verification_has_more", False))
        if pause_requested:
            self.diagnostic_running = False
            self.diagnostic_execution_state = "paused"
            check.execution_state = "paused"
            check.execution_stop_reason = "paused_by_user"
            self._arrangement_run = None
            self._publish_arrangement_diagnostics(value)
            self.status_text = (
                "Paused by you · progress retained with {} region(s) queued."
                .format(value.get("verification_tiles_queued", 0)))
            if self._resume_pending_navigation():
                return
            self._resume_pending_diagnostic_focus()
            return

        if not has_more:
            self.diagnostic_running = False
            complete = bool(value.get("arrangement_complete", False))
            self.diagnostic_execution_state = "completed" if complete else "stopped"
            check.execution_state = self.diagnostic_execution_state
            check.execution_stop_reason = value.get("verification_stop_reason")
            self._arrangement_run = None
            self._publish_arrangement_diagnostics(value)
            if self._resume_pending_navigation():
                return
            self._resume_pending_diagnostic_focus()
            return

        signature = self._arrangement_progress_signature(value)
        if signature == prior_signature:
            self.diagnostic_running = False
            self.diagnostic_execution_state = "stopped"
            check.execution_state = "stopped"
            check.execution_stop_reason = "no_progress"
            self._arrangement_run = None
            self._publish_arrangement_diagnostics(value)
            self.status_text = (
                "Verification stopped because the last batch made no progress; "
                "completed evidence was retained.")
            if self._resume_pending_navigation():
                return
            self._resume_pending_diagnostic_focus()
            return

        if remaining == 0:
            self.diagnostic_running = False
            self.diagnostic_execution_state = "stopped"
            check.execution_state = "stopped"
            check.execution_stop_reason = "configured_run_limit"
            self._arrangement_run = None
            self._publish_arrangement_diagnostics(value)
            self.status_text = (
                "Stopped at the saved configured run limit with {} region(s) "
                "queued. Continue when ready.".format(
                    value.get("verification_tiles_queued", 0)))
            if self._resume_pending_navigation():
                return
            self._resume_pending_diagnostic_focus()
            return

        if self._pending_navigation is not None:
            run["waiting_for_render"] = True
            if self._resume_pending_navigation():
                return
        self._resume_pending_diagnostic_focus()
        if self._render_running or self.is_rendering:
            run["waiting_for_render"] = True
            return
        dispatcher = self._diagnostic_dispatcher
        dispatcher(lambda: self._start_next_arrangement_batch(generation))

    def cancel_bounded_diagnostics(self, *, silent: bool = False) -> None:
        """Request cancellation of the active cooperative native diagnostic call."""
        if not self.diagnostic_running:
            return
        if self._arrangement_run is not None:
            self.pause_arrangement_verification()
            return
        self._diagnostic_cancel_requested = True
        try:
            self.viewer.model._ensure_sys()
            self.viewer.model._sys.request_interrupt()
        except (AttributeError, RuntimeError):
            pass
        if not silent:
            self.status_text = "Cancelling bounded diagnostics…"

    def cancel_current_action(self) -> None:
        """Request cancellation of whichever long-running action owns the UI."""
        if not self.is_rendering:
            return
        self._pending_navigation = None
        if self.diagnostic_running:
            self.cancel_bounded_diagnostics()
            return
        if self._render_running:
            self._render_cancel_requested = True
        try:
            self.viewer.model._ensure_sys()
            self.viewer.model._sys.request_interrupt()
        except (AttributeError, RuntimeError):
            pass
        self.status_text = "Cancelling current action…"

    def _publish_diagnostic_progress(self, generation, done, total) -> None:
        """Publish worker progress only for the currently active run."""
        if (self._closed or generation != self._diagnostic_generation or
                not self.diagnostic_running):
            return
        self.status_text = (
            "Screen complete · verification page {} of {} completed…"
            .format(done, total))
        self.diagnostic_summary_text = (
            "**Screen complete · verification in progress:** page {} of {}.  \n"
            "Results are partial until every planned page completes."
            .format(done, total))

    def _publish_arrangement_page_progress(self, generation, done, total) -> None:
        if (self._closed or generation != self._diagnostic_generation or
                not self.diagnostic_running):
            return
        self.status_text = (
            "Full-view arrangement page {} of {} completed…".format(
                done, total))
        self.diagnostic_summary_text = (
            "**Full-view arrangement verification in progress:** page {} of "
            "{}.  \nA clean verdict requires every planned page to complete."
            .format(done, total))

    def _finish_bounded_diagnostics(
            self, generation, payload, config=None, check_settings=None,
            parent_check_id=None, parent_finding_key=None) -> None:
        if self._closed:
            return
        if generation != self._diagnostic_generation:
            # Stale completion must not touch a newer run's result or status.
            if self.diagnostic_stale:
                self.diagnostic_running = False
                self.is_rendering = False
            return
        self.diagnostic_running = False
        self.is_rendering = False
        self._diagnostic_cancel_requested = False
        state, value = payload
        if state == "completed":
            self._publish_bounded_diagnostics(
                *value, config=config, check_settings=check_settings,
                parent_check_id=parent_check_id,
                parent_finding_key=parent_finding_key)
            if parent_check_id is not None:
                self.status_text = "Local follow-up · " + self.status_text
        elif state == "cancelled":
            self._restore_active_diagnostic_projection()
            self.status_text = "Bounded diagnostics cancelled."
        else:
            self._restore_active_diagnostic_projection()
            self.status_text = "Bounded diagnostics failed: {}".format(value)
        if self._resume_pending_navigation():
            return
        self._resume_pending_diagnostic_focus()

    def _finish_arrangement_verification(self, generation, payload) -> None:
        if self._closed:
            return
        if generation != self._diagnostic_generation:
            if self.diagnostic_stale:
                self.diagnostic_running = False
                self.is_rendering = False
            return
        self.diagnostic_running = False
        self.is_rendering = False
        self._diagnostic_cancel_requested = False
        state, value = payload
        if state == "completed":
            self._publish_arrangement_diagnostics(value)
        elif state == "cancelled":
            self._restore_active_diagnostic_projection()
            self.status_text = "Full-view arrangement verification cancelled."
        else:
            self._restore_active_diagnostic_projection()
            self.status_text = (
                "Full-view arrangement verification failed: {}".format(value))
        if self._resume_pending_navigation():
            return
        self._resume_pending_diagnostic_focus()

    def _finish_deep_scan(self, generation, payload) -> None:
        if self._closed:
            return
        if generation != self._diagnostic_generation:
            if self.diagnostic_stale:
                self.diagnostic_running = False
                self.is_rendering = False
            return
        self.diagnostic_running = False
        self.is_rendering = False
        self._diagnostic_cancel_requested = False
        state, value = payload
        if state == "completed":
            self._publish_deep_diagnostics(*value)
        elif state == "cancelled":
            self.status_text = "Deep scan cancelled."
        else:
            self.status_text = "Deep scan failed: {}".format(value)
        if self._resume_pending_navigation():
            return
        self._resume_pending_diagnostic_focus()

    def _diagnostic_work(self):
        raw = self._raw_result
        if raw is None:
            self.status_text = "Render a slice before running diagnostics."
            return None
        config = self._current_config()
        return self._diagnostic_work_for_config(config)

    def _diagnostic_work_for_config(self, config):
        raw = self._raw_result
        if raw is None:
            self.status_text = "Render a slice before running diagnostics."
            return None
        quality = str(self.diagnostic_quality)
        profile_tiles = {"Fast": 32, "Balanced": 128, "Thorough": 256}
        profile_components = {"Fast": 16, "Balanced": 128,
                              "Thorough": 512}
        return (config, self._diagnostic_resolution(raw.stats.resolution),
                min(int(self.diagnostic_max_tiles), profile_tiles[quality]),
                min(int(self.diagnostic_max_components),
                    profile_components[quality]),
                self._diagnostic_required_domain(config))

    def _arrangement_work(self):
        if not self._require_current_diagnostics("resume verification"):
            return None
        if self._raw_result is None:
            self.status_text = "Render a slice before verifying its arrangement."
            return None
        report = self.transition_diagnostic_report
        if report is None:
            self.status_text = (
                "Screen the visible slice before full arrangement verification.")
            return None
        if report.get("arrangement_complete", False):
            self.status_text = "The full visible arrangement is already verified."
            return None
        check = self._active_diagnostic_check()
        config = check.config if check is not None else self._current_config()
        return config, report

    def _compute_arrangement_verification(
            self, config, report, *, progress=None, cancelled=None,
            batch_complete=None, check=None, batch_limit_override=None):
        """Process one bounded viewer tranche of full-view pages."""
        check = self._active_diagnostic_check() if check is None else check
        captured = bool(
            check is not None and check.config == config and
            check.continuation_settings_captured)
        policy = (dict(check.resolved_policy) if captured and
                  check.resolved_policy is not None else
                  self._transition_diagnostic_policy(config))
        plane = config.plane
        plane_kwargs = ({"axis": plane.axis, "value": plane.value}
                        if plane.axis is not None else
                        {"origin": plane.origin, "normal": plane.normal,
                         "up": plane.up})
        batch_limit = (
            int(batch_limit_override) if batch_limit_override is not None else
            int(check.arrangement_batches if captured else
                self.diagnostic_arrangement_batches))
        result = report
        resume = bool(
            report.get("verification_scope") == "full_view" and
            report.get("verification_has_more", False))
        prior_plan = report.get("verification_plan", {}) if resume else {}
        tile_span = float(prior_plan.get(
            "max_tile_span", check.arrangement_tile_span if captured else
            self.diagnostic_arrangement_tile_span))
        subdivision_depth = int(prior_plan.get(
            "max_subdivision_depth",
            check.arrangement_subdivision_depth if captured else
            self.diagnostic_arrangement_subdivision_depth))
        tile_options = self._critical_tile_options(
            config, policy, policy["max_components"], tile_span=tile_span)
        completed_batches = 0
        last_autosave = perf_counter()
        self._arrangement_autosave_error = None
        while True:
            result = self.viewer.model.analysis.verify_slice_arrangement(
                result, **plane_kwargs, bounds=config.bounds,
                max_tile_span=tile_span,
                max_tiles=policy["batch_size"],
                rays_per_tile=policy["local_rays"],
                max_findings=policy["global_max_findings"],
                tile_options=tile_options, resume=resume,
                max_workers=policy["max_workers"],
                max_parallel_scratch_bytes=
                    policy["max_parallel_scratch_bytes"],
                max_subdivision_depth=subdivision_depth,
                progress=progress, cancelled=cancelled)
            self._mark_boundary_only_critical_overlaps(result, plane)
            completed_batches += 1
            if batch_complete is not None:
                batch_complete(result)
            stopping = bool(
                not result.get("verification_has_more", False) or
                (batch_limit and completed_batches >= batch_limit) or
                (cancelled is not None and cancelled()))
            now = perf_counter()
            if (self._arrangement_checkpoint_armed and
                    (stopping or now - last_autosave >=
                     float(self.diagnostic_checkpoint_autosave_seconds))):
                self._autosave_arrangement_checkpoint(result)
                last_autosave = now
            if stopping:
                return result
            resume = True

    def _compute_bounded_diagnostics(
            self, config, resolution, max_tiles, max_components,
            required_domain, *, transition_progress=None,
            transition_cancelled=None, transition_policy=None):
        grid = self._diagnostic_fast_grid(config, resolution)
        refined = self.viewer.model.slice.refine_tile_coverage(grid, max_tiles=max_tiles)
        report = self.viewer.model.slice.diagnostic_components(
            refined, max_components=max_components, required_domain=required_domain)
        transitions = self._compute_transition_diagnostics(
            config, max_components, progress=transition_progress,
            cancelled=transition_cancelled, policy=transition_policy)
        return refined, report, resolution, transitions

    def _compute_transition_diagnostics(
            self, config, max_components, *, progress=None, cancelled=None,
            policy=None):
        """Run a coarse screen followed by bounded component-local pages."""
        plane = config.plane
        policy = (dict(policy) if policy is not None else
                  self._transition_diagnostic_policy(config))
        policy["max_components"] = min(
            policy["max_components"], max(1, int(max_components)))
        ray_count = policy["ray_count"]
        span = min(abs(config.bounds[1] - config.bounds[0]),
                   abs(config.bounds[3] - config.bounds[2]))
        plane_kwargs = ({"axis": plane.axis, "value": plane.value}
                        if plane.axis is not None else
                        {"origin": plane.origin, "normal": plane.normal,
                         "up": plane.up})
        coarse_options = dict(
            bounds=config.bounds,
            horizontal_rays=ray_count, vertical_rays=ray_count,
            max_rays=2 * ray_count, max_events=policy["max_events"],
            max_events_per_ray=512, max_findings=policy["max_findings"],
            max_components=policy["max_components"],
            max_output_bytes=policy["max_output_bytes"],
            max_scratch_bytes=policy["max_scratch_bytes"],
            max_coverage_fallbacks=policy["max_findings"],
            max_coverage_hits=64,
            coverage_uniform_probes_per_ray=policy["coverage_probes"],
            coverage_probe_selected_intervals=
                policy["selected_interval_probes"],
            max_coverage_probes=policy["max_coverage_probes"],
            max_coverage_findings=policy["max_findings"],
            max_coverage_components=policy["max_components"],
            max_component_links=policy["max_findings"],
            enable_critical_refinement=False,
            max_refinement_frontiers=policy["max_refinement_frontiers"])
        coarse = self.viewer.model.analysis.screen_slice_transitions(
            **plane_kwargs, **coarse_options)
        tile_span = policy["tile_span"]
        if not math.isfinite(tile_span) or tile_span <= 0.0:
            raise ValueError("Critical tile span must be finite and positive")
        tile_options = self._critical_tile_options(
            config, policy, max_components, tile_span=tile_span)
        verification = self.viewer.model.analysis.verify_slice_transition_components(
            coarse, **plane_kwargs, bounds=config.bounds,
            max_tile_span=tile_span,
            max_tiles=policy["batch_size"],
            rays_per_tile=policy["local_rays"],
            max_findings=policy["global_max_findings"],
            tile_options=tile_options,
            priority_points=((0.5 * (config.bounds[0] + config.bounds[1]),
                              0.5 * (config.bounds[2] + config.bounds[3])),),
            max_workers=policy["max_workers"],
            max_parallel_scratch_bytes=policy["max_parallel_scratch_bytes"],
            progress=progress, cancelled=cancelled)
        batch_limit = policy["batch_limit"]
        completed_batches = 1
        while (verification.get("verification_has_more", False) and
               (batch_limit == 0 or completed_batches < batch_limit) and
               not (cancelled is not None and cancelled())):
            verification = (
                self.viewer.model.analysis.verify_slice_transition_components(
                    verification, **plane_kwargs, bounds=config.bounds,
                    max_tile_span=tile_span,
                    max_tiles=policy["batch_size"],
                    rays_per_tile=policy["local_rays"],
                    max_findings=policy["global_max_findings"],
                    tile_options=tile_options,
                    priority_points=(
                        (0.5 * (config.bounds[0] + config.bounds[1]),
                         0.5 * (config.bounds[2] + config.bounds[3])),),
                    resume=True, max_workers=policy["max_workers"],
                    max_parallel_scratch_bytes=
                        policy["max_parallel_scratch_bytes"],
                    progress=progress, cancelled=cancelled))
            completed_batches += 1
        if (verification.get("verification_has_more", False) and
                cancelled is not None and cancelled()):
            verification = dict(verification)
            verification.update(
                verification_complete=False,
                verification_stop_reason="cancelled",
                critical_complete=False,
                critical_stop_reason="cancelled",
                complete=False)
        self._mark_boundary_only_critical_overlaps(verification, plane)
        return verification

    def _mark_boundary_only_critical_overlaps(self, report, plane):
        """Keep point-only overlap claims out of the viewer's issue glyphs."""
        u_axis, v_axis, _normal = plane.basis()
        for finding in report.get("critical_findings", ()):
            if (finding.get("category") != "overlap" or
                    "visualization_status" in finding):
                continue
            # Transition before/after points are universe-local for filled
            # occurrences. Reconstruct the tested after-side point from the
            # world-space crossing and its world-space probe direction.
            point = finding.get("world_point")
            if (point is not None and
                    finding.get("before_point") != finding.get("after_point") and
                    finding.get("probe_direction") is not None):
                distance = float(finding.get("probe_distance") or 0.0)
                direction = finding["probe_direction"]
                point = tuple(float(point[axis]) + distance * float(direction[axis])
                              for axis in range(3))
            radius = float(finding.get("probe_radius") or
                           finding.get("probe_distance") or 0.0)
            if point is None or not math.isfinite(radius) or radius <= 0.0:
                continue
            try:
                center = self.viewer.model.analysis.coverage_at(*point)
                if center["kind"] != "overlap":
                    finding["visualization_status"] = "retained"
                    continue
                boundary_only = True
                for scale in (0.01 * radius, 0.25 * radius, radius):
                    pair_unique = False
                    for direction in (u_axis, v_axis):
                        pair_kinds = []
                        for sign in (-1.0, 1.0):
                            probe = tuple(
                                float(point[axis]) + sign * scale * direction[axis]
                                for axis in range(3))
                            pair_kinds.append(
                                self.viewer.model.analysis.coverage_at(
                                    *probe)["kind"])
                        if pair_kinds == ["unique", "unique"]:
                            pair_unique = True
                            break
                    if not pair_unique:
                        boundary_only = False
                        break
                finding["visualization_status"] = (
                    "boundary_only" if boundary_only else "retained")
            except (RuntimeError, ValueError):
                # Unavailable support evidence must not hide a finding.
                continue

    def _transition_diagnostic_policy(self, config):
        """Resolve one opinionated profile within the advanced safety caps."""
        profiles = {
            "Fast": dict(
                ray_spacing=10.0, ray_cap=64, tile_span=1.0,
                local_rays=4, batches=1, curves=256, critical_points=256,
                critical_probes=512, local_findings=128, curve_pairs=4096,
                sector_witnesses=1024, coverage_probes=2,
                selected_interval_probes=False, max_events=65_536,
                max_findings=2048, output_bytes=8 * 1024 * 1024,
                scratch_bytes=16 * 1024 * 1024,
                critical_scratch_bytes=8 * 1024 * 1024),
            "Balanced": dict(
                ray_spacing=2.5, ray_cap=256, tile_span=0.2,
                local_rays=8, batches=0, curves=512, critical_points=512,
                critical_probes=1024, local_findings=256,
                curve_pairs=8192, sector_witnesses=2048,
                coverage_probes=2, selected_interval_probes=False,
                max_events=1_000_000, max_findings=4096,
                output_bytes=16 * 1024 * 1024,
                scratch_bytes=32 * 1024 * 1024,
                critical_scratch_bytes=8 * 1024 * 1024),
            "Thorough": dict(
                ray_spacing=1.0, ray_cap=512, tile_span=0.1,
                local_rays=12, batches=0, curves=1024,
                critical_points=1024, critical_probes=2048,
                local_findings=512, curve_pairs=32_768,
                sector_witnesses=4096, coverage_probes=8,
                selected_interval_probes=True, max_events=2_000_000,
                max_findings=10_000, output_bytes=32 * 1024 * 1024,
                scratch_bytes=64 * 1024 * 1024,
                critical_scratch_bytes=16 * 1024 * 1024),
        }
        selected = profiles[str(self.diagnostic_quality)]
        workers = self._diagnostic_worker_limit()
        width = max(abs(config.bounds[1] - config.bounds[0]),
                    abs(config.bounds[3] - config.bounds[2]))
        derived_rays = max(8, int(math.ceil(width /
                                            selected["ray_spacing"])) + 1)
        advanced_batches = int(self.diagnostic_verification_batches)
        profile_batches = int(selected["batches"])
        batch_limit = (profile_batches if profile_batches else
                       advanced_batches)
        if profile_batches and advanced_batches:
            batch_limit = min(profile_batches, advanced_batches)
        max_components = min(int(self.diagnostic_max_components),
                             int(selected["max_findings"]))
        occurrence_discovery = (
            "exhaustive"
            if self.diagnostic_occurrence_discovery ==
                "Exhaustive discovery (experimental)"
            else "sampled")
        return {
            "ray_count": min(derived_rays, int(selected["ray_cap"]),
                             int(self.diagnostic_transition_rays)),
            "tile_span": min(float(selected["tile_span"]),
                             float(self.diagnostic_critical_tile_span)),
            "local_rays": int(selected["local_rays"]),
            "batch_size": int(self.diagnostic_max_critical_tiles) or max(8, workers),
            "batch_limit": batch_limit,
            "max_workers": workers,
            "max_parallel_scratch_bytes": int(self.diagnostic_parallel_scratch_bytes),
            "max_curves_per_tile": min(
                int(selected["curves"]),
                int(self.diagnostic_max_curves_per_tile)),
            "occurrence_discovery": occurrence_discovery,
            "max_exhaustive_occurrence_hits": int(
                self.diagnostic_max_exhaustive_occurrence_hits),
            "critical_scratch_bytes": min(
                int(selected["critical_scratch_bytes"]),
                int(self.diagnostic_critical_scratch_bytes)),
            "max_critical_points": int(selected["critical_points"]),
            "max_critical_probes": int(selected["critical_probes"]),
            "local_max_findings": int(selected["local_findings"]),
            "global_max_findings": int(selected["max_findings"]),
            "max_curve_pairs": int(selected["curve_pairs"]),
            "max_sector_witnesses": int(selected["sector_witnesses"]),
            "coverage_probes": int(selected["coverage_probes"]),
            "selected_interval_probes": bool(
                selected["selected_interval_probes"]),
            "max_events": int(selected["max_events"]),
            "max_findings": int(selected["max_findings"]),
            "max_components": max_components,
            "max_output_bytes": int(selected["output_bytes"]),
            "max_scratch_bytes": min(
                int(selected["scratch_bytes"]),
                max(16 * 1024 * 1024,
                    int(self.diagnostic_critical_scratch_bytes) * 4)),
            "max_coverage_probes": min(
                int(selected["max_findings"]), 4096),
            "max_refinement_frontiers": min(
                int(selected["max_findings"]), 1024),
        }

    @staticmethod
    def _critical_tile_options(config, policy, max_components, *, tile_span):
        """Build the shared native per-page budget for both verification modes."""
        span = min(abs(config.bounds[1] - config.bounds[0]),
                   abs(config.bounds[3] - config.bounds[2]))
        return dict(
            max_events=4096, max_events_per_ray=256,
            max_findings=128,
            max_components=max(1, int(max_components)),
            max_output_bytes=2 * 1024 * 1024,
            max_scratch_bytes=4 * 1024 * 1024,
            max_coverage_fallbacks=128, max_coverage_hits=64,
            max_coverage_probes=256, max_coverage_findings=128,
            max_coverage_components=max(1, int(max_components)),
            max_component_links=128,
            max_refinement_frontiers=16, max_critical_tiles=16,
            max_critical_tile_sources=32,
            max_critical_scratch_bytes=policy["critical_scratch_bytes"],
            max_curves_per_tile=policy["max_curves_per_tile"],
            max_critical_points=policy["max_critical_points"],
            max_critical_probes=policy["max_critical_probes"],
            max_critical_findings=policy["local_max_findings"],
            max_critical_boundary_evidence=policy["local_max_findings"],
            max_curve_pairs=policy["max_curve_pairs"],
            max_critical_sector_witnesses=policy["max_sector_witnesses"],
            occurrence_discovery=policy.get(
                "occurrence_discovery", "sampled"),
            max_exhaustive_occurrence_hits=policy.get(
                "max_exhaustive_occurrence_hits", 256),
            critical_tile_padding=0.05 * min(span, tile_span),
            critical_probe_radius=5e-4 * span,
        )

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

    def _publish_bounded_diagnostics(
            self, refined, report, resolution, transitions, *, config=None,
            check_settings=None, parent_check_id=None,
            parent_finding_key=None) -> None:
        config = self._current_config() if config is None else config
        check = self._new_diagnostic_check(
            config, check_settings, parent_check_id=parent_check_id,
            parent_finding_key=parent_finding_key)
        self._diagnostic_geometry_revision = self._current_geometry_revision()
        self.diagnostic_stale = False
        self.diagnostic_grid = refined
        self.diagnostic_report = report
        self.transition_diagnostic_report = transitions
        self.diagnostic_critical_confirmation = None
        self.deep_diagnostic_grid = None
        self.deep_diagnostic_report = None
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = -1
        self.diagnostic_selected_native_kind = ""
        self.diagnostic_selected_bounds = None
        self.diagnostic_detail_text = diagnostic_component_explanation_text(None)
        self.diagnostic_execution_state = "ready"
        check.execution_state = "ready"
        check.execution_stop_reason = None
        self._clear_selected_critical_artifacts()
        self._sync_diagnostic_review_and_followups()
        self.diagnostic_summary_text = diagnostic_summary_text(
            report, transitions)
        components = report["published_component_count"]
        confirmed = sum(str(item["evidence_level"]).startswith("confirmed")
                        for item in report["components"])
        critical_count = len(transitions.get("critical_findings", ()))
        verified_pages = transitions.get("verification_tiles_processed", 0)
        total_pages = transitions.get("verification_tile_count", 0)
        critical_suffix = "; verification {}/{} {}".format(
            verified_pages, total_pages,
            ("complete" if transitions.get("critical_complete", False) else
             "incomplete ({})".format(
                 transitions.get("critical_stop_reason", "unknown"))))
        self.status_text = (
            "Bounded diagnostics: {} component(s), {} confirmed, {} critical "
            "boundary finding(s), {} provisional pixel(s), fast grid {} × {}{}{}."
            .format(components, confirmed, critical_count,
                    report["provisional_pixels"], *resolution,
                    "; coverage incomplete" if report["incomplete"] else "",
                    critical_suffix))
        check.inspection_bounds = tuple(check.config.bounds)
        self._capture_active_diagnostic_check()
        self._enforce_diagnostic_grid_budget()
        self._update_diagnostic_navigator()

    def _publish_arrangement_progress(self, transitions, *, generation=None):
        """Publish one immutable batch receipt and refresh the spatial map."""
        if (generation is not None and
                (self._closed or generation != self._diagnostic_generation or
                 not self.diagnostic_running)):
            return
        if self._diagnostics_are_stale():
            return
        self.transition_diagnostic_report = transitions
        self.diagnostic_summary_text = diagnostic_summary_text(
            self.diagnostic_report, transitions)
        verified = transitions.get("verified_arrangement_page_count", 0)
        processed = transitions.get("verification_tiles_processed", 0)
        queued = transitions.get("verification_tiles_queued", 0)
        self.status_text = (
            "Full-view arrangement: {} completed leaf page(s), {} processed, "
            "{} queued…".format(verified, processed, queued))
        self._capture_active_diagnostic_check()
        self._enforce_diagnostic_grid_budget()

    def _publish_arrangement_diagnostics(self, transitions) -> None:
        self._ensure_automatic_checkpoint_filename()
        self._publish_arrangement_progress(transitions)
        if (transitions.get("arrangement_complete", False) and
                transitions.get("occurrence_enumeration_complete", False)):
            self.status_text = (
                "Full visible arrangement verified: {} page(s), {} critical "
                "finding(s).".format(
                    transitions.get("verified_arrangement_page_count", 0),
                    len(transitions.get("critical_findings", ()))))
        elif transitions.get("arrangement_complete", False):
            self.status_text = (
                "All {} planned page(s) completed with sampled occurrence "
                "discovery; {} critical finding(s). A clean certification is "
                "not available.".format(
                    transitions.get("verified_arrangement_page_count", 0),
                    len(transitions.get("critical_findings", ()))))
        elif transitions.get("verification_stop_reason") == "cancelled":
            self.status_text = (
                "Full-view arrangement verification cancelled; progress was "
                "retained with {} page(s) queued.".format(
                    transitions.get("verification_tiles_queued", 0)))
        elif transitions.get("verification_has_more", False):
            self.status_text = (
                "Full-view arrangement paused with {} page(s) queued; use "
                "Resume full arrangement verification.".format(
                    transitions.get("verification_tiles_queued", 0)))
        else:
            self.status_text = (
                "Full-view arrangement is incomplete: {}.".format(
                    transitions.get("verification_stop_reason", "unknown")))
        if self._arrangement_autosave_error is not None:
            self.status_text += " Checkpoint autosave failed: {}".format(
                self._arrangement_autosave_error)
        if self._arrangement_checkpoint_name_error is not None:
            self.status_text += " Automatic checkpoint name unavailable: {}".format(
                self._arrangement_checkpoint_name_error)
        self._capture_active_diagnostic_check()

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
        self._capture_active_diagnostic_check()
        self._enforce_diagnostic_grid_budget()

    def clear_bounded_diagnostics(self) -> None:
        """Remove the active retained check without changing the render."""
        self.remove_active_diagnostic_check()

    def _diagnostic_workspace_check_document(self, check):
        compact_grid = self._compact_diagnostic_grid(check.diagnostic_grid)
        compact_deep_grid = self._compact_diagnostic_grid(check.deep_grid)
        return {
            "check_id": check.check_id,
            "sequence": check.sequence,
            "created_at": check.created_at,
            "config": check.config.to_dict(),
            "model_identity": check.model_identity,
            "geometry_revision": check.geometry_revision,
            "quality": check.quality,
            "required_domain": check.required_domain,
            "resolved_policy": check.resolved_policy,
            "arrangement_batches": check.arrangement_batches,
            "arrangement_tile_span": check.arrangement_tile_span,
            "arrangement_subdivision_depth":
                check.arrangement_subdivision_depth,
            "continuation_settings_captured":
                check.continuation_settings_captured,
            "execution_state": check.execution_state,
            "execution_stop_reason": check.execution_stop_reason,
            "parent_check_id": check.parent_check_id,
            "parent_finding_key": check.parent_finding_key,
            "child_check_ids": check.child_check_ids,
            "review_annotations": check.review_annotations,
            "followups": [{
                "followup_id": item.followup_id,
                "created_at": item.created_at,
                "kind": item.kind,
                "finding_key": item.finding_key,
                "geometry_revision": item.geometry_revision,
                "summary": item.summary,
                "result": item.result,
            } for item in check.followups],
            "diagnostic_grid": compact_grid,
            "diagnostic_report": check.diagnostic_report,
            "transition_report": check.transition_report,
            "critical_confirmation": check.critical_confirmation,
            "deep_grid": compact_deep_grid,
            "deep_report": check.deep_report,
            "native_slice_report": check.native_slice_report,
            "native_slice_status": check.native_slice_status,
            "selection": {
                "component_index": check.selected_component_index,
                "critical_index": check.selected_critical_index,
                "native_kind": check.selected_native_kind,
                "bounds": check.selected_bounds,
            },
            "detail_text": check.detail_text,
            "evidence_text": check.evidence_text,
            "cards_text": check.cards_text,
            "summary_text": check.summary_text,
            "inspection_bounds": check.inspection_bounds,
            "stale": check.stale,
            "heavy_data_evicted": True,
        }

    def diagnostic_workspace_document(self):
        """Build a compact, versioned session workspace document."""
        self._capture_active_diagnostic_check()
        return _json_safe({
            "schema": "aleathor.geometry-investigation-workspace.v3",
            "model": _diagnostic_model_identity(self.viewer.model),
            "active_check_id": self.diagnostic_active_check_id,
            "checks": [self._diagnostic_workspace_check_document(check)
                       for check in self.diagnostic_checks],
        })

    def export_diagnostic_workspace(self) -> None:
        """Persist retained checks without storing their large raster arrays."""
        try:
            filename = filename_with_suffix(
                self.diagnostic_workspace_filename,
                "geometry_investigation.json", ".json")
            document = self.diagnostic_workspace_document()
            write_json(filename, document)
            self.status_text = "Geometry investigation saved to {}.".format(
                filename)
        except (OSError, TypeError, ValueError) as exc:
            self.status_text = "Geometry investigation save failed: {}".format(exc)

    def _investigation_export_markdown(self, check, *, image_filename=None):
        """Build a readable, backend-neutral report for one retained check."""
        snapshot = check.investigation_snapshot
        if snapshot is None:
            raise ValueError("the selected check has no investigation evidence")
        plane = check.config.plane
        if plane.axis is not None:
            plane_text = "{} = {:.12g}".format(
                plane.axis.upper(), float(plane.value))
        else:
            plane_text = (
                "origin {} · normal {} · up {}".format(
                    tuple(plane.origin), tuple(plane.normal), tuple(plane.up)))
        checked_bounds = check.required_domain or check.config.bounds
        validity = ("Historical — geometry has changed" if check.stale else
                    "Current geometry revision")
        rows = diagnostic_result_catalog(
            check.diagnostic_report, check.transition_report,
            maximum=1_000_000,
            investigation_snapshot=snapshot)["rows"]
        lines = [
            "# Geometry investigation — check {}".format(check.sequence),
            "",
            "## Verdict",
            "",
            snapshot.verdict.headline,
            "",
            "## Checked scope",
            "",
            "- Plane: {}".format(plane_text),
            "- Bounds (plane coordinates): {}".format(
                tuple(float(value) for value in checked_bounds)),
            "- Geometry revision: {}".format(check.geometry_revision),
            "- Validity: {}".format(validity),
            "- Created: {}".format(check.created_at),
            "",
            "## Category coverage",
            "",
        ]
        for item in snapshot.coverage:
            lines.append("- {}: {}{}".format(
                item.category.capitalize(), item.state.replace("_", " "),
                " — {}".format(item.reason.replace("_", " "))
                if item.reason else ""))
        lines.extend(("", "## Findings", ""))
        if rows:
            lines.extend("{}. {}".format(index, row["label"])
                         for index, row in enumerate(rows, 1))
        else:
            lines.append("No retained findings.")
        selected = check.detail_text.strip()
        if selected:
            lines.extend(("", "## Selected finding", "", selected))
        lines.extend(("", "## Limitations", ""))
        if not snapshot.detail_available:
            lines.append(
                "- Some drawing/detail records were omitted by retention limits.")
        if not snapshot.verdict.fully_checked:
            lines.append(
                "- This check is incomplete; unchecked or unresolved scope remains.")
        if not snapshot.verdict.gaps_assessed:
            lines.append("- Gaps were not assessed by this check.")
        lines.append(
            "- Related evidence locations are not claimed to form one connected defect.")
        if check.stale:
            lines.append(
                "- The result is historical; no image was regenerated from newer geometry.")
        elif image_filename is not None:
            lines.extend(("", "## Annotated slice", "",
                          "![Annotated checked area]({})".format(image_filename)))
        return "\n".join(lines) + "\n"

    @staticmethod
    def _investigation_png_context(check):
        return {
            "check_id": check.check_id,
            "report": check.diagnostic_report,
            "grid": check.diagnostic_grid,
            "deep_report": check.deep_report,
            "deep_grid": check.deep_grid,
            "transition_report": check.transition_report,
            "native_slice_report": check.native_slice_report,
            "finding_filter": "All",
            "selected_component_index": check.selected_component_index,
            "selected_critical_index": check.selected_critical_index,
            "selected_native_kind": check.selected_native_kind,
            "plane": check.config.plane,
            "show_advanced": False,
            "show_unchecked": True,
        }

    def export_investigation(self) -> None:
        """Export Markdown, JSON evidence, and a current-revision annotated PNG."""
        self._capture_active_diagnostic_check()
        check = self._active_diagnostic_check()
        if check is None or check.investigation_snapshot is None:
            self.status_text = "Select a retained geometry check before export."
            return
        requested = Path(
            self.investigation_export_filename.strip() or
            "geometry_investigation")
        base = (requested.with_suffix("") if requested.suffix.lower() in
                {".md", ".json", ".png"} else requested)
        markdown_path = Path(str(base) + ".md")
        evidence_path = Path(str(base) + ".json")
        image_path = Path(str(base) + ".png")
        image_written = False
        self.is_rendering = True
        try:
            if not check.stale:
                bounds = tuple(check.required_domain or check.config.bounds)
                config = replace(
                    check.config,
                    viewport=Viewport2D.from_bounds(check.config.plane, bounds),
                    bounds=bounds)
                resolution = png_resolution(
                    config, mode=self.export_size_mode,
                    maximum_dimension=self.export_max_dimension,
                    width=self.export_width, height=self.export_height)
                export_png(
                    self.viewer.render_service, config,
                    filename=str(image_path), resolution=resolution,
                    write_metadata=False,
                    diagnostic_context=self._investigation_png_context(check))
                image_written = True
            evidence = {
                "schema": "aleathor.geometry-investigation-export.v1",
                "model": check.model_identity,
                "historical": bool(check.stale),
                "snapshot": asdict(check.investigation_snapshot),
                "check": self._diagnostic_workspace_check_document(check),
            }
            write_json(str(evidence_path), _json_safe(evidence))
            markdown_path.write_text(
                self._investigation_export_markdown(
                    check,
                    image_filename=image_path.name if image_written else None),
                encoding="utf-8")
        except KeyboardInterrupt:
            self.status_text = "Investigation export cancelled."
            return
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "Investigation export failed: {}".format(exc)
            return
        finally:
            self.is_rendering = False
        exported = [str(markdown_path), str(evidence_path)]
        if image_written:
            exported.append(str(image_path))
        self.status_text = "Investigation exported: {}.".format(
            ", ".join(exported))

    def _diagnostic_workspace_check_from_document(
            self, value, *, compatible, defaults):
        if not isinstance(value, dict):
            raise ValueError("workspace checks must be objects")
        check_id = str(value.get("check_id", "")).strip()
        if not check_id:
            raise ValueError("workspace check requires a check_id")
        config = ViewConfig.from_dict(value.get("config"), defaults=defaults)
        selection = value.get("selection", {})
        if not isinstance(selection, dict):
            raise ValueError("workspace check selection must be an object")
        reviews = value.get("review_annotations", {})
        if not isinstance(reviews, dict) or any(
                status not in self.param.diagnostic_review_status.objects
                for status in reviews.values()):
            raise ValueError("workspace contains an invalid review annotation")
        child_check_ids = value.get("child_check_ids", ())
        if not isinstance(child_check_ids, (list, tuple)):
            raise ValueError("workspace child check IDs must be a list")
        raw_followups = value.get("followups", ())
        if not isinstance(raw_followups, list):
            raise ValueError("workspace followups must be a list")
        followups = []
        for item in raw_followups:
            if not isinstance(item, dict):
                raise ValueError("workspace followups must be objects")
            followups.append(DiagnosticFollowUpRecord(
                followup_id=str(item["followup_id"]),
                created_at=str(item["created_at"]),
                kind=str(item["kind"]),
                finding_key=str(item["finding_key"]),
                geometry_revision=int(item["geometry_revision"]),
                summary=str(item["summary"]),
                result=str(item.get("result", "")),
            ))

        def optional_bounds(raw, name):
            if raw is None:
                return None
            bounds = tuple(float(item) for item in raw)
            if len(bounds) != 4:
                raise ValueError("{} must contain four values".format(name))
            Viewport2D.from_bounds(config.plane, bounds)
            return bounds

        bounds = optional_bounds(selection.get("bounds"), "selection bounds")
        inspection_bounds = optional_bounds(
            value.get("inspection_bounds"), "inspection bounds")
        for name in ("diagnostic_report", "transition_report", "deep_report",
                     "native_slice_report"):
            if value.get(name) is not None and not isinstance(
                    value.get(name), dict):
                raise ValueError("workspace {} must be an object".format(name))
        execution_state = str(value.get("execution_state", "ready"))
        if execution_state not in self.param.diagnostic_execution_state.objects:
            raise ValueError("workspace contains an invalid execution state")
        execution_stop_reason = value.get("execution_stop_reason")
        if execution_state in {"running", "pausing"}:
            execution_state = "paused"
            execution_stop_reason = "workspace_loaded_without_worker"
        native_report = value.get("native_slice_report")
        diagnostic_report = value.get("diagnostic_report")
        transition_report = value.get("transition_report")
        required_domain = value.get("required_domain")
        snapshot = (
            native_slice_snapshot(
                native_report, require_coverage=required_domain is not None)
            if native_report is not None else
            diagnostic_snapshot(
                diagnostic_report, transition_report,
                require_coverage=required_domain is not None)
            if diagnostic_report is not None or transition_report is not None
            else None)
        return DiagnosticCheckRecord(
            check_id=check_id,
            sequence=int(value.get("sequence", 0)),
            created_at=str(value.get("created_at", "")),
            config=config,
            geometry_revision=int(value.get("geometry_revision", 0)),
            quality=str(value.get("quality", "Fast")),
            required_domain=required_domain,
            model_identity=value.get("model_identity"),
            parent_check_id=value.get("parent_check_id"),
            parent_finding_key=value.get("parent_finding_key"),
            child_check_ids=tuple(str(item) for item in child_check_ids),
            review_annotations=dict(reviews),
            followups=tuple(followups),
            resolved_policy=value.get("resolved_policy"),
            arrangement_batches=int(value.get("arrangement_batches", 0)),
            arrangement_tile_span=float(value.get(
                "arrangement_tile_span", 0.0)),
            arrangement_subdivision_depth=int(value.get(
                "arrangement_subdivision_depth", 0)),
            continuation_settings_captured=bool(
                value.get("continuation_settings_captured", False) and
                compatible),
            execution_state=execution_state,
            execution_stop_reason=execution_stop_reason,
            diagnostic_grid=value.get("diagnostic_grid"),
            diagnostic_report=diagnostic_report,
            transition_report=transition_report,
            critical_confirmation=value.get("critical_confirmation"),
            deep_grid=value.get("deep_grid"),
            deep_report=value.get("deep_report"),
            selected_component_index=int(selection.get(
                "component_index", -1)),
            selected_critical_index=int(selection.get("critical_index", -1)),
            selected_native_kind=str(selection.get("native_kind", "")),
            selected_bounds=bounds,
            detail_text=str(value.get("detail_text", "")),
            evidence_text=str(value.get("evidence_text", "")),
            cards_text=str(value.get("cards_text", "")),
            summary_text=str(value.get("summary_text", "")),
            investigation_snapshot=snapshot,
            native_slice_report=native_report,
            native_slice_status=str(value.get("native_slice_status", "")),
            inspection_bounds=inspection_bounds,
            stale=bool(value.get("stale", False) or not compatible),
            heavy_data_evicted=True,
        )

    def load_diagnostic_workspace(self) -> None:
        """Validate and atomically replace the session's retained checks."""
        try:
            filename = filename_with_suffix(
                self.diagnostic_workspace_filename,
                "geometry_investigation.json", ".json")
            document = read_json(filename)
            if (not isinstance(document, dict) or document.get("schema") not in {
                    "aleathor.geometry-investigation-workspace.v1",
                    "aleathor.geometry-investigation-workspace.v2",
                    "aleathor.geometry-investigation-workspace.v3"}):
                raise ValueError("unsupported geometry investigation workspace")
            saved_model = document.get("model")
            current_model = _json_safe(
                _diagnostic_model_identity(self.viewer.model))
            compatible = bool(
                isinstance(saved_model, dict) and
                saved_model.get("kind") == "source_sha256" and
                saved_model == current_model)
            raw_checks = document.get("checks")
            if not isinstance(raw_checks, list):
                raise ValueError("workspace requires a checks list")
            defaults = self._current_config()
            checks = [self._diagnostic_workspace_check_from_document(
                item, compatible=(
                    compatible and isinstance(item, dict) and
                    item.get("model_identity") == saved_model),
                defaults=defaults) for item in raw_checks]
            identifiers = [item.check_id for item in checks]
            if len(set(identifiers)) != len(identifiers):
                raise ValueError("workspace contains duplicate check IDs")
            known = set(identifiers)
            if any(item.parent_check_id is not None and
                   item.parent_check_id not in known for item in checks):
                raise ValueError("workspace contains an unknown parent check")
            if any(child_id not in known for item in checks
                   for child_id in item.child_check_ids):
                raise ValueError("workspace contains an unknown child check")
            raw_active_id = document.get("active_check_id")
            active_id = "" if raw_active_id is None else str(raw_active_id)
            if active_id and active_id not in known:
                raise ValueError("workspace active check does not exist")
        except (KeyError, OSError, TypeError, ValueError) as exc:
            self.status_text = "Geometry investigation load failed: {}".format(exc)
            return

        self.diagnostic_checks = checks
        self._removed_diagnostic_checks.clear()
        self._diagnostic_check_sequence = max(
            (item.sequence for item in checks), default=0)
        self._diagnostic_followup_sequence = max((
            int(item.followup_id.rsplit("-", 1)[-1])
            for check in checks for item in check.followups
            if item.followup_id.rsplit("-", 1)[-1].isdigit()), default=0)
        self._clear_diagnostics(forget_active=False)
        self.diagnostic_active_check_id = active_id
        self._diagnostic_hidden_explicitly = not bool(active_id)
        self._touch_diagnostic_checks()
        check = self._active_diagnostic_check()
        if check is None:
            self.status_text = "Geometry investigation loaded with no active check."
            return
        self._load_diagnostic_check_projection(check)
        if not compatible or check.stale:
            self.status_text = (
                "Geometry investigation loaded as read-only historical evidence; "
                "the model identity could not be proven compatible.")
            return
        bounds = check.inspection_bounds or check.config.bounds
        config = replace(
            check.config,
            viewport=Viewport2D.from_bounds(check.config.plane, bounds),
            bounds=tuple(bounds))
        self.load_draft(config)
        self.apply(record_history=True)
        self.status_text = "Geometry investigation loaded from {}.".format(filename)

    def diagnostic_receipt(self, check_id=None):
        """Build a compact, JSON-safe receipt for the displayed diagnostic."""
        check = (self._active_diagnostic_check() if check_id is None else
                 next((item for item in self.diagnostic_checks
                       if item.check_id == str(check_id)), None))
        if check_id is not None and check is None:
            raise ValueError("unknown retained geometry check")
        if check is None and not self._require_current_diagnostics(
                "export diagnostic evidence"):
            raise ValueError("diagnostic results are stale because geometry changed")
        diagnostic_report = (check.diagnostic_report if check is not None else
                             self.diagnostic_report)
        transitions = (check.transition_report if check is not None else
                       self.transition_diagnostic_report) or {}
        if diagnostic_report is None and not transitions:
            raise ValueError("run bounded diagnostics before exporting a receipt")
        config = check.config if check is not None else self.committed_config
        plane = config.plane
        findings = list(transitions.get("critical_findings", ()))
        grouped_findings = []
        for indices in critical_finding_groups(findings).values():
            representative = dict(findings[indices[0]])
            representative["witness_count"] = len(indices)
            representative["witness_uv"] = [
                findings[index].get("uv") for index in indices
                if findings[index].get("uv") is not None]
            grouped_findings.append(representative)
        transition_receipt = {
            key: value for key, value in transitions.items()
            if value is None or isinstance(value, (bool, int, float, str))
        }
        certification = slice_diagnostic_certification(
            diagnostic_report, transitions)
        obsolete = bool(
            check is not None and
            (check.stale or
             check.model_identity != _diagnostic_model_identity(
                 self.viewer.model)))
        return _json_safe({
            "schema": "aleathor.slice-diagnostic-receipt.v2",
            "certification": certification,
            "model": (check.model_identity if check is not None else
                      _diagnostic_model_identity(self.viewer.model)),
            "compatibility": "obsolete_geometry" if obsolete else "current",
            "check_id": check.check_id if check is not None else None,
            "parent_check_id": check.parent_check_id if check is not None else None,
            "parent_finding_key": (
                check.parent_finding_key if check is not None else None),
            "view": {
                "plane": {
                    "axis": plane.axis, "origin": plane.origin,
                    "normal": plane.normal, "up": plane.up,
                },
                "viewport": {
                    "center": config.viewport.center,
                    "extent": config.viewport.extent,
                },
                "bounds": config.bounds,
                "universe_depth": config.universe_depth,
            },
            "quality": check.quality if check is not None else self.diagnostic_quality,
            "resolved_policy": (check.resolved_policy if check is not None else
                                self._transition_diagnostic_policy(config)),
            "summary": (check.summary_text if check is not None else
                        self.diagnostic_summary_text),
            "review_annotations": (
                check.review_annotations if check is not None else {}),
            "followups": ([] if check is None else [{
                "followup_id": item.followup_id,
                "created_at": item.created_at,
                "kind": item.kind,
                "finding_key": item.finding_key,
                "geometry_revision": item.geometry_revision,
                "summary": item.summary,
                "result": item.result,
            } for item in check.followups]),
            "coverage": {
                "incomplete": bool((diagnostic_report or {}).get("incomplete", True)),
                "component_count": (diagnostic_report or {}).get(
                    "component_count", 0),
                "published_component_count": (diagnostic_report or {}).get(
                    "published_component_count", 0),
                "omitted_component_count": (diagnostic_report or {}).get(
                    "omitted_component_count", 0),
                "incomplete_point_count": (diagnostic_report or {}).get(
                    "incomplete_point_count", 0),
                "provisional_pixels": (diagnostic_report or {}).get(
                    "provisional_pixels", 0),
                "components": (diagnostic_report or {}).get("components", ()),
            },
            "transition_receipt": transition_receipt,
            "critical_finding_groups": grouped_findings,
        })

    def export_diagnostic_receipt(self) -> None:
        """Write the current reproducible diagnostic receipt as JSON."""
        try:
            receipt = self.diagnostic_receipt()
            filename = filename_with_suffix(
                self.diagnostic_export_filename, "geometry_diagnostics.json",
                ".json")
            write_json(filename, receipt)
            self.status_text = "Diagnostic receipt exported to {}.".format(filename)
        except (OSError, TypeError, ValueError) as exc:
            self.status_text = "Diagnostic receipt export failed: {}".format(exc)

    def arrangement_checkpoint(self, transitions=None, check_id=None):
        """Build the complete state required to resume full-view verification."""
        check = (self._active_diagnostic_check() if check_id is None else
                 next((item for item in self.diagnostic_checks
                       if item.check_id == str(check_id)), None))
        if check_id is not None and check is None:
            raise ValueError("unknown retained geometry check")
        if ((check is not None and check.stale) or
                (check is None and not self._require_current_diagnostics(
                    "save arrangement progress"))):
            raise ValueError("diagnostic results are stale because geometry changed")
        if transitions is None:
            transitions = (check.transition_report if check is not None else
                           self.transition_diagnostic_report)
        if (not isinstance(transitions, dict) or
                transitions.get("verification_scope") != "full_view"):
            raise ValueError(
                "start full-view arrangement verification before saving a checkpoint")
        config = check.config if check is not None else self.committed_config
        check_settings = (None if check is None else {
            "quality": check.quality,
            "required_domain": check.required_domain,
            "resolved_policy": check.resolved_policy,
            "arrangement_batches": check.arrangement_batches,
            "arrangement_tile_span": check.arrangement_tile_span,
            "arrangement_subdivision_depth":
                check.arrangement_subdivision_depth,
        })
        return _json_safe({
            "schema": "aleathor.slice-arrangement-checkpoint.v1",
            "model": _diagnostic_model_identity(self.viewer.model),
            "view": _diagnostic_view_identity(config),
            # The coverage report is small compared with its omitted NumPy grid and
            # lets a restored viewer reproduce the combined diagnostic verdict.
            "coverage_report": (check.diagnostic_report if check is not None else
                                self.diagnostic_report),
            "transition_report": transitions,
            "check_settings": check_settings,
        })

    def _write_arrangement_checkpoint(self, transitions=None):
        checkpoint = self.arrangement_checkpoint(transitions)
        filename = filename_with_suffix(
            self.diagnostic_checkpoint_filename,
            "geometry_arrangement_checkpoint.json", ".json")
        write_json(filename, checkpoint)
        return filename, checkpoint

    def _ensure_automatic_checkpoint_filename(self) -> None:
        """Suggest one stable filename without replacing a user-entered path."""
        default = "geometry_arrangement_checkpoint.json"
        current = self.diagnostic_checkpoint_filename
        if current != default and current != self._automatic_checkpoint_filename:
            return
        try:
            model_identity = _json_safe(
                _diagnostic_model_identity(self.viewer.model))
            check = self._active_diagnostic_check()
            config = check.config if check is not None else self.committed_config
            view_identity = _json_safe(_diagnostic_view_identity(config))
            model_token = (model_identity.get("sha256") or hashlib.sha256(
                json.dumps(model_identity, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")).hexdigest())
            view_token = hashlib.sha256(
                json.dumps(view_identity, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")).hexdigest()
        except (OSError, TypeError, ValueError) as exc:
            self._arrangement_checkpoint_name_error = str(exc)
            return
        suggested = "geometry_arrangement_{}_{}.json".format(
            model_token[:12], view_token[:12])
        self._automatic_checkpoint_filename = suggested
        self.diagnostic_checkpoint_filename = suggested
        self._arrangement_checkpoint_name_error = None

    def _autosave_arrangement_checkpoint(self, transitions) -> None:
        """Best-effort worker save; failure must not discard verified pages."""
        try:
            self._write_arrangement_checkpoint(transitions)
        except (OSError, TypeError, ValueError) as exc:
            self._arrangement_autosave_error = str(exc)
        else:
            self._arrangement_autosave_error = None

    def export_arrangement_checkpoint(self) -> None:
        """Persist complete full-view progress separately from compact receipts."""
        try:
            filename, checkpoint = self._write_arrangement_checkpoint()
            self._arrangement_checkpoint_armed = True
            self._arrangement_autosave_error = None
            self.status_text = (
                "Arrangement checkpoint saved to {} ({} of {} pages processed)."
                .format(
                    filename,
                    checkpoint["transition_report"].get(
                        "verification_tiles_processed", 0),
                    checkpoint["transition_report"].get(
                        "verification_tile_count", 0)))
        except (OSError, TypeError, ValueError) as exc:
            self.status_text = "Arrangement checkpoint save failed: {}".format(exc)

    def load_arrangement_checkpoint(self) -> None:
        """Restore compatible full-view progress for the currently rendered view."""
        try:
            filename = filename_with_suffix(
                self.diagnostic_checkpoint_filename,
                "geometry_arrangement_checkpoint.json", ".json")
            checkpoint = read_json(filename)
            if not isinstance(checkpoint, dict):
                raise ValueError("checkpoint root must be a JSON object")
            if checkpoint.get("schema") != \
                    "aleathor.slice-arrangement-checkpoint.v1":
                raise ValueError("unsupported arrangement checkpoint schema")
            if checkpoint.get("model") != _json_safe(
                    _diagnostic_model_identity(self.viewer.model)):
                raise ValueError("checkpoint belongs to a different model")
            if checkpoint.get("view") != _json_safe(
                    _diagnostic_view_identity(self.committed_config)):
                raise ValueError("checkpoint belongs to a different slice view")
            transitions = checkpoint.get("transition_report")
            if (not isinstance(transitions, dict) or
                    transitions.get("verification_scope") != "full_view"):
                raise ValueError(
                    "checkpoint has no full-view arrangement progress")
            transitions = _restore_arrangement_checkpoint_report(transitions)
            coverage = checkpoint.get("coverage_report")
            if coverage is not None and not isinstance(coverage, dict):
                raise ValueError("checkpoint coverage report must be an object")
            check_settings = checkpoint.get("check_settings")
            if check_settings is not None and not isinstance(check_settings, dict):
                raise ValueError("checkpoint check settings must be an object")
            if check_settings is not None:
                defaults = self._diagnostic_check_settings(
                    self._current_config())
                defaults.update(check_settings)
                check_settings = defaults
        except (OSError, TypeError, ValueError) as exc:
            self.status_text = "Arrangement checkpoint load failed: {}".format(exc)
            return

        self._capture_active_diagnostic_check()
        check = self._new_diagnostic_check(
            self._current_config(), check_settings,
            continuation_settings_captured=check_settings is not None)
        self.diagnostic_report = coverage
        self.diagnostic_grid = None
        self.transition_diagnostic_report = transitions
        self.diagnostic_critical_confirmation = None
        self.deep_diagnostic_report = None
        self.deep_diagnostic_grid = None
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = -1
        self.diagnostic_selected_native_kind = ""
        self.diagnostic_selected_bounds = None
        self.diagnostic_detail_text = diagnostic_component_text(None)
        self._clear_selected_critical_artifacts()
        self._arrangement_checkpoint_armed = True
        self._arrangement_autosave_error = None
        self._diagnostic_geometry_revision = self._current_geometry_revision()
        self.diagnostic_stale = False
        self.diagnostic_summary_text = diagnostic_summary_text(
            coverage, transitions)
        self._sync_diagnostic_review_and_followups()
        check.inspection_bounds = tuple(check.config.bounds)
        self._capture_active_diagnostic_check()
        self._update_diagnostic_navigator()
        self.status_text = (
            "Arrangement checkpoint loaded from {} ({} of {} pages processed); "
            "resume when ready."
            .format(filename,
                    transitions.get("verification_tiles_processed", 0),
                    transitions.get("verification_tile_count", 0)))

    def select_diagnostic_component(self, index: int, *, deep: bool = False) -> None:
        """Publish details for one already-bounded component witness."""
        if not self._require_current_diagnostics("select diagnostic evidence"):
            return
        report = self.deep_diagnostic_report if deep else self.diagnostic_report
        components = report.get("components", ()) if report is not None else ()
        if index < 0 or index >= len(components):
            return
        if not deep:
            self.diagnostic_selected_component_index = index
            self.diagnostic_selected_critical_index = -1
            self.diagnostic_selected_native_kind = ""
            self.diagnostic_critical_confirmation = None
            self.diagnostic_selected_bounds = None
        self.diagnostic_detail_text = diagnostic_component_explanation_text(
            components[index])
        self._clear_selected_critical_artifacts()
        self._sync_diagnostic_review_and_followups()
        self._capture_active_diagnostic_check()
        self._update_diagnostic_navigator()

    def select_critical_finding(self, index: int) -> None:
        """Publish exact transition evidence for one critical boundary marker."""
        if not self._require_current_diagnostics("select diagnostic evidence"):
            return
        report = self.transition_diagnostic_report
        findings = report.get("critical_findings", ()) if report is not None else ()
        if index < 0 or index >= len(findings):
            return
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = index
        self.diagnostic_selected_native_kind = ""
        self.diagnostic_selected_bounds = None
        self.diagnostic_critical_confirmation = None
        finding = self._critical_finding_with_context(index)
        self.diagnostic_detail_text = critical_finding_explanation_text(finding)
        self._publish_selected_critical_artifacts(finding)
        self._sync_diagnostic_review_and_followups()
        self._capture_active_diagnostic_check()
        self._update_diagnostic_navigator()

    def select_diagnostic_result(self, source: str, index, *,
                                 focus: bool = True) -> None:
        """Select one navigator row and optionally focus its retained bounds."""
        bounds = None
        if source == "coverage":
            report = self.diagnostic_report or {}
            components = report.get("components", ())
            if index < 0 or index >= len(components) or self.diagnostic_grid is None:
                return
            self.select_diagnostic_component(index)
            bounds = self._component_bounds(
                components[index], self.diagnostic_grid)
        elif source == "critical":
            report = self.transition_diagnostic_report or {}
            findings = report.get("critical_findings", ())
            if index < 0 or index >= len(findings):
                return
            self.select_critical_finding(index)
            finding = findings[index]
            tile_index = int(finding.get(
                "verification_tile_index", finding.get("tile_index", -1)))
            tiles = report.get("critical_tiles", ())
            if 0 <= tile_index < len(tiles):
                tile = tiles[tile_index]
                if tile.get("uv_min") is not None and tile.get("uv_max") is not None:
                    bounds = (*tile["uv_min"], *tile["uv_max"])
                    bounds = (bounds[0], bounds[2], bounds[1], bounds[3])
            if bounds is None:
                bounds = self._point_focus_bounds(finding.get("uv"))
        elif source == "native":
            snapshot = self.investigation_snapshot
            key = str(index)
            catalog = diagnostic_result_catalog(
                None, None, investigation_snapshot=snapshot, maximum=1_000_000)
            location = next((row for row in catalog["rows"]
                             if key in row["indices"]), None)
            if location is None:
                location = next((row for row in catalog["rows"] if row["kind"] == key), None)
            if location is not None:
                key = location["index"]
            records = tuple(
                item for item in (snapshot.evidence if snapshot else ())
                if item.source == "native_slice" and item.evidence_id == key)
            if not records:
                # Accept category selections from older saved investigations.
                records = tuple(item for item in (snapshot.evidence if snapshot else ())
                                if item.source == "native_slice" and item.kind == key)[:1]
            if not records:
                return
            selected = records[0]
            kind = selected.kind
            member_ids = location["indices"] if location is not None else (selected.evidence_id,)
            supporting = tuple(item for item in snapshot.evidence if item.evidence_id in member_ids)
            self.diagnostic_selected_component_index = -1
            self.diagnostic_selected_critical_index = -1
            self.diagnostic_selected_native_kind = selected.evidence_id
            cells = tuple(sorted({cell for item in supporting
                                  for cell in item.owner_cell_ids}))
            context_cells = tuple(sorted({cell for item in supporting
                                          for cell in item.context_cell_ids}))
            surfaces = tuple(sorted({item.surface_id for item in supporting
                                     if item.surface_id is not None}))
            title = {
                "gap": "Gap · uncovered space",
                "overlap": "Overlap · multiple cells own space",
                "unresolved": "Needs review · area not fully classified",
                "problem": "Confirmed geometry problem",
            }.get(kind, "Geometry finding")
            lines = ["**{}**".format(title)]
            if cells:
                lines.append("**Owning cells:** {}".format(
                    ", ".join(str(value) for value in cells)))
            if context_cells:
                lines.append("**Adjacent/context cells:** {}".format(
                    ", ".join(str(value) for value in context_cells)))
            if surfaces:
                lines.append("**Surfaces:** {}".format(
                    ", ".join(str(value) for value in surfaces)))
            location = selected.uv or selected.uv_start
            if location is not None:
                lines.append("**Location:** U {:.6g}, V {:.6g}".format(*location))
            lines.append("**Supporting evidence:** {} point sample(s), {} boundary piece(s), {} area(s)".format(
                sum(item.scope == "point" for item in supporting),
                sum(item.scope == "boundary" for item in supporting),
                sum(item.scope == "area" for item in supporting)))
            if all(item.scope == "point" for item in supporting):
                lines.append("Found at this point; the error boundary has not been resolved.")
            elif kind == "unresolved":
                lines.append("This area could not be fully checked. Inspect it before treating the slice as clear.")
            self.diagnostic_detail_text = "  \n".join(lines)
            self._publish_selected_critical_artifacts({
                "owner_cell_ids": cells + context_cells,
                "source_surface_id": selected.surface_id,
                "tied_surface_ids": surfaces,
            })
            self.diagnostic_selected_evidence_text = json.dumps(
                _json_safe({"finding": asdict(selected),
                            "supporting_evidence": [asdict(item) for item in supporting]}), indent=2)
            points = []
            for item in supporting:
                points.extend(point for point in
                              (item.uv, item.uv_start, item.uv_end)
                              if point is not None)
                if item.uv is not None and item.radius is not None:
                    u, v = item.uv
                    radius = item.radius
                    points.extend(((u - radius, v - radius),
                                   (u + radius, v + radius)))
                if item.bounds is not None:
                    u_min, u_max, v_min, v_max = item.bounds
                    points.extend(((u_min, v_min), (u_max, v_max)))
            if points:
                u_values = [point[0] for point in points]
                v_values = [point[1] for point in points]
                bounds = (min(u_values), max(u_values),
                          min(v_values), max(v_values))
                if bounds[0] == bounds[1] or bounds[2] == bounds[3]:
                    bounds = self._point_focus_bounds(points[0])
            self._sync_diagnostic_review_and_followups()
            self._capture_active_diagnostic_check()
            self._update_diagnostic_navigator()
        else:
            return
        if bounds is not None:
            self.diagnostic_selected_bounds = tuple(
                float(value) for value in bounds)
            self.diagnostic_focus_bounds = self._diagnostic_context_bounds(
                self.diagnostic_selected_bounds)
            check = self._active_diagnostic_check()
            if check is not None:
                check.inspection_bounds = self.diagnostic_focus_bounds
            if focus:
                self.diagnostic_focus_revision += 1
            self._capture_active_diagnostic_check()

    def _update_diagnostic_navigator(self) -> None:
        """Publish a compact description for the plot-adjacent navigator."""
        check = self._active_diagnostic_check()
        if check is None:
            self.diagnostic_navigator_text = ""
            return
        rows = diagnostic_result_catalog(
            self.diagnostic_report, self.transition_diagnostic_report,
            finding_filter=self.diagnostic_finding_filter,
            sort_by=self.diagnostic_result_sort,
            maximum=self.diagnostic_max_results,
            investigation_snapshot=self.investigation_snapshot)["rows"]
        selected = (("coverage", self.diagnostic_selected_component_index)
                    if self.diagnostic_selected_component_index >= 0 else
                    ("critical", self.diagnostic_selected_critical_index)
                    if self.diagnostic_selected_critical_index >= 0 else
                    ("native", self.diagnostic_selected_native_kind))
        position = next((i for i, row in enumerate(rows)
                         if diagnostic_row_contains(row, selected)), None)
        if position is None:
            self.diagnostic_navigator_text = (
                "**Check {}** · {} finding(s)".format(check.sequence, len(rows)))
        else:
            review = check.review_annotations.get(
                self._selected_diagnostic_finding_key(), "Unreviewed")
            review_suffix = "" if review == "Unreviewed" else " · {}".format(
                review)
            row = rows[position]
            sample_suffix = ""
            if row["source"] == "critical" and len(row["indices"]) > 1:
                sample = row["indices"].index(selected[1]) + 1
                sample_suffix = " · sample {} of {}".format(
                    sample, len(row["indices"]))
            self.diagnostic_navigator_text = (
                "**Finding {} of {}** · {}{}{}".format(
                    position + 1, len(rows), row["label"], sample_suffix,
                    review_suffix))

    def select_relative_diagnostic_result(self, direction: int) -> None:
        """Select and focus the adjacent finding in the current ordering."""
        rows = diagnostic_result_catalog(
            self.diagnostic_report, self.transition_diagnostic_report,
            finding_filter=self.diagnostic_finding_filter,
            sort_by=self.diagnostic_result_sort,
            maximum=self.diagnostic_max_results,
            investigation_snapshot=self.investigation_snapshot)["rows"]
        if not rows:
            return
        selected = (("coverage", self.diagnostic_selected_component_index)
                    if self.diagnostic_selected_component_index >= 0 else
                    ("critical", self.diagnostic_selected_critical_index)
                    if self.diagnostic_selected_critical_index >= 0 else
                    ("native", self.diagnostic_selected_native_kind))
        current = next((i for i, row in enumerate(rows)
                        if diagnostic_row_contains(row, selected)), -1)
        target = max(0, min(len(rows) - 1, current + int(direction)))
        self.select_diagnostic_result(
            rows[target]["source"], rows[target]["index"], focus=True)

    def diagnostic_sample_navigation(self):
        """Describe navigation within the selected related finding family."""
        if self.diagnostic_selected_critical_index < 0:
            return {"position": 0, "count": 0, "label": ""}
        rows = diagnostic_result_catalog(
            self.diagnostic_report, self.transition_diagnostic_report,
            finding_filter=self.diagnostic_finding_filter,
            sort_by=self.diagnostic_result_sort,
            maximum=self.diagnostic_max_results)["rows"]
        selected = ("critical", self.diagnostic_selected_critical_index)
        row = next((item for item in rows
                    if diagnostic_row_contains(item, selected)), None)
        if row is None:
            return {"position": 0, "count": 0, "label": ""}
        indices = tuple(row.get("indices", (row["index"],)))
        position = indices.index(self.diagnostic_selected_critical_index)
        groups = int(row.get("evidence_group_count", 1))
        return {
            "position": position, "count": len(indices),
            "label": "Sample **{} of {}** · {} evidence group{}".format(
                position + 1, len(indices), groups,
                "s" if groups != 1 else ""),
        }

    def select_relative_diagnostic_sample(self, direction: int) -> None:
        """Select another retained sample in the current related family."""
        navigation = self.diagnostic_sample_navigation()
        if navigation["count"] < 2:
            return
        rows = diagnostic_result_catalog(
            self.diagnostic_report, self.transition_diagnostic_report,
            finding_filter=self.diagnostic_finding_filter,
            sort_by=self.diagnostic_result_sort,
            maximum=self.diagnostic_max_results)["rows"]
        selected = ("critical", self.diagnostic_selected_critical_index)
        row = next(item for item in rows
                   if diagnostic_row_contains(item, selected))
        target = max(0, min(
            navigation["count"] - 1,
            navigation["position"] + int(direction)))
        self.select_diagnostic_result("critical", row["indices"][target],
                                      focus=True)

    def render_diagnostic_focus(self) -> None:
        """Render the selected issue bounds while retaining its check evidence."""
        bounds = self.diagnostic_focus_bounds
        check = self._active_diagnostic_check()
        if bounds is None or check is None or self.diagnostic_stale:
            return
        if self.is_rendering:
            self._pending_diagnostic_focus = tuple(bounds)
            self.status_text = "Issue view queued until the current operation finishes."
            return
        viewport = Viewport2D.from_bounds(check.config.plane, bounds)
        config = replace(
            self._current_config(), plane=check.config.plane,
            viewport=viewport, bounds=tuple(bounds),
            universe_depth=check.config.universe_depth)
        self.load_draft(config)
        self.apply(record_history=True)

    def show_diagnostic_overview(self) -> None:
        """Return to the selected check's original checked bounds."""
        check = self._active_diagnostic_check()
        if check is None:
            return
        self.diagnostic_focus_bounds = tuple(check.config.bounds)
        check.inspection_bounds = self.diagnostic_focus_bounds
        self.diagnostic_focus_revision += 1

    def show_diagnostic_context(self) -> None:
        """Show deterministic context around the selected evidence."""
        check = self._active_diagnostic_check()
        bounds = self.diagnostic_selected_bounds or self.diagnostic_focus_bounds
        if check is None or bounds is None:
            return
        next_bounds = self._diagnostic_context_bounds(bounds)
        self.diagnostic_focus_bounds = next_bounds
        check.inspection_bounds = next_bounds
        self.diagnostic_focus_revision += 1

    def show_diagnostic_detail(self) -> None:
        """Frame the retained boundary sample more tightly than Context."""
        check = self._active_diagnostic_check()
        bounds = self.diagnostic_selected_bounds
        if check is None or bounds is None:
            return
        self.diagnostic_focus_bounds = tuple(bounds)
        check.inspection_bounds = tuple(bounds)
        self.diagnostic_focus_revision += 1

    def _diagnostic_context_bounds(self, bounds, factor: float = 4.0):
        """Expand evidence bounds with finite margins inside the check scope."""
        check = self._active_diagnostic_check()
        if check is None:
            return tuple(bounds)
        u0, u1, v0, v1 = bounds
        cu, cv = (u0 + u1) / 2.0, (v0 + v1) / 2.0
        overview = check.config.bounds
        minimum = max(
            min(overview[1] - overview[0], overview[3] - overview[2]) * 0.02,
            1e-9)
        width = max(float(factor) * (u1 - u0), minimum)
        height = max(float(factor) * (v1 - v0), minimum)
        overview = check.config.bounds
        width = min(width, overview[1] - overview[0])
        height = min(height, overview[3] - overview[2])
        return (
            max(overview[0], min(cu - width / 2.0, overview[1] - width)),
            min(overview[1], max(cu + width / 2.0, overview[0] + width)),
            max(overview[2], min(cv - height / 2.0, overview[3] - height)),
            min(overview[3], max(cv + height / 2.0, overview[2] + height)),
        )

    def start_local_diagnostic_verification(self) -> None:
        """Create a child check for the selected finding's focused area."""
        if not self._require_current_diagnostics("verify a local area"):
            return
        if (self.diagnostic_running or self.verified_slice_running or
                self.verified_slice_page_running):
            self.status_text = (
                "Wait for the current geometry check before rechecking a neighborhood.")
            return
        parent = self._active_diagnostic_check()
        finding_key = self._selected_diagnostic_finding_key()
        bounds = self.diagnostic_focus_bounds
        if parent is None or finding_key is None or bounds is None:
            self.status_text = (
                "Select and focus a geometry finding before verifying its area.")
            return
        viewport = Viewport2D.from_bounds(parent.config.plane, bounds)
        config = replace(
            parent.config, viewport=viewport, bounds=tuple(bounds))
        work = self._diagnostic_work_for_config(config)
        if work is None:
            return
        self._capture_active_diagnostic_check()
        check_settings = self._diagnostic_check_settings(config)
        dispatcher = self._diagnostic_dispatcher
        if dispatcher is None:
            geometry_revision = self._current_geometry_revision()
            self.is_rendering = True
            self.diagnostic_summary_text = "**Verifying selected area…**"
            try:
                result = self._compute_bounded_diagnostics(*work)
                if geometry_revision != self._current_geometry_revision():
                    self._restore_active_diagnostic_projection()
                    self.status_text = (
                        "Local verification discarded because geometry changed.")
                    return
                self._publish_bounded_diagnostics(
                    *result, config=config, check_settings=check_settings,
                    parent_check_id=parent.check_id,
                    parent_finding_key=finding_key)
                self.status_text = "Local follow-up check completed."
            except KeyboardInterrupt:
                self._restore_active_diagnostic_projection()
                self.status_text = "Local verification cancelled."
            except (KeyError, RuntimeError, TypeError, ValueError) as exc:
                self._restore_active_diagnostic_projection()
                self.status_text = "Local verification failed: {}".format(exc)
            finally:
                self.is_rendering = False
            return

        self._diagnostic_generation += 1
        generation = self._diagnostic_generation
        self._diagnostic_cancel_requested = False
        self.diagnostic_running = True
        self.is_rendering = True
        self.status_text = "Local verification running…"
        self.diagnostic_summary_text = "**Verifying selected area…**"

        def worker():
            try:
                payload = ("completed", self._compute_bounded_diagnostics(
                    *work, transition_cancelled=lambda:
                    self._diagnostic_cancel_requested or
                    generation != self._diagnostic_generation))
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except Exception as exc:
                payload = ("failed", _worker_failure_text(exc))
            dispatcher(lambda: self._finish_bounded_diagnostics(
                generation, payload, config, check_settings,
                parent.check_id, finding_key))

        Thread(target=worker, name="aleathor-local-diagnostics", daemon=True).start()

    def rerun_selected_critical_finding(self) -> None:
        """Reclassify one retained universe-local transition witness."""
        if not self._require_current_diagnostics("recheck diagnostic evidence"):
            return
        report = self.transition_diagnostic_report
        findings = report.get("critical_findings", ()) if report is not None else ()
        index = self.diagnostic_selected_critical_index
        if index < 0 or index >= len(findings):
            self.status_text = "Select a geometry finding before rechecking it."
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
            summary = "Focused transition check: {} · {} · {}.".format(
                diagnostic_display_label(confirmation["kind"]),
                "stable" if confirmation.get("stable", False) else "unstable",
                "complete" if confirmation.get("complete", False) else "incomplete")
            same = all(confirmation.get(name) == finding.get(name) for name in (
                "kind", "universe_id", "current_cell_id",
                "primary_surface_id", "after_cell_id"))
            self.diagnostic_detail_text = (
                critical_finding_explanation_text(finding) +
                "  \n**Focused recheck:** {}  \n"
                "**Matches retained classification:** {}".format(
                    summary, "yes" if same else "no"))
            self.status_text = summary
            check = self._active_diagnostic_check()
            finding_key = self._selected_diagnostic_finding_key()
            if check is not None and finding_key is not None:
                self._diagnostic_followup_sequence += 1
                check.followups += (DiagnosticFollowUpRecord.create(
                    "followup-{}".format(self._diagnostic_followup_sequence),
                    "witness_recheck", finding_key,
                    self._current_geometry_revision(), summary,
                    json.dumps(_json_safe(confirmation), sort_keys=True)),)
                self._sync_diagnostic_review_and_followups()
                self._capture_active_diagnostic_check()
                self._touch_diagnostic_checks()
        except KeyboardInterrupt:
            self.status_text = "Focused transition check cancelled."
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
        pages = report.get("verification_pages", ())
        finding["verification_page"] = (
            dict(pages[tile_index]) if 0 <= tile_index < len(pages) else {})
        receipt_fields = (
            "screen_complete", "screen_stop_reason", "verification_complete",
            "verification_stop_reason", "verification_tiles_processed",
            "verification_tile_count", "verification_tiles_queued",
            "incomplete_verification_page_count",
            "subdivided_verification_page_count",
            "verified_arrangement_page_count",
            "arrangement_pending_tile_count",
            "arrangement_base_tiles_queued",
            "arrangement_complete",
            "omitted_verification_tile_candidate_count",
            "omitted_critical_finding_count",
            "critical_boundary_evidence_count",
            "omitted_critical_boundary_evidence_count")
        finding["verification_receipt"] = {
            name: report[name] for name in receipt_fields if name in report}
        return finding

    def _publish_selected_critical_artifacts(self, finding) -> None:
        """Publish bounded copy text and normalized cards for one finding."""
        self.diagnostic_selected_evidence_text = critical_finding_copy_text(
            finding)

        cell_roles, surface_roles = {}, {}

        def retain(roles, value, role):
            if value not in (None, -1, "?"):
                roles.setdefault(int(value), []).append(role)

        retain(cell_roles, finding.get("current_cell_id"), "current")
        retain(cell_roles, finding.get("before_cell_id"), "before")
        retain(cell_roles, finding.get("after_cell_id"), "after")
        for identifier in finding.get("owner_cell_ids", ()):
            retain(cell_roles, identifier, "after owner")

        retain(surface_roles, finding.get("source_surface_id"), "source")
        retain(surface_roles, finding.get("primary_surface_id"), "primary")
        retain(surface_roles, finding.get("connecting_surface_id"), "connecting")
        for identifier in finding.get(
                "tied_surface_ids", finding.get("tied_surfaces", ())):
            retain(surface_roles, identifier, "tied")

        def cards(roles, kind, formatter):
            output = []
            for identifier, labels in roles.items():
                try:
                    card = formatter(self._catalog_item(kind, identifier))
                except (KeyError, RuntimeError, TypeError, ValueError) as exc:
                    card = "<definition unavailable: {}>".format(exc)
                output.append((identifier, tuple(dict.fromkeys(labels)), card))
            return output

        self.diagnostic_selected_cards_text = critical_finding_cards_text(
            cards(cell_roles, "cell", mcnp_cell_card),
            cards(surface_roles, "surface", mcnp_surface_card))

    def _clear_selected_critical_artifacts(self) -> None:
        self.diagnostic_selected_evidence_text = ""
        self.diagnostic_selected_cards_text = ""

    def select_diagnostic_region(self, bounds) -> None:
        """Select one provisional tile as a bounded local deep-scan target."""
        if not self._require_current_diagnostics("select diagnostic evidence"):
            return
        if len(bounds) != 4:
            return
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = -1
        self.diagnostic_selected_native_kind = ""
        self.diagnostic_critical_confirmation = None
        self.diagnostic_selected_bounds = tuple(float(value) for value in bounds)
        self._clear_selected_critical_artifacts()
        self.diagnostic_detail_text = (
            "**Provisional tile selected**  \n"
            "Run a deep scan to resolve this bounded local region. It was omitted "
            "from the viewport refinement budget and is not clean evidence.")
        self._sync_diagnostic_review_and_followups()
        self._capture_active_diagnostic_check()
        self._update_diagnostic_navigator()

    def start_deep_scan_selected_component(self) -> None:
        """Run a higher-density bounded scan only around the selected component."""
        if not self._require_current_diagnostics("run a deep scan"):
            return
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
        self._diagnostic_cancel_requested = False
        self.diagnostic_running = True
        self.is_rendering = True
        self.status_text = "Deep scan running in selected component bounds…"

        def worker():
            try:
                payload = ("completed", self._compute_deep_diagnostics(
                    *work, exact_local=self.diagnostic_deep_mode == "Exact local coverage"))
            except KeyboardInterrupt:
                payload = ("cancelled", None)
            except Exception as exc:
                payload = ("failed", _worker_failure_text(exc))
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

    def _point_focus_bounds(self, uv):
        if uv is None or len(uv) != 2:
            return None
        check = self._active_diagnostic_check()
        bounds = check.config.bounds if check is not None else self.committed_config.bounds
        radius = max(abs(bounds[1] - bounds[0]),
                     abs(bounds[3] - bounds[2])) * 0.025
        radius = max(radius, 1e-9)
        return (float(uv[0]) - radius, float(uv[0]) + radius,
                float(uv[1]) - radius, float(uv[1]) + radius)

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
        plane = config.plane
        if plane.axis is not None:
            return self.viewer.model.analysis.coverage_grid(
                axis=plane.axis, value=plane.value, bounds=config.bounds,
                resolution=resolution, universe_depth=config.universe_depth)
        return self.viewer.model.analysis.coverage_grid(
            origin=plane.origin, normal=plane.normal, up=plane.up,
            bounds=config.bounds, resolution=resolution,
            universe_depth=config.universe_depth)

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

    def _clear_diagnostics(self, *, forget_active: bool = True) -> None:
        # A later scan is a new progress lineage even when the view happens to
        # be unchanged; never let it overwrite a previously selected checkpoint
        # until the user explicitly saves or loads that lineage.
        self._arrangement_checkpoint_armed = False
        self._arrangement_autosave_error = None
        self._arrangement_checkpoint_name_error = None
        self._diagnostic_geometry_revision = None
        self.diagnostic_stale = False
        self.diagnostic_grid = None
        self.diagnostic_report = None
        self.transition_diagnostic_report = None
        self.diagnostic_critical_confirmation = None
        self.deep_diagnostic_grid = None
        self.deep_diagnostic_report = None
        self.diagnostic_selected_component_index = -1
        self.diagnostic_selected_critical_index = -1
        self.diagnostic_selected_native_kind = ""
        self.diagnostic_selected_bounds = None
        self.diagnostic_detail_text = diagnostic_component_text(None)
        self._clear_selected_critical_artifacts()
        self.diagnostic_summary_text = diagnostic_summary_text(None, None)
        # Clear the displayed native evidence too. Its saved check and live
        # scan remain available, but do not belong on another slice.
        self.verified_slice_report = None
        self.verified_slice_status = "No verified slice scan."
        self.investigation_snapshot = None
        self.diagnostic_navigator_text = ""
        self.diagnostic_execution_state = "idle"
        self.diagnostic_review_status = "Unreviewed"
        self.diagnostic_followup_text = ""
        if forget_active:
            self.diagnostic_active_check_id = ""

    def step_slice(self, direction: float) -> None:
        if self.slice_step <= 0:
            self.status_text = "Slice step must be positive."
            return
        plane = self.viewer.plane
        center = list(self._current_config().viewport.center)
        if plane.axis is not None:
            self.load_draft(self._current_config())
            center[{"x": 0, "y": 1, "z": 2}[plane.axis]] += direction * self.slice_step
            setattr(self, "origin_" + plane.axis, plane.value + direction * self.slice_step)
        else:
            normal = plane.basis()[2]
            self.origin_x = plane.origin[0] + direction * self.slice_step * normal[0]
            self.origin_y = plane.origin[1] + direction * self.slice_step * normal[1]
            self.origin_z = plane.origin[2] + direction * self.slice_step * normal[2]
            center = [center[index] + direction * self.slice_step * normal[index]
                      for index in range(3)]
        self.center_x, self.center_y, self.center_z = center
        self.apply(plane=True)

    def zoom(self, factor: float) -> None:
        """Adjust the viewport draft; Apply changes commits and renders it."""
        if factor <= 0:
            self.status_text = "Zoom factor must be positive."
            return
        self.extent_u *= factor
        self.extent_v *= factor
        self.status_text = "Viewport draft updated; apply changes to render it."

    def set_viewport_draft(self, bounds: Bounds, *, constrain_to_current_aspect: bool = False) -> None:
        """Import interactive plot limits into the center/extent draft."""
        if constrain_to_current_aspect:
            current = self.bounds
            target_aspect = abs((current[1] - current[0]) / (current[3] - current[2]))
            bounds = constrain_aspect(bounds, target_aspect)
        viewport = Viewport2D.from_bounds(self.viewer.plane, bounds)
        self.center_x, self.center_y, self.center_z = viewport.center
        self.extent_u, self.extent_v = viewport.extent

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
                write_metadata=self.export_metadata,
                diagnostic_context=self._diagnostic_export_context())
            self.status_text = "Saved {} at {} × {} pixels.".format(
                exported.filename, *exported.resolution)
        except KeyboardInterrupt:
            self.status_text = "PNG export cancelled."
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.status_text = "PNG export failed: {}".format(exc)
        finally:
            self.is_rendering = False

    def _diagnostic_export_context(self):
        """Snapshot compatible visible evidence for deterministic PNG export."""
        if (not self.export_diagnostic_overlays or
                not self.diagnostic_overlays_visible or self.diagnostic_stale):
            return None
        return {
            "check_id": self.diagnostic_active_check_id,
            "report": self.diagnostic_report,
            "grid": self.diagnostic_grid,
            "deep_report": self.deep_diagnostic_report,
            "deep_grid": self.deep_diagnostic_grid,
            "transition_report": self.transition_diagnostic_report,
            "native_slice_report": self.verified_slice_report,
            "finding_filter": self.diagnostic_finding_filter,
            "selected_component_index": self.diagnostic_selected_component_index,
            "selected_critical_index": self.diagnostic_selected_critical_index,
            "selected_native_kind": self.diagnostic_selected_native_kind,
            "plane": self.viewer.plane,
            "show_advanced": self.diagnostic_advanced_visible,
            "show_unchecked": self.diagnostic_unchecked_visible,
        }

    def set_external_result(self, result) -> None:
        """Accept a facade refresh result while retaining presentation filters."""
        self.committed_config = ViewConfig.from_viewer(
            self.viewer, filter=self._applied_filter)
        self._raw_result = result
        self._apply_filter(reposition_view=True)
        self.status_text = status_text(result)
        self._reconcile_diagnostics_with_view(self.committed_config)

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

    def _apply_filter(self, *, reposition_view: bool = False,
                      navigation_token=None, operation="presentation") -> None:
        """Mask a cached final grid for material/universe focus without sampling."""
        if self._raw_result is None:
            return
        try:
            self._result_repositions_view = bool(reposition_view)
            self._result_navigation_token = (
                self._browser_navigation_token
                if navigation_token is None else str(navigation_token))
            self._result_operation = str(operation)
            request_id = int(getattr(self._raw_result, "request_id", 0))
            with self.performance_profiler.measure(
                    "filter", request_id=request_id,
                    operation=operation):
                filtered = apply_filter(
                    self._raw_result, self._applied_filter,
                    self.viewer.render_service.cache.get(
                        self._raw_result.grid_ref))
            self.render_result = filtered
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
    "Fast (bounded sparse)": "sparse",
    "Analytical curves": "curves",
    "Traced boundaries": "boundary",
}


def _surface_label_method(label: str) -> str:
    # Accept the label used by configurations created before the fast method
    # became the viewer default, even though it is no longer shown in the UI.
    if label == "Bounded sparse":
        return "sparse"
    return _SURFACE_LABEL_METHOD_LABELS.get(label, "sparse")


def _surface_label_method_label(method: str) -> str:
    for label, value in _SURFACE_LABEL_METHOD_LABELS.items():
        if value == method:
            return label
    return "Fast (bounded sparse)"


def _json_safe(value, _ancestors=None):
    """Recursively normalize bounded native receipts for standard JSON."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (dict, list, tuple)):
        ancestors = set() if _ancestors is None else _ancestors
        identifier = id(value)
        if identifier in ancestors:
            return "<recursive reference>"
        ancestors.add(identifier)
        try:
            if isinstance(value, dict):
                return {
                    str(key): _json_safe(item, ancestors)
                    for key, item in value.items()
                }
            return [_json_safe(item, ancestors) for item in value]
        finally:
            ancestors.remove(identifier)
    item = getattr(value, "item", None)
    if callable(item):
        return _json_safe(item(), _ancestors)
    values = getattr(value, "tolist", None)
    if callable(values):
        return _json_safe(values(), _ancestors)
    return str(value)


def _diagnostic_model_identity(model):
    """Return a cheap guard without materializing large Python model views."""
    native = getattr(model, "_sys", None)
    if native is not None:
        cell_count = int(native.cell_count)
        surface_count = int(native.surface_count)
    else:
        cell_count = len(model.cells)
        surface_count = len(model.surfaces)
    source_sha256 = getattr(model, "_source_sha256", None)
    source_path = getattr(model, "_source_path", None)
    if source_sha256 is None and source_path is not None:
        path = Path(source_path)
        expected_stat = getattr(model, "_source_stat", None)
        if _file_stat_identity(path) != expected_stat:
            raise ValueError("geometry source changed after the model was loaded")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if _file_stat_identity(path) != expected_stat:
            raise ValueError("geometry source changed while it was fingerprinted")
        source_sha256 = digest.hexdigest()
        model._source_sha256 = source_sha256
    if source_sha256 is not None:
        return {
            "kind": "source_sha256",
            "source_format": getattr(model, "_source_format", None),
            "sha256": source_sha256,
            "cell_count": cell_count,
            "surface_count": surface_count,
            "geometry_revision": int(getattr(model, "geometry_revision", 0)),
        }
    return {
        "kind": "runtime_counts",
        "title": getattr(model, "title", None),
        "cell_count": cell_count,
        "surface_count": surface_count,
        "geometry_revision": int(getattr(model, "geometry_revision", 0)),
    }


def _file_stat_identity(path: Path):
    stat = path.stat()
    return (int(stat.st_dev), int(stat.st_ino), int(stat.st_size),
            int(stat.st_mtime_ns))


def _diagnostic_view_identity(config: ViewConfig):
    """Identify the committed slice whose arrangement the checkpoint covers."""
    plane = config.plane
    return {
        "plane": {
            "axis": plane.axis,
            "origin": plane.origin,
            "normal": plane.normal,
            "up": plane.up,
        },
        "bounds": config.bounds,
        "universe_depth": config.universe_depth,
    }


def _restore_arrangement_checkpoint_report(report):
    """Restore tuple-valued plan fields required by strict resume validation."""
    restored = dict(report)
    raw_plan = restored.get("verification_plan")
    if not isinstance(raw_plan, dict):
        raise ValueError("checkpoint has no verification plan")
    plan = dict(raw_plan)
    try:
        plan["bounds"] = tuple(float(value) for value in plan["bounds"])
        if len(plan["bounds"]) != 4:
            raise ValueError
        plan["priority_points"] = tuple(
            tuple(float(value) for value in point)
            for point in plan.get("priority_points", ()))
        if any(len(point) != 2 for point in plan["priority_points"]):
            raise ValueError
        plane = plan["plane"]
        if plane[0] == "axis" and len(plane) == 3:
            plan["plane"] = ("axis", str(plane[1]), float(plane[2]))
        elif plane[0] == "plane" and len(plane) == 4:
            plan["plane"] = (
                "plane", tuple(float(value) for value in plane[1]),
                tuple(float(value) for value in plane[2]),
                tuple(float(value) for value in plane[3]))
            if any(len(vector) != 3 for vector in plan["plane"][1:]):
                raise ValueError
        else:
            raise ValueError
        if "grid_shape" in plan:
            plan["grid_shape"] = tuple(int(value)
                                       for value in plan["grid_shape"])
            if len(plan["grid_shape"]) != 2:
                raise ValueError
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError("checkpoint has an invalid verification plan") from exc
    restored["verification_plan"] = plan
    return restored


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
