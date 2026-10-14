# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the shared viewer core and Panel/Bokeh interactive viewer."""

import pytest


def _lost_particle_viewer_report():
    return {
        "schema": "aleathor.mcnp-lost-particle-analysis.v1",
        "summary": {
            "record_count": 3,
            "confirmed_geometry_error_count": 2,
            "diagnosis_kind_counts": {
                "confirmed_geometry_error": 2,
                "reported_state_mismatch": 1,
            },
            "transition_kind_counts": {
                "gap": 2,
                "ambiguous_boundary": 1,
            },
        },
        "records": [{
            "record_index": 0,
            "history_number": 101,
            "point": (1.0, 2.0, 3.0),
            "event_log": {
                "world_point": (5.0, 6.0, 7.0),
                "world_direction": (1.0, 0.0, 0.0),
            },
            "occurrence_reconstruction": {
                "status": "resolved_consistent",
                "ancestor_cell_ids": [10, 11],
                "ancestor_universe_ids": [0, 4],
                "resolution_evidence": "transform_evidence",
                "point_matches": True,
                "direction_matches": True,
            },
            "transition": {
                "before_point": (0.999, 2.0, 3.0),
                "after_point": (1.001, 2.0, 3.0),
                "probe_distance": 0.001,
                "current_sense": -1,
                "current_before_contains": True,
                "current_after_contains": False,
                "after_coverage_kind": "gap",
                "used_coverage_fallback": True,
                "owner_cell_ids": [],
                "candidate_cell_ids": [21],
            },
            "surface_context": {
                "active_universe_id": 7,
                "same_universe_references": [
                    {"cell_id": 20, "universe_id": 7, "sense": -1},
                    {"cell_id": 21, "universe_id": 7, "sense": 1},
                ],
                "other_universe_references": [
                    {"cell_id": 90, "universe_id": 12, "sense": -1},
                ],
            },
        }, {
            "record_index": 1,
            "history_number": 102,
            "point": (1.1, 2.0, 3.0),
        }, {
            "record_index": 2,
            "history_number": 103,
            "point": (9.0, 8.0, 7.0),
            "event_log": {"world_point": (4.0, 3.0, 2.0)},
            "occurrence_reconstruction": {
                "status": "ambiguous_occurrence",
            },
        }],
        "groups": [{
            "group_index": 0,
            "diagnosis_kind": "confirmed_geometry_error",
            "diagnosis_subtype": "gap",
            "geometry_error": True,
            "kind": "gap",
            "universe_id": 7,
            "current_cell_id": 20,
            "after_cell_id": -1,
            "surface_id": 72,
            "record_indices": [0, 1],
            "history_numbers": [101, 102],
            "representative_record_index": 1,
            "record_count": 2,
            "occurrence_status_counts": {
                "resolved_consistent": 1,
                "not_available": 1,
            },
        }, {
            "group_index": 1,
            "diagnosis_kind": "reported_state_mismatch",
            "diagnosis_subtype": "reported_cell_contains_neither_side",
            "geometry_error": None,
            "kind": "ambiguous_boundary",
            "universe_id": 9,
            "current_cell_id": 30,
            "after_cell_id": -1,
            "surface_id": 73,
            "record_indices": [2],
            "history_numbers": [103],
            "representative_record_index": 2,
            "record_count": 1,
            "occurrence_status_counts": {"ambiguous_occurrence": 1},
        }],
    }


def test_slice_plane_axis_mapping():
    from aleathor.viewer import SlicePlane

    assert SlicePlane.from_axis("z", 3.0).to_world(1.0, 2.0) == (1.0, 2.0, 3.0)
    assert SlicePlane.from_axis("y", 3.0).to_world(1.0, 2.0) == (1.0, 3.0, 2.0)
    assert SlicePlane.from_axis("x", 3.0).to_world(1.0, 2.0) == (3.0, 1.0, 2.0)
    assert SlicePlane.from_axis("z", 3.0).from_world((1.0, 2.0, 5.0)) == \
        (1.0, 2.0, 2.0)


def test_viewport_uses_world_center_and_two_dimensional_extent():
    import pytest

    from aleathor.viewer import SlicePlane, Viewport2D

    viewport = Viewport2D((100.0, 200.0, 300.0), (40.0, 20.0))

    assert viewport.bounds_for(SlicePlane.from_axis("z", 300.0)) == \
        (80.0, 120.0, 190.0, 210.0)
    assert viewport.bounds_for(SlicePlane.from_axis("y", 200.0)) == \
        (80.0, 120.0, 290.0, 310.0)
    assert viewport.bounds_for(SlicePlane.from_axis("x", 100.0)) == \
        (180.0, 220.0, 290.0, 310.0)
    with pytest.raises(ValueError, match="extent values must be positive"):
        Viewport2D((0.0, 0.0, 0.0), (0.0, 1.0))


def test_arbitrary_viewport_keeps_stable_plane_local_coordinates():
    from aleathor.viewer import SlicePlane, Viewport2D

    plane = SlicePlane.from_arbitrary(
        (10.0, 20.0, 30.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
    viewport = Viewport2D((15.0, 18.0, 30.0), (20.0, 10.0))

    assert viewport.center_uv(plane) == (5.0, -2.0)
    assert viewport.bounds_for(plane) == (-5.0, 15.0, -7.0, 3.0)
    assert viewport.panned(plane, 2.0, 3.0).center == (17.0, 21.0, 30.0)


def test_panel_geometry_helpers_and_viewer_api():
    import pytest

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.config import ViewConfig
    from aleathor.viewer.panel.geometry import (
        axis_rotation_plane, constrain_aspect, data_aspect, frame_size)

    plane = axis_rotation_plane((0.0, 0.0, 0.0), "z", 0.0)
    assert plane.to_world(1.0, 0.0) == (1.0, 0.0, 0.0)
    assert plane.to_world(0.0, 1.0) == (0.0, 0.0, 1.0)
    assert frame_size((0.0, 20.0, 0.0, 10.0), (800, 800)) == (800, 400)
    assert data_aspect((0.0, 20.0, 0.0, 10.0)) == 2.0
    assert constrain_aspect((0.0, 4.0, 0.0, 1.0), 2.0) == (0.0, 4.0, -0.5, 1.5)
    assert SliceViewer(None)._component is None
    with pytest.raises(TypeError, match="unexpected keyword argument 'backend'"):
        SliceViewer(None, backend="panel")


def test_panel_styles_follow_jupyterlab_and_vscode_themes():
    from importlib import resources

    css = resources.files(
        "aleathor.viewer.panel").joinpath("styles.css").read_text()

    assert "--vscode-notebook-editorBackground" in css
    assert "--vscode-editor-foreground" in css
    assert "--vscode-panel-border" in css
    assert "--jp-layout-color0" in css
    assert "--jp-layout-color1" in css
    assert "--jp-ui-font-color1" in css
    assert "--jp-border-color1" in css
    assert "@media (prefers-color-scheme: dark)" not in css
    assert "overflow-y: auto" in css
    assert "overflow-y: auto" in css


def test_lost_particle_report_presentation_groups_and_filters():
    from aleathor.viewer.panel.presentation import (
        lost_particle_group_catalog, lost_particle_group_detail,
        lost_particle_group_technical_detail,
        lost_particle_summary_text)

    report = _lost_particle_viewer_report()
    summary = lost_particle_summary_text(report)
    all_rows = lost_particle_group_catalog(report)
    confirmed = lost_particle_group_catalog(
        report, finding_filter="Confirmed geometry defects")
    review = lost_particle_group_catalog(
        report, finding_filter="Needs analyst review", search="30")

    assert "1 actionable case(s)" in summary
    assert "3 OUTP occurrence(s)" in summary
    assert all_rows["group_index"] == [0, 1]
    assert all_rows["priority"] == ["P1", "P2"]
    assert all_rows["placement"] == ["1 resolved, 1 local-only", "1 ambiguous"]
    assert "uncovered sliver" in all_rows["action"][0]
    assert confirmed["group_index"] == [0]
    assert review["group_index"] == [1]
    detail = lost_particle_group_detail(report, 0)
    technical = lost_particle_group_technical_detail(report, 0)
    assert "High priority · Uncovered space after a boundary" in detail
    assert "Seen in 2 particle histories" in detail
    assert "Cell **C20** ends at surface **S72**" in detail
    assert "Inspect next:" in detail
    assert "Affected histories:** `101, 102`" in technical
    assert "Record:** `0`" in technical
    assert "World witness:** `(5, 6, 7)`" in technical
    assert "Hierarchy:** `10 → 11`" in technical
    assert "Universe path:** `U0 → U4 → U7`" in technical
    assert "Placement evidence:** `transform evidence` · point matches · direction matches" in technical
    assert "Two-sided boundary check" in technical
    assert "Reported cell C20:** before `yes` · after `no`" in technical
    assert "After crossing:** `gap`; owner(s): `none`" in technical
    assert "In active universe U7:" in technical
    assert "C20 (`-1`, negative side)" in technical
    assert "Other universes (not direct local neighbours):** U12" in technical

    second = lost_particle_group_detail(report, 0, record_index=1)
    second_technical = lost_particle_group_technical_detail(
        report, 0, record_index=1)
    assert "Seen in 2 particle histories" in second
    assert "Record:** `1`" in second_technical
    assert "History:** `102`" in second_technical
    assert "World witness" not in second_technical


def test_consistent_lost_particle_transition_is_presented_as_not_reproduced():
    from copy import deepcopy

    from aleathor.viewer.panel.presentation import (
        lost_particle_group_catalog, lost_particle_group_detail,
        lost_particle_summary_text)

    report = deepcopy(_lost_particle_viewer_report())
    group = report["groups"][1]
    group.update(
        diagnosis_kind="consistent_transition", diagnosis_subtype="valid",
        geometry_error=False, kind="valid")
    report["summary"]["diagnosis_kind_counts"] = {
        "confirmed_geometry_error": 2, "consistent_transition": 1}

    catalog = lost_particle_group_catalog(
        report, finding_filter="Not reproduced in loaded model")
    detail = lost_particle_group_detail(report, 1)

    assert catalog["group_index"] == [1]
    assert catalog["priority"] == ["P3"]
    assert catalog["severity"] == ["Not reproduced"]
    assert "not reproduced" in lost_particle_summary_text(report)
    assert "Not reproduced · Transition is coherent" in detail
    assert "lost particle was not reproduced" in detail


def test_standalone_lost_particle_report_validates_input(monkeypatch):
    import panel as pn
    import pytest

    from aleathor.viewer import lost_particle_report_view

    report = _lost_particle_viewer_report()
    extension_calls = []
    monkeypatch.setattr(
        pn, "extension", lambda **kwargs: extension_calls.append(kwargs))
    component = lost_particle_report_view(report)
    assert component.report is report
    assert extension_calls == [{}]
    assert component.selected_group_index == 0
    assert set(component.occurrence.options.values()) == {0, 1}
    assert component.occurrence.value == 0
    component.occurrence.value = 1
    assert "Seen in 2 particle histories" in component.detail.object
    assert "History:** `102`" in component.technical_detail.object
    with pytest.raises(ValueError, match="not an analyzed"):
        lost_particle_report_view({"schema": "wrong"})
    with pytest.raises(TypeError, match="mapping"):
        lost_particle_report_view("outp")
    component.close()


def test_render_service_returns_rgba_image(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    service = SliceRenderService(simple_model)
    result = service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0), bounds=bounds_xy,
        pixel_size=(20, 15), color_by="material"))

    assert result.image_rgba.shape == (15, 20, 4)
    assert result.image_rgba.dtype.name == "uint8"
    assert result.grid_ref is not None
    assert service.cache.get(result.grid_ref) is not None
    assert result.contour_segments


def test_viewer_performance_profiler_is_opt_in_bounded_and_json_safe():
    import json

    from aleathor.viewer import ViewerPerformanceProfiler

    profiler = ViewerPerformanceProfiler(max_events=2)
    profiler.record("ignored", 1.0)
    assert profiler.report()["events"] == []

    profiler.enable()
    profiler.record("sample", 0.3, request_id=1)
    profiler.record("sample", 0.1, request_id=2, operation="navigation")
    profiler.record("paint", 0.2, request_id=2, operation="navigation")
    report = profiler.report()

    assert [event["phase"] for event in report["events"]] == ["sample", "paint"]
    assert report["summary"]["sample"]["median_s"] == pytest.approx(0.1)
    assert report["operations"]["navigation"]["paint"]["count"] == 1
    assert json.loads(json.dumps(report))["schema"] == report["schema"]


def test_render_service_records_phase_timings_when_enabled(
        simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService
    from aleathor.viewer.profiling import ViewerPerformanceProfiler

    profiler = ViewerPerformanceProfiler(enabled=True)
    service = SliceRenderService(simple_model, profiler=profiler)
    service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0), bounds=bounds_xy,
        pixel_size=(20, 15), request_id=17))

    report = profiler.report()
    assert set(report["summary"]) == {
        "sample", "color", "cache", "contours", "labels", "render_total"}
    assert {event["request_id"] for event in report["events"]} == {17}
    timestamps = {
        event["phase"]: event["timestamp_s"] for event in report["events"]}
    assert timestamps["render_total"] <= timestamps["sample"]
    assert timestamps["sample"] <= timestamps["color"] <= timestamps["cache"]


def test_slice_viewer_exposes_opt_in_performance_report(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    viewer.enable_performance_profiling()
    result = viewer.render()
    report = viewer.performance_profile()
    viewer.disable_performance_profiling()

    assert report["summary"]["render_total"]["count"] == 1
    assert {event["request_id"] for event in report["events"]} == {
        result.request_id}
    assert viewer.performance_profiler.enabled is False


def test_render_service_can_disable_contours(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    result = SliceRenderService(simple_model).render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0), bounds=bounds_xy,
        pixel_size=(20, 15), color_by="material", show_contours=False))

    assert result.contour_segments == []


def test_render_service_raster_contours_do_not_create_segments(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    result = SliceRenderService(simple_model).render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0), bounds=bounds_xy,
        pixel_size=(20, 15), color_by="material", contour_mode="raster"))

    assert result.contour_mode == "raster"
    assert result.contour_segments == []
    assert result.stats.contours_s >= 0.0


def test_grid_contour_segments_detect_boundaries():
    from aleathor.viewer.render import _grid_contour_segments

    grid = {
        "nx": 2, "ny": 2, "x_min": 0.0, "x_max": 2.0,
        "y_min": 0.0, "y_max": 2.0,
        "cell_ids": [1, 2, 1, 2], "material_ids": [1, 1, 1, 1],
    }

    cell_segments = _grid_contour_segments(grid, "cell")
    material_segments = _grid_contour_segments(grid, "material")

    assert list(cell_segments) == [((1.0, 0.0), (1.0, 2.0))]
    assert len(material_segments) == 0
    assert all(column.flags.c_contiguous and not column.flags.writeable
               for column in cell_segments.as_column_data().values())


def test_vectorized_contour_runs_preserve_orientation_and_order():
    import numpy as np

    from aleathor.viewer.render import _boundary_masks_to_segments

    horizontal = np.array([
        [True, True, False, True],
        [False, True, True, False],
    ])
    vertical = np.array([
        [True, False, True],
        [True, True, False],
        [False, True, True],
    ])

    segments = _boundary_masks_to_segments(
        horizontal, vertical, 0.0, 4.0, 0.0, 3.0)

    assert list(segments) == [
        ((0.0, 1.0), (2.0, 1.0)),
        ((3.0, 1.0), (4.0, 1.0)),
        ((1.0, 2.0), (3.0, 2.0)),
        ((1.0, 0.0), (1.0, 2.0)),
        ((2.0, 1.0), (2.0, 3.0)),
        ((3.0, 0.0), (3.0, 1.0)),
        ((3.0, 2.0), (3.0, 3.0)),
    ]


def test_contour_columns_own_public_inputs_and_support_indexing():
    import numpy as np

    from aleathor.viewer import ContourSegments

    source = np.array([1.0, 2.0])
    segments = ContourSegments(source, source, source + 1.0, source + 2.0)
    source[:] = 99.0

    assert segments[0] == ((1.0, 1.0), (2.0, 3.0))
    assert segments[:1] == [((1.0, 1.0), (2.0, 3.0))]
    assert all(not column.flags.writeable
               for column in segments.as_column_data().values())


def test_surface_label_layout_clusters_explicit_coincident_participants():
    from aleathor.viewer.render import _grid_labels

    class Slice:
        @staticmethod
        def surface_labels(*args, **kwargs):
            return [{"id": 100001, "px": 10, "py": 10,
                     "coincident_group": "edge-10-10-0"},
                    {"id": 100002, "px": 10, "py": 10,
                     "coincident_group": "edge-10-10-0"}]

    class Model:
        slice = Slice()

    grid = {"nx": 40, "ny": 40, "x_min": 0.0, "x_max": 40.0,
            "y_min": 0.0, "y_max": 40.0}
    labels = _grid_labels(Model(), grid, "none", 0, True, "cell", "curves")

    assert len(labels) == 1
    assert labels[0]["x"] == labels[0]["anchor_x"]
    assert labels[0]["y"] == labels[0]["anchor_y"]
    assert labels[0]["leader"] is False
    assert labels[0]["text"] == "S100001\nS100002"


def test_surface_label_layout_does_not_cluster_pixel_coincidence():
    from aleathor.viewer.render import _grid_labels

    class Slice:
        @staticmethod
        def surface_labels(*args, **kwargs):
            return [{"id": 101, "px": 10, "py": 10},
                    {"id": 102, "px": 10, "py": 10}]

    class Model:
        slice = Slice()

    grid = {"nx": 40, "ny": 40, "x_min": 0.0, "x_max": 40.0,
            "y_min": 0.0, "y_max": 40.0}
    labels = _grid_labels(Model(), grid, "none", 0, True, "cell", "curves")

    assert len(labels) == 2
    assert {label["text"] for label in labels} == {"S101", "S102"}
    assert any(label["leader"] for label in labels)


def test_viewer_grid_labels_use_bounded_sparse_placement_by_default():
    from aleathor.viewer.render import _grid_labels

    calls = []

    class Slice:
        @staticmethod
        def surface_labels(*args, **kwargs):
            calls.append(kwargs)
            return []

    class Model:
        slice = Slice()

    grid = {"nx": 2, "ny": 2, "x_min": 0.0, "x_max": 2.0,
            "y_min": 0.0, "y_max": 2.0}
    _grid_labels(Model(), grid, "none", 0, True, "cell")

    assert calls == [{"margin": 20, "boundary_by": "cell", "method": "sparse"}]


def test_auto_contours_remain_vector_above_the_old_edge_limit():
    import numpy as np

    from aleathor.viewer.render import _render_contours

    size = 101
    checkerboard = np.indices((size, size)).sum(axis=0) % 2
    grid = {
        "nx": size, "ny": size,
        "x_min": 0.0, "x_max": float(size),
        "y_min": 0.0, "y_max": float(size),
        "cell_ids": checkerboard.reshape(-1),
    }
    image = np.zeros((size, size, 4), dtype=np.uint8)

    segments, mode = _render_contours(image, grid, "cell", None, "auto")

    assert mode == "vector"
    assert len(segments) == 2 * (size - 1)


def test_render_line_by_overrides_color_by():
    import numpy as np
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    class Slice:
        def grid(self, **kwargs):
            return {"nx": 2, "ny": 2, "x_min": 0.0, "x_max": 2.0,
                    "y_min": 0.0, "y_max": 2.0,
                    "cell_ids": [1, 2, 1, 2], "material_ids": [1, 1, 1, 1]}

    class Mapper:
        def map_grid(self, model, grid, color_by="material"):
            return np.zeros((2, 2, 4), dtype=np.uint8), []

    class Model:
        slice = Slice()

    result = SliceRenderService(Model(), color_mapper=Mapper()).render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0), bounds=(0.0, 2.0, 0.0, 2.0),
        pixel_size=(2, 2), color_by="material", line_by="cell"))

    assert len(result.contour_segments) == 1


def test_render_generates_cell_labels(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    result = SliceRenderService(simple_model).render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0), bounds=bounds_xy, pixel_size=(30, 30),
        color_by="material", label_by="cell", label_min_pixels=1))

    assert result.labels
    assert result.labels[0]["text"].startswith("C")


def test_render_resolution_preserves_requested_dimensions(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    result = SliceRenderService(simple_model).render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0), bounds=bounds_xy,
        pixel_size=(1100, 1000), show_contours=False))

    assert result.stats.resolution == (1100, 1000)
    assert result.image_rgba.shape == (1000, 1100, 4)


def test_saved_view_ignores_legacy_pixel_limit(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.config import ViewConfig

    config = ViewConfig.from_viewer(SliceViewer(simple_model, pixel_size=(100, 80)))
    document = config.to_dict()
    document["view"]["max_pixels"] = 1
    restored = ViewConfig.from_dict(document, defaults=config)

    assert restored.to_render_request().pixel_size == (100, 80)
    assert "max_pixels" not in restored.to_dict()["view"]


def test_viewer_inspect_uses_existing_cell_path(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model)
    info = viewer.inspect(0.0, 0.0)

    assert info["point"] == (0.0, 0.0, 0.0)
    assert info["cell"] is not None
    assert info["cell"]["material"] == 1
    assert viewer.selection is info
    assert viewer.selected_point == (0.0, 0.0, 0.0)
    assert viewer.selected_cell == info["cell"]["id"]


def test_inspection_marks_multiple_cells_at_one_depth_as_an_overlap():
    from types import SimpleNamespace

    from aleathor.viewer import SlicePlane
    from aleathor.viewer.inspection import InspectionService
    from aleathor.viewer.panel.presentation import selection_text

    cells = [
        SimpleNamespace(id=1, material=1, density=1.0, universe=0, fill=0, name="outer", depth=0),
        SimpleNamespace(id=2, material=2, density=1.0, universe=1, fill=0, name="first", depth=1),
        SimpleNamespace(id=3, material=3, density=1.0, universe=1, fill=0, name="second", depth=1),
    ]
    info = InspectionService(SimpleNamespace(cell_path_at=lambda *_point: cells)).inspect(
        SlicePlane.from_axis("z", 0.0), 1.0, 2.0)

    assert info["overlaps"] == [{"depth": 1, "cells": [info["path"][1], info["path"][2]]}]
    assert "**Overlap:** depth 1: cells 2, 3" in selection_text(info)


def test_inspection_reports_concrete_lattice_placement_context():
    from types import SimpleNamespace

    from aleathor.viewer import SlicePlane
    from aleathor.viewer.inspection import InspectionService
    from aleathor.viewer.panel.presentation import selection_text

    lattice = SimpleNamespace(
        _index=8, id=18, material=0, density=0.0, density_unit="g/cm3",
        universe=0, fill=None, name=None, depth=0, is_lattice=True, lattice_type=1)
    leaf = SimpleNamespace(
        _index=9, id=8341, material=12, density=1.0, density_unit="g/cm3",
        universe=4, fill=None, name=None, depth=1, is_lattice=False)
    model = SimpleNamespace(
        cell_path_at=lambda *_point: [lattice, leaf],
        _ensure_query_caches=lambda: None,
        _sys=SimpleNamespace(volume_path_at_point=lambda *_point: {
            "lattice_steps": [{"lattice_cell_index": 8, "ijk": (12, -4, 0), "fill_universe": 4}],
        }),
    )

    info = InspectionService(model).inspect(SlicePlane.from_axis("z", 0.0), 1.0, 2.0)

    assert info["lattices"] == [{
        "cell": 18, "type": "rectangular", "element": (12, -4, 0), "fill_universe": 4,
    }]
    assert "**Lattice:** C18 · rectangular · U4" in selection_text(info)


def test_selection_text_shows_cell_properties_on_separate_rows():
    from aleathor.colors import ColorMapper
    from aleathor.viewer.panel.presentation import selection_text

    text = selection_text({
        "point": (1.0, 2.0, 3.0),
        "cell": {"id": 4, "material": 5, "density": 0.75, "universe": 6, "name": "fuel"},
        "path": [{"depth": 0, "id": 4}],
    }, ColorMapper())

    assert "**Density:** `0.75 g/cm³`" in text
    assert "**Universe:** <span" in text
    assert "`6`" in text
    assert "**Cell:** <span" in text
    assert "**Material:** <span" in text
    assert "  \n**Material:**" in text
    assert "**Path:** C4" in text


def test_viewer_factory_exported(simple_model):
    import aleathor as ath

    result = ath.viewer(simple_model, pixel_size=(8, 8)).render()

    assert result.image_rgba.shape == (8, 8, 4)


def test_viewer_color_options_use_particle_specific_importances(simple_model):
    from aleathor.colors import normalize_color_by
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))

    assert "importance" not in session.param.color_by.objects
    assert session.param.color_by.objects[-3:] == [
        "importance:neutron", "importance:photon", "importance:electron"]
    assert normalize_color_by("IMP_N") == "importance:neutron"
    assert normalize_color_by("IMP_P") == "importance:photon"
    assert normalize_color_by("IMP_E") == "importance:electron"


def test_viewer_renders_each_particle_importance_color_field(simple_model):
    from aleathor.viewer import SliceViewer

    first, second = simple_model.get_cell(1), simple_model.get_cell(2)
    for particle, values in {
            "neutron": (0.1, 0.9), "photon": (0.2, 0.8),
            "electron": (0.3, 0.7)}.items():
        first.importance[particle], second.importance[particle] = values

    for label, canonical in {
            "IMP_N": "importance:neutron", "IMP_P": "importance:photon",
            "IMP_E": "importance:electron"}.items():
        result = SliceViewer(
            simple_model, bounds=(-10, 10, -10, 10), pixel_size=(16, 16),
            color_by=label).render()
        assert result.color_by == canonical
        assert result.legend


def test_universe_depth_selector_uses_model_placement_depths():
    from pathlib import Path

    import aleathor as ath
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.read_mcnp(str(Path(__file__).parent / "data" /
                              "nested_universes.inp"))
    session = SliceSession(SliceViewer(model, pixel_size=(8, 8)))

    assert session.param.universe_depth.objects == [-1, 0, 1, 2]


def test_legacy_generic_importance_view_config_becomes_imp_n(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.config import ViewConfig

    config = ViewConfig.from_viewer(SliceViewer(simple_model, pixel_size=(8, 8)))
    document = config.to_dict()
    document["view"]["color_by"] = "importance"

    restored = ViewConfig.from_dict(document, defaults=config)

    assert restored.color_by == "importance:neutron"


def test_view_config_round_trip_captures_every_render_field(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.config import FilterConfig, ViewConfig

    viewer = SliceViewer(
        simple_model, axis="y", value=2.5, bounds=(-4, 8, -3, 5), pixel_size=(17, 11),
        color_by="density", line_by="fill", universe_depth=3,
        render_method="ray", ray_rows=9, ray_max_segments=7,
        ray_validation="fast_bidirectional", label_by="material",
        label_min_pixels=23, show_surface_labels=True,
        surface_label_method="boundary", label_font_size=12)
    config = ViewConfig.from_viewer(
        viewer, filter=FilterConfig("Material", "Exclude", (4, 8)))
    document = config.to_dict()
    restored = ViewConfig.from_dict(document, defaults=config)
    request = restored.to_render_request(request_id=14)

    assert restored == config
    assert request.request_id == 14
    assert request.plane == restored.plane
    assert request.bounds == restored.bounds
    assert request.pixel_size == restored.pixel_size
    assert request.color_by == restored.color_by
    assert request.line_by == restored.line_by
    assert request.universe_depth == restored.universe_depth
    assert request.render_method == restored.render_method
    assert request.ray_rows == restored.ray_rows
    assert request.ray_max_segments == restored.ray_max_segments
    assert request.ray_validation == restored.ray_validation
    assert request.show_contours == restored.show_contours
    assert request.label_by == restored.label_by
    assert request.label_min_pixels == restored.label_min_pixels
    assert request.show_surface_labels == restored.show_surface_labels
    assert request.surface_label_method == restored.surface_label_method == "boundary"
    assert request.label_font_size == restored.label_font_size


def test_viewer_defaults_to_bounded_sparse_surface_labels(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)

    assert viewer.state.surface_label_method == "sparse"
    assert session.surface_label_method == "Fast (bounded sparse)"
    assert session.committed_config.to_render_request().surface_label_method == "sparse"


def test_view_config_is_immutable_and_applies_atomically(simple_model):
    from aleathor.viewer import SlicePlane, SliceViewer
    from aleathor.viewer.config import FilterConfig, ViewConfig

    viewer = SliceViewer(simple_model, bounds=(-2, 2, -1, 1), pixel_size=(10, 8))
    config = ViewConfig.from_viewer(viewer, filter=FilterConfig("Cell", "Include", (1,)))
    viewer.state.bounds = (-9, 9, -8, 8)
    viewer.state.color_by = "cell"
    viewer._plane = SlicePlane.from_arbitrary((1, 2, 3), (0, 0, 1))

    assert config.bounds == (-2.0, 2.0, -1.0, 1.0)
    assert config.color_by == "material"
    config.apply_to(viewer)

    assert viewer.plane == config.plane
    assert viewer.state.bounds == config.bounds
    assert viewer.state.pixel_size == config.pixel_size
    assert viewer.state.color_by == config.color_by


def test_view_config_rejects_invalid_persisted_values_without_mutating_viewer(simple_model):
    import pytest

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.config import ViewConfig

    viewer = SliceViewer(simple_model, pixel_size=(8, 6))
    original = ViewConfig.from_viewer(viewer)
    document = original.to_dict()
    document["view"]["pixel_size"] = [0, 6]

    with pytest.raises(ValueError, match="pixel_size values must be positive"):
        ViewConfig.from_dict(document, defaults=original)

    assert ViewConfig.from_viewer(viewer) == original


def test_view_config_requires_a_versioned_document(simple_model):
    import pytest

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.config import ViewConfig

    config = ViewConfig.from_viewer(SliceViewer(simple_model))

    with pytest.raises(ValueError, match="schema_version 1"):
        ViewConfig.from_dict(config.to_dict()["view"], defaults=config)


def test_panel_config_io_round_trips_versioned_configuration(simple_model, tmp_path):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.config_io import load_view_config, save_view_config
    from aleathor.viewer.config import FilterConfig, ViewConfig

    config = ViewConfig.from_viewer(
        SliceViewer(simple_model, pixel_size=(8, 6)),
        filter=FilterConfig("Material", "Exclude", (1, 2)))
    path = tmp_path / "slice-view.json"

    save_view_config(path, config)

    assert path.read_text().find('"schema_version": 2') >= 0
    assert load_view_config(path, defaults=config) == config


def test_view_config_migrates_schema_v1_bounds(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.config import ViewConfig

    defaults = ViewConfig.from_viewer(SliceViewer(simple_model))
    document = defaults.to_dict()
    document["schema_version"] = 1
    document["view"].pop("viewport")
    document["view"]["bounds"] = [80.0, 120.0, 190.0, 210.0]

    restored = ViewConfig.from_dict(document, defaults=defaults)

    assert restored.viewport.center == (100.0, 200.0, 0.0)
    assert restored.viewport.extent == (40.0, 20.0)
    assert restored.bounds == (80.0, 120.0, 190.0, 210.0)


def test_atomic_json_write_preserves_existing_document_on_interruption(
        tmp_path, monkeypatch):
    import pytest

    from aleathor.viewer.panel import config_io

    destination = tmp_path / "checkpoint.json"
    destination.write_text('{"previous": true}\n')

    def interrupted_dump(_data, output, **_kwargs):
        output.write('{"replacement":')
        raise RuntimeError("interrupted")

    monkeypatch.setattr(config_io.json, "dump", interrupted_dump)
    with pytest.raises(RuntimeError, match="interrupted"):
        config_io.write_json(destination, {"replacement": True})

    assert destination.read_text() == '{"previous": true}\n'
    assert list(tmp_path.glob(".checkpoint.json.*.tmp")) == []


def test_panel_filtering_masks_cached_result_without_rendering(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.filtering import apply_filter
    from aleathor.viewer.config import FilterConfig

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    result = viewer.render()
    grid = viewer.render_service.cache.get(result.grid_ref)
    filtered = apply_filter(result, FilterConfig("Material", "Include", (1,)), grid)

    assert filtered is not result
    assert filtered.image_rgba is not result.image_rgba
    assert (filtered.image_rgba[..., 3] <= result.image_rgba[..., 3]).all()


def test_panel_export_helpers_normalize_filenames_and_write_csv(tmp_path):
    import pytest

    from aleathor.viewer import SelectedPoint, SelectionSet
    from aleathor.viewer.panel.export import (
        export_selection_csv, filename_with_suffix)

    selections = SelectionSet()
    selections.add(SelectedPoint(
        point=(1.0, 2.0, 3.0), uv=(1.0, 2.0), cell_id=10,
        material=1, density=0.5, info={}))
    filename = filename_with_suffix("selection", "selection.csv", ".csv")
    path = tmp_path / filename

    assert export_selection_csv(selections, path) == 1
    assert path.read_text().startswith("x,y,z,cell,material,density\n")

    with pytest.raises(ValueError, match="no collected points"):
        export_selection_csv(SelectionSet(), tmp_path / "empty.csv")


def test_panel_png_export_uses_explicit_view_config(simple_model, tmp_path):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.export import export_png
    from aleathor.viewer.config import ViewConfig

    viewer = SliceViewer(simple_model, pixel_size=(8, 6))
    config = ViewConfig.from_viewer(viewer)
    filename = tmp_path / "slice.png"

    exported = export_png(
        viewer.render_service, config, filename=str(filename), resolution=(16, 12),
        write_metadata=True)

    assert exported.filename == str(filename)
    assert exported.resolution == (16, 12)
    assert filename.exists()
    assert (tmp_path / "slice.json").exists()


def test_panel_png_export_can_include_retained_diagnostic_layers(
        simple_model, tmp_path, monkeypatch):
    import json

    from matplotlib.figure import Figure
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.export import export_png
    from aleathor.viewer.config import ViewConfig

    viewer = SliceViewer(simple_model, pixel_size=(8, 6))
    config = ViewConfig.from_viewer(viewer)
    finding = {
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "uv": (0.0, 0.0), "universe_id": 0,
        "current_cell_id": 1, "after_cell_id": 2,
        "source_surface_id": 3,
        "probe_direction": (1.0, 0.0, 0.0), "probe_radius": 0.1,
        "boundary_pieces": [{
            "surface_id": 3,
            "uv_points": ((-0.5, 0.0), (0.5, 0.0)),
        }],
    }
    observed = []

    def inspect_figure(figure, *args, **kwargs):
        observed.append(len(figure.axes[0].collections))

    monkeypatch.setattr(Figure, "savefig", inspect_figure)
    filename = tmp_path / "diagnostic.png"
    export_png(
        viewer.render_service, config, filename=str(filename),
        resolution=(16, 12), write_metadata=True,
        diagnostic_context={
            "check_id": "check-7", "transition_report": {
                "critical_findings": [finding]},
            "selected_critical_index": 0, "selected_component_index": -1,
            "plane": viewer.plane, "show_advanced": True,
        })

    metadata = json.loads((tmp_path / "diagnostic.json").read_text())
    assert observed and observed[0] >= 4
    assert metadata["export"]["diagnostic_layers"] is True
    assert metadata["export"]["diagnostic_check_id"] == "check-7"


def test_viewer_refresh_updates_active_panel_component(simple_model):
    from aleathor.viewer import SliceViewer

    class Component:
        def __init__(self):
            self.results = []

        def set_external_result(self, result):
            self.results.append(result)

    viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    component = Component()
    viewer._component = component
    result = viewer.refresh()

    assert component.results == [result]


def test_set_viewport_pan_zoom_and_export_grid(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    result = viewer.set_viewport((-5, 5, -4, 4), pixel_size=(10, 6))

    assert result.extent == (-5, 5, -4, 4)
    assert result.image_rgba.shape == (6, 10, 4)
    viewer.pan(5, -2)
    assert viewer.state.bounds == (0.0, 10.0, -6.0, 2.0)
    viewer.zoom(0.5)
    assert viewer.state.bounds == (2.5, 7.5, -4.0, 0.0)
    assert len(viewer.export_grid()["cell_ids"]) == 10 * 6

    legacy = SliceViewer(simple_model, pixel_size=(8, 8))
    legacy.set_viewport((-5, 5, -4, 4), (10, 6))
    assert legacy.state.pixel_size == (10, 6)


def test_viewer_center_extent_api_keeps_axis_coordinates_real(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(
        simple_model, axis="z", center=(100.0, 200.0, 300.0),
        extent=(40.0, 20.0), pixel_size=(8, 8))

    assert viewer.plane.value == 300.0
    assert viewer.state.viewport.center == (100.0, 200.0, 300.0)
    assert viewer.build_render_request().bounds == (80.0, 120.0, 190.0, 210.0)
    viewer.pan(5.0, -2.0)
    assert viewer.state.viewport.center == (105.0, 198.0, 300.0)
    viewer.zoom(0.5)
    assert viewer.state.viewport.extent == (20.0, 10.0)


def test_panel_view_helpers_prepare_bokeh_data():
    from types import SimpleNamespace
    import numpy as np
    from aleathor.viewer.panel.presentation import image_data

    result = SimpleNamespace(
        extent=(0.0, 3.0, 0.0, 2.0),
        image_rgba=np.zeros((2, 3, 4), dtype=np.uint8))
    data = image_data(result)

    assert data["image"][0].shape == (2, 3)
    assert data["image"][0].dtype == np.uint32
    assert data["dw"] == [3.0]
    assert data["dh"] == [2.0]


def test_panel_diagnostic_data_marks_witnesses_and_coalesces_provisional_tiles():
    import numpy as np

    from aleathor.viewer.panel.presentation import diagnostic_data

    grid = {
        "normal": (0.0, 0.0, 1.0),
        "x_min": 0.0, "x_max": 4.0, "y_min": 0.0, "y_max": 4.0,
        "nx": 4, "ny": 4,
        "provisional_mask": np.array([
            1, 1, 0, 0,
            1, 1, 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0,
        ], dtype=np.uint8),
    }
    report = {"components": [{
        "category": "overlap", "evidence_level": "confirmed_extent",
        "representative": {"pixel": (2, 1)},
    }, {
        "category": "gap", "evidence_level": "inconclusive",
        "representative": {"pixel": (3, 3)},
    }]}

    data = diagnostic_data(report, grid, tile_size=(2, 2))

    assert data["markers"]["x"] == [2.5]
    assert data["markers"]["y"] == [1.5]
    assert data["markers"]["color"] == ["#8e24aa"]
    assert data["markers"]["marker"] == ["diamond"]
    assert data["provisional"] == {
        "left": [0.0], "right": [2.0], "bottom": [0.0], "top": [2.0],
        "scope": ["viewport"],
    }
    assert data["markers"]["component_index"] == [0]


def test_panel_hides_boundary_only_overlap_from_diagnostic_visuals():
    import numpy as np

    from aleathor.viewer.panel.presentation import (
        diagnostic_boundary_data, diagnostic_data, diagnostic_result_catalog,
        selected_component_outline_data)

    grid = {
        "normal": (0.0, 0.0, 1.0),
        "x_min": 0.0, "x_max": 2.0, "y_min": 0.0, "y_max": 1.0,
        "nx": 2, "ny": 1,
        "cell_ids": np.array([1, 3]),
        "secondary_cell_ids": np.array([2, 4]),
        "coverage": np.array([2, 2]),
        "errors": np.array([1, 1]),
    }
    report = {"components": [{
        "category": "overlap", "status": "boundary_only",
        "evidence_level": "inconclusive", "pixel_bounds": (0, 0, 0, 0),
        "representative": {"pixel": (0, 0)},
    }, {
        "category": "overlap", "status": "confirmed_overlap",
        "evidence_level": "confirmed_extent", "pixel_bounds": (1, 1, 0, 0),
        "representative": {"pixel": (1, 0)},
    }]}

    assert diagnostic_data(report, grid)["markers"]["component_index"] == [1]
    assert set(diagnostic_boundary_data(report, grid)["component_index"]) == {1}
    assert [row["index"] for row in diagnostic_result_catalog(
        report, None)["rows"]] == [1]
    assert selected_component_outline_data(report, grid, 0)["left"] == []
    assert selected_component_outline_data(report, grid, 1)["left"] == [1.0]


def test_panel_hides_boundary_only_critical_overlap_but_keeps_supported_one():
    from types import SimpleNamespace

    from aleathor.viewer.plane import SlicePlane
    from aleathor.viewer.panel.presentation import (
        analytic_boundary_data, critical_finding_data,
        diagnostic_result_catalog)
    from aleathor.viewer.panel.session import SliceSession

    class Analysis:
        @staticmethod
        def coverage_at(x, y, z):
            if x == 0.0:
                return {"kind": "overlap"}
            if abs(x - 10.0) < 1.0:
                return {"kind": "overlap"}
            return {"kind": "unique"}

    findings = [{
        "category": "overlap", "complete": True,
        "uv": (0.0, 0.0), "after_point": (20.0, 0.0, 0.0),
        "before_point": (19.9, 0.0, 0.0),
        "probe_direction": (0.0, 1.0, 0.0), "probe_distance": 0.1,
        "world_point": (0.0, 0.0, 0.0),
        "probe_radius": 0.1, "current_cell_id": 1,
        "after_cell_id": 2, "universe_id": 0, "primary_surface_id": 1,
        "boundary_pieces": [{"surface_id": 1,
                             "uv_points": ((0.0, 0.0), (0.0, 1.0))}],
    }, {
        "category": "overlap", "complete": True,
        "uv": (10.0, 0.0), "after_point": (30.0, 0.0, 0.0),
        "before_point": (29.9, 0.0, 0.0),
        "probe_direction": (0.0, 1.0, 0.0), "probe_distance": 0.1,
        "world_point": (10.0, 0.0, 0.0),
        "probe_radius": 0.1, "current_cell_id": 3,
        "after_cell_id": 4, "universe_id": 0, "primary_surface_id": 2,
        "boundary_pieces": [{"surface_id": 2,
                             "uv_points": ((10.0, 0.0), (10.0, 1.0))}],
    }]
    report = {"critical_findings": findings}
    session = SimpleNamespace(viewer=SimpleNamespace(
        model=SimpleNamespace(analysis=Analysis())))
    SliceSession._mark_boundary_only_critical_overlaps(
        session, report, SlicePlane.from_axis("z"))

    assert findings[0]["visualization_status"] == "boundary_only"
    assert findings[1]["visualization_status"] == "retained"
    assert critical_finding_data(report)["finding_index"] == [1]
    assert analytic_boundary_data(report)["finding_index"] == [1]
    assert [row["index"] for row in diagnostic_result_catalog(
        None, report)["rows"]] == [1]


def test_panel_diagnostic_boundaries_trace_retained_sampled_components():
    import numpy as np

    from aleathor.viewer.panel.presentation import diagnostic_boundary_data

    coverage = np.ones((3, 4), dtype=np.uint8)
    errors = np.zeros((3, 4), dtype=np.uint8)
    primary = np.full((3, 4), -1, dtype=np.int32)
    secondary = np.full((3, 4), -1, dtype=np.int32)
    for x, y in ((0, 0), (1, 0), (0, 1)):
        coverage[y, x], errors[y, x] = 2, 1
        primary[y, x], secondary[y, x] = 1, 2
    coverage[2, 3], errors[2, 3] = 0, 2
    grid = {
        "normal": (0.0, 0.0, 1.0),
        "x_min": 0.0, "x_max": 4.0,
        "y_min": 0.0, "y_max": 3.0, "nx": 4, "ny": 3,
        "cell_ids": primary.ravel(), "secondary_cell_ids": secondary.ravel(),
        "coverage": coverage.ravel(), "errors": errors.ravel(),
    }
    report = {"components": [{
        "category": "overlap", "evidence_level": "confirmed_extent",
        "representative": {"pixel": (0, 0)},
    }, {
        "category": "gap", "evidence_level": "inconclusive",
        "representative": {"pixel": (3, 2)},
    }]}

    transition_report = {"critical_findings": [{
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "universe_id": 4, "current_cell_id": 7,
        "after_cell_id": 8,
        "boundary_pieces": [{
            "surface_id": 9, "uv_points": ((1.0, 1.5), (2.0, 1.5)),
        }],
    }]}
    data = diagnostic_boundary_data(
        report, grid, transition_report=transition_report)

    assert len(data["xs"]) == 7
    assert set(data["component_index"]) == {-1, 0}
    assert data["finding_index"][-1] == 0
    assert data["scope"][-1] == "critical"
    assert "#d32f2f" in data["color"]
    assert data["color"][-1] == "#d32f2f"
    assert "context (extent unchecked)" in data["label"][-1]
    assert "#f9a825" not in data["color"]
    assert all(xs[0] == xs[1] or ys[0] == ys[1]
               for xs, ys in zip(data["xs"], data["ys"]))
    confirmed = diagnostic_boundary_data(
        report, grid, finding_filter="Overlaps")
    assert set(confirmed["component_index"]) == {0}


def test_panel_diagnostic_boundary_types_are_independent_and_group_all_samples():
    from aleathor.viewer.panel.presentation import (
        analytic_boundary_data, sampled_boundary_data)

    base = {
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "universe_id": 4, "current_cell_id": 7,
        "after_cell_id": 8, "source_surface_id": 9,
        "source_occurrence_key": 21,
    }
    first = dict(base, uv=(1.0, 1.5), point_index=0,
                 boundary_pieces=[{
                     "surface_id": 9,
                     "uv_points": ((1.0, 1.5), (2.0, 1.5)),
                 }])
    repeated_piece = dict(base, uv=(1.1, 1.5), point_index=1,
                          boundary_pieces=first["boundary_pieces"])
    second_piece = dict(base, uv=(2.5, 1.5), point_index=2,
                        boundary_pieces=[{
                            "surface_id": 9,
                            "uv_points": ((2.0, 1.5), (3.0, 1.5)),
                        }])

    analytic = analytic_boundary_data({
        "critical_findings": [first, repeated_piece, second_piece]})
    sampled = sampled_boundary_data(None, None)

    assert sampled["xs"] == []
    assert analytic["xs"] == [[1.0, 2.0], [2.0, 3.0]]
    assert analytic["finding_indices"] == [(0, 1, 2), (0, 1, 2)]
    assert analytic["sample_indices"] == [(0, 1), (2,)]
    assert all("NULL boundary" in label for label in analytic["label"])


def test_panel_diagnostic_display_labels_are_subtype_specific():
    from aleathor.viewer.panel.presentation import diagnostic_display_label

    assert diagnostic_display_label("non_adjacent_transition") == "NULL"
    assert diagnostic_display_label("forward_reverse_ray_disagreement") == \
        "Ray trace inconsistency"
    assert diagnostic_display_label("unexpected_transition") == \
        "Unexpected transition"


def test_selected_component_outline_uses_retained_pixel_extent_only():
    from aleathor.viewer.panel.presentation import selected_component_outline_data

    grid = {
        "normal": (0.0, 0.0, 1.0),
        "x_min": -4.0, "x_max": 4.0,
        "y_min": -2.0, "y_max": 2.0,
        "nx": 8, "ny": 4,
    }
    report = {"components": [{
        "category": "overlap", "evidence_level": "confirmed_extent",
        "pixel_bounds": (2, 4, 1, 2), "pixel_count": 6,
    }]}

    data = selected_component_outline_data(report, grid, 0)

    assert data == {
        "left": [-2.0], "right": [1.0],
        "bottom": [-1.0], "top": [1.0],
        "color": ["#8e24aa"],
        "label": ["Selected overlap component extent · 6 retained pixels"],
    }
    assert selected_component_outline_data(report, grid, 2)["left"] == []


def test_panel_diagnostic_component_text_reports_only_bounded_evidence():
    from aleathor.viewer.panel.presentation import diagnostic_component_text

    text = diagnostic_component_text({
        "category": "overlap", "subtype": None, "owner_cell_ids": [72, 93],
        "pixel_count": 12, "status": "confirmed_overlap",
        "representative": {"point": (1.25, -2.5, 60.0)},
        "confirmation": {"minimum_confirmed_scale": 0.05},
        "explanation": {"cells": [{
            "cell_id": 72, "material_id": 4, "universe_id": 0,
            "inline_comment": "sector boundary",
            "csg_expression": "-89 101", "csg_expression_truncated": False,
            "occurrences": [{"occurrence_key": 0x123, "parent_occurrence_key": 0x45}],
        }], "shared_surface_ids": [89], "common_parent_occurrence_keys": [0x45]},
    })

    assert "confirmed overlap" in text
    assert "C72, C93" in text
    assert "(1.25, -2.5, 60)" in text
    assert "0.05" in text
    assert "C72 · M4 · U0 · sector boundary" in text
    assert "O123/P45" in text
    assert "CSG:" in text
    assert "-89 101" in text
    assert "Shared surfaces:** S89" in text
    assert "Shared placement parent:** P45" in text


def test_panel_critical_findings_are_boundary_markers_with_exact_details():
    from aleathor.viewer.panel.presentation import (
        critical_finding_data, critical_finding_text)

    finding = {
        "category": "transition", "subtype": "non_adjacent_transition",
        "evidence_level": "adjacency_plus_coverage", "complete": True,
        "universe_id": 10, "current_cell_id": 100001,
        "after_cell_id": 100002, "source_surface_id": 200001,
        "primary_surface_id": 200001, "connecting_surface_id": -1,
        "uv": (-209.215343151, 742.422296618),
        "world_point": (-209.215343151, 742.422296618, -319.937974152),
        "source_occurrence_key": 0x123, "source_universe_occurrence_key": 0x45,
        "owner_cell_ids": [100002], "candidate_cell_ids": [100001, 100002],
    }
    repeated = dict(finding, uv=(-209.216, 742.423), point_index=2)
    data = critical_finding_data({"critical_findings": [finding, repeated]})

    assert data["x"] == [-209.215343151]
    assert data["y"] == [742.422296618]
    assert data["finding_index"] == [0]
    assert data["color"] == ["#fb8c00"]
    assert data["marker"] == ["x"]
    assert data["support_count"] == [2]
    assert "U10 · C100001 → C100002 · S200001" in data["label"][0]
    assert "2 exact witnesses" in data["label"][0]

    text = critical_finding_text(finding)
    assert "NULL" in text
    assert "Universe:** U10" in text
    assert "Transition:** C100001 → C100002" in text
    assert "S200001 / S200001" in text
    assert "adjacency_plus_coverage" in text
    assert "Occurrence:** O123 / UO45" in text


def test_panel_diagnostic_filter_and_summary_show_observations_without_verdicts():
    from aleathor.viewer.panel.presentation import (
        critical_finding_data, diagnostic_summary_text)

    findings = [{
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "uv": (1.0, 2.0), "current_cell_id": 1,
        "after_cell_id": 2, "universe_id": 0, "primary_surface_id": 3,
    }, {
        "category": "overlap", "subtype": "overlap", "complete": True,
        "uv": (3.0, 4.0), "current_cell_id": 4, "after_cell_id": 5,
        "universe_id": 0, "primary_surface_id": 6,
    }]
    transitions = {"critical_findings": findings,
                   "verification_complete": True}

    filtered = critical_finding_data(
        transitions, finding_filter="Transitions")
    assert filtered["finding_index"] == [0]
    assert filtered["marker"] == ["x"]

    complete = diagnostic_summary_text(
        {"components": [], "incomplete": False},
        {"critical_findings": [], "verification_complete": True})
    incomplete = diagnostic_summary_text(
        {"components": [], "incomplete": True},
        {"critical_findings": [], "verification_complete": False})
    assert complete == incomplete == "No geometry errors found."

    verified = diagnostic_summary_text(
        {"components": [], "incomplete": False},
        {"critical_findings": [], "verification_complete": True,
         "verification_scope": "full_view", "arrangement_complete": True,
         "occurrence_enumeration_complete": True})
    assert verified == "No geometry errors found."


def test_arrangement_completion_map_compacts_implicit_queue_and_prioritizes_risk():
    from aleathor.viewer.panel.presentation import arrangement_completion_data

    report = {
        "verification_scope": "full_view",
        "verification_plan": {
            "bounds": (0.0, 4.0, 0.0, 2.0),
            "grid_shape": (4, 2),
        },
        "arrangement_next_base_tile_offset": 5,
        "critical_tiles": [{
            "uv_min": (0.0, 0.0), "uv_max": (1.0, 1.0),
            "complete": True, "subdivision_depth": 0,
        }, {
            "uv_min": (1.0, 0.0), "uv_max": (2.0, 1.0),
            "complete": False, "subdivided": True,
            "subdivision_depth": 0,
        }, {
            "uv_min": (1.0, 0.0), "uv_max": (1.5, 0.5),
            "complete": False, "subdivision_depth": 1,
            "native_stop_reason": "unsupported_curve",
        }],
        "arrangement_pending_tiles": [{
            "uv_min": (1.5, 0.0), "uv_max": (2.0, 0.5),
            "subdivision_depth": 1,
        }],
    }

    data = arrangement_completion_data(report)

    assert data["status"] == [
        "subdivided", "incomplete", "queued", "queued", "verified"]
    assert data["left"][3:] == [1.0, 0.0]
    assert data["right"][3:] == [4.0, 1.0]
    assert data["bottom"][3:] == [1.0, 0.0]
    assert data["top"][3:] == [2.0, 1.0]
    assert data["map_truncated"] == [False] * 5

    bounded = arrangement_completion_data(report, maximum=2)
    assert bounded["status"] == ["subdivided", "incomplete"]
    assert bounded["map_truncated"] == [True, True]


def test_arrangement_completion_map_compacts_centre_out_suffix_to_four_bands():
    from aleathor.viewer.panel.presentation import arrangement_completion_data

    data = arrangement_completion_data({
        "verification_scope": "full_view",
        "verification_plan": {
            "bounds": (0.0, 4.0, 0.0, 4.0),
            "grid_shape": (4, 4),
            "ordering": "center_out_rows_then_columns",
        },
        # Physical row 1 is complete. On physical row 2, centre columns 1
        # and 2 are complete. The untouched suffix is therefore the two outer
        # rows plus the left/right bands of the partial row.
        "arrangement_next_base_tile_offset": 6,
    })

    assert data["status"] == ["queued"] * 4
    assert list(zip(data["left"], data["right"],
                    data["bottom"], data["top"])) == [
        (0.0, 4.0, 0.0, 1.0),
        (0.0, 4.0, 3.0, 4.0),
        (0.0, 1.0, 2.0, 3.0),
        (3.0, 4.0, 2.0, 3.0),
    ]


def test_full_view_diagnostic_summary_omits_arrangement_bookkeeping():
    from aleathor.viewer.panel.presentation import diagnostic_summary_text

    text = diagnostic_summary_text(
        {"components": [], "incomplete": False},
        {"critical_findings": [], "verification_complete": False,
         "verification_scope": "full_view",
         "verified_arrangement_page_count": 7,
         "subdivided_verification_page_count": 2,
         "incomplete_verification_page_count": 1,
         "verification_tiles_queued": 11})

    assert text == "No geometry errors found."


def test_diagnostic_result_catalog_groups_sorts_filters_and_caps():
    from aleathor.viewer.panel.presentation import diagnostic_result_catalog

    report = {"components": [{
        "category": "overlap", "evidence_level": "confirmed_extent",
        "owner_cell_ids": [7, 8], "pixel_count": 12,
        "explanation": {"cells": [{"cell_id": 7, "universe_id": 4}]},
    }, {
        "category": "gap", "evidence_level": "inconclusive",
        "owner_cell_ids": [], "pixel_count": 3,
    }]}
    transition = {
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "universe_id": 10, "current_cell_id": 100001,
        "after_cell_id": 100002, "primary_surface_id": 200001,
        "source_surface_id": 200001, "uv": (0.0, 0.0),
    }
    transitions = {"critical_findings": [
        transition, dict(transition, uv=(0.1, 0.1))]}

    catalog = diagnostic_result_catalog(
        report, transitions, sort_by="Severity", maximum=2)
    assert catalog["total"] == 2
    assert catalog["omitted"] == 0
    assert [row["kind"] for row in catalog["rows"]] == ["overlap", "transition"]
    assert catalog["rows"][1]["witness_count"] == 2
    assert "C100001 → C100002 at S200001" in catalog["rows"][1]["label"]
    assert catalog["rows"][1]["indices"] == (0, 1)
    assert catalog["rows"][1]["evidence_group_count"] == 1

    unresolved = diagnostic_result_catalog(
        report, transitions, finding_filter="Unresolved")
    assert unresolved["total"] == 1
    assert unresolved["rows"][0]["source"] == "coverage"
    assert unresolved["rows"][0]["complete"] is False


def test_diagnostic_catalog_families_show_owners_and_preserve_occurrences():
    from aleathor.diagnostics import slice_diagnostic_certification
    from aleathor.viewer.panel.presentation import diagnostic_result_catalog

    base = {
        "category": "overlap", "subtype": "overlap", "kind": "overlap",
        "complete": True, "universe_id": 97, "current_cell_id": 970133,
        "after_cell_id": -1, "source_surface_id": 971074,
        "primary_surface_id": 971074, "connecting_surface_id": -1,
        "source_universe_occurrence_key": 9,
        "owner_cell_ids": [971433, 971792], "after_owner_count": 2,
        "uv": (0.0, 0.0),
    }
    findings = [
        dict(base, source_occurrence_key=11),
        dict(base, source_occurrence_key=12, uv=(2.0, 0.0)),
        dict(base, source_occurrence_key=11, uv=(0.1, 0.0)),
        dict(base, source_occurrence_key=11,
             owner_cell_ids=[971500, 971501], uv=(4.0, 0.0)),
    ]
    report = {"critical_findings": findings}

    catalog = diagnostic_result_catalog(None, report)

    assert catalog["total"] == 2
    first = catalog["rows"][0]
    assert first["indices"] == (0, 1, 2)
    assert first["evidence_group_count"] == 2
    assert first["witness_count"] == 3
    assert "C971433/C971792" in first["label"]
    assert "C-1" not in first["label"]
    certification = slice_diagnostic_certification(None, report)
    assert certification["counts"]["overlap"] == 3

    mixed_certainty = diagnostic_result_catalog(None, {
        "critical_findings": [base, dict(base, complete=False)]})
    assert mixed_certainty["total"] == 1
    assert {row["kind"] for row in mixed_certainty["rows"]} == {"overlap"}


def test_session_navigates_samples_inside_a_related_finding_family(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    base = {
        "category": "overlap", "subtype": "overlap", "kind": "overlap",
        "complete": True, "universe_id": 0, "current_cell_id": 1,
        "after_cell_id": -1, "source_surface_id": 1,
        "primary_surface_id": 1, "owner_cell_ids": [1, 2],
        "after_owner_count": 2, "source_universe_occurrence_key": 1,
    }
    session.transition_diagnostic_report = {"critical_findings": [
        dict(base, source_occurrence_key=10, uv=(0.0, 0.0)),
        dict(base, source_occurrence_key=11, uv=(1.0, 0.0)),
    ]}
    session._new_diagnostic_check(session.committed_config)
    session.select_diagnostic_result("critical", 0, focus=False)

    assert session.diagnostic_sample_navigation()["label"].startswith(
        "Sample **1 of 2**")
    session.select_relative_diagnostic_sample(1)
    assert session.diagnostic_selected_critical_index == 1
    assert "sample 2 of 2" in session.diagnostic_navigator_text


def test_bokeh_diagnostic_navigator_selection_and_focus_are_presentation_only(
        simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    session.apply(record_history=False)
    finding = {
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "universe_id": 0, "current_cell_id": 1,
        "after_cell_id": 2, "primary_surface_id": 3,
        "source_surface_id": 3, "uv": (0.0, 0.0),
        "probe_direction": (1.0, 0.0, 0.0), "probe_radius": 0.01,
        "verification_tile_index": 0,
        "boundary_pieces": [{
            "surface_id": 3, "roles": ("source", "primary"),
            "uv_points": ((-0.1, 0.0), (0.1, 0.0)),
        }],
    }
    session.transition_diagnostic_report = {
        "critical_findings": [finding],
        "critical_tiles": [{"uv_min": (-0.1, -0.2),
                            "uv_max": (0.1, 0.2), "complete": True}],
        "verification_scope": "full_view",
        "verification_plan": {
            "bounds": (-0.1, 0.1, -0.2, 0.2), "grid_shape": (1, 1)},
        "arrangement_next_base_tile_offset": 1,
    }
    session.diagnostic_grid = {
        "normal": (0.0, 0.0, 1.0),
        "x_min": -1.0, "x_max": 1.0, "y_min": -1.0, "y_max": 1.0,
        "nx": 4, "ny": 4,
    }
    session.diagnostic_report = {"components": [{
        "category": "overlap", "evidence_level": "confirmed_extent",
        "representative": {"pixel": (1, 1)},
        "pixel_bounds": (1, 2, 1, 2), "pixel_count": 4,
    }]}
    plot = BokehSlicePlot(session)
    plot.show()
    original_bounds = session.committed_config.bounds

    assert plot.diagnostic_boundary_renderer.visible
    assert plot.diagnostic_renderer.visible
    assert plot.critical_diagnostic_renderer.visible
    assert not plot.sampled_boundary_renderer.visible
    assert not plot.provisional_renderer.visible
    assert not plot.arrangement_completion_renderer.visible
    assert not any(renderer.visible
                   for renderer in plot.advanced_evidence_renderers)
    plot.set_all_diagnostics_visible(True)
    assert plot.sampled_boundary_renderer.visible
    assert not plot.provisional_renderer.visible
    assert plot.arrangement_completion_renderer.visible
    assert all(renderer.visible
               for renderer in plot.advanced_evidence_renderers)
    plot.set_all_diagnostics_visible(False)
    plot.set_unchecked_areas_visible(True)
    assert plot.provisional_renderer.visible
    assert not plot.arrangement_completion_renderer.visible

    session.select_diagnostic_result("coverage", 0, focus=False)
    plot.sync_diagnostic_selection()
    assert plot.selected_component_outline.data["left"] == [-0.5]
    assert plot.selected_component_outline.data["right"] == [0.5]

    session.select_diagnostic_result("critical", 0, focus=True)
    plot.sync_diagnostic_selection()
    plot.focus_bounds(session.diagnostic_focus_bounds)

    assert plot.critical_diagnostics.selected.indices == [0]
    assert plot.diagnostics.selected.indices == []
    assert plot.selected_evidence_witness.data["x"] == [0.0]
    assert plot.selected_evidence_probe.data["x0"] == [-0.01]
    assert plot.selected_evidence_probe.data["x1"] == [0.01]
    assert plot.selected_evidence_points.data["label"] == [
        "Before-side probe", "After-side probe"]
    assert plot.selected_evidence_tile.data["left"] == [-0.1]
    assert plot.selected_evidence_boundary.data["xs"] == [[-0.1, 0.1]]
    assert plot.selected_evidence_boundary.data["label"] == [
        "S3 · source/primary active boundary context (extent unchecked)"]
    assert plot.selected_component_outline.data["left"] == []
    assert plot.arrangement_completion.data["status"] == ["verified"]
    assert (plot.figure.x_range.start, plot.figure.x_range.end,
            plot.figure.y_range.start, plot.figure.y_range.end) == \
        session.diagnostic_focus_bounds
    assert session.committed_config.bounds == original_bounds


def test_selected_critical_evidence_projects_world_probe_into_arbitrary_plane():
    import pytest

    from aleathor.viewer import SlicePlane
    from aleathor.viewer.panel.presentation import selected_critical_evidence_data

    plane = SlicePlane.from_arbitrary(
        origin=(4.0, 5.0, 6.0), normal=(1.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0))
    report = {
        "critical_findings": [{
            "uv": (2.0, 3.0), "probe_direction": (0.0, 1.0, 0.0),
            "probe_radius": 0.25, "verification_tile_index": 0,
            "boundary_pieces": [{
                "surface_id": 44, "role_flags": 5,
                "uv_points": ((1.5, 3.0), (2.5, 3.0)),
            }],
        }],
        "critical_tiles": [{"uv_min": (1.5, 2.5),
                            "uv_max": (2.5, 3.5)}],
    }

    data = selected_critical_evidence_data(
        report, 0, plane, display_span=10.0)

    assert data["witness"]["x"] == [2.0]
    assert data["probe"]["x0"] == pytest.approx([1.75])
    assert data["probe"]["x1"] == pytest.approx([2.25])
    assert data["probe"]["y0"] == pytest.approx([3.0])
    assert data["direction"]["x1"] == pytest.approx([2.8])
    assert data["tile"] == {
        "left": [1.5], "right": [2.5], "bottom": [2.5], "top": [3.5],
        "label": ["Retained verification tile 0"],
    }
    assert data["boundary"]["xs"] == [[1.5, 2.5]]
    assert data["boundary"]["label"] == [
        "S44 · source/connecting active boundary context (extent unchecked)"]


def test_selected_cell_overlay_uses_cached_cell_ids_without_resampling():
    from types import SimpleNamespace

    import numpy as np

    from aleathor.viewer.panel.presentation import selected_cell_overlay_data

    result = SimpleNamespace(
        image_rgba=np.zeros((2, 3, 4), dtype=np.uint8),
        extent=(-1.0, 2.0, -2.0, 0.0))
    grid = {"cell_ids": np.array([7, 8, -1, 8, 7, 9], dtype=np.intc)}
    data = selected_cell_overlay_data(
        result, grid, {"current_cell_id": 7, "after_cell_id": 8})

    rgba = data["image"][0].view(np.uint8).reshape((2, 3, 4))
    ids = grid["cell_ids"].reshape((2, 3))
    assert np.all(rgba[ids == 7] == (66, 165, 245, 82))
    assert np.all(rgba[ids == 8] == (239, 83, 80, 92))
    assert np.all(rgba[ids < 0] == 0)
    assert data["x"] == [-1.0]
    assert data["dh"] == [2.0]


def test_selected_cell_overlay_does_not_allocate_without_a_finding(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from aleathor.viewer.panel import presentation

    result = SimpleNamespace(
        image_rgba=np.zeros((100, 100, 4), dtype=np.uint8),
        extent=(-1.0, 1.0, -1.0, 1.0))
    monkeypatch.setattr(
        presentation.np, "zeros_like",
        lambda *_args, **_kwargs: pytest.fail("unexpected overlay allocation"))

    assert presentation.selected_cell_overlay_data(
        result, {"cell_ids": []}, None) == {
            "image": [], "x": [], "y": [], "dw": [], "dh": []}


def test_session_exports_compact_grouped_diagnostic_receipt(simple_model, tmp_path):
    import json

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    finding = {
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "uv": (1.0, 2.0), "world_point": (1.0, 2.0, 0.0),
        "universe_id": 0, "current_cell_id": 1, "after_cell_id": 2,
        "primary_surface_id": 3, "source_surface_id": 3,
    }
    session.diagnostic_report = {
        "incomplete": False, "published_component_count": 0,
        "provisional_pixels": 0, "components": []}
    session.transition_diagnostic_report = {
        "verification_complete": True, "critical_complete": True,
        "critical_finding_count": 2,
        "critical_findings": [finding, dict(finding, uv=(1.1, 2.1))]}
    session.diagnostic_summary_text = "complete"
    session.diagnostic_export_filename = str(tmp_path / "receipt")

    session.export_diagnostic_receipt()

    output = tmp_path / "receipt.json"
    receipt = json.loads(output.read_text())
    assert receipt["schema"] == "aleathor.slice-diagnostic-receipt.v2"
    assert receipt["certification"]["state"] == "errors_found"
    assert receipt["certification"]["analysis_complete"] is False
    assert receipt["view"]["bounds"] == [-10.0, 10.0, -10.0, 10.0]
    assert receipt["transition_receipt"]["critical_finding_count"] == 2
    assert len(receipt["critical_finding_groups"]) == 1
    assert receipt["critical_finding_groups"][0]["witness_count"] == 2
    assert receipt["critical_finding_groups"][0]["witness_uv"] == [[1.0, 2.0], [1.1, 2.1]]
    assert "exported" in session.status_text


def test_diagnostic_model_identity_uses_native_counts_without_python_views():
    from aleathor.viewer.panel.session import _diagnostic_model_identity

    class Native:
        cell_count = 500000
        surface_count = 750000

    class LargeModel:
        title = "Synthetic model"
        _sys = Native()

        @property
        def cells(self):
            raise AssertionError("cell wrappers must not be materialized")

        @property
        def surfaces(self):
            raise AssertionError("surface wrappers must not be materialized")

    assert _diagnostic_model_identity(LargeModel()) == {
        "kind": "runtime_counts", "title": "Synthetic model",
        "cell_count": 500000, "surface_count": 750000,
        "geometry_revision": 0}


def test_diagnostic_model_identity_hashes_source_and_rejects_changes(tmp_path):
    import hashlib
    import pytest

    from aleathor.viewer.panel.session import (
        _diagnostic_model_identity, _file_stat_identity)

    class Native:
        cell_count = 2
        surface_count = 3

    class LoadedModel:
        title = "loaded"
        _sys = Native()
        _source_format = "mcnp"
        _source_sha256 = None

    source = tmp_path / "model.mcnp"
    source.write_bytes(b"loaded geometry\n")
    model = LoadedModel()
    model._source_path = str(source)
    model._source_stat = _file_stat_identity(source)

    assert _diagnostic_model_identity(model) == {
        "kind": "source_sha256", "source_format": "mcnp",
        "sha256": hashlib.sha256(b"loaded geometry\n").hexdigest(),
        "cell_count": 2, "surface_count": 3, "geometry_revision": 0}

    changed = LoadedModel()
    changed._source_path = str(source)
    changed._source_stat = _file_stat_identity(source)
    source.write_bytes(b"changed geometry with a different size\n")
    with pytest.raises(ValueError, match="changed after"):
        _diagnostic_model_identity(changed)


def test_session_selects_a_critical_finding_without_inventing_component_area(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    finding = {
        "category": "overlap", "subtype": "overlap",
        "evidence_level": "sampled_point", "complete": True,
        "universe_id": 0, "current_cell_id": 1, "after_cell_id": 2,
        "source_surface_id": 7, "primary_surface_id": 7,
        "uv": (0.0, 0.0), "world_point": (0.0, 0.0, 0.0),
        "point": (1.0, 2.0, 3.0), "direction": (0.0, 1.0, 0.0),
        "owner_cell_ids": [2],
        "tile_index": 0,
    }
    session.transition_diagnostic_report = {
        "critical_findings": [finding, dict(finding, uv=(0.1, 0.1))],
        "critical_tiles": [{"sources": [
            {"kind": "transition_component", "index": 3}]}],
    }

    session.select_critical_finding(0)

    assert session.diagnostic_selected_critical_index == 0
    assert session.diagnostic_selected_component_index == -1
    assert session.diagnostic_selected_bounds is None
    assert "Overlap confirmed" in session.diagnostic_detail_text
    assert "sample **B**" in session.diagnostic_detail_text
    assert "2 retained sample(s)" in session.diagnostic_detail_text
    assert "A = before · ★ = boundary · B = after" in \
        session.diagnostic_detail_text
    assert "ALEATHOR SLICE GEOMETRY DIAGNOSTIC" in \
        session.diagnostic_selected_evidence_text
    assert "universe_local_point=(1, 2, 3)" in \
        session.diagnostic_selected_evidence_text
    assert "universe_local_direction=(0, 1, 0)" in \
        session.diagnostic_selected_evidence_text
    assert "# C1 (current)" in session.diagnostic_selected_cards_text
    assert "# C2 (after, after owner)" in session.diagnostic_selected_cards_text
    assert "# S7 (source, primary)" in session.diagnostic_selected_cards_text
    assert "normalized MCNP-style" in session.diagnostic_selected_cards_text


def test_session_rechecks_selected_critical_finding_in_its_local_universe():
    import aleathor as ath
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model()
    primary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=901)
    duplicate = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=902)
    model.add_cell(region=-primary, cell_id=91)
    model.add_cell(region=+duplicate, cell_id=92)
    retained = model.analysis.check_transition(
        universe=0, current_cell=91, surface=901,
        point=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
    retained.update(
        source_surface_id=901, uv=(0.0, 0.0),
        world_point=(0.0, 0.0, 0.0))
    session = SliceSession(SliceViewer(model, pixel_size=(16, 16)))
    session.transition_diagnostic_report = {"critical_findings": [retained]}
    check = session._new_diagnostic_check(session.committed_config)
    session.select_critical_finding(0)
    session.set_selected_diagnostic_review("Needs investigation")

    session.rerun_selected_critical_finding()

    confirmation = session.diagnostic_critical_confirmation
    assert confirmation["kind"] == "non_adjacent_transition"
    assert confirmation["after_cell_id"] == 92
    assert confirmation["complete"] is True
    assert "Focused recheck:" in session.diagnostic_detail_text
    assert "Matches retained classification:** yes" in session.diagnostic_detail_text
    assert "Focused transition check: NULL" in session.status_text
    assert check.review_annotations
    assert len(check.followups) == 1
    assert check.followups[0].kind == "witness_recheck"
    assert "NULL" in check.followups[0].summary
    assert "Follow-up history" in session.diagnostic_followup_text
    assert "confirmation" not in retained


def test_bounded_viewer_diagnostics_default_to_viewport_gap_domain():
    import aleathor as ath

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model("gap domain")
    sphere = ath.Sphere(0, 0, 0, radius=5.0)
    model.add_cell(region=-sphere, material=1, density=1.0)
    session = SliceSession(SliceViewer(model, pixel_size=(32, 32)))
    session.apply(record_history=False)

    assert session.diagnostic_required_domain == "Displayed viewport is required"
    assert session._diagnostic_required_domain(session.committed_config) == session.committed_config.bounds
    session.run_bounded_diagnostics()
    initial_gaps = [item for item in session.diagnostic_report["components"]
                    if item["category"] == "gap"]
    assert initial_gaps
    assert any(item["evidence_level"].startswith("confirmed") for item in initial_gaps)

    session.diagnostic_required_domain = "No required domain (gaps inconclusive)"
    session.run_bounded_diagnostics()
    undeclared_gaps = [item for item in session.diagnostic_report["components"]
                       if item["category"] == "gap"]
    assert undeclared_gaps
    assert all(item["evidence_level"] == "inconclusive" for item in undeclared_gaps)

    session.diagnostic_required_domain = "Custom U/V domain is required"
    session.diagnostic_domain_u_min, session.diagnostic_domain_u_max = (-9.0, 9.0)
    session.diagnostic_domain_v_min, session.diagnostic_domain_v_max = (-8.0, 8.0)
    assert session._diagnostic_required_domain(session.committed_config) == (-9.0, 9.0, -8.0, 8.0)


def test_geometry_checks_survive_framing_changes_and_can_be_restored(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(24, 24)))
    session.apply(record_history=False)
    session.run_bounded_diagnostics()
    check_id = session.diagnostic_active_check_id
    report = session.diagnostic_report

    session.zoom(0.5)
    session.apply(record_history=False)

    assert session.diagnostic_active_check_id == check_id
    assert session.diagnostic_report is report
    assert session.diagnostic_checks[0].inspection_bounds == session.committed_config.bounds

    session.step_slice(1)

    assert session.diagnostic_active_check_id == ""
    assert session.diagnostic_report is None
    assert session.diagnostic_checks[0].diagnostic_report is report

    session.step_slice(-1)

    assert session.diagnostic_active_check_id == check_id
    assert session.diagnostic_report is report
    assert session.viewer.plane == session.diagnostic_checks[0].config.plane

    session.activate_diagnostic_check("")
    session.apply(record_history=False)

    assert session.diagnostic_active_check_id == ""
    assert session.diagnostic_report is None


def test_geometry_issue_focus_commits_a_real_rendered_view():
    import aleathor as ath

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model("focus issue")
    outer = ath.Sphere(0, 0, 0, radius=5.0)
    inner = ath.Sphere(0, 0, 0, radius=2.0)
    model.add_cell(region=-outer, material=1, density=1.0)
    model.add_cell(region=-inner, material=2, density=1.0)
    session = SliceSession(SliceViewer(model, pixel_size=(24, 24)))
    session.apply(record_history=False)
    session.run_bounded_diagnostics()
    report = session.diagnostic_report
    checked_bounds = session.diagnostic_checks[0].config.bounds
    checked_quality = session.diagnostic_checks[0].quality
    overlap_index = next(
        index for index, item in enumerate(report["components"])
        if item["category"] == "overlap")

    session.select_diagnostic_result("coverage", overlap_index, focus=True)
    focus_bounds = session.diagnostic_focus_bounds
    session.render_diagnostic_focus()

    assert session.committed_config.bounds == pytest.approx(focus_bounds)
    assert session.render_result.extent == pytest.approx(focus_bounds)
    assert session.diagnostic_report is report
    assert session.diagnostic_checks[0].inspection_bounds == pytest.approx(
        focus_bounds)
    session.diagnostic_quality = "Fast"
    assert session._arrangement_work()[0].bounds == checked_bounds
    receipt = session.diagnostic_receipt()
    assert receipt["view"]["bounds"] == list(checked_bounds)
    assert receipt["quality"] == checked_quality

    parent = session.diagnostic_checks[0]
    session.set_selected_diagnostic_review("Reviewed")
    finding_key = session._selected_diagnostic_finding_key()
    session.start_local_diagnostic_verification()

    child = session._active_diagnostic_check()
    assert child.parent_check_id == parent.check_id
    assert child.parent_finding_key == finding_key
    assert child.config.bounds == pytest.approx(focus_bounds)
    assert parent.diagnostic_report is report
    assert parent.review_annotations[finding_key] == "Reviewed"
    assert parent.child_check_ids == (child.check_id,)

    session.remove_active_diagnostic_check()
    assert session.can_undo_remove_diagnostic_check() is True
    session.undo_remove_diagnostic_check()
    assert session.diagnostic_active_check_id == child.check_id


def test_failed_recheck_restores_the_previous_completed_check(
        simple_model, monkeypatch):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(24, 24)))
    session.apply(record_history=False)
    session.run_bounded_diagnostics()
    check_id = session.diagnostic_active_check_id
    report = session.diagnostic_report
    summary = session.diagnostic_summary_text
    monkeypatch.setattr(
        session, "_compute_bounded_diagnostics",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("boom")))

    session.run_bounded_diagnostics()

    assert session.diagnostic_active_check_id == check_id
    assert session.diagnostic_report is report
    assert session.diagnostic_summary_text == summary
    assert session.status_text == "Bounded diagnostics failed: boom"


def test_retained_check_grid_budget_keeps_compact_finding_evidence(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(24, 24)))
    session.diagnostic_retained_grid_bytes = 0
    session.apply(record_history=False)
    session.run_bounded_diagnostics()
    first = session.diagnostic_checks[0]
    first_report = first.diagnostic_report

    session.run_bounded_diagnostics()

    assert first.heavy_data_evicted is True
    assert first.diagnostic_report is first_report
    assert "cell_ids" not in first.diagnostic_grid
    assert session._grid_coordinates(first.diagnostic_grid) == (
        -10.0, 10.0, -10.0, 10.0, 24, 24)
    assert "compact evidence" in " ".join(session.diagnostic_check_choices())


def test_geometry_investigation_workspace_round_trip_and_read_only_import(
        simple_model, tmp_path):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.investigation import DiagnosticFollowUpRecord
    from aleathor.viewer.panel.session import SliceSession

    simple_model._source_sha256 = "a" * 64
    simple_model._source_format = "synthetic"
    session = SliceSession(SliceViewer(simple_model, pixel_size=(24, 24)))
    session.apply(record_history=False)
    session.run_bounded_diagnostics()
    check = session._active_diagnostic_check()
    check.review_annotations["coverage:test"] = "Reviewed"
    check.followups = (DiagnosticFollowUpRecord.create(
        "followup-1", "witness_recheck", "coverage:test",
        simple_model.geometry_revision, "retained follow-up", "{}"),)
    filename = tmp_path / "investigation.json"
    session.diagnostic_workspace_filename = str(filename)

    session.export_diagnostic_workspace()

    document = __import__("json").loads(filename.read_text())
    assert document["schema"] == \
        "aleathor.geometry-investigation-workspace.v3"
    assert "cell_ids" not in document["checks"][0]["diagnostic_grid"]

    restored = SliceSession(SliceViewer(simple_model, pixel_size=(24, 24)))
    restored.apply(record_history=False)
    restored.diagnostic_workspace_filename = str(filename)
    restored.load_diagnostic_workspace()

    assert len(restored.diagnostic_checks) == 1
    assert restored.diagnostic_active_check_id == check.check_id
    assert restored.diagnostic_stale is False
    assert restored.diagnostic_checks[0].heavy_data_evicted is True
    assert restored.diagnostic_checks[0].review_annotations == {
        "coverage:test": "Reviewed"}
    assert restored.diagnostic_checks[0].followups[0].summary == \
        "retained follow-up"
    assert restored.diagnostic_receipt()["compatibility"] == "current"

    simple_model._source_sha256 = "b" * 64
    historical = SliceSession(SliceViewer(simple_model, pixel_size=(24, 24)))
    historical.apply(record_history=False)
    original_bounds = historical.committed_config.bounds
    historical.diagnostic_workspace_filename = str(filename)
    historical.load_diagnostic_workspace()

    assert historical.diagnostic_stale is True
    assert historical.committed_config.bounds == original_bounds
    assert "read-only historical evidence" in historical.status_text
    assert historical.diagnostic_receipt()["compatibility"] == \
        "obsolete_geometry"


def test_invalid_geometry_workspace_does_not_replace_retained_checks(
        simple_model, tmp_path):
    import json

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    session.apply(record_history=False)
    session.run_bounded_diagnostics()
    retained = list(session.diagnostic_checks)
    filename = tmp_path / "invalid-investigation.json"
    filename.write_text(json.dumps({
        "schema": "aleathor.geometry-investigation-workspace.v1",
        "model": {}, "active_check_id": "missing", "checks": [],
    }))
    session.diagnostic_workspace_filename = str(filename)

    session.load_diagnostic_workspace()

    assert session.diagnostic_checks == retained
    assert "active check does not exist" in session.status_text


def test_bounded_viewer_diagnostics_cap_the_fast_grid(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(1000, 1000)))
    assert session._diagnostic_resolution((1000, 1000)) == (256, 256)
    session.diagnostic_max_pixels = 100
    resolution = session._diagnostic_resolution((1000, 500))
    assert resolution[0] * resolution[1] <= 100
    assert resolution[0] / resolution[1] == 2.0


def test_bounded_viewer_publishes_only_current_verification_progress(
        simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(32, 32)))
    session._diagnostic_generation = 4
    session.diagnostic_running = True

    session._publish_diagnostic_progress(4, 9, 57)
    assert session.status_text == \
        "Screen complete · verification page 9 of 57 completed…"
    session._publish_diagnostic_progress(3, 10, 57)
    assert session.status_text == \
        "Screen complete · verification page 9 of 57 completed…"


def test_viewer_full_arrangement_action_requires_screen_and_resumes_pages(
        simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    session.apply(record_history=False)

    session.run_slice_arrangement_verification()
    assert "Screen the visible slice" in session.status_text

    config = session.committed_config
    coarse = simple_model.analysis.screen_slice_transitions(
        axis="z", value=0.0, bounds=config.bounds,
        horizontal_rays=2, vertical_rays=2)
    session.transition_diagnostic_report = coarse
    session.diagnostic_report = {
        "components": [], "incomplete": False,
        "published_component_count": 0, "provisional_pixels": 0,
    }
    session.diagnostic_arrangement_tile_span = 10.0
    session.diagnostic_max_critical_tiles = 1
    session.diagnostic_arrangement_batches = 1
    snapshots = []

    work = session._arrangement_work()
    cancelled = session._compute_arrangement_verification(
        *work, cancelled=lambda: True)
    assert cancelled["verification_stop_reason"] == "cancelled"
    assert cancelled["verification_tiles_processed"] == 0
    assert cancelled["verification_tiles_queued"] == 4
    session._publish_arrangement_diagnostics(cancelled)
    assert "cancelled; progress was retained" in session.status_text

    first = session._compute_arrangement_verification(
        *work, batch_complete=lambda report:
        snapshots.append((report["verification_tiles_processed"],
                          report["verification_tiles_queued"])))
    session._publish_arrangement_diagnostics(first)

    assert snapshots == [(1, 3)]
    assert first["verification_scope"] == "full_view"
    assert first["verification_tiles_processed"] == 1
    assert first["verification_tiles_queued"] == 3
    assert first["arrangement_complete"] is False
    assert "paused with 3 page(s) queued" in session.status_text

    session.run_slice_arrangement_verification()
    second = session.transition_diagnostic_report
    assert second["verification_tiles_processed"] == 2
    assert second["verification_tiles_queued"] == 2
    assert second["verification_plan"] == first["verification_plan"]

    session.diagnostic_arrangement_batches = 0
    session.run_slice_arrangement_verification()
    complete = session.transition_diagnostic_report
    assert complete["arrangement_complete"] is True
    assert complete["verified_arrangement_page_count"] == 4
    assert complete["verification_tiles_queued"] == 0
    assert "sampled occurrence discovery" in session.status_text
    assert session.diagnostic_summary_text == "Gaps: **1**"


def test_guided_diagnostic_action_tracks_scan_verify_resume_retry_and_rescan(
        simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    assert session.diagnostic_primary_action()["action"] == "scan"

    session.transition_diagnostic_report = {"verification_scope": "components"}
    assert session.diagnostic_primary_action() == {
        "action": "verify", "label": "Verify full 2D arrangement",
        "disabled": False}

    session.transition_diagnostic_report = {
        "verification_scope": "full_view", "verification_has_more": True,
        "arrangement_complete": False}
    assert session.diagnostic_primary_action()["action"] == "resume"

    session.transition_diagnostic_report = {
        "verification_scope": "full_view", "verification_has_more": False,
        "arrangement_complete": False}
    assert session.diagnostic_primary_action()["action"] == "retry"

    session.transition_diagnostic_report["arrangement_complete"] = True
    assert session.diagnostic_primary_action()["action"] == "scan"
    assert session.diagnostic_primary_action()["label"] == \
        "Run geometry check again"

    session.diagnostic_running = True
    assert session.diagnostic_primary_action() == {
        "action": "running", "label": "Geometry check running…",
        "disabled": True}


def test_geometry_edit_marks_diagnostic_evidence_stale_and_blocks_trust(
        simple_model):
    import pytest
    import aleathor as ath
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.diagnostic_report = {
        "incomplete": False, "published_component_count": 0,
        "provisional_pixels": 0, "components": []}
    session.transition_diagnostic_report = {
        "verification_scope": "full_view", "arrangement_complete": True,
        "critical_findings": []}
    session._diagnostic_geometry_revision = simple_model.geometry_revision
    session.diagnostic_summary_text = "**2D arrangement verified.**"

    simple_model.add_cell(-ath.Sphere(30, 0, 0, radius=1), cell_id=30)

    assert session.diagnostic_stale is True
    assert "Results stale · geometry changed" in session.diagnostic_summary_text
    assert session.diagnostic_primary_action() == {
        "action": "scan", "label": "Geometry changed · run check again",
        "disabled": False}
    with pytest.raises(ValueError, match="stale"):
        session.diagnostic_receipt()
    with pytest.raises(ValueError, match="stale"):
        session.arrangement_checkpoint()


def test_geometry_revision_ignores_non_geometric_cell_edits(simple_model):
    revision = simple_model.geometry_revision
    cell = simple_model.get_cell(1)
    cell.material = 2
    cell.density = 3.0
    cell.name = "renamed"
    cell.importance["neutron"] = 0.5
    assert simple_model.geometry_revision == revision

    cell.fill = 7
    assert simple_model.geometry_revision == revision + 1
    simple_model.remove_cell(2)
    assert simple_model.geometry_revision == revision + 2


def test_guided_diagnostic_action_runs_async_screen_then_arrangement(simple_model):
    from queue import Queue

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    callbacks = Queue()
    session.set_diagnostic_dispatcher(callbacks.put)

    def finish_current_action():
        while session.diagnostic_running:
            callbacks.get(timeout=15.0)()

    session.start_guided_geometry_check()
    finish_current_action()
    assert session.diagnostic_primary_action()["action"] == "verify"

    session.start_guided_geometry_check()
    finish_current_action()
    assert session.transition_diagnostic_report["arrangement_complete"] is True
    assert session.diagnostic_primary_action()["action"] == "scan"


def test_async_arrangement_continues_across_batches_and_pauses_at_boundary(
        simple_model):
    from queue import Queue

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    initial = {
        "verification_scope": "full_view", "verification_has_more": True,
        "arrangement_complete": False, "verification_tiles_processed": 0,
        "verification_tiles_queued": 10,
        "verified_arrangement_page_count": 0,
        "subdivided_verification_page_count": 0,
        "incomplete_verification_page_count": 0,
        "critical_findings": [],
    }
    session.diagnostic_report = {
        "components": [], "incomplete": False,
        "omitted_component_count": 0, "incomplete_point_count": 0,
    }
    session.transition_diagnostic_report = initial
    check = session._new_diagnostic_check(session.committed_config)
    check.transition_report = initial
    check.diagnostic_report = session.diagnostic_report
    callbacks = Queue()
    session.set_diagnostic_dispatcher(callbacks.put)
    calls = []

    def one_batch(config, report, **_kwargs):
        processed = int(report["verification_tiles_processed"]) + 1
        calls.append(processed)
        return {
            **report,
            "verification_tiles_processed": processed,
            "verification_tiles_queued": 10 - processed,
            "verified_arrangement_page_count": processed,
            "verification_has_more": processed < 10,
            "arrangement_complete": processed == 10,
            "occurrence_enumeration_complete": processed == 10,
            "verification_stop_reason": "complete" if processed == 10 else "batch",
        }

    session._compute_arrangement_verification = one_batch
    session.start_slice_arrangement_verification()
    while session.diagnostic_running:
        callbacks.get(timeout=5.0)()

    assert calls == list(range(1, 11))
    assert session.diagnostic_execution_state == "completed"
    assert session.transition_diagnostic_report["arrangement_complete"] is True

    session.transition_diagnostic_report = initial
    check.transition_report = initial
    calls.clear()
    session.start_slice_arrangement_verification()
    completion = callbacks.get(timeout=5.0)
    session.pause_arrangement_verification()
    completion()

    assert calls == [1]
    assert session.diagnostic_running is False
    assert session.diagnostic_execution_state == "paused"
    assert check.execution_stop_reason == "paused_by_user"
    assert "Paused by you" in session.status_text


def test_automatic_checkpoint_name_follows_model_and_slice_but_preserves_user_path(
        simple_model):
    from dataclasses import replace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session._ensure_automatic_checkpoint_filename()
    first = session.diagnostic_checkpoint_filename
    assert first.startswith("geometry_arrangement_")
    assert first.endswith(".json")

    session.committed_config = replace(
        session.committed_config, bounds=(-9.0, 9.0, -10.0, 10.0))
    session._ensure_automatic_checkpoint_filename()
    assert session.diagnostic_checkpoint_filename != first

    session.diagnostic_checkpoint_filename = "chosen/checkpoint.json"
    session.committed_config = replace(
        session.committed_config, bounds=(-8.0, 8.0, -10.0, 10.0))
    session._ensure_automatic_checkpoint_filename()
    assert session.diagnostic_checkpoint_filename == "chosen/checkpoint.json"


def test_arrangement_checkpoint_round_trip_resumes_in_a_fresh_session(
        simple_model, tmp_path, monkeypatch):
    import json

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel import session as session_module
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    session.apply(record_history=False)
    config = session.committed_config
    session.transition_diagnostic_report = \
        simple_model.analysis.screen_slice_transitions(
            axis="z", value=0.0, bounds=config.bounds,
            horizontal_rays=2, vertical_rays=2)
    session.diagnostic_report = {
        "components": [], "incomplete": False,
        "published_component_count": 0, "provisional_pixels": 0,
    }
    session.diagnostic_arrangement_tile_span = 10.0
    session.diagnostic_max_critical_tiles = 1
    session.diagnostic_arrangement_batches = 1
    session.run_slice_arrangement_verification()
    partial = session.transition_diagnostic_report
    assert partial["verification_tiles_processed"] == 1

    filename = tmp_path / "arrangement"
    session.diagnostic_checkpoint_filename = str(filename)
    session.export_arrangement_checkpoint()
    document = json.loads((tmp_path / "arrangement.json").read_text())
    assert document["schema"] == \
        "aleathor.slice-arrangement-checkpoint.v1"
    assert document["transition_report"]["verification_tiles_processed"] == 1
    assert "critical_findings" in document["transition_report"]
    assert session._arrangement_checkpoint_armed is True
    session.clear_bounded_diagnostics()
    assert session._arrangement_checkpoint_armed is False

    restored = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    restored.apply(record_history=False)
    restored.diagnostic_checkpoint_filename = str(filename)
    restored.load_arrangement_checkpoint()
    loaded = restored.transition_diagnostic_report
    assert loaded["verification_tiles_processed"] == 1
    assert loaded["verification_plan"] == partial["verification_plan"]
    assert isinstance(loaded["verification_plan"]["bounds"], tuple)
    assert "resume when ready" in restored.status_text

    restored.diagnostic_arrangement_tile_span = 10.0
    restored.diagnostic_max_critical_tiles = 1
    restored.diagnostic_arrangement_batches = 0
    autosaves = []
    real_write_json = session_module.write_json

    def record_write(path, data):
        autosaves.append(data["transition_report"][
            "verification_tiles_processed"])
        real_write_json(path, data)

    clock = iter((0.0, 31.0, 62.0, 93.0))
    monkeypatch.setattr(session_module, "write_json", record_write)
    monkeypatch.setattr(session_module, "perf_counter", lambda: next(clock))
    restored.run_slice_arrangement_verification()
    assert restored.transition_diagnostic_report["arrangement_complete"] is True
    assert restored.transition_diagnostic_report[
        "verification_tiles_processed"] == 4
    assert autosaves == [2, 3, 4]
    persisted = json.loads((tmp_path / "arrangement.json").read_text())
    assert persisted["transition_report"]["verification_tiles_processed"] == 4


def test_arrangement_checkpoint_rejects_a_different_view(simple_model, tmp_path):
    from dataclasses import replace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    session.apply(record_history=False)
    session.transition_diagnostic_report = {
        "verification_scope": "full_view", "verification_plan": {}}
    session.diagnostic_checkpoint_filename = str(tmp_path / "arrangement.json")
    session.export_arrangement_checkpoint()

    restored = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    restored.apply(record_history=False)
    restored.committed_config = replace(
        restored.committed_config, bounds=(-9.0, 10.0, -10.0, 10.0))
    restored.diagnostic_checkpoint_filename = str(tmp_path / "arrangement.json")
    restored.load_arrangement_checkpoint()

    assert restored.transition_diagnostic_report is None
    assert "different slice view" in restored.status_text


def test_arrangement_autosave_failure_keeps_newly_verified_progress(
        simple_model, tmp_path, monkeypatch):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel import session as session_module
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    session.apply(record_history=False)
    config = session.committed_config
    session.transition_diagnostic_report = \
        simple_model.analysis.screen_slice_transitions(
            axis="z", value=0.0, bounds=config.bounds,
            horizontal_rays=2, vertical_rays=2)
    session.diagnostic_report = {
        "components": [], "incomplete": False,
        "published_component_count": 0, "provisional_pixels": 0,
    }
    session.diagnostic_arrangement_tile_span = 10.0
    session.diagnostic_max_critical_tiles = 1
    session.diagnostic_arrangement_batches = 1
    session.run_slice_arrangement_verification()
    assert session.transition_diagnostic_report[
        "verification_tiles_processed"] == 1
    session.diagnostic_checkpoint_filename = str(tmp_path / "arrangement.json")
    session.export_arrangement_checkpoint()

    def fail_write(_path, _data):
        raise OSError("disk unavailable")

    monkeypatch.setattr(session_module, "write_json", fail_write)
    session.run_slice_arrangement_verification()

    assert session.transition_diagnostic_report[
        "verification_tiles_processed"] == 2
    assert "Checkpoint autosave failed: disk unavailable" in session.status_text


def test_bounded_viewer_quality_profiles_respect_advanced_caps(simple_model, monkeypatch):
    from dataclasses import replace

    import aleathor as ath
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    monkeypatch.setattr(ath, "parallel_max_threads", lambda: 16)
    session = SliceSession(SliceViewer(simple_model, pixel_size=(32, 32)))
    config = replace(session.committed_config,
                     bounds=(-150.0, 150.0, -150.0, 150.0))

    fast = session._transition_diagnostic_policy(config)
    assert fast["ray_count"] == 31
    assert fast["tile_span"] == 1.0
    assert fast["local_rays"] == 4
    assert fast["batch_limit"] == 1
    assert fast["max_workers"] == 16
    assert fast["batch_size"] == 16
    assert fast["occurrence_discovery"] == "sampled"

    session.diagnostic_occurrence_discovery = \
        "Exhaustive discovery (experimental)"
    session.diagnostic_max_exhaustive_occurrence_hits = 123
    exhaustive = session._transition_diagnostic_policy(config)
    assert exhaustive["occurrence_discovery"] == "exhaustive"
    assert exhaustive["max_exhaustive_occurrence_hits"] == 123

    session.diagnostic_quality = "Balanced"
    balanced = session._transition_diagnostic_policy(config)
    assert balanced["ray_count"] == 121
    assert balanced["tile_span"] == 0.2
    assert balanced["local_rays"] == 8
    assert balanced["batch_limit"] == 0
    assert balanced["max_workers"] == 16

    session.diagnostic_quality = "Thorough"
    thorough = session._transition_diagnostic_policy(config)
    assert thorough["ray_count"] == 301
    assert thorough["tile_span"] == 0.1
    assert thorough["local_rays"] == 12
    assert thorough["batch_limit"] == 0
    assert thorough["max_workers"] == 16

    session.diagnostic_transition_rays = 20
    session.diagnostic_critical_tile_span = 0.05
    session.diagnostic_max_curves_per_tile = 100
    session.diagnostic_max_workers = 2
    session.diagnostic_parallel_scratch_bytes = 100 * 1024 * 1024
    capped = session._transition_diagnostic_policy(config)
    assert capped["ray_count"] == 20
    assert capped["tile_span"] == 0.05
    assert capped["max_curves_per_tile"] == 100
    assert capped["max_workers"] == 2
    assert capped["max_parallel_scratch_bytes"] == 100 * 1024 * 1024

def test_bounded_viewer_deep_scan_retains_the_viewport_result():
    import aleathor as ath

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model("deep scan")
    outer = ath.Sphere(0, 0, 0, radius=5.0)
    inner = ath.Sphere(0, 0, 0, radius=2.0)
    model.add_cell(region=-outer, material=1, density=1.0)
    model.add_cell(region=-inner, material=2, density=1.0)
    session = SliceSession(SliceViewer(model, pixel_size=(32, 32)))
    session.apply(record_history=False)
    session.run_bounded_diagnostics()
    viewport_report = session.diagnostic_report
    overlap_index = next(index for index, item in enumerate(viewport_report["components"])
                         if item["category"] == "overlap")

    session.select_diagnostic_component(overlap_index)
    session.start_deep_scan_selected_component()

    assert session.diagnostic_report is viewport_report
    assert session.deep_diagnostic_report is not None
    assert session.deep_diagnostic_grid is not None
    assert "Deep scan:" in session.status_text


def test_bounded_viewer_exact_local_coverage_has_no_tile_omissions():
    import aleathor as ath

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model("exact local")
    outer = ath.Sphere(0, 0, 0, radius=5.0)
    inner = ath.Sphere(0, 0, 0, radius=2.0)
    model.add_cell(region=-outer, material=1, density=1.0)
    model.add_cell(region=-inner, material=2, density=1.0)
    session = SliceSession(SliceViewer(model, pixel_size=(32, 32)))
    session.apply(record_history=False)
    session.run_bounded_diagnostics()
    overlap_index = next(index for index, item in enumerate(session.diagnostic_report["components"])
                         if item["category"] == "overlap")
    session.select_diagnostic_component(overlap_index)
    session.diagnostic_deep_mode = "Exact local coverage"

    session.start_deep_scan_selected_component()

    assert session.deep_diagnostic_report is not None
    assert session.deep_diagnostic_report["incomplete"] is False
    assert "diagnostics_incomplete" not in session.deep_diagnostic_grid
    confirmed = next(item for item in session.deep_diagnostic_report["components"]
                     if item["evidence_level"].startswith("confirmed"))
    assert confirmed["explanation"] is not None
    cards = confirmed["explanation"]["cells"]
    assert {card["cell_id"] for card in cards} == {1, 2}
    assert all(len(card["surface_ids"]) == 1 for card in cards)
    assert len({surface_id for card in cards for surface_id in card["surface_ids"]}) == 2


def test_bounded_viewer_can_deep_scan_a_selected_provisional_region(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(32, 32)))
    session.apply(record_history=False)
    session.run_bounded_diagnostics()
    session.select_diagnostic_region((-2.0, 2.0, -2.0, 2.0))
    session.diagnostic_deep_mode = "Exact local coverage"

    session.start_deep_scan_selected_component()

    assert session.diagnostic_selected_bounds == (-2.0, 2.0, -2.0, 2.0)
    assert session.deep_diagnostic_report is not None


def test_panel_view_updates_stable_bokeh_sources_for_a_new_render():
    from types import SimpleNamespace

    import numpy as np

    from aleathor.viewer import SlicePlane
    from aleathor.viewer.panel.plot import BokehSlicePlot

    def renderer():
        return SimpleNamespace(data_source=None, glyph=SimpleNamespace(text_font_size=None), visible=None)

    result = SimpleNamespace(
        image_rgba=np.zeros((2, 2, 4), dtype=np.uint8), extent=(0.0, 2.0, 0.0, 2.0),
        contour_segments=[], validation_intervals=[], contour_mode="vector",
        labels=[{"x": 1.0, "y": 1.0, "text": "C1", "kind": "cell"}],
        label_font_size=10, legend=[])
    class RecordingContext:
        calls = 0

        def deliver(self, operation):
            self.calls += 1
            operation()
            return True

    context = RecordingContext()
    view = BokehSlicePlot(SimpleNamespace(
        frame_box=(2, 2), viewer=SimpleNamespace(plane=SlicePlane.from_axis("z", 0.0))), context=context)
    image_source = SimpleNamespace(data=None)
    contour_source = SimpleNamespace(data=None)
    validation_source = SimpleNamespace(data=None)
    label_source = SimpleNamespace(data=None)
    surface_label_source = SimpleNamespace(data=None)
    view.source = image_source
    view.contours = contour_source
    view.validation = validation_source
    view.labels = label_source
    view.surface_labels = surface_label_source
    view.image_renderer = renderer()
    view.contour_renderer = renderer()
    view.validation_renderer = renderer()
    view.label_renderer = renderer()
    view.surface_label_renderer = renderer()
    view.contour_renderer.data_source = contour_source
    view.validation_renderer.data_source = validation_source
    view.label_renderer.data_source = label_source
    view.surface_label_renderer.data_source = surface_label_source
    view.figure = SimpleNamespace(
        frame_width=None, frame_height=None,
        x_range=SimpleNamespace(start=None, end=None), y_range=SimpleNamespace(start=None, end=None),
        xaxis=SimpleNamespace(axis_label=None), yaxis=SimpleNamespace(axis_label=None))
    view.legend = SimpleNamespace(object=None)

    view.apply_result(result)

    assert view.source is image_source
    assert view.contours is contour_source
    assert view.validation is validation_source
    assert view.labels is label_source
    assert view.surface_labels is surface_label_source
    assert view.source.data["image"][0].shape == (2, 2)
    assert view.label_renderer.data_source is view.labels
    assert view.labels.data["text"] == ["C1"]
    assert view.label_renderer.visible is True
    assert view.surface_label_renderer.visible is False
    assert view.contour_renderer.visible is True
    assert context.calls == 1


def test_bokeh_plot_first_cell_labels_unhide_initially_empty_renderer(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(32, 32)))
    session.apply(record_history=False)
    plot = BokehSlicePlot(session)
    plot.show()

    assert plot.labels.data["text"] == []
    assert plot.label_renderer.visible is False
    assert plot.label_renderer.glyph.background_fill_color == "black"
    assert plot.label_renderer.glyph.background_fill_alpha == 0.48
    assert plot.surface_label_renderer.glyph.background_fill_color == "darkred"
    assert plot.surface_label_renderer.glyph.background_fill_alpha == 0.6

    session.label_by = "cell"
    session.apply(record_history=False)
    plot.apply_result(session.render_result)

    assert plot.labels.data["text"]
    assert all(text.startswith("C") for text in plot.labels.data["text"])
    assert plot.label_renderer.visible is True


def test_refresh_uses_browser_bounds_and_preserves_draft_controls(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    plot = BokehSlicePlot(session)
    plot.show()
    committed_color = session.committed_config.color_by
    session.color_by = "density"
    bounds = (-7.0, 13.0, -4.0, 6.0)
    original = session.render_result
    plot.refresh_request.data = {"bounds": [bounds], "token": ["refresh:1"]}

    assert session.committed_config.bounds == bounds
    assert session.render_result is not original
    assert session.committed_config.color_by == committed_color
    assert session.color_by == "density"
    # A second click still renders even when the visible bounds are unchanged.
    first = session.render_result
    plot.refresh_request.data = {"bounds": [bounds], "token": ["refresh:2"]}
    assert session.render_result is not first
    plot.close()
    last = session.render_result
    plot.refresh_request.data = {"bounds": [bounds], "token": ["refresh:3"]}
    assert session.render_result is last


def test_bokeh_plot_range_and_tap_events_call_session_once():
    from types import SimpleNamespace

    from aleathor.viewer.panel.plot import BokehSlicePlot

    calls = []
    session = SimpleNamespace(
        viewer=SimpleNamespace(selections=[]),
        navigate=lambda bounds, **kwargs: calls.append(("navigate", bounds, kwargs)),
        inspect=lambda u, v: calls.append(("inspect", u, v)),
    )
    plot = BokehSlicePlot(session)
    plot.selection = SimpleNamespace(data=None)

    plot._ranges_changed(SimpleNamespace(x0=1.0, x1=2.0, y0=3.0, y1=4.0))
    plot._tap(SimpleNamespace(x=5.0, y=6.0))

    assert calls == [
        ("navigate", (1.0, 2.0, 3.0, 4.0), {}),
        ("inspect", 5.0, 6.0),
    ]
    assert plot.selection.data == {"x": [5.0], "y": [6.0]}

    calls.clear()
    plot._ranges_updating = True
    plot._ranges_changed(SimpleNamespace(x0=7.0, x1=8.0, y0=9.0, y1=10.0))
    plot._ranges_updating = False
    plot.close()
    plot._tap(SimpleNamespace(x=7.0, y=8.0))

    assert calls == []


def test_bokeh_plot_tap_captures_an_armed_three_point_plane_input():
    from types import SimpleNamespace

    from aleathor.viewer.panel.plot import BokehSlicePlot

    calls = []
    session = SimpleNamespace(
        capture_plane_point=lambda u, v: calls.append((u, v)) or True,
        inspect=lambda u, v: calls.append(("inspect", u, v)),
    )
    plot = BokehSlicePlot(session)

    plot._tap(SimpleNamespace(x=5.0, y=6.0))

    assert calls == [(5.0, 6.0)]


def test_bokeh_plot_tap_captures_an_armed_view_center():
    from types import SimpleNamespace

    from aleathor.viewer.panel.plot import BokehSlicePlot

    calls = []
    session = SimpleNamespace(
        capture_plane_point=lambda _u, _v: False,
        capture_view_center=lambda u, v: calls.append((u, v)) or True,
        inspect=lambda u, v: calls.append(("inspect", u, v)),
    )
    plot = BokehSlicePlot(session)

    plot._tap(SimpleNamespace(x=5.0, y=6.0))

    assert calls == [(5.0, 6.0)]


def test_panel_three_point_plane_builds_plane_and_accepts_plot_points(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.plane_mode = "Plane from 3 points"
    session.point1_x, session.point1_y, session.point1_z = (1.0, 2.0, 3.0)
    session.point2_x, session.point2_y, session.point2_z = (3.0, 2.0, 3.0)
    session.point3_x, session.point3_y, session.point3_z = (1.0, 5.0, 3.0)

    plane = session.draft_plane()

    assert plane.origin == (1.0, 2.0, 3.0)
    assert plane.normal[2] > 0
    # Point 1 -> Point 2 is the displayed horizontal (U) direction.
    assert plane.to_world(1.0, 0.0) == (2.0, 2.0, 3.0)
    session.pick_plane_point(2)
    assert session.capture_plane_point(4.0, 5.0) is True
    assert (session.point2_x, session.point2_y, session.point2_z) == (4.0, 5.0, 0.0)
    assert session.picking_plane_point == 0


def test_panel_view_center_accepts_a_plot_point(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(
        simple_model, axis="z", value=3.0, pixel_size=(8, 8)))

    session.pick_view_center()
    assert session.capture_view_center(4.0, 5.0) is True

    assert (session.center_x, session.center_y, session.center_z) == (4.0, 5.0, 3.0)
    assert session.picking_view_center is False
    assert "apply changes" in session.status_text


def test_panel_two_point_plane_rotates_about_the_selected_axis(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.plane_mode = "Plane from 2 points"
    session.rotation_axis = "z"
    session.point1_x, session.point1_y, session.point1_z = (1.0, 2.0, 3.0)
    session.point2_x, session.point2_y, session.point2_z = (1.0, 4.0, 9.0)

    plane = session.draft_plane()

    # The Z component of Point 2 is ignored for the rotation; P1 is the
    # origin of the Z-axis rotation and P1 -> P2 supplies its 90° angle.
    assert plane.origin == (1.0, 2.0, 3.0)
    assert plane.to_world(1.0, 0.0) == (1.0, 3.0, 3.0)


def test_panel_two_point_plane_projects_and_commits_an_off_plane_view_center(
        simple_model):
    import pytest

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    session.plane_mode = "Plane from 2 points"
    session.rotation_axis = "z"
    # This defines the vertical plane x=5 while the initial center is (0,0,0).
    session.point1_x, session.point1_y, session.point1_z = (5.0, 0.0, 0.0)
    session.point2_x, session.point2_y, session.point2_z = (5.0, 1.0, 0.0)

    session.apply()

    assert not session.status_text.startswith("Render failed:")
    assert session.viewer.plane.from_world(session.viewport.center)[2] == \
        pytest.approx(0.0, abs=1e-12)
    assert (session.center_x, session.center_y, session.center_z) == \
        pytest.approx((5.0, 0.0, 0.0), abs=1e-12)


def test_panel_mcnp_basis_uses_direct_u_and_v_vectors(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.plane_mode = "MCNP basis"
    session.origin_x, session.origin_y, session.origin_z = (4.0, 5.0, 6.0)
    session.mcnp_u_x, session.mcnp_u_y, session.mcnp_u_z = (0.0, 1.0, 0.0)
    session.mcnp_v_x, session.mcnp_v_y, session.mcnp_v_z = (0.0, 0.0, 1.0)

    plane = session.draft_plane()

    assert plane.to_world(1.0, 0.0) == (4.0, 6.0, 6.0)
    assert plane.to_world(0.0, 1.0) == (4.0, 5.0, 7.0)


def test_panel_three_point_plane_rejects_collinear_points(simple_model):
    import pytest

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.plane_mode = "Plane from 3 points"
    session.point1_x, session.point1_y, session.point1_z = (0.0, 0.0, 0.0)
    session.point2_x, session.point2_y, session.point2_z = (1.0, 1.0, 1.0)
    session.point3_x, session.point3_y, session.point3_z = (2.0, 2.0, 2.0)

    with pytest.raises(ValueError, match="non-collinear"):
        session.draft_plane()


def test_panel_can_flip_a_custom_plane_normal(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.normal_x, session.normal_y, session.normal_z = (1.0, -2.0, 3.0)
    origin = session.origin

    session.flip_custom_plane_normal()

    assert session.origin == origin
    assert (session.normal_x, session.normal_y, session.normal_z) == (-1.0, 2.0, -3.0)


def test_bokeh_plot_uses_responsive_equal_aspect_image_ranges(simple_model):
    from bokeh.models import DataRange1d, ResetTool, SingleIntervalTicker

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    plot = BokehSlicePlot(session)
    pane = plot.show()

    assert isinstance(plot.figure.x_range, DataRange1d)
    assert isinstance(plot.figure.y_range, DataRange1d)
    assert plot.figure.match_aspect is True
    assert plot.figure.aspect_scale == 1
    assert plot.figure.sizing_mode == "scale_width"
    # Panel explicitly owns the responsive box it offers to Bokeh.
    assert pane.sizing_mode == "scale_width"
    assert pane.min_width == 0
    assert plot.figure.select_one(ResetTool) is None
    assert plot.figure.x_range.renderers == [plot.image_renderer]
    assert plot.figure.y_range.renderers == [plot.image_renderer]
    assert isinstance(plot.ticker, SingleIntervalTicker)
    assert plot.figure.xaxis[0].ticker is plot.ticker
    assert plot.figure.yaxis[0].ticker is plot.ticker
    assert plot.ticker.interval == 1.0
    assert plot.ticker.num_minor_ticks == 5
    callbacks = plot.figure.js_property_callbacks
    assert len(callbacks["change:inner_width"]) == 2
    assert callbacks["change:inner_width"] == callbacks["change:inner_height"]
    code = next(callback.code for callback in callbacks["change:inner_width"]
                if "_aleathor_resize_state" in callback.code)
    assert "have_updated_interactively" in code
    assert "requestAnimationFrame" in code
    assert "Math.max(xSpan / scaleWidth" in code
    assert "Math.min(xSpan / previousWidth" not in code
    assert "set_viewport_draft" not in code
    tick_callbacks = plot.figure.js_property_callbacks
    assert len(tick_callbacks["change:inner_width"]) == 2
    tick_code = next(callback.code for callback in tick_callbacks["change:inner_width"]
                     if "_aleathor_tick_state" in callback.code)
    assert "ticker.interval = interval" in tick_code
    assert "ticker.num_minor_ticks = subdivisions" in tick_code
    assert "Math.max(" in tick_code
    assert "set_viewport_draft" not in tick_code
    for data_range in (plot.figure.x_range, plot.figure.y_range):
        for property_name in ("start", "end"):
            range_callbacks = data_range.js_property_callbacks["change:{}".format(property_name)]
            assert any(callback is plot._tick_callback for callback in range_callbacks)
    plot.close()
    assert plot.figure.js_property_callbacks["change:inner_width"] == []
    assert plot.figure.js_property_callbacks["change:inner_height"] == []
    for data_range in (plot.figure.x_range, plot.figure.y_range):
        for property_name in ("start", "end"):
            assert data_range.js_property_callbacks["change:{}".format(property_name)] == []


@pytest.mark.parametrize("mode", ["Fill available width", "Fixed width"])
def test_new_render_extent_requests_browser_refit(simple_model, mode):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    plot = BokehSlicePlot(session)
    plot.show()
    try:
        plot.set_display_width(mode, 600)
        revision = plot.display_layout.data["revision"][0]
        session.pick_view_center()
        session.capture_view_center(24.0, 7.0)
        session.apply()
        plot.apply_result(session.render_result)
        layout = plot.display_layout.data
        assert layout["revision"][0] > revision
        assert tuple(layout[key][0] for key in ("x0", "x1", "y0", "y1")) == \
            session.render_result.extent
        assert layout["mode"] == ["fixed" if mode == "Fixed width" else "fill"]
        if mode == "Fill available width":
            assert plot.figure.frame_height is None
            revision = layout["revision"][0]
            plot.apply_result(session.render_result)
            assert plot.display_layout.data["revision"][0] == revision
    finally:
        plot.close()


def test_bokeh_plot_supports_a_user_selected_fixed_width(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    plot = BokehSlicePlot(session)
    pane = plot.show()
    aspect_ratio = plot.figure.aspect_ratio

    plot.set_display_width("Fixed width", 760)

    assert plot.figure.sizing_mode == "fixed"
    assert pane.sizing_mode == "fixed"
    assert plot.figure.width is pane.width is None
    assert plot.figure.height is pane.height is None
    assert plot.figure.frame_width == plot.figure.frame_height == 760
    assert plot.figure.aspect_ratio == aspect_ratio
    assert plot.display_layout.data["mode"] == ["fixed"]
    assert plot.display_layout.data["width"] == [760]
    assert plot.display_layout.data["height"] == [760]
    assert (plot.figure.x_range.start, plot.figure.x_range.end,
            plot.figure.y_range.start, plot.figure.y_range.end) == \
        session.render_result.extent

    plot.set_display_width("Fill available width", 760)

    assert plot.figure.sizing_mode == "scale_width"
    assert pane.sizing_mode == "scale_width"
    assert plot.figure.width is pane.width is None
    assert plot.figure.height is pane.height is None
    assert plot.figure.frame_width is plot.figure.frame_height is None


def test_reset_view_refits_after_resetting_application_state():
    from types import SimpleNamespace

    from aleathor.viewer.panel.view import PanelBokehView

    calls = []
    view = PanelBokehView.__new__(PanelBokehView)
    view.vm = SimpleNamespace(reset=lambda: calls.append("application"))

    view._reset_view()

    assert calls == ["application"]


def test_topbar_stop_is_enabled_only_while_an_action_is_running(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    topbar = component.__panel__()[0]
    rendering, stop = topbar.objects[-1].objects
    interrupt_calls = []
    session.viewer.model = SimpleNamespace(
        _ensure_sys=lambda: None,
        _sys=SimpleNamespace(
            request_interrupt=lambda: interrupt_calls.append("interrupt")))

    assert rendering.label == ""
    assert stop.name == "Stop"
    assert stop.disabled is True

    session.is_rendering = True

    assert rendering.label == "Rendering..."
    assert stop.disabled is False
    stop.clicks += 1
    assert interrupt_calls == ["interrupt"]
    assert session.status_text == "Cancelling current action…"

    session.is_rendering = False

    assert rendering.label == ""
    assert stop.disabled is True


def test_stop_interrupts_an_async_render_before_it_can_publish(
        simple_model, monkeypatch):
    from queue import Queue
    from threading import Event
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)
    session.apply(record_history=False)
    previous_config = session.committed_config
    previous_result = session.render_result
    callbacks = Queue()
    started = Event()
    interrupted = Event()
    session.set_diagnostic_dispatcher(callbacks.put)

    def slow_render():
        started.set()
        interrupted.wait(timeout=10.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(viewer, "render", slow_render)
    viewer.model = SimpleNamespace(
        geometry_revision=0, _ensure_sys=lambda: None,
        _sys=SimpleNamespace(request_interrupt=interrupted.set))

    session.label_by = "cell"
    session.apply()

    assert started.wait(timeout=2.0)
    assert session.is_rendering is True
    assert session._render_running is True

    session.cancel_current_action()
    callbacks.get(timeout=2.0)()

    assert interrupted.is_set()
    assert session.is_rendering is False
    assert session._render_running is False
    assert session.committed_config == previous_config
    assert session.render_result is previous_result
    assert session.status_text == "Render cancelled."


def test_async_render_memory_error_clears_busy_state_and_restores_view(
        simple_model, monkeypatch):
    from queue import Queue

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)
    session.apply(record_history=False)
    previous_config = session.committed_config
    previous_result = session.render_result
    callbacks = Queue()
    session.set_diagnostic_dispatcher(callbacks.put)

    def allocation_failure():
        raise MemoryError

    monkeypatch.setattr(viewer, "render", allocation_failure)
    session.color_by = "cell"
    session.apply()
    callbacks.get(timeout=2.0)()

    assert session.is_rendering is False
    assert session._render_running is False
    assert session.committed_config == previous_config
    assert session.render_result is previous_result
    assert session.status_text == "Render failed: MemoryError"


def test_navigation_coalesces_to_latest_view_while_rendering(
        simple_model, monkeypatch):
    from queue import Queue
    from threading import Event

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)
    session.apply(record_history=False)
    viewer.enable_performance_profiling()
    initial = session.committed_config
    callbacks = Queue()
    first_started = Event()
    release_first = Event()
    rendered_bounds = []
    original_render = viewer.render
    session.set_diagnostic_dispatcher(callbacks.put)

    def controlled_render():
        rendered_bounds.append(tuple(viewer.state.bounds))
        if len(rendered_bounds) == 1:
            first_started.set()
            assert release_first.wait(timeout=10.0)
        return original_render()

    monkeypatch.setattr(viewer, "render", controlled_render)
    first = (-8.0, 12.0, -10.0, 10.0)
    intermediate = (-5.0, 15.0, -8.0, 12.0)
    latest = (-4.0, 16.0, -7.0, 13.0)

    session.navigate(first)
    assert first_started.wait(timeout=2.0)
    session.navigate(intermediate)
    session.navigate(latest)

    assert session.bounds == latest
    assert session._pending_navigation[0].bounds == latest
    release_first.set()
    callbacks.get(timeout=2.0)()  # Discard first and launch latest.
    callbacks.get(timeout=2.0)()  # Publish latest.

    assert rendered_bounds == [first, latest]
    assert session.committed_config.bounds == latest
    assert session.render_result.extent == latest
    assert session._pending_navigation is None
    assert session.is_rendering is False
    assert session._render_running is False
    assert session.history == [initial, session.committed_config]
    profile = viewer.performance_profile()
    assert {"queue_wait", "worker_start_delay", "document_dispatch",
            "session_publish"} <= set(profile["summary"])
    assert "navigation" in profile["operations"]


def test_stop_discards_pending_navigation(simple_model, monkeypatch):
    from queue import Queue
    from threading import Event
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)
    session.apply(record_history=False)
    callbacks = Queue()
    started = Event()
    interrupted = Event()
    session.set_diagnostic_dispatcher(callbacks.put)

    def interrupted_render():
        started.set()
        assert interrupted.wait(timeout=10.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(viewer, "render", interrupted_render)
    viewer.model = SimpleNamespace(
        geometry_revision=0, _ensure_sys=lambda: None,
        _sys=SimpleNamespace(request_interrupt=interrupted.set))

    session.navigate((-8.0, 12.0, -10.0, 10.0))
    assert started.wait(timeout=2.0)
    session.navigate((-4.0, 16.0, -7.0, 13.0))
    session.cancel_current_action()
    callbacks.get(timeout=2.0)()

    assert session._pending_navigation is None
    assert session.is_rendering is False
    assert session._render_running is False
    assert session.status_text == "Render cancelled."


def test_stop_interrupts_surface_label_production(
        simple_model, monkeypatch):
    from queue import Queue
    from threading import Event
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel import session as session_module
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(32, 32))
    session = SliceSession(viewer)
    session.apply(record_history=False)
    previous_result = session.render_result
    callbacks = Queue()
    started = Event()
    interrupted = Event()
    session.set_diagnostic_dispatcher(callbacks.put)

    def slow_surface_labels(*_args, **_kwargs):
        started.set()
        interrupted.wait(timeout=10.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(session_module, "_grid_labels", slow_surface_labels)
    viewer.model = SimpleNamespace(
        geometry_revision=0, _ensure_sys=lambda: None,
        _sys=SimpleNamespace(request_interrupt=interrupted.set))

    session.show_surface_labels = True

    assert started.wait(timeout=2.0)
    assert session.is_rendering is True
    assert session.status_text == "Producing surface labels…"

    session.cancel_current_action()
    callbacks.get(timeout=2.0)()

    assert interrupted.is_set()
    assert session.is_rendering is False
    assert session.show_surface_labels is False
    assert session.committed_config.show_surface_labels is False
    assert session.render_result is previous_result
    assert session.status_text == "Surface labels cancelled."


def test_fullscreen_callback_switches_only_its_viewer_sizing_chain(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    layout = component.__panel__()
    view = component._bokeh_view
    fullscreen = layout[0].objects[-2]
    root_model = layout.get_root()
    callback = fullscreen._models[root_model.ref["id"]][0].js_event_callbacks["button_click"][0]
    controls = layout[0].objects[0]
    controls_callback = controls._models[root_model.ref["id"]][0].js_property_callbacks["change:active"][0]
    reset = layout[0].objects[4]
    reset_callback = reset._models[root_model.ref["id"]][0].js_event_callbacks["button_click"][0]

    assert view.root.sizing_mode == "stretch_width"
    assert view.main.sizing_mode == "stretch_width"
    assert view.stage.sizing_mode == "stretch_width"
    assert view.plot_pane.sizing_mode == "scale_width"
    assert "root_model" in callback.args
    assert "rail" in callback.args
    assert "display_layout" in callback.args
    assert "for (const model of doc" not in callback.code
    assert "window.dispatchEvent" not in callback.code
    assert "stretch_both" not in callback.code
    assert "main.align_items = alignment" in callback.code
    assert "rail.styles = fullscreenActive ? {'overflow': 'visible', 'max-height': 'none'} : {}" in callback.code
    assert "const normalSizing = fixed ? 'fixed' : 'scale_width'" in callback.code
    assert "main.styles = fullscreenActive ? {'flex': '0 0 auto', 'max-height': 'none'} : {}" in callback.code
    assert "display_layout.data.width[0]" in callback.code
    assert "display_layout.data.height[0]" in callback.code
    assert "figure.frame_width = normalWidth" in callback.code
    assert {
        "rail", "figure", "plot_pane", "stage", "main", "root_model",
        "display_layout",
    } <= set(controls_callback.args)
    assert "rail.visible = source.value" in controls_callback.code
    assert "stretch_both" not in controls_callback.code
    assert "main.align_items = 'stretch'" not in controls_callback.code
    assert "invalidate_layout" in controls_callback.code
    assert {"figure", "initial_bounds"} <= set(reset_callback.args)
    assert "have_updated_interactively = false" in reset_callback.code
    assert "Math.max(dataWidth / width" in reset_callback.code


def test_geometry_issue_controls_are_not_duplicated_beside_plot(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    component.__panel__()
    view = component._bokeh_view

    assert view.issue_navigator is None
    assert view.stage.objects[0] is view.plot_pane
    assert view.stage.objects[1].objects == [view.status]
    assert view.root.objects[2:5] == [
        view.selection_bar, view.issues_header, view.issues_workspace]


def test_plot_result_update_is_presentation_only_for_session_state(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    committed, history = session.committed_config, list(session.history)
    plot = BokehSlicePlot(session)
    plot.show()

    plot.apply_result(session.render_result)

    assert session.committed_config == committed
    assert session.history == history


def test_panel_grid_resolution_uses_explicit_sample_dimensions(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    view_model = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    view_model.grid_width, view_model.grid_height = 7, 9
    view_model.apply()

    assert view_model.render_result.stats.resolution == (7, 9)


def test_panel_grid_resolution_control_uses_square_sample_dimensions(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    view_model = SliceSession(SliceViewer(simple_model, pixel_size=(8, 6)))

    # A pre-existing non-square API configuration remains intact until the
    # display-only square-resolution control is edited.
    assert view_model.grid_resolution == 8
    assert view_model.draft_config().pixel_size == (8, 6)

    view_model.grid_resolution = 7
    view_model.apply()

    assert view_model.draft_config().pixel_size == (7, 7)
    assert view_model.render_result.stats.resolution == (7, 7)


def test_cell_boundaries_are_the_default_line_category(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)

    assert viewer.state.line_by == "cell"
    assert session.committed_config.line_by == "cell"
    assert session.line_by == "cell"
    assert viewer.build_render_request().line_by == "cell"


def test_panel_slice_viewer_is_a_notebook_composable_panel_component(simple_model):
    import panel as pn

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)

    assert isinstance(component, pn.viewable.Viewer)
    assert pn.panel(component) is not None
    assert component.__panel__() is component.__panel__()


def test_lost_particle_report_is_a_standalone_panel_component():
    import panel as pn

    from aleathor import lost_particle_report_view

    component = lost_particle_report_view(_lost_particle_viewer_report())

    assert isinstance(component, pn.viewable.Viewer)
    assert pn.panel(component) is not None
    assert component.__panel__().get_root() is not None
    assert component.selected_group_index == 0
    assert "High priority · Uncovered space after a boundary" in \
        component.detail.object
    assert component.technical.active == []
    assert list(component.finding.options.values()) == [0, 1]

    component.finding_filter.value = "Confirmed geometry defects"
    assert list(component.finding.options.values()) == [0]
    component.finding_filter.value = "All cases"
    component.finding.value = 1
    assert component.selected_group_index == 1
    assert "Review needed · Reported cell does not match the crossing" in \
        component.detail.object

    component.close()


def test_lost_particle_report_embeds_synchronized_2d_location(simple_model):
    from aleathor import lost_particle_report_view

    component = lost_particle_report_view(
        _lost_particle_viewer_report(), model=simple_model,
        location_extent=4.0, location_pixel_size=(8, 8))

    assert component.location_component is not None
    assert component.location_viewer.state.viewport.center == (5.0, 6.0, 7.0)
    assert component.location_viewer.plane.axis == "y"
    assert component.location_component._bokeh_view.compact is True
    component.__panel__().get_root()
    overlay = component.location_component._bokeh_view.plot.external_points.data
    assert overlay["x"] == [5.0]
    assert overlay["y"] == [7.0]
    assert overlay["marker"] == ["star"]
    assert "History 101" in overlay["label"][0]

    # Record 1 has only universe-local coordinates. Do not place it in world
    # space as though those coordinates belonged to the root universe.
    component.occurrence.value = 1
    assert component.location_component is None
    assert "world-space position is unavailable" in \
        component.location.objects[0].object

    component.close()


def test_panel_lifecycle_close_is_idempotent(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    plot = BokehSlicePlot(session)
    plot.close()
    plot.close()
    assert plot.session is None
    session.close()

    owned_session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    component = PanelSliceViewer(owned_session)
    component.close()
    component.close()
    assert owned_session._closed is True


def test_bokeh_plot_close_tolerates_callbacks_detached_by_panel(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    plot = BokehSlicePlot(session)
    plot.show()
    plot.diagnostics.selected.remove_on_change(
        "indices", plot._diagnostic_selection_callback)

    plot.close()

    assert plot._closed is True
    assert plot.session is None
    session.close()


def test_bokeh_plot_close_detaches_owned_event_callbacks():
    from types import SimpleNamespace

    from aleathor.viewer.panel.plot import BokehSlicePlot

    range_callback, tap_callback = object(), object()
    plot = BokehSlicePlot(SimpleNamespace())
    plot.figure = SimpleNamespace(event_callbacks={
        "rangesupdate": [range_callback], "tap": [tap_callback],
    })
    plot._event_callbacks = [("rangesupdate", range_callback), ("tap", tap_callback)]

    plot.close()

    assert plot.figure.event_callbacks == {"rangesupdate": [], "tap": []}
    assert plot._event_callbacks == []


def test_slice_viewer_show_reuses_the_live_component(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    first = viewer.show()
    first_session, first_context = first.session, first.context

    second = viewer.show()

    assert second is first
    assert first_session._closed is False
    assert first_context._closed is False
    assert viewer._component is first

    viewer.close()
    third = viewer.show()

    assert third is not first
    assert first_session._closed is True
    assert first_context._closed is True
    assert viewer._component is third


def test_panel_close_releases_control_widget_watchers(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    component.__panel__()
    view = component._bokeh_view

    # Text controls have two widget-to-session watchers and one reverse
    # watcher.  They must be owned by the same lifecycle as shell bindings.
    assert any(owner is session and watcher.parameter_names == ("view_name",)
               for owner, watcher in view._watchers)
    assert view._watchers

    component.close()

    assert view._watchers == []
    session.view_name = "after-close"


def test_panel_selectors_update_dynamic_controls_on_first_change(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    component.__panel__()
    accordion = component._bokeh_view.rail[0][0]

    plane, display = accordion[0], accordion[1]
    plane[0].value = "Rotate about axis"
    assert session.plane_mode == "Rotate about axis"
    assert plane[1][0][1].name == "Rotation axis"

    assert plane[2].object == "#### Viewport"
    viewport = plane[3]
    assert viewport[0][0].object == "View center"
    assert [item.name for item in viewport[0][1]] == ["U", "V"]
    viewport[0][1][0].value = 4.0
    assert session.center_x == 4.0
    assert viewport[1].name == "Center view here"
    assert [item.name for item in viewport[2]] == ["U width", "V height"]
    assert [item.width for item in viewport[2]] == [110, 110]

    assert display[1].name == "Width"
    assert display[1].value == "Fill available width"
    assert list(display[2]) == []
    display[1].value = "Fixed width"
    assert session.plot_size_mode == "Fixed width"
    assert display[2][0].name == "Plot width (px)"

    display[5].value = "Ray trace"
    assert session.render_method == "Ray trace"
    assert display[6][0].name == "Ray rows"


def test_panel_exposes_one_opinionated_geometry_diagnostic_workflow(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    component.__panel__()
    view = component._bokeh_view
    diagnostics = view.issues_workspace
    section_titles = view.rail[0][0]._names

    assert "Viewport" not in section_titles
    assert "Errors & Diagnostics" not in section_titles
    assert "aleathor-issues-workspace" in diagnostics.css_classes
    assert diagnostics[1].visible is False
    scope_status, scope, history, finding_options, support = diagnostics[1].objects
    assert scope[0].object == "#### Check scope"
    assert scope[1].name == "Check for"
    assert history.name == "Previous checks"
    assert finding_options._names == ["Filter and sort"]
    assert diagnostics[0][-1]._names == ["Evidence and actions"]
    assert diagnostics[0][-1].visible is False
    assert diagnostics[0][1].max_height == 240
    assert support._names == [
        "Quality and history", "Plot evidence", "Checkpoint and reproducibility",
        "Advanced diagnostic safety caps", "How geometry checking works"]
    assert diagnostics not in view.rail.objects
    assert view.root.objects.index(diagnostics) > view.root.objects.index(view.selection_bar)
    assert all(getattr(item, "name", None) != "Ray validation"
               for item in diagnostics)


def test_frontend_context_is_conservative_and_not_view_configuration():
    from aleathor.viewer.panel.context import FrontendContext

    context = FrontendContext()

    assert context.capabilities.runtime == "unknown"
    assert context.capabilities.fullscreen is False
    context.close()
    assert context._closed is True


def test_unknown_frontend_tries_fullscreen_until_browser_capabilities_arrive(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.context import FrontendContext
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session, context=FrontendContext())
    layout = component.__panel__()
    topbar = layout[0]

    fullscreen = topbar.objects[-2]
    assert fullscreen.name == "Fullscreen"
    assert fullscreen.visible is True


def test_notebook_runtime_keeps_fullscreen_visible_until_browser_probe_reports(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.context import FrontendContext
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    context = FrontendContext()
    context.capabilities = context.capabilities.__class__(runtime="notebook")
    component = PanelSliceViewer(session, context=context)
    fullscreen = component.__panel__()[0].objects[-2]

    assert fullscreen.visible is True
    context.report_capabilities(fullscreen=False)
    assert fullscreen.visible is False


def test_unavailable_fullscreen_leaves_the_existing_controls_toggle(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.context import FrontendCapabilities, FrontendContext
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(
        session, context=FrontendContext(FrontendCapabilities(runtime="embedded", fullscreen=False)))
    topbar = component.__panel__()[0]
    controls, fullscreen = topbar.objects[0], topbar.objects[-2]

    assert fullscreen.visible is False
    controls.value = False
    assert component._bokeh_view.rail.visible is False


def test_vscode_context_hides_fullscreen_action(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.context import FrontendCapabilities, FrontendContext
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(
        session, context=FrontendContext(FrontendCapabilities(host_hint="vscode")))
    topbar = component.__panel__()[0]

    assert topbar.objects[-2].name == "Fullscreen"
    assert topbar.objects[-2].visible is False


def test_fullscreen_capability_keeps_fullscreen_action_visible(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.context import FrontendCapabilities, FrontendContext
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(
        session, context=FrontendContext(FrontendCapabilities(fullscreen=True)))
    topbar = component.__panel__()[0]
    fullscreen = topbar.objects[-2]

    assert fullscreen.name == "Fullscreen"
    assert fullscreen.visible is True


def test_capability_reports_update_only_existing_fullscreen_action(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.context import FrontendContext
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    context = FrontendContext()
    component = PanelSliceViewer(session, context=context)
    layout = component.__panel__()
    view = component._bokeh_view
    fullscreen = layout[0].objects[-2]
    result, history, figure = session.render_result, tuple(session.history), view.plot.figure

    assert fullscreen.visible is True
    context.report_capabilities(runtime="notebook", fullscreen=False, resize_observer=True)

    assert fullscreen.visible is False
    assert session.render_result is result
    assert tuple(session.history) == history
    assert view.plot.figure is figure


def test_vscode_capability_report_hides_fullscreen_action(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.context import FrontendContext
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    context = FrontendContext()
    component = PanelSliceViewer(session, context=context)
    topbar = component.__panel__()[0]
    fullscreen = topbar.objects[-2]

    context.report_capabilities(host_hint="vscode", fullscreen=False)

    assert fullscreen.visible is False


def test_frontend_context_retains_unattached_updates_and_reports_safe_diagnostics():
    import json

    from aleathor.viewer.panel.context import FrontendContext

    context = FrontendContext()
    delivered = []

    assert context.deliver(lambda: delivered.append("too-early")) is False
    probe = context.attach(".aleathor-panel-root-test")
    assert probe.root_selector == ".aleathor-panel-root-test"
    probe.report = json.dumps({"fullscreen": True, "resize_observer": True,
                               "vscode_theme_variables": False, "host_messaging": False})
    assert context.capabilities.fullscreen is True
    assert context.deliver(lambda: delivered.append("attached")) is True
    context.report_capabilities(runtime="notebook", notebook_push=True, fullscreen=True)
    diagnostics = context.diagnostics()

    assert delivered == ["attached"]
    assert diagnostics["runtime_facts"]["runtime"] == "notebook"
    assert diagnostics["observed_capabilities"]["fullscreen"] is True
    assert diagnostics["delivery_path"] == "notebook_push"
    assert "VSCODE_PID" not in repr(diagnostics)


def test_browser_probe_contains_editable_keyboard_events_from_jupyter():
    from aleathor.viewer.panel.context import BrowserCapabilityProbe

    render = BrowserCapabilityProbe._scripts["after_layout"]
    remove = BrowserCapabilityProbe._scripts["remove"]

    assert 'id="probe"' in BrowserCapabilityProbe._template
    assert "getRootNode" in render
    assert "tree?.host" in render
    assert "if (!root) return" not in render
    assert "getComputedStyle(root || probe)" in render
    assert "ancestry.push(node)" in render
    assert render.index("node.matches?.('.jp-Cell')") < render.index("ancestry.push(node)")
    assert "state.shortcut_guard_nodes" in render
    assert "event.composedPath()" in render
    assert "input, textarea, select" in render
    assert "event.stopPropagation()" in render
    assert "event.preventDefault()" not in render
    assert "data-lm-suppress-shortcuts" in render
    assert "setAttribute('data-lm-suppress-shortcuts', 'true')" in render
    assert "guarded.addEventListener(name, state.keyboard_guard)" in render
    assert "guarded.removeEventListener(name, state.keyboard_guard)" in render
    assert "data-aleathor-shortcut-guards" in render
    assert "guarded.removeAttribute('data-lm-suppress-shortcuts')" in render
    assert "state.release_shortcut_guard?.()" in remove


def test_frontend_context_selects_live_notebook_widget_transport():
    from aleathor.viewer.panel.context import (
        FrontendCapabilities, FrontendContext)

    jupyter = FrontendContext(FrontendCapabilities(
        runtime="notebook", notebook_push=True))
    vscode = FrontendContext(FrontendCapabilities(
        runtime="notebook", host_hint="vscode", notebook_push=True))
    static = FrontendContext(FrontendCapabilities(
        runtime="notebook", notebook_push=False))
    server = FrontendContext(FrontendCapabilities(
        runtime="server", notebook_push=True))

    assert jupyter.panel_notebook_comms == "ipywidgets"
    assert vscode.panel_notebook_comms == "vscode"
    assert static.panel_notebook_comms is None
    assert server.panel_notebook_comms is None


def test_server_context_uses_document_delivery_without_needing_browser_attachment():
    from aleathor.viewer.panel.context import FrontendCapabilities, FrontendContext

    context = FrontendContext(FrontendCapabilities(runtime="server", document_available=True))
    delivered = []

    assert context.delivery_path == "server_document"
    assert context.deliver(lambda: delivered.append(True)) is True
    assert delivered == [True]


def test_frontend_context_close_ignores_late_reports_and_failed_delivery_is_safe():
    from aleathor.viewer.panel.context import FrontendContext

    context = FrontendContext()
    context.attach(".aleathor-panel-root-test")
    value = {"last_valid": 1}
    assert context.deliver(lambda: value.update(last_valid=2)) is True
    assert context.deliver(lambda: (_ for _ in ()).throw(RuntimeError("boom"))) is False
    assert value == {"last_valid": 2}
    assert context.diagnostics()["last_failure"] == "RuntimeError"

    context.close()
    context.report_capabilities(fullscreen=True)
    assert context.capabilities.fullscreen is False
    assert context.deliver(lambda: value.update(last_valid=3)) is False


def test_frontend_context_records_user_action_failures_without_changing_capabilities():
    from aleathor.viewer.panel.context import FrontendContext

    context = FrontendContext()
    before = context.capabilities
    context.report_action_failure("fullscreen_rejected")

    assert context.capabilities == before
    assert context.diagnostics()["last_failure"] == "fullscreen_rejected"


def test_panel_components_have_independent_shells_and_major_regions(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    first_session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    second_session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    first_session.apply(record_history=False)
    second_session.apply(record_history=False)
    first = PanelSliceViewer(first_session)
    second = PanelSliceViewer(second_session)
    first_layout, second_layout = first.__panel__(), second.__panel__()

    assert first_layout is not second_layout
    assert "aleathor-panel-root" in first_layout.css_classes
    assert first._bokeh_view._root_class != second._bokeh_view._root_class
    assert "aleathor-panel-rail" in first._bokeh_view.rail.css_classes
    first._bokeh_view.vm.view_name = "first-only"
    assert second._bokeh_view.vm.view_name != "first-only"


def test_selection_region_fits_content_and_caps_long_details(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession
    from aleathor.viewer.panel.view import (
        SELECTION_CONTENT_MAX_HEIGHT,
    )

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    layout = component.__panel__()
    view = component._bokeh_view
    selection = view.selection_bar
    selection_column, legend_column = selection.objects
    content = selection_column.objects[1]

    assert selection.height is None
    assert content.height is None
    assert content.max_height == SELECTION_CONTENT_MAX_HEIGHT
    assert "aleathor-panel-selection-content" in content.css_classes
    assert "aleathor-panel-selection-column" in selection_column.css_classes
    assert "aleathor-panel-color-legend" in legend_column.css_classes
    assert selection not in view.rail.objects
    assert selection not in view.stage.objects
    assert view.issues_workspace not in view.stage.objects
    assert layout.objects.index(view.issues_header) == layout.objects.index(selection) + 1
    assert layout.objects.index(view.issues_workspace) == layout.objects.index(selection) + 2
    assert layout.objects.index(view.main) == \
        layout.objects.index(selection) - 1


def test_visible_view_center_controls_follow_plane_and_navigation(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    component.__panel__()
    view = component._bokeh_view
    try:
        viewport = view.rail[0][0][0][3]
        first, second = viewport[0][1]
        for axis, labels in (("x", ["Y", "Z"]), ("y", ["X", "Z"]),
                             ("z", ["X", "Y"])):
            session.axis = axis
            setattr(session, "origin_" + axis, 7.0)
            assert [first.name, second.name] == labels
            first.value, second.value = 4.0, 5.0
            assert session.viewport.center == session.draft_plane().to_world(4.0, 5.0)
            assert session.draft_plane().value == 7.0

        session.plane_mode = "Rotate about axis"
        session.rotation_angle = 35.0
        session.origin_x, session.origin_y, session.origin_z = (10.0, 20.0, 30.0)
        plane = session.draft_plane()
        assert [first.name, second.name] == ["U", "V"]
        first.value, second.value = 12.0, -8.0
        assert session.viewport.center == pytest.approx(plane.to_world(12.0, -8.0))
        assert session.origin == (10.0, 20.0, 30.0)
        session.apply()
        session.set_viewport_draft((20.0, 40.0, 30.0, 50.0))
        assert (first.value, second.value) == pytest.approx((30.0, 40.0))
        session.pick_view_center()
        session.capture_view_center(2.0, 3.0)
        assert (first.value, second.value) == pytest.approx((2.0, 3.0))
        assert session.origin == plane.origin
    finally:
        view.close()


def test_display_resolution_render_does_not_change_view_or_history(simple_model, monkeypatch):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply()
    config = session.committed_config
    history = list(session.history)
    session.center_x = 123.0  # Do not apply pending user edits on resize.
    session.render_display((24, 24))
    assert session.render_result.stats.resolution == (24, 24)
    assert session.render_result.extent == config.bounds
    assert session.committed_config == config
    assert session.history == history
    assert session.center_x == 123.0
    assert session.grid_width == session.grid_height == 8
    previous = session.render_result

    def fail(*args, **kwargs):
        raise MemoryError("display allocation")

    monkeypatch.setattr(session.viewer.render_service, "render", fail)
    session.render_display((24, 24))  # Identical size is a no-op.
    assert session.render_result is previous
    session.render_display((32, 32))
    assert session.render_result is previous
    assert not session.is_rendering
    assert "display allocation" in session.status_text


def test_display_resize_coalesces_while_worker_is_busy(simple_model):
    from queue import Queue
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply()
    previous = session.render_result
    history = list(session.history)
    completed = Queue()
    session._diagnostic_dispatcher = completed.put
    session.render_display((16, 16))
    session.render_display((20, 20))
    session.render_display((24, 24))
    assert session.render_result is previous
    completed.get(timeout=10)()
    completed.get(timeout=10)()
    assert session.render_result.stats.resolution == (24, 24)
    assert not session.is_rendering
    assert session.history == history


def test_navigation_supersedes_a_running_display_resolution_render(
        simple_model, monkeypatch):
    from queue import Queue
    from threading import Event

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)
    session.apply(record_history=False)
    callbacks = Queue()
    display_started = Event()
    release_display = Event()
    original_display_render = viewer.render_service.render
    session.set_diagnostic_dispatcher(callbacks.put)

    def held_display_render(request):
        display_started.set()
        assert release_display.wait(timeout=10.0)
        return original_display_render(request)

    monkeypatch.setattr(
        viewer.render_service, "render", held_display_render)
    latest = (-4.0, 16.0, -7.0, 13.0)
    session.render_display((24, 24))
    assert display_started.wait(timeout=2.0)
    session.navigate(latest, browser_token="plot:7")

    assert session._pending_navigation[0].bounds == latest
    release_display.set()
    callbacks.get(timeout=2.0)()  # Discard display result and launch navigation.
    callbacks.get(timeout=2.0)()  # Publish navigation.
    callbacks.get(timeout=2.0)()  # Publish its remembered display resolution.

    assert session.committed_config.bounds == latest
    assert session.render_result.extent == latest
    assert session.render_result.stats.resolution == (24, 24)
    assert session._result_navigation_token == "plot:7"
    assert session._pending_navigation is None
    assert not session.is_rendering


def test_ray_display_resize_uses_effective_sampling_resolution(simple_model):
    from queue import Empty, Queue

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(
        simple_model, pixel_size=(8, 8), render_method="ray", ray_rows=3))
    session.apply()
    assert session.render_result.stats.resolution == (8, 3)

    completed = Queue()
    session._diagnostic_dispatcher = completed.put

    # Browser height is not a ray sampling dimension; changing only it is a
    # no-op while the remembered display size still follows the browser.
    session.render_display((8, 20))
    assert not session.is_rendering
    with pytest.raises(Empty):
        completed.get_nowait()

    # A width change needs one render. Completion must recognize the 16x3
    # effective result instead of recursively requesting another 16x20 render.
    session.render_display((16, 20))
    completed.get(timeout=10)()
    assert session.render_result.stats.resolution == (16, 3)
    assert not session.is_rendering
    with pytest.raises(Empty):
        completed.get_nowait()


def test_export_axis_labels_match_the_slice_plane():
    from aleathor.viewer import SlicePlane
    from aleathor.viewer.panel.presentation import axis_labels

    assert axis_labels(SlicePlane.from_axis("z", 0.0)) == ("X", "Y")
    assert axis_labels(SlicePlane.from_arbitrary(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))) == ("U offset", "V offset")


@pytest.mark.parametrize("axis,index", [("x", 0), ("y", 1), ("z", 2)])
def test_slice_position_is_independent_of_framing(simple_model, axis, index):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, axis=axis, pixel_size=(8, 8)))
    setattr(session, "origin_" + axis, 3.0)
    session.center_x, session.center_y, session.center_z = (7.0, 8.0, 9.0)
    config = session.draft_config()
    assert config.plane.value == 3.0
    assert config.viewport.center[index] == 3.0
    assert session.bounds == config.bounds
    session.apply()
    session.step_slice(1)
    assert session.viewer.plane.value == 4.0
    assert session.viewport.center[index] == 4.0
    session.go_history(-1)
    assert session.draft_plane().value == 3.0


def test_rotated_plane_framing_preserves_pivot_and_world_picking(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.plane_mode = "Rotate about axis"
    session.origin_x, session.origin_y, session.origin_z = (1.0, 2.0, 3.0)
    session.rotation_angle = 35.0
    session.apply()
    plane = session.viewer.plane
    session.set_viewport_draft((10.0, 30.0, 20.0, 40.0))
    session.apply(plane=False)
    assert session.viewer.plane == plane
    assert session.origin == (1.0, 2.0, 3.0)
    assert session.viewport.center == pytest.approx(plane.to_world(20.0, 30.0))
    session.pick_view_center()
    session.capture_view_center(12.0, 24.0)
    assert session.viewport.center == pytest.approx(plane.to_world(12.0, 24.0))
    assert session.origin == plane.origin


def test_bokeh_offset_axes_follow_ranges_and_restore_world_labels(simple_model):
    from bokeh.models import BasicTickFormatter, CustomJSTickFormatter
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.plane_mode = "Rotate about axis"
    session.apply()
    plot = BokehSlicePlot(session)
    plot.show()
    try:
        for axes, plot_range, label in (
                (plot.figure.xaxis, plot.figure.x_range, "U offset"),
                (plot.figure.yaxis, plot.figure.y_range, "V offset")):
            assert axes[0].axis_label == label
            assert isinstance(axes[0].formatter, CustomJSTickFormatter)
            assert axes[0].formatter.args["plot_range"] is plot_range
        session.plane_mode = "Coordinate plane"
        session.apply()
        plot.apply_result(session.render_result)
        assert plot.figure.xaxis[0].axis_label == "X"
        assert isinstance(plot.figure.xaxis[0].formatter, BasicTickFormatter)
    finally:
        plot.close()


def test_png_export_offsets_are_relative_to_view_center(simple_model, tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.export import export_png
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.plane_mode = "Rotate about axis"
    session.apply()
    session.set_viewport_draft((10.0, 30.0, 20.0, 40.0))
    config = session.draft_config()
    checked = []

    def check_figure(figure, *args, **kwargs):
        axes = figure.axes[0]
        assert axes.get_xlabel() == "U offset"
        assert axes.get_ylabel() == "V offset"
        assert axes.get_xlim() == (-10.0, 10.0)
        assert axes.get_ylim() == (-10.0, 10.0)
        assert tuple(axes.images[0].get_extent()) == (-10.0, 10.0, -10.0, 10.0)
        assert 0.0 in axes.get_xticks()
        checked.append(True)

    monkeypatch.setattr(Figure, "savefig", check_figure)
    export_png(session.viewer.render_service, config, filename=str(tmp_path / "slice.png"),
               resolution=(8, 8), write_metadata=False)
    assert checked


def test_panel_basis_text_uses_origin_and_unit_vector_endpoints():
    from aleathor.viewer.panel.geometry import axis_rotation_plane
    from aleathor.viewer.panel.presentation import basis_text

    text = basis_text(axis_rotation_plane((2.0, 3.0, 4.0), "z", 0.0))

    assert "Origin = `(2, 3, 4)`" in text
    assert "U: `(2, 3, 4)` → `(3, 3, 4)`" in text
    assert "V: `(2, 3, 4)` → `(2, 3, 5)`" in text
    assert "N: `(2, 3, 4)` → `(2, 2, 4)`" in text


def test_panel_filter_draft_is_applied_only_with_apply_changes(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    view_model = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    view_model.apply()
    before = view_model.render_result

    view_model.filter_mode = "Material"
    view_model.filter_ids = "1"

    assert view_model.render_result is before
    assert view_model._applied_filter.ids == ()

    view_model.apply()

    assert view_model._applied_filter.category == "Material"
    assert view_model._applied_filter.ids == (1,)


def test_cancelled_render_preserves_the_last_completed_view(simple_model, monkeypatch):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)
    session.apply(record_history=False)
    previous_config = session.committed_config
    previous_result = session.render_result

    def interrupted_render():
        raise KeyboardInterrupt

    monkeypatch.setattr(viewer, "render", interrupted_render)
    session.label_by = "cell"
    session.apply()

    assert session.committed_config == previous_config
    assert session.render_result is previous_result
    assert session.status_text == "Render cancelled."
    assert session.is_rendering is False


def test_panel_apply_snapshot_commits_current_cell_and_none_label_modes(simple_model):
    import json

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.controls import _apply_control_snapshot
    from aleathor.viewer.panel.session import SliceSession

    view_model = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    view_model.apply(record_history=False)
    initial_result = view_model.render_result
    view_model.label_min_pixels = 1
    view_model.label_by = "cell"

    assert view_model.committed_config.label_by == "none"
    assert view_model.render_result is initial_result

    _apply_control_snapshot(view_model, json.dumps({"label_by": "cell"}))

    assert view_model.committed_config.label_by == "cell"
    assert view_model.render_result.labels

    _apply_control_snapshot(view_model, json.dumps({"label_by": "none"}))

    assert view_model.committed_config.label_by == "none"
    assert view_model.render_result.labels == []


def test_slice_session_owns_draft_and_committed_configurations(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)
    initial = session.committed_config
    session.color_by = "cell"

    assert session.draft_config().color_by == "cell"
    assert session.committed_config == initial
    assert viewer.state.color_by == initial.color_by

    session.apply()

    assert session.committed_config.color_by == "cell"
    assert viewer.state.color_by == "cell"


def test_slice_session_apply_failure_restores_committed_view_and_result(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)
    session.apply(record_history=False)
    committed, result = session.committed_config, session.render_result
    session.color_by = "cell"
    viewer.render = lambda: (_ for _ in ()).throw(RuntimeError("render exploded"))

    session.apply()

    assert session.draft_config().color_by == "cell"
    assert session.committed_config == committed
    assert session.render_result is result
    assert viewer.state.color_by == committed.color_by
    assert session.status_text == "Render failed: render exploded"


def test_slice_session_load_draft_does_not_commit_or_mutate_viewer(simple_model):
    from dataclasses import replace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.config import ViewConfig
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    session = SliceSession(viewer)
    committed = session.committed_config
    draft = replace(committed, color_by="cell", bounds=(-2.0, 3.0, -4.0, 5.0))

    session.load_draft(draft)

    assert session.draft_config() == draft
    assert session.committed_config == committed
    assert viewer.state.color_by == committed.color_by
    assert ViewConfig.from_viewer(viewer).bounds == committed.bounds


def test_panel_history_and_named_views_restore_committed_filter(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    view_model = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    view_model.filter_mode, view_model.filter_action, view_model.filter_ids = "Material", "Exclude", "1, 2"
    view_model.apply()
    view_model.view_name = "filtered"
    view_model.save_named_view()
    view_model.filter_ids = ""
    view_model.apply()

    view_model.restore_named_view()

    assert view_model._applied_filter.ids == (1, 2)
    assert view_model.filter_ids == "1, 2"
    assert view_model.saved_views["filtered"].filter.ids == (1, 2)


def test_session_history_restores_the_complete_committed_configuration(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    session.color_by = "cell"
    session.line_by = "fill"
    session.filter_mode, session.filter_action, session.filter_ids = "Material", "Exclude", "1"
    session.set_viewport_draft((-3.0, 4.0, -2.0, 5.0))
    session.apply()
    expected = session.committed_config
    session.color_by, session.line_by, session.filter_ids = "material", "cell", ""
    session.apply()

    session.go_history(-1)

    assert session.committed_config == expected
    assert session.draft_config() == expected


def test_selection_set_add_save_and_clear():
    from aleathor.viewer import SelectedPoint, SelectionSet

    selections = SelectionSet()
    selections.add(SelectedPoint(
        point=(1.0, 2.0, 3.0), uv=(1.0, 2.0), cell_id=10,
        material=1, density=0.5, info={}))

    records = selections.to_records()
    saved = selections.save("chosen")
    selections.clear()

    assert selections.points.shape == (0, 3)
    assert saved == selections.groups["chosen"]
    assert len(selections.groups["chosen"]) == 1
    assert set(records[0]) == {"x", "y", "z", "cell", "material", "density"}


def test_density_colors_are_continuous_and_exclude_void_pixels():
    import numpy as np

    from aleathor.colors import ColorMapper

    grid = {
        "nu": 3, "nv": 1,
        "cell_ids": np.array([-1, 1, 2], dtype=np.intc),
        "densities": np.array([0.0, 1.0, 2.0]),
        "universe_ids": np.array([-1, 0, 0], dtype=np.intc),
        "fill_universe_ids": np.zeros(3, dtype=np.intc),
        "importances": np.ones(3),
    }
    image, legend = ColorMapper().map_grid(None, grid, color_by="density")

    assert tuple(image[0, 0]) == (0, 0, 0, 0)
    assert not np.array_equal(image[0, 1], image[0, 2])
    assert [entry.value for entry in legend] == [1.0, 2.0]


def test_color_legend_view_pages_categorical_ids_and_uses_shared_continuous_gradient():
    from types import SimpleNamespace

    from aleathor.colors import CONTINUOUS_COLOR_STOPS, LegendEntry
    from aleathor.viewer.panel.presentation import color_legend_view

    categorical = SimpleNamespace(
        color_by="cell",
        legend=[LegendEntry(value=value, label=str(value), color=(1, 2, 3, 255)) for value in range(52)],
    )
    second_page = color_legend_view(categorical, page=1, page_size=50)
    assert second_page["kind"] == "categorical"
    assert second_page["total"] == 52
    assert "C50" in second_page["html"]
    assert "C49" not in second_page["html"]

    match = color_legend_view(categorical, search="51")
    assert match["total"] == 1
    assert "C51" in match["html"]

    continuous = SimpleNamespace(
        color_by="density",
        legend=[LegendEntry(value=1.0, label="1", color=(0, 0, 0, 255)),
                LegendEntry(value=2.0, label="2", color=(0, 0, 0, 255))],
    )
    colorbar = color_legend_view(continuous)
    assert colorbar["kind"] == "continuous"
    assert "rgb({},{},{})".format(*CONTINUOUS_COLOR_STOPS[0]) in colorbar["html"]
    assert "rgb({},{},{})".format(*CONTINUOUS_COLOR_STOPS[-1]) in colorbar["html"]
    assert "aleathor-panel-colorbar-ticks" in colorbar["html"]
    assert all(value in colorbar["html"] for value in ("1.25", "1.5", "1.75"))

    constant = SimpleNamespace(
        color_by="importance:neutron",
        legend=[LegendEntry(value=0.5, label="0.5", color=(33, 145, 140, 255))],
    )
    constant_colorbar = color_legend_view(constant)
    assert constant_colorbar["title"] == "IMP_N"
    assert "aleathor-panel-colorbar-constant" in constant_colorbar["html"]
    assert "Constant across visible cells" in constant_colorbar["html"]


def test_panel_filter_restricts_categorical_legend_to_displayed_values():
    import numpy as np

    from aleathor.colors import LegendEntry
    from aleathor.viewer.config import FilterConfig
    from aleathor.viewer.panel.filtering import apply_filter
    from aleathor.viewer.render import RenderResult, RenderStats

    result = RenderResult(
        request_id=1, image_rgba=np.full((1, 3, 4), 255, dtype=np.uint8),
        extent=(0.0, 3.0, 0.0, 1.0),
        legend=[LegendEntry(value=value, label=str(value), color=(value, 0, 0, 255)) for value in (1, 2, 3)],
        stats=RenderStats(elapsed_s=0.0, resolution=(3, 1), cells_sampled=3), color_by="material",
    )
    grid = {"material_ids": np.array([1, 2, 3], dtype=np.intc)}
    filtered = apply_filter(result, FilterConfig("Material", "Include", (2,)), grid)

    assert [entry.value for entry in filtered.legend] == [2]
    assert filtered.image_rgba[0, 0, 3] == 0
    assert filtered.image_rgba[0, 1, 3] == 255


def test_viewer_collect_mode_and_marker_clear(simple_model):
    from aleathor.viewer import SliceViewer

    class Component:
        def __init__(self):
            self.cleared = False

        def clear_selection_markers(self):
            self.cleared = True

    viewer = SliceViewer(simple_model)
    component = Component()
    viewer._component = component
    viewer.collect(True)
    viewer.inspect(0.0, 0.0)
    viewer.inspect(0.5, 0.5)
    viewer.collect(False)
    viewer.inspect(0.25, 0.25)

    assert len(viewer.selections) == 2
    viewer.clear_selection()
    assert len(viewer.selections) == 0
    assert component.cleared


def test_compact_findings_preserve_view_until_show_on_plot():
    import aleathor as ath
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model('compact inspector')
    model.add_cell(region=-ath.XPlane(0), cell_id=10, material=0)
    model.add_cell(region=-ath.Sphere(0, 0, 0, radius=0.6), cell_id=20, material=0)
    session = SliceSession(SliceViewer(model, bounds=(-1, 1, -1, 1), pixel_size=(8, 8)))
    session.apply(record_history=False)
    session.start_geometry_investigation()
    while session.verified_slice_running:
        session._run_verified_slice_page()
    component = PanelSliceViewer(session)
    try:
        component.__panel__()
        view = component._bokeh_view
        inspector, settings = view.issues_workspace.objects
        results = inspector[1]
        assert len(results) == 2
        assert [row[1].name for row in results] == ['Show on plot', 'Show on plot']
        assert not settings.visible
        assert not view.legend_controls.visible
        before = session.diagnostic_focus_revision
        bounds = session.committed_config.bounds
        results[1][0].clicks += 1
        assert session.diagnostic_selected_native_kind
        assert session.diagnostic_focus_revision == before
        assert session.committed_config.bounds == bounds
        assert inspector[-2].visible
        assert 'Overlap' in inspector[-2][0].object
        assert view.plot.verified_slice_lines.selected.indices
        results[1][1].clicks += 1
        assert session.diagnostic_focus_revision == before + 1
        # Clicking a boundary selects its group without reframing, too.
        gap = next(i for i, kind in enumerate(view.plot.verified_slice_lines.data['kind'])
                   if kind == 'gap')
        before = session.diagnostic_focus_revision
        view.plot._verified_line_selected('indices', [], [gap])
        assert session.diagnostic_focus_revision == before
        assert 'Gap' in session.diagnostic_detail_text
    finally:
        component.close()
