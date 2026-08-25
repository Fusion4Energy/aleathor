# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the shared viewer core and Panel/Bokeh interactive viewer."""


def test_slice_plane_axis_mapping():
    from aleathor.viewer import SlicePlane

    assert SlicePlane.from_axis("z", 3.0).to_world(1.0, 2.0) == (1.0, 2.0, 3.0)
    assert SlicePlane.from_axis("y", 3.0).to_world(1.0, 2.0) == (1.0, 3.0, 2.0)
    assert SlicePlane.from_axis("x", 3.0).to_world(1.0, 2.0) == (3.0, 1.0, 2.0)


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


def test_panel_styles_follow_vscode_and_system_color_themes():
    from importlib import resources

    css = resources.files(
        "aleathor.viewer.panel").joinpath("styles.css").read_text()

    assert "--vscode-notebook-editorBackground" in css
    assert "--vscode-editor-foreground" in css
    assert "--vscode-panel-border" in css
    assert "@media (prefers-color-scheme: dark)" in css
    assert "overflow-y: auto" in css
    assert "min-height: max-content" in css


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

    assert _grid_contour_segments(grid, "cell") == [
        ((1.0, 0.0), (1.0, 2.0))]
    assert _grid_contour_segments(grid, "material") == []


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


def test_render_resolution_is_capped(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    result = SliceRenderService(simple_model).render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0), bounds=bounds_xy,
        pixel_size=(100, 100), max_pixels=2500))

    assert result.stats.resolution == (50, 50)
    assert result.image_rgba.shape == (50, 50, 4)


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
    from aleathor.viewer.colors import ColorMapper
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


def test_view_config_round_trip_captures_every_render_field(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.config import FilterConfig, ViewConfig

    viewer = SliceViewer(
        simple_model, axis="y", value=2.5, bounds=(-4, 8, -3, 5), pixel_size=(17, 11),
        max_pixels=1234, color_by="density", line_by="fill", universe_depth=3,
        render_method="ray", ray_rows=9, ray_max_segments=7,
        ray_validation="fast_bidirectional", error_mode="fast", label_by="material",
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
    assert request.error_mode == restored.error_mode
    assert request.max_pixels == restored.max_pixels
    assert request.show_contours == restored.show_contours
    assert request.label_by == restored.label_by
    assert request.label_min_pixels == restored.label_min_pixels
    assert request.show_surface_labels == restored.show_surface_labels
    assert request.surface_label_method == restored.surface_label_method == "boundary"
    assert request.label_font_size == restored.label_font_size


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

    assert load_view_config(path, defaults=config) == config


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

    assert data["markers"]["x"] == [2.5, 3.5]
    assert data["markers"]["y"] == [1.5, 3.5]
    assert data["markers"]["color"] == ["#ff3d3d", "#ffd54f"]
    assert data["provisional"] == {
        "left": [0.0], "right": [2.0], "bottom": [0.0], "top": [2.0],
        "scope": ["viewport"],
    }
    assert data["markers"]["component_index"] == [0, 1]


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
        "universe_id": 167, "current_cell_id": 139259,
        "after_cell_id": 140583, "source_surface_id": 140476,
        "primary_surface_id": 140476, "connecting_surface_id": -1,
        "uv": (-209.215343151, 742.422296618),
        "world_point": (-209.215343151, 742.422296618, -319.937974152),
        "source_occurrence_key": 0x123, "source_universe_occurrence_key": 0x45,
        "owner_cell_ids": [140583], "candidate_cell_ids": [139259, 140583],
    }
    repeated = dict(finding, uv=(-209.216, 742.423), point_index=2)
    data = critical_finding_data({"critical_findings": [finding, repeated]})

    assert data["x"] == [-209.215343151, -209.216]
    assert data["y"] == [742.422296618, 742.423]
    assert data["finding_index"] == [0, 1]
    assert data["color"] == ["#29b6f6", "#29b6f6"]
    assert data["support_count"] == [2, 2]
    assert "U167 · C139259 → C140583 · S140476" in data["label"][0]
    assert "2 exact witnesses" in data["label"][0]

    text = critical_finding_text(finding)
    assert "non adjacent transition" in text
    assert "Universe:** U167" in text
    assert "Transition:** C139259 → C140583" in text
    assert "S140476 / S140476" in text
    assert "adjacency_plus_coverage" in text
    assert "Occurrence:** O123 / UO45" in text


def test_session_selects_a_critical_finding_without_inventing_component_area(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(16, 16)))
    finding = {
        "category": "overlap", "subtype": "overlap",
        "evidence_level": "sampled_point", "complete": True,
        "universe_id": 0, "current_cell_id": 1, "after_cell_id": -1,
        "source_surface_id": 7, "primary_surface_id": 7,
        "uv": (0.0, 0.0), "world_point": (0.0, 0.0, 0.0),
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
    assert "overlap · overlap" in session.diagnostic_detail_text
    assert "Repeated exact-identity witnesses:** 2" in session.diagnostic_detail_text
    assert "Critical tile sources:** transition component 3" in session.diagnostic_detail_text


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
    session.select_critical_finding(0)

    session.rerun_selected_critical_finding()

    confirmation = session.diagnostic_critical_confirmation
    assert confirmation["kind"] == "non_adjacent_transition"
    assert confirmation["after_cell_id"] == 92
    assert confirmation["complete"] is True
    assert "Focused recheck:" in session.diagnostic_detail_text
    assert "Matches retained classification:** yes" in session.diagnostic_detail_text
    assert "Focused transition check: non_adjacent_transition" in session.status_text


def test_bounded_viewer_diagnostics_require_an_explicit_gap_domain():
    import aleathor as ath

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model("gap domain")
    sphere = ath.Sphere(0, 0, 0, radius=5.0)
    model.add_cell(region=-sphere, material=1, density=1.0)
    session = SliceSession(SliceViewer(model, pixel_size=(32, 32)))
    session.apply(record_history=False)

    session.run_bounded_diagnostics()
    initial_gaps = [item for item in session.diagnostic_report["components"]
                    if item["category"] == "gap"]
    assert initial_gaps
    assert all(item["evidence_level"] == "inconclusive" for item in initial_gaps)

    session.diagnostic_required_domain = "Displayed viewport is required"
    session.run_bounded_diagnostics()
    declared_gaps = [item for item in session.diagnostic_report["components"]
                      if item["category"] == "gap"]
    assert any(item["evidence_level"].startswith("confirmed") for item in declared_gaps)

    session.diagnostic_required_domain = "Custom U/V domain is required"
    session.diagnostic_domain_u_min, session.diagnostic_domain_u_max = (-9.0, 9.0)
    session.diagnostic_domain_v_min, session.diagnostic_domain_v_max = (-8.0, 8.0)
    assert session._diagnostic_required_domain(session.committed_config) == (-9.0, 9.0, -8.0, 8.0)


def test_bounded_viewer_diagnostics_cap_the_fast_grid(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(1000, 1000)))
    assert session._diagnostic_resolution((1000, 1000)) == (256, 256)
    session.diagnostic_max_pixels = 100
    resolution = session._diagnostic_resolution((1000, 500))
    assert resolution[0] * resolution[1] <= 100
    assert resolution[0] / resolution[1] == 2.0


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

    session.label_by = "cell"
    session.apply(record_history=False)
    plot.apply_result(session.render_result)

    assert plot.labels.data["text"]
    assert all(text.startswith("C") for text in plot.labels.data["text"])
    assert plot.label_renderer.visible is True


def test_bokeh_plot_range_and_tap_events_call_session_once():
    from types import SimpleNamespace

    from aleathor.viewer.panel.plot import BokehSlicePlot

    calls = []
    session = SimpleNamespace(
        viewer=SimpleNamespace(selections=[]),
        set_viewport_draft=lambda bounds, **kwargs: calls.append(("viewport", bounds, kwargs)),
        apply=lambda **kwargs: calls.append(("apply", kwargs)),
        inspect=lambda u, v: calls.append(("inspect", u, v)),
    )
    plot = BokehSlicePlot(session)
    plot.selection = SimpleNamespace(data=None)

    plot._ranges_changed(SimpleNamespace(x0=1.0, x1=2.0, y0=3.0, y1=4.0))
    plot._tap(SimpleNamespace(x=5.0, y=6.0))

    assert calls == [
        ("viewport", (1.0, 2.0, 3.0, 4.0), {}),
        ("apply", {"plane": False}),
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


def test_reset_view_refits_after_resetting_application_state():
    from types import SimpleNamespace

    from aleathor.viewer.panel.view import PanelBokehView

    calls = []
    view = PanelBokehView.__new__(PanelBokehView)
    view.vm = SimpleNamespace(reset=lambda: calls.append("application"))

    view._reset_view()

    assert calls == ["application"]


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
    assert "for (const model of doc" not in callback.code
    assert "window.dispatchEvent" not in callback.code
    assert "stretch_both" in callback.code
    assert "main.align_items = alignment" in callback.code
    assert "rail.styles = fullscreenActive ? {'overflow': 'visible'} : {}" in callback.code
    assert {
        "rail", "figure", "plot_pane", "stage", "main", "root_model",
    } <= set(controls_callback.args)
    assert "rail.visible = source.value" in controls_callback.code
    assert "rail.styles = {'overflow': 'visible'}" in controls_callback.code
    assert "main.align_items = 'stretch'" in controls_callback.code
    assert "invalidate_layout" in controls_callback.code
    assert {"figure", "initial_bounds"} <= set(reset_callback.args)
    assert "have_updated_interactively = false" in reset_callback.code
    assert "Math.max(dataWidth / width" in reset_callback.code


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


def test_slice_viewer_show_replaces_and_closes_previous_component(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    first = viewer.show()
    first_session, first_context = first.session, first.context

    second = viewer.show()

    assert first is not second
    assert first_session._closed is True
    assert first_context._closed is True
    assert viewer._component is second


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

    plane, viewport, display = accordion[0], accordion[1], accordion[2]
    plane[0].value = "Rotate about axis"
    assert session.plane_mode == "Rotate about axis"
    assert plane[1][0][1].name == "Rotation axis"

    viewport[0].value = "Extents around center"
    assert session.viewport_mode == "Extents around center"
    assert [item.name for item in viewport[1]][1:] == ["U span", "V span"]

    display[0].value = "Ray trace"
    assert session.render_method == "Ray trace"
    assert display[1][0].name == "Ray rows"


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


def test_selection_region_has_stable_height_and_internal_scrolling(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession
    from aleathor.viewer.panel.view import (
        SELECTION_BAR_HEIGHT,
        SELECTION_CONTENT_HEIGHT,
    )

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    layout = component.__panel__()
    view = component._bokeh_view
    selection = view.selection_bar
    selection_column, legend_column = selection.objects
    content = selection_column.objects[1]

    assert selection.height == SELECTION_BAR_HEIGHT
    assert content.height == SELECTION_CONTENT_HEIGHT
    assert "aleathor-panel-selection-content" in content.css_classes
    assert "aleathor-panel-selection-column" in selection_column.css_classes
    assert "aleathor-panel-color-legend" in legend_column.css_classes
    assert selection not in view.rail.objects
    assert selection not in view.stage.objects
    assert layout.objects[-1] is selection


def test_export_axis_labels_match_the_slice_plane():
    from aleathor.viewer import SlicePlane
    from aleathor.viewer.panel.presentation import axis_labels

    assert axis_labels(SlicePlane.from_axis("z", 0.0)) == ("X", "Y")
    assert axis_labels(SlicePlane.from_arbitrary(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))) == ("U", "V")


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

    from aleathor.viewer.colors import ColorMapper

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

    from aleathor.viewer.colors import CONTINUOUS_COLOR_STOPS, LegendEntry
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


def test_panel_filter_restricts_categorical_legend_to_displayed_values():
    import numpy as np

    from aleathor.viewer.colors import LegendEntry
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
