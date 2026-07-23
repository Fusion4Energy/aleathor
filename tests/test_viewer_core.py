# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the shared viewer core and the supported Panel backend."""


def test_slice_plane_axis_mapping():
    from aleathor.viewer import SlicePlane

    assert SlicePlane.from_axis("z", 3.0).to_world(1.0, 2.0) == (1.0, 2.0, 3.0)
    assert SlicePlane.from_axis("y", 3.0).to_world(1.0, 2.0) == (1.0, 3.0, 2.0)
    assert SlicePlane.from_axis("x", 3.0).to_world(1.0, 2.0) == (3.0, 1.0, 2.0)


def test_panel_geometry_helpers_and_selector():
    import pytest

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend
    from aleathor.viewer.backends.panel_bokeh.model import (
        constrain_aspect, frame_size, vertical_angle_plane)

    plane = vertical_angle_plane((0.0, 0.0, 0.0), "z", 0.0)
    assert plane.to_world(1.0, 0.0) == (1.0, 0.0, 0.0)
    assert plane.to_world(0.0, 1.0) == (0.0, 0.0, 1.0)
    assert frame_size((0.0, 20.0, 0.0, 10.0), (800, 800)) == (800, 400)
    assert constrain_aspect((0.0, 4.0, 0.0, 1.0), 2.0) == (0.0, 4.0, -0.5, 1.5)
    assert isinstance(SliceViewer(None)._make_backend(), PanelBokehBackend)
    assert isinstance(SliceViewer(None, backend="panel")._make_backend(), PanelBokehBackend)
    with pytest.raises(ValueError, match="backend must be 'panel'"):
        SliceViewer(None, backend="canvas")._make_backend()


def test_panel_styles_follow_vscode_and_system_color_themes():
    from importlib import resources

    css = resources.files(
        "aleathor.viewer.backends.panel_bokeh").joinpath("styles.css").read_text()

    assert "--vscode-notebook-editorBackground" in css
    assert "--vscode-editor-foreground" in css
    assert "--vscode-panel-border" in css
    assert "@media (prefers-color-scheme: dark)" in css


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
    from aleathor.viewer.backends.panel_bokeh.view_model import _selection_text

    cells = [
        SimpleNamespace(id=1, material=1, density=1.0, universe=0, fill=0, name="outer", depth=0),
        SimpleNamespace(id=2, material=2, density=1.0, universe=1, fill=0, name="first", depth=1),
        SimpleNamespace(id=3, material=3, density=1.0, universe=1, fill=0, name="second", depth=1),
    ]
    info = InspectionService(SimpleNamespace(cell_path_at=lambda *_point: cells)).inspect(
        SlicePlane.from_axis("z", 0.0), 1.0, 2.0)

    assert info["overlaps"] == [{"depth": 1, "cells": [info["path"][1], info["path"][2]]}]
    assert "**Overlap:** depth 1: cells 2, 3" in _selection_text(info)


def test_selection_text_shows_cell_properties_on_separate_rows():
    from aleathor.viewer.backends.panel_bokeh.view_model import _selection_text

    text = _selection_text({
        "point": (1.0, 2.0, 3.0),
        "cell": {"id": 4, "material": 5, "density": 0.75, "universe": 6, "name": "fuel"},
        "path": [{"depth": 0, "id": 4}],
    })

    assert "**Density:** `0.75 g/cm³`" in text
    assert "**Universe:** `6`" in text
    assert "  \n**Material:**" in text
    assert "**Path:** C4" in text


def test_viewer_factory_exported(simple_model):
    import aleathor as ath

    result = ath.viewer(simple_model, pixel_size=(8, 8)).render()

    assert result.image_rgba.shape == (8, 8, 4)




def test_viewer_refresh_updates_all_displayed_backends(simple_model):
    from aleathor.viewer import SliceViewer

    class Backend:
        def __init__(self):
            self.results = []

        def update_image(self, result):
            self.results.append(result)

    viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    first, second = Backend(), Backend()
    viewer._backends.extend([first, second])
    result = viewer.refresh()

    assert first.results == [result]
    assert second.results == [result]


def test_single_document_backend_replaces_previous_instance(simple_model):
    from aleathor.viewer import SliceViewer

    class Backend:
        single_document = True

        def show(self, viewer):
            return self

        def update_image(self, result):
            self.result = result

    class TestViewer(SliceViewer):
        def _make_backend(self):
            return Backend()

    viewer = TestViewer(simple_model, pixel_size=(4, 4))
    first, second = viewer.show(), viewer.show()

    assert first is not second
    assert viewer._backends == [second]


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
    from aleathor.viewer.backends.panel_bokeh.view import _image_data

    result = SimpleNamespace(
        extent=(0.0, 3.0, 0.0, 2.0),
        image_rgba=np.zeros((2, 3, 4), dtype=np.uint8))
    data = _image_data(result)

    assert data["image"][0].shape == (2, 3)
    assert data["image"][0].dtype == np.uint32
    assert data["dw"] == [3.0]
    assert data["dh"] == [2.0]


def test_panel_view_updates_stable_bokeh_sources_for_a_new_render():
    from types import SimpleNamespace

    import numpy as np

    from aleathor.viewer import SlicePlane
    from aleathor.viewer.backends.panel_bokeh.view import PanelBokehView

    def renderer():
        return SimpleNamespace(data_source=None, glyph=SimpleNamespace(text_font_size=None), visible=None)

    result = SimpleNamespace(
        image_rgba=np.zeros((2, 2, 4), dtype=np.uint8), extent=(0.0, 2.0, 0.0, 2.0),
        contour_segments=[], validation_intervals=[], contour_mode="vector",
        labels=[{"x": 1.0, "y": 1.0, "text": "C1", "kind": "cell"}],
        label_font_size=10, legend=[])
    view = PanelBokehView(SimpleNamespace(
        frame_box=(2, 2), viewer=SimpleNamespace(plane=SlicePlane.from_axis("z", 0.0))))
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

    view._result_changed(SimpleNamespace(new=result))

    assert view.source is image_source
    assert view.contours is contour_source
    assert view.validation is validation_source
    assert view.labels is label_source
    assert view.surface_labels is surface_label_source
    assert view.source.data["image"][0].shape == (2, 2)
    assert view.label_renderer.data_source is view.labels
    assert view.labels.data["text"] == ["C1"]
    assert view.contour_renderer.visible is True


def test_panel_grid_resolution_uses_explicit_sample_dimensions(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh.view_model import SliceViewModel

    view_model = SliceViewModel(SliceViewer(simple_model, pixel_size=(8, 8)))
    view_model.grid_width, view_model.grid_height = 7, 9
    view_model.apply()

    assert view_model.render_result.stats.resolution == (7, 9)


def test_export_axis_labels_match_the_slice_plane():
    from aleathor.viewer import SlicePlane
    from aleathor.viewer.backends.panel_bokeh.view_model import _export_axis_labels

    assert _export_axis_labels(SlicePlane.from_axis("z", 0.0)) == ("X", "Y")
    assert _export_axis_labels(SlicePlane.from_arbitrary(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))) == ("U", "V")


def test_panel_basis_text_uses_origin_and_unit_vector_endpoints():
    from aleathor.viewer.backends.panel_bokeh.model import vertical_angle_plane
    from aleathor.viewer.backends.panel_bokeh.view import _basis_text

    text = _basis_text(vertical_angle_plane((2.0, 3.0, 4.0), "z", 0.0))

    assert "Origin = `(2, 3, 4)`" in text
    assert "U: `(2, 3, 4)` → `(3, 3, 4)`" in text
    assert "V: `(2, 3, 4)` → `(2, 3, 5)`" in text
    assert "N: `(2, 3, 4)` → `(2, 2, 4)`" in text


def test_panel_filter_draft_is_applied_only_with_apply_changes(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh.view_model import SliceViewModel

    view_model = SliceViewModel(SliceViewer(simple_model, pixel_size=(8, 8)))
    view_model.apply()
    before = view_model.render_result

    view_model.filter_mode = "Material"
    view_model.filter_ids = "1"

    assert view_model.render_result is before
    assert view_model._applied_filter == {"category": "Cell", "action": "Include", "ids": ""}

    view_model.apply()

    assert view_model._applied_filter == {"category": "Material", "action": "Include", "ids": "1"}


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


def test_viewer_collect_mode_and_marker_clear(simple_model):
    from aleathor.viewer import SliceViewer

    class Backend:
        def __init__(self):
            self.cleared = False

        def clear_selection_markers(self):
            self.cleared = True

    viewer = SliceViewer(simple_model)
    backend = Backend()
    viewer._backends.append(backend)
    viewer.collect(True)
    viewer.inspect(0.0, 0.0)
    viewer.inspect(0.5, 0.5)
    viewer.collect(False)
    viewer.inspect(0.25, 0.25)

    assert len(viewer.selections) == 2
    viewer.clear_selection()
    assert len(viewer.selections) == 0
    assert backend.cleared
