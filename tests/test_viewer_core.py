# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the optional viewer core."""


def test_slice_plane_axis_mapping():
    from aleathor.viewer import SlicePlane

    assert SlicePlane.from_axis("z", 3.0).to_world(1.0, 2.0) == (1.0, 2.0, 3.0)
    assert SlicePlane.from_axis("y", 3.0).to_world(1.0, 2.0) == (1.0, 3.0, 2.0)
    assert SlicePlane.from_axis("x", 3.0).to_world(1.0, 2.0) == (3.0, 1.0, 2.0)


def test_render_service_returns_rgba_image(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    service = SliceRenderService(simple_model)
    result = service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0),
        bounds=bounds_xy,
        pixel_size=(20, 15),
        color_by="material",
    ))

    assert result.image_rgba.shape == (15, 20, 4)
    assert result.image_rgba.dtype.name == "uint8"
    assert result.grid_ref is not None
    assert service.cache.get(result.grid_ref) is not None


def test_render_resolution_is_capped(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    service = SliceRenderService(simple_model)
    result = service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0),
        bounds=bounds_xy,
        pixel_size=(100, 100),
        max_pixels=2500,
    ))

    assert result.stats.resolution == (50, 50)
    assert result.image_rgba.shape == (50, 50, 4)


def test_viewer_inspect_uses_existing_cell_path(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model)
    info = viewer.inspect(0.0, 0.0)

    assert info["point"] == (0.0, 0.0, 0.0)
    assert info["type"] == "point"
    assert info["cell"] is not None
    assert info["cell"]["material"] == 1
    assert len(info["path"]) >= 1
    assert viewer.selection is info
    assert viewer.selected_point == (0.0, 0.0, 0.0)
    assert viewer.selected_cell == info["cell"]["id"]


def test_viewer_factory_exported(simple_model):
    import aleathor as ath

    viewer = ath.viewer(simple_model, pixel_size=(8, 8))
    result = viewer.render()

    assert result.image_rgba.shape == (8, 8, 4)


def test_viewer_refresh_updates_all_displayed_backends(simple_model):
    from aleathor.viewer import SliceViewer

    class Backend:
        def __init__(self):
            self.results = []

        def update_image(self, result):
            self.results.append(result)

    viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    first = Backend()
    second = Backend()
    viewer._backends.extend([first, second])

    result = viewer.refresh()

    assert first.results == [result]
    assert second.results == [result]


def test_show_can_create_multiple_backend_instances(simple_model):
    from aleathor.viewer import SliceViewer

    class Backend:
        def __init__(self):
            self.shown = False
            self.results = []

        def show(self, viewer):
            self.shown = True
            return self

        def update_image(self, result):
            self.results.append(result)

    class TestViewer(SliceViewer):
        def _make_backend(self):
            return Backend()

    viewer = TestViewer(simple_model, pixel_size=(4, 4))
    first = viewer.show()
    second = viewer.show()

    assert first is not second
    assert first.shown
    assert second.shown
    assert len(viewer._backends) == 2

    result = viewer.refresh()
    assert first.results == [result]
    assert second.results == [result]


def test_single_document_backend_replaces_previous_instance(simple_model):
    from aleathor.viewer import SliceViewer

    class Backend:
        single_document = True

        def __init__(self):
            self.results = []

        def show(self, viewer):
            return self

        def update_image(self, result):
            self.results.append(result)

    class TestViewer(SliceViewer):
        def _make_backend(self):
            return Backend()

    viewer = TestViewer(simple_model, pixel_size=(4, 4))
    first = viewer.show()
    second = viewer.show()

    assert first is not second
    assert viewer._backends == [second]

    result = viewer.refresh()
    assert first.results == []
    assert second.results == [result]


def test_set_viewport_updates_bounds_and_resolution(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    result = viewer.set_viewport((-5, 5, -4, 4), pixel_size=(10, 6))

    assert viewer.state.bounds == (-5, 5, -4, 4)
    assert viewer.state.pixel_size == (10, 6)
    assert result.extent == (-5, 5, -4, 4)
    assert result.image_rgba.shape == (6, 10, 4)


def test_pan_and_zoom_update_bounds(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model, bounds=(-10, 10, -10, 10), pixel_size=(4, 4))

    viewer.pan(5, -2)
    assert viewer.state.bounds == (-5.0, 15.0, -12.0, 8.0)

    viewer.zoom(0.5)
    assert viewer.state.bounds == (0.0, 10.0, -7.0, 3.0)


def test_export_grid_returns_latest_grid(simple_model):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model, pixel_size=(8, 6))
    grid = viewer.export_grid()

    assert grid is not None
    assert len(grid["cell_ids"]) == 8 * 6


def test_panel_bokeh_rgba_conversion():
    import numpy as np
    from aleathor.viewer.backends.panel_bokeh import _as_bokeh_rgba

    image = np.zeros((2, 3, 4), dtype=np.uint8)
    converted = _as_bokeh_rgba(image)

    assert converted.shape == (2, 3)
    assert converted.dtype == np.uint32


def test_panel_point_text_formatting():
    from aleathor.viewer.backends.panel_bokeh import _point_text

    assert _point_text((1.0, 2.5, -3.0)) == "(1, 2.5, -3)"


def test_panel_plot_dimensions_preserve_extent_ratio():
    from aleathor.viewer.backends.panel_bokeh import _plot_dimensions

    assert _plot_dimensions((0, 20, 0, 10), (800, 800)) == (800, 400)
    assert _plot_dimensions((0, 10, 0, 20), (800, 800)) == (400, 800)


def test_panel_legend_text_contains_entries():
    from aleathor.viewer.backends.panel_bokeh import _legend_text
    from aleathor.viewer.colors import LegendEntry

    text = _legend_text([LegendEntry(value=1, label="1", color=(10, 20, 30, 255))])

    assert "Legend" in text
    assert "`1`" in text
    assert "rgba(10,20,30,1)" in text


def test_panel_selection_marker_updates_source():
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Source:
        data = {}

    backend = PanelBokehBackend()
    backend.selection_source = Source()
    backend._set_selection_marker(1.5, -2.0)

    assert backend.selection_source.data == {"x": [1.5], "y": [-2.0]}


def test_panel_backend_can_render_itself_when_unregistered(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Source:
        data = {}

    backend = PanelBokehBackend()
    backend._viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    backend.source = Source()

    result = backend._render_current_view()

    assert result is not None
    assert "image" in backend.source.data


def test_selection_set_add_and_points():
    from aleathor.viewer import SelectedPoint, SelectionSet

    selections = SelectionSet()
    selections.add(SelectedPoint(
        point=(1.0, 2.0, 3.0),
        uv=(1.0, 2.0),
        cell_id=10,
        material=1,
        density=0.5,
        info={},
    ))
    selections.add(SelectedPoint(
        point=(4.0, 5.0, 6.0),
        uv=(4.0, 5.0),
        cell_id=None,
        material=None,
        density=None,
        info={},
    ))

    assert len(selections) == 2
    assert selections.points.shape == (2, 3)
    assert selections.cells == [10, None]


def test_selection_set_save_and_clear():
    from aleathor.viewer import SelectedPoint, SelectionSet

    selections = SelectionSet()
    selections.add(SelectedPoint(
        point=(1.0, 2.0, 3.0),
        uv=(1.0, 2.0),
        cell_id=10,
        material=1,
        density=0.5,
        info={},
    ))

    saved = selections.save("g")
    selections.clear()

    assert len(selections) == 0
    assert saved == selections.groups["g"]
    assert len(selections.groups["g"]) == 1


def test_selection_set_empty_points_shape():
    from aleathor.viewer import SelectionSet

    selections = SelectionSet()

    assert selections.points.shape == (0, 3)


def test_viewer_collect_mode(simple_model, bounds_xy):
    from aleathor.viewer import SliceViewer

    viewer = SliceViewer(simple_model, bounds=bounds_xy)
    viewer.collect(True)
    viewer.inspect(0.0, 0.0)
    viewer.inspect(0.5, 0.5)

    assert len(viewer.selections) == 2

    viewer.collect(False)
    viewer.inspect(0.25, 0.25)

    assert len(viewer.selections) == 2

    viewer.clear_selection()

    assert len(viewer.selections) == 0


def test_clear_selection_clears_backend_markers(simple_model):
    from aleathor.viewer import SliceViewer

    class Backend:
        def __init__(self):
            self.cleared = False

        def clear_selection_markers(self):
            self.cleared = True

    backend = Backend()
    viewer = SliceViewer(simple_model)
    viewer._backends.append(backend)

    viewer.clear_selection()

    assert backend.cleared
