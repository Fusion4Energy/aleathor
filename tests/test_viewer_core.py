# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the optional viewer core."""


def test_slice_plane_axis_mapping():
    from aleathor.viewer import SlicePlane

    assert SlicePlane.from_axis("z", 3.0).to_world(1.0, 2.0) == (1.0, 2.0, 3.0)
    assert SlicePlane.from_axis("y", 3.0).to_world(1.0, 2.0) == (1.0, 3.0, 2.0)
    assert SlicePlane.from_axis("x", 3.0).to_world(1.0, 2.0) == (3.0, 1.0, 2.0)


def test_panel_custom_plane_helpers():
    from types import SimpleNamespace

    from aleathor.viewer import SlicePlane
    from aleathor.viewer.backends.panel_bokeh import (
        _bounds_from_controls,
        _plane_from_controls,
        _plane_origin_component,
    )

    assert _plane_origin_component(SlicePlane.from_axis("z", 2.5), 2) == 2.5

    def widget(value):
        return SimpleNamespace(value=value)

    controls = SimpleNamespace(
        origin_x=widget(1.0),
        origin_y=widget(2.0),
        origin_z=widget(3.0),
        normal_x=widget(1.0),
        normal_y=widget(0.0),
        normal_z=widget(0.0),
        up_x=widget(0.0),
        up_y=widget(0.0),
        up_z=widget(1.0),
    )

    plane = _plane_from_controls(controls)

    assert plane.axis is None
    assert plane.origin == (1.0, 2.0, 3.0)
    assert plane.normal == (1.0, 0.0, 0.0)
    assert plane.up == (0.0, 0.0, 1.0)

    controls.xmin = widget(0.0)
    controls.xmax = widget(10.0)
    controls.ymin = widget(-2.0)
    controls.ymax = widget(2.0)
    controls.extend_u = widget(20.0)
    controls.extend_v = widget(10.0)

    assert _bounds_from_controls(controls) == (0.0, 10.0, -2.0, 2.0)
    assert _bounds_from_controls(controls, use_extents=True) == (-5.0, 15.0, -5.0, 5.0)


def test_panel_plane_preset_vectors():
    from aleathor.viewer.backends.panel_bokeh import _plane_preset_vectors

    assert _plane_preset_vectors("x") == ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert _plane_preset_vectors("y") == ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    assert _plane_preset_vectors("z") == ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))


def test_panel_v2_vertical_angle_plane_uses_selected_world_vertical_axis():
    import pytest

    from aleathor.viewer.backends.panel_bokeh_v2 import vertical_angle_plane

    z_plane = vertical_angle_plane((0.0, 0.0, 0.0), "z", 0.0)
    assert z_plane.right == (1.0, 0.0, 0.0)
    assert z_plane.up == (0.0, 0.0, 1.0)
    assert z_plane.normal == (0.0, -1.0, 0.0)
    assert z_plane.plane.to_world(1.0, 0.0) == (1.0, 0.0, 0.0)
    assert z_plane.plane.to_world(0.0, 1.0) == (0.0, 0.0, 1.0)

    x_plane = vertical_angle_plane((1.0, 2.0, 3.0), "x", 90.0)
    assert x_plane.right[0] == pytest.approx(0.0)
    assert x_plane.right[1] == pytest.approx(0.0)
    assert x_plane.right[2] == pytest.approx(1.0)
    assert x_plane.up == (1.0, 0.0, 0.0)
    assert x_plane.plane.to_world(1.0, 0.0) == pytest.approx((1.0, 2.0, 4.0))
    assert x_plane.plane.to_world(0.0, 1.0) == pytest.approx((2.0, 2.0, 3.0))


def test_panel_v2_viewport_frame_and_resolution_follow_bounds_aspect():
    from aleathor.viewer.backends.panel_bokeh_v2 import (
        viewport_frame_size, viewport_resolution)

    assert viewport_frame_size((0.0, 20.0, 0.0, 10.0), (800, 800)) == (800, 400)
    assert viewport_frame_size((0.0, 10.0, 0.0, 20.0), (800, 800)) == (400, 800)
    assert viewport_resolution((0.0, 20.0, 0.0, 10.0), (100, 100), 5_000) == (100, 50)
    assert viewport_resolution((0.0, 20.0, 0.0, 10.0), (100, 100), 2_500) == (70, 35)


def test_panel_v2_viewport_extents_preserve_the_current_center():
    from types import SimpleNamespace

    from aleathor.viewer.backends.panel_bokeh_v2 import _bounds_from_widgets

    def widget(value):
        return SimpleNamespace(value=value)

    controls = SimpleNamespace(
        xmin=widget(10.0), xmax=widget(30.0), ymin=widget(-4.0), ymax=widget(4.0),
        extend_u=widget(6.0), extend_v=widget(12.0),
    )
    assert _bounds_from_widgets(controls, use_extents=True) == (17.0, 23.0, -6.0, 6.0)


def test_panel_v2_backend_selector():
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh_v2 import PanelBokehV2Backend

    assert isinstance(SliceViewer(None, backend="panel_v2")._make_backend(), PanelBokehV2Backend)


def test_panel_v3_pure_geometry_and_backend_selector():
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh_v3 import PanelBokehV3Backend
    from aleathor.viewer.backends.panel_bokeh_v3.model import (
        constrain_aspect, frame_size, vertical_angle_plane)

    plane = vertical_angle_plane((0.0, 0.0, 0.0), "z", 0.0)
    assert plane.to_world(1.0, 0.0) == (1.0, 0.0, 0.0)
    assert plane.to_world(0.0, 1.0) == (0.0, 0.0, 1.0)
    assert frame_size((0.0, 20.0, 0.0, 10.0), (800, 800)) == (800, 400)
    assert constrain_aspect((0.0, 4.0, 0.0, 1.0), 2.0) == (0.0, 4.0, -0.5, 1.5)
    assert isinstance(SliceViewer(None, backend="panel_v3")._make_backend(), PanelBokehV3Backend)


def test_panel_plane_widgets_use_xyz_presets(simple_model):
    import panel as pn

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    backend = PanelBokehBackend()
    viewer = SliceViewer(simple_model, pixel_size=(4, 4))

    controls = backend._make_control_widgets(pn, viewer)

    assert controls.preset_x.name == "X"
    assert controls.preset_y.name == "Y"
    assert controls.preset_z.name == "Z"


def test_panel_wheel_zoom_ignores_axis_regions(simple_model):
    import pytest

    pytest.importorskip("panel")
    from bokeh.models import WheelZoomTool

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    backend = PanelBokehBackend()
    backend.show(SliceViewer(simple_model, pixel_size=(4, 4)))

    assert backend.figure.select_one(WheelZoomTool).zoom_on_axis is False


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
    assert result.contour_segments


def test_render_service_can_disable_contours(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    service = SliceRenderService(simple_model)
    result = service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0),
        bounds=bounds_xy,
        pixel_size=(20, 15),
        color_by="material",
        show_contours=False,
    ))

    assert result.contour_segments == []


def test_render_service_raster_contours_do_not_create_segments(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    service = SliceRenderService(simple_model)
    result = service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0),
        bounds=bounds_xy,
        pixel_size=(20, 15),
        color_by="material",
        contour_mode="raster",
    ))

    assert result.contour_mode == "raster"
    assert result.contour_segments == []
    assert result.stats.contours_s >= 0.0


def test_render_service_auto_uses_raster_for_dense_contours():
    import numpy as np
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    class Slice:
        def grid(self, **kwargs):
            n = 101
            values = np.indices((n, n)).sum(axis=0).ravel() % 2
            return {
                "nx": n, "ny": n,
                "x_min": 0.0, "x_max": float(n),
                "y_min": 0.0, "y_max": float(n),
                "cell_ids": values,
                "material_ids": values,
            }

    class Model:
        slice = Slice()

    service = SliceRenderService(Model())
    result = service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0),
        bounds=(0.0, 101.0, 0.0, 101.0),
        pixel_size=(101, 101),
    ))

    assert result.contour_mode == "raster"
    assert result.contour_segments == []


def test_grid_contour_segments_detect_boundaries():
    from aleathor.viewer.render import _grid_contour_segments

    grid = {
        "nx": 2,
        "ny": 2,
        "x_min": 0.0,
        "x_max": 2.0,
        "y_min": 0.0,
        "y_max": 2.0,
        "cell_ids": [1, 2, 1, 2],
        "material_ids": [1, 1, 1, 1],
    }

    assert _grid_contour_segments(grid, "cell") == [
        ((1.0, 0.0), (1.0, 1.0)),
        ((1.0, 1.0), (1.0, 2.0)),
    ]
    assert _grid_contour_segments(grid, "material") == []


def test_render_line_by_overrides_color_by():
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    class Slice:
        def grid(self, **kwargs):
            return {
                "nx": 2,
                "ny": 2,
                "x_min": 0.0,
                "x_max": 2.0,
                "y_min": 0.0,
                "y_max": 2.0,
                "cell_ids": [1, 2, 1, 2],
                "material_ids": [1, 1, 1, 1],
            }

    class Mapper:
        def map_grid(self, model, grid, color_by="material"):
            import numpy as np

            return np.zeros((2, 2, 4), dtype=np.uint8), []

    class Model:
        slice = Slice()

    service = SliceRenderService(Model(), color_mapper=Mapper())
    result = service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0),
        bounds=(0.0, 2.0, 0.0, 2.0),
        pixel_size=(2, 2),
        color_by="material",
        line_by="cell",
    ))

    assert len(result.contour_segments) == 2


def test_render_auto_line_by_is_independent_of_color_by():
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    class Slice:
        def grid(self, **kwargs):
            return {
                "nx": 2,
                "ny": 2,
                "x_min": 0.0,
                "x_max": 2.0,
                "y_min": 0.0,
                "y_max": 2.0,
                "cell_ids": [1, 2, 1, 2],
                "material_ids": [1, 1, 1, 1],
            }

    class Mapper:
        def map_grid(self, model, grid, color_by="material"):
            import numpy as np

            return np.zeros((2, 2, 4), dtype=np.uint8), []

    class Model:
        slice = Slice()

    service = SliceRenderService(Model(), color_mapper=Mapper())
    result = service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0),
        bounds=(0.0, 2.0, 0.0, 2.0),
        pixel_size=(2, 2),
        color_by="material",
        line_by=None,
    ))

    assert len(result.contour_segments) == 2


def test_render_line_by_derived_fields_do_not_require_color_by():
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    class Cell:
        def __init__(self, universe, fill):
            self.universe = universe
            self.fill = fill

    class Slice:
        def grid(self, **kwargs):
            return {
                "nx": 2,
                "ny": 2,
                "x_min": 0.0,
                "x_max": 2.0,
                "y_min": 0.0,
                "y_max": 2.0,
                "cell_ids": [1, 2, 1, 2],
                "material_ids": [1, 1, 1, 1],
            }

    class Mapper:
        def map_grid(self, model, grid, color_by="material"):
            import numpy as np

            return np.zeros((2, 2, 4), dtype=np.uint8), []

    class Model:
        slice = Slice()

        def get_cell(self, cell_id):
            return Cell(universe=cell_id, fill=cell_id + 10)

    service = SliceRenderService(Model(), color_mapper=Mapper())

    for line_by in ("universe", "fill"):
        result = service.render(RenderRequest(
            plane=SlicePlane.from_axis("z", 0.0),
            bounds=(0.0, 2.0, 0.0, 2.0),
            pixel_size=(2, 2),
            color_by="material",
            line_by=line_by,
        ))
        assert len(result.contour_segments) == 2


def test_render_generates_cell_labels(simple_model, bounds_xy):
    from aleathor.viewer import RenderRequest, SlicePlane, SliceRenderService

    service = SliceRenderService(simple_model)
    result = service.render(RenderRequest(
        plane=SlicePlane.from_axis("z", 0.0),
        bounds=bounds_xy,
        pixel_size=(30, 30),
        color_by="material",
        label_by="cell",
        label_min_pixels=1,
    ))

    assert result.labels
    assert result.labels[0]["text"].startswith("C")


def test_normalized_line_by_rejects_invalid():
    import pytest
    from aleathor.viewer.render import _normalized_line_by

    with pytest.raises(ValueError):
        _normalized_line_by("density", "material")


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


def test_canvas_image_with_contours_flips_raster_for_png_display():
    from types import SimpleNamespace

    import numpy as np

    from aleathor.viewer.backends.jupyter_canvas import _image_with_contours

    image = np.array([
        [[10, 0, 0, 255], [20, 0, 0, 255]],
        [[30, 0, 0, 255], [40, 0, 0, 255]],
    ], dtype=np.uint8)
    result = SimpleNamespace(
        image_rgba=image,
        contour_segments=[],
        labels=[],
        extent=(0.0, 2.0, 0.0, 2.0),
    )

    displayed = _image_with_contours(result)

    assert displayed[0, :, 0].tolist() == [30, 40]
    assert displayed[1, :, 0].tolist() == [10, 20]
    assert image[0, :, 0].tolist() == [10, 20]


def test_panel_contour_source_data():
    from aleathor.viewer.backends.panel_bokeh import _contour_source_data

    class Result:
        contour_segments = [((0.0, 1.0), (2.0, 3.0))]

    assert _contour_source_data(Result()) == {"xs": [[0.0, 2.0]], "ys": [[1.0, 3.0]]}


def test_panel_label_source_data():
    from aleathor.viewer.backends.panel_bokeh import _label_source_data

    class Result:
        labels = [{"x": 1.0, "y": 2.0, "text": "C1"}]

    assert _label_source_data(Result()) == {
        "x": [1.0],
        "y": [2.0],
        "text": ["C1"],
    }


def test_panel_legend_text_uses_horizontal_wrapping_layout():
    from aleathor.viewer.colors import LegendEntry
    from aleathor.viewer.backends.panel_bokeh import _legend_text

    text = _legend_text([
        LegendEntry(1, "Cell <1>", (10, 20, 30, 255)),
        LegendEntry(2, "Cell 2", (40, 50, 60, 128)),
    ])

    assert "display:flex" in text
    assert "flex-wrap:wrap" in text
    assert "Cell &lt;1&gt;" in text
    assert "Cell <1>" not in text


def test_panel_plane_status_text_reports_active_plane():
    from aleathor.viewer import SlicePlane
    from aleathor.viewer.backends.panel_bokeh import _plane_status_text

    assert _plane_status_text(SlicePlane.from_axis("z", 2.5)) == "Plane: `Axis z = 2.5`"

    text = _plane_status_text(SlicePlane.from_arbitrary(
        origin=(0.0, 0.0, 0.0),
        normal=(0.984808, 0.173648, 0.0),
        up=(0.0, 0.0, 1.0),
    ))

    assert "Plane: `Custom`" in text
    assert "normal=`(0.984808, 0.173648, 0)`" in text
    assert "up=`(0, 0, 1)`" in text


def test_panel_fullscreen_helpers_target_viewer_root():
    from aleathor.viewer.backends.panel_bokeh import (
        _fullscreen_css,
        _fullscreen_toggle_js,
    )

    css = _fullscreen_css()
    js = _fullscreen_toggle_js()

    assert ".aleathor-panel-viewer-root:fullscreen" in css
    assert 'closest(".aleathor-panel-viewer-root")' in js
    assert "requestFullscreen" in js
    assert "exitFullscreen" in js
    assert "fullscreenchange" in js
    assert 'new Event("resize")' in js


def test_panel_set_bounds_widgets_suppresses_control_events():
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Widget:
        def __init__(self):
            self.value = None

    widgets = [Widget(), Widget(), Widget(), Widget()]
    backend = PanelBokehBackend()
    backend._bounds_widgets = tuple(widgets)

    backend._set_bounds_widgets(1.0, 2.0, 3.0, 4.0)

    assert [widget.value for widget in widgets] == [1.0, 2.0, 3.0, 4.0]
    assert not backend._syncing_controls


def test_panel_point_text_formatting():
    from aleathor.viewer.backends.panel_bokeh import _point_text

    assert _point_text((1.0, 2.5, -3.0)) == "(1, 2.5, -3)"


def test_panel_plot_dimensions_preserve_extent_ratio():
    from aleathor.viewer.backends.panel_bokeh import _plot_dimensions

    assert _plot_dimensions((0, 20, 0, 10), (800, 800)) == (800, 400)
    assert _plot_dimensions((0, 10, 0, 20), (800, 800)) == (400, 800)


def test_canvas_aspect_pixel_size_preserves_extent_ratio():
    from aleathor.viewer.backends.jupyter_canvas import _aspect_pixel_size

    assert _aspect_pixel_size((0, 20, 0, 10), (800, 800)) == (800, 400)
    assert _aspect_pixel_size((0, 10, 0, 20), (800, 800)) == (400, 800)


def test_panel_legend_text_contains_entries():
    from aleathor.viewer.backends.panel_bokeh import _legend_text
    from aleathor.viewer.colors import LegendEntry

    text = _legend_text([LegendEntry(value=1, label="1", color=(10, 20, 30, 255))])

    assert "Legend" in text
    assert "<code>1</code>" in text
    assert "rgba(10,20,30,1)" in text


def test_panel_selection_marker_updates_source():
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Source:
        data = {}

    backend = PanelBokehBackend()
    backend.selection_source = Source()
    backend._set_selection_marker(1.5, -2.0)

    assert backend.selection_source.data == {"x": [1.5], "y": [-2.0]}


def test_panel_context_menu_inspect_action_does_not_collect(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Source:
        data = {}

    class Inspection:
        object = ""

    backend = PanelBokehBackend()
    backend._viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    backend.selection_source = Source()
    backend.collected_source = Source()
    backend.inspection = Inspection()

    backend._right_click_source_updated(
        "data", {}, {"x": [0.0], "y": [0.0], "serial": [1], "action": ["inspect"]})

    assert len(backend._viewer.selections) == 0


def test_panel_context_menu_collect_then_clear(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Source:
        data = {}

    class Inspection:
        object = ""

    backend = PanelBokehBackend()
    backend._viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    backend.selection_source = Source()
    backend.collected_source = Source()
    backend.inspection = Inspection()

    backend._right_click_source_updated(
        "data", {}, {"x": [0.0], "y": [0.0], "serial": [1], "action": ["collect"]})
    assert len(backend._viewer.selections) == 1

    backend._right_click_source_updated(
        "data", {}, {"x": [0.0], "y": [0.0], "serial": [2], "action": ["clear"]})
    assert len(backend._viewer.selections) == 0
    assert "cleared" in backend.inspection.object.lower()


def test_panel_menu_action_js_bakes_action(simple_model):
    from aleathor.viewer.backends.panel_bokeh import (
        _menu_action_js, _right_click_capture_js)

    assert '"collect"' in _menu_action_js("collect")
    assert '"clear"' in _menu_action_js("clear")
    assert "pos.data" in _right_click_capture_js()


def test_panel_pick_point_collects_when_requested(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Source:
        data = {}

    class Inspection:
        object = ""

    backend = PanelBokehBackend()
    backend._viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    backend.selection_source = Source()
    backend.collected_source = Source()
    backend.inspection = Inspection()

    backend._pick_point(0.0, 0.0, collect=True)

    assert len(backend._viewer.selections) == 1
    assert backend.selection_source.data == {"x": [0.0], "y": [0.0]}
    assert backend.collected_source.data == {"x": [0.0], "y": [0.0]}


def test_panel_tap_collects_when_collect_mode_enabled(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Source:
        data = {}

    class Inspection:
        object = ""

    backend = PanelBokehBackend()
    backend._viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    backend._viewer.collect(True)
    backend.selection_source = Source()
    backend.collected_source = Source()
    backend.inspection = Inspection()

    backend._tap(SimpleNamespace(x=0.0, y=0.0))

    assert len(backend._viewer.selections) == 1
    assert backend.collected_source.data == {"x": [0.0], "y": [0.0]}


def test_panel_right_click_source_update_collects(simple_model):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Source:
        data = {}

    class Inspection:
        object = ""

    backend = PanelBokehBackend()
    backend._viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    backend.selection_source = Source()
    backend.collected_source = Source()
    backend.inspection = Inspection()

    backend._right_click_source_updated(
        "data", {}, {"x": [0.0], "y": [0.0], "serial": [1]})

    assert len(backend._viewer.selections) == 1


def test_panel_widget_text_value_prefers_current_input_value():
    from aleathor.viewer.backends.panel_bokeh import _widget_text_value

    class Widget:
        value = "new"
        value_input = "typed"

    assert _widget_text_value(Widget()) == "typed"


def test_panel_save_group_uses_typed_group_name(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SelectedPoint, SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Inspection:
        object = ""

    class GroupName:
        value = "group1"
        value_input = "custom"

    backend = PanelBokehBackend()
    backend.inspection = Inspection()
    viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    viewer.selections.add(SelectedPoint(
        point=(1.0, 2.0, 3.0),
        uv=(1.0, 2.0),
        cell_id=10,
        material=1,
        density=0.5,
        info={},
    ))
    controls = SimpleNamespace(group_name=GroupName())

    backend._save_group_from_controls(controls, viewer)

    assert "custom" in viewer.selections.groups
    assert "group1" not in viewer.selections.groups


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


def test_panel_apply_controls_renders_custom_plane(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    def widget(value):
        return SimpleNamespace(value=value)

    backend = PanelBokehBackend()
    viewer = SliceViewer(simple_model, pixel_size=(12, 12))
    viewer.state.axis = "x"
    viewer.state.value = 7.0
    backend._viewer = viewer
    controls = SimpleNamespace(
        color_by=widget("material"),
        line_by=widget("auto"),
        universe_depth=widget(-1),
        error_mode=widget("none"),
        max_pixels=widget(1_000_000),
        label_by=widget("none"),
        label_min_pixels=widget(100),
        xmin=widget(-10.0),
        xmax=widget(10.0),
        ymin=widget(-10.0),
        ymax=widget(10.0),
        extend_u=widget(20.0),
        extend_v=widget(20.0),
        origin_x=widget(0.0),
        origin_y=widget(0.0),
        origin_z=widget(0.0),
        normal_x=widget(0.984808),
        normal_y=widget(0.173648),
        normal_z=widget(0.0),
        up_x=widget(0.0),
        up_y=widget(0.0),
        up_z=widget(1.0),
    )

    result = backend._apply_controls(controls, viewer)

    assert result is not None
    assert viewer.plane.axis is None
    assert viewer.plane.normal == (0.984808, 0.173648, 0.0)
    assert viewer.state.axis == "x"
    assert viewer.state.value == 7.0
    assert result.image_rgba.shape == (12, 12, 4)


def test_panel_plane_preset_buttons_set_normal_and_up(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Backend(PanelBokehBackend):
        def _render_current_view(self):
            return SimpleNamespace()

    def widget(value):
        return SimpleNamespace(value=value)

    backend = Backend()
    viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    backend._viewer = viewer
    controls = SimpleNamespace(
        color_by=widget("material"),
        line_by=widget("auto"),
        universe_depth=widget(-1),
        error_mode=widget("none"),
        max_pixels=widget(1_000_000),
        label_by=widget("none"),
        label_min_pixels=widget(100),
        xmin=widget(-10.0),
        xmax=widget(10.0),
        ymin=widget(-10.0),
        ymax=widget(10.0),
        extend_u=widget(20.0),
        extend_v=widget(20.0),
        origin_x=widget(0.0),
        origin_y=widget(0.0),
        origin_z=widget(0.0),
        normal_x=widget(0.0),
        normal_y=widget(0.0),
        normal_z=widget(1.0),
        up_x=widget(0.0),
        up_y=widget(1.0),
        up_z=widget(0.0),
    )

    backend._set_plane_preset_from_controls(controls, viewer, "x")

    assert (controls.normal_x.value, controls.normal_y.value, controls.normal_z.value) == (1.0, 0.0, 0.0)
    assert (controls.up_x.value, controls.up_y.value, controls.up_z.value) == (0.0, 0.0, 1.0)
    assert viewer.plane.normal == (1.0, 0.0, 0.0)
    assert viewer.plane.up == (0.0, 0.0, 1.0)


def test_panel_render_reports_invalid_custom_plane_without_raising():
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Viewer:
        def render(self):
            raise ValueError("up vector cannot be parallel to normal")

    class Status:
        object = ""

    backend = PanelBokehBackend()
    backend._viewer = Viewer()
    backend.status = Status()

    result = backend._render_current_view()

    assert result is None
    assert "Render failed" in backend.status.object
    assert "parallel" in backend.status.object


def test_panel_async_render_updates_preview_then_final(simple_model):
    import asyncio

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    backend = PanelBokehBackend()
    backend._viewer = SliceViewer(simple_model, pixel_size=(8, 6))
    request = backend._viewer.build_render_request()
    backend._latest_render_id = request.request_id
    resolutions = []
    backend.update_image = lambda result: resolutions.append(result.stats.resolution)

    result = asyncio.run(backend._render_progressively(request))
    backend.close()

    assert resolutions == [(4, 3), (8, 6)]
    assert result.stats.resolution == (8, 6)


def test_panel_async_render_ignores_stale_request(simple_model):
    import asyncio

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    backend = PanelBokehBackend()
    backend._viewer = SliceViewer(simple_model, pixel_size=(8, 6))
    request = backend._viewer.build_render_request()
    backend._latest_render_id = request.request_id + 1
    updates = []
    backend.update_image = updates.append

    result = asyncio.run(backend._render_progressively(request))

    assert result is None
    assert updates == []
    assert backend._render_executor is None


def test_panel_render_recenters_plot_range_when_image_extent_moves(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    viewer = SliceViewer(
        simple_model, bounds=(-2.0, 2.0, -3.0, 3.0), pixel_size=(8, 6))
    result = viewer.render()
    backend = PanelBokehBackend()
    backend._viewer = viewer
    backend.figure = SimpleNamespace(
        x_range=SimpleNamespace(start=-1.0, end=3.0),
        y_range=SimpleNamespace(start=-2.0, end=4.0),
        xaxis=SimpleNamespace(axis_label=""),
        yaxis=SimpleNamespace(axis_label=""),
        width=8,
        height=6,
    )

    backend.update_image(result)

    assert (
        backend.figure.x_range.start,
        backend.figure.x_range.end,
        backend.figure.y_range.start,
        backend.figure.y_range.end,
    ) == result.extent


def test_panel_close_shuts_down_async_render_worker():
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    backend = PanelBokehBackend()
    executor = backend._ensure_render_executor()

    backend.close()

    assert backend._closed is True
    assert backend._render_executor is None
    assert executor._shutdown is True


def test_panel_ranges_update_preserves_requested_sample_size(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Backend(PanelBokehBackend):
        def _render_current_view(self):
            return SimpleNamespace()

    backend = Backend()
    backend._viewer = SliceViewer(simple_model, pixel_size=(1000, 1000))
    backend.figure = SimpleNamespace(width=129, height=143)

    backend._ranges_updated(SimpleNamespace(x0=-1.0, x1=1.0, y0=-2.0, y1=2.0))

    assert backend._viewer.state.bounds == (-1.0, 1.0, -2.0, 2.0)
    assert backend._viewer.state.pixel_size == (1000, 1000)


def test_panel_range_updates_are_coalesced_with_a_document(simple_model):
    from types import SimpleNamespace
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Document:
        def __init__(self):
            self.callbacks = []

        def add_timeout_callback(self, callback, timeout):
            self.callbacks.append((callback, timeout))
            return callback

        def remove_timeout_callback(self, callback):
            self.callbacks = [item for item in self.callbacks if item[0] is not callback]

    class Backend(PanelBokehBackend):
        def __init__(self):
            super().__init__()
            self.renders = 0

        def _render_current_view(self):
            self.renders += 1

    doc = Document()
    backend = Backend()
    backend._pn = SimpleNamespace(state=SimpleNamespace(curdoc=doc))
    backend._viewer = SliceViewer(simple_model, pixel_size=(4, 4))
    backend.figure = SimpleNamespace()

    backend._ranges_updated(SimpleNamespace(x0=0.0, x1=1.0, y0=0.0, y1=1.0))
    backend._ranges_updated(SimpleNamespace(x0=1.0, x1=2.0, y0=1.0, y1=2.0))

    assert backend.renders == 0
    assert len(doc.callbacks) == 1
    callback, timeout = doc.callbacks[0]
    assert timeout == backend._RANGE_RENDER_DEBOUNCE_MS
    callback()
    assert backend.renders == 1


def test_panel_recenter_custom_plane_viewport_updates_origin(simple_model):
    from aleathor.viewer import SlicePlane, SliceViewer
    from aleathor.viewer.backends.panel_bokeh import _recenter_arbitrary_plane_viewport

    viewer = SliceViewer(simple_model, bounds=(2.0, 6.0, -1.0, 3.0), pixel_size=(4, 4))
    viewer._plane = SlicePlane.from_arbitrary(
        origin=(10.0, 20.0, 30.0),
        normal=(0.0, 0.0, 1.0),
        up=(0.0, 1.0, 0.0),
    )

    _recenter_arbitrary_plane_viewport(viewer)

    assert viewer.plane.origin == (14.0, 21.0, 30.0)
    assert viewer.state.bounds == (-2.0, 2.0, -2.0, 2.0)


def test_panel_ranges_update_syncs_custom_plane_origin_controls(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SlicePlane, SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Backend(PanelBokehBackend):
        def _render_current_view(self):
            return SimpleNamespace()

    def widget(value=0.0):
        return SimpleNamespace(value=value)

    backend = Backend()
    backend.figure = SimpleNamespace()
    backend._viewer = SliceViewer(simple_model, bounds=(-2.0, 2.0, -2.0, 2.0), pixel_size=(4, 4))
    backend._viewer._plane = SlicePlane.from_arbitrary(
        origin=(10.0, 20.0, 30.0),
        normal=(0.0, 0.0, 1.0),
        up=(0.0, 1.0, 0.0),
    )
    backend._controls = SimpleNamespace(
        origin_x=widget(),
        origin_y=widget(),
        origin_z=widget(),
    )
    backend._bounds_widgets = (
        widget(), widget(), widget(), widget(), widget(), widget())

    backend._ranges_updated(SimpleNamespace(x0=2.0, x1=6.0, y0=-1.0, y1=3.0))

    assert backend._viewer.plane.origin == (14.0, 21.0, 30.0)
    assert backend._viewer.state.bounds == (-2.0, 2.0, -2.0, 2.0)
    assert backend._controls.origin_x.value == 14.0
    assert backend._controls.origin_y.value == 21.0
    assert backend._controls.origin_z.value == 30.0


def test_panel_ranges_update_syncs_axis_plane_origin_controls(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    class Backend(PanelBokehBackend):
        def _render_current_view(self):
            return SimpleNamespace()

    def widget(value=0.0):
        return SimpleNamespace(value=value)

    expected_origins = {
        "x": (7.0, 4.0, 1.0),
        "y": (4.0, 7.0, 1.0),
        "z": (4.0, 1.0, 7.0),
    }
    for axis, expected in expected_origins.items():
        backend = Backend()
        backend.figure = SimpleNamespace()
        backend._viewer = SliceViewer(
            simple_model, axis=axis, value=7.0,
            bounds=(-2.0, 2.0, -2.0, 2.0), pixel_size=(4, 4))
        backend._controls = SimpleNamespace(
            origin_x=widget(), origin_y=widget(), origin_z=widget())
        backend._bounds_widgets = (
            widget(), widget(), widget(), widget(), widget(), widget())

        backend._ranges_updated(
            SimpleNamespace(x0=2.0, x1=6.0, y0=-1.0, y1=3.0))

        assert (
            backend._controls.origin_x.value,
            backend._controls.origin_y.value,
            backend._controls.origin_z.value,
        ) == expected


def test_panel_zoom_controls_preserve_axis_plane(simple_model):
    from types import SimpleNamespace

    from aleathor.viewer import SliceViewer
    from aleathor.viewer.backends.panel_bokeh import PanelBokehBackend

    def widget(value):
        return SimpleNamespace(value=value)

    viewer = SliceViewer(
        simple_model, axis="z", value=7.0,
        bounds=(-2.0, 2.0, -2.0, 2.0), pixel_size=(4, 4))
    backend = PanelBokehBackend()
    backend._viewer = viewer
    controls = SimpleNamespace(
        color_by=widget("material"), line_by=widget("auto"),
        universe_depth=widget(-1), label_by=widget("none"),
        label_min_pixels=widget(100),
        xmin=widget(-2.0), xmax=widget(2.0),
        ymin=widget(-2.0), ymax=widget(2.0),
        extend_u=widget(4.0), extend_v=widget(4.0),
    )

    backend._zoom_from_controls(controls, viewer, 0.5)

    assert viewer.plane.axis == "z"
    assert viewer.plane.value == 7.0
    assert viewer.state.bounds == (-1.0, 1.0, -1.0, 1.0)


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
