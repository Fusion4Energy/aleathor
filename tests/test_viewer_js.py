# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the dedicated vanilla-JavaScript slice viewer."""

from base64 import b64decode
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest


def test_viewer_js_is_separate_and_keeps_vector_contours(simple_model):
    import aleathor as ath

    canvas = ath.viewer_js(
        simple_model, bounds=(-4, 4, -3, 3), pixel_size=(24, 18),
        label_by="none")
    bokeh = ath.viewer(
        simple_model, bounds=(-4, 4, -3, 3), pixel_size=(24, 18),
        label_by="none")

    assert isinstance(canvas, ath.JavaScriptSliceViewer)
    assert type(canvas) is not type(bokeh)
    result = canvas.render()
    assert result.contour_mode == "vector"
    assert result.stats.resolution == (24, 18)


def test_canvas_frame_protocol_flips_native_rows_for_browser():
    from PIL import Image
    from aleathor.viewer_js.panel import _frame_message

    rgba = np.array([
        [[255, 0, 0, 255], [255, 0, 0, 255]],
        [[0, 0, 255, 255], [0, 0, 255, 255]],
    ], dtype=np.uint8)
    result = SimpleNamespace(
        request_id=7, image_rgba=rgba, extent=(-2, 2, -1, 1),
        stats=SimpleNamespace(resolution=(2, 2)),
        contour_segments=[((-2.0, 0.0), (2.0, 0.0))])
    frame = _frame_message(result, navigation_id=4, operation="navigation")

    assert frame["schema"] == "aleathor.canvas-frame/v1"
    assert frame["request_id"] == 7
    assert frame["navigation_id"] == 4
    assert frame["bounds"] == [-2.0, 2.0, -1.0, 1.0]
    assert frame["contours"]["encoding"] == "float32-le/base64"
    assert frame["contours"]["coordinate_space"] == "frame-pixels"
    assert frame["contours"]["count"] == 1
    contour_values = np.frombuffer(
        b64decode(frame["contours"]["data"]), dtype="<f4")
    np.testing.assert_allclose(contour_values, [0.0, 1.0, 2.0, 1.0])
    encoded = frame["image"].split(",", 1)[1]
    image = np.asarray(Image.open(BytesIO(b64decode(encoded))))
    np.testing.assert_array_equal(image[0, 0], [0, 0, 255, 255])
    np.testing.assert_array_equal(image[1, 0], [255, 0, 0, 255])


@pytest.mark.parametrize("bounds", [
    (), (0, 1, 2), (1, 0, -1, 1), (0, 1, 2, 2),
    (0, float("nan"), 0, 1),
])
def test_canvas_navigation_rejects_invalid_bounds(simple_model, bounds):
    from aleathor.viewer.config import ViewConfig
    from aleathor.viewer_js.panel import _navigation_config

    viewer = __import__("aleathor").viewer_js(
        simple_model, bounds=(-2, 2, -2, 2), pixel_size=(8, 8))
    with pytest.raises(ValueError, match="navigation bounds"):
        _navigation_config(ViewConfig.from_viewer(viewer), bounds)


def test_canvas_panel_controls_inspection_export_and_lifecycle(simple_model):
    import aleathor as ath
    from aleathor.viewer_js.component import PanelSliceViewer
    from aleathor.viewer_js.viewport import CanvasSliceViewport

    viewer = ath.viewer_js(
        simple_model, bounds=(-3, 3, -3, 3), pixel_size=(20, 20),
        label_by="none")
    component = viewer.show()

    canvas_view = component._canvas_view
    viewport = canvas_view.plot.viewport
    assert isinstance(component, PanelSliceViewer)
    assert isinstance(viewport, CanvasSliceViewport)
    assert viewport.frame["schema"] == "aleathor.canvas-frame/v1"
    assert viewport.frame["axis_labels"] == ["X", "Y"]
    assert component.session.render_result.contour_mode == "vector"
    assert viewport.frame["contours"]["schema"] == \
        "aleathor.canvas-contours/v1"
    assert not hasattr(component, "_bokeh_view")
    root = component.__panel__()
    assert root.get_root() is not None
    assert canvas_view.legend_search is not None
    assert canvas_view.legend_previous is not None

    def descendants(item):
        yield item
        for child in getattr(item, "objects", ()):  # Panel layouts
            yield from descendants(child)

    control_names = {
        item.name for item in descendants(root)
        if getattr(item, "name", "")}
    assert {
        "Plane mode", "Render method", "Color by", "Line by",
        "Universe depth", "Cell / material labels", "Exact ID",
        "Save high-quality PNG", "Mouse drag",
    } <= control_names
    assert "wheel" in canvas_view.interaction_help.object

    session = component.session
    session.axis = "x"
    session.origin_x = 1.5
    session.color_by = "cell"
    configured = session.draft_config()
    assert configured.plane.axis == "x"
    assert configured.plane.value == 1.5
    assert configured.color_by == "cell"

    viewport.inspection = {
        "schema": "aleathor.canvas-inspection/v1",
        "u": 0.0, "v": 0.0, "navigation_id": 0,
    }
    canvas_view.plot._inspect()
    assert "**Point:**" in session.selection_text
    assert viewport.selection == [0.0, 0.0]

    session.pick_view_center()
    viewport.inspection = {
        "schema": "aleathor.canvas-inspection/v1",
        "u": 1.25, "v": -0.75, "navigation_id": 0,
    }
    canvas_view.plot._inspect()
    assert not session.picking_view_center
    assert session.viewport.center[:2] == pytest.approx((1.25, -0.75))

    session.pick_plane_point(1)
    viewport.inspection = {
        "schema": "aleathor.canvas-inspection/v1",
        "u": -1.5, "v": 0.5, "navigation_id": 0,
    }
    canvas_view.plot._inspect()
    assert session.picking_plane_point == 0
    assert session.plane_points[0] == pytest.approx(
        session.viewer.plane.to_world(-1.5, 0.5))

    canvas_view.interaction_mode.value = "box_zoom"
    assert viewport.interaction_mode == "box_zoom"

    viewer.enable_performance_profiling()
    viewport.timing = {
        "schema": "aleathor.canvas-timing/v1", "request_id": 8,
        "operation": "navigation", "paint_ms": 12.0,
        "interaction_ms": 34.0,
    }
    canvas_view.plot._browser_timing()
    summary = viewer.performance_profile()["summary"]
    assert summary["browser_paint"]["median_s"] == pytest.approx(0.012)
    assert summary["browser_interaction"]["median_s"] == pytest.approx(0.034)

    component.close()
    assert component._closed
    assert component.context.diagnostics()["closed"]
    assert canvas_view._watchers == []
    viewer.close()


def test_programmatic_plane_change_updates_canvas_session(simple_model):
    import aleathor as ath

    viewer = ath.viewer_js(
        simple_model, bounds=(-3, 3, -2, 2), pixel_size=(18, 12),
        label_by="none")
    component = viewer.show()
    component.__panel__()
    result = viewer.set_plane("x", 1.25)

    assert result.contour_mode == "vector"
    assert component.session.committed_config.plane.axis == "x"
    assert component.session.committed_config.plane.value == pytest.approx(1.25)
    viewport = component._canvas_view.plot.viewport
    assert viewport.frame["operation"] == "presentation"
    assert viewport.frame["bounds"] == list(result.extent)
    viewer.close()


def test_canvas_diagnostic_payload_visibility_and_selection(simple_model):
    import aleathor as ath

    viewer = ath.viewer_js(
        simple_model, bounds=(-3, 3, -2, 2), pixel_size=(18, 12),
        label_by="none")
    component = viewer.show()
    component.__panel__()
    session = component.session
    plot = component._canvas_view.plot
    finding = {
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "universe_id": 0, "current_cell_id": 1,
        "after_cell_id": 2, "source_surface_id": 3,
        "primary_surface_id": 3, "uv": (0.0, 0.0),
        "boundary_pieces": [{
            "surface_id": 3,
            "uv_points": ((-0.5, 0.0), (0.5, 0.0)),
        }],
    }
    session.transition_diagnostic_report = {"critical_findings": [finding]}
    plot.apply_diagnostics(None, None, transition_report={
        "critical_findings": [finding]})

    payload = plot.viewport.diagnostics
    assert payload["schema"] == "aleathor.canvas-diagnostics/v1"
    assert payload["visible"] is True
    assert payload["advanced"] is False
    assert payload["analytic_boundaries"]["xs"] == [[-0.5, 0.5]]
    assert payload["sampled_boundaries"]["xs"] == []
    assert "NULL" in payload["critical_markers"]["label"][0]

    plot.set_all_diagnostics_visible(True)
    assert plot.viewport.diagnostics["advanced"] is True
    assert plot.viewport.diagnostics["show_unchecked"] is False
    plot.set_unchecked_areas_visible(True)
    assert plot.viewport.diagnostics["show_unchecked"] is True
    plot.set_diagnostics_visible(False)
    assert plot.viewport.diagnostics["visible"] is False
    plot.set_diagnostics_visible(True)
    plot.viewport.diagnostic_selection = {
        "schema": "aleathor.canvas-diagnostic-selection/v1",
        "source": "critical", "index": 0, "scope": "critical",
    }
    plot._diagnostic_selected()
    assert session.diagnostic_selected_critical_index == 0

    component.close()
    viewer.close()


def test_canvas_high_quality_export_includes_visible_diagnostics(
        simple_model, tmp_path, monkeypatch):
    import json

    from matplotlib.figure import Figure
    from aleathor.viewer.config import ViewConfig
    from aleathor.viewer_js.export import export_png
    import aleathor as ath

    viewer = ath.viewer_js(
        simple_model, bounds=(-3, 3, -2, 2), pixel_size=(18, 12),
        label_by="none")
    config = ViewConfig.from_viewer(viewer)
    finding = {
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "universe_id": 0, "current_cell_id": 1,
        "after_cell_id": 2, "source_surface_id": 3,
        "primary_surface_id": 3, "uv": (0.0, 0.0),
        "probe_direction": (1.0, 0.0, 0.0), "probe_radius": 0.1,
        "boundary_pieces": [{
            "surface_id": 3,
            "uv_points": ((-0.5, 0.0), (0.5, 0.0)),
        }],
    }
    observed = []
    monkeypatch.setattr(
        Figure, "savefig",
        lambda figure, *args, **kwargs: observed.append(
            len(figure.axes[0].collections)))
    filename = tmp_path / "canvas-diagnostic.png"

    export_png(
        viewer.render_service, config, filename=str(filename),
        resolution=(18, 12), write_metadata=True,
        diagnostic_context={
            "check_id": "canvas-check", "transition_report": {
                "critical_findings": [finding]},
            "selected_critical_index": 0, "selected_component_index": -1,
            "plane": viewer.plane, "show_advanced": True,
        })

    metadata = json.loads(
        (tmp_path / "canvas-diagnostic.json").read_text())
    assert observed and observed[0] >= 4
    assert metadata["export"]["diagnostic_layers"] is True
    assert metadata["export"]["diagnostic_check_id"] == "canvas-check"
    viewer.close()


def test_canvas_resize_resamples_display_without_geometry_navigation(
        simple_model):
    import aleathor as ath

    viewer = ath.viewer_js(
        simple_model, bounds=(-3, 3, -2, 2), pixel_size=(18, 12),
        label_by="none")
    component = viewer.show()
    plot = component._canvas_view.plot
    display_calls = []
    navigation_calls = []
    plot.session.render_display = display_calls.append
    plot.session.navigate = lambda *args, **kwargs: navigation_calls.append(
        (args, kwargs))

    plot.viewport.navigation = {
        "schema": "aleathor.canvas-navigation/v1", "id": 1,
        "bounds": [-3.0, 3.0, -2.0, 2.0],
        "width": 640, "height": 420, "operation": "resize",
    }
    plot._navigate()
    plot._navigate()

    assert display_calls == [(640, 420)]
    assert navigation_calls == []

    plot.viewport.navigation = {
        "schema": "aleathor.canvas-navigation/v1", "id": 2,
        "bounds": [-4.0, 4.0, -2.0, 2.0],
        "width": 640, "height": 420, "operation": "resize",
    }
    plot._navigate()
    plot._navigate()

    assert len(navigation_calls) == 1
    assert navigation_calls[0][0] == ((-4.0, 4.0, -2.0, 2.0),)

    plot.viewport.navigation = {
        "schema": "aleathor.canvas-navigation/v1", "id": 3,
        "bounds": [-2.0, 4.0, -2.0, 2.0],
        "width": 640, "height": 420, "operation": "pan",
    }
    plot._navigate()

    assert len(navigation_calls) == 2
    assert navigation_calls[1][0] == ((-2.0, 4.0, -2.0, 2.0),)
    assert navigation_calls[1][1] == {"browser_token": "3"}
    component.close()
    viewer.close()
