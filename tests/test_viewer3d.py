# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the lightweight Panel 3D viewer."""

import numpy as np
import pytest
from types import SimpleNamespace


def _hierarchical_cells(material=1):
    return [
        SimpleNamespace(
            id=10, material=0, density=0.0, density_unit="g/cm3",
            universe=0, fill=7, name="container", depth=0,
            is_lattice=False, _index=0),
        SimpleNamespace(
            id=42, material=material, density=10.0, density_unit="g/cm3",
            universe=7, fill=0, name="fuel", depth=1,
            is_lattice=False, _index=1),
    ]


def test_viewer3d_public_signature_lists_supported_options():
    import inspect

    import aleathor as ath

    expected = [
        "model", "width", "height", "eye", "target", "up",
        "fov", "background", "shadows", "edges", "aa_samples",
        "clip_planes",
    ]

    assert list(inspect.signature(ath.viewer3d).parameters) == expected
    assert list(inspect.signature(ath.Viewer3D).parameters) == expected


def test_viewer3d_renders_through_native_model_api():
    import aleathor as ath

    class Model:
        def __init__(self):
            self.kwargs = None

        def render_3d(self, **kwargs):
            self.kwargs = kwargs
            shape = (kwargs["height"], kwargs["width"])
            return {
                "rgb": np.zeros((*shape, 3), dtype=np.uint8),
                "material_ids": np.ones(shape, dtype=np.int32),
                "cell_ids": np.full(shape, 12, dtype=np.int32),
                "depth": np.full(shape, 5.0, dtype=np.float32),
                "normals": np.zeros((*shape, 3), dtype=np.float32),
            }

        @staticmethod
        def cell_path_at(*point):
            assert len(point) == 3
            return _hierarchical_cells()

    model = Model()
    viewer = ath.viewer3d(
        model, width=32, height=24, shadows=True,
        eye=(300, -400, -400), target=(1000, 0, 0))
    result = viewer.render()

    assert isinstance(viewer, ath.Viewer3D)
    assert result["rgb"].shape == (24, 32, 3)
    assert model.kwargs["shadows"] is True
    assert model.kwargs["color_by"] == "material"
    assert model.kwargs["eye"] == (300.0, -400.0, -400.0)
    assert model.kwargs["target"] == (1000.0, 0.0, 0.0)
    assert model.kwargs["mode"] == "solid"
    assert model.kwargs["color_by"] == "material"
    assert model.kwargs["ortho_height"] == 0.0
    assert model.kwargs["auxiliary"] is True
    hit = viewer.inspect_pixel(10, 5)
    assert hit["pixel"] == (10, 5)
    assert hit["cell_id"] == 12
    assert hit["material_id"] == 1
    assert hit["point"] is not None
    assert [cell["id"] for cell in hit["path"]] == [10, 42]
    assert hit["cell"]["universe"] == 7
    with pytest.raises(ValueError, match="outside"):
        viewer.inspect_pixel(32, 5)


def test_viewer3d_state_validates_camera():
    from aleathor.viewer3d import ClipPlane, Viewer3DState

    assert Viewer3DState(width=1280, height=960).render_kwargs()["width"] == 1280
    with pytest.raises(ValueError, match="different"):
        Viewer3DState(eye=(0, 0, 0), target=(0, 0, 0)).render_kwargs()
    with pytest.raises(ValueError, match="up must be non-zero"):
        Viewer3DState(up=(0, 0, 0)).render_kwargs()
    with pytest.raises(ValueError, match="fov"):
        Viewer3DState(fov=0).render_kwargs()
    with pytest.raises(ValueError, match="non-zero"):
        ClipPlane(normal=(0, 0, 0))
    with pytest.raises(ValueError, match="positive.*negative"):
        ClipPlane(keep="inside")

    positive = ClipPlane(point=(2, 0, 0), normal=(2, 0, 0))
    negative = positive.flipped()
    assert positive.coefficients == (1.0, 0.0, 0.0, -2.0)
    assert negative.coefficients == (-1.0, 0.0, 0.0, 2.0)
    assert Viewer3DState(clip_planes=(positive,)).render_kwargs()["clips"] == (
        positive.coefficients,)
    assert "clips" not in Viewer3DState(
        clip_planes=(ClipPlane(enabled=False),)).render_kwargs()


def test_native_render_rejects_removed_universe_depth(simple_model):
    with pytest.raises(TypeError, match="universe_depth"):
        simple_model.render_3d(width=8, height=8, universe_depth=0)


def test_viewer3d_defaults_match_direct_native_render(simple_model):
    import aleathor as ath

    camera = {
        "width": 32,
        "height": 24,
        "eye": (7, -7, 5),
        "target": (0, 0, 0),
        "up": (0, 0, 1),
    }
    direct = simple_model.render_3d(
        **camera, color_by="material", mode="solid", ortho_height=0.0)
    viewer = ath.viewer3d(simple_model, **camera)
    through_viewer = viewer.render()

    assert np.array_equal(through_viewer["rgb"], direct["rgb"])
    hit = viewer.inspect_pixel(16, 12)
    assert hit["path"]
    assert hit["cell"]["id"] == hit["cell_id"]
    assert hit["cell"]["universe"] == 0


def test_material_legend_uses_visible_ids_and_native_palette():
    from aleathor.viewer3d.legend import (
        material_color, material_legend_html, visible_material_ids)

    class Material:
        name = "Steel"

    class Model:
        @staticmethod
        def get_material(material_id):
            assert material_id == 7
            return Material()

    result = {"material_ids": np.array([[0, 7], [7, -1]])}
    assert visible_material_ids(result) == [7]
    assert material_color(7) == (231, 138, 195)
    html = material_legend_html(Model(), [7])
    assert "M7 · Steel" in html
    assert "background:rgb(" in html


def test_model_render_3d_passes_the_shared_mapper_palette_to_native():
    from types import SimpleNamespace

    from aleathor.model import Model
    from aleathor.colors import model_color_mapper

    class Native:
        def __init__(self):
            self.kwargs = None

        def render_3d(self, **kwargs):
            self.kwargs = kwargs
            return {"rgb": np.zeros((1, 1, 3), dtype=np.uint8)}

    fake = SimpleNamespace(
        _sys=Native(), materials=[SimpleNamespace(id=2), SimpleNamespace(id=7)])
    fake._ensure_query_caches = lambda: None
    result = Model.render_3d(fake, color_by="material")
    mapper = model_color_mapper(fake)

    assert result["rgb"].shape == (1, 1, 3)
    assert fake._sys.kwargs["custom_colors"] == mapper.native_colors(
        "material", [2, 7])


def test_native_xray_opacity_scale_is_exposed(simple_model):
    camera = {
        "width": 32,
        "height": 24,
        "eye": (7, -7, 5),
        "target": (0, 0, 0),
        "mode": "xray",
    }
    transparent = simple_model.render_3d(
        **camera, xray_density_scale=0.0)["rgb"]
    visible = simple_model.render_3d(
        **camera, xray_density_scale=0.1)["rgb"]

    assert np.unique(transparent.reshape(-1, 3), axis=0).shape[0] == 1
    assert not np.array_equal(visible, transparent)


def test_native_solid_render_accepts_clip_planes(simple_model):
    camera = {
        "width": 32,
        "height": 24,
        "eye": (7, -7, 5),
        "target": (0, 0, 0),
        "auxiliary": True,
    }
    visible = simple_model.render_3d(**camera)
    clipped = simple_model.render_3d(
        **camera, clips=((1.0, 0.0, 0.0, -100.0),))

    assert np.count_nonzero(visible["cell_ids"] >= 0) > 0
    assert np.count_nonzero(clipped["cell_ids"] >= 0) == 0
    clipped_xray = simple_model.render_3d(
        **camera, mode="xray", clips=((1.0, 0.0, 0.0, -100.0),))
    assert np.unique(clipped_xray["rgb"].reshape(-1, 3), axis=0).shape[0] == 1
    with pytest.raises(ValueError, match="normal non-zero"):
        simple_model.render_3d(**camera, clips=((0.0, 0.0, 0.0, 1.0),))


def test_panel3d_viewer_loads_extension_and_uses_image_pane(monkeypatch):
    import panel as pn

    from aleathor.viewer3d.panel import (
        CONTROL_WIDTH, IMAGE_MARGIN, Panel3DViewer, SIDEBAR_WIDTH)
    from aleathor.viewer3d import Viewer3D

    class Analysis:
        @staticmethod
        def bounding_sphere():
            return (0.0, 0.0, 0.0, 5.0)

    class Model:
        analysis = Analysis()

        @staticmethod
        def render_3d(**kwargs):
            shape = (kwargs["height"], kwargs["width"])
            material_ids = np.zeros(shape, dtype=np.int32)
            material_ids[:, :shape[1] // 2] = 3
            return {
                "rgb": np.zeros((*shape, 3), dtype=np.uint8),
                "material_ids": material_ids,
                "cell_ids": np.full(shape, 42, dtype=np.int32),
                "depth": np.full(shape, 2.0, dtype=np.float32),
                "normals": np.dstack((
                    np.ones(shape), np.zeros(shape), np.zeros(shape))),
            }

        @staticmethod
        def get_material(material_id):
            raise KeyError(material_id)

        @staticmethod
        def cell_path_at(*_point):
            return _hierarchical_cells(material=3)

    viewer = Viewer3D(Model(), width=20, height=10)
    extension_calls = []
    monkeypatch.setattr(pn, "extension", lambda **kwargs: extension_calls.append(kwargs))
    component = viewer.show()

    assert extension_calls == [{}]
    assert isinstance(component, Panel3DViewer)
    from aleathor.viewer3d.panel import InspectablePNG

    assert isinstance(component.image, InspectablePNG)
    assert isinstance(component.eye_x, pn.widgets.FloatInput)
    assert isinstance(component.target_y, pn.widgets.FloatInput)
    assert isinstance(component.up_z, pn.widgets.FloatInput)
    assert isinstance(component.rendering, pn.indicators.LoadingSpinner)
    assert not hasattr(component, "shadows")
    assert not hasattr(component, "edges")
    assert component.rendering.value is False
    assert component.sidebar.width == SIDEBAR_WIDTH == 270
    assert component.sidebar.sizing_mode == "fixed"
    assert component.viewport.min_width == 0
    assert component.width.width == CONTROL_WIDTH == 238
    for name, values in {
        "eye": (300.0, -400.0, -500.0),
        "target": (1000.0, 0.0, 0.0),
        "up": (0.0, 0.0, 1.0),
    }.items():
        for axis, value in zip("xyz", values):
            getattr(component, f"{name}_{axis}").value = value
    component._apply_widgets()
    request = viewer.state.render_kwargs()
    assert request["eye"] == (300.0, -400.0, -500.0)
    assert request["target"] == (1000.0, 0.0, 0.0)
    assert request["up"] == (0.0, 0.0, 1.0)
    assert viewer.state.fov == 45.0
    assert request["mode"] == "solid"
    assert request["color_by"] == "material"
    assert request["ortho_height"] == 0.0
    assert request["shadows"] is False
    assert request["edges"] is False
    component.clip_enabled.value = True
    component.clip_axis.value = "+Z"
    component.clip_point_z.value = 3.0
    component._apply_widgets()
    assert viewer.state.render_kwargs()["clips"] == ((0.0, 0.0, 1.0, -3.0),)
    component._flip_clip()
    component._apply_widgets()
    assert viewer.state.render_kwargs()["clips"] == ((0.0, 0.0, -1.0, 3.0),)
    assert component.image.width == 20
    assert component.image.height == 10
    assert component.image.margin == IMAGE_MARGIN == 12
    assert component.legend_title.object == "**Visible materials (1)**"
    assert "M3" in component.legend.object
    component.image.click_x = 2
    component.image.click_y = 3
    component._inspect_click()
    assert "**Cell:** <span" in component.inspection.object
    assert "`42`" in component.inspection.object
    assert "**Material:** <span" in component.inspection.object
    assert "`3`" in component.inspection.object
    assert "**Universe:**" in component.inspection.object
    assert "`7`" in component.inspection.object
    assert "**Path:** C10 → C42" in component.inspection.object
    assert "**Rendered cell:** `42`" not in component.inspection.object
    assert "**Point:**" in component.inspection.object

    original_render = viewer.render

    def render_while_busy():
        assert component.rendering.value is True
        assert component.rendering.label == "Rendering..."
        assert component.status.object == ""
        assert component.render_button.disabled is True
        assert component.fit_button.disabled is True
        return original_render()

    viewer.render = render_while_busy
    component._render()
    assert component.rendering.value is False
    assert component.rendering.label == ""
    assert component.render_button.disabled is False
    assert component.fit_button.disabled is False
    assert component.status.object == ""
    # Panel defers widget-to-Bokeh conversion until display time. Building the
    # root catches invalid widget parameter types that construction alone does
    # not validate.
    assert component.__panel__().get_root() is not None
    assert viewer.show() is component
    viewer.close()


def test_panel3d_viewer_selects_live_notebook_comms():
    from aleathor.viewer3d.panel import _extension_options

    class Context:
        panel_notebook_comms = "vscode"

    assert _extension_options(Context()) == {"comms": "vscode"}
