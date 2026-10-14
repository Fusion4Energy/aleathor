# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the lightweight Panel 3D viewer."""

import numpy as np
import pytest
from io import BytesIO
from types import SimpleNamespace



def _two_sphere_render_model():
    import aleathor as ath

    model = ath.Model("filtered 3D")
    front = ath.Sphere(-2, 0, 0, 1)
    back = ath.Sphere(2, 0, 0, 1)
    model.add_cell(region=-front, material=1, density=1.0)
    model.add_cell(region=-back, material=2, density=2.0)
    return model


def test_native_3d_cell_and_material_filters_reveal_geometry_behind():
    model = _two_sphere_render_model()
    camera = dict(width=9, height=9, eye=(-7, 0, 0), target=(0, 0, 0),
                  up=(0, 0, 1), auxiliary=True)
    unfiltered = model.render_3d(**camera)
    assert unfiltered["cell_ids"][4, 4] == 1
    assert unfiltered["material_ids"][4, 4] == 1

    hidden_cell = model.render_3d(
        **camera, cell_filter_mode="exclude", cell_ids=(1,))
    assert hidden_cell["cell_ids"][4, 4] == 2
    assert hidden_cell["material_ids"][4, 4] == 2

    only_back_material = model.render_3d(
        **camera, material_filter_mode="include", material_ids=(2,))
    np.testing.assert_array_equal(
        only_back_material["cell_ids"], hidden_cell["cell_ids"])
    only_dense = model.render_3d(**camera, density_min=1.5)
    assert only_dense["cell_ids"][4, 4] == 2
    only_light = model.render_3d(**camera, density_max=1.5)
    assert only_light["cell_ids"][4, 4] == 1
    hidden_with_shadows = model.render_3d(
        **camera, shadows=True, cell_filter_mode="exclude", cell_ids=(1,))
    np.testing.assert_array_equal(
        hidden_with_shadows["rgb"][4, 4], hidden_cell["rgb"][4, 4])
    hidden_aa = model.render_3d(
        **camera, aa_samples=2,
        cell_filter_mode="exclude", cell_ids=(1,))
    assert hidden_aa["cell_ids"][4, 4] == 2

    empty = model.render_3d(
        **camera, cell_filter_mode="include", cell_ids=())
    assert not (empty["cell_ids"] >= 0).any()
    with pytest.raises(ValueError, match="material_filter_mode"):
        model.render_3d(**camera, material_filter_mode="some")
    with pytest.raises(TypeError, match="integers"):
        model.render_3d(**camera, cell_filter_mode="include", cell_ids=(True,))
    with pytest.raises(TypeError, match="integers"):
        model.render_3d(**camera, material_filter_mode="include",
                        material_ids=("1",))
    with pytest.raises(ValueError, match="density bounds"):
        model.render_3d(**camera, density_min=2.0, density_max=1.0)


def test_native_3d_or_clipping_retains_union_and_default_is_and():
    import aleathor as ath

    model = ath.Model("OR clipping")
    model.add_cell(region=-ath.Sphere(0, 0, 0, 3), material=1, density=1)
    camera = dict(width=9, height=9, eye=(-7, 0, 0), target=(0, 0, 0),
                  up=(0, 0, 1), auxiliary=True)
    clips = ((1, 0, 0, -1), (-1, 0, 0, -1))  # x >= 1 OR x <= -1
    default_and = model.render_3d(**camera, clips=clips)
    explicit_and = model.render_3d(**camera, clips=clips, clip_mode="and")
    union = model.render_3d(**camera, clips=clips, clip_mode="or")
    np.testing.assert_array_equal(default_and["rgb"], explicit_and["rgb"])
    assert default_and["cell_ids"][4, 4] == -1
    assert union["cell_ids"][4, 4] == 1
    assert union["depth"][4, 4] == pytest.approx(4.0, abs=1e-4)

    no_planes_or = model.render_3d(**camera, clips=(), clip_mode="or")
    no_planes_and = model.render_3d(**camera)
    np.testing.assert_array_equal(no_planes_or["rgb"], no_planes_and["rgb"])
    with pytest.raises(ValueError, match="clip_mode"):
        model.render_3d(**camera, clip_mode="xor")


@pytest.mark.parametrize("factory_name", ["Viewer3D", "viewer3d"])
def test_viewer3d_default_density_cutoff_can_be_overridden(factory_name):
    import aleathor as ath

    model = _two_sphere_render_model()
    model.cells[1].density = 0.001
    factory = getattr(ath, factory_name)
    camera = dict(width=9, height=9, eye=(-7, 0, 0), target=(0, 0, 0))

    viewer = factory(model, **camera)
    assert viewer.render()["cell_ids"][4, 4] == 2
    for minimum in (0, None, 0.0005):
        assert factory(model, **camera, density_min=minimum).render()["cell_ids"][4, 4] == 1
    assert viewer.set_filters(density_min=0)["cell_ids"][4, 4] == 1
    viewer.set_filters(density_min=0.00129)
    assert viewer.clear_filters()["cell_ids"][4, 4] == 1

    # The default is inclusive, so a cell exactly at the cutoff remains visible.
    model.cells[1].density = 0.00129
    assert factory(model, **camera).render()["cell_ids"][4, 4] == 1


def test_viewer3d_state_normalizes_filters_and_clip_mode():
    from aleathor.viewer3d import Viewer3DState

    assert Viewer3DState().render_kwargs()["density_min"] == 0.00129
    kwargs = Viewer3DState(
        clip_mode="OR", material_filter_mode="include",
        material_ids=(7, 2, 7), cell_filter_mode="exclude",
        cell_ids=(10, 3), density_min=0.5, density_max=8).render_kwargs()
    assert kwargs["clip_mode"] == "or"
    assert kwargs["material_ids"] == (2, 7)
    assert kwargs["cell_ids"] == (3, 10)
    assert kwargs["density_min"] == 0.5
    assert kwargs["density_max"] == 8.0
    with pytest.raises(ValueError, match="clip_mode"):
        Viewer3DState(clip_mode="xor").render_kwargs()
    with pytest.raises(ValueError, match="integers"):
        Viewer3DState(cell_ids=(True,)).render_kwargs()
    with pytest.raises(ValueError, match="must not exceed"):
        Viewer3DState(density_min=2, density_max=1).render_kwargs()
    with pytest.raises(ValueError, match="non-negative"):
        Viewer3DState(density_min=-1).render_kwargs()


def test_failed_viewer3d_render_preserves_frame_camera_for_inspection():
    import aleathor as ath

    model = _two_sphere_render_model()
    viewer = ath.viewer3d(
        model, width=9, height=9, eye=(-7, 0, 0), target=(0, 0, 0))
    viewer.render()
    original = viewer.inspect_pixel(4, 4)["point"]
    viewer.state.eye = (-70, 0, 0)
    viewer.state.clip_mode = "invalid"
    with pytest.raises(ValueError):
        viewer.render()
    assert viewer.inspect_pixel(4, 4)["point"] == original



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
        "clip_planes", "clip_mode", "material_filter_mode", "material_ids",
        "cell_filter_mode", "cell_ids", "density_min", "density_max",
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
    assert hit["path"] == []
    assert hit["ownership_ambiguous"] is True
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
        CONTROL_WIDTH, IMAGE_MARGIN, Panel3DViewer, SIDEBAR_WIDTH,
        VIEWPORT_WIDTH, VIEWPORT_HEIGHT, ORIENTATION_GUTTER)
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
    assert isinstance(component.export_button, pn.widgets.FileDownload)
    assert component.export_button.filename == "aleathor-3d.png"
    assert isinstance(component.eye_x, pn.widgets.FloatInput)
    assert isinstance(component.target_y, pn.widgets.FloatInput)
    assert component.density_min.value == 0.00129
    component.density_min.value = 0
    component._apply_widgets()
    assert viewer.state.render_kwargs()["density_min"] == 0
    assert isinstance(component.up_z, pn.widgets.FloatInput)
    assert isinstance(component.rendering, pn.indicators.LoadingSpinner)
    assert not hasattr(component, "shadows")
    assert not hasattr(component, "edges")
    assert component.rendering.value is False
    assert component.sidebar.width == SIDEBAR_WIDTH == 270
    assert component.sidebar.sizing_mode == "fixed"
    assert isinstance(component.controls, pn.Accordion)
    assert component.controls.active == [0]
    assert component.controls.toggle is True
    assert component.controls._names == [
        "Camera", "Image", "Visibility filters", "Clipping"]
    assert component.viewport.min_width == 0
    assert component.width.sizing_mode == "stretch_width"
    assert component.width.min_width == 0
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
    component._add_clip()
    component.clip_enabled.value = True
    component.clip_axis.value = "+X"
    component.clip_point_x.value = 2.0
    component.clip_mode.value = "or"
    component.material_filter_mode.value = "exclude"
    component.material_ids.value = "3, 7 3"
    component.cell_filter_mode.value = "include"
    component.cell_ids.value = "42"
    component.density_min.value = 0.5
    component.density_max.value = 12.0
    component._apply_widgets()
    filtered = viewer.state.render_kwargs()
    assert filtered["clip_mode"] == "or"
    assert len(filtered["clips"]) == 2
    assert filtered["material_ids"] == (3, 7)
    assert filtered["cell_ids"] == (42,)
    assert filtered["density_min"] == 0.5
    assert filtered["density_max"] == 12.0
    component._clear_filters()
    assert component.density_min.value is None
    assert component.density_max.value is None
    component._remove_clip()
    component._apply_widgets()
    assert len(viewer.state.render_kwargs()["clips"]) == 1
    assert (component.image.width, component.image.height) == (
        VIEWPORT_WIDTH + ORIENTATION_GUTTER, VIEWPORT_HEIGHT) == (760, 480)
    assert (component.image.display_width, component.image.display_height) == (
        640, 320)
    assert component.image.margin == IMAGE_MARGIN == 12
    exported = component._download_current_png()
    assert isinstance(exported, BytesIO)
    assert exported.read(8) == b"\x89PNG\r\n\x1a\n"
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
    # Resolution changes the source frame and exported PNG, while the
    # notebook viewport keeps its original size and the image fits inside it.
    component.width.value = 40
    component.height.value = 40
    component._render()
    assert viewer.last_result["rgb"].shape == (40, 40, 3)
    assert (component.image.width, component.image.height) == (760, 480)
    assert (component.image.frame_width, component.image.frame_height) == (640, 480)
    assert (component.image.display_width, component.image.display_height) == (480, 480)
    assert (component.image.image_width, component.image.image_height) == (40, 40)
    from PIL import Image
    small_export = np.asarray(Image.open(component._download_current_png()).convert("RGB"))
    assert small_export.shape == (120, 160, 3)
    assert np.array_equal(small_export[40:80, :40], viewer.last_result["rgb"])
    # Panel defers widget-to-Bokeh conversion until display time. Building the
    # root catches invalid widget parameter types that construction alone does
    # not validate.
    assert component.__panel__().get_root() is not None
    assert viewer.show() is component
    viewer.close()


def test_3d_orientation_marker_follows_camera_and_is_exported():
    from PIL import Image
    from aleathor.viewer3d.panel import _camera_orientation, _png_buffer

    state = SimpleNamespace(
        eye=(0.0, -10.0, 0.0), target=(0.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0))
    orientation = _camera_orientation(state)
    assert orientation["x"] == pytest.approx((85.0, 50.0))
    assert orientation["y"] == pytest.approx((50.0, 50.0))
    assert orientation["z"] == pytest.approx((50.0, 15.0))

    white = np.full((480, 640, 3), 255, dtype=np.uint8)
    output = Image.open(_png_buffer(white, orientation)).convert("RGB")
    assert output.size == (760, 480)
    # Export preserves every scene pixel and places the marker in a new gutter.
    assert np.all(np.asarray(output)[:, :640] == 255)
    assert np.any(np.asarray(output)[:, 640:] != 255)


def test_panel3d_viewer_selects_live_notebook_comms():
    from aleathor.viewer3d.panel import _extension_options

    class Context:
        panel_notebook_comms = "vscode"

    assert _extension_options(Context()) == {"comms": "vscode"}
