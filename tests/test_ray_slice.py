# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Compact native ray-slice integration tests."""

import pytest


def test_compact_ray_slice_returns_csr_intervals(simple_model):
    import aleathor as ath

    result = ath.trace_ray_slice(
        simple_model, ath.SlicePlane.from_axis("z", 0.0),
        (-10.0, 10.0, -10.0, 10.0), n_rays=12)

    assert result.row_count == 12
    assert result.row_offsets.shape == (13,)
    assert result.row_offsets[0] == 0
    assert result.row_offsets[-1] == result.segment_count
    assert result.u_enter.shape == result.u_exit.shape == result.cell_ids.shape
    assert (result.u_enter >= -10.0).all()
    assert (result.u_exit <= 10.0).all()
    assert (result.u_exit >= result.u_enter).all()
    assert result.display_values("cell").shape == (result.segment_count,)
    assert result.display_values("universe").shape == (result.segment_count,)
    assert result.display_values("importance").shape == (result.segment_count,)


def test_compact_ray_slice_axis_y_preserves_public_uv_convention(simple_model):
    import aleathor as ath

    result = ath.trace_ray_slice(
        simple_model, ath.SlicePlane.from_axis("y", 0.0),
        (-10.0, 10.0, -10.0, 10.0), n_rays=6)

    assert result.plane.to_world(2.0, 3.0) == (2.0, 0.0, 3.0)
    assert result.row_v_centers[0] == pytest.approx(-10.0 + 20.0 / 12.0)
    assert result.row_height == pytest.approx(20.0 / 6.0)


def test_compact_ray_slice_supports_arbitrary_plane(simple_model):
    import aleathor as ath

    plane = ath.SlicePlane.from_arbitrary(
        (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.0, 0.0, 1.0))
    result = ath.trace_ray_slice(
        simple_model, plane, (-10.0, 10.0, -10.0, 10.0), n_rays=8)

    assert result.segment_count > 0
    assert result.plane is plane


def test_compact_ray_slice_can_return_full_path_csr(simple_model):
    import aleathor as ath

    result = ath.trace_ray_slice(
        simple_model, ath.SlicePlane.from_axis("x", 0.0),
        (-10.0, 10.0, -10.0, 10.0), n_rays=5, include_paths=True)

    assert result.segment_path_offsets is not None
    assert result.path_cell_ids is not None
    assert result.path_lattice_origins is not None
    assert result.segment_path_offsets.shape == (result.segment_count + 1,)
    assert result.path_lattice_origins.shape == (result.path_cell_ids.size, 3)


def test_compact_ray_slice_rejects_too_small_segment_budget(simple_model):
    import aleathor as ath

    with pytest.raises(RuntimeError, match="segment limit"):
        ath.trace_ray_slice(
            simple_model, ath.SlicePlane.from_axis("z", 0.0),
            (-10.0, 10.0, -10.0, 10.0), n_rays=10, max_segments=1)


def test_compact_ray_slice_filters_cached_intervals(simple_model):
    import aleathor as ath

    result = ath.trace_ray_slice(
        simple_model, ath.SlicePlane.from_axis("z", 0.0),
        (-10.0, 10.0, -10.0, 10.0), n_rays=8)

    include = result.filter_mask("material", [1], action="include")
    exclude = result.filter_mask("material", [1], action="exclude")
    assert include.shape == (result.segment_count,)
    assert (include == ~exclude).all()


def test_compact_ray_slice_fast_bidirectional_validation_returns_forward_render():
    import aleathor as ath

    model = ath.Model()
    model.add_cell(ath.Sphere(0, 0, 0, radius=3).interior(), material=1, density=1.0)
    result = ath.validate_ray_slice(
        model, ath.SlicePlane.from_axis("z", 0.0),
        (-5.0, 5.0, -2.0, 2.0), n_rays=3)

    assert result.render.row_count == 3
    assert result.render.segment_count > 0
    assert result.row_offsets.shape == (4,)
    assert result.row_offsets[-1] == result.interval_count
    assert result.interval_count == 0


def test_viewer_ray_method_reuses_shared_render_pipeline(simple_model):
    import aleathor as ath

    viewer = ath.viewer(
        simple_model, render_method="ray", ray_rows=9,
        pixel_size=(24, 16), color_by="importance")
    result = viewer.render()

    assert result.image_rgba.shape == (9, 24, 4)
    assert result.stats.resolution == (24, 9)
    assert result.grid_ref is not None
