# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Compact native ray-slice integration tests."""

import pytest
import numpy as np


@pytest.mark.parametrize("n_rays", [1, 3, 17, 32])
def test_ray_batch_matches_individual_rows_with_full_paths(simple_model, n_rays):
    """Scheduling must not reorder rays, segments, owners or full paths."""
    from dataclasses import fields
    import aleathor as ath

    plane = ath.SlicePlane.from_axis("z", 0.0)
    bounds = (-12.0, 12.0, -n_rays / 2, n_rays / 2)
    batch = ath.trace_ray_slice(
        simple_model, plane, bounds, n_rays=n_rays, include_paths=True)
    rows = [
        ath.trace_ray_slice(
            simple_model, plane, (bounds[0], bounds[1], v - 0.5, v + 0.5),
            n_rays=1, include_paths=True)
        for v in batch.row_v_centers
    ]
    for field in fields(batch):
        actual = getattr(batch, field.name)
        if not isinstance(actual, np.ndarray):
            continue
        parts = [getattr(row, field.name) for row in rows]
        if field.name in ("row_offsets", "segment_path_offsets"):
            expected = np.concatenate(([0], np.cumsum(
                np.concatenate([np.diff(part) for part in parts]))))
        else:
            expected = np.concatenate(parts)
        if np.issubdtype(actual.dtype, np.floating):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12,
                                       err_msg=field.name)
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=field.name)


@pytest.mark.parametrize("limit, message", [
    ("max_segments", "segment limit"),
    ("max_path_entries", "path"),
    ("max_output_bytes", "output"),
])
def test_ray_batch_recovers_after_budget_failure(simple_model, limit, message):
    """A failed dynamic batch must leave the next batch usable."""
    from dataclasses import fields
    import aleathor as ath

    plane = ath.SlicePlane.from_axis("z", 0.0)
    kwargs = dict(n_rays=32, include_paths=True)
    bounds = (-12.0, 12.0, -8.0, 8.0)
    expected = ath.trace_ray_slice(simple_model, plane, bounds, **kwargs)
    for _ in range(3):
        with pytest.raises(RuntimeError, match=message):
            ath.trace_ray_slice(simple_model, plane, bounds,
                                **kwargs, **{limit: 1})
        actual = ath.trace_ray_slice(simple_model, plane, bounds, **kwargs)
        for field in fields(expected):
            array = getattr(expected, field.name)
            if isinstance(array, np.ndarray):
                np.testing.assert_array_equal(
                    getattr(actual, field.name), array, err_msg=field.name)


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


def test_native_ray_slice_grid_matches_compact_reference_and_owns_buffers(simple_model):
    import aleathor as ath
    from aleathor.viewer.ray_slice import trace_ray_slice_grid
    from aleathor.viewer.render import ray_slice_grid

    plane = ath.SlicePlane.from_axis("z", 0.0)
    bounds = (-10.0, 10.0, -8.0, 8.0)
    compact = ath.trace_ray_slice(simple_model, plane, bounds, n_rays=7)
    reference = ray_slice_grid(compact, 11)
    native = trace_ray_slice_grid(simple_model, plane, bounds, nu=11, nv=7)

    for name in ("cell_ids", "material_ids", "densities", "universe_ids",
                 "fill_universe_ids", "importances", "errors"):
        np.testing.assert_array_equal(native[name], reference[name])

    later = trace_ray_slice_grid(simple_model, plane, bounds, nu=11, nv=7)
    assert native["cell_ids"].ctypes.data != later["cell_ids"].ctypes.data
    np.testing.assert_array_equal(native["cell_ids"], reference["cell_ids"])


def test_cell_importance_lookup_is_cached_and_invalidated(simple_model):
    from aleathor.viewer.ray_slice import _cell_importances

    cell_ids = np.array([[1, 2, -1], [2, 1, 1]], dtype=np.int32)
    first = _cell_importances(simple_model, cell_ids)
    cached = simple_model._importance_lookup_cache
    second = _cell_importances(simple_model, cell_ids)

    assert simple_model._importance_lookup_cache is cached
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])

    simple_model.get_cell(1).importance["neutron"] = 0.25
    updated = _cell_importances(simple_model, cell_ids)
    assert simple_model._importance_lookup_cache is not cached
    np.testing.assert_array_equal(updated, [[0.25, 1.0, 0.0], [1.0, 0.25, 0.25]])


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


def test_ray_slice_validation_can_return_directional_boundary_provenance(simple_model):
    import aleathor as ath

    result = ath.validate_ray_slice(
        simple_model, ath.SlicePlane.from_axis("z", 0.0),
        (-10.0, 10.0, -10.0, 10.0), n_rays=5,
        include_agreements=True, include_provenance=True)

    assert result.used_directional_cache
    assert result.u_enter_forward_surface_ids is not None
    assert result.u_enter_reverse_surface_ids is not None
    assert result.u_exit_forward_surface_ids is not None
    assert result.u_exit_reverse_surface_ids is not None
    assert result.u_enter_provenance_flags is not None
    assert result.u_exit_provenance_flags is not None
    assert result.u_enter_provenance_flags.shape == (result.interval_count,)
    assert result.u_exit_provenance_flags.shape == (result.interval_count,)


def test_unified_ray_queries_are_exposed(simple_model):
    system = simple_model._sys

    visible = system.ray_first_visible(
        -20, 0, 0, 1, 0, 0, t_max=50,
        include_surface=True, include_normal=True)
    assert visible is not None
    assert visible["cell_id"] == 2
    assert visible["material_id"] == 2
    assert visible["surface_id"] >= 0
    assert len(visible["normal"]) == 3

    events = system.ray_boundary_events(
        -20, 0, 0, 1, 0, 0, t_max=50,
        include_primitive_id=True, include_normal=True)
    assert len(events) >= 4
    assert events == sorted(events, key=lambda event: event["t"])
    assert {"t", "kind", "surface_id", "cell_before", "cell_after"} <= events[0].keys()
    assert "primitive_id" in events[0]
    assert len(events[0]["normal"]) == 3

    occurrence_events = system.ray_boundary_events(
        -20, 0, 0, 1, 0, 0, t_max=50,
        include_occurrence_provenance=True)
    active = [event for event in occurrence_events
              if event["provenance_flags"] & 1]
    assert active
    assert all(event["active_occurrence_key"] != 0 for event in active)
    assert all(len(event["local_point"]) == 3 for event in active)
    assert all(len(event["local_direction"]) == 3 for event in active)
    assert all(event["local_surface_ids"] for event in active)
    with pytest.raises(RuntimeError, match="output limit"):
        system.ray_boundary_events(
            -20, 0, 0, 1, 0, 0, t_max=50, max_events=1,
            include_occurrence_provenance=True)


def test_native_3d_renderer_returns_rgb_and_auxiliary_buffers(simple_model):
    result = simple_model.render_3d(
        width=48, height=32, auxiliary=True, aa_samples=1)

    assert result["rgb"].shape == (32, 48, 3)
    assert result["rgb"].dtype.name == "uint8"
    assert result["depth"].shape == (32, 48)
    assert result["cell_ids"].shape == (32, 48)
    assert result["material_ids"].shape == (32, 48)
    assert result["normals"].shape == (32, 48, 3)


def test_viewer_ray_method_reuses_shared_render_pipeline(simple_model):
    import aleathor as ath

    viewer = ath.viewer(
        simple_model, render_method="ray", ray_rows=9,
        pixel_size=(24, 16), color_by="importance")
    result = viewer.render()

    assert result.image_rgba.shape == (9, 24, 4)
    assert result.stats.resolution == (24, 9)
    assert result.grid_ref is not None


# ---------------------------------------------------------------------------
# Complete-coverage slice validation
# ---------------------------------------------------------------------------

@pytest.fixture
def slice_gap_model():
    """Core and outer shell with an unowned band between radius 2 and 4."""
    import aleathor as ath

    m = ath.Model("slice gap")
    s2 = ath.Sphere(0, 0, 0, radius=2.0)
    s4 = ath.Sphere(0, 0, 0, radius=4.0)
    s6 = ath.Sphere(0, 0, 0, radius=6.0)
    m.add_cell(region=-s2, material=1, density=1.0, name="core")
    m.add_cell(region=-s6 & +s4, material=2, density=1.0, name="shell")
    return m


def test_coverage_check_finds_gaps_the_bidirectional_check_cannot(slice_gap_model):
    """Both trace directions agree on the same incomplete ownership, so only
    the coverage sweep classifies the unowned band."""
    import aleathor as ath
    from aleathor.viewer.ray_slice import RAY_SLICE_DIAG_COVERAGE_GAP

    plane = ath.SlicePlane.from_axis("z", 0.0)
    bounds = (-8.0, 8.0, -8.0, 8.0)

    bidirectional = ath.validate_ray_slice(
        slice_gap_model, plane, bounds, n_rays=16)
    coverage = ath.validate_ray_slice(
        slice_gap_model, plane, bounds, n_rays=16,
        bidirectional=False, coverage=True, coverage_domain=(-5.0, 5.0))

    assert not bidirectional.has_coverage
    assert coverage.has_coverage
    assert coverage.coverage_findings().size > 0
    assert (coverage.flags & RAY_SLICE_DIAG_COVERAGE_GAP).any()


def test_coverage_owner_counts_accompany_coverage_intervals(slice_gap_model):
    import aleathor as ath

    result = ath.validate_ray_slice(
        slice_gap_model, ath.SlicePlane.from_axis("z", 0.0),
        (-8.0, 8.0, -8.0, 8.0), n_rays=8, coverage=True,
        coverage_domain=(-5.0, 5.0))

    assert result.coverage_owner_counts is not None
    assert result.coverage_owner_counts.shape == (result.interval_count,)
    assert result.refinement_status == "not_requested"
    assert result.refinement_converged


def test_coverage_requires_exactly_one_unowned_space_policy(simple_model):
    import aleathor as ath

    plane = ath.SlicePlane.from_axis("z", 0.0)
    bounds = (-8.0, 8.0, -8.0, 8.0)
    with pytest.raises(ValueError):
        ath.validate_ray_slice(simple_model, plane, bounds, n_rays=4, coverage=True)
    with pytest.raises(ValueError):
        ath.validate_ray_slice(simple_model, plane, bounds, n_rays=4, coverage=True,
                               coverage_domain=(-5.0, 5.0),
                               coverage_unowned_is_exterior=True)
    with pytest.raises(ValueError):
        ath.validate_ray_slice(simple_model, plane, bounds, n_rays=4,
                               bidirectional=False)


def test_uniform_exterior_policy_never_reports_gaps(slice_gap_model):
    import aleathor as ath
    from aleathor.viewer.ray_slice import RAY_SLICE_DIAG_COVERAGE_GAP

    result = ath.validate_ray_slice(
        slice_gap_model, ath.SlicePlane.from_axis("z", 0.0),
        (-8.0, 8.0, -8.0, 8.0), n_rays=8, coverage=True,
        coverage_unowned_is_exterior=True)

    assert not (result.flags & RAY_SLICE_DIAG_COVERAGE_GAP).any()


def test_adaptive_refinement_publishes_extra_rows_with_provenance(slice_gap_model):
    """Refined rows are published between the requested ones, so a published
    row index is no longer a requested row index."""
    import aleathor as ath

    result = ath.validate_ray_slice(
        slice_gap_model, ath.SlicePlane.from_axis("z", 0.0),
        (-8.0, 8.0, -8.0, 8.0), n_rays=8, coverage=True,
        coverage_domain=(-5.0, 5.0), refinement_depth=2)

    assert result.is_adaptive
    assert result.row_count > 8
    assert result.row_count == result.render.row_count + \
        int((result.row_base_indices < 0).sum())
    assert result.row_offsets.shape == (result.row_count + 1,)
    assert result.row_transverse_coordinates.shape == (result.row_count,)
    # Rows are ordered by direction ordinal, then transverse coordinate.
    assert (np.diff(result.row_transverse_coordinates) > 0).all()
    # A refined row carries coverage evidence only, so it has no base row.
    assert (result.row_base_indices == -1).any()


def test_refinement_status_reports_an_unconverged_sample(slice_gap_model):
    import aleathor as ath

    result = ath.validate_ray_slice(
        slice_gap_model, ath.SlicePlane.from_axis("z", 0.0),
        (-8.0, 8.0, -8.0, 8.0), n_rays=8, coverage=True,
        coverage_domain=(-5.0, 5.0), refinement_depth=1, max_coverage_rows=10)

    assert not result.refinement_converged
    assert result.refinement_status in ("max_depth", "max_rows", "min_spacing")
