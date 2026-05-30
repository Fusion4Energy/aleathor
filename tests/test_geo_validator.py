# SPDX-FileCopyrightText: 2026 Giovanni MARIANO
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for the transport-style geometry validator (Python side).

These assert structured fields and counts, not rendered images.
"""

import pytest

import aleathor as ath


# ---------------------------------------------------------------------------
# Fixtures: synthetic geometries with known validation outcomes
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_model():
    """Concentric spheres, fully nested, no gaps or overlaps."""
    m = ath.Model("clean")
    a = ath.Sphere(0, 0, 0, radius=3.0)
    b = ath.Sphere(0, 0, 0, radius=6.0)
    m.add_cell(region=-a, material=1, density=1.0, name="core")
    m.add_cell(region=-b & +a, material=2, density=1.0, name="shell")
    return m


@pytest.fixture
def overlap_model():
    """Inner sphere cell not excluded from the outer sphere cell -> overlap."""
    m = ath.Model("overlap")
    big = ath.Sphere(0, 0, 0, radius=8.0)
    small = ath.Sphere(0, 0, 0, radius=3.0)
    m.add_cell(region=-big, material=1, density=1.0, name="big")
    m.add_cell(region=-small, material=2, density=2.0, name="small")
    return m


@pytest.fixture
def gap_model():
    """Core and outer shell with an undefined gap between them."""
    m = ath.Model("gap")
    s2 = ath.Sphere(0, 0, 0, radius=2.0)
    s4 = ath.Sphere(0, 0, 0, radius=4.0)
    s6 = ath.Sphere(0, 0, 0, radius=6.0)
    m.add_cell(region=-s2, material=1, density=1.0, name="core")
    m.add_cell(region=-s6 & +s4, material=2, density=1.0, name="shell")
    return m


# ---------------------------------------------------------------------------
# Return shape and types
# ---------------------------------------------------------------------------

def test_return_shape(clean_model):
    result = clean_model.analysis.validate_geometry(ray_count=200, seed=1)
    assert isinstance(result, ath.ValidationResult)
    # Stats keys present.
    for key in ("crossings_checked", "adjacency_hits", "exact_queries",
                "ambiguous_crossings", "truncated"):
        assert key in result.stats
    assert isinstance(result.errors, list)


def test_error_dict_fields(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=200, seed=1, allow_exterior_void=True)
    assert len(result) > 0
    err = result.errors[0]
    for key in ("type", "type_id", "previous_cell_id", "found_cell_id",
                "expected_neighbor_cell_id", "surface_id", "universe_depth",
                "crossing_point", "sample_point", "direction", "t", "offset",
                "flags", "flag_names"):
        assert key in err
    assert isinstance(err["crossing_point"], tuple) and len(err["crossing_point"]) == 3
    assert isinstance(err["sample_point"], tuple) and len(err["sample_point"]) == 3
    assert isinstance(err["direction"], tuple) and len(err["direction"]) == 3
    assert isinstance(err["flag_names"], list)
    assert err["type"] in ath.ValidationResult.ERROR_TYPES


# ---------------------------------------------------------------------------
# Error-type detection
# ---------------------------------------------------------------------------

def test_slice_event_provenance(overlap_model):
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    err = res.errors[0]
    assert err["source"] == "slice_curve"
    assert isinstance(err["curve_index"], int)
    assert isinstance(err["component_index"], int)
    assert isinstance(err["uv"], tuple) and len(err["uv"]) == 2
    # The overlap boundary is the r=3 sphere circle: uv lies on radius 3.
    import math
    assert math.isclose(math.hypot(*err["uv"]), 3.0, abs_tol=0.05)


def test_ray_event_provenance(overlap_model):
    res = overlap_model.analysis.validate_ray(
        (-20, 0, 0), (1, 0, 0), allow_exterior_void=True)
    err = res.errors[0]
    assert err["source"] == "ray"
    assert err["curve_index"] is None  # SIZE_MAX sentinel -> None


def test_clean_geometry_no_errors(clean_model):
    result = clean_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=True)
    assert len(result) == 0
    assert result.summary["total"] == 0
    assert not result


def test_overlap_detected(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=True)
    assert result.summary.get("overlap_after_crossing", 0) > 0


def test_undefined_detected(gap_model):
    # Without allowing exterior void, the gap (and exterior exits) report as
    # undefined_after_crossing.
    result = gap_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=False)
    assert result.summary.get("undefined_after_crossing", 0) > 0


def test_allow_exterior_void_suppresses_undefined(clean_model):
    strict_errors = clean_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=False)
    relaxed = clean_model.analysis.validate_geometry(
        ray_count=2000, seed=3, allow_exterior_void=True)
    assert len(strict_errors) > 0          # exterior exits flagged
    assert len(relaxed) == 0               # ... suppressed when void allowed


# ---------------------------------------------------------------------------
# Determinism and truncation
# ---------------------------------------------------------------------------

def test_deterministic_for_fixed_seed(gap_model):
    a = gap_model.analysis.validate_geometry(ray_count=1000, seed=42)
    b = gap_model.analysis.validate_geometry(ray_count=1000, seed=42)
    assert a.errors == b.errors
    assert a.stats == b.stats


def test_different_seed_changes_rays(clean_model):
    a = clean_model.analysis.validate_geometry(ray_count=1000, seed=1)
    b = clean_model.analysis.validate_geometry(ray_count=1000, seed=2)
    # Crossing geometry differs even if total counts happen to match.
    assert a.errors != b.errors


def test_max_errors_truncation(gap_model):
    result = gap_model.analysis.validate_geometry(
        ray_count=2000, seed=3, max_errors=5)
    assert result.truncated is True
    assert len(result) == 5


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------

def test_summary_and_filter(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=1000, seed=3, allow_exterior_void=True)
    summary = result.summary
    assert summary["total"] == len(result)
    assert sum(v for k, v in summary.items() if k != "total") == len(result)

    overlaps = result.filter(type="overlap_after_crossing")
    assert all(e["type"] == "overlap_after_crossing" for e in overlaps)
    assert len(overlaps) == summary.get("overlap_after_crossing", 0)

    grouped = result.by_type()
    assert set(grouped) <= set(ath.ValidationResult.ERROR_TYPES) | {"unknown"}


def test_iteration_and_len(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=500, seed=3, allow_exterior_void=True)
    assert len(list(result)) == len(result)


# ---------------------------------------------------------------------------
# Single-ray and slice entry points
# ---------------------------------------------------------------------------

def test_validate_ray_shape(overlap_model):
    result = overlap_model.analysis.validate_ray(
        (-20, 0, 0), (1, 0, 0), allow_exterior_void=True)
    assert isinstance(result, ath.ValidationResult)
    assert result.stats["crossings_checked"] > 0
    assert result.summary.get("overlap_after_crossing", 0) > 0


def test_validate_slice_shape(overlap_model):
    result = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    assert isinstance(result, ath.ValidationResult)
    assert result.summary.get("overlap_after_crossing", 0) > 0


def test_validate_slice_requires_bounds(clean_model):
    with pytest.raises(ValueError):
        clean_model.analysis.validate_slice(axis="z", value=0.0)


def test_validate_slice_rejects_axis_and_plane(clean_model):
    with pytest.raises(ValueError):
        clean_model.analysis.validate_slice(
            axis="z", value=0.0, origin=(0, 0, 0), normal=(0, 0, 1),
            bounds=(-10, 10, -10, 10))


# ---------------------------------------------------------------------------
# Plotting overlay (Matplotlib-gated)
# ---------------------------------------------------------------------------

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402


def _count_scatter(ax):
    from matplotlib.collections import PathCollection
    return sum(isinstance(c, PathCollection) for c in ax.collections)


def test_overlay_draws_markers(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=500, seed=3, allow_exterior_void=True)
    fig, ax = plt.subplots()
    ath.plot_validation_overlay(ax, result, axis="z", value=0.0, legend=True)
    assert _count_scatter(ax) >= 1
    plt.close(fig)


def test_overlay_accepts_raw_dict(overlap_model):
    result = overlap_model.analysis.validate_geometry(
        ray_count=500, seed=3, allow_exterior_void=True)
    fig, ax = plt.subplots()
    # Raw dict, not the wrapper.
    ath.plot_validation_overlay(ax, result.data, axis="z", value=0.0)
    assert _count_scatter(ax) >= 1
    plt.close(fig)


def test_error_layers_auto_full_uses_lines_not_pixels(gap_model):
    # In full mode with error_layers="auto", pixel error contours are
    # suppressed in favour of analytical error lines, so the two are not
    # double-drawn. "both" should draw at least as many line collections.
    fig_a, ax_a = plt.subplots()
    gap_model.plot(axis="z", value=0.0, bounds=(-7, 7, -7, 7),
                   error_mode="full", error_layers="auto", ax=ax_a)
    n_auto = len(ax_a.collections)
    plt.close(fig_a)

    fig_b, ax_b = plt.subplots()
    gap_model.plot(axis="z", value=0.0, bounds=(-7, 7, -7, 7),
                   error_mode="full", error_layers="both", ax=ax_b)
    n_both = len(ax_b.collections)
    plt.close(fig_b)

    assert n_both >= n_auto


def test_invalid_error_layers_rejected(clean_model):
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        clean_model.plot(axis="z", value=0.0, bounds=(-7, 7, -7, 7),
                         error_layers="nonsense", ax=ax)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 5: error_lines reconstructed from validator events
# ---------------------------------------------------------------------------

def test_validation_error_lines_shape(overlap_model):
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    lines = ath.validation_error_lines(res, axis="z", value=0.0)
    assert len(lines) >= 1
    for seg in lines:
        assert seg["curve_type"] == "polygon"
        assert seg["closed"] is False
        assert seg["type"] in ("overlap", "gap")
        assert len(seg["vertices"]) >= 2
        assert seg["t_start"] == 0.0
        assert seg["t_end"] == float(len(seg["vertices"]) - 1)


def test_validation_error_lines_ordered_along_curve(overlap_model):
    # With curve provenance, the overlap circle reconstructs as a single
    # polyline whose vertices walk the curve in order (constant radius 3).
    import math
    import numpy as np
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    lines = ath.validation_error_lines(res)
    assert len(lines) == 1
    verts = lines[0]["vertices"]
    radii = [math.hypot(*v) for v in verts]
    assert max(radii) - min(radii) < 0.1            # all on the same circle
    # Angles advance roughly monotonically (ordered), not random.
    angles = np.unwrap([math.atan2(v[1], v[0]) for v in verts])
    diffs = np.diff(angles)
    assert np.mean(diffs > 0) > 0.95                # nearly all steps forward


def test_validation_error_lines_gap_three_circles(gap_model):
    import math
    res = gap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-7, 7, -7, 7), allow_exterior_void=False)
    lines = ath.validation_error_lines(res)
    radii = sorted(round(sum(math.hypot(*v) for v in seg["vertices"])
                         / len(seg["vertices"])) for seg in lines)
    assert radii == [2, 4, 6]


def test_validation_error_lines_carry_ids(gap_model):
    res = gap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-7, 7, -7, 7), allow_exterior_void=False)
    lines = ath.validation_error_lines(res)
    assert lines
    for seg in lines:
        assert "surface_id" in seg and isinstance(seg["surface_id"], int)
        assert "primitive_id" in seg
        assert "curve_index" in seg and isinstance(seg["curve_index"], int)
    # Three boundary circles -> three distinct surfaces, and every tagged
    # surface_id must correspond to an actual slice event.
    line_surfaces = {seg["surface_id"] for seg in lines}
    event_surfaces = {e["surface_id"] for e in res.errors}
    assert len(line_surfaces) == 3
    assert line_surfaces <= event_surfaces


def test_validation_error_lines_overlap_kind(overlap_model):
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    lines = ath.validation_error_lines(res, axis="z", value=0.0)
    assert all(seg["type"] == "overlap" for seg in lines)


def test_validation_error_lines_gap_kind(gap_model):
    res = gap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-7, 7, -7, 7), allow_exterior_void=False)
    lines = ath.validation_error_lines(res, axis="z", value=0.0)
    assert len(lines) >= 1
    assert all(seg["type"] == "gap" for seg in lines)


def test_validation_error_lines_empty(clean_model):
    res = clean_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-8, 8, -8, 8), allow_exterior_void=True)
    assert ath.validation_error_lines(res, axis="z", value=0.0) == []


def test_validation_error_lines_accepts_raw_dict(overlap_model):
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    lines = ath.validation_error_lines(res.data, axis="z", value=0.0)
    assert len(lines) >= 1


def test_plot_error_source_validator_draws_lines(overlap_model):
    from matplotlib.collections import LineCollection
    fig, ax = plt.subplots()
    overlap_model.plot(axis="z", value=0.0, bounds=(-10, 10, -10, 10),
                       error_mode="full", error_layers="lines",
                       error_source="validator", ax=ax)
    assert any(isinstance(c, LineCollection) for c in ax.collections)
    plt.close(fig)


def test_plot_invalid_error_source_rejected(clean_model):
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        clean_model.plot(axis="z", value=0.0, bounds=(-7, 7, -7, 7),
                         error_source="nonsense", ax=ax)
    plt.close(fig)


def test_plot_validation_error_lines_helper(overlap_model):
    from matplotlib.collections import LineCollection
    res = overlap_model.analysis.validate_slice(
        axis="z", value=0.0, bounds=(-10, 10, -10, 10), allow_exterior_void=True)
    fig, ax = plt.subplots()
    ath.plot_validation_error_lines(ax, res, axis="z", value=0.0)
    assert any(isinstance(c, LineCollection) for c in ax.collections)
    plt.close(fig)
