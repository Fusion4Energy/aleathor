# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for module-level function APIs (slicing helpers, plotting).

These test that the slicing DRY helper and plotting module-level functions
work correctly.
"""

from pathlib import Path
import os
import subprocess
import sys

import pytest


def test_bundled_pyalea_binding_contract():
    import pyalea

    assert pyalea.System.__module__ == "pyalea._alea"
    for method in (
        "add_transform",
        "add_inline_transform",
        "export_mcnp_string",
        "export_openmc_string",
        "export_serpent_string",
    ):
        assert hasattr(pyalea.System, method)


def test_native_parallel_capability_constants():
    import pyalea._alea as _alea

    assert _alea.PARALLEL_BACKEND == "tinypar"
    assert _alea.PARALLEL_MAX_THREADS >= 1
    assert _alea.parallel_max_threads() == _alea.PARALLEL_MAX_THREADS
    assert callable(_alea.set_parallel_threads)
    assert not hasattr(_alea, "PARALLEL_ENABLED")


def test_parallel_worker_configuration_in_fresh_process():
    environment = os.environ.copy()
    environment["ALEA_NUM_THREADS"] = "2"
    script = """
import aleathor as ath
import pyalea._alea as _alea
assert ath.PARALLEL_BACKEND == "tinypar"
assert ath.parallel_max_threads() == 2
assert ath.set_parallel_threads(3) == 3
assert ath.parallel_max_threads() == 3
assert _alea.PARALLEL_MAX_THREADS == 3
"""
    subprocess.run([sys.executable, "-c", script], env=environment, check=True)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork required")
def test_parallel_runtime_recovers_in_fork_child():
    script = r"""
import os
import signal

import aleathor as ath

ath.set_parallel_threads(4)
model = ath.Model("fork recovery")
sphere = ath.Sphere(0, 0, 0, radius=5.0)
box = ath.RPP(-10, 10, -10, 10, -10, 10)
model.add_cell(region=-sphere, material=1, density=1.0)
model.add_cell(region=-box & +sphere, material=2, density=1.0)

kwargs = dict(axis="z", value=0.0, bounds=(-10, 10, -10, 10),
              resolution=(256, 256))
assert len(model.slice.grid(**kwargs)["cell_ids"]) == 256 * 256

child = os.fork()
if child == 0:
    signal.alarm(10)
    try:
        grid = model.slice.grid(**kwargs)
        os._exit(0 if len(grid["cell_ids"]) == 256 * 256 else 2)
    except BaseException:
        os._exit(3)

waited, status = os.waitpid(child, 0)
assert waited == child
assert os.WIFEXITED(status), status
assert os.WEXITSTATUS(status) == 0, status
assert len(model.slice.grid(**kwargs)["cell_ids"]) == 256 * 256
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX signals required")
@pytest.mark.parametrize("first_to_finish", [0, 1])
@pytest.mark.parametrize("interrupt_after_first", [False, True])
def test_overlapping_native_calls_restore_sigint_once(
        tmp_path, first_to_finish, interrupt_after_first):
    script = r"""
import logging
from pathlib import Path
import signal
import sys
import threading

import pyalea._alea as _alea
import aleathor as ath

directory = Path(sys.argv[1])
first_to_finish = int(sys.argv[2])
interrupt_after_first = int(sys.argv[3])
entered = [threading.Event(), threading.Event()]
release = [threading.Event(), threading.Event()]
outcomes = [None, None]
gate_timeouts = []
python_signals = []

def previous_handler(signum, frame):
    python_signals.append(signum)

signal.signal(signal.SIGINT, previous_handler)
ath.set_log_level(ath.LOG_ERROR)
logger = logging.getLogger("pyalea")

def pause_native_call(record):
    index = {"scope-0": 0, "scope-1": 1}.get(record.threadName)
    if index is not None:
        # The missing-file error is logged from inside load_mcnp's native
        # SIGINT scope. Keep that scope active until the main thread releases it.
        # A logger filter runs without the serialization lock of a log handler.
        entered[index].set()
        if not release[index].wait(10):
            gate_timeouts.append(index)
    return False

logger.addFilter(pause_native_call)

def run(index):
    try:
        _alea.load_mcnp(str(directory / f"missing-{index}.inp"))
        outcomes[index] = "completed"
    except KeyboardInterrupt:
        outcomes[index] = "KeyboardInterrupt"
    except BaseException as exc:
        outcomes[index] = type(exc).__name__

threads = [threading.Thread(target=run, args=(index,), name=f"scope-{index}",
                            daemon=True) for index in range(2)]
try:
    # Establish entry order, then exercise both possible exit orders.
    for index, thread in enumerate(threads):
        thread.start()
        assert entered[index].wait(5), (index, outcomes)

    for position, index in enumerate((first_to_finish, 1 - first_to_finish)):
        # Signal either both scopes, or the remaining scope after the first
        # exits normally. Deliver synchronously on this thread.
        if position == interrupt_after_first:
            signal.raise_signal(signal.SIGINT)
            assert python_signals == [], python_signals
        release[index].set()
        threads[index].join(5)
        assert not threads[index].is_alive(), outcomes
        expected = "OSError" if position < interrupt_after_first else "KeyboardInterrupt"
        assert outcomes[index] == expected, outcomes

    assert not gate_timeouts, gate_timeouts
finally:
    for event in release:
        event.set()
    for thread in threads:
        if thread.ident is not None:
            thread.join(5)
    logger.removeFilter(pause_native_call)

# Exercise the restored OS handler; getsignal alone caches Python's handler.
signal.raise_signal(signal.SIGINT)
assert python_signals == [signal.SIGINT], python_signals
assert signal.getsignal(signal.SIGINT) == previous_handler

# The final scope must also clear the process-wide cooperative flag.
model = ath.Model("after interrupt")
sphere = ath.Sphere(0, 0, 0, radius=5.0)
model.add_cell(region=-sphere, material=1, density=1.0)
grid = model.slice.grid(
    axis="z", value=0.0, bounds=(-2, 2, -2, 2), resolution=(32, 32))
assert len(grid["cell_ids"]) == 32 * 32
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(first_to_finish),
         str(int(interrupt_after_first))],
        check=True, timeout=40)


# =========================================================================
# slicing module
# =========================================================================

class TestSlicingImport:
    """Test that slicing functions are importable."""

    def test_import_module(self):
        from aleathor import slicing
        assert slicing is not None

    def test_all_functions_exist(self):
        from aleathor import slicing
        for name in [
            'find_label_positions', 'find_surface_label_positions',
            '_extract_slice_params',
        ]:
            assert hasattr(slicing, name), f"Missing: slicing.{name}"


def test_public_export_inventory_contains_only_existing_names():
    import aleathor as ath

    assert set(("read_alea", "read_alea_string", "write_alea")) <= set(ath.__all__)
    assert set(("CERTIFICATION_SCHEMA", "slice_diagnostic_certification")) <= set(ath.__all__)
    assert all(hasattr(ath, name) for name in ath.__all__)
    assert "viewer_3d" not in ath.__all__


class TestSlicingFindLabelPositions:
    """Test slicing.find_label_positions."""

    def test_returns_list(self, simple_model, bounds_xy):
        from aleathor.slicing import find_label_positions
        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        labels = find_label_positions(simple_model, grid, min_pixels=10)
        assert isinstance(labels, list)

    def test_matches_method(self, simple_model, bounds_xy):
        from aleathor.slicing import find_label_positions
        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        r1 = find_label_positions(simple_model, grid, min_pixels=10)
        r2 = simple_model.slice.labels(grid, min_pixels=10)
        # Compare deterministic fields (pixel positions may vary between calls)
        ids1 = sorted(d['id'] for d in r1)
        ids2 = sorted(d['id'] for d in r2)
        assert ids1 == ids2
        counts1 = sorted(d['pixel_count'] for d in r1)
        counts2 = sorted(d['pixel_count'] for d in r2)
        assert counts1 == counts2

    def test_label_by_material(self, simple_model, bounds_xy):
        from aleathor.slicing import find_label_positions
        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        labels = find_label_positions(simple_model, grid, label_by='material')
        assert isinstance(labels, list)


class TestSlicingFindSurfaceLabelPositions:
    """Test slicing.find_surface_label_positions."""

    def test_returns_list(self, simple_model, bounds_xy):
        from aleathor.slicing import find_surface_label_positions
        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        labels = find_surface_label_positions(simple_model, grid)
        assert isinstance(labels, list)

    @pytest.mark.parametrize("method_name", ["sparse", "boundary", "curves"])
    def test_native_surface_label_methods_honor_interrupt(
            self, simple_model, bounds_xy, method_name):
        grid = simple_model.slice.grid(
            axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        simple_model._ensure_sys()
        args = (
            grid["origin"], grid["normal"], grid["up"],
            grid["x_min"], grid["x_max"], grid["y_min"], grid["y_max"],
            grid["nx"], grid["ny"],
        )
        calls = {
            "sparse": lambda: simple_model._sys.find_surface_labels_sparse_on_grid(
                *args, grid["cell_ids"], margin=2),
            "boundary": lambda: simple_model._sys.find_surface_labels_on_boundary_map(
                *args, grid["cell_ids"], margin=2),
            "curves": lambda: simple_model._sys.find_surface_label_positions(
                *args, 2, boundary_ids=grid["cell_ids"]),
        }

        simple_model._sys.request_interrupt()
        with pytest.raises(KeyboardInterrupt):
            calls[method_name]()

    def test_matches_method(self, simple_model, bounds_xy):
        from aleathor.slicing import find_surface_label_positions
        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        r1 = find_surface_label_positions(simple_model, grid, margin=20)
        r2 = simple_model.slice.surface_labels(grid, margin=20)
        assert r1 == r2

    def test_hidden_csg_surface_is_filtered_by_default(self):
        import aleathor as ath

        model = ath.Model("hidden surface labels")
        inner = ath.Sphere(0, 0, 0, radius=2.0)
        outer = ath.Sphere(0, 0, 0, radius=5.0)
        model.add_cell(region=(-outer) | (-inner), material=1, density=1.0)
        grid = model.slice.grid(
            axis="z", value=0, bounds=(-10, 10, -10, 10),
            resolution=(160, 160),
        )

        filtered = model.slice.surface_labels(grid, margin=2)
        analytical = model.slice.surface_labels(
            grid, margin=2, boundary_by=None)

        assert len(filtered) == 1
        assert len(analytical) == 2
        assert {label["id"] for label in filtered} < {
            label["id"] for label in analytical
        }

    def test_boundary_by_validation(self, simple_model, bounds_xy):
        import pytest

        grid = simple_model.slice.grid(
            axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        with pytest.raises(ValueError, match="boundary_by"):
            simple_model.slice.surface_labels(grid, boundary_by="density")

    def test_surface_hidden_at_its_preferred_point_is_still_labelled(self):
        """The visible part of a curve is searched, not only its midpoint."""
        import aleathor as ath

        model = ath.Model("half visible circle")
        sphere = ath.Sphere(0, 0, 0, radius=4.0)
        plane = ath.XPlane(0.0)
        model.add_cell(region=-sphere & -plane, material=1, density=1.0)
        grid = model.slice.grid(
            axis="z", value=0, bounds=(-8, 8, -8, 8), resolution=(200, 200))

        labels = model.slice.surface_labels(grid, margin=5)

        placed = {label["id"]: (label["px"], label["py"]) for label in labels}
        assert set(placed) == {sphere.id, plane.id}
        # The sphere is only a boundary where x < 0, so its label must be too.
        assert placed[sphere.id][0] <= 100

    def test_curve_visible_only_as_a_sliver_is_not_labelled(self):
        """The length gate measures the displayed curve, not the whole conic."""
        import aleathor as ath

        def labelled(cut):
            model = ath.Model("polar cap")
            sphere = ath.Sphere(0, 0, 0, radius=8.0)
            model.add_cell(region=-sphere & +ath.YPlane(cut),
                           material=1, density=1.0)
            grid = model.slice.grid(
                axis="z", value=0, bounds=(-10, 10, -10, 10),
                resolution=(200, 200))
            ids = {label["id"] for label in model.slice.surface_labels(grid, margin=2)}
            return sphere.id in ids

        # The full circle is ~500 px around either way; only the arc the cap
        # leaves on display differs: ~25 px at y=7.9, ~250 px at y=0.
        assert not labelled(7.9)
        assert labelled(0.0)

    def test_boundary_method_labels_each_disconnected_arc(self):
        import aleathor as ath

        model = ath.Model("two caps")
        world = ath.Sphere(0, 0, 0, radius=9.5)
        sphere = ath.Sphere(0, 0, 0, radius=8.0)
        upper = -sphere & +ath.YPlane(2.0)
        lower = -sphere & -ath.YPlane(-2.0)
        model.add_cell(region=upper, material=1, density=1.0)
        model.add_cell(region=lower, material=1, density=1.0)
        model.add_cell(region=-world & ~(upper | lower), material=1, density=1.0)
        grid = model.slice.grid(
            axis="z", value=0, bounds=(-10, 10, -10, 10), resolution=(200, 200))

        curves = model.slice.surface_labels(grid, margin=2)
        boundary = model.slice.surface_labels(grid, margin=2, method="boundary")

        # The inner sphere bounds both caps, as two arcs split by the equator.
        assert [label["id"] for label in curves].count(sphere.id) == 1
        arcs = [label for label in boundary if label["id"] == sphere.id]
        assert len(arcs) == 2
        assert min(arc["py"] for arc in arcs) < 100 < max(arc["py"] for arc in arcs)
        assert all(arc["edge_count"] > 30 for arc in arcs)

        # A margin that clips the ends of an arc must not divide it: the arc is
        # one boundary, and gets one label.
        clipped = [label for label
                   in model.slice.surface_labels(grid, margin=20, method="boundary")
                   if label["id"] == sphere.id]
        assert len(clipped) == 2

    def test_boundary_method_requires_a_boundary_grid(self, simple_model, bounds_xy):
        import pytest

        grid = simple_model.slice.grid(
            axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        with pytest.raises(ValueError, match="boundary_by"):
            simple_model.slice.surface_labels(
                grid, boundary_by=None, method="boundary")

    def test_sparse_method_is_bounded_and_cached_on_the_grid(self, simple_model,
                                                              bounds_xy):
        grid = simple_model.slice.grid(
            axis="z", value=0, bounds=bounds_xy, resolution=(100, 100))
        labels = simple_model.slice.surface_labels(
            grid, margin=2, method="sparse")

        assert labels
        assert all(label["edge_count"] > 0 for label in labels)
        assert "_surface_label_cache" in grid
        stats = simple_model._sys.sparse_surface_label_stats()
        assert stats["candidate_edges"] <= 128
        assert stats["forward_trace_calls"] == stats["candidate_edges"]
        assert stats["reverse_trace_calls"] <= stats["forward_trace_calls"]
        assert stats["labels"] == len(labels)

        # Results are copied on return: presentation code cannot corrupt the
        # expensive cached native attribution used by the next toggle.
        expected_id = labels[0]["id"]
        labels[0]["id"] = -999
        cached = simple_model.slice.surface_labels(
            grid, margin=2, method="sparse")
        assert cached[0]["id"] == expected_id

    def test_sparse_labels_attribute_cross_hierarchy_edge_locally(self):
        import aleathor as ath

        model = ath.Model("cross hierarchy sparse surface label")
        child_extent = ath.RPP(-10, 10, -10, 10, -2, 2)
        model.add_cell(
            region=-child_extent, universe=7, material=1, density=1.0)

        world = ath.RPP(-5, 5, -5, 5, -1, 1)
        split = ath.XPlane(0.0)
        model.add_cell(region=-world & -split, fill=7)
        model.add_cell(
            region=-world & +split, material=2, density=1.0)

        grid = model.slice.grid(
            axis="z", value=0, bounds=(-4, 4, -4, 4),
            resolution=(200, 200))
        labels = model.slice.surface_labels(
            grid, margin=2, boundary_by="cell", method="sparse")
        stats = model._sys.sparse_surface_label_stats()

        assert split.id in {label["id"] for label in labels}
        assert stats["candidate_edges"] > 0
        assert stats["local_provenance_traces_used"] == \
            stats["candidate_edges"]
        assert stats["batch_attempts"] == 0

    def test_sparse_method_requires_a_boundary_grid(self, simple_model,
                                                     bounds_xy):
        import pytest

        grid = simple_model.slice.grid(
            axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        with pytest.raises(ValueError, match="boundary_by"):
            simple_model.slice.surface_labels(
                grid, boundary_by=None, method="sparse")

    def test_method_validation(self, simple_model, bounds_xy):
        import pytest

        grid = simple_model.slice.grid(
            axis="z", value=0, bounds=bounds_xy, resolution=(50, 50))
        with pytest.raises(ValueError, match="method"):
            simple_model.slice.surface_labels(grid, method="rays")

    def test_nonparametric_curve_families_receive_labels(self):
        import aleathor as ath

        cone_model = ath.Model("conic labels")
        cone = ath.ZCone(0, 0, 0, 1.0)
        cone_model.add_cell(region=-cone, material=1, density=1.0)
        conic_planes = (
            ("parabola", dict(
                origin=(0, 0, 1), normal=(-1, 0, 1), up=(0, 1, 0),
                bounds=(-10, 10, -10, 10))),
            ("hyperbola", dict(
                axis="y", value=1, bounds=(-10, 10, -10, 10))),
        )
        for curve_type, plane in conic_planes:
            curves = cone_model.slice.curves(**plane)["curves"]
            grid = cone_model.slice.grid(**plane, resolution=(200, 200))
            assert any(curve["type"] == curve_type for curve in curves)
            assert cone_model.slice.surface_labels(grid, margin=2)

        torus_model = ath.Model("quartic labels")
        torus = ath.ZTorus(0, 0, 0, 4.0, 1.0)
        torus_model.add_cell(region=-torus, material=1, density=1.0)
        plane = dict(axis="z", value=0, bounds=(-10, 10, -10, 10))
        curves = torus_model.slice.curves(**plane)["curves"]
        grid = torus_model.slice.grid(**plane, resolution=(200, 200))
        assert any(curve["type"] == "quartic" for curve in curves)
        assert torus_model.slice.surface_labels(grid, margin=2)


class TestSlicingDiagnostics:
    def test_tile_components_confirm_overlap_but_not_unspecified_exterior(self):
        import aleathor as ath

        model = ath.Model("nested overlap")
        outer = ath.Sphere(0, 0, 0, radius=10.0)
        inner = ath.Sphere(0, 0, 0, radius=3.0)
        model.add_cell(region=-outer, material=1, density=1.0)
        model.add_cell(region=-inner, material=2, density=2.0)
        grid = model.analysis.coverage_grid(
            axis="z", value=0.0, bounds=(-12, 12, -12, 12),
            resolution=(64, 64))
        refined = model.slice.refine_tile_coverage(grid, tile_size=(16, 16))
        report = model.slice.diagnostic_components(refined)

        overlap = next(component for component in report["components"]
                       if component["category"] == "overlap")
        assert overlap["owner_cell_ids"] == [1, 2]
        assert overlap["status"] == "confirmed_overlap"
        assert overlap["evidence_level"] == "confirmed_extent"
        exterior = next(component for component in report["components"]
                        if component["category"] == "gap")
        assert exterior["status"] == "inconclusive"
        assert exterior["confirmation"]["reason"] == \
            "required_domain_unspecified"


class TestLocalCoverageLatticeOccurrences:
    def test_transformed_lattice_overlaps_remain_separate(self):
        import aleathor as ath

        fixture = (Path(__file__).resolve().parents[1] / "csrc" / "libalea" /
                   "tests" / "data" / "mcnp_transformed_lattice_overlap.mcnp")
        model = ath.read_mcnp(fixture)
        result = model.slice.local_coverage_components(
            axis="z", value=0.0, bounds=(-7.0, 7.0, -1.0, 1.0),
            resolution=(112, 32), max_pixels=112 * 32,
            max_scratch_bytes=16 * 1024 * 1024,
            required_domain=(-7.0, 7.0, -1.0, 1.0))
        report = result["report"]
        overlaps = [item for item in report["components"]
                    if item["category"] == "overlap"]

        assert len(overlaps) == 2
        assert all(item["owner_cell_ids"] == [1, 2] for item in overlaps)
        assert all(item["status"] == "confirmed_overlap" for item in overlaps)
        assert report["native_stats"]["lattice_fallbacks"] == 0
        assert report["native_stats"]["recursive_fallbacks"] == 0
        capped = model.slice.local_coverage_components(
            axis="z", value=0.0, bounds=(-7.0, 7.0, -1.0, 1.0),
            resolution=(112, 32), max_pixels=112 * 32,
            max_scratch_bytes=16 * 1024 * 1024, max_components=1,
            required_domain=(-7.0, 7.0, -1.0, 1.0))["report"]
        assert capped["component_count"] == report["component_count"]
        assert capped["published_component_count"] == 1
        assert capped["omitted_component_count"] == report["component_count"] - 1
        assert capped["incomplete"] is True
        first_cell_occurrences = []
        parent_occurrences = []
        for item in overlaps:
            cards = item["explanation"]["cells"]
            cell_1 = next(card for card in cards if card["cell_id"] == 1)
            assert len(cell_1["occurrences"]) == 1
            first_cell_occurrences.append(cell_1["occurrences"][0]["occurrence_key"])
            parents = item["explanation"]["common_parent_occurrence_keys"]
            assert len(parents) == 1
            parent_occurrences.append(parents[0])
        assert first_cell_occurrences[0] != first_cell_occurrences[1]
        assert parent_occurrences[0] != parent_occurrences[1]


class TestExtractSliceParams:
    """Test slicing._extract_slice_params DRY helper."""

    def test_z_grid(self, simple_model, bounds_xy):
        from aleathor.slicing import _extract_slice_params
        grid = simple_model.slice.grid(axis="z", value=3, bounds=bounds_xy, resolution=(10, 15))
        nu, nv, origin, normal, up, u_min, u_max, v_min, v_max = _extract_slice_params(grid)
        assert nu == 10
        assert nv == 15
        assert origin == (0.0, 0.0, 3.0)
        assert normal == (0, 0, 1)

    def test_y_grid(self, simple_model):
        from aleathor.slicing import _extract_slice_params
        bounds = (-10, 10, -10, 10)
        grid = simple_model.slice.grid(axis="y", value=2, bounds=bounds, resolution=(12, 8))
        nu, nv, origin, normal, up, u_min, u_max, v_min, v_max = _extract_slice_params(grid)
        assert nu == 12
        assert nv == 8
        assert origin == (0.0, 2.0, 0.0)
        assert normal == (0.0, -1.0, 0.0)

    def test_x_grid(self, simple_model):
        from aleathor.slicing import _extract_slice_params
        bounds = (-10, 10, -10, 10)
        grid = simple_model.slice.grid(axis="x", value=0, bounds=bounds, resolution=(7, 9))
        nu, nv, origin, normal, up, u_min, u_max, v_min, v_max = _extract_slice_params(grid)
        assert nu == 7
        assert nv == 9
        assert normal == (1, 0, 0)

    def test_arbitrary_grid(self, simple_model):
        from aleathor.slicing import _extract_slice_params
        origin = (0, 0, 0)
        normal = (1, 0, 0)
        up = (0, 0, 1)
        bounds = (-10, 10, -10, 10)
        grid = simple_model.slice.grid(origin=origin, normal=normal, up=up, bounds=bounds, resolution=(11, 13))
        nu, nv, found_origin, found_normal, found_up = \
            _extract_slice_params(grid)[:5]
        assert nu == 11
        assert nv == 13
        assert found_origin == origin
        assert found_normal == normal
        assert found_up == up

    def test_invalid_grid_raises(self):
        from aleathor.slicing import _extract_slice_params
        with pytest.raises(ValueError, match="Cannot determine"):
            _extract_slice_params({'foo': 'bar'})


# =========================================================================
# Serpent export API
# =========================================================================


class TestInMemoryExports:
    """Native string exporters are available from the high-level model."""

    def test_model_export_mcnp_string_with_options(self, simple_model):
        content = simple_model.to_mcnp_string(
            deduplicate=False, universe_depth=0, fill_depth=0)

        assert "Cell Cards" in content

    def test_model_export_openmc_string(self, simple_model):
        content = simple_model.to_openmc_string()

        assert "<geometry>" in content

    def test_model_native_alea_string_round_trip(self, simple_model):
        import aleathor as ath

        content = simple_model.to_alea_string()
        restored = ath.read_alea_string(content)

        assert '<alea version="1"' in content
        assert restored._source_format == "alea"
        assert restored._sys.cell_count == simple_model._sys.cell_count
        assert restored.cell_at(0.0, 0.0, 0.0).id == 1

    def test_native_alea_round_trip_preserves_native_metadata(self):
        import aleathor as ath

        content = """<?xml version="1.0" encoding="utf-8"?>
<alea version="1" length_units="cm" name="probe" title="Native probe">
  <surfaces>
    <surface id="1" type="sphere" coeffs="0 0 0 2" />
  </surfaces>
  <cells>
    <cell id="7" name="named cell" universe="0" region="-1">
      <parameters>
        <importance particle="neutron" value="0.25" />
      </parameters>
    </cell>
  </cells>
</alea>
"""

        model = ath.read_alea_string(content)
        exported = model.to_alea_string()

        assert 'name="probe"' in exported
        assert 'title="Native probe"' in exported
        assert 'name="named cell"' in exported
        assert 'particle="neutron" value="0.25"' in exported
        assert model.get_cell(7).importance["neutron"] == pytest.approx(0.25)

    @pytest.mark.parametrize("route", ["alea", "mcnp", "universe"])
    def test_native_cell_parameters_survive_conversion(self, route):
        import xml.etree.ElementTree as ET
        import aleathor as ath

        content = """<alea version="1" length_units="cm">
  <surfaces>
    <surface id="1" type="sphere" coeffs="0 0 0 2" />
  </surfaces>
  <cells>
    <cell id="7" material="0" region="-1">
      <parameters>
        <importance particle="neutron" value="0" />
        <importance particle="photon" value="1" />
        <volume value="12.5" />
        <temperature value="600" units="K" />
        <photon_production mode="threshold" weight_threshold="0.5"
                           weight_basis="source_relative" />
        <fission_mode value="capture_without_photons" />
        <detector_contribution_probability value="1" />
        <detector_contribution_probability tally="5" value="0.1" />
        <energy_cutoff particle="electron" value="0.001" units="MeV" />
        <secondary_collision_state particle="photon" value="collided" />
        <magnetic_field ref="2" />
      </parameters>
    </cell>
  </cells>
</alea>"""
        model = ath.read_alea_string(content)
        if route == "mcnp":
            restored = ath.read_mcnp_string(model.to_mcnp_string())
            # A second export exercises cloning the MCNP metadata sidecar.
            restored = ath.read_mcnp_string(restored.to_mcnp_string())
        elif route == "universe":
            restored = model.extract_universe(0)
        else:
            restored = ath.read_alea_string(model.to_alea_string())

        assert restored[7].temperature_K == pytest.approx(600)
        assert restored[7].importance["neutron"] == 0

        def parameters(xml):
            root = ET.fromstring(xml)
            return sorted(
                (element.tag, sorted(element.attrib.items()))
                for element in root.findall("./cells/cell/parameters/*")
                if element.tag != "temperature")

        assert parameters(restored.to_alea_string()) == parameters(model.to_alea_string())

    def test_native_alea_metadata_is_editable_through_python(self):
        import aleathor as ath

        model = ath.Model("Original title")
        material = model.add_material(1, name="Steel")
        material.add_nuclide(1001, 1.0, library=".80c")
        model.add_cell(
            region=-ath.Sphere(0, 0, 0, radius=2), material=material,
            density=1.0, name="Core")

        restored = ath.read_alea_string(model.to_alea_string())
        assert restored.title == "Original title"
        assert restored[1].name == "Core"
        assert restored.get_material(1).name == "Steel"

        restored.title = "Changed title"
        restored[1].name = "Changed cell"
        restored.get_material(1).name = "Iron"
        edited = ath.read_alea_string(restored.to_alea_string())
        assert edited.title == "Changed title"
        assert edited[1].name == "Changed cell"
        assert edited.get_material(1).name == "Iron"

    def test_transport_string_export_does_not_expand_live_material(self):
        import aleathor as ath

        model = ath.Model()
        material = model.add_material(1)
        material.add_element(26, 1.0, library=".80c")
        model.add_cell(-ath.Sphere(0, 0, 0, 1), material=material, density=1)

        model.to_openmc_string()

        assert len(material.elements) == 1
        assert material.nuclides == []

    def test_read_and_write_native_alea(self, simple_model, tmp_path):
        import aleathor as ath

        path = tmp_path / "geometry.alea.xml"
        ath.write_alea(simple_model, path)
        restored = ath.read_alea(path)

        assert path.exists()
        assert restored._source_format == "alea"
        assert restored._sys.cell_count == simple_model._sys.cell_count

    def test_load_and_save_detect_native_alea_suffix(self, simple_model,
                                                      tmp_path):
        import aleathor as ath

        path = tmp_path / "geometry.alea.xml"
        simple_model.save(path)
        restored = ath.load(path)

        assert restored._source_format == "alea"
        assert restored._sys.cell_count == simple_model._sys.cell_count

    def test_write_mcnp_accepts_export_options(self, simple_model, tmp_path):
        from aleathor import write_mcnp

        filepath = tmp_path / "geometry.inp"
        write_mcnp(
            simple_model, filepath,
            deduplicate=False, universe_depth=0, fill_depth=0)

        assert filepath.exists()
        assert "Cell Cards" in filepath.read_text()


class TestSerpentExport:
    """Test Serpent export bindings are available through the Python API."""

    def test_model_export_serpent(self, simple_model, tmp_path):
        filepath = tmp_path / "geometry.serp"
        simple_model.export_serpent(filepath)
        content = filepath.read_text()
        assert "cell " in content
        assert "surf " in content

    def test_model_export_serpent_string(self, simple_model):
        content = simple_model.to_serpent_string()

        assert "cell " in content
        assert "surf " in content

    def test_write_serpent(self, simple_model, tmp_path):
        from aleathor import write_serpent

        filepath = tmp_path / "geometry.sss"
        write_serpent(simple_model, filepath)
        assert filepath.exists()
        assert "cell " in filepath.read_text()

    def test_save_detects_serpent_extension(self, simple_model, tmp_path):
        filepath = tmp_path / "geometry.serpent"
        simple_model.save(filepath)
        assert filepath.exists()
        assert "surf " in filepath.read_text()

    def test_save_rejects_unknown_explicit_format_before_writing(
            self, simple_model, tmp_path):
        filepath = tmp_path / "geometry.xml"

        with pytest.raises(ValueError, match="unknown export format"):
            simple_model.save(filepath, format="aleaa")

        assert not filepath.exists()


def test_backend_config_rejects_unknown_keys(simple_model):
    before = simple_model.backend.config

    with pytest.raises(ValueError, match="unknown backend config key"):
        simple_model.backend.config = {"absolute_tolerance": 0.1}

    assert simple_model.backend.config == before


def test_load_rejects_unknown_explicit_format(tmp_path):
    import aleathor as ath

    path = tmp_path / "geometry.data"
    with pytest.raises(ValueError, match="unknown input format"):
        ath.load(path, format="guess")


# =========================================================================
# plotting module-level functions
# =========================================================================

pytest.importorskip("matplotlib")


class TestPlottingModulePlot:
    """Test plotting.plot as module-level function."""

    def test_z_slice(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot
        ax = plot(simple_model, axis="z", value=0, bounds=bounds_xy)
        assert ax is not None
        plt.close('all')

    def test_y_slice(self, simple_model):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot
        ax = plot(simple_model, axis="y", value=0, bounds=(-10, 10, -10, 10))
        assert ax is not None
        plt.close('all')

    def test_x_slice(self, simple_model):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot
        ax = plot(simple_model, axis="x", value=0, bounds=(-10, 10, -10, 10))
        assert ax is not None
        plt.close('all')

    def test_default_z_zero(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot
        ax = plot(simple_model, bounds=bounds_xy)
        assert ax is not None
        plt.close('all')

    def test_color_by(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot
        ax = plot(simple_model, axis="z", value=0, bounds=bounds_xy, color_by='density')
        assert ax is not None
        plt.close('all')

    def test_save_to_file(self, simple_model, bounds_xy, tmp_path):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot
        filepath = tmp_path / "test_mod_plot.png"
        plot(simple_model, axis="z", value=0, bounds=bounds_xy, save=str(filepath))
        assert filepath.exists()
        plt.close('all')

    def test_matches_method(self, simple_model, bounds_xy):
        """Module function and method should both succeed."""
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot
        ax1 = plot(simple_model, axis="z", value=0, bounds=bounds_xy)
        assert ax1 is not None
        plt.close('all')
        ax2 = simple_model.plot(axis="z", value=0, bounds=bounds_xy)
        assert ax2 is not None
        plt.close('all')


class TestPlottingModulePlotViews:
    """Test plotting.plot_views as module-level function."""

    def test_returns_figure(self, simple_model, bounds_3d):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_views
        fig = plot_views(simple_model, bounds=bounds_3d)
        assert fig is not None
        assert len(fig.axes) == 3
        plt.close('all')

    def test_save_to_file(self, simple_model, bounds_3d, tmp_path):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_views
        filepath = tmp_path / "test_mod_views.png"
        plot_views(simple_model, bounds=bounds_3d, save=str(filepath))
        assert filepath.exists()
        plt.close('all')

    def test_matches_method(self, simple_model, bounds_3d):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_views
        fig1 = plot_views(simple_model, bounds=bounds_3d)
        assert len(fig1.axes) == 3
        plt.close('all')
        fig2 = simple_model.plot_views(bounds=bounds_3d)
        assert len(fig2.axes) == 3
        plt.close('all')
