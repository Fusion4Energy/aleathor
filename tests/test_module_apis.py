# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for module-level function APIs (slicing helpers, plotting).

These test that the slicing DRY helper and plotting module-level functions
work correctly.
"""

import pytest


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
            'check_grid_overlaps', '_extract_slice_params',
        ]:
            assert hasattr(slicing, name), f"Missing: slicing.{name}"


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


class TestSlicingCheckGridOverlaps:
    """Test slicing.check_grid_overlaps."""

    def test_returns_list(self, simple_model, bounds_xy):
        from aleathor.slicing import check_grid_overlaps
        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(10, 10),
                                               error_mode="fast")
        errors = check_grid_overlaps(simple_model, grid)
        assert isinstance(errors, list)
        assert len(errors) == 100

    def test_matches_method(self, simple_model, bounds_xy):
        from aleathor.slicing import check_grid_overlaps
        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(10, 10),
                                               error_mode="fast")
        r1 = check_grid_overlaps(simple_model, grid)
        r2 = simple_model.slice.check_overlaps(grid)
        assert r1 == r2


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


class TestSerpentExport:
    """Test Serpent export bindings are available through the Python API."""

    def test_model_export_serpent(self, simple_model, tmp_path):
        filepath = tmp_path / "geometry.serp"
        simple_model.export_serpent(filepath)
        content = filepath.read_text()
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
