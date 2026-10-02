# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for plotting functions."""

import pytest
import math
from pathlib import Path

# Skip all tests if matplotlib not available
pytest.importorskip("matplotlib")


class TestPlotSliceCurves:
    """Tests for plot_slice_curves function."""

    def test_returns_axes(self, simple_model, bounds_xy):
        """Should return matplotlib Axes object."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_curves

        curves = simple_model.slice.curves(axis="z", value=0, bounds=bounds_xy)
        ax = plot_slice_curves(curves)

        assert ax is not None
        plt.close('all')

    def test_accepts_existing_axes(self, simple_model, bounds_xy):
        """Should work with provided axes."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_curves

        fig, ax = plt.subplots()
        curves = simple_model.slice.curves(axis="z", value=0, bounds=bounds_xy)
        result_ax = plot_slice_curves(curves, ax=ax)

        assert result_ax is ax
        plt.close('all')

    def test_sets_title(self, simple_model, bounds_xy):
        """Should set title when provided."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_curves

        curves = simple_model.slice.curves(axis="z", value=0, bounds=bounds_xy)
        ax = plot_slice_curves(curves, title="Test Title")

        assert ax.get_title() == "Test Title"
        plt.close('all')

    def test_sets_labels(self, simple_model, bounds_xy):
        """Should set axis labels when provided."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_curves

        curves = simple_model.slice.curves(axis="z", value=0, bounds=bounds_xy)
        ax = plot_slice_curves(curves, xlabel="X", ylabel="Y")

        assert ax.get_xlabel() == "X"
        assert ax.get_ylabel() == "Y"
        plt.close('all')

    def test_custom_color(self, simple_model, bounds_xy):
        """Should accept custom color parameter."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_curves

        curves = simple_model.slice.curves(axis="z", value=0, bounds=bounds_xy)
        # Should not raise
        ax = plot_slice_curves(curves, color='red')
        plt.close('all')

    def test_custom_linewidth(self, simple_model, bounds_xy):
        """Should accept custom linewidth parameter."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_curves

        curves = simple_model.slice.curves(axis="z", value=0, bounds=bounds_xy)
        ax = plot_slice_curves(curves, linewidth=2.0)
        plt.close('all')


class TestPlotSliceFilled:
    """Tests for plot_slice_filled function."""

    def test_returns_axes(self, simple_model, bounds_xy):
        """Should return matplotlib Axes object."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid)

        assert ax is not None
        plt.close('all')

    def test_show_contours_option(self, simple_model, bounds_xy):
        """Should draw grid-based contours when show_contours=True."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, show_contours=True)

        plt.close('all')

    def test_hide_contours_option(self, simple_model, bounds_xy):
        """Should hide contours when show_contours=False."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, show_contours=False)

        plt.close('all')

    def test_show_colors_option(self, simple_model, bounds_xy):
        """Should support show_colors parameter for contour-only mode."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, show_colors=False, show_contours=True)

        plt.close('all')

    def test_color_by_option(self, simple_model, bounds_xy):
        """Should support the new color_by spelling."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, color_by='material')
        assert ax is not None

        plt.close('all')

    def test_material_coloring_all_void_slice(self):
        """Material coloring should render an all-void grid without error."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = {
            'nx': 2, 'ny': 2,
            'x_min': 0.0, 'x_max': 2.0,
            'y_min': 0.0, 'y_max': 2.0,
            'cell_ids': [-1, -1, -1, -1],
            'material_ids': [0, 0, 0, 0],
        }

        ax = plot_slice_filled(
            grid, color_by='material', show_contours=False, show_legend=True,
        )
        assert ax is not None
        assert ax.get_legend() is None
        plt.close('all')

    def test_cell_ids_are_mapped_categorically(self):
        """Non-contiguous cell IDs should map to dense categorical colors."""
        import matplotlib.pyplot as plt
        import numpy as np
        from aleathor import plot_slice_filled

        grid = {
            'nx': 2, 'ny': 2,
            'x_min': 0.0, 'x_max': 2.0,
            'y_min': 0.0, 'y_max': 2.0,
            'cell_ids': [101, 205, 309, 101],
            'material_ids': [1, 1, 1, 1],
        }
        ax = plot_slice_filled(grid, color_by='cell')

        values = set(np.asarray(ax.images[0].get_array().compressed(), dtype=int))
        assert values == {0, 1, 2}
        plt.close('all')

    def test_model_plots_keep_category_colors_stable(self, simple_model, bounds_xy):
        """A category retains its color when another slice has fewer IDs."""
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgba

        # The small view sees only material 2, so the old per-plot palette
        # would give it the first color here and the second color below.
        first = simple_model.plot(
            axis='z', value=0, bounds=(7, 9, 7, 9), resolution=(20, 20),
            color_by='material', show_contours=False, show_legend=True,
        )
        first_legend = {
            text.get_text(): to_rgba(handle.get_facecolor())
            for text, handle in zip(first.get_legend().get_texts(), first.get_legend().legend_handles)
        }

        second = simple_model.plot(
            axis='z', value=0, bounds=bounds_xy, resolution=(40, 40),
            color_by='material', show_contours=False, show_legend=True,
        )
        second_legend = {
            text.get_text(): to_rgba(handle.get_facecolor())
            for text, handle in zip(second.get_legend().get_texts(), second.get_legend().legend_handles)
        }

        assert first_legend.keys() & second_legend.keys()
        for material_id in first_legend.keys() & second_legend.keys():
            assert second_legend[material_id] == first_legend[material_id]
        plt.close('all')

    def test_model_plot_viewer_and_ray_path_share_one_color_mapper(
            self, simple_model, bounds_xy):
        """A material has exactly one color across every 2D/ray frontend."""
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.colors import to_rgba

        from aleathor.colors import model_color_mapper
        from aleathor.viewer import SliceViewer

        mapper = model_color_mapper(simple_model)
        expected = np.asarray(mapper.color_for('material', 1), dtype=float) / 255.0

        plot_ax = simple_model.plot(
            axis='z', value=0, bounds=bounds_xy, resolution=(30, 30),
            color_by='material', show_contours=False, show_legend=True)
        plot_colors = {
            text.get_text(): to_rgba(handle.get_facecolor())
            for text, handle in zip(plot_ax.get_legend().get_texts(),
                                    plot_ax.get_legend().legend_handles)
        }
        assert np.allclose(plot_colors['1'], expected)

        viewer = SliceViewer(
            simple_model, bounds=bounds_xy, pixel_size=(21, 21),
            color_by='material')
        assert viewer.color_mapper is mapper
        frame = viewer.render()
        assert np.array_equal(frame.image_rgba[10, 10],
                              mapper.color_for('material', 1))

        trace = simple_model.trace(start=(-9, 0, 0), end=(9, 0, 0))
        ray_ax = trace.plot(
            color_by='material', show_labels=False, show_surfaces=False)
        material_one = next(
            patch for patch, segment in zip(ray_ax.patches, trace._raw_segments)
            if segment['material_id'] == 1)
        assert np.allclose(material_one.get_facecolor(), expected)
        plt.close('all')

    def test_categorical_registration_is_independent_of_input_order(self):
        from aleathor.colors import ColorMapper

        first = ColorMapper()
        second = ColorMapper()
        first.register_ids("material", [30, 10, 20, 10])
        second.register_ids("material", [20, 30, 10])

        assert first.colors_for("material", [10, 20, 30]) == \
            second.colors_for("material", [10, 20, 30])

    def test_model_color_mapper_initialization_uses_one_identifier_scan(self):
        from types import SimpleNamespace

        from aleathor.colors import initialize_model_color_mapper

        calls = []
        system = SimpleNamespace(_color_identifiers=lambda: calls.append(True) or {
            "cell": {7, 2},
            "material": {30, 10},
            "universe": {4, 0},
            "fill": {9, 3},
        })
        model = SimpleNamespace(_sys=system)

        mapper = initialize_model_color_mapper(model)

        assert calls == [True]
        assert mapper.color_for("cell", 2) == mapper.colors_for("cell", [2])[0]
        assert mapper.color_for("material", 10) != mapper.color_for("material", 30)

    def test_legend_option(self, simple_model, bounds_xy):
        """Categorical colors should show an outside legend."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, show_legend=True)

        assert ax.get_legend() is not None
        assert len(ax.get_figure().axes) == 1
        plt.close('all')

    def test_categorical_colorbar_raises(self, simple_model, bounds_xy):
        """Categorical colors should reject colorbars."""
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        with pytest.raises(ValueError, match="show_legend"):
            plot_slice_filled(grid, show_colorbar=True)

    def test_continuous_colorbar_option(self, simple_model, bounds_xy):
        """Continuous colors should show a horizontal colorbar by default."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy,
                               color_by='density', show_colorbar=True)

        assert ax.get_legend() is None
        assert len(ax.get_figure().axes) == 2
        cbar_ax = ax.get_figure().axes[1]
        bbox = cbar_ax.get_position()
        assert bbox.width > bbox.height
        plt.close('all')

    def test_custom_cmap(self, simple_model, bounds_xy):
        """Should accept custom colormap."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, cmap='viridis')

        plt.close('all')


class TestPlotCurve:
    """Tests for plot_curve function."""

    def test_plots_circle(self):
        """Should plot circle curve."""
        import matplotlib.pyplot as plt
        from aleathor import plot_curve

        fig, ax = plt.subplots()
        curve = {'type': 'circle', 'center': (0, 0), 'radius': 5}
        plot_curve(curve, ax, color='blue')

        plt.close('all')

    def test_plots_line(self):
        """Should plot line curve."""
        import matplotlib.pyplot as plt
        from aleathor import plot_curve

        fig, ax = plt.subplots()
        curve = {'type': 'line', 'point': (0, 0), 'direction': (1, 0)}
        plot_curve(curve, ax, color='blue')

        plt.close('all')

    def test_plots_ellipse(self):
        """Should plot ellipse curve."""
        import matplotlib.pyplot as plt
        from aleathor import plot_curve

        fig, ax = plt.subplots()
        curve = {'type': 'ellipse', 'center': (0, 0), 'semi_a': 5, 'semi_b': 3}
        plot_curve(curve, ax, color='blue')

        plt.close('all')


class TestPlotRayPath:
    """Tests for plot_ray_path function."""

    def test_returns_axes(self, simple_model):
        """Should return matplotlib Axes object."""
        import matplotlib.pyplot as plt
        from aleathor import plot_ray_path

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = plot_ray_path(trace, t_max=20)

        assert ax is not None
        plt.close('all')

    def test_trace_plot_method(self, simple_model):
        """TraceResult.plot() convenience method should work."""
        import matplotlib.pyplot as plt

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = trace.plot(t_max=20)

        assert ax is not None
        plt.close('all')

    def test_accepts_raw_dicts(self, simple_model):
        """Should still accept raw segment dicts for backward compat."""
        import matplotlib.pyplot as plt
        from aleathor import plot_ray_path

        segments = [
            {'t_enter': 0.0, 't_exit': 5.0, 'cell_id': 1, 'material_id': 1},
            {'t_enter': 5.0, 't_exit': 10.0, 'cell_id': -1, 'material_id': 0},
        ]
        ax = plot_ray_path(segments, t_max=20)

        assert ax is not None
        plt.close('all')

    def test_legend_shown(self, simple_model):
        """Should show a legend by default."""
        import matplotlib.pyplot as plt
        from aleathor import plot_ray_path

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = plot_ray_path(trace, t_max=20)

        legend = ax.get_legend()
        assert legend is not None
        assert legend.get_bbox_to_anchor()._bbox.y0 < -0.25
        plt.close('all')

    def test_trace_legend_inputs_are_reordered_for_row_major_display(self):
        """Multi-column trace legends should read left-to-right by row."""
        from aleathor.plotting import _legend_items_for_row_major_display

        handles = list(range(7))
        labels = [f"item {i}" for i in range(7)]

        reordered_handles, reordered_labels = _legend_items_for_row_major_display(
            handles, labels, ncol=4
        )

        assert reordered_handles == [0, 4, 1, 5, 2, 6, 3]
        assert reordered_labels == [
            "item 0", "item 4", "item 1", "item 5",
            "item 2", "item 6", "item 3",
        ]

    def test_legend_hidden(self, simple_model):
        """show_legend=False should hide legend."""
        import matplotlib.pyplot as plt
        from aleathor import plot_ray_path

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = plot_ray_path(trace, t_max=20, show_legend=False)

        assert ax.get_legend() is None
        plt.close('all')

    def test_custom_title(self, simple_model):
        """Should allow overriding the trace plot title."""
        import matplotlib.pyplot as plt
        from aleathor import plot_ray_path

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = plot_ray_path(trace, t_max=20, title="Custom trace")

        assert ax.get_title() == "Custom trace"
        plt.close('all')

    def test_trace_plot_custom_title(self, simple_model):
        """TraceResult.plot() should forward custom title."""
        import matplotlib.pyplot as plt

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = trace.plot(t_max=20, title="Trace through pin")

        assert ax.get_title() == "Trace through pin"
        plt.close('all')

    def test_label_by_material(self, simple_model):
        """label_by='material' should label bars with material IDs."""
        import matplotlib.pyplot as plt
        from aleathor import plot_ray_path

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = plot_ray_path(trace, t_max=20, label_by='material')

        assert ax is not None
        plt.close('all')

    def test_labels_can_be_hidden(self, simple_model):
        """show_labels=False should suppress in-bar labels."""
        import matplotlib.pyplot as plt
        from aleathor import plot_ray_path

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = plot_ray_path(trace, t_max=20, show_labels=False, show_surfaces=False)

        assert len(ax.texts) == 0
        plt.close('all')

    def test_surface_markers_shown(self):
        """show_surfaces=True should annotate trace boundary surface IDs."""
        import matplotlib.pyplot as plt
        import aleathor as at
        from aleathor import plot_ray_path

        model = at.Model("Surface label test")
        inner = at.Sphere(0, 0, 0, 5, surface_id=11)
        outer = at.Sphere(0, 0, 0, 10, surface_id=22)
        model.add_cell(region=-inner, material=1, density=1.0, name="inner")
        model.add_cell(region=+inner & -outer, material=2, density=2.0, name="outer")

        trace = model.trace(origin=(-15, 0, 0), direction=(1, 0, 0), max_distance=30)
        ax = plot_ray_path(trace, show_labels=False, show_surfaces=True)

        texts = {text.get_text() for text in ax.texts}
        assert "11" in texts
        assert "22" in texts
        assert len(ax.lines) >= 2
        plt.close('all')

    def test_surface_markers_can_be_hidden(self):
        """show_surfaces=False should suppress surface annotations."""
        import matplotlib.pyplot as plt
        import aleathor as at
        from aleathor import plot_ray_path

        model = at.Model("Surface label test")
        sphere = at.Sphere(0, 0, 0, 5, surface_id=11)
        model.add_cell(region=-sphere, material=1, density=1.0, name="inner")

        trace = model.trace(origin=(-10, 0, 0), direction=(1, 0, 0), max_distance=20)
        ax = plot_ray_path(trace, show_labels=False, show_surfaces=False)

        assert not any(text.get_text().startswith("S") for text in ax.texts)
        assert len(ax.lines) == 0
        plt.close('all')

    def test_color_by_cell(self, simple_model):
        """Should allow coloring trace bars by cell ID."""
        import matplotlib.pyplot as plt
        from aleathor import plot_ray_path

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = plot_ray_path(trace, t_max=20, color_by='cell')

        labels = [text.get_text() for text in ax.get_legend().texts]
        assert any(label.startswith('cell ') for label in labels)
        plt.close('all')

    def test_invalid_color_by_raises(self, simple_model):
        """Should reject unsupported trace color fields."""
        from aleathor import plot_ray_path

        trace = simple_model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        with pytest.raises(ValueError, match="color_by"):
            plot_ray_path(trace, t_max=20, color_by='universe')

    def test_cell_names_shown(self):
        """Cells with names should show names instead of IDs."""
        import matplotlib.pyplot as plt
        import aleathor as at
        from aleathor import plot_ray_path

        model = at.Model("Name test")
        s = at.Sphere(0, 0, 0, 5, surface_id=1)
        b = at.Sphere(0, 0, 0, 10, surface_id=2)
        model.add_cell(region=-s, material=1, density=1.0, name="fuel")
        model.add_cell(region=+s & -b, material=2, density=2.0, name="clad")

        trace = model.trace(origin=(-10, 0, 0), direction=(1, 0, 0))
        ax = plot_ray_path(trace, t_max=20)

        # Check that cell name text appears in the axes
        texts = [t.get_text() for t in ax.texts]
        assert "fuel" in texts
        assert "clad" in texts
        plt.close('all')


class TestPlotRaySliceSegments:
    """Tests for segment-based ray-slice plotting."""

    def test_returns_axes(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_ray_slice_segments

        ax = plot_ray_slice_segments(
            simple_model, axis="z", value=0, bounds=bounds_xy, n_rays=16)

        assert ax is not None
        plt.close('all')

    def test_uses_poly_collection_not_image(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PolyCollection
        from aleathor.plotting import plot_ray_slice_segments

        ax = plot_ray_slice_segments(
            simple_model, axis="z", value=0, bounds=bounds_xy, n_rays=16)

        assert len(ax.images) == 0
        assert any(isinstance(c, PolyCollection) for c in ax.collections)
        assert any(isinstance(c, LineCollection) for c in ax.collections)
        plt.close('all')

    def test_hide_contours_leaves_only_fill_collection(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PolyCollection
        from aleathor.plotting import plot_ray_slice_segments

        ax = plot_ray_slice_segments(
            simple_model, axis="z", value=0, bounds=bounds_xy, n_rays=16,
            show_contours=False)

        assert any(isinstance(c, PolyCollection) for c in ax.collections)
        assert not any(isinstance(c, LineCollection) for c in ax.collections)
        plt.close('all')

    def test_color_by_material(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_ray_slice_segments

        ax = plot_ray_slice_segments(
            simple_model, axis="z", value=0, bounds=bounds_xy, n_rays=16,
            color_by="material")

        assert ax is not None
        plt.close('all')

    def test_contour_by_material(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_ray_slice_segments

        ax = plot_ray_slice_segments(
            simple_model, axis="z", value=0, bounds=bounds_xy, n_rays=16,
            color_by="cell", contour_by="material")

        assert ax is not None
        plt.close('all')

    def test_invalid_n_rays_raises(self, simple_model, bounds_xy):
        from aleathor.plotting import plot_ray_slice_segments

        with pytest.raises(ValueError, match="n_rays"):
            plot_ray_slice_segments(
                simple_model, axis="z", value=0, bounds=bounds_xy, n_rays=0)

    def test_invalid_contour_by_raises(self, simple_model, bounds_xy):
        from aleathor.plotting import plot_ray_slice_segments

        with pytest.raises(ValueError, match="contour_by"):
            plot_ray_slice_segments(
                simple_model, axis="z", value=0, bounds=bounds_xy,
                contour_by="density")

    def test_bidirectional_error_mode(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_ray_slice_segments

        ax = plot_ray_slice_segments(
            simple_model, axis="z", value=0, bounds=bounds_xy, n_rays=16,
            error_mode="bidirectional")

        assert ax is not None
        plt.close('all')

    def test_raster_bidirectional_error_mode(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_ray_slice

        ax = plot_ray_slice(
            simple_model, axis="z", value=0, bounds=bounds_xy,
            resolution=(16, 16), error_mode="bidirectional")

        assert ax is not None
        plt.close('all')

    @pytest.mark.parametrize("error_mode", ["coverage", "both"])
    def test_coverage_error_modes(self, simple_model, bounds_xy, error_mode):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_ray_slice, plot_ray_slice_segments

        segments = plot_ray_slice_segments(
            simple_model, axis="z", value=0, bounds=bounds_xy, n_rays=16,
            error_mode=error_mode)
        raster = plot_ray_slice(
            simple_model, axis="z", value=0, bounds=bounds_xy,
            resolution=(16, 16), error_mode=error_mode)

        assert segments is not None and raster is not None
        plt.close('all')

    def test_coverage_error_mode_accepts_explicit_domain(self, simple_model, bounds_xy):
        import matplotlib.pyplot as plt
        from aleathor.plotting import plot_ray_slice

        ax = plot_ray_slice(
            simple_model, axis="z", value=0, bounds=bounds_xy,
            resolution=(16, 16), error_mode="coverage",
            coverage_domain=(-5.0, 5.0))

        assert ax is not None
        plt.close('all')

    def test_invalid_error_mode_raises(self, simple_model, bounds_xy):
        from aleathor.plotting import plot_ray_slice_segments

        with pytest.raises(ValueError, match="error_mode"):
            plot_ray_slice_segments(
                simple_model, axis="z", value=0, bounds=bounds_xy,
                error_mode="full")

    def test_exported_from_package(self):
        import aleathor as ath

        assert callable(ath.plot_ray_slice_segments)


class TestContourBy:
    """Tests for contour_by parameter in plot_slice_filled and Model.plot."""

    def test_contour_by_cell(self, simple_model, bounds_xy):
        """Should accept contour_by='cell' without error."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, contour_by='cell')
        assert ax is not None
        plt.close('all')

    def test_contour_by_material(self, simple_model, bounds_xy):
        """Should accept contour_by='material' without error."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, contour_by='material')
        assert ax is not None
        plt.close('all')

    def test_default_contours_are_cell_boundaries(self, simple_model, bounds_xy):
        """Cell boundaries remain the default when coloring by material."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, color_by='material')
        assert ax is not None
        plt.close('all')

    def test_explicit_cell_contours_with_material_colors(self, simple_model, bounds_xy):
        """Should allow contour_by='cell' with color_by='material'."""
        import matplotlib.pyplot as plt
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        ax = plot_slice_filled(grid, color_by='material', contour_by='cell')
        assert ax is not None
        plt.close('all')

    def test_invalid_contour_by_raises(self, simple_model, bounds_xy):
        """Should raise ValueError for invalid contour_by value."""
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        with pytest.raises(ValueError, match="contour_by"):
            plot_slice_filled(grid, contour_by='invalid')

    def test_overlay_defaults_to_cell_contours(self, simple_model, bounds_xy):
        """Cell boundaries remain the default when an overlay is set."""
        import matplotlib.pyplot as plt
        import numpy as np
        from aleathor import plot_slice_filled

        grid = simple_model.slice.grid(axis="z", value=0, bounds=bounds_xy, resolution=(20, 20))
        overlay = np.random.rand(20, 20)
        ax = plot_slice_filled(grid, overlay=overlay)
        assert ax is not None
        plt.close('all')

    def test_model_plot_contour_by(self, simple_model, bounds_xy):
        """Model.plot() should accept and forward contour_by parameter."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy, contour_by='material')
        assert ax is not None
        plt.close('all')


class TestModelPlot:
    """Tests for Model.plot() method."""

    def test_z_slice(self, simple_model, bounds_xy):
        """Should plot XY slice at z=constant."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy)
        assert ax is not None
        plt.close('all')

    def test_y_slice(self, simple_model):
        """Should plot XZ slice at y=constant."""
        import matplotlib.pyplot as plt

        bounds = (-10, 10, -10, 10)
        ax = simple_model.plot(axis="y", value=0, bounds=bounds)
        assert ax is not None
        plt.close('all')

    def test_x_slice(self, simple_model):
        """Should plot YZ slice at x=constant."""
        import matplotlib.pyplot as plt

        bounds = (-10, 10, -10, 10)
        ax = simple_model.plot(axis="x", value=0, bounds=bounds)
        assert ax is not None
        plt.close('all')

    def test_arbitrary_plane(self, simple_model):
        """Should plot arbitrary plane slice."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(
            origin=(0, 0, 0),
            normal=(1, 1, 0),
            up=(0, 0, 1),
            bounds=(-10, 10, -10, 10)
        )
        assert ax is not None
        plt.close('all')

    def test_show_colors_false(self, simple_model, bounds_xy):
        """Should plot curves only when show_colors=False."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy, show_colors=False)
        assert ax is not None
        plt.close('all')

    def test_show_colors_false_keeps_equal_aspect(self, simple_model):
        """Contour-only plots should preserve slice coordinate proportions."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(
            axis="z",
            value=0,
            bounds=(-20, 20, -10, 10),
            show_colors=False,
        )
        assert ax.get_aspect() == 1.0
        assert ax.get_xlim() == (-20, 20)
        assert ax.get_ylim() == (-10, 10)
        plt.close('all')

    def test_color_by_cell_default(self, simple_model, bounds_xy):
        """Default coloring should use categorical cell colors."""
        import matplotlib.pyplot as plt
        import numpy as np

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy)
        values = set(np.asarray(ax.images[0].get_array().compressed(), dtype=int))
        assert values == {0, 1}
        plt.close('all')

    def test_color_by_material(self, simple_model, bounds_xy):
        """Should color by material with the new color_by option."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy, color_by='material')
        assert ax is not None
        plt.close('all')

    def test_color_by_density(self, simple_model, bounds_xy):
        """Should color by derived cell density."""
        import matplotlib.pyplot as plt
        import numpy as np

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy, color_by='density')
        values = set(np.asarray(ax.images[0].get_array().compressed(), dtype=float))
        assert {1.0, 10.0}.issubset(values)
        plt.close('all')

    def test_color_by_universe(self, simple_model, bounds_xy):
        """Should color by derived cell universe."""
        import matplotlib.pyplot as plt
        import numpy as np

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy, color_by='universe')
        values = set(np.asarray(ax.images[0].get_array().compressed(), dtype=int))
        assert values == {0}
        plt.close('all')

    def test_color_by_cell_respects_universe_depth(self):
        """Cell coloring should use cell IDs at the selected universe depth."""
        import matplotlib.pyplot as plt
        import numpy as np
        import aleathor as ath

        data = Path(__file__).parent / "data" / "nested_universes.inp"
        model = ath.read_mcnp(str(data))

        ax = model.plot(axis="z", value=0, bounds=(-6, 6, -6, 6), resolution=(25, 25),
                        color_by='cell')
        innermost = set(np.asarray(ax.images[0].get_array().compressed(), dtype=int))
        assert len(innermost) >= 3
        plt.close('all')

        ax = model.plot(axis="z", value=0, bounds=(-6, 6, -6, 6), resolution=(25, 25),
                        color_by='cell', universe_depth=0)
        root = set(np.asarray(ax.images[0].get_array().compressed(), dtype=int))
        assert root == {0}
        plt.close('all')

    def test_invalid_color_by_raises(self, simple_model, bounds_xy):
        """Should reject unsupported color fields."""
        with pytest.raises(ValueError, match="color_by"):
            simple_model.plot(axis="z", value=0, bounds=bounds_xy, color_by='volume')

    def test_default_z_zero(self, simple_model, bounds_xy):
        """Should default to z=0 when no plane specified."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(bounds=bounds_xy)
        assert ax is not None
        plt.close('all')

    def test_custom_title(self, simple_model, bounds_xy):
        """Should allow overriding the automatic slice title."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy, title="Custom slice")
        assert ax.get_title() == "Custom slice"
        plt.close('all')

    def test_empty_title_suppresses_auto_title(self, simple_model, bounds_xy):
        """An empty title should suppress the automatic slice title."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy, title="")
        assert ax.get_title() == ""
        plt.close('all')

    def test_save_to_file(self, simple_model, bounds_xy, tmp_path):
        """Should save plot to file."""
        import matplotlib.pyplot as plt

        filepath = tmp_path / "test_plot.png"
        simple_model.plot(axis="z", value=0, bounds=bounds_xy, save=str(filepath))

        assert filepath.exists()
        plt.close('all')

    def test_saved_plot_preserves_requested_grid_resolution(self, simple_model, bounds_xy, tmp_path):
        """The saved raster must not be limited by the display DPI."""
        import matplotlib.pyplot as plt
        import matplotlib.image as mpimg

        resolution = (1000, 1000)
        filepath = tmp_path / "high_resolution_plot.png"
        simple_model.plot(
            axis="z", value=0, bounds=bounds_xy,
            resolution=resolution, save=str(filepath),
        )

        image = mpimg.imread(filepath)
        assert image.shape[1] >= resolution[0]
        assert image.shape[0] >= resolution[1]
        plt.close('all')

    def test_show_contours_parameter(self, simple_model, bounds_xy):
        """Should support show_contours parameter."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy, show_contours=False)
        assert ax is not None
        plt.close('all')

    @pytest.mark.parametrize("option,value", [
        ("error_mode", "fast"),
        ("detect_errors", True),
        ("error_layers", "lines"),
        ("error_source", "validator"),
        ("show_errors", True),
        ("slice_error_report", {}),
        ("show_error_pixels", True),
        ("show_error_lines", True),
        ("overlap_color", "red"),
        ("undefined_color", "orange"),
        ("show_undefined_fill", True),
        ("undefined_fill_color", "magenta"),
        ("error_contour_style", "dashed"),
    ])
    def test_diagnostic_options_are_rejected(self, simple_model, bounds_xy,
                                             option, value):
        """Legacy diagnostic controls remain outside the plot API."""
        with pytest.raises(TypeError, match="model.analysis"):
            simple_model.plot(
                axis="z", value=0, bounds=bounds_xy, **{option: value})

    def test_errors_draws_verified_boundaries_without_witness_markers(
            self, simple_model):
        import aleathor as ath
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PathCollection

        bounds = (-8, 8, -8, 8)
        clean_baseline = simple_model.plot(
            axis="z", value=0, bounds=bounds, resolution=60)
        clean_ax = simple_model.plot(
            axis="z", value=0, bounds=bounds, resolution=60,
            errors=True)
        assert len(clean_ax.collections) == len(clean_baseline.collections)
        plt.close(clean_baseline.figure)
        plt.close(clean_ax.figure)

        model = ath.Model("gap and overlap")
        model.add_cell(region=-ath.XPlane(0), material=1, density=1)
        model.add_cell(
            region=-ath.Sphere(0, 0, 0, radius=0.6),
            material=2, density=1)
        bounds = (-1, 1, -1, 1)
        baseline = model.plot(axis="z", value=0, bounds=bounds,
                              resolution=60)
        ax = model.plot(axis="z", value=0, bounds=bounds,
                        resolution=60, errors=True)
        added = ax.collections[len(baseline.collections):]
        error_lines = [item for item in added
                       if isinstance(item, LineCollection) and
                       item.get_segments()]
        assert error_lines
        assert all(tuple(item.get_colors()[0][:3]) == pytest.approx(
            (211 / 255, 47 / 255, 47 / 255)) for item in error_lines)
        assert not any(isinstance(item, PathCollection) for item in added)
        plt.close(baseline.figure)
        plt.close(ax.figure)

    def test_error_mode_filtered_exact_coverage_contract(self):
        """The explicit exact-coverage API exposes its diagnostic contract.

        The boundary ambiguity filter may suppress provisional multi-coverage
        pixels, but the result must expose the coverage/component fields and
        error-line field used by error plots.
        """
        import aleathor as ath

        m = ath.Model("NestedOverlap")
        s_inner = ath.Sphere(0, 0, 0, radius=2.0)
        s_middle = ath.Sphere(0, 0, 0, radius=4.0)
        box = ath.RPP(-8, 8, -8, 8, -8, 8)
        m.add_cell(region=-s_middle, material=1, density=1.0, name="A")
        m.add_cell(region=-s_inner,  material=2, density=2.0, name="B")
        m.add_cell(region=-box & +s_middle, material=3, density=3.0, name="ambient")

        common = dict(axis="z", value=0, bounds=(-10, 10, -10, 10),
                      resolution=(80, 80))

        fast = m.analysis.coverage_grid(**common)
        assert 1 not in set(fast["errors"]), \
            "fast per-pixel pass should miss the nested overlap"

        thorough = m.analysis.exact_coverage_grid(**common)
        assert "coverage" in thorough
        assert "secondary_cell_ids" in thorough
        assert "error_components" in thorough
        assert "error_lines" in thorough
        assert len(thorough["coverage"]) == 80 * 80
        assert len(thorough["secondary_cell_ids"]) == 80 * 80

    def test_universe_depth_parameter(self, simple_model, bounds_xy):
        """Should support universe_depth parameter."""
        import matplotlib.pyplot as plt

        ax = simple_model.plot(axis="z", value=0, bounds=bounds_xy, universe_depth=0)
        assert ax is not None
        plt.close('all')


class TestModelPlotViews:
    """Tests for Model.plot_views() method."""

    def test_returns_figure(self, simple_model, bounds_3d):
        """Should return matplotlib Figure."""
        import matplotlib.pyplot as plt

        fig = simple_model.plot_views(bounds=bounds_3d)
        assert fig is not None
        plt.close('all')

    def test_creates_three_subplots(self, simple_model, bounds_3d):
        """Should create figure with 3 subplots."""
        import matplotlib.pyplot as plt

        fig = simple_model.plot_views(bounds=bounds_3d)
        assert len(fig.axes) == 3
        plt.close('all')

    def test_save_to_file(self, simple_model, bounds_3d, tmp_path):
        """Should save views to file."""
        import matplotlib.pyplot as plt

        filepath = tmp_path / "test_views.png"
        simple_model.plot_views(bounds=bounds_3d, save=str(filepath))

        assert filepath.exists()
        plt.close('all')


class TestTracePlotUniverseDepth:
    """Tests for plot_ray_path's universe_depth argument."""

    def _build_layered_model(self):
        import aleathor as ath
        m = ath.Model("layered")
        m.add_material(1, name="A", density=1.0)
        m.add_material(2, name="B", density=2.0)
        m.add_material(3, name="C", density=3.0)
        sa = ath.XPlane(-1.0)
        sb = ath.XPlane(1.0)
        outer = ath.RPP(-5, 5, -2, 2, -2, 2)
        m.add_cell(region=-outer & -sa,        material=1, density=1.0, name="a")
        m.add_cell(region=-outer & +sa & -sb,  material=2, density=2.0, name="b")
        m.add_cell(region=-outer & +sb,        material=3, density=3.0, name="c")
        return m

    def test_trace_result_stores_ray(self):
        m = self._build_layered_model()
        t = m.trace(start=(-5, 0, 0), end=(5, 0, 0))
        assert t.origin == (-5, 0, 0)
        # Unit direction along +x
        assert abs(t.direction[0] - 1.0) < 1e-12
        assert abs(t.direction[1]) < 1e-12
        assert abs(t.direction[2]) < 1e-12

    def test_trace_plot_default_depth(self):
        import matplotlib
        matplotlib.use("Agg")
        m = self._build_layered_model()
        t = m.trace(start=(-5, 0, 0), end=(5, 0, 0))
        ax = t.plot()
        assert ax is not None

    def test_trace_plot_depth_zero_merges_segments(self):
        import matplotlib
        matplotlib.use("Agg")
        from aleathor.plotting import _retarget_segments_to_depth
        m = self._build_layered_model()
        t = m.trace(start=(-5, 0, 0), end=(5, 0, 0))
        # No nesting here, so depth=0 should resolve to the same flat cells
        # but the retarget+merge call should still run cleanly.
        remapped = _retarget_segments_to_depth(
            m, t._raw_segments, t._origin, t._direction, 0
        )
        # Same-material adjacency is incidental; we just verify it doesn't blow up
        # and preserves total path length.
        original_len = sum(
            (s["t_exit"] - s["t_enter"])
            for s in t._raw_segments if s["t_exit"] < 1e30
        )
        new_len = sum(
            (s["t_exit"] - s["t_enter"])
            for s in remapped if s["t_exit"] < 1e30
        )
        assert abs(new_len - original_len) < 1e-9

    def test_trace_plot_universe_depth_requires_trace_result(self):
        import pytest
        from aleathor.plotting import plot_ray_path
        # Raw dict list, no ray geometry → must raise
        with pytest.raises(ValueError, match="universe_depth requires a TraceResult"):
            plot_ray_path(
                [{"t_enter": 0.0, "t_exit": 1.0, "cell_id": 1, "material_id": 1}],
                universe_depth=0,
            )
