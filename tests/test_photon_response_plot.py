# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import unittest
from dataclasses import replace

from aleathor.nucdata import (MacroscopicPhotonProductionMatrix,
                             PhotonSourceSpectrum, _PhotonSourceEvaluator)


def line_response(energies, edges):
    """Two coincident fixed lines, a nearby line, and a moving line."""
    energies = np.asarray(energies)
    line_energies = np.array([np.full_like(energies, 1.2),
                              np.full_like(energies, 1.2),
                              np.full_like(energies, 1.7),
                              0.5 + 0.4 * energies])
    line_values = np.array([np.where(energies >= 2, energies, 0),
                           2 * energies, 3 * energies, energies])
    values = np.full((len(energies), len(edges) - 1), 0.1)
    for row in range(len(energies)):
        for energy, value in zip(line_energies[:, row], line_values[:, row]):
            index = np.searchsorted(edges, energy, side="right") - 1
            if energy == edges[-1]:
                index = len(edges) - 2
            if 0 <= index < values.shape[1]:
                values[row, index] += value
    inside = (line_energies >= edges[0]) & (line_energies <= edges[-1])
    total = line_values.sum(axis=0) + 0.1 * values.shape[1]
    return MacroscopicPhotonProductionMatrix(
        neutron_energies=energies, photon_edges=np.asarray(edges),
        values=values, standard_error=np.full_like(values, 0.01),
        production_total=total, accounted_total=total,
        collision_total=total, samples_per_channel=1, seed=1,
        aggregate_available=True, native_grid_consistent=True,
        discrete_line_energies=line_energies,
        discrete_line_values=np.where(inside, line_values, 0),
        discrete_line_fixed=np.array([True, True, True, False]))


class PhotonSourceLineTests(unittest.TestCase):
    def test_fixed_lines_conserve_rates_and_leave_moving_lines_in_bins(self):
        flux = np.array([1., 4., 2.])
        for edges in (np.array([0., 2., 4.]), np.linspace(0., 4., 41)):
            response = line_response([1., 2., 4.], edges)
            plain = response.fold(flux)
            source = response.fold(flux, include_lines=True)
            np.testing.assert_array_equal(source.rates, plain.rates)
            np.testing.assert_array_equal(source.standard_error, plain.standard_error)
            np.testing.assert_array_equal(source.discrete_line_energies, [1.2, 1.7])
            # Trapezoidal neutron weights times flux: [0.5, 6, 2].
            np.testing.assert_allclose(source.discrete_line_rates, [61., 61.5])
            self.assertAlmostEqual(source.remaining_rates.sum(), 20.5 + 0.85 * (len(edges) - 1))
            bins = np.searchsorted(edges, source.discrete_line_energies, side="right") - 1
            deposited = np.bincount(bins, weights=source.discrete_line_rates,
                                    minlength=len(source.rates))
            np.testing.assert_allclose(source.remaining_rates + deposited, source.rates)
            self.assertAlmostEqual(source.outside_range_rate_density, 0.)
            self.assertAlmostEqual(source.aggregate_gap_rate_density, 0.)
            for array in (source.discrete_line_energies, source.discrete_line_rates,
                          source.remaining_rates):
                self.assertFalse(array.flags.writeable)

    def test_streaming_lines_match_matrix_fold_and_respect_memory_budget(self):
        class Nuclide:
            def photon_productions(self):
                return [None] * 4

        class Material:
            _components = [(Nuclide(), 1.)]

            def macroscopic_photon_production_matrix(self, energies, edges, **kwargs):
                self.assert_lines = kwargs["include_lines"]
                return line_response(energies, edges)

        energies = np.array([1., 2., 4.])
        flux = np.array([1., 4., 2.])
        edges = np.array([0., 2., 4.])
        expected = line_response(energies, edges).fold(flux, include_lines=True)
        for chunk_size in (1, 2, 3):
            evaluator = _PhotonSourceEvaluator(Material(), energies, flux, edges,
                                               1, 1, False, chunk_size,
                                               include_lines=True)
            rates, errors, status, decoded, aggregate, lines = evaluator.total()
            self.assertTrue(evaluator.material.assert_lines)
            np.testing.assert_allclose(rates, expected.rates)
            np.testing.assert_allclose(errors, expected.standard_error)
            np.testing.assert_allclose(lines[0], expected.discrete_line_energies)
            np.testing.assert_allclose(lines[1], expected.discrete_line_rates)
            self.assertAlmostEqual(decoded, expected.decoded_production_rate_density)
            self.assertAlmostEqual(aggregate, expected.aggregate_production_rate_density)
        evaluator.memory_budget_bytes = 100
        with self.assertRaisesRegex(MemoryError, "memory_budget_bytes"):
            evaluator.total()

    def test_missing_metadata_zero_flux_and_no_fixed_lines(self):
        response = line_response([1., 2., 4.], [0., 2., 4.])
        for field in ("discrete_line_fixed", "discrete_line_energies", "discrete_line_values"):
            with self.assertRaisesRegex(ValueError, "retained line metadata"):
                replace(response, **{field: None}).fold(np.ones(3), include_lines=True)
        for response, flux in ((response, np.zeros(3)),
                               (replace(response, discrete_line_fixed=np.zeros(4, dtype=bool)),
                                np.ones(3))):
            source = response.fold(flux, include_lines=True)
            self.assertEqual(len(source.discrete_line_rates), 0)
            np.testing.assert_array_equal(source.remaining_rates, source.rates)

    def test_plot_uses_exact_energies_and_nonuniform_bin_edges(self):
        response = line_response([1., 2., 4.], [0., 1., 2., 4.])
        source = response.fold(np.ones(3), include_lines=True)
        fig, ax = plt.subplots()
        try:
            source.plot(ax=ax, discrete_lines=True, color="purple")
            stairs = ax.patches[0].get_data()
            np.testing.assert_array_equal(stairs.edges, source.photon_edges)
            np.testing.assert_array_equal(stairs.values, source.remaining_rates)
            segments = np.asarray(ax.collections[0].get_segments())
            np.testing.assert_array_equal(segments[:, 1, 0], [1.2, 1.7])
            np.testing.assert_array_equal(segments[:, 1, 1], source.discrete_line_rates)
            fig.canvas.draw()
            ax.clear()
            source.plot(ax=ax)
            np.testing.assert_array_equal(ax.patches[0].get_data().values, source.rates)
            self.assertEqual(len(ax.collections), 0)
        finally:
            plt.close(fig)
        with self.assertRaisesRegex(ValueError, "include_lines=True"):
            response.fold(np.ones(3)).plot(discrete_lines=True)

    def test_bin_boundaries_range_and_invalid_decomposition(self):
        source = PhotonSourceSpectrum(
            photon_edges=np.array([0., 1., 2.]), rates=np.array([1., 5.]),
            standard_error=np.zeros(2), discrete_line_energies=np.array([0., 1., 2.]),
            discrete_line_rates=np.array([1., 2., 3.]))
        np.testing.assert_array_equal(source.remaining_rates, [0., 0.])
        with self.assertRaisesRegex(ValueError, "exceed"):
            replace(source, discrete_line_rates=np.array([2., 2., 3.]))
        with self.assertRaisesRegex(ValueError, "inside"):
            replace(source, discrete_line_energies=np.array([-1., 1., 2.]))
        restricted = line_response([1., 2., 4.], [0., 1.5]).fold(
            np.ones(3), include_lines=True)
        np.testing.assert_array_equal(restricted.discrete_line_energies, [1.2])
        self.assertGreater(restricted.outside_range_rate_density, 0.)


def check_discrete_lines(bin_count, log_norm):
    edges = np.linspace(0, 20, bin_count + 1)
    # Nonzero continuum everywhere: neighbourhood detection cannot find a line.
    values = np.full((3, bin_count), 0.1)
    photon_energy = 5.037
    line_bin = np.searchsorted(edges, photon_energy, side="right") - 1
    values[[0, 2], line_bin] += [1, 4]
    original = values.copy()
    total = values.sum(axis=1)
    response = MacroscopicPhotonProductionMatrix(
        neutron_energies=np.array([1., 2., 3.]), photon_edges=edges,
        values=values, standard_error=np.zeros_like(values),
        production_total=total, accounted_total=total,
        collision_total=total, samples_per_channel=128, seed=23,
        # Coincident channels must add, not hide one another; the middle
        # neutron-energy row is inactive and must not be bridged.
        discrete_line_energies=np.full((2, 3), photon_energy),
        discrete_line_values=np.array([[.25, 0., 1.], [.75, 0., 3.]]),
    )
    fig, ax = plt.subplots(figsize=(4, 3), dpi=80)
    try:
        response.plot(ax=ax, log_norm=log_norm, cmap="plasma")
        mesh, lines = ax.collections
        assert isinstance(lines, LineCollection)
        assert lines.norm is mesh.norm
        assert lines.cmap is mesh.cmap
        np.testing.assert_array_equal(lines.get_array(), [1, 4])
        np.testing.assert_allclose(lines.get_linewidths(), [1.5])
        segments = np.asarray(lines.get_segments())
        np.testing.assert_allclose(segments[:, :, 0], [[.5, 1.5], [2.5, 3.5]])
        np.testing.assert_allclose(segments[:, :, 1],
                                   photon_energy)
        # Exercise rendering at two resolutions and both axis scales.
        fig.canvas.draw()
        ax.set_xscale("linear")
        ax.set_yscale("linear")
        fig.set_dpi(160)
        fig.canvas.draw()
        np.testing.assert_array_equal(response.values, original)
        ax.clear()
        response.plot(ax=ax, discrete_lines=False)
        assert len(ax.collections) == 1
    finally:
        plt.close(fig)


class PhotonResponsePlotTests(unittest.TestCase):
    def test_discrete_lines_remain_visible_inside_continuum_without_bridging_gaps(self):
        for bin_count in (100, 10000):
            for log_norm in (False, True):
                with self.subTest(bin_count=bin_count, log_norm=log_norm):
                    check_discrete_lines(bin_count, log_norm)

    def test_oxygen_line_survives_continuum_and_is_independent_of_binning(self):
        from pathlib import Path
        from runpy import run_path
        from aleathor.nucdata import NucMaterial, Nuclide, XsDir

        prepare = Path(__file__).resolve().parents[1] / "examples/data/ace/prepare.py"
        if not prepare.is_file():
            self.skipTest("bundled oxygen ACE data unavailable")
        xsdir = run_path(str(prepare))["prepare_data"]()
        oxygen = Nuclide(XsDir(str(xsdir)), "8016.32c")
        channel = next(c["index"] for c in oxygen.photon_productions()
                       if c["mt"] == 4001)
        material = NucMaterial().add(oxygen, number_density=.08)
        below = material.macroscopic_photon_production_matrix([9.], [0., 20.])
        self.assertTrue(below.discrete_line_fixed[channel])
        self.assertEqual(below.discrete_line_values[channel, 0], 0.)
        energies = np.array([9., 10., 14., 20.])
        previous = None
        previous_fold = None
        flux = np.array([1., 4., 2., 0.5])
        for bin_count in (100, 10000):
            response = material.macroscopic_photon_production_matrix(
                energies, np.linspace(0, 20, bin_count + 1))
            self.assertIsNone(response.channel_values)
            self.assertTrue(response.discrete_line_fixed[channel])
            line_values = response.discrete_line_values[channel]
            self.assertEqual(line_values[0], 0.)  # Below excitation threshold.
            self.assertTrue(np.all(line_values[1:] > 0.))
            np.testing.assert_allclose(
                response.discrete_line_energies[channel, 1:], 8.8719, atol=1e-8)
            if previous is not None:
                np.testing.assert_array_equal(line_values, previous)
            previous = line_values.copy()
            folded = response.fold(flux, include_lines=True)
            if previous_fold is not None:
                np.testing.assert_array_equal(
                    folded.discrete_line_energies, previous_fold.discrete_line_energies)
                np.testing.assert_allclose(
                    folded.discrete_line_rates, previous_fold.discrete_line_rates)
            previous_fold = folded
            fig = response.plot()
            try:
                segments = np.asarray(fig.axes[0].collections[1].get_segments())
                matching = np.isclose(segments[:, 0, 1], 8.8719, atol=1e-8)
                self.assertEqual(np.count_nonzero(matching), 3)
                self.assertTrue(np.any(segments[matching, 1, 0] >= 20.))
            finally:
                plt.close(fig)

        # Oxygen's supported distributions are integrated directly, independent
        # of sample count, seed and retained plot metadata.
        edges = np.linspace(0, 20, 101)
        with_lines = material.macroscopic_photon_production_matrix(
            energies, edges, samples_per_channel=32, seed=23)
        without_lines = material.macroscopic_photon_production_matrix(
            energies, edges, samples_per_channel=1, seed=99, include_lines=False)
        self.assertIsNone(without_lines.discrete_line_values)
        np.testing.assert_array_equal(with_lines.values, without_lines.values)
        np.testing.assert_array_equal(
            with_lines.standard_error, without_lines.standard_error)
        self.assertTrue(np.all(with_lines.standard_error == 0.))
        np.testing.assert_array_equal(
            with_lines.fold(np.ones(4)).rates,
            without_lines.fold(np.ones(4)).rates)

        from aleathor.experimental.spectra import NeutronSpectrum
        expected = with_lines.fold(flux, include_lines=True)
        for chunk_size in (1, 3):
            source = material.photon_source(
                NeutronSpectrum.pointwise(energies, flux), edges,
                include_lines=True, chunk_size=chunk_size)
            np.testing.assert_allclose(source.rates, expected.rates)
            np.testing.assert_allclose(source.remaining_rates, expected.remaining_rates,
                                       atol=1e-14)
            np.testing.assert_array_equal(
                source.discrete_line_energies, expected.discrete_line_energies)
            np.testing.assert_allclose(source.discrete_line_rates, expected.discrete_line_rates)
            np.testing.assert_array_equal(source.standard_error, expected.standard_error)
            self.assertAlmostEqual(source.total_rate_density,
                                   source.decoded_production_rate_density)
            # Attribution still includes each line exactly once.
            self.assertAlmostEqual(source.contributors().total, source.total_rate_density)

        # Out-of-range lines must not be added to the displayed spectrum.
        narrow = material.macroscopic_photon_production_matrix(energies, [0., 8.])
        self.assertTrue(np.all(narrow.discrete_line_values[channel] == 0.))
        narrow_source = narrow.fold(flux, include_lines=True)
        self.assertFalse(np.any(np.isclose(narrow_source.discrete_line_energies, 8.8719)))


if __name__ == "__main__":
    unittest.main()
