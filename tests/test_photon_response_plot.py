# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import unittest

from aleathor.nucdata import MacroscopicPhotonProductionMatrix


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
        energies = np.array([9., 10., 14., 20.])
        previous = None
        for bin_count in (100, 10000):
            response = material.macroscopic_photon_production_matrix(
                energies, np.linspace(0, 20, bin_count + 1))
            self.assertIsNone(response.channel_values)
            line_values = response.discrete_line_values[channel]
            self.assertEqual(line_values[0], 0.)  # Below excitation threshold.
            self.assertTrue(np.all(line_values[1:] > 0.))
            np.testing.assert_allclose(
                response.discrete_line_energies[channel, 1:], 8.8719, atol=1e-8)
            if previous is not None:
                np.testing.assert_array_equal(line_values, previous)
            previous = line_values.copy()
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

        # Out-of-range lines must not be added to the displayed spectrum.
        narrow = material.macroscopic_photon_production_matrix(energies, [0., 8.])
        self.assertTrue(np.all(narrow.discrete_line_values[channel] == 0.))


if __name__ == "__main__":
    unittest.main()
