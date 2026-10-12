# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the nuclear data module."""

import os
import numpy as np
import pytest
import aleathor as ath
from aleathor.nucdata import (
    XsDir, Nuclide, ThermalScattering, NucMaterial, Multigroup,
    MacroscopicPhotonProductionMatrix, MacroscopicPhotonProductionCurve,
    PhotonSourceSpectrum,
    parse_zaid, reaction_classify,
)


def test_hybrid_photon_source_on_pinned_njoy07_fixture():
    path = os.environ.get("ALEATHOR_NJOY07_XSDIR")
    if not path or not os.path.isfile(path):
        pytest.skip("set ALEATHOR_NJOY07_XSDIR for the pinned photon fixture")
    nuclide = Nuclide(XsDir(path), "92235.00c")
    material = NucMaterial().add(nuclide, 0.01)
    energies = np.array([1.0, 2.0, 3.0])
    edges = np.array([0.0, 0.771, 1.0, 3.0, 12.0])
    flux = np.array([1.0, 2.0, 1.0])
    response = material.macroscopic_photon_production_matrix(
        energies, edges, samples_per_channel=128,
        include_channels=True)
    line = next(i for i, channel in enumerate(response.channels)
                if channel["mt"] == 4001)
    assert response.channel_values[line, 0, 0] == 0.0
    assert response.channel_values[line, 0, 1] > 0.0
    assert response.channel_standard_error[line, 0].sum() == 0.0
    exact = material.macroscopic_photon_production_matrix(
        energies, edges, samples_per_channel=1)
    np.testing.assert_allclose(exact.values, response.values, rtol=0, atol=1e-14)
    assert np.all(exact.standard_error == 0.0)

    from aleathor.experimental.spectra import NeutronSpectrum
    source = material.photon_source(
        NeutronSpectrum.pointwise(energies, flux), edges,
        samples_per_channel=128, chunk_size=1)
    np.testing.assert_allclose(source.rates, response.fold(flux).rates,
                               rtol=0, atol=1e-14)
    assert source.coverage_status == "verified"
    assert source.decoded_production_rate_density >= \
        source.total_rate_density - 1e-12
    assert source.outside_range_rate_density >= -1e-12
    assert source.aggregate_production_rate_density is not None
    joint = source.contributors(
        group_by=("isotope", "reaction", "neutron_interval"))
    assert joint.total == pytest.approx(source.total_rate_density)
    assert len(joint.records) > 0
    material.add(nuclide, 0.01)
    after_mutation = source.contributors(
        group_by=("isotope", "reaction", "neutron_interval"))
    assert after_mutation.total == pytest.approx(joint.total)


class TestParseZaid:
    """Tests for ZAID parsing."""

    def test_continuous_neutron(self):
        result = parse_zaid("92235.80c")
        assert result["Z"] == 92
        assert result["A"] == 235
        assert result["metastable"] == 0
        assert result["type"] == "continuous_neutron"

    def test_photoatomic(self):
        result = parse_zaid("1000.12p")
        assert result["Z"] == 1
        assert result["A"] == 0
        assert result["type"] == "photoatomic"

    def test_invalid_zaid(self):
        with pytest.raises(ValueError):
            parse_zaid("invalid")


class TestReactionClassify:
    """Tests for reaction classification."""

    def test_elastic(self):
        assert reaction_classify(2) == "scatter"

    def test_fission(self):
        assert reaction_classify(18) == "multiply"

    def test_capture(self):
        assert reaction_classify(102) == "absorption"

    def test_n2n(self):
        assert reaction_classify(16) == "multiply"

    def test_inelastic(self):
        # MT=51 is inelastic level 1
        assert reaction_classify(51) == "scatter"


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("path, expected", [
    (r"C:\data\ace\xsdir", "C:/data/ace/xsdir"),
    (r"\\server\data\xsdir", "//server/data/xsdir"),
    (r"data\ace\xsdir", "data/ace/xsdir"),
])
def test_xsdir_normalizes_windows_paths_for_relative_ace_files(
        monkeypatch, directory, path, expected):
    from pathlib import PureWindowsPath
    from types import SimpleNamespace
    from aleathor import nucdata

    calls = []
    native = object()

    def load(path, *, directory):
        calls.append((path, directory))
        return native

    # Emulate Windows only in this module, without changing the host platform.
    monkeypatch.setattr(nucdata, "os", SimpleNamespace(name="nt", fspath=os.fspath))
    monkeypatch.setattr(nucdata, "_alea", SimpleNamespace(XsDir=load))
    for value in (path, PureWindowsPath(path)):
        assert nucdata.XsDir(value, directory=directory)._xsdir is native
    assert calls == [(expected, directory)] * 2


def test_xsdir_preserves_posix_backslashes_in_filenames(monkeypatch):
    from types import SimpleNamespace
    from aleathor import nucdata

    calls = []
    monkeypatch.setattr(nucdata, "os", SimpleNamespace(name="posix", fspath=os.fspath))
    monkeypatch.setattr(nucdata, "_alea", SimpleNamespace(
        XsDir=lambda path, **kwargs: calls.append(path)))
    nucdata.XsDir(r"/data/ace\tables/xsdir")
    assert calls == [r"/data/ace\tables/xsdir"]


class TestXsDir:
    """Tests for XsDir (require nuclear data files, skip if unavailable)."""

    @pytest.fixture
    def xsdir_path(self):
        """Try to find an xsdir file. Skip test if not available."""
        import os
        paths = [
            os.environ.get("ALEATHOR_DATAPATH", ""),
            os.path.expanduser("~/nuclear_data/xsdir"),
            "/opt/nuclear_data/xsdir",
        ]
        for p in paths:
            if p and os.path.exists(p):
                return p
        pytest.skip("No xsdir file found (set ALEATHOR_DATAPATH env var)")

    def test_load(self, xsdir_path):
        xsdir = XsDir(xsdir_path)
        assert xsdir.count > 0

    def test_find(self, xsdir_path):
        xsdir = XsDir(xsdir_path)
        entry = xsdir.find("92235.80c")
        if entry is None:
            pytest.skip("92235.80c not in xsdir")
        assert entry["zaid"] == "92235.80c"
        assert entry["awr"] > 0

    def test_find_exact_temperature(self, xsdir_path):
        xsdir = XsDir(xsdir_path)
        entry = xsdir.find("92235.80c")
        if entry is None:
            pytest.skip("92235.80c not in xsdir")
        selected = xsdir.find_temperature(
            entry["zaid"], entry["temperature"])
        bracket = xsdir.find_temperature_bracket(
            entry["zaid"], entry["temperature"])
        assert selected["zaid"] == entry["zaid"]
        assert bracket["lower"]["zaid"] == entry["zaid"]
        assert bracket["upper"]["zaid"] == entry["zaid"]
        assert bracket["upper_fraction"] == 0.0

    def test_contains(self, xsdir_path):
        xsdir = XsDir(xsdir_path)
        # At least one nuclide should exist
        assert xsdir.count > 0

    def test_invalid_path(self):
        with pytest.raises(IOError):
            XsDir("/nonexistent/xsdir")


class TestNuclide:
    """Tests for Nuclide (require nuclear data files)."""

    @pytest.fixture
    def xsdir(self):
        import os
        path = os.environ.get("ALEATHOR_DATAPATH", "")
        if not path or not os.path.exists(path):
            pytest.skip("No xsdir file found (set ALEATHOR_DATAPATH env var)")
        return XsDir(path)

    @pytest.fixture
    def u235(self, xsdir):
        if xsdir.find("92235.80c") is None:
            pytest.skip("92235.80c not available")
        return Nuclide(xsdir, "92235.80c")

    def test_properties(self, u235):
        assert u235.Z == 92
        assert u235.A == 235
        assert u235.awr > 0
        assert u235.kT_MeV >= 0
        assert u235.n_energies > 0
        assert u235.n_reactions > 0

    def test_xs_total(self, u235):
        sigma = u235.xs_total(1.0)
        assert sigma > 0

    def test_xs_absorption(self, u235):
        sigma = u235.xs_absorption(1.0)
        assert sigma > 0

    def test_xs_elastic(self, u235):
        sigma = u235.xs_elastic(1.0)
        assert sigma > 0

    def test_fissile(self, u235):
        assert u235.is_fissile
        nu = u235.nu_bar(1.0)
        assert nu > 2.0  # U-235 nu_bar ~ 2.4

    def test_energy_grid(self, u235):
        grid = u235.energy_grid()
        assert len(grid) == u235.n_energies
        # Should be ascending
        assert grid[0] < grid[-1]

    def test_reactions(self, u235):
        rxns = u235.reactions()
        assert len(rxns) == u235.n_reactions
        for rxn in rxns:
            assert "mt" in rxn
            assert "q_value" in rxn

    def test_repr(self, u235):
        r = repr(u235)
        assert "92235" in r

    def test_invalid_zaid(self, xsdir):
        with pytest.raises(ValueError):
            Nuclide(xsdir, "99999.00c")

    def test_doppler_rejects_urr_before_native_call(self):
        class FakeNativeNuclide:
            has_urr = True

            def doppler_broaden(self, _kT):
                raise AssertionError("native broadening must not be called")

        nuclide = object.__new__(Nuclide)
        nuclide._nuc = FakeNativeNuclide()
        with pytest.raises(ValueError, match="URR probability tables"):
            nuclide.doppler_broaden(1e-7)

    def test_fission_yield_variants_delegate_to_native_data(self):
        class FakeNativeNuclide:
            def nu_bar(self, energy):
                return energy + 2.0

            def prompt_nu_bar(self, energy):
                return energy + 1.9

            def delayed_nu_bar(self, energy):
                return 0.1

        nuclide = object.__new__(Nuclide)
        nuclide._nuc = FakeNativeNuclide()
        assert nuclide.nu_bar(0.5) == pytest.approx(2.5)
        assert nuclide.prompt_nu_bar(0.5) == pytest.approx(2.4)
        assert nuclide.delayed_nu_bar(0.5) == pytest.approx(0.1)

    def test_capability_report_decodes_masks_and_issue(self):
        class FakeNativeNuclide:
            def capabilities(self):
                return {
                    "available_mask": (1 << 0) | (1 << 7),
                    "missing_mask": 1 << 9,
                    "issue": 2,
                    "component_index": -1,
                    "mt": 0,
                    "law": 0,
                    "detail": "photon production unavailable",
                }

        nuclide = object.__new__(Nuclide)
        nuclide._nuc = FakeNativeNuclide()
        report = nuclide.capabilities()
        assert report["available"] == ("stationary_elastic", "neutron_emission")
        assert report["missing"] == ("photon_production",)
        assert report["issue"] == "unsupported_capability"
        assert not report["ready"]

    def test_photon_production_audit_delegates_tolerances(self):
        class FakeNativeNuclide:
            def photon_production_audit(self, **kwargs):
                assert kwargs == {
                    "relative_tolerance": 1e-3,
                    "absolute_tolerance": 1e-12,
                }
                return {
                    "aggregate_available": True,
                    "native_grid_consistent": True,
                    "maximum_absolute_difference": 2e-8,
                    "maximum_relative_difference": 3e-7,
                    "worst_energy": 14.0,
                    "worst_energy_index": 10,
                }

        nuclide = object.__new__(Nuclide)
        nuclide._nuc = FakeNativeNuclide()
        audit = nuclide.photon_production_audit(
            relative_tolerance=1e-3,
            absolute_tolerance=1e-12,
        )
        assert audit["aggregate_available"]
        assert audit["native_grid_consistent"]
        assert audit["worst_energy"] == 14.0


class TestThermalScattering:
    def test_bulk_lookup_validates_kind_and_shape_before_native_call(self):
        table = object.__new__(ThermalScattering)
        table._thermal = object()
        with pytest.raises(ValueError, match="reaction must be"):
            table.xs_values("capture", [1e-8])
        with pytest.raises(ValueError, match="one-dimensional"):
            table.xs_values("total", [[1e-8]])


class TestNucMaterial:
    """Tests for NucMaterial (require nuclear data files)."""

    @pytest.fixture
    def xsdir(self):
        import os
        path = os.environ.get("ALEATHOR_DATAPATH", "")
        if not path or not os.path.exists(path):
            pytest.skip("No xsdir file found (set ALEATHOR_DATAPATH env var)")
        return XsDir(path)

    def test_create(self):
        mat = NucMaterial()
        assert mat is not None

    def test_add_temperature_mix_tracks_weighted_components(self):
        calls = []

        class FakeNativeMaterial:
            def add_temperature_mix(self, *args):
                calls.append(args)

        lower = object.__new__(Nuclide)
        lower._nuc = object()
        upper = object.__new__(Nuclide)
        upper._nuc = object()
        material = object.__new__(NucMaterial)
        material._mat = FakeNativeMaterial()
        material._components = []

        returned = material.add_temperature_mix(lower, upper, 0.25, 0.08)

        assert returned is material
        assert calls == [(lower._nuc, upper._nuc, 0.25, 0.08)]
        assert material._components == [(lower, 0.06), (upper, 0.02)]

    def test_add_and_query(self, xsdir):
        if xsdir.find("92235.80c") is None:
            pytest.skip("92235.80c not available")
        u235 = Nuclide(xsdir, "92235.80c")
        mat = NucMaterial()
        mat.add(u235, 0.048)
        sigma_t = mat.xs_total(1.0)
        assert sigma_t > 0
        mfp = mat.mean_free_path(1.0)
        assert mfp > 0

    def test_chaining(self, xsdir):
        if xsdir.find("92235.80c") is None:
            pytest.skip("92235.80c not available")
        u235 = Nuclide(xsdir, "92235.80c")
        mat = NucMaterial()
        result = mat.add(u235, 0.048)
        assert result is mat


class TestPhotonResponse:
    """Unit and normalization contracts independent of external ACE files."""

    def test_window_curve_and_flux_folding(self):
        import numpy as np

        response = MacroscopicPhotonProductionMatrix(
            neutron_energies=np.array([1.0, 2.0, 3.0]),
            photon_edges=np.array([0.0, 1.0, 2.0]),
            values=np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]),
            standard_error=np.full((3, 2), 0.1),
            production_total=np.array([3.0, 6.0, 9.0]),
            accounted_total=np.array([3.0, 6.0, 9.0]),
            collision_total=np.array([10.0, 10.0, 10.0]),
            samples_per_channel=100,
            seed=7,
        )

        assert response.channels_complete
        np.testing.assert_allclose(response.photon_range_fraction, 1.0)
        with pytest.raises(ValueError, match="exactly one"):
            response.window_curve()

        source = response.fold(np.ones(3))
        np.testing.assert_allclose(source.rates, [4.0, 8.0])
        assert source.total_rate_density == pytest.approx(12.0)
        np.testing.assert_allclose(source.integrate_volume(2.5), [10.0, 20.0])

    def test_native_audit_controls_completeness_on_off_grid_values(self):
        import numpy as np

        response = MacroscopicPhotonProductionMatrix(
            neutron_energies=np.array([1.5]),
            photon_edges=np.array([0.0, 1.0]),
            values=np.array([[0.994]]),
            standard_error=np.zeros((1, 1)),
            production_total=np.array([1.0]),
            accounted_total=np.array([0.994]),
            collision_total=np.array([2.0]),
            samples_per_channel=10,
            seed=1,
            aggregate_available=True,
            native_grid_consistent=True,
        )

        assert response.channels_complete
        assert response.maximum_requested_grid_relative_difference \
            == pytest.approx(0.006)

    def test_source_separates_unverified_channels_and_out_of_range_photons(self):
        response = MacroscopicPhotonProductionMatrix(
            neutron_energies=np.array([1.0, 2.0, 3.0]),
            photon_edges=np.array([0.0, 1.0, 2.0]),
            values=np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]),
            standard_error=np.zeros((3, 2)),
            production_total=np.array([4.0, 8.0, 12.0]),
            accounted_total=np.array([4.0, 8.0, 12.0]),
            collision_total=np.ones(3), samples_per_channel=1, seed=1,
            aggregate_available=False, native_grid_consistent=True,
        )
        assert response.coverage_status == "unverified"
        assert not response.channels_complete
        assert np.isnan(response.maximum_requested_grid_relative_difference)
        source = response.fold(np.ones(3))
        assert source.coverage_status == "unverified"
        assert source.total_rate_density == pytest.approx(12.0)
        assert source.decoded_production_rate_density == pytest.approx(16.0)
        assert source.outside_range_rate_density == pytest.approx(4.0)
        assert source.aggregate_production_rate_density is None
        assert source.aggregate_gap_rate_density is None

        inconsistent = MacroscopicPhotonProductionMatrix(
            neutron_energies=response.neutron_energies,
            photon_edges=response.photon_edges,
            values=response.values, standard_error=response.standard_error,
            production_total=np.array([5.0, 9.0, 13.0]),
            accounted_total=response.accounted_total,
            collision_total=response.collision_total,
            samples_per_channel=1, seed=1,
            aggregate_available=True, native_grid_consistent=False,
        )
        assert inconsistent.coverage_status == "inconsistent"
        source = inconsistent.fold(np.ones(3))
        assert source.aggregate_production_rate_density == pytest.approx(18.0)
        assert source.aggregate_gap_rate_density == pytest.approx(2.0)

    def test_material_allows_unverified_audit_but_rejects_failed_audit(self):
        class FakeNuclide:
            def photon_productions(self):
                return ({"parent_mt": 102},)

        class FakeNative:
            aggregate_available = False
            consistent = True

            def macroscopic_photon_production_matrix(self, energies, edges, **_kwargs):
                return {
                    "values": np.ones((len(energies), len(edges) - 1)),
                    "standard_error": np.zeros((len(energies), len(edges) - 1)),
                    "production_total": np.ones(len(energies)),
                    "accounted_total": np.ones(len(energies)),
                    "collision_total": np.ones(len(energies)),
                    "aggregate_available": self.aggregate_available,
                    "native_grid_consistent": self.consistent,
                }

        native = FakeNative()
        material = object.__new__(NucMaterial)
        material._mat = native
        material._components = [(FakeNuclide(), 1.0)]
        response = material.macroscopic_photon_production_matrix([1.0, 2.0], [0.0, 1.0])
        assert response.coverage_status == "unverified"
        native.aggregate_available = True
        native.consistent = False
        with pytest.raises(RuntimeError, match="native ACE energy grid"):
            material.macroscopic_photon_production_matrix([1.0, 2.0], [0.0, 1.0])
        partial = material.macroscopic_photon_production_matrix(
            [1.0, 2.0], [0.0, 1.0], allow_partial=True)
        assert partial.coverage_status == "inconsistent"

    def test_single_window_collision_yield_masks_zero_total(self):
        import numpy as np

        curve = MacroscopicPhotonProductionCurve(
            neutron_energies=np.array([1.0, 2.0]),
            photon_window=(0.9, 1.1),
            values=np.array([0.2, 0.0]),
            standard_error=np.array([0.01, 0.0]),
            production_total=np.array([0.3, 0.0]),
            accounted_total=np.array([0.3, 0.0]),
            collision_total=np.array([2.0, 0.0]),
            samples_per_channel=100,
            seed=3,
        )
        result = curve.yield_per_collision
        assert result[0] == pytest.approx(0.1)
        assert np.isnan(result[1])

    def test_fold_rejects_non_differential_or_unsorted_input(self):
        import numpy as np

        response = MacroscopicPhotonProductionMatrix(
            neutron_energies=np.array([2.0, 1.0]),
            photon_edges=np.array([0.0, 1.0]),
            values=np.ones((2, 1)), standard_error=np.zeros((2, 1)),
            production_total=np.ones(2), accounted_total=np.ones(2),
            collision_total=np.ones(2),
            samples_per_channel=10, seed=1,
        )
        with pytest.raises(ValueError, match="strictly increasing"):
            response.fold(np.ones(2))
        with pytest.raises(ValueError, match="flux_unit"):
            response.fold(np.ones(2), flux_unit="n/cm2/s")

    def test_multiple_windows_share_non_overlapping_response_calculation(self):
        import numpy as np

        class FakeNativeMaterial:
            def __init__(self):
                self.calls = []

            def macroscopic_photon_production_matrix(self, energies, edges, **kwargs):
                edges = np.asarray(edges, dtype=float)
                self.calls.append(edges.copy())
                shape = (len(energies), len(edges) - 1)
                values = np.broadcast_to(edges[:-1], shape).copy()
                return {
                    "values": values,
                    "standard_error": np.zeros(shape),
                    "production_total": np.ones(len(energies)),
                    "accounted_total": np.ones(len(energies)),
                    "collision_total": np.ones(len(energies)),
                    "aggregate_available": True,
                    "native_grid_consistent": True,
                }

        class FakeNuclide:
            def photon_productions(self):
                return ({"index": 0},)

        native = FakeNativeMaterial()
        material = object.__new__(NucMaterial)
        material._mat = native
        material._components = [(FakeNuclide(), 1.0)]

        curves = material.photon_window_responses(
            [1.0, 2.0], [(2.0, 3.0), (0.0, 1.0), (1.0, 2.0)])
        assert len(native.calls) == 1
        np.testing.assert_allclose(native.calls[0], [0.0, 1.0, 2.0, 3.0])
        assert [curve.photon_window for curve in curves] == [
            (2.0, 3.0), (0.0, 1.0), (1.0, 2.0)]
        np.testing.assert_allclose(curves[0].values, 2.0)

        material.photon_window_responses(
            [1.0], [(0.0, 2.0), (1.0, 3.0)])
        assert len(native.calls) == 3

class TestMultigroup:
    """Tests for Multigroup (require nuclear data files)."""

    @pytest.fixture
    def xsdir(self):
        import os
        path = os.environ.get("ALEATHOR_DATAPATH", "")
        if not path or not os.path.exists(path):
            pytest.skip("No xsdir file found (set ALEATHOR_DATAPATH env var)")
        return XsDir(path)

    def test_create(self):
        mg = Multigroup([20.0, 1.0, 0.1, 1e-5])
        assert mg.n_groups == 3

    def test_invalid_bounds(self):
        with pytest.raises(ValueError):
            Multigroup([1.0])  # need at least 2

    def test_collapse_and_data(self, xsdir):
        if xsdir.find("92235.80c") is None:
            pytest.skip("92235.80c not available")
        u235 = Nuclide(xsdir, "92235.80c")
        mg = Multigroup([20.0, 1.0, 0.1, 1e-5])
        mg.collapse(u235)
        data = mg.get_data()
        assert data["n_groups"] == 3
        assert len(data["sigma_t"]) == 3
        assert len(data["sigma_a"]) == 3
        assert len(data["chi"]) == 3
        assert len(data["scatter_matrix"]) == 3
        assert len(data["scatter_matrix"][0]) == 3
        # All cross sections should be positive
        for s in data["sigma_t"]:
            assert s >= 0

    def test_repr(self):
        mg = Multigroup([20.0, 1.0, 1e-5])
        assert "2" in repr(mg)


class _StubNuclide:
    """Minimal Nuclide stand-in so plot_xs logic is testable without ACE data."""

    zaid = "92235.80c"
    is_fissile = True

    def energy_grid(self):
        return [1e-9, 1e-6, 1e-3, 1.0, 20.0]

    def xs_total(self, e):
        return 10.0 / e ** 0.5

    def xs_elastic(self, e):
        return 5.0

    def xs_absorption(self, e):
        return 2.0 / e ** 0.5

    def xs_reaction(self, mt, e):
        return float(mt) * 0.01 / e ** 0.5


class TestPlotXs:
    """plot_xs is exercised with a stub so it runs without nuclear data."""

    @pytest.fixture(autouse=True)
    def _agg_backend(self):
        mpl = pytest.importorskip("matplotlib")
        mpl.use("Agg")

    def test_default_reactions(self):
        from aleathor.plotting import plot_nuclide_xs
        fig = plot_nuclide_xs(_StubNuclide())
        ax = fig.axes[0]
        # total/elastic/absorption + fission (stub is fissile)
        labels = [line.get_label() for line in ax.get_lines()]
        assert labels == ["total", "elastic", "absorption", "fission"]
        assert ax.get_xscale() == "log" and ax.get_yscale() == "log"

    def test_bulk_xs_method_is_preferred(self):
        from aleathor.plotting import _eval_nuclide_reaction

        class BulkNuclide(_StubNuclide):
            def __init__(self):
                self.calls = []

            def xs_values(self, reaction, energies):
                self.calls.append((reaction, list(energies)))
                return [3.0] * len(energies)

        nuclide = BulkNuclide()
        label, values = _eval_nuclide_reaction(nuclide, "total", [1.0, 2.0])

        assert label == "total"
        assert values == [3.0, 3.0]
        assert nuclide.calls == [("total", [1.0, 2.0])]

    def test_named_and_mt_reactions(self):
        from aleathor.plotting import plot_nuclide_xs
        fig = plot_nuclide_xs(_StubNuclide(), ["total", 102])
        labels = [line.get_label() for line in fig.axes[0].get_lines()]
        assert labels == ["total", "(n,γ)"]

    def test_single_reaction_and_range(self):
        from aleathor.plotting import plot_nuclide_xs
        fig = plot_nuclide_xs(_StubNuclide(), "elastic",
                              energy_range=(1e-6, 1.0), loglog=False)
        ax = fig.axes[0]
        assert [l.get_label() for l in ax.get_lines()] == ["elastic"]
        # range clips the 5-point grid to the 3 points within [1e-6, 1.0]
        assert len(ax.get_lines()[0].get_xdata()) == 3
        assert ax.get_xscale() == "linear"

    def test_method_delegates(self):
        # Nuclide.plot_xs should forward to plot_nuclide_xs.
        fig = Nuclide.plot_xs(_StubNuclide(), ["total"])
        assert [l.get_label() for l in fig.axes[0].get_lines()] == ["total"]

    def test_unknown_reaction_raises(self):
        from aleathor.plotting import plot_nuclide_xs
        with pytest.raises(ValueError):
            plot_nuclide_xs(_StubNuclide(), "bogus")

    def test_empty_range_raises(self):
        from aleathor.plotting import plot_nuclide_xs
        with pytest.raises(ValueError):
            plot_nuclide_xs(_StubNuclide(), "total", energy_range=(100.0, 200.0))


class _StubNuclide2(_StubNuclide):
    """Second stub with a different grid, for material-sum tests."""

    zaid = "8016.80c"
    is_fissile = False

    def energy_grid(self):
        return [1e-6, 1e-3, 1.0]  # subset/overlap of _StubNuclide's grid

    def xs_total(self, e):
        return 3.0


class TestMaterialPlotXs:
    """Macroscopic plot summation is tested with stubs (no ACE data needed)."""

    @pytest.fixture(autouse=True)
    def _agg_backend(self):
        mpl = pytest.importorskip("matplotlib")
        mpl.use("Agg")

    def test_macroscopic_sum(self, monkeypatch):
        import aleathor.nucdata as nucdata
        from aleathor.plotting import plot_material_xs

        n1, n2 = _StubNuclide(), _StubNuclide2()
        components = [(n1, 2.0), (n2, 0.5)]   # number densities
        monkeypatch.setattr(nucdata, "material_number_densities",
                            lambda *a, **k: components)

        fig = plot_material_xs(object(), xsdir=None, reactions="total")
        ax = fig.axes[0]
        line = ax.get_lines()[0]
        grid = list(line.get_xdata())
        ys = list(line.get_ydata())
        # grid is the union of both nuclides' grids
        assert grid == sorted(set(n1.energy_grid()) | set(n2.energy_grid()))
        # each point is N1*sigma1 + N2*sigma2 (cm^-1)
        for e, y in zip(grid, ys):
            expected = 2.0 * n1.xs_total(e) + 0.5 * n2.xs_total(e)
            assert y == pytest.approx(expected)
        assert ax.get_ylabel().startswith("Macroscopic")

    def test_default_adds_fission_when_fissile(self, monkeypatch):
        import aleathor.nucdata as nucdata
        from aleathor.plotting import plot_material_xs
        monkeypatch.setattr(nucdata, "material_number_densities",
                            lambda *a, **k: [(_StubNuclide(), 1.0)])
        fig = plot_material_xs(object(), xsdir=None)
        labels = [l.get_label() for l in fig.axes[0].get_lines()]
        assert labels == ["total", "elastic", "absorption", "fission"]


class TestMaterialNuclearBridge:
    """Material.nuclear wires model composition into the nuclear-data layer."""

    def test_resolves_and_adds_components(self, monkeypatch):
        import aleathor.nucdata as nucdata

        model = ath.Model()
        steel = model.add_material(7, name="Steel", density=7.8)
        steel.add_element(26, 1.0)
        class StubNuclide:
            def __init__(self, zaid):
                self.zaid = zaid
                self.kT_MeV = 2.53e-8

        iron = StubNuclide("26056.32c")
        chromium = StubNuclide("24052.32c")
        calls = {}

        def resolve(material, xsdir, **kwargs):
            calls.update(material=material, xsdir=xsdir, **kwargs)
            return [(iron, 0.07), (chromium, 0.01)]

        class FakeNucMaterial:
            def __init__(self):
                self.components = []

            def add(self, nuclide, number_density):
                self.components.append((nuclide, number_density))
                return self

        monkeypatch.setattr(nucdata, "material_number_densities", resolve)
        monkeypatch.setattr(nucdata, "NucMaterial", FakeNucMaterial)

        result = steel.nuclear(
            "/data/xsdir", density=7.9, density_unit="g/cm3",
            default_library=".32c", library=".32c",
        )

        assert result.components == [(iron, 0.07), (chromium, 0.01)]
        assert calls == {
            "material": steel,
            "xsdir": "/data/xsdir",
            "density": 7.9,
            "density_unit": "g/cm3",
            "default_library": ".32c",
            "library": ".32c",
        }

    def test_temperature_resolves_correlated_mixes(self, monkeypatch):
        import aleathor.nucdata as nucdata

        model = ath.Model()
        steel = model.add_material(8, name="Steel", density=7.8)
        steel.add_nuclide(26056, 1.0, library=".80c")

        class StubNuclide:
            def __init__(self, zaid):
                self.zaid = zaid
                self._nuc = object()

        anchor = StubNuclide("26056.80c")
        loaded = {}

        class FakeXsDir:
            def find_temperature_bracket(self, zaid, kT):
                assert zaid == "26056.80c"
                assert kT == 5e-8
                return {
                    "lower": {"zaid": "26056.80c"},
                    "upper": {"zaid": "26056.81c"},
                    "upper_fraction": 0.4,
                }

        class FakeNucMaterial:
            def __init__(self):
                self.mixes = []

            def add_temperature_mix(self, *args):
                self.mixes.append(args)
                return self

        def load(_xsdir, zaid):
            loaded[zaid] = StubNuclide(zaid)
            return loaded[zaid]

        xsdir = FakeXsDir()
        monkeypatch.setattr(
            nucdata, "material_number_densities",
            lambda *args, **kwargs: [(anchor, 0.08)])
        monkeypatch.setattr(nucdata, "Nuclide", load)
        monkeypatch.setattr(nucdata, "NucMaterial", FakeNucMaterial)

        result = steel.nuclear(xsdir, kT=5e-8)

        assert result.mixes == [
            (anchor, loaded["26056.81c"], 0.4, 0.08)]

    def test_cell_nuclear_uses_local_density_and_temperature(self, monkeypatch):
        from aleathor.model import Material
        from aleathor.nucdata import BOLTZMANN_MEV_PER_K

        model = ath.Model()
        steel = model.add_material(9, name="Steel")
        sphere = ath.Sphere(0, 0, 0, radius=1.0)
        cell = model.add_cell(
            -sphere, material=steel, density=7.9,
            density_unit="g/cm3", temperature_K=600.0)
        calls = {}

        class FakeResolved:
            def __init__(self):
                self._provenance = {}

        resolved = FakeResolved()

        def resolve(material, xsdir, **kwargs):
            calls.update(material=material, xsdir=xsdir, **kwargs)
            return resolved

        monkeypatch.setattr(Material, "nuclear", resolve)

        result = cell.nuclear(
            "/data/xsdir", default_library=".32c", library=".32c")

        assert result is resolved
        assert calls["material"] is steel
        assert calls["xsdir"] == "/data/xsdir"
        assert calls["density"] == pytest.approx(7.9)
        assert calls["density_unit"] == "g/cm3"
        assert calls["default_library"] == ".32c"
        assert calls["library"] == ".32c"
        assert calls["kT"] == pytest.approx(600.0 * BOLTZMANN_MEV_PER_K)
        assert result._provenance["cell_id"] == cell.id


class TestMaterialNumberDensities:
    """Data-backed number-density conversion (skips without nuclear data)."""

    @pytest.fixture
    def xsdir_path(self):
        import os
        path = os.environ.get("ALEATHOR_DATAPATH", "")
        if not path or not os.path.exists(path):
            pytest.skip("No xsdir file found (set ALEATHOR_DATAPATH env var)")
        return path

    def test_element_resolution_does_not_mutate_material(self, monkeypatch):
        import aleathor.nucdata as nucdata

        class FakeNuclide:
            def __init__(self, _xsdir, zaid):
                self.zaid = zaid
                self.awr = max(int(zaid.split(".")[0]) % 1000, 1)

        model = ath.Model()
        hydrogen = model.add_material(1, density=1.0)
        hydrogen.add_element(1, 1.0, ".80c")
        before_elements = hydrogen.elements
        monkeypatch.setattr(nucdata, "Nuclide", FakeNuclide)

        result = nucdata.material_number_densities(
            hydrogen, object(), density_unit="g/cm3")

        assert result
        assert hydrogen.elements == before_elements
        assert hydrogen.nuclides == []

    @pytest.mark.parametrize(
        ("override", "expected"),
        [(None, "13027.31c"), ("32c", "13027.32c")],
    )
    def test_library_suffix_is_normalized_and_can_be_overridden(
            self, monkeypatch, override, expected):
        import aleathor.nucdata as nucdata

        loaded = []

        class FakeNuclide:
            def __init__(self, _xsdir, zaid):
                loaded.append(zaid)
                self.zaid = zaid
                self.awr = 26.75

        model = ath.Model()
        aluminium = model.add_material(1)
        aluminium.add_nuclide(13027, 1.0, "31c")
        monkeypatch.setattr(nucdata, "Nuclide", FakeNuclide)

        options = {} if override is None else {"library": override}
        nucdata.material_number_densities(
            aluminium, object(), density=0.05,
            density_unit="atoms/b-cm", **options)

        assert loaded == [expected]

    def test_missing_stored_library_explains_explicit_override(self, monkeypatch):
        import aleathor.nucdata as nucdata

        def fail(_xsdir, zaid):
            raise ValueError(f"missing {zaid}")

        model = ath.Model()
        aluminium = model.add_material(1)
        aluminium.add_nuclide(13027, 1.0, "31c")
        monkeypatch.setattr(nucdata, "Nuclide", fail)

        with pytest.raises(ValueError, match=r"Pass library='\.32c'"):
            nucdata.material_number_densities(
                aluminium, object(), density=0.05,
                density_unit="atoms/b-cm", default_library=".32c")

    def test_water_number_densities(self, xsdir_path):
        from aleathor.nucdata import material_number_densities, XsDir
        xsdir = XsDir(xsdir_path)
        m = ath.Model()
        water = m.add_material(1, name="Water")
        water.add_element(1, 2.0)
        water.add_element(8, 1.0)
        water.density = 1.0
        try:
            comps = material_number_densities(water, xsdir, default_library=".32c")
        except Exception:
            pytest.skip("water nuclides not available in this xsdir/library")
        n_h = sum(N for nuc, N in comps if nuc.zaid.startswith("1001"))
        n_tot = sum(N for _, N in comps)
        # Water at 1 g/cm^3: ~0.0668 H, ~0.1003 total atoms/b-cm.
        assert n_h == pytest.approx(0.0668, rel=0.02)
        assert n_tot == pytest.approx(0.1003, rel=0.02)
