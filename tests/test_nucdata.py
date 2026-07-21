# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for the nuclear data module."""

import pytest
import aleathor as ath
from aleathor.nucdata import (
    XsDir, Nuclide, NucMaterial, Multigroup,
    parse_zaid, reaction_classify,
)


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


class TestXsDir:
    """Tests for XsDir (require nuclear data files, skip if unavailable)."""

    @pytest.fixture
    def xsdir_path(self):
        """Try to find an xsdir file. Skip test if not available."""
        import os
        paths = [
            os.environ.get("DATAPATH", ""),
            os.path.expanduser("~/nuclear_data/xsdir"),
            "/opt/nuclear_data/xsdir",
        ]
        for p in paths:
            if p and os.path.exists(p):
                return p
        pytest.skip("No xsdir file found (set DATAPATH env var)")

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
        path = os.environ.get("DATAPATH", "")
        if not path or not os.path.exists(path):
            pytest.skip("No xsdir file found (set DATAPATH env var)")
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
        assert u235.temperature >= 0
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


class TestNucMaterial:
    """Tests for NucMaterial (require nuclear data files)."""

    @pytest.fixture
    def xsdir(self):
        import os
        path = os.environ.get("DATAPATH", "")
        if not path or not os.path.exists(path):
            pytest.skip("No xsdir file found (set DATAPATH env var)")
        return XsDir(path)

    def test_create(self):
        mat = NucMaterial()
        assert mat is not None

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


class TestMultigroup:
    """Tests for Multigroup (require nuclear data files)."""

    @pytest.fixture
    def xsdir(self):
        import os
        path = os.environ.get("DATAPATH", "")
        if not path or not os.path.exists(path):
            pytest.skip("No xsdir file found (set DATAPATH env var)")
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


class TestMaterialNumberDensities:
    """Data-backed number-density conversion (skips without nuclear data)."""

    @pytest.fixture
    def xsdir_path(self):
        import os
        path = os.environ.get("DATAPATH", "")
        if not path or not os.path.exists(path):
            pytest.skip("No xsdir file found (set DATAPATH env var)")
        return path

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
