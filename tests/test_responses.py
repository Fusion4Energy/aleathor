# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

import numpy as np
import pytest

from aleathor.nucdata import (NucMaterial, PhotonResponse,
                             PhotonSourceSpectrum, _PhotonSourceEvaluator)
from aleathor.experimental.responses import Reaction, NuclearAnalysis, compare_materials
from aleathor.experimental.spectra import NeutronSpectrum, Spectrum


class FakeNuclide:
    def __init__(self, zaid="26056.80c", scale=1.0):
        self.zaid = zaid
        self.Z = 26
        self.A = 56
        self.scale = scale
        self.temperature = 2.53e-8
        self.has_urr = False

    def reactions(self):
        return [{"mt": 102}, {"mt": 16}, {"mt": 207}, {"mt": 444}]

    def photon_productions(self):
        return ([{"parent_mt": 102}] if self.zaid.startswith("photon-") else [])

    def xs_values(self, reaction, energies):
        energies = np.asarray(energies)
        if reaction == "total":
            return np.full_like(energies, 5.0 * self.scale)
        if reaction == "elastic":
            return np.full_like(energies, 3.0 * self.scale)
        if reaction == "absorption":
            return np.full_like(energies, 2.0 * self.scale)
        if reaction == "heating":
            return np.full_like(energies, 4.0 * self.scale)
        if reaction == "photon_production":
            return np.full_like(energies, 0.75 * self.scale)
        if reaction == 207:
            return np.full_like(energies, 0.25 * self.scale)
        if reaction == 444:
            return np.full_like(energies, 6.0 * self.scale)
        if reaction == 102:
            return np.full_like(energies, 2.0 * self.scale)
        if reaction == 16:
            return np.where(energies >= 1.0, 4.0 * self.scale, 0.0)
        return np.zeros_like(energies)


def fake_material(*components):
    material = object.__new__(NucMaterial)
    material._components = list(components)
    material._provenance = {}
    return material


def test_photon_source_attribution_reconciles_joint_components_and_intervals():
    class SourceNuclide:
        def __init__(self, zaid, z, a):
            self.zaid, self.Z, self.A = zaid, z, a

        def photon_productions(self):
            return ({"parent_mt": 102},)

    class SourceMaterial:
        def __init__(self):
            self.calls = 0
            self._components = [
                (SourceNuclide("26056.80c", 26, 56), 1.0),
                (SourceNuclide("28058.80c", 28, 58), 1.0),
            ]

        def photon_response(self, energies, edges, **kwargs):
            self.calls += 1
            energies = np.asarray(energies)
            edges = np.asarray(edges)
            by_channel = kwargs["include_channels"]
            channel_values = np.zeros((2, len(energies), len(edges) - 1))
            for c, line in enumerate((1.0, 1.5)):
                bin_index = np.searchsorted(edges, line, side="right") - 1
                if line == edges[-1]:
                    bin_index = len(edges) - 2
                if 0 <= bin_index < len(edges) - 1:
                    channel_values[c, :, bin_index] = (
                        energies if c == 0 else 4.0 - energies)
            channel_error = np.where(channel_values > 0, 0.1, 0.0)
            values = channel_values.sum(axis=0)
            errors = np.sqrt((channel_error ** 2).sum(axis=0))
            production = values.sum(axis=1)
            return PhotonResponse(
                neutron_energies=energies, photon_edges=edges,
                values=values, standard_error=errors,
                production_total=production,
                accounted_total=production,
                collision_total=np.zeros(len(energies)),
                samples_per_channel=kwargs["samples_per_channel"],
                seed=kwargs["seed"],
                channels=tuple({"component_index": c,
                                "channel_index": 0,
                                "parent_mt": 102 if c == 0 else 16,
                                "zaid": self._components[c][0].zaid}
                               for c in range(2)) if by_channel else (),
                channel_values=channel_values if by_channel else None,
                channel_standard_error=channel_error if by_channel else None,
                aggregate_available=True,
                native_grid_consistent=True)

    evaluator = _PhotonSourceEvaluator(
        SourceMaterial(), np.array([1., 2., 3.]), np.array([1., 2., 1.]),
        np.array([0., 1., 2.]), 100, 7, False, "hybrid", 1)
    rates, errors, status, decoded, aggregate = evaluator.total()
    source = PhotonSourceSpectrum(
        photon_edges=evaluator.edges, rates=rates,
        standard_error=errors, channels_complete=status == "verified",
        coverage_status=status,
        decoded_production_rate_density=decoded,
        aggregate_production_rate_density=aggregate,
        _evaluator=evaluator)
    np.testing.assert_allclose(source.rates, [0., 12.])
    assert source.coverage_status == "verified"
    assert source.decoded_production_rate_density == pytest.approx(12.)
    assert source.outside_range_rate_density == pytest.approx(0.)
    assert source.standard_error[1] == pytest.approx(0.3)
    assert not source.rates.flags.writeable
    report = source.contributors(group_by=("isotope", "reaction", "neutron_interval"))
    assert report.total == pytest.approx(source.total_rate_density)
    assert report.standard_error == pytest.approx(source.standard_error[1])
    assert len(report.records) == 4
    assert sum(row["contribution"] for row in report.records) == pytest.approx(12.)
    assert sorted(row["contribution"] for row in report.records) == [2.5, 2.5, 3.5, 3.5]
    detailed = source.contributors(
        group_by=("isotope", "reaction", "channel", "neutron_interval"))
    detailed_table = detailed.table(top=None)
    assert "channel 0 (component 1)" in detailed_table
    assert "E_n 2–3 MeV" in detailed_table
    cached_calls = evaluator.material.calls
    grouped = source.contributors(group_by="reaction")
    assert grouped.total == pytest.approx(report.total)
    assert evaluator.material.calls == cached_calls
    assert "MT 102" in grouped.table()
    assert grouped.to_dicts() == [dict(record) for record in grouped.records]
    from dataclasses import replace
    inconsistent = replace(
        grouped, channels_complete=False, coverage_status="inconsistent")
    expected_warning = (
        "Decoded photon-production channels do not reproduce the published "
        "aggregate within the configured tolerance")
    assert expected_warning in inconsistent.table()
    assert expected_warning in inconsistent._repr_html_()
    source.clear_attribution_cache()
    source.contributors(group_by="reaction")
    assert evaluator.material.calls > cached_calls
    fe = source.contributors(photon_window=(0., 1.), group_by="isotope")
    assert fe.total == 0.0  # A line at 1 MeV belongs to the next bin.
    assert fe.records == ()
    with pytest.raises(MemoryError, match="max_records=1"):
        source.contributors(
            photon_window=(1., 2.),
            group_by=("isotope", "reaction", "neutron_interval"),
            max_records=1)
    with pytest.raises(ValueError, match="max_records"):
        source.contributors(max_records=0)
    ni = source.contributors(photon_window=(1., 2.), isotope="28-58",
                             group_by="reaction")
    assert ni.total == pytest.approx(6.0)
    assert ni.records[0]["reaction"] == 16
    constrained = _PhotonSourceEvaluator(
        evaluator.material, evaluator.energies, evaluator.flux,
        evaluator.edges, 100, 7, False, "hybrid", 3,
        memory_budget_bytes=64)
    with pytest.raises(MemoryError, match="memory_budget_bytes"):
        constrained.contributors(photon_window=(1., 2.),
                                 group_by="neutron_interval",
                                 isotope=None, reaction_mt=None)


def test_spectrum_representations_and_energy_conversion():
    pointwise = NeutronSpectrum.pointwise([1, 2, 3], [4, 5, 6], energy_unit="eV")
    assert pointwise.representation == "pointwise"
    assert pointwise.energies.tolist() == pytest.approx([1e-6, 2e-6, 3e-6])
    assert not pointwise.values.flags.writeable

    groups = NeutronSpectrum.groups([0, 1, 2], [10, 20])
    assert groups.total == 30
    lines = NeutronSpectrum.lines([2, 1], [20, 10])
    assert lines.energies.tolist() == [1, 2]
    assert lines.values.tolist() == [10, 20]


def test_spectrum_rejects_ambiguous_or_invalid_arrays():
    with pytest.raises(ValueError, match="strictly increasing"):
        NeutronSpectrum.pointwise([1, 1], [2, 3])
    with pytest.raises(ValueError, match="non-negative"):
        NeutronSpectrum.groups([0, 1], [-1])
    with pytest.raises(ValueError, match="one more"):
        NeutronSpectrum.groups([0, 1], [1, 2])


def test_constant_reaction_rate_and_spectral_attribution():
    material = fake_material((FakeNuclide(), 0.5))
    spectrum = NeutronSpectrum.pointwise([0, 1, 2], [3, 3, 3])

    result = NuclearAnalysis(material, spectrum).reaction_rate(102)

    assert result.value == pytest.approx(6.0)
    assert result.spectral.values.tolist() == pytest.approx([3.0, 3.0])
    assert result.spectral.cumulative_fraction.tolist() == pytest.approx([0.5, 1.0])
    assert result.contributor_records()[0]["value"] == pytest.approx(6.0)


def test_reaction_threshold_and_multiple_rates():
    material = fake_material((FakeNuclide(), 0.25))
    spectrum = NeutronSpectrum.pointwise([0, 1, 2], [2, 2, 2])
    table = material.analyze(spectrum).reaction_rates([16, Reaction(102)])
    assert table[16].value == pytest.approx(3.0)
    assert table[102].value == pytest.approx(2.0)
    assert [row["mt"] for row in table.to_records()] == [16, 102]


def test_flux_covariance_is_propagated_through_reaction_fold():
    material = fake_material((FakeNuclide(), 0.5))
    spectrum = NeutronSpectrum.pointwise(
        [0, 1, 2], [1, 1, 1], covariance=np.eye(3))
    result = material.analyze(spectrum).reaction_rate(102)
    assert result.standard_uncertainty == pytest.approx(np.sqrt(1.5))


def test_line_spectrum_uses_integrated_line_strengths():
    material = fake_material((FakeNuclide(), 0.5))
    spectrum = NeutronSpectrum.lines([0.5, 1.5], [10, 20])
    result = material.analyze(spectrum).reaction_rate(102)
    assert result.value == pytest.approx(30.0)
    assert result.spectral.representation == "lines"


def test_group_flux_requires_collapsed_response():
    material = fake_material((FakeNuclide(), 0.5))
    spectrum = NeutronSpectrum.groups([0, 1, 2], [10, 20])
    with pytest.raises(ValueError, match="collapsed response"):
        material.analyze(spectrum).reaction_rate(102)


def test_reaction_rate_rejects_incident_rate_instead_of_local_flux():
    material = fake_material((FakeNuclide(), 0.5))
    spectrum = Spectrum.pointwise(
        [0, 1], [1, 1], particle="neutron", value_unit="n/s/MeV")
    with pytest.raises(ValueError, match="local neutron flux"):
        material.analyze(spectrum).reaction_rate(102)


def test_reaction_absent_from_every_table_is_not_silent_zero():
    material = fake_material((FakeNuclide(), 0.5))
    spectrum = NeutronSpectrum.pointwise([0, 1], [1, 1])
    with pytest.raises(ValueError, match="unavailable for every"):
        material.analyze(spectrum).reaction_rate(103)


def test_material_audit_distinguishes_supported_and_absent_reactions():
    material = fake_material((FakeNuclide(), 0.5))
    material._provenance = {"source": "test"}
    audit = material.audit([102, 103])
    assert audit.reaction_availability == {
        102: "present_in_all", 103: "present_in_none"}
    assert audit.response_availability == {}
    assert audit.photon_availability == "present_in_none"
    assert audit.reaction_coverage == {102: "supported", 103: "absent"}
    assert audit.provenance == {"source": "test"}
    with pytest.raises(ValueError, match="not present"):
        audit.require(103)


def test_material_audit_separates_derived_responses_from_reactions():
    material = fake_material((FakeNuclide(), 0.5))
    audit = material.audit([18, 102, 207, 301, 444])
    assert audit.reaction_availability == {
        18: "present_in_none", 102: "present_in_all"}
    assert audit.response_availability == {
        207: "present_in_all", 301: "present_in_all", 444: "present_in_all"}


def test_audit_require_accepts_a_reaction_present_in_some_components():
    material = fake_material(
        (FakeNuclide(), 0.5),
        (FakeNuclide(), 0.5),
    )
    material._components[1][0].reactions = lambda: [{"mt": 16}]
    audit = material.audit([102])
    assert audit.reaction_availability[102] == "present_in_some"
    audit.require(102)
    with pytest.raises(ValueError, match="not present_in_all"):
        audit.require(102, every_component=True)


def test_temperature_tables_group_by_physical_isotope():
    material = fake_material(
        (FakeNuclide("26056.80c"), 0.3),
        (FakeNuclide("26056.81c"), 0.2),
    )
    spectrum = NeutronSpectrum.pointwise([0, 1], [1, 1])
    result = material.analyze(spectrum).reaction_rate(102)
    records = result.contributor_records(group_by="isotope")
    assert len(records) == 1
    assert records[0]["number_density"] == pytest.approx(0.5)
    assert records[0]["fraction"] == pytest.approx(1.0)


def test_material_comparison_and_ratios():
    spectrum = NeutronSpectrum.pointwise([0, 1], [1, 1])
    first = fake_material((FakeNuclide(), 0.5))
    second = fake_material((FakeNuclide(scale=2.0), 0.5))
    comparison = compare_materials(
        {"first": first, "second": second},
        spectrum=spectrum, responses=[102])
    rows = comparison.ratios(reference="first")
    assert rows[0]["ratio"] == pytest.approx(1.0)
    assert rows[1]["ratio"] == pytest.approx(2.0)


def test_public_macroscopic_xs_accepts_one_energy():
    material = fake_material((FakeNuclide(), 0.5))
    response = material.macroscopic_xs(102, 1.0)
    assert response.energies.tolist() == [1.0]
    assert response.values.tolist() == pytest.approx([1.0])
    assert response.unit == "cm^-1"
    assert not response.values.flags.writeable


def test_material_response_methods_keep_physical_units_distinct():
    material = fake_material((FakeNuclide(), 0.5))
    production = material.particle_production_xs("alpha", [1.0, 2.0])
    heating = material.heating_response([1.0, 2.0])
    damage = material.damage_energy_response([1.0, 2.0])
    assert production.mt == 207
    assert production.unit == "cm^-1"
    assert production.values.tolist() == pytest.approx([0.125, 0.125])
    assert heating.mt == 301
    assert heating.unit == "MeV/cm"
    assert heating.values.tolist() == pytest.approx([2.0, 2.0])
    assert damage.mt == 444
    assert damage.unit == "MeV/cm"
    assert damage.values.tolist() == pytest.approx([3.0, 3.0])


def test_photon_particle_production_uses_dedicated_aggregate_data():
    material = fake_material((FakeNuclide("photon-26056.80c"), 0.5))
    response = material.particle_production_xs("photon", [1.0, 2.0])
    assert response.mt == 202
    assert response.values.tolist() == pytest.approx([0.375, 0.375])


@pytest.mark.parametrize("mt, method", [
    (207, "particle_production_xs"),
    (301, "heating_response"),
    (444, "damage_energy_response"),
])
def test_macroscopic_xs_rejects_responses_with_different_semantics(mt, method):
    material = fake_material((FakeNuclide(), 0.5))
    with pytest.raises(ValueError, match=method):
        material.macroscopic_xs(mt, 1.0)


def test_heating_returns_power_density_and_attribution():
    material = fake_material((FakeNuclide(), 0.5))
    spectrum = NeutronSpectrum.pointwise([0, 1, 2], [3, 3, 3])
    result = material.analyze(spectrum).heating()
    assert result.value_MeV_cm3_s == pytest.approx(12.0)
    assert result.value_W_cm3 == pytest.approx(12.0 * 1.602176634e-13)
    assert result.contributor_records()[0]["fraction"] == pytest.approx(1.0)


def test_pointwise_energy_unit_conversion_preserves_integral():
    in_mev = NeutronSpectrum.pointwise([0, 1], [2, 2])
    in_ev = NeutronSpectrum.pointwise(
        [0, 1e6], [2e-6, 2e-6], energy_unit="eV")
    assert in_ev.energies.tolist() == pytest.approx(in_mev.energies)
    assert in_ev.values.tolist() == pytest.approx(in_mev.values)
    assert in_ev.total == pytest.approx(in_mev.total)
