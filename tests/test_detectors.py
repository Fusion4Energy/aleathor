# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

import numpy as np
import pytest

from aleathor.experimental.detectors import (
    EffectiveAreaResponse, IncidentSpectrum, ResponseMatrix,
)
from aleathor.experimental.spectra import Spectrum


def test_grouped_identity_response_and_live_time():
    response = ResponseMatrix.grouped(
        [0, 1, 2], [0, 1, 2], np.eye(2))
    incident = IncidentSpectrum.groups([0, 1, 2], [10, 20])
    result = response.fold(incident, live_time=5.0, real_time=6.0)
    assert result.count_rates.tolist() == pytest.approx([10, 20])
    assert result.expected_counts.tolist() == pytest.approx([50, 100])
    assert result.counts_in_window(0, 2) == pytest.approx(150)


def test_pointwise_lossy_response_integrates_rate():
    response = ResponseMatrix(
        [0, 1, 2], [0, 1], [[0.5], [0.5], [0.5]])
    incident = IncidentSpectrum.pointwise([0, 1, 2], [10, 10, 10])
    result = response.fold(incident, live_time=2.0)
    assert result.count_rates[0] == pytest.approx(10.0)
    assert result.expected_counts[0] == pytest.approx(20.0)


def test_line_response_interpolates_without_integrating_line_width():
    response = ResponseMatrix(
        [0, 1, 2], [0, 1], [[0.0], [0.5], [1.0]])
    incident = IncidentSpectrum.lines([0.5, 1.5], [10, 20])
    result = response.fold(incident, live_time=1.0)
    assert result.count_rates[0] == pytest.approx(17.5)


def test_response_validation_catches_orientation_and_probability_errors():
    with pytest.raises(ValueError, match="columns"):
        ResponseMatrix([0, 1], [0, 1, 2], [[1], [1]])
    with pytest.raises(ValueError, match="sum to at most one"):
        ResponseMatrix([0, 1], [0, 1, 2], [[0.8, 0.4], [0, 0]])


def test_measured_window_must_align_with_bins():
    response = ResponseMatrix.grouped([0, 1], [0, 1, 2], [[0.2, 0.3]])
    result = response.fold(
        IncidentSpectrum.groups([0, 1], [10]), live_time=1.0)
    with pytest.raises(ValueError, match="align"):
        result.counts_in_window(0.5, 2.0)


def test_incident_covariance_propagation():
    response = ResponseMatrix.grouped(
        [0, 1, 2], [0, 1], [[0.5], [0.25]])
    incident = IncidentSpectrum.groups(
        [0, 1, 2], [10, 20], covariance=np.diag([4.0, 9.0]))
    result = response.fold(incident, live_time=1.0)
    expected_variance = 0.5 ** 2 * 4.0 + 0.25 ** 2 * 9.0
    assert result.covariance_rate[0, 0] == pytest.approx(expected_variance)


def test_effective_area_requires_flux_and_folds_it():
    response = EffectiveAreaResponse(
        [0, 1], [0, 1], [[2.0], [2.0]])
    flux = Spectrum.pointwise(
        [0, 1], [3, 3], particle="photon",
        value_unit="photons/cm2/s/MeV")
    result = response.fold(flux, live_time=4.0)
    assert result.count_rates[0] == pytest.approx(6.0)
    assert result.expected_counts[0] == pytest.approx(24.0)
    assert result.normalization == "effective_area_cm2"

    rate = IncidentSpectrum.pointwise([0, 1], [3, 3])
    with pytest.raises(ValueError, match="require incident flux"):
        response.fold(rate, live_time=1.0)


def test_live_and_real_time_validation():
    response = ResponseMatrix([0, 1], [0, 1], [[1], [1]])
    incident = IncidentSpectrum.pointwise([0, 1], [1, 1])
    with pytest.raises(ValueError, match="at least live_time"):
        response.fold(incident, live_time=2.0, real_time=1.0)


def test_response_npz_roundtrip(tmp_path):
    response = ResponseMatrix(
        [0, 1], [0, 1, 2], [[0.5, 0.25], [0.2, 0.1]],
        metadata={"detector": "synthetic"})
    path = tmp_path / "response.npz"
    response.to_npz(path)
    loaded = ResponseMatrix.from_npz(path)
    assert loaded.particle == "photon"
    assert loaded.metadata == {"detector": "synthetic"}
    assert np.array_equal(loaded.values, response.values)


def test_effective_area_npz_roundtrip_preserves_normalization(tmp_path):
    response = EffectiveAreaResponse(
        [0, 1], [0, 1], [[2.0], [2.0]], metadata={"surface": "first wall"})
    path = tmp_path / "effective-area.npz"
    response.to_npz(path)
    loaded = ResponseMatrix.from_npz(path)
    assert isinstance(loaded, EffectiveAreaResponse)
    flux = Spectrum.pointwise(
        [0, 1], [3, 3], particle="photon",
        value_unit="photons/cm2/s/MeV")
    assert loaded.fold(flux, live_time=1).normalization == "effective_area_cm2"
