# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Experimental detector response folding with explicit normalization and time."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from .spectra import Spectrum


def _array(values, name: str, *, ndim: int, nonnegative: bool = False):
    result = np.array(values, dtype=float, copy=True)
    if result.ndim != ndim or 0 in result.shape:
        raise ValueError(f"{name} must be a non-empty {ndim}-D array")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    if nonnegative and np.any(result < 0.0):
        raise ValueError(f"{name} must be non-negative")
    result.setflags(write=False)
    return result


def _trap_weights(energy):
    delta = np.diff(energy)
    weights = np.empty_like(energy)
    weights[0] = 0.5 * delta[0]
    weights[-1] = 0.5 * delta[-1]
    if len(energy) > 2:
        weights[1:-1] = 0.5 * (energy[2:] - energy[:-2])
    return weights


class IncidentSpectrum:
    """Convenience constructors for particle rates incident on a detector."""

    @staticmethod
    def pointwise(energies, differential_rate, *, particle: str = "photon",
                  energy_unit: str = "MeV", covariance=None) -> Spectrum:
        unit = {"photon": "photons/s/MeV", "neutron": "n/s/MeV",
                "electron": "electrons/s/MeV"}.get(particle, "particles/s/MeV")
        return Spectrum.pointwise(
            energies, differential_rate, particle=particle,
            energy_unit=energy_unit, value_unit=unit, covariance=covariance)

    @staticmethod
    def groups(edges, rates, *, particle: str = "photon",
               energy_unit: str = "MeV", covariance=None) -> Spectrum:
        unit = {"photon": "photons/s/group", "neutron": "n/s/group",
                "electron": "electrons/s/group"}.get(particle, "particles/s/group")
        return Spectrum.groups(
            edges, rates, particle=particle, energy_unit=energy_unit,
            value_unit=unit, covariance=covariance)

    @staticmethod
    def lines(energies, rates, *, particle: str = "photon",
              energy_unit: str = "MeV", covariance=None) -> Spectrum:
        unit = {"photon": "photons/s/line", "neutron": "n/s/line",
                "electron": "electrons/s/line"}.get(particle, "particles/s/line")
        return Spectrum.lines(
            energies, rates, particle=particle, energy_unit=energy_unit,
            value_unit=unit, covariance=covariance)


@dataclass(frozen=True)
class DetectorPrediction:
    """Predicted detector count rates and expected counts by measured bin."""

    measured_edges: np.ndarray
    count_rates: np.ndarray
    expected_counts: np.ndarray
    live_time: float
    real_time: Optional[float]
    covariance_rate: Optional[np.ndarray] = None
    normalization: str = "counts_per_incident"

    def __post_init__(self):
        for name in ("measured_edges", "count_rates", "expected_counts"):
            value = _array(getattr(self, name), name, ndim=1,
                           nonnegative=name != "measured_edges")
            object.__setattr__(self, name, value)
        if len(self.measured_edges) != len(self.count_rates) + 1:
            raise ValueError("measured_edges must have one more value than count bins")
        if self.covariance_rate is not None:
            covariance = _array(self.covariance_rate, "covariance_rate", ndim=2)
            if covariance.shape != (len(self.count_rates), len(self.count_rates)):
                raise ValueError("covariance_rate shape must match measured bins")
            object.__setattr__(self, "covariance_rate", covariance)

    @property
    def standard_uncertainty_rate(self):
        if self.covariance_rate is None:
            return None
        return np.sqrt(np.maximum(np.diag(self.covariance_rate), 0.0))

    def counts_in_window(self, low: float, high: float) -> float:
        """Sum expected counts in a bin-aligned measured-energy window."""
        low = float(low)
        high = float(high)
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            raise ValueError("window must contain finite values with low < high")
        low_matches = np.flatnonzero(np.isclose(self.measured_edges, low,
                                                rtol=1e-12, atol=1e-15))
        high_matches = np.flatnonzero(np.isclose(self.measured_edges, high,
                                                 rtol=1e-12, atol=1e-15))
        if not len(low_matches) or not len(high_matches):
            raise ValueError("window boundaries must align with measured-energy bin edges")
        start, stop = int(low_matches[0]), int(high_matches[0])
        if start >= stop:
            raise ValueError("window must contain at least one measured bin")
        return float(np.sum(self.expected_counts[start:stop]))

    def sample_counts(self, *, seed: Optional[int] = None) -> np.ndarray:
        """Draw a Poisson observation from the predicted mean counts."""
        return np.random.default_rng(seed).poisson(self.expected_counts)

    def plot(self, *, ax=None, quantity: str = "counts", **kwargs):
        import matplotlib.pyplot as plt
        if quantity not in {"counts", "rate"}:
            raise ValueError("quantity must be 'counts' or 'rate'")
        if ax is None:
            _, ax = plt.subplots()
        values = self.expected_counts if quantity == "counts" else self.count_rates
        centers = 0.5 * (self.measured_edges[:-1] + self.measured_edges[1:])
        ax.step(centers, values, where="mid", **kwargs)
        ax.set_xlabel("Measured energy (MeV)")
        ax.set_ylabel("Expected counts/bin" if quantity == "counts" else "Count rate (1/s/bin)")
        ax.grid(True, alpha=0.25)
        return ax.figure


class ResponseMatrix:
    """Energy-redistributing detector response.

    Rows correspond to incident energies or incident groups; columns correspond
    to measured-energy bins. Values are expected recorded counts per incident
    particle. Set ``probability=True`` when rows represent mutually exclusive
    detection probabilities, in which case their sums may not exceed one.
    """

    _response_kind = "counts_per_incident"

    def __init__(self, incident_energies, measured_edges, values, *,
                 particle: str = "photon", probability: bool = True,
                 standard_error=None, metadata: Optional[dict] = None):
        self.particle = str(particle).lower()
        self.incident_representation = "pointwise"
        self.incident_energies = _array(
            incident_energies, "incident_energies", ndim=1, nonnegative=True)
        self.incident_edges = None
        self._initialize(measured_edges, values, probability,
                         standard_error, metadata)
        if len(self.incident_energies) < 2 or np.any(np.diff(self.incident_energies) <= 0.0):
            raise ValueError("incident_energies must be strictly increasing")
        if self.values.shape[0] != len(self.incident_energies):
            raise ValueError("response rows must match incident energies")

    @classmethod
    def grouped(cls, incident_edges, measured_edges, values, *,
                particle: str = "photon", probability: bool = True,
                standard_error=None, metadata: Optional[dict] = None):
        obj = cls.__new__(cls)
        obj.particle = str(particle).lower()
        obj.incident_representation = "groups"
        obj.incident_energies = None
        obj.incident_edges = _array(
            incident_edges, "incident_edges", ndim=1, nonnegative=True)
        obj._initialize(measured_edges, values, probability,
                        standard_error, metadata)
        if np.any(np.diff(obj.incident_edges) <= 0.0):
            raise ValueError("incident_edges must be strictly increasing")
        if obj.values.shape[0] + 1 != len(obj.incident_edges):
            raise ValueError("response rows must match incident groups")
        return obj

    def _initialize(self, measured_edges, values, probability,
                    standard_error, metadata):
        if self.particle not in {"neutron", "photon", "electron"}:
            raise ValueError("particle must be 'neutron', 'photon', or 'electron'")
        self.measured_edges = _array(
            measured_edges, "measured_edges", ndim=1, nonnegative=True)
        if len(self.measured_edges) < 2 or np.any(np.diff(self.measured_edges) <= 0.0):
            raise ValueError("measured_edges must be strictly increasing")
        self.values = _array(values, "values", ndim=2, nonnegative=True)
        if self.values.shape[1] + 1 != len(self.measured_edges):
            raise ValueError("response columns must match measured bins")
        self.probability = bool(probability)
        if self.probability and np.any(np.sum(self.values, axis=1) > 1.0 + 1e-12):
            raise ValueError("probability response rows must sum to at most one")
        self.standard_error = None if standard_error is None else _array(
            standard_error, "standard_error", ndim=2, nonnegative=True)
        if self.standard_error is not None and self.standard_error.shape != self.values.shape:
            raise ValueError("standard_error must match the response matrix")
        self.metadata = dict(metadata or {})

    def _operator(self, incident: Spectrum):
        if not isinstance(incident, Spectrum) or incident.particle != self.particle:
            raise ValueError(f"incident spectrum must contain {self.particle}s")
        self._validate_incident_unit(incident)
        if incident.representation == "pointwise":
            if self.incident_representation != "pointwise":
                raise ValueError("pointwise incident rates require a pointwise response")
            if incident.energies[0] < self.incident_energies[0] or \
                    incident.energies[-1] > self.incident_energies[-1]:
                raise ValueError("incident spectrum extends outside response coverage")
            response = np.column_stack([
                np.interp(incident.energies, self.incident_energies, self.values[:, j])
                for j in range(self.values.shape[1])])
            weights = _trap_weights(incident.energies)
            operator = response * weights[:, None]
            response_error = None
            if self.standard_error is not None:
                errors = np.column_stack([
                    np.interp(incident.energies, self.incident_energies,
                              self.standard_error[:, j])
                    for j in range(self.values.shape[1])])
                response_error = errors * weights[:, None]
        elif incident.representation == "lines":
            if self.incident_representation != "pointwise":
                raise ValueError("line incident rates require a pointwise response")
            if incident.energies[0] < self.incident_energies[0] or \
                    incident.energies[-1] > self.incident_energies[-1]:
                raise ValueError("incident lines extend outside response coverage")
            operator = np.column_stack([
                np.interp(incident.energies, self.incident_energies, self.values[:, j])
                for j in range(self.values.shape[1])])
            response_error = None
            if self.standard_error is not None:
                response_error = np.column_stack([
                    np.interp(incident.energies, self.incident_energies,
                              self.standard_error[:, j])
                    for j in range(self.values.shape[1])])
        else:
            if self.incident_representation != "groups" or \
                    not np.array_equal(incident.edges, self.incident_edges):
                raise ValueError("group incident rates require exactly matching response edges")
            operator = self.values
            response_error = self.standard_error
        return operator, response_error

    def _validate_incident_unit(self, incident: Spectrum):
        if "/cm2/" in incident.value_unit:
            raise ValueError(
                "ResponseMatrix requires an incident particle rate; use "
                "EffectiveAreaResponse to fold a flux")
        expected_tail = {
            "pointwise": "/s/MeV",
            "groups": "/s/group",
            "lines": "/s/line",
        }[incident.representation]
        if not incident.value_unit.endswith(expected_tail):
            raise ValueError(
                f"incident {incident.representation} rate unit must end with "
                f"{expected_tail!r}")

    def fold(self, incident: Spectrum, *, live_time: float,
             real_time: Optional[float] = None) -> DetectorPrediction:
        live_time = float(live_time)
        if not np.isfinite(live_time) or live_time < 0.0:
            raise ValueError("live_time must be finite and non-negative")
        if real_time is not None:
            real_time = float(real_time)
            if not np.isfinite(real_time) or real_time < live_time:
                raise ValueError("real_time must be finite and at least live_time")
        operator, response_error = self._operator(incident)
        rates = incident.values @ operator
        covariance = None
        if incident.covariance is not None:
            covariance = operator.T @ incident.covariance @ operator
        if response_error is not None:
            diagonal = np.sum(
                (incident.values[:, None] * response_error) ** 2, axis=0)
            covariance = np.diag(diagonal) if covariance is None \
                else covariance + np.diag(diagonal)
        return DetectorPrediction(
            measured_edges=self.measured_edges, count_rates=rates,
            expected_counts=rates * live_time, live_time=live_time,
            real_time=real_time, covariance_rate=covariance,
            normalization=self._response_kind)

    def to_npz(self, path) -> None:
        metadata = {
            **self.metadata, "particle": self.particle,
            "probability": self.probability,
            "incident_representation": self.incident_representation,
            "response_kind": self._response_kind,
            "schema": "aleathor.detector-response.v1",
        }
        arrays = {
            "measured_edges": self.measured_edges, "values": self.values,
            "metadata_json": np.asarray(json.dumps(metadata)),
        }
        if self.incident_energies is not None:
            arrays["incident_energies"] = self.incident_energies
        else:
            arrays["incident_edges"] = self.incident_edges
        if self.standard_error is not None:
            arrays["standard_error"] = self.standard_error
        np.savez_compressed(Path(path), **arrays)

    @classmethod
    def from_npz(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"]))
            schema = metadata.pop("schema", None)
            if schema != "aleathor.detector-response.v1":
                raise ValueError("unsupported or missing detector-response schema")
            representation = metadata.pop("incident_representation")
            response_kind = metadata.pop("response_kind", "counts_per_incident")
            particle = metadata.pop("particle")
            probability = bool(metadata.pop("probability"))
            target = EffectiveAreaResponse \
                if response_kind == "effective_area_cm2" else cls
            kwargs = dict(
                measured_edges=data["measured_edges"], values=data["values"],
                particle=particle, probability=probability,
                standard_error=data["standard_error"] if "standard_error" in data else None,
                metadata=metadata)
            if representation == "pointwise":
                if target is EffectiveAreaResponse:
                    kwargs.pop("probability")
                return target(data["incident_energies"], **kwargs)
            if representation == "groups":
                return target.grouped(data["incident_edges"], **kwargs)
            raise ValueError("unknown incident response representation")


class EffectiveAreaResponse(ResponseMatrix):
    """Detector response in cm2 folded with incident differential flux."""

    _response_kind = "effective_area_cm2"

    def __init__(self, incident_energies, measured_edges, values, *,
                 particle: str = "photon", standard_error=None,
                 metadata: Optional[dict] = None):
        super().__init__(
            incident_energies, measured_edges, values, particle=particle,
            probability=False, standard_error=standard_error, metadata=metadata)

    def fold(self, incident: Spectrum, *, live_time: float,
             real_time: Optional[float] = None) -> DetectorPrediction:
        prediction = super().fold(
            incident, live_time=live_time, real_time=real_time)
        return DetectorPrediction(
            measured_edges=prediction.measured_edges,
            count_rates=prediction.count_rates,
            expected_counts=prediction.expected_counts,
            live_time=prediction.live_time, real_time=prediction.real_time,
            covariance_rate=prediction.covariance_rate,
            normalization="effective_area_cm2")

    def _validate_incident_unit(self, incident: Spectrum):
        expected_prefix = {"photon": "photons/cm2/s/",
                           "neutron": "n/cm2/s/",
                           "electron": "electrons/cm2/s/"}[self.particle]
        if not incident.value_unit.startswith(expected_prefix):
            raise ValueError(
                "effective-area responses require incident flux per cm2; "
                "use ResponseMatrix for an incident particle rate")
