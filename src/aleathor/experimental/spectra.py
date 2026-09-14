# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Experimental typed particle spectra for nuclear and detector analyses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


_ENERGY_FACTORS_TO_MEV = {
    "MeV": 1.0,
    "keV": 1.0e-3,
    "eV": 1.0e-6,
}


def _readonly_1d(values, name: str, *, nonnegative: bool = False) -> np.ndarray:
    array = np.array(values, dtype=float, copy=True)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if nonnegative and np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    array.setflags(write=False)
    return array


def _energy_to_mev(values, unit: str, name: str) -> np.ndarray:
    try:
        factor = _ENERGY_FACTORS_TO_MEV[unit]
    except KeyError as exc:
        raise ValueError("energy_unit must be 'eV', 'keV', or 'MeV'") from exc
    return _readonly_1d(np.asarray(values, dtype=float) * factor, name,
                        nonnegative=True)


@dataclass(frozen=True)
class Spectrum:
    """Immutable particle spectrum with an explicit numerical representation.

    Construct instances through :meth:`pointwise`, :meth:`groups`, or
    :meth:`lines`; their values have different integration meanings and are
    deliberately not interchangeable.
    """

    particle: str
    representation: str
    values: np.ndarray
    value_unit: str
    energies: Optional[np.ndarray] = None
    edges: Optional[np.ndarray] = None
    covariance: Optional[np.ndarray] = None

    def __post_init__(self):
        particle = str(self.particle).lower()
        if particle not in {"neutron", "photon", "electron"}:
            raise ValueError("particle must be 'neutron', 'photon', or 'electron'")
        object.__setattr__(self, "particle", particle)
        if self.representation not in {"pointwise", "groups", "lines"}:
            raise ValueError("unknown spectrum representation")

        values = _readonly_1d(self.values, "values", nonnegative=True)
        object.__setattr__(self, "values", values)
        if self.representation == "groups":
            if self.edges is None or self.energies is not None:
                raise ValueError("group spectra require edges and no energies")
            edges = _readonly_1d(self.edges, "edges", nonnegative=True)
            if len(edges) != len(values) + 1 or np.any(np.diff(edges) <= 0.0):
                raise ValueError("edges must be strictly increasing with one more value than groups")
            object.__setattr__(self, "edges", edges)
        else:
            if self.energies is None or self.edges is not None:
                raise ValueError(f"{self.representation} spectra require energies and no edges")
            energies = _readonly_1d(self.energies, "energies", nonnegative=True)
            if len(energies) != len(values):
                raise ValueError("energies and values must have the same length")
            if self.representation == "pointwise":
                if len(energies) < 2 or np.any(np.diff(energies) <= 0.0):
                    raise ValueError("pointwise energies must contain at least two strictly increasing values")
            elif len(np.unique(energies)) != len(energies):
                raise ValueError("line energies must be unique")
            object.__setattr__(self, "energies", energies)

        if self.covariance is not None:
            covariance = np.array(self.covariance, dtype=float, copy=True)
            if covariance.shape != (len(values), len(values)):
                raise ValueError("covariance must be square and match the spectrum values")
            if not np.all(np.isfinite(covariance)):
                raise ValueError("covariance must contain only finite values")
            if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-15):
                raise ValueError("covariance must be symmetric")
            if np.any(np.diag(covariance) < 0.0):
                raise ValueError("covariance diagonal must be non-negative")
            covariance.setflags(write=False)
            object.__setattr__(self, "covariance", covariance)

    @classmethod
    def pointwise(cls, energies, values, *, particle: str,
                  energy_unit: str = "MeV", value_unit: Optional[str] = None,
                  covariance=None) -> 'Spectrum':
        """Create a differential spectrum evaluated at energy points.

        Input values are differential in ``energy_unit``. They and any
        covariance are converted to an internal per-MeV representation.
        """
        defaults = {
            "neutron": "n/cm2/s/MeV",
            "photon": "photons/s/MeV",
            "electron": "electrons/s/MeV",
        }
        particle_key = str(particle).lower()
        try:
            factor = _ENERGY_FACTORS_TO_MEV[energy_unit]
        except KeyError as exc:
            raise ValueError("energy_unit must be 'eV', 'keV', or 'MeV'") from exc
        converted_covariance = None if covariance is None \
            else np.asarray(covariance, dtype=float) / (factor * factor)
        return cls(
            particle=particle_key, representation="pointwise",
            energies=_energy_to_mev(energies, energy_unit, "energies"),
            edges=None, values=np.asarray(values, dtype=float) / factor,
            value_unit=value_unit or defaults.get(particle_key, "1/s/MeV"),
            covariance=converted_covariance,
        )

    @classmethod
    def groups(cls, edges, values, *, particle: str,
               energy_unit: str = "MeV", value_unit: Optional[str] = None,
               covariance=None) -> 'Spectrum':
        """Create a spectrum whose values are integrated within energy groups."""
        defaults = {
            "neutron": "n/cm2/s/group",
            "photon": "photons/s/group",
            "electron": "electrons/s/group",
        }
        particle_key = str(particle).lower()
        return cls(
            particle=particle_key, representation="groups", energies=None,
            edges=_energy_to_mev(edges, energy_unit, "edges"),
            values=np.asarray(values, dtype=float),
            value_unit=value_unit or defaults.get(particle_key, "1/s/group"),
            covariance=covariance,
        )

    @classmethod
    def lines(cls, energies, strengths, *, particle: str,
              energy_unit: str = "MeV", value_unit: Optional[str] = None,
              covariance=None) -> 'Spectrum':
        """Create discrete spectral lines with integrated line strengths."""
        defaults = {
            "neutron": "n/cm2/s/line",
            "photon": "photons/s/line",
            "electron": "electrons/s/line",
        }
        particle_key = str(particle).lower()
        energies_mev = _energy_to_mev(energies, energy_unit, "energies")
        strengths_array = np.asarray(strengths, dtype=float)
        if strengths_array.ndim != 1 or len(strengths_array) != len(energies_mev):
            raise ValueError("line energies and strengths must be one-dimensional and have equal length")
        order = np.argsort(energies_mev)
        ordered_covariance = None
        if covariance is not None:
            source_covariance = np.asarray(covariance, dtype=float)
            ordered_covariance = source_covariance[np.ix_(order, order)]
        return cls(
            particle=particle_key, representation="lines", edges=None,
            energies=energies_mev[order],
            values=strengths_array[order],
            value_unit=value_unit or defaults.get(particle_key, "1/s/line"),
            covariance=ordered_covariance,
        )

    @property
    def total(self) -> float:
        """Integral of a pointwise spectrum, or sum of group/line values."""
        if self.representation == "pointwise":
            return float(np.trapezoid(self.values, self.energies))
        return float(np.sum(self.values))


class NeutronSpectrum:
    """Convenience constructors for neutron spectra."""

    @staticmethod
    def pointwise(energies, differential_flux, *, energy_unit: str = "MeV",
                  covariance=None) -> Spectrum:
        return Spectrum.pointwise(
            energies, differential_flux, particle="neutron",
            energy_unit=energy_unit, value_unit="n/cm2/s/MeV",
            covariance=covariance)

    @staticmethod
    def groups(edges, integrated_flux, *, energy_unit: str = "MeV",
               covariance=None) -> Spectrum:
        return Spectrum.groups(
            edges, integrated_flux, particle="neutron",
            energy_unit=energy_unit, value_unit="n/cm2/s/group",
            covariance=covariance)

    @staticmethod
    def lines(energies, strengths, *, energy_unit: str = "MeV",
              covariance=None) -> Spectrum:
        return Spectrum.lines(
            energies, strengths, particle="neutron",
            energy_unit=energy_unit, value_unit="n/cm2/s/line",
            covariance=covariance)
