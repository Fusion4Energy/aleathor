# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Experimental engineering responses folded with typed particle spectra."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from .spectra import Spectrum


def _readonly(values) -> np.ndarray:
    array = np.array(values, dtype=float, copy=True)
    array.setflags(write=False)
    return array


def _trap_weights(energy: np.ndarray) -> np.ndarray:
    delta = np.diff(energy)
    weights = np.empty_like(energy)
    weights[0] = 0.5 * delta[0]
    weights[-1] = 0.5 * delta[-1]
    if len(energy) > 2:
        weights[1:-1] = 0.5 * (energy[2:] - energy[:-2])
    return weights


@dataclass(frozen=True)
class Reaction:
    """An ENDF/ACE neutron reaction selected by its MT number."""

    mt: int

    def __post_init__(self):
        if isinstance(self.mt, bool) or not isinstance(self.mt, Integral) or self.mt <= 0:
            raise ValueError("reaction MT must be a positive integer")
        object.__setattr__(self, "mt", int(self.mt))

    @property
    def name(self) -> str:
        from ..nucdata import _reaction_name
        return _reaction_name(self.mt)


@dataclass(frozen=True)
class ReactionContributor:
    """One isotope/table contribution to an integrated reaction rate."""

    zaid: str
    Z: int
    A: int
    number_density: float
    value: float
    fraction: float

    @property
    def isotope(self) -> str:
        return f"{self.Z}-{self.A}"


@dataclass(frozen=True)
class SpectralContributions:
    """Contributions to a response integral by energy interval or line."""

    representation: str
    values: np.ndarray
    unit: str
    edges: Optional[np.ndarray] = None
    energies: Optional[np.ndarray] = None

    def __post_init__(self):
        object.__setattr__(self, "values", _readonly(self.values))
        if self.edges is not None:
            object.__setattr__(self, "edges", _readonly(self.edges))
        if self.energies is not None:
            object.__setattr__(self, "energies", _readonly(self.energies))

    @property
    def cumulative_fraction(self) -> np.ndarray:
        total = float(np.sum(self.values))
        if total <= 0.0:
            return np.full_like(self.values, np.nan)
        return np.cumsum(self.values) / total

    def plot(self, *, ax=None, per: str = "interval", **kwargs):
        """Plot interval/line contributions, optionally per unit lethargy."""
        import matplotlib.pyplot as plt
        if per not in {"interval", "lethargy"}:
            raise ValueError("per must be 'interval' or 'lethargy'")
        if ax is None:
            _, ax = plt.subplots()
        values = np.asarray(self.values)
        if self.representation == "pointwise":
            centers = np.sqrt(self.edges[:-1] * self.edges[1:]) \
                if np.all(self.edges > 0.0) else 0.5 * (self.edges[:-1] + self.edges[1:])
            if per == "lethargy":
                if np.any(self.edges <= 0.0):
                    raise ValueError("lethargy contributions require positive energies")
                values = values / np.log(self.edges[1:] / self.edges[:-1])
            ax.step(centers, values, where="mid", **kwargs)
            if np.all(centers > 0.0):
                ax.set_xscale("log")
        else:
            if per == "lethargy":
                raise ValueError("lethargy density is undefined for discrete lines")
            ax.vlines(self.energies, 0.0, values, **kwargs)
            if np.all(self.energies > 0.0):
                ax.set_xscale("log")
        ax.set_xlabel("Incident neutron energy (MeV)")
        ax.set_ylabel(f"Contribution ({self.unit})")
        ax.grid(True, alpha=0.25)
        return ax.figure


@dataclass(frozen=True)
class ResponseResult:
    """An integrated engineering response with attribution."""

    response: Reaction
    value: float
    unit: str
    spectrum: Spectrum
    spectral: SpectralContributions
    contributors: Tuple[ReactionContributor, ...]
    standard_uncertainty: Optional[float] = None

    def contributor_records(self, *, group_by: str = "table") -> list:
        """Return ranked contribution records grouped by table or isotope."""
        if group_by not in {"table", "isotope"}:
            raise ValueError("group_by must be 'table' or 'isotope'")
        grouped: Dict[tuple, dict] = {}
        for item in self.contributors:
            key = (item.zaid,) if group_by == "table" else (item.Z, item.A)
            record = grouped.setdefault(key, {
                "zaid": item.zaid if group_by == "table" else None,
                "Z": item.Z, "A": item.A, "value": 0.0,
                "number_density": 0.0,
            })
            record["value"] += item.value
            record["number_density"] += item.number_density
        records = list(grouped.values())
        for record in records:
            record["fraction"] = record["value"] / self.value \
                if self.value != 0.0 else 0.0
        records.sort(key=lambda row: abs(row["value"]), reverse=True)
        return records

    def spectral_contributions(self) -> SpectralContributions:
        return self.spectral


@dataclass(frozen=True)
class ReactionResponse:
    """Pointwise macroscopic response for one neutron reaction."""

    reaction: Reaction
    energies: np.ndarray
    values: np.ndarray
    components: Tuple[dict, ...]

    def __post_init__(self):
        object.__setattr__(self, "energies", _readonly(self.energies))
        object.__setattr__(self, "values", _readonly(self.values))

    def fold(self, spectrum: Spectrum) -> ResponseResult:
        if spectrum.particle != "neutron":
            raise ValueError("reaction responses require a neutron spectrum")
        expected_unit = {
            "pointwise": "n/cm2/s/MeV",
            "groups": "n/cm2/s/group",
            "lines": "n/cm2/s/line",
        }[spectrum.representation]
        if spectrum.value_unit != expected_unit:
            raise ValueError(
                f"reaction responses require local neutron flux in {expected_unit}")
        if spectrum.representation == "groups":
            raise ValueError(
                "group-integrated flux requires a compatible collapsed response; "
                "use a pointwise or line spectrum for this response")

        energy = spectrum.energies
        component_rates = []
        if spectrum.representation == "pointwise":
            if not np.array_equal(energy, self.energies):
                raise ValueError("pointwise spectrum energies must match the response grid")
            weights = _trap_weights(energy)
            integrand = self.values * spectrum.values
            spectral_values = 0.5 * (integrand[:-1] + integrand[1:]) * np.diff(energy)
            spectral = SpectralContributions(
                representation="pointwise", edges=energy,
                energies=None, values=spectral_values, unit="reactions/cm3/s")
            rate = float(np.sum(spectral_values))
            for component in self.components:
                component_rates.append(float(np.dot(
                    component["values"] * spectrum.values, weights)))
            uncertainty = None
            if spectrum.covariance is not None:
                sensitivity = self.values * weights
                variance = float(sensitivity @ spectrum.covariance @ sensitivity)
                uncertainty = float(np.sqrt(max(variance, 0.0)))
        else:
            if energy[0] < self.energies[0] or energy[-1] > self.energies[-1]:
                raise ValueError("line spectrum extends outside the response energy range")
            line_response = np.interp(energy, self.energies, self.values)
            spectral_values = line_response * spectrum.values
            spectral = SpectralContributions(
                representation="lines", energies=energy,
                edges=None, values=spectral_values, unit="reactions/cm3/s")
            rate = float(np.sum(spectral_values))
            for component in self.components:
                component_rates.append(float(np.dot(
                    np.interp(energy, self.energies, component["values"]),
                    spectrum.values)))
            uncertainty = None
            if spectrum.covariance is not None:
                variance = float(line_response @ spectrum.covariance @ line_response)
                uncertainty = float(np.sqrt(max(variance, 0.0)))

        contributors = []
        for component, component_rate in zip(self.components, component_rates):
            contributors.append(ReactionContributor(
                zaid=component["zaid"], Z=component["Z"], A=component["A"],
                number_density=component["number_density"], value=component_rate,
                fraction=component_rate / rate if rate != 0.0 else 0.0,
            ))
        contributors.sort(key=lambda item: abs(item.value), reverse=True)
        return ResponseResult(
            response=self.reaction, value=rate, unit="reactions/cm3/s",
            spectrum=spectrum, spectral=spectral,
            contributors=tuple(contributors), standard_uncertainty=uncertainty)


@dataclass(frozen=True)
class ReactionRateTable:
    """A collection of independently evaluated reaction rates."""

    results: Tuple[ResponseResult, ...]

    def __getitem__(self, mt: int) -> ResponseResult:
        for result in self.results:
            if result.response.mt == mt:
                return result
        raise KeyError(mt)

    def to_records(self) -> list:
        return [{
            "mt": result.response.mt,
            "reaction": result.response.name,
            "value": result.value,
            "unit": result.unit,
            "standard_uncertainty": result.standard_uncertainty,
        } for result in self.results]


@dataclass(frozen=True)
class HeatingResult:
    """Local nuclear heating produced by a supplied neutron spectrum."""

    value_W_cm3: float
    value_MeV_cm3_s: float
    spectrum: Spectrum
    spectral: SpectralContributions
    contributors: Tuple[dict, ...]
    standard_uncertainty_W_cm3: Optional[float] = None

    def contributor_records(self, *, group_by: str = "table") -> list:
        if group_by not in {"table", "isotope"}:
            raise ValueError("group_by must be 'table' or 'isotope'")
        grouped = {}
        for item in self.contributors:
            key = (item["zaid"],) if group_by == "table" else (item["Z"], item["A"])
            record = grouped.setdefault(key, {
                "zaid": item["zaid"] if group_by == "table" else None,
                "Z": item["Z"], "A": item["A"], "value_W_cm3": 0.0,
            })
            record["value_W_cm3"] += item["value_W_cm3"]
        records = list(grouped.values())
        for record in records:
            record["fraction"] = record["value_W_cm3"] / self.value_W_cm3 \
                if self.value_W_cm3 != 0.0 else 0.0
        records.sort(key=lambda row: abs(row["value_W_cm3"]), reverse=True)
        return records


class NuclearAnalysis:
    """A resolved nuclear material evaluated under one local neutron spectrum."""

    def __init__(self, material, spectrum: Spectrum):
        if not isinstance(spectrum, Spectrum) or spectrum.particle != "neutron":
            raise TypeError("spectrum must be a neutron Spectrum")
        expected_unit = {
            "pointwise": "n/cm2/s/MeV",
            "groups": "n/cm2/s/group",
            "lines": "n/cm2/s/line",
        }[spectrum.representation]
        if spectrum.value_unit != expected_unit:
            raise ValueError(
                f"nuclear analysis requires local neutron flux in {expected_unit}")
        self.material = material
        self.spectrum = spectrum
        self._responses: Dict[int, ReactionResponse] = {}

    @property
    def energy_grid(self) -> np.ndarray:
        if self.spectrum.representation == "groups":
            raise ValueError(
                "group-integrated spectra require a compatible collapsed response")
        return self.spectrum.energies

    def reaction_response(self, reaction) -> ReactionResponse:
        reaction = reaction if isinstance(reaction, Reaction) else Reaction(int(reaction))
        cached = self._responses.get(reaction.mt)
        if cached is not None:
            return cached
        energies = self.energy_grid
        components = []
        total = np.zeros_like(energies)
        for nuclide, number_density in self.material._components:
            available = {int(item["mt"]) for item in nuclide.reactions()}
            if reaction.mt == 1:
                microscopic = nuclide.xs_values("total", energies)
            elif reaction.mt == 2:
                microscopic = nuclide.xs_values("elastic", energies)
            elif reaction.mt == 27:
                microscopic = nuclide.xs_values("absorption", energies)
            else:
                if reaction.mt not in available:
                    microscopic = np.zeros_like(energies)
                else:
                    microscopic = nuclide.xs_values(reaction.mt, energies)
            values = np.asarray(microscopic, dtype=float) * number_density
            total += values
            components.append({
                "zaid": nuclide.zaid, "Z": nuclide.Z, "A": nuclide.A,
                "number_density": number_density, "values": _readonly(values),
                "available": reaction.mt in available or reaction.mt in {1, 2, 27},
            })
        if components and not any(item["available"] for item in components):
            raise ValueError(
                f"reaction MT {reaction.mt} ({reaction.name}) is unavailable "
                "for every nuclide table in this material")
        response = ReactionResponse(
            reaction=reaction, energies=energies, values=total,
            components=tuple(components))
        self._responses[reaction.mt] = response
        return response

    def reaction_rate(self, reaction) -> ResponseResult:
        return self.reaction_response(reaction).fold(self.spectrum)

    def reaction_rates(self, reactions: Iterable) -> ReactionRateTable:
        return ReactionRateTable(tuple(self.reaction_rate(item) for item in reactions))

    def photon_source(self, photon_edges, **kwargs):
        """Evaluate and fold the existing neutron-to-photon response."""
        if self.spectrum.representation != "pointwise":
            raise ValueError("photon_source currently requires a pointwise neutron spectrum")
        response = self.material.photon_response(
            self.spectrum.energies, photon_edges, **kwargs)
        return response.fold(self.spectrum.values)

    def heating(self) -> HeatingResult:
        """Fold ACE heating responses into local power density (W/cm³)."""
        if self.spectrum.representation == "groups":
            raise ValueError("heating requires a pointwise or line neutron spectrum")
        energy = self.spectrum.energies
        component_responses = []
        total_response = np.zeros_like(energy)
        for nuclide, number_density in self.material._components:
            values = np.asarray(
                nuclide.xs_values("heating", energy), dtype=float) * number_density
            total_response += values
            component_responses.append((nuclide, values))

        if self.spectrum.representation == "pointwise":
            weights = _trap_weights(energy)
            integrand = total_response * self.spectrum.values
            contributions_mev = 0.5 * (integrand[:-1] + integrand[1:]) * np.diff(energy)
            spectral = SpectralContributions(
                representation="pointwise", edges=energy, energies=None,
                values=contributions_mev * 1.602176634e-13, unit="W/cm3")
            component_mev = [float(np.dot(
                values * self.spectrum.values, weights))
                for _, values in component_responses]
            uncertainty = None
            if self.spectrum.covariance is not None:
                sensitivity = total_response * weights
                variance = float(sensitivity @ self.spectrum.covariance @ sensitivity)
                uncertainty = np.sqrt(max(variance, 0.0)) * 1.602176634e-13
        else:
            contributions_mev = total_response * self.spectrum.values
            spectral = SpectralContributions(
                representation="lines", edges=None, energies=energy,
                values=contributions_mev * 1.602176634e-13, unit="W/cm3")
            component_mev = [float(np.dot(values, self.spectrum.values))
                             for _, values in component_responses]
            uncertainty = None
            if self.spectrum.covariance is not None:
                variance = float(total_response @ self.spectrum.covariance @ total_response)
                uncertainty = np.sqrt(max(variance, 0.0)) * 1.602176634e-13

        value_mev = float(np.sum(contributions_mev))
        conversion = 1.602176634e-13
        contributors = tuple({
            "zaid": nuclide.zaid, "Z": nuclide.Z, "A": nuclide.A,
            "value_W_cm3": value * conversion,
        } for (nuclide, _), value in zip(component_responses, component_mev))
        return HeatingResult(
            value_W_cm3=value_mev * conversion,
            value_MeV_cm3_s=value_mev, spectrum=self.spectrum,
            spectral=spectral, contributors=contributors,
            standard_uncertainty_W_cm3=uncertainty)


@dataclass(frozen=True)
class MaterialComparison:
    """The same requested reaction rates evaluated for several materials."""

    results: Dict[str, ReactionRateTable]

    def to_records(self) -> list:
        records = []
        for material, table in self.results.items():
            for row in table.to_records():
                records.append({"material": material, **row})
        return records

    def ratios(self, *, reference: str) -> list:
        try:
            reference_table = self.results[reference]
        except KeyError as exc:
            raise KeyError(f"unknown reference material {reference!r}") from exc
        records = []
        for name, table in self.results.items():
            for result in table.results:
                reference_value = reference_table[result.response.mt].value
                records.append({
                    "material": name, "reference": reference,
                    "mt": result.response.mt,
                    "ratio": result.value / reference_value
                    if reference_value != 0.0 else None,
                })
        return records


def compare_materials(materials: Dict[str, object], *, spectrum: Spectrum,
                      responses: Sequence) -> MaterialComparison:
    """Compare resolved nuclear materials under one prescribed local spectrum."""
    if not materials:
        raise ValueError("materials must not be empty")
    if len(set(materials)) != len(materials):
        raise ValueError("material labels must be unique")
    results = {
        str(name): material.analyze(spectrum).reaction_rates(responses)
        for name, material in materials.items()
    }
    return MaterialComparison(results)
