# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""
Nuclear data module for cross-section lookup and transport calculations.

Reads ACE-format nuclear data files (continuous-energy neutron and photoatomic)
via the xsdir/xsdata directory system.

Example:
    import aleathor as ath
    from aleathor.nucdata import XsDir, Nuclide, NucMaterial, Multigroup

    # Load cross-section directory
    xsdir = XsDir("/path/to/xsdir")

    # Load a nuclide and query cross sections
    u235 = Nuclide(xsdir, "92235.80c")
    sigma_t = u235.xs_total(1.0)   # 1 MeV -> total XS in barns

    # Build a material and get macroscopic cross sections
    mat = NucMaterial()
    mat.add(u235, number_density=0.048)
    mfp = mat.mean_free_path(1.0)  # mean free path in cm

    # Multigroup collapse
    bounds = [20.0, 1.0, 0.1, 1e-5]  # 3-group, descending MeV
    mg = Multigroup(bounds)
    mg.collapse(u235)
    data = mg.get_data()  # dict with sigma_t, sigma_a, scatter_matrix, etc.
"""

from __future__ import annotations
import copy
import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple

import numpy as np

# Physical constants for mass-density -> number-density conversion.
AVOGADRO = 6.02214076e23          # 1/mol
NEUTRON_MASS_AMU = 1.00866491588  # atomic mass of the neutron (amu); AWR * this = nuclide mass
BOLTZMANN_MEV_PER_K = 8.617333262e-11

_CAPABILITY_BITS = {
    "stationary_elastic": 1 << 0,
    "absorption": 1 << 1,
    "free_gas": 1 << 2,
    "thermal_sab": 1 << 3,
    "fission": 1 << 4,
    "photon": 1 << 5,
    "urr": 1 << 6,
    "neutron_emission": 1 << 7,
    "delayed_neutron": 1 << 8,
    "photon_production": 1 << 9,
}
_CAPABILITY_ISSUES = (
    "ok", "empty_material", "unsupported_capability", "unsupported_particle",
    "unsupported_urr", "unsupported_reaction", "invalid_energy_distribution",
    "invalid_angular", "invalid_cross_sections", "invalid_temperature_mix",
    "invalid_thermal_association",
)
_DERIVED_RESPONSE_MTS = frozenset((*range(201, 208), 301, 444))

try:
    import pyalea._alea as _alea
except ImportError:
    _alea = None


class XsDir:
    """Cross-section directory (xsdir/xsdata) for resolving nuclide data.

    Args:
        path: Path to xsdir file or directory of .xsd files
        directory: If True, treat path as a directory of per-nuclide .xsd files
                   (FENDL-style). Default False.

    Example:
        xsdir = XsDir("/path/to/xsdir")
        xsdir = XsDir("/path/to/fendl/neutron", directory=True)
    """

    def __init__(self, path, *, directory: bool = False):
        if _alea is None:
            raise RuntimeError("Native extension not available")
        path = os.fspath(path)
        # The native xsdir reader uses '/' to locate the directory of relative
        # ACE filenames. Windows accepts '/' for both local and UNC paths.
        if os.name == "nt":
            path = path.replace("\\", "/")
        self._xsdir = _alea.XsDir(path, directory=directory)

    @property
    def count(self) -> int:
        """Number of entries in the directory."""
        return self._xsdir.count

    def find(self, zaid: str) -> Optional[Dict[str, Any]]:
        """Find an xsdir entry by ZAID string.

        Args:
            zaid: ZAID string, e.g. "92235.80c"

        Returns:
            Dict with zaid, awr, filename, file_type, address, temperature,
            or None if not found.
        """
        return self._xsdir.find(zaid)

    def find_temperature(
        self, zaid: str, kT: float, *, abs_tolerance: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Find a table in the same ZAID family at a requested temperature.

        The numeric evaluation suffix may differ, but the particle/table type
        must match. Temperatures and ``abs_tolerance`` are in MeV. ``None`` is
        returned when no table is within tolerance; ambiguous matches raise
        ``ValueError``.
        """
        return self._xsdir.find_temperature(
            zaid, kT, abs_tolerance=abs_tolerance)

    def find_temperature_bracket(
        self, zaid: str, kT: float,
    ) -> Optional[Dict[str, Any]]:
        """Find evaluated tables bracketing ``kT`` (MeV).

        Returns ``lower``, ``upper``, and ``upper_fraction``. An exact match
        uses the same entry at both bounds with a zero fraction. Extrapolation
        is not performed, so ``None`` is returned outside the available range.
        """
        return self._xsdir.find_temperature_bracket(zaid, kT)

    def __contains__(self, zaid: str) -> bool:
        return self._xsdir.find(zaid) is not None

    def __repr__(self) -> str:
        return f"XsDir(count={self.count})"


class Nuclide:
    """Decoded ACE nuclide with cross-section lookup.

    By default, nuclides are cached in the XsDir and shared across lookups.
    Use ``cached=False`` to get an independent copy that can be modified
    (e.g. for Doppler broadening).

    Args:
        xsdir: Cross-section directory
        zaid: ZAID string, e.g. "92235.80c"
        cached: If True (default), use cached nuclide from xsdir.
                If False, load a fresh independent copy.

    Example:
        u235 = Nuclide(xsdir, "92235.80c")
        print(u235.Z, u235.A)       # 92, 235
        print(u235.xs_total(1.0))   # total XS at 1 MeV in barns
    """

    def __init__(self, xsdir: XsDir, zaid: str, *, cached: bool = True):
        if _alea is None:
            raise RuntimeError("Native extension not available")
        self._nuc = _alea.Nuclide(xsdir._xsdir, zaid, cached=cached)

    @property
    def zaid(self) -> str:
        """ZAID string (e.g. '92235.80c')."""
        return self._nuc.zaid

    @property
    def Z(self) -> int:
        """Atomic number."""
        return self._nuc.Z

    @property
    def A(self) -> int:
        """Mass number."""
        return self._nuc.A

    @property
    def awr(self) -> float:
        """Atomic weight ratio."""
        return self._nuc.awr

    @property
    def kT_MeV(self) -> float:
        """Temperature kT in MeV."""
        return self._nuc.temperature

    @property
    def is_fissile(self) -> bool:
        """True if nuclide has fission data."""
        return self._nuc.is_fissile

    @property
    def has_urr(self) -> bool:
        """True if nuclide has unresolved resonance region data."""
        return self._nuc.has_urr

    @property
    def has_photon(self) -> bool:
        """True if nuclide has photon interaction data."""
        return self._nuc.has_photon

    @property
    def n_reactions(self) -> int:
        """Number of non-elastic reactions."""
        return self._nuc.n_reactions

    @property
    def n_energies(self) -> int:
        """Number of energy grid points."""
        return self._nuc.n_energies

    def xs_total(self, energy: float) -> float:
        """Total cross section (barns) at energy (MeV)."""
        return self._nuc.xs_total(energy)

    def xs_absorption(self, energy: float) -> float:
        """Absorption cross section (barns) at energy (MeV)."""
        return self._nuc.xs_absorption(energy)

    def xs_elastic(self, energy: float) -> float:
        """Elastic scattering cross section (barns) at energy (MeV)."""
        return self._nuc.xs_elastic(energy)

    def xs_reaction(self, mt: int, energy: float) -> float:
        """Cross section (barns) for reaction MT at energy (MeV)."""
        return self._nuc.xs_reaction(mt, energy)

    def xs_heating(self, energy: float) -> float:
        """Heating number (MeV*barn) at energy (MeV)."""
        return self._nuc.xs_heating(energy)

    def xs_values(self, reaction, energies):
        """Evaluate a reaction over energies in one C call."""
        import numpy as np
        values = np.ascontiguousarray(energies, dtype=float)
        if isinstance(reaction, bool):
            raise TypeError("reaction must be a name or MT integer, not bool")
        if isinstance(reaction, int):
            return self._nuc.xs_values(3, reaction, values)
        kinds = {"total": (0, 0), "absorption": (1, 0), "elastic": (2, 0),
                 "fission": (3, 18), "capture": (3, 102), "heating": (4, 0),
                 "photon_production": (5, 0)}
        try:
            kind, mt = kinds[str(reaction).lower()]
        except KeyError as exc:
            raise ValueError(f"unknown reaction {reaction!r}") from exc
        return self._nuc.xs_values(kind, mt, values)

    def heating_per_collision(self, energy: float) -> float:
        """Average energy deposited per collision (MeV)."""
        return self._nuc.heating_per_collision(energy)

    def nu_bar(self, energy: float) -> float:
        """Average neutrons per fission at energy (MeV).

        Raises ValueError if the nuclide is not fissile.
        """
        return self._nuc.nu_bar(energy)

    def prompt_nu_bar(self, energy: float) -> float:
        """Average prompt neutrons per fission at incident energy (MeV)."""
        return self._nuc.prompt_nu_bar(energy)

    def delayed_nu_bar(self, energy: float) -> float:
        """Average delayed neutrons per fission at incident energy (MeV).

        Zero is returned when the table has no separate delayed-yield data.
        """
        return self._nuc.delayed_nu_bar(energy)

    def capabilities(self) -> Dict[str, Any]:
        """Report which decoded collision-physics capabilities are usable.

        This is an inspection method: it does not prepare transport state or
        sample collisions. ``ready`` is false when libalea found malformed or
        unsupported active physics; ``detail`` identifies the first issue.
        """
        raw = dict(self._nuc.capabilities())
        issue_code = int(raw["issue"])
        raw["available"] = tuple(
            name for name, bit in _CAPABILITY_BITS.items()
            if int(raw["available_mask"]) & bit)
        raw["missing"] = tuple(
            name for name, bit in _CAPABILITY_BITS.items()
            if int(raw["missing_mask"]) & bit)
        raw["issue_code"] = issue_code
        raw["issue"] = (_CAPABILITY_ISSUES[issue_code]
                        if 0 <= issue_code < len(_CAPABILITY_ISSUES)
                        else f"unknown_{issue_code}")
        raw["ready"] = issue_code == 0 and not raw["missing"]
        return raw

    def doppler_broaden(self, kT_target: float) -> None:
        """Doppler-broaden cross sections in-place to target temperature.

        Args:
            kT_target: Target temperature in MeV (e.g. 2.53e-8 for 293.6 K)

        Only works on non-cached nuclides (``cached=False``).
        Can only broaden to a higher temperature than the current one.
        Nuclides with unresolved-resonance probability tables are rejected:
        broadening only the pointwise cross sections would leave those tables
        at the source temperature.
        """
        if self.has_urr:
            raise ValueError(
                "cannot Doppler-broaden a nuclide with URR probability tables; "
                "select or interpolate evaluated temperature tables instead"
            )
        self._nuc.doppler_broaden(kT_target)

    def urr_factors(self, energy: float, xi: float) -> Optional[Dict[str, float]]:
        """Get URR probability table cross-section factors.

        Args:
            energy: Incident energy (MeV)
            xi: Random number [0, 1) for band selection

        Returns:
            Dict with total, elastic, fission, capture, heating factors,
            or None if URR doesn't apply at this energy.
        """
        return self._nuc.urr_factors(energy, xi)

    def photon_xs_incoherent(self, energy: float) -> float:
        """Compton (incoherent) scattering cross section (barns)."""
        return self._nuc.photon_xs_incoherent(energy)

    def photon_xs_coherent(self, energy: float) -> float:
        """Rayleigh (coherent) scattering cross section (barns)."""
        return self._nuc.photon_xs_coherent(energy)

    def photon_xs_photoelectric(self, energy: float) -> float:
        """Photoelectric cross section (barns)."""
        return self._nuc.photon_xs_photoelectric(energy)

    def photon_xs_pair(self, energy: float) -> float:
        """Pair production cross section (barns)."""
        return self._nuc.photon_xs_pair(energy)

    def photon_production_xs(self, energy: float) -> float:
        """Aggregate neutron-induced photon-production cross section (barns)."""
        return self._nuc.photon_production_xs(energy)

    def photon_productions(self) -> List[Dict[str, Any]]:
        """Decoded neutron-induced photon-production channel metadata.

        Each entry contains ``index``, the ACE photon-production ``mt``, its
        neutron ``parent_mt``, ``mf``, whether values are production cross
        sections, and ``energy_law`` when a spectrum is available.
        """
        return self._nuc.photon_productions()

    def photon_production_audit(
        self,
        *,
        relative_tolerance: float = 5e-4,
        absolute_tolerance: float = 1e-14,
    ) -> Dict[str, Any]:
        """Compare GPD with decoded photon channels on the native grid.

        The result distinguishes an unavailable GPD aggregate from a failed
        consistency check and reports the largest native-grid discrepancy.
        Differences are microscopic photon-production cross sections in barns.
        """
        return dict(self._nuc.photon_production_audit(
            relative_tolerance=float(relative_tolerance),
            absolute_tolerance=float(absolute_tolerance),
        ))

    def energy_grid(self) -> List[float]:
        """Get the energy grid (MeV, ascending)."""
        return self._nuc.energy_grid()

    def reactions(self) -> List[Dict[str, Any]]:
        """Get list of reactions with mt, q_value, ty."""
        return self._nuc.reactions()

    def reaction_yield(self, mt: int, energy: float) -> float:
        """Get neutron yield for reaction MT at energy (MeV)."""
        return self._nuc.reaction_yield(mt, energy)

    def plot_xs(self, reactions=None, *, ax=None, energy_range=None,
                loglog: bool = True, save: Optional[str] = None,
                title: Optional[str] = None, **kwargs):
        """Plot this nuclide's microscopic cross sections (barns) vs energy (MeV).

        Args:
            reactions: Reaction name(s) or ENDF MT number(s) to plot. Names:
                ``"total"``, ``"elastic"``, ``"absorption"``, ``"fission"``,
                ``"capture"``. Integers are treated as MT numbers (via
                :meth:`xs_reaction`). A single value or a list is accepted.
                Defaults to total/elastic/absorption (plus fission if fissile).
            ax: Existing matplotlib Axes to draw on (a new figure is created
                if omitted).
            energy_range: Optional ``(emin, emax)`` in MeV to restrict the grid.
            loglog: Use log-log axes (default True).
            save: Save the figure to this path instead of showing it.
            title: Plot title (defaults to the ZAID).
            **kwargs: Forwarded to ``Axes.plot`` for each reaction line.

        Returns:
            The matplotlib ``Figure``.

        Example:
            u235 = Nuclide(xsdir, "92235.80c")
            u235.plot_xs()
            u235.plot_xs(["total", "fission", 102])
        """
        from .plotting import plot_nuclide_xs
        return plot_nuclide_xs(self, reactions, ax=ax, energy_range=energy_range,
                               loglog=loglog, save=save, title=title, **kwargs)

    def __repr__(self) -> str:
        return f"Nuclide('{self.zaid}', Z={self.Z}, A={self.A})"


class ThermalScattering:
    """Read-only ACE thermal-scattering table, such as water S(alpha,beta).

    Energies and table temperature are in MeV; microscopic cross sections are
    in barns. This class exposes evaluated data only and does not change a
    :class:`NucMaterial` transport model.
    """

    def __init__(self, xsdir: XsDir, zaid: str):
        if _alea is None:
            raise RuntimeError("Native extension not available")
        self._xsdir = xsdir
        self._thermal = _alea.ThermalScattering(xsdir._xsdir, zaid)

    @property
    def zaid(self) -> str:
        return self._thermal.zaid

    @property
    def awr(self) -> float:
        return self._thermal.awr

    @property
    def kT_MeV(self) -> float:
        """Table temperature kT in MeV."""
        return self._thermal.temperature

    @property
    def temperature_K(self) -> float:
        """Table temperature in kelvin."""
        return self.kT_MeV / BOLTZMANN_MEV_PER_K

    def xs_total(self, energy: float) -> float:
        return self._thermal.xs_total(energy)

    def xs_elastic(self, energy: float) -> float:
        return self._thermal.xs_elastic(energy)

    def xs_inelastic(self, energy: float) -> float:
        return self._thermal.xs_inelastic(energy)

    def xs_values(self, reaction, energies) -> np.ndarray:
        """Evaluate total, elastic, or inelastic cross sections in one call."""
        kinds = {"total": 0, "elastic": 1, "inelastic": 2}
        try:
            kind = kinds[str(reaction).lower()]
        except KeyError as exc:
            raise ValueError(
                "reaction must be 'total', 'elastic', or 'inelastic'") from exc
        values = np.ascontiguousarray(energies, dtype=float)
        if values.ndim != 1:
            raise ValueError("energies must be a one-dimensional array")
        return self._thermal.xs_values(kind, values)

    def __repr__(self) -> str:
        return f"ThermalScattering('{self.zaid}')"


@dataclass(frozen=True)
class MacroscopicResponse:
    """A material response evaluated versus incident neutron energy.

    This object contains no flux weighting or volume integration. ``values``
    therefore retain the response unit stated by ``unit``.
    """

    energies: np.ndarray
    values: np.ndarray
    unit: str
    quantity: str
    mt: Optional[int]
    components: Tuple[Dict[str, Any], ...]

    def __post_init__(self):
        energies = np.array(self.energies, dtype=float, copy=True)
        values = np.array(self.values, dtype=float, copy=True)
        if energies.ndim != 1 or values.shape != energies.shape:
            raise ValueError("energies and values must be matching 1-D arrays")
        energies.setflags(write=False)
        values.setflags(write=False)
        object.__setattr__(self, "energies", energies)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class NuclearDataAudit:
    """Availability and provenance report for a resolved nuclear material."""

    components: Tuple[Dict[str, Any], ...]
    reaction_availability: Dict[int, str]
    response_availability: Dict[int, str]
    photon_availability: str
    capability_coverage: str
    provenance: Dict[str, Any]

    def require(self, reaction, *, every_component: bool = False) -> None:
        """Raise unless a requested MT is available in the material.

        By default, availability in at least one component is sufficient for
        a valid material response. Set ``every_component=True`` when every
        constituent table must carry the MT.
        """
        mt = int(reaction.mt if hasattr(reaction, "mt") else reaction)
        availability = (self.response_availability if mt in _DERIVED_RESPONSE_MTS
                        else self.reaction_availability)
        status = availability.get(mt)
        if status is None:
            raise KeyError(f"MT {mt} was not requested in this audit")
        if status == "present_in_none":
            raise ValueError(f"MT {mt} is not present in any material component")
        if every_component and status != "present_in_all":
            raise ValueError(
                f"MT {mt} availability is {status}, not present_in_all")


class NucMaterial:
    """Nuclear material composition for transport calculations.

    A material is a collection of nuclides with number densities,
    providing macroscopic cross-section lookup and collision sampling.

    Example:
        mat = NucMaterial()
        mat.add(u235, 0.048)   # 0.048 atoms/barn-cm
        mat.add(o16, 0.024)
        print(mat.mean_free_path(1.0))   # cm at 1 MeV
    """

    def __init__(self):
        if _alea is None:
            raise RuntimeError("Native extension not available")
        self._mat = _alea.NucMaterial()
        self._components: List[Tuple[Nuclide, float]] = []
        self._provenance: Dict[str, Any] = {}

    def add(self, nuclide: Nuclide, number_density: float) -> 'NucMaterial':
        """Add a nuclide component.

        Args:
            nuclide: Nuclide to add
            number_density: Number density in atoms/barn-cm

        Returns:
            self (for chaining)
        """
        self._mat.add(nuclide._nuc, number_density)
        self._components.append((nuclide, float(number_density)))
        return self

    @property
    def provenance(self) -> Dict[str, Any]:
        """Resolution metadata, returned as an independent copy.

        Manually assembled nuclear materials have an empty provenance record.
        Materials created with ``Material.nuclear()`` or ``Cell.nuclear()``
        record the density, temperature and selected ACE table components.
        """
        return copy.deepcopy(self._provenance)

    def audit(self, reactions=None) -> 'NuclearDataAudit':
        """Report reaction, derived-response, and capability availability.

        ``present_in_all``, ``present_in_some``, and ``present_in_none`` state
        only where data exist; they are not data-quality judgements. Derived
        MT 201--207 production totals, MT 301 heating, and MT 444 damage energy
        are separated from mutually exclusive neutron reactions. Aggregate
        MTs 1, 2 and 27 use their dedicated ACE cross sections.
        """
        requested = tuple(dict.fromkeys(
            int(item.mt if hasattr(item, "mt") else item)
            for item in (() if reactions is None else reactions)))
        rows = []
        reaction_requested = tuple(mt for mt in requested
                                   if mt not in _DERIVED_RESPONSE_MTS)
        response_requested = tuple(mt for mt in requested
                                   if mt in _DERIVED_RESPONSE_MTS)
        reaction_counts = {mt: 0 for mt in reaction_requested}
        response_counts = {mt: 0 for mt in response_requested}
        for nuclide, number_density in self._components:
            mts = {int(item["mt"]) for item in nuclide.reactions()}
            photon_channels = nuclide.photon_productions()
            present_reactions = tuple(
                mt for mt in reaction_requested if mt in mts or mt in {1, 2, 27})
            present_responses = tuple(
                mt for mt in response_requested
                if mt == 301 or mt in mts or (mt == 202 and photon_channels))
            for mt in present_reactions:
                reaction_counts[mt] += 1
            for mt in present_responses:
                response_counts[mt] += 1
            capability = (nuclide.capabilities()
                          if hasattr(nuclide, "capabilities") else None)
            rows.append({
                "zaid": nuclide.zaid,
                "Z": nuclide.Z,
                "A": nuclide.A,
                "number_density": number_density,
                "temperature_kT_MeV": nuclide.kT_MeV,
                "has_urr": nuclide.has_urr,
                "reaction_mts": tuple(sorted(mts)),
                "requested_reactions": present_reactions,
                "requested_responses": present_responses,
                "photon_channel_count": len(photon_channels),
                "capability_report": capability,
            })
        count = len(rows)
        def availability(counts):
            return {
                mt: ("present_in_none" if present == 0 else
                     "present_in_all" if present == count else "present_in_some")
                for mt, present in counts.items()
            }
        return NuclearDataAudit(
            components=tuple(rows),
            reaction_availability=availability(reaction_counts),
            response_availability=availability(response_counts),
            photon_availability=("present_in_all" if rows and all(
                row["photon_channel_count"] > 0 for row in rows) else
                "present_in_some" if any(
                    row["photon_channel_count"] > 0 for row in rows)
                else "present_in_none"),
            capability_coverage=("unknown" if not rows or any(
                row["capability_report"] is None for row in rows) else
                "supported" if all(row["capability_report"]["ready"] for row in rows)
                else "partial" if any(row["capability_report"]["ready"] for row in rows)
                else "unsupported"),
            provenance=self.provenance)

    def add_temperature_mix(
        self,
        lower: Nuclide,
        upper: Nuclide,
        upper_fraction: float,
        number_density: float,
    ) -> 'NucMaterial':
        """Add one nuclide using two bracketing temperature tables.

        Expected cross sections are linearly interpolated with
        ``upper_fraction`` while collision distributions remain attached to
        the selected table. When both tables contain URR probability data,
        libalea evaluates them with the same probability quantile. This
        correlation would be lost by adding the two weighted components with
        separate :meth:`add` calls.

        Args:
            lower: Lower-temperature evaluated table.
            upper: Upper-temperature evaluated table for the same nuclide.
            upper_fraction: Interpolation fraction in the closed interval
                from zero to one.
            number_density: Total number density in atoms/barn-cm.

        Returns:
            self (for chaining)
        """
        fraction = float(upper_fraction)
        density = float(number_density)
        self._mat.add_temperature_mix(
            lower._nuc, upper._nuc, fraction, density)
        if fraction < 1.0:
            self._components.append((lower, (1.0 - fraction) * density))
        if fraction > 0.0:
            self._components.append((upper, fraction * density))
        return self

    def macroscopic_photon_production_matrix(
        self,
        neutron_energies,
        photon_edges,
        *,
        samples_per_channel: int = 2048,
        seed: int = 1,
        allow_partial: bool = False,
        include_channels: bool = False,
        include_lines: bool = True,
        _energy_offset: int = 0,
        _component_filter: int = -1,
        _parent_mt_filter: int = -1,
    ) -> 'MacroscopicPhotonProductionMatrix':
        """Calculate a matrix of macroscopic photon-production cross sections.

        Rows correspond to pointwise incident neutron energies and columns to
        photon bins. Values are expected photons in each bin per centimetre of
        neutron path through this material (cm⁻¹), already integrated over
        each photon bin. No neutron flux is applied. Supported distributions
        are integrated directly; remaining distributions are sampled per
        channel and weighted with their exact production cross sections.

        Args:
            neutron_energies: One-dimensional incident-energy points (MeV).
            photon_edges: Strictly increasing photon-bin edges (MeV). Bins are
                left-closed/right-open, except that the last includes its upper edge.
            samples_per_channel: Photon samples per channel and neutron energy
                when direct integration is unavailable. More samples reduce
                the reported Monte Carlo error for those channels only.
            seed: Seed for deterministic event-addressed sampling.
            allow_partial: Return a result when decoded channels fail the
                native-grid audit against the published aggregate response.
            include_channels: Preserve individual production-channel responses.
                This is normally only needed internally for
                :meth:`PhotonSourceSpectrum.contributors`.
            include_lines: Retain energies and macroscopic production cross
                sections for single-line channels (ACE laws 2 and 3), so plots
                can show lines even within a continuum and folds can preserve
                fixed-energy lines. Storage scales with
                channel count times neutron-energy count, not photon-bin count.

        Returns:
            :class:`MacroscopicPhotonProductionMatrix` with bin-integrated
            cross sections, sampling errors, and channel-coverage information.
        """
        energies = np.ascontiguousarray(neutron_energies, dtype=float)
        edges = np.ascontiguousarray(photon_edges, dtype=float)
        if energies.ndim != 1 or not len(energies):
            raise ValueError("neutron_energies must be a non-empty 1-D array")
        if edges.ndim != 1 or len(edges) < 2:
            raise ValueError("photon_edges must contain at least two values")
        if (isinstance(samples_per_channel, bool) or
                not isinstance(samples_per_channel, (int, np.integer)) or
                samples_per_channel <= 0):
            raise ValueError("samples_per_channel must be a positive integer")
        if not any(nuclide.photon_productions() for nuclide, _ in self._components):
            raise ValueError("material has no decoded neutron-induced photon-production channels")

        native = self._mat.macroscopic_photon_production_matrix(
            energies, edges,
            samples_per_channel=int(samples_per_channel), seed=int(seed),
            by_channel=bool(include_channels),
            energy_offset=int(_energy_offset),
            component_filter=int(_component_filter),
            parent_mt_filter=int(_parent_mt_filter),
            include_lines=bool(include_lines),
        )
        result = MacroscopicPhotonProductionMatrix(
            neutron_energies=energies.copy(),
            photon_edges=edges.copy(),
            values=native["values"],
            standard_error=native["standard_error"],
            production_total=native["production_total"],
            accounted_total=native["accounted_total"],
            collision_total=native["collision_total"],
            samples_per_channel=int(samples_per_channel),
            seed=int(seed),
            channels=tuple(native.get("channels", ())),
            channel_values=native.get("channel_values"),
            channel_standard_error=native.get("channel_standard_error"),
            aggregate_available=native.get("aggregate_available"),
            native_grid_consistent=native.get("native_grid_consistent"),
            discrete_line_energies=native.get("discrete_line_energies"),
            discrete_line_values=native.get("discrete_line_values"),
            discrete_line_fixed=native.get("discrete_line_fixed"),
        )
        if not allow_partial and result.coverage_status == "inconsistent":
            raise RuntimeError(
                "decoded photon-production channels do not reproduce the "
                "published aggregate on the native ACE energy grid; "
                "pass allow_partial=True to inspect the partial result"
            )
        return result

    def photon_source(
        self, spectrum, photon_edges, *, samples_per_channel: int = 2048,
        seed: int = 1, allow_partial: bool = False,
        chunk_size: int = 32,
        memory_budget_bytes: int = 64 << 20,
        include_lines: bool = False,
    ) -> 'PhotonSourceSpectrum':
        """Fold a pointwise neutron spectrum without storing a full response.

        The returned source can answer isotope, reaction, and incident-energy
        attribution queries by evaluating bounded channel blocks on demand.
        ``memory_budget_bytes`` bounds the response arrays for one block.
        Supported photon distributions are integrated directly; others use
        ``samples_per_channel`` samples per channel and neutron energy.
        With ``include_lines=True``, retain folded fixed-energy lines and the
        remaining binned contribution for an optional discrete-line view.
        """
        if getattr(spectrum, "representation", None) != "pointwise":
            raise ValueError("photon_source requires a pointwise neutron spectrum")
        if getattr(spectrum, "value_unit", None) != "n/cm2/s/MeV":
            raise ValueError("photon_source requires n/cm2/s/MeV")
        energy = np.array(spectrum.energies, dtype=float, copy=True)
        flux = np.array(spectrum.values, dtype=float, copy=True)
        edges = np.array(photon_edges, dtype=float, copy=True)
        if (energy.ndim != 1 or len(energy) < 2 or
                np.any(np.diff(energy) <= 0) or not np.all(np.isfinite(energy))):
            raise ValueError("neutron energies must be strictly increasing")
        if (flux.shape != energy.shape or not np.all(np.isfinite(flux)) or
                np.any(flux < 0)):
            raise ValueError("neutron flux must match energies and be non-negative")
        if (edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or
                np.any(edges < 0) or np.any(np.diff(edges) <= 0)):
            raise ValueError("photon edges must be finite, non-negative, and increasing")
        if isinstance(chunk_size, bool) or int(chunk_size) != chunk_size or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if (isinstance(memory_budget_bytes, bool) or
                int(memory_budget_bytes) != memory_budget_bytes or
                memory_budget_bytes < 1024):
            raise ValueError("memory_budget_bytes must be an integer of at least 1024")
        if (isinstance(samples_per_channel, bool) or
                not isinstance(samples_per_channel, (int, np.integer)) or
                samples_per_channel <= 0):
            raise ValueError("samples_per_channel must be a positive integer")

        # Snapshot the material so later additions cannot alter attribution.
        material = NucMaterial()
        for nuclide, density in self._components:
            material.add(nuclide, density)
        evaluator = _PhotonSourceEvaluator(
            material, energy, flux, edges, int(samples_per_channel),
            int(seed), bool(allow_partial), int(chunk_size),
            int(memory_budget_bytes), bool(include_lines))
        rates, errors, status, decoded_rate, aggregate_rate, lines = evaluator.total()
        return PhotonSourceSpectrum(
            photon_edges=edges, rates=rates, standard_error=errors,
            channels_complete=status in {"verified", "requested_grid_consistent"},
            coverage_status=status,
            decoded_production_rate_density=decoded_rate,
            aggregate_production_rate_density=aggregate_rate,
            _evaluator=evaluator,
            discrete_line_energies=None if lines is None else lines[0],
            discrete_line_rates=None if lines is None else lines[1])

    def macroscopic_photon_production_xs(
        self,
        neutron_energies,
        photon_window,
        **kwargs,
    ) -> 'MacroscopicPhotonProductionCurve':
        """Macroscopic photon-production cross section in one photon window.

        At each incident neutron energy, ``values`` gives the expected number
        of photons in ``photon_window`` per centimetre of neutron path (cm⁻¹).
        This includes material number densities and photon multiplicities;
        it is not an emission probability. No neutron flux is applied.

        ``photon_window`` is a (low, high) pair in MeV. Calculation options
        are forwarded to :meth:`macroscopic_photon_production_matrix`, including
        ``samples_per_channel`` and ``allow_partial``. The returned
        :class:`MacroscopicPhotonProductionCurve` also
        exposes ``yield_per_collision``, an expected photon count per collision.
        """
        try:
            low, high = photon_window
        except (TypeError, ValueError) as exc:
            raise ValueError("photon_window must be a (low, high) pair in MeV") from exc
        response = self.macroscopic_photon_production_matrix(
            neutron_energies, [low, high], **kwargs)
        return response.window_curve()

    def photon_window_responses(
        self,
        neutron_energies,
        photon_windows,
        **kwargs,
    ) -> Tuple['MacroscopicPhotonProductionCurve', ...]:
        """Evaluate several photon windows with shared channel evaluations.

        Non-overlapping windows are evaluated together as bins of one response
        calculation. Overlapping windows are split into the minimum practical
        number of non-overlapping batches, preserving input order in the
        returned tuple.
        """
        windows = []
        for index, window in enumerate(photon_windows):
            try:
                low, high = (float(value) for value in window)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "each photon window must be a (low, high) pair in MeV"
                ) from exc
            if not (np.isfinite(low) and np.isfinite(high) and
                    0.0 <= low < high):
                raise ValueError(
                    "photon windows must be finite with 0 <= low < high")
            windows.append((index, low, high))
        if not windows:
            return ()

        batches = []
        for item in sorted(windows, key=lambda value: (value[1], value[2])):
            for batch in batches:
                if batch[-1][2] <= item[1]:
                    batch.append(item)
                    break
            else:
                batches.append([item])

        curves = [None] * len(windows)
        for batch in batches:
            edges = sorted({edge for _, low, high in batch
                            for edge in (low, high)})
            response = self.macroscopic_photon_production_matrix(
                neutron_energies, edges, **kwargs)
            for original_index, low, high in batch:
                bin_index = int(np.searchsorted(response.photon_edges, low))
                if (bin_index + 1 >= len(response.photon_edges) or
                        response.photon_edges[bin_index] != low or
                        response.photon_edges[bin_index + 1] != high):
                    raise RuntimeError("internal photon-window batching error")
                curves[original_index] = response.bin_curve(bin_index)
        return tuple(curves)

    def analyze(self, spectrum) -> 'NuclearAnalysis':
        """Create an experimental analysis under a typed neutron spectrum.

        Convenience bridge to ``aleathor.experimental.NuclearAnalysis``.
        This workflow is experimental and may change without compatibility
        guarantees.
        """
        from .experimental.responses import NuclearAnalysis
        return NuclearAnalysis(self, spectrum)

    def macroscopic_xs(self, reaction, neutron_energies):
        """Evaluate the macroscopic cross section for a neutron reaction.

        ``reaction`` is an MT integer or an object with an ``mt`` attribute.
        ``neutron_energies`` is a scalar or a one-dimensional grid in MeV.
        The result's ``values`` are cross sections in cm⁻¹, summed over
        nuclides as number density times microscopic cross section.
        ``energies`` records the evaluation grid and ``components`` retains
        each nuclide's contribution. No neutron flux is applied.
        Production totals (MT 201--207), heating (MT 301), and damage energy
        (MT 444) have different meanings or units and are deliberately exposed
        by dedicated methods.
        """
        mt = reaction.mt if hasattr(reaction, "mt") else reaction
        if isinstance(mt, bool) or not isinstance(mt, (int, np.integer)):
            raise TypeError("reaction must be an MT integer or expose an integer mt")
        mt = int(mt)
        if mt in range(201, 208):
            raise ValueError(
                f"MT {mt} is a particle-production response; use "
                "particle_production_xs(product, energies)")
        if mt == 301:
            raise ValueError("MT 301 is an energy response; use heating_response(energies)")
        if mt == 444:
            raise ValueError(
                "MT 444 is an energy response; use damage_energy_response(energies)")
        return self._response_curve(mt, neutron_energies, unit="cm^-1",
                                    quantity=f"MT {mt} macroscopic cross section")

    def particle_production_xs(self, product: str, neutron_energies):
        """Macroscopic emitted-particle production response in cm^-1.

        ``product`` is neutron, photon, proton, deuteron, triton, helium3
        (or he3), or alpha. Values count expected emitted particles per unit
        path length; they are not probabilities for a distinct event channel.
        """
        products = {
            "neutron": 201, "proton": 203, "deuteron": 204,
            "triton": 205, "helium3": 206, "he3": 206, "alpha": 207,
        }
        key = str(product).lower().replace("-", "")
        if key == "photon":
            if not any(nuclide.photon_productions()
                       for nuclide, _ in self._components):
                raise ValueError(
                    "photon production is unavailable for every material component")
            return self._response_curve(
                "photon_production", neutron_energies, unit="cm^-1",
                quantity="photon production", mt=202, require_reaction=False)
        try:
            mt = products[key]
        except KeyError as exc:
            raise ValueError(
                "product must be neutron, photon, proton, deuteron, triton, "
                "helium3/he3, or alpha") from exc
        return self._response_curve(
            mt, neutron_energies, unit="cm^-1",
            quantity=f"{key} production")

    def heating_response(self, neutron_energies):
        """Macroscopic ACE heating response versus energy, in MeV/cm."""
        return self._response_curve(
            "heating", neutron_energies, unit="MeV/cm",
            quantity="heating", mt=301, require_reaction=False)

    def damage_energy_response(self, neutron_energies):
        """Macroscopic damage-energy response (MT 444), in MeV/cm."""
        return self._response_curve(
            444, neutron_energies, unit="MeV/cm", quantity="damage energy")

    def _response_curve(self, reaction, neutron_energies, *, unit, quantity,
                        mt=None, require_reaction=True):
        energies = np.atleast_1d(np.asarray(neutron_energies, dtype=float))
        if energies.ndim != 1 or not len(energies):
            raise ValueError("neutron_energies must be one energy or a non-empty 1-D grid")
        if not np.all(np.isfinite(energies)) or np.any(energies < 0.0):
            raise ValueError("neutron_energies must be finite and non-negative")
        response_mt = int(reaction) if mt is None else int(mt)
        components = []
        found = not require_reaction
        total = np.zeros_like(energies)
        for nuclide, number_density in self._components:
            mts = {int(item["mt"]) for item in nuclide.reactions()}
            available = response_mt in mts or response_mt in {1, 2, 27}
            if require_reaction and not available:
                values = np.zeros_like(energies)
            else:
                found = True
                values = (np.asarray(nuclide.xs_values(reaction, energies), dtype=float)
                          * number_density)
            values = np.array(values, copy=True)
            values.setflags(write=False)
            total += values
            components.append({
                "zaid": nuclide.zaid,
                "number_density": number_density,
                "values": values,
            })
        if not found:
            raise ValueError(f"MT {response_mt} is unavailable for every material component")
        return MacroscopicResponse(
            energies=energies, values=total, unit=unit, quantity=quantity,
            mt=response_mt, components=tuple(components))

    def xs_total(self, energy: float) -> float:
        """Macroscopic total cross section (cm^-1) at energy (MeV)."""
        return self._mat.xs_total(energy)

    def xs_absorption(self, energy: float) -> float:
        """Macroscopic absorption cross section (cm^-1)."""
        return self._mat.xs_absorption(energy)

    def xs_elastic(self, energy: float) -> float:
        """Macroscopic elastic scattering cross section (cm^-1)."""
        return self._mat.xs_elastic(energy)

    def mean_free_path(self, energy: float) -> float:
        """Mean free path (cm) at energy (MeV)."""
        return self._mat.mean_free_path(energy)

    def sample_distance(self, energy: float, xi: float) -> float:
        """Sample distance to next collision (cm).

        Args:
            energy: Incident energy (MeV)
            xi: Random number [0, 1)
        """
        return self._mat.sample_distance(energy, xi)

    def sample_nuclide(self, energy: float, xi: float) -> tuple:
        """Sample which nuclide in the material is hit.

        Args:
            energy: Incident energy (MeV)
            xi: Random number [0, 1)

        Returns:
            Tuple of (component_index, zaid_string)
        """
        return self._mat.sample_nuclide(energy, xi)

    def __repr__(self) -> str:
        return "NucMaterial()"


def _reaction_name(mt: int) -> str:
    """Return a compact human-readable label for common neutron MT values."""
    names = {
        2: "elastic scattering",
        4: "inelastic scattering",
        16: "(n,2n)",
        17: "(n,3n)",
        18: "fission",
        22: "(n,nα)",
        28: "(n,np)",
        102: "radiative capture (n,γ)",
        103: "(n,p)",
        104: "(n,d)",
        105: "(n,t)",
        106: "(n,³He)",
        107: "(n,α)",
    }
    if 51 <= mt <= 90:
        return f"inelastic level {mt - 50}"
    if mt == 91:
        return "continuum inelastic"
    level_families = (
        (600, 649, "(n,p)"),
        (650, 699, "(n,d)"),
        (700, 749, "(n,t)"),
        (750, 799, "(n,³He)"),
        (800, 849, "(n,α)"),
        (875, 891, "(n,2n)"),
    )
    for first, last, label in level_families:
        if first <= mt <= last:
            if mt == last:
                return f"{label} continuum"
            if mt == first:
                return f"{label} ground state"
            return f"{label} level {mt - first}"
    return names.get(mt, f"reaction MT {mt}")


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Weights whose dot product with samples is trapezoidal integration."""
    dx = np.diff(x)
    weights = np.empty_like(x)
    weights[0] = 0.5 * dx[0]
    weights[-1] = 0.5 * dx[-1]
    if len(x) > 2:
        weights[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    return weights


@dataclass(frozen=True)
class MacroscopicPhotonProductionCurve:
    """Macroscopic photon-production cross section for one photon window.

    ``values`` is in cm⁻¹: expected photons in the window per centimetre of
    neutron path, evaluated at each incident neutron energy.
    """

    neutron_energies: np.ndarray
    photon_window: Tuple[float, float]
    values: np.ndarray
    standard_error: np.ndarray
    production_total: np.ndarray
    accounted_total: np.ndarray
    collision_total: np.ndarray
    samples_per_channel: int
    seed: int

    @property
    def yield_per_collision(self) -> np.ndarray:
        """Expected matching photons per neutron collision.

        Values may exceed one when a collision emits multiple matching photons;
        this is a mean yield, not the probability of at least one photon.
        """
        return np.divide(
            self.values, self.collision_total,
            out=np.full_like(self.values, np.nan),
            where=self.collision_total > 0.0,
        )

    def as_yield_per_collision(self, total_cross_section) -> np.ndarray:
        """Divide by a matching macroscopic total cross section (cm⁻¹)."""
        total = np.asarray(total_cross_section, dtype=float)
        if total.shape != self.values.shape:
            raise ValueError("total_cross_section must match neutron_energies")
        return np.divide(
            self.values, total,
            out=np.full_like(self.values, np.nan), where=total > 0.0,
        )

    def plot(self, *, ax=None, uncertainty: bool = True, **kwargs):
        """Plot response versus incident neutron energy."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        line, = ax.plot(self.neutron_energies, self.values, **kwargs)
        if uncertainty:
            ax.fill_between(
                self.neutron_energies,
                np.maximum(0.0, self.values - self.standard_error),
                self.values + self.standard_error,
                color=line.get_color(), alpha=0.2,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Incident neutron energy (MeV)")
        low, high = self.photon_window
        ax.set_ylabel(
            f"Macroscopic photon-production cross section (cm⁻¹)\n"
            f"Photon energy: [{low:g}, {high:g}] MeV")
        ax.grid(True, which="both", alpha=0.25)
        return ax.figure


@dataclass(frozen=True)
class PhotonSourceSpectrum:
    """Prompt source inside supplied gamma bins, integrated over neutron energy.

    ``rates`` includes all contributions in photons/cm³/s per bin. Optional
    ``discrete_line_energies`` (MeV) and ``discrete_line_rates`` (photons/cm³/s
    per line) resolve fixed-energy lines already included in those bins.
    ``remaining_rates`` subtracts these lines from the complete bin rates;
    it includes continuum and energy-dependent or unresolved lines.
    """

    photon_edges: np.ndarray
    rates: np.ndarray
    standard_error: np.ndarray
    flux_unit: str = "n/cm2/s/MeV"
    channels_complete: bool = True
    coverage_status: str = "not_reported"
    decoded_production_rate_density: Optional[float] = None
    aggregate_production_rate_density: Optional[float] = None
    _evaluator: Any = field(default=None, repr=False, compare=False)
    discrete_line_energies: Optional[np.ndarray] = None
    discrete_line_rates: Optional[np.ndarray] = None
    remaining_rates: Optional[np.ndarray] = field(default=None, init=False)

    def __post_init__(self):
        for name in ("photon_edges", "rates", "standard_error"):
            array = np.array(getattr(self, name), dtype=float, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if (self.discrete_line_energies is None) != (self.discrete_line_rates is None):
            raise ValueError("line energies and rates must be supplied together")
        if self.discrete_line_energies is not None:
            for name in ("discrete_line_energies", "discrete_line_rates"):
                array = np.array(getattr(self, name), dtype=float, copy=True)
                array.setflags(write=False)
                object.__setattr__(self, name, array)
            remaining = _remaining_photon_rates(
                self.rates, self.photon_edges,
                self.discrete_line_energies, self.discrete_line_rates)
            remaining.setflags(write=False)
            object.__setattr__(self, "remaining_rates", remaining)

    def contributors(self, *, photon_window=None, group_by=("isotope", "reaction"),
                     isotope=None, reaction_mt=None,
                     max_records: int = 100_000) -> 'PhotonSourceAttribution':
        """Explain the source by isotope, parent MT, channel, and/or neutron interval.

        ``max_records`` prevents an unrestricted joint query from exhausting
        memory. Filter by isotope and reaction before combining channel and
        neutron-interval axes for a detailed drill-down.
        """
        if self._evaluator is None:
            raise ValueError("attribution requires a source produced by NucMaterial.photon_source")
        return self._evaluator.contributors(
            photon_window=photon_window, group_by=group_by,
            isotope=isotope, reaction_mt=reaction_mt,
            max_records=max_records)

    def clear_attribution_cache(self) -> None:
        """Release the most recently retained focused response."""
        if self._evaluator is not None:
            self._evaluator.clear_cache()

    @property
    def total_rate_density(self) -> float:
        """Source density inside the supplied gamma bins (photons/cm³/s)."""
        return float(np.sum(self.rates))

    @property
    def outside_range_rate_density(self) -> Optional[float]:
        """Decoded production below or above the supplied gamma bins."""
        if self.decoded_production_rate_density is None:
            return None
        return self.decoded_production_rate_density - self.total_rate_density

    @property
    def aggregate_gap_rate_density(self) -> Optional[float]:
        """Published aggregate minus decoded production, when available."""
        if self.aggregate_production_rate_density is None or \
                self.decoded_production_rate_density is None:
            return None
        return (self.aggregate_production_rate_density -
                self.decoded_production_rate_density)

    def integrate_volume(self, volume_cm3: float) -> np.ndarray:
        """Return photons/s per photon bin for a homogeneous volume."""
        if not np.isfinite(volume_cm3) or volume_cm3 < 0.0:
            raise ValueError("volume_cm3 must be finite and non-negative")
        return self.rates * volume_cm3

    def plot(self, *, ax=None, discrete_lines: bool = False, **kwargs):
        """Plot bin-integrated rates, optionally resolving fixed-energy lines.

        In the discrete view, stems show integrated photons/cm³/s per line;
        the stairs show photons/cm³/s per remaining bin. Stem width is visual.
        Energy-dependent lines remain in the binned contribution.
        """
        import matplotlib.pyplot as plt
        if discrete_lines and self.discrete_line_rates is None:
            raise ValueError("discrete-line plotting requires include_lines=True when folding")
        if ax is None:
            _, ax = plt.subplots()
        values = self.remaining_rates if discrete_lines else self.rates
        if discrete_lines:
            kwargs.setdefault("label", "Remaining bins")
        stairs = ax.stairs(values, self.photon_edges, baseline=None, **kwargs)
        if discrete_lines and len(self.discrete_line_rates):
            ax.vlines(self.discrete_line_energies, 0.0, self.discrete_line_rates,
                      colors=stairs.get_edgecolor(),
                      linewidths=stairs.get_linewidth(), label="Fixed-energy lines")
        ax.set_xlabel("Photon energy (MeV)")
        ax.set_ylabel("Prompt photon source (photons/cm³/s "
                      + ("per remaining bin or line)" if discrete_lines else "per bin)"))
        ax.grid(True, alpha=0.25)
        return ax.figure


@dataclass(frozen=True)
class PhotonSourceAttribution:
    """Expected source contributions in one gamma-energy window."""

    photon_window: Tuple[float, float]
    group_by: Tuple[str, ...]
    records: Tuple[Dict[str, Any], ...]
    total: float
    standard_error: float
    channels_complete: bool
    coverage_status: str = "not_reported"
    unit: str = "photons/cm^3/s"

    def to_dicts(self) -> List[Dict[str, Any]]:
        """Return independent plain records for DataFrames or serialization."""
        return [dict(record) for record in self.records]

    def _label(self, record: Dict[str, Any]) -> str:
        parts = []
        if "isotope" in record:
            parts.append(str(record["isotope"]))
        if "reaction" in record:
            mt = int(record["reaction"])
            parts.append(f"MT {mt} {_reaction_name(mt)}")
        if "channel" in record:
            component, channel = record["channel"]
            parts.append(f"channel {channel} (component {component})")
        if "neutron_interval" in record:
            low, high = record["neutron_interval"]
            parts.append(f"E_n {low:g}–{high:g} MeV")
        return " — ".join(parts) or "all channels"

    def _coverage_warning(self) -> Optional[str]:
        if self.coverage_status == "inconsistent":
            return (
                "Decoded photon-production channels do not reproduce the "
                "published aggregate within the configured tolerance.")
        if self.coverage_status == "unverified":
            return (
                "No published aggregate is available to verify decoded "
                "photon-production channel coverage.")
        if not self.channels_complete:
            return "Photon-production channel coverage was not verified."
        return None

    def table(self, top: Optional[int] = 10, *, min_fraction: float = 0.0) -> str:
        """Format the leading source contributors as a text table."""
        if top is not None and (isinstance(top, bool) or top <= 0):
            raise ValueError("top must be a positive integer or None")
        if not np.isfinite(min_fraction) or not 0.0 <= min_fraction <= 1.0:
            raise ValueError("min_fraction must be between 0 and 1")
        records = [record for record in self.records
                   if record["fraction"] >= min_fraction]
        if top is not None:
            records = records[:int(top)]
        labeled_records = [(record, self._label(record)) for record in records]
        source_width = max([len("source"), 48] +
                           [len(label) for _, label in labeled_records])
        lines = [
            f"Photon contributors in {self.photon_window[0]:g}–"
            f"{self.photon_window[1]:g} MeV",
            f"rank  {'source':<{source_width}} contribution       share",
        ]
        for rank, (record, label) in enumerate(labeled_records, 1):
            lines.append(
                f"{rank:>4}  {label:<{source_width}} "
                f"{record['contribution']:>12.5e}  "
                f"{record['fraction']:>9.2%}")
        lines.append(f"Total: {self.total:.5e} {self.unit}")
        warning = self._coverage_warning()
        if warning:
            lines.append(f"Warning: {warning}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.table()

    def _repr_html_(self) -> str:
        """Rich notebook representation without requiring pandas."""
        from html import escape
        rows = "".join(
            "<tr>"
            f"<td>{rank}</td><td>{escape(self._label(record))}</td>"
            f"<td>{record['contribution']:.5e}</td>"
            f"<td>{record['fraction']:.2%}</td></tr>"
            for rank, record in enumerate(self.records[:10], 1))
        warning = self._coverage_warning()
        warning_html = ("" if warning is None else
                        f"<p><strong>Warning:</strong> {escape(warning)}</p>")
        return (
            f"<p><strong>Photon contributors in {self.photon_window[0]:g}–"
            f"{self.photon_window[1]:g} MeV</strong></p>"
            "<table><thead><tr><th>#</th><th>Source</th>"
            "<th>Contribution</th><th>Share</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
            f"<p>Total: {self.total:.5e} {escape(self.unit)}</p>"
            f"{warning_html}")

    def plot(self, *, top: int = 10, ax=None, **kwargs):
        """Plot contributors as percentages of the complete attribution total.

        Limiting ``top`` does not renormalize the displayed contributors.
        Error bars scale contribution sampling errors by the same total.
        """
        if isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
        selected = self.records[:int(top)][::-1]
        scale = 100.0 / self.total if self.total > 0.0 else 0.0
        if ax is None:
            _, ax = plt.subplots()
        ax.barh(
            [self._label(record) for record in selected],
            [100.0 * record["fraction"] for record in selected],
            xerr=[scale * record["standard_error"] for record in selected],
            **kwargs)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100.0))
        ax.set_xlabel("Percentage contribution (%)")
        ax.set_title(
            f"Photon contributors, {self.photon_window[0]:g}–"
            f"{self.photon_window[1]:g} MeV")
        ax.grid(True, axis="x", alpha=0.25)
        return ax.figure


class _PhotonSourceEvaluator:
    """Bounded, deterministic-order reduction of native response blocks."""

    def __init__(self, material, energies, flux, edges, samples, seed,
                 allow_partial, chunk_size, memory_budget_bytes=64 << 20,
                 include_lines=False):
        self.material = material
        self.energies = np.array(energies, dtype=float, copy=True)
        self.flux = np.array(flux, dtype=float, copy=True)
        self.edges = np.array(edges, dtype=float, copy=True)
        for array in (self.energies, self.flux, self.edges):
            array.setflags(write=False)
        self.samples = samples
        self.seed = seed
        self.allow_partial = allow_partial
        self.chunk_size = chunk_size
        self.memory_budget_bytes = memory_budget_bytes
        self.include_lines = include_lines
        self._cache_key = None
        self._cache_blocks = None

    def clear_cache(self):
        self._cache_key = None
        self._cache_blocks = None

    def _blocks(self, edges, *, channels=False, component_filter=-1,
                parent_mt_filter=-1, working_budget=None, lines=False):
        production_channels = sum(len(nuclide.photon_productions())
                                  for nuclide, _ in self.material._components)
        n_channels = production_channels if channels else 1
        n_bins = len(edges) - 1
        bytes_per_node = 16 * n_bins * (1 + n_channels if channels else 1) + 24
        if lines:
            bytes_per_node += 16 * production_channels
        scratch_bytes = 8 * n_bins + (production_channels if lines else 0)
        budget = self.memory_budget_bytes if working_budget is None else working_budget
        available = budget - scratch_bytes
        if bytes_per_node > available:
            raise MemoryError("one photon-response row exceeds memory_budget_bytes")
        block_size = min(self.chunk_size, available // bytes_per_node)
        for start in range(0, len(self.energies), block_size):
            end = min(start + block_size, len(self.energies))
            response = self.material.macroscopic_photon_production_matrix(
                self.energies[start:end], edges,
                samples_per_channel=self.samples, seed=self.seed,
                allow_partial=self.allow_partial,
                include_channels=channels, include_lines=lines,
                _energy_offset=start,
                _component_filter=component_filter,
                _parent_mt_filter=parent_mt_filter)
            yield start, response

    def total(self):
        weights = _trapezoid_weights(self.energies) * self.flux
        rates = np.zeros(len(self.edges) - 1)
        variance = np.zeros_like(rates)
        status = "verified"
        aggregate_available = True
        decoded_rate = 0.0
        aggregate_rate = 0.0
        line_totals = {} if self.include_lines else None
        for start, response in self._blocks(self.edges, lines=self.include_lines):
            end = start + len(response.neutron_energies)
            w = weights[start:end]
            rates += w @ response.values
            if self.include_lines:
                line_energies, line_rates = _fold_fixed_photon_lines(response, w)
                for energy, rate in zip(line_energies, line_rates):
                    line_totals[energy] = line_totals.get(energy, 0.0) + rate
            variance += np.sum((w[:, None] * response.standard_error) ** 2,
                               axis=0)
            if response.coverage_status == "inconsistent":
                status = "inconsistent"
            elif response.coverage_status == "unverified" and status != "inconsistent":
                status = "unverified"
            elif response.coverage_status == "requested_grid_consistent" and status == "verified":
                status = "requested_grid_consistent"
            aggregate_available &= response.aggregate_available is True
            decoded_rate += float(w @ response.accounted_total)
            aggregate_rate += float(w @ response.production_total)
        if not aggregate_available:
            aggregate_rate = None
        lines = None
        if self.include_lines:
            energies = np.array(sorted(line_totals), dtype=float)
            lines = (energies, np.array([line_totals[e] for e in energies]))
        return rates, np.sqrt(variance), status, decoded_rate, aggregate_rate, lines

    def _query_blocks(self, edges, component_filter, parent_mt_filter):
        key = (tuple(edges), component_filter, parent_mt_filter)
        if self._cache_key == key and self._cache_blocks is not None:
            yield from self._cache_blocks
            return
        self.clear_cache()
        retained = []
        retained_bytes = 0
        half_budget = self.memory_budget_bytes // 2
        n_channels = sum(len(nuclide.photon_productions())
                         for nuclide, _ in self.material._components)
        n_bins = len(edges) - 1
        minimum_row = 16 * n_bins * (1 + n_channels) + 24 + 8 * n_bins
        cache_limit = (self.memory_budget_bytes // 3
                       if minimum_row <= half_budget else 0)
        can_cache = True
        for start, response in self._blocks(
                edges, channels=True, component_filter=component_filter,
                parent_mt_filter=parent_mt_filter,
                working_budget=half_budget if cache_limit else None):
            if can_cache:
                size = (response.values.nbytes + response.standard_error.nbytes +
                        response.channel_values.nbytes +
                        response.channel_standard_error.nbytes)
                if retained_bytes + size <= cache_limit:
                    retained.append((start, response))
                    retained_bytes += size
                else:
                    retained.clear()
                    can_cache = False
            yield start, response
        if can_cache:
            self._cache_key = key
            self._cache_blocks = retained

    def contributors(self, *, photon_window, group_by, isotope, reaction_mt,
                     max_records=100_000):
        if isinstance(group_by, str):
            group_by = (group_by,)
        group_by = tuple(group_by)
        allowed = {"isotope", "reaction", "neutron_interval", "channel"}
        if not group_by or len(group_by) != len(set(group_by)) or not set(group_by) <= allowed:
            raise ValueError("group_by must contain unique isotope, reaction, neutron_interval, or channel axes")
        if (isinstance(max_records, bool) or
                not isinstance(max_records, (int, np.integer)) or
                max_records < 1):
            raise ValueError("max_records must be a positive integer")
        if photon_window is None:
            low, high = float(self.edges[0]), float(self.edges[-1])
        else:
            try:
                low, high = (float(x) for x in photon_window)
            except (TypeError, ValueError) as exc:
                raise ValueError("photon_window must be a (low, high) pair") from exc
        if not (np.isfinite(low) and np.isfinite(high) and
                self.edges[0] <= low < high <= self.edges[-1]):
            raise ValueError("photon_window must lie inside source photon edges")
        # Keep a bin above the requested window so its upper edge remains
        # exclusive unless it is the source's final inclusive edge.
        query_edges = [low, high] if high == self.edges[-1] else [low, high, self.edges[-1]]
        matching_components = [i for i, (nuclide, _) in enumerate(self.material._components)
                               if isotope in {f"{nuclide.Z}-{nuclide.A}", nuclide.zaid}]
        component_filter = (matching_components[0]
                            if isotope is not None and len(matching_components) == 1
                            else -1)
        parent_mt_filter = -1 if reaction_mt is None else int(reaction_mt)
        weights = _trapezoid_weights(self.energies) * self.flux
        grouped = {}
        total = 0.0
        total_variance = 0.0
        previous = None
        previous_error = None
        status = "verified"
        for start, response in self._query_blocks(
                query_edges, component_filter, parent_mt_filter):
            if response.coverage_status == "inconsistent":
                status = "inconsistent"
            elif response.coverage_status == "unverified" and status != "inconsistent":
                status = "unverified"
            elif response.coverage_status == "requested_grid_consistent" and status == "verified":
                status = "requested_grid_consistent"
            values = response.channel_values[:, :, 0]
            errors = response.channel_standard_error[:, :, 0]
            metadata = response.channels
            for j in range(values.shape[1]):
                k = start + j
                for c, item in enumerate(metadata):
                    component = self.material._components[item["component_index"]][0]
                    isotope_key = f"{component.Z}-{component.A}"
                    if isotope is not None and isotope not in {isotope_key, item["zaid"]}:
                        continue
                    if reaction_mt is not None and int(reaction_mt) != item["parent_mt"]:
                        continue
                    identity = {
                        "isotope": isotope_key,
                        "reaction": int(item["parent_mt"]),
                        "channel": (int(item["component_index"]), int(item["channel_index"])),
                    }
                    if "neutron_interval" in group_by:
                        total_variance += (weights[k] * errors[c, j]) ** 2
                        if k == 0:
                            continue
                        interval = (float(self.energies[k - 1]), float(self.energies[k]))
                        identity["neutron_interval"] = interval
                        width = self.energies[k] - self.energies[k - 1]
                        value = 0.5 * width * (
                            self.flux[k - 1] * previous[c] + self.flux[k] * values[c, j])
                        # Errors of adjacent intervals share endpoint samples.
                        variance = (0.5 * width) ** 2 * (
                            (self.flux[k - 1] * previous_error[c]) ** 2 +
                            (self.flux[k] * errors[c, j]) ** 2)
                    else:
                        value = weights[k] * values[c, j]
                        variance = (weights[k] * errors[c, j]) ** 2
                        total_variance += variance
                    if value == 0.0 and variance == 0.0:
                        continue
                    key = tuple(identity[axis] for axis in group_by)
                    entry = grouped.get(key)
                    if entry is None:
                        if len(grouped) >= max_records:
                            raise MemoryError(
                                f"attribution exceeds max_records={max_records}; "
                                "filter by isotope/reaction_mt or use fewer group_by axes")
                        entry = grouped[key] = [0.0, 0.0, identity]
                    entry[0] += value
                    entry[1] += variance
                    total += value
                previous = values[:, j].copy()
                previous_error = errors[:, j].copy()
        records = []
        for key, (value, variance, identity) in grouped.items():
            record = {axis: identity[axis] for axis in group_by}
            record.update(contribution=float(value),
                          standard_error=float(np.sqrt(variance)),
                          fraction=float(value / total) if total > 0 else 0.0)
            records.append(record)
        records.sort(key=lambda item: item["contribution"], reverse=True)
        return PhotonSourceAttribution(
            photon_window=(low, high), group_by=group_by,
            records=tuple(records), total=float(total),
            standard_error=float(np.sqrt(total_variance)),
            channels_complete=status in {"verified", "requested_grid_consistent"},
            coverage_status=status)


def _fold_fixed_photon_lines(response, weights):
    """Reduce exact fixed-energy channel responses using neutron-fold weights."""
    if (response.discrete_line_fixed is None or
            response.discrete_line_energies is None or
            response.discrete_line_values is None):
        raise ValueError("include_lines=True requires retained line metadata; "
                         "rebuild the matrix with include_lines=True")
    fixed = np.asarray(response.discrete_line_fixed, dtype=bool)
    energies = np.asarray(response.discrete_line_energies)
    values = np.asarray(response.discrete_line_values)
    if (fixed.ndim != 1 or energies.shape != values.shape or values.ndim != 2 or
            values.shape != (len(fixed), len(weights))):
        raise ValueError("invalid discrete-line metadata shapes")
    channels, rows = np.nonzero(fixed[:, None] & (values > 0.0))
    energies, inverse = np.unique(energies[channels, rows], return_inverse=True)
    rates = np.bincount(inverse, weights=values[channels, rows] * weights[rows],
                        minlength=len(energies))
    active = rates > 0.0
    return energies[active], rates[active]


def _remaining_photon_rates(rates, edges, energies, line_rates):
    """Subtract fixed lines from their original bins, checking conservation."""
    if (energies.ndim != 1 or line_rates.shape != energies.shape or
            not np.all(np.isfinite(energies)) or
            not np.all(np.isfinite(line_rates)) or np.any(line_rates < 0.0)):
        raise ValueError("line energies and rates must be finite 1-D arrays with non-negative rates")
    if np.any(energies < edges[0]) or np.any(energies > edges[-1]):
        raise ValueError("discrete lines must lie inside photon_edges")
    bins = np.minimum(np.searchsorted(edges, energies, side="right") - 1,
                      len(rates) - 1)
    deposited = np.bincount(bins, weights=line_rates, minlength=len(rates))
    remaining = rates - deposited
    tolerance = 1e-12 * np.maximum(np.abs(rates), deposited)
    if np.any(remaining < -tolerance):
        raise ValueError("fixed-line rates exceed the total rates in their photon bins")
    return np.maximum(remaining, 0.0)


@dataclass(frozen=True)
class MacroscopicPhotonProductionMatrix:
    """Macroscopic photon-production cross sections in cm⁻¹.

    Rows are incident neutron-energy points; columns are emitted photon-energy
    bins. Each value is integrated over its photon bin. Folding with a local
    differential neutron flux gives photon source rate densities.
    """

    neutron_energies: np.ndarray
    photon_edges: np.ndarray
    values: np.ndarray
    standard_error: np.ndarray
    production_total: np.ndarray
    accounted_total: np.ndarray
    collision_total: np.ndarray
    samples_per_channel: int
    seed: int
    channels: Tuple[Dict[str, Any], ...] = ()
    channel_values: Optional[np.ndarray] = None
    channel_standard_error: Optional[np.ndarray] = None
    aggregate_available: Optional[bool] = None
    native_grid_consistent: Optional[bool] = None
    # Shape (production channels, neutron energies). Values are line-integrated
    # cm^-1; zero denotes an inactive, out-of-range, or non-single-line channel.
    discrete_line_energies: Optional[np.ndarray] = None
    discrete_line_values: Optional[np.ndarray] = None
    # One boolean per production channel, classified from its emission law.
    discrete_line_fixed: Optional[np.ndarray] = None

    @property
    def coverage_status(self) -> str:
        """Coverage of decoded channels against the published aggregate.

        ``unverified`` means no published aggregate was available. A failed
        native-grid comparison is ``inconsistent``. Manually constructed
        responses without audit metadata use the requested grid as a fallback.
        """
        if self.native_grid_consistent is False:
            return "inconsistent"
        if self.aggregate_available is False:
            return "unverified"
        if self.native_grid_consistent is not None:
            return "verified"
        return "requested_grid_consistent" if np.allclose(
            self.accounted_total, self.production_total,
            rtol=5e-4, atol=1e-14,
        ) else "inconsistent"

    @property
    def channels_complete(self) -> bool:
        """Whether an available aggregate agrees with decoded channels."""
        return self.coverage_status in {"verified", "requested_grid_consistent"}

    @property
    def maximum_requested_grid_relative_difference(self) -> float:
        """Largest relative aggregate/channel difference on the requested grid."""
        if self.aggregate_available is False:
            return float("nan")
        difference = np.abs(self.accounted_total - self.production_total)
        scale = np.maximum(
            np.abs(self.accounted_total), np.abs(self.production_total)
        )
        relative = np.divide(
            difference, scale, out=np.zeros_like(difference), where=scale > 0.0,
        )
        return float(np.max(relative))

    @property
    def photon_range_fraction(self) -> np.ndarray:
        """Fraction of accounted production falling inside the photon bins."""
        inside = self.values.sum(axis=1)
        return np.divide(
            inside, self.accounted_total,
            out=np.full_like(inside, np.nan), where=self.accounted_total > 0.0,
        )

    @property
    def yield_per_collision(self) -> np.ndarray:
        """Expected photons per collision for every photon bin."""
        return np.divide(
            self.values, self.collision_total[:, None],
            out=np.full_like(self.values, np.nan),
            where=self.collision_total[:, None] > 0.0,
        )

    def bin_curve(self, index: int) -> MacroscopicPhotonProductionCurve:
        """Return the response curve for one existing photon bin."""
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError("bin index must be an integer")
        index = int(index)
        if index < 0 or index >= self.values.shape[1]:
            raise IndexError("photon bin index out of range")
        return MacroscopicPhotonProductionCurve(
            neutron_energies=self.neutron_energies,
            photon_window=(float(self.photon_edges[index]),
                           float(self.photon_edges[index + 1])),
            values=self.values[:, index],
            standard_error=self.standard_error[:, index],
            production_total=self.production_total,
            accounted_total=self.accounted_total,
            collision_total=self.collision_total,
            samples_per_channel=self.samples_per_channel,
            seed=self.seed,
        )

    def window_curve(self) -> MacroscopicPhotonProductionCurve:
        """Return a curve when this response contains exactly one photon bin."""
        if self.values.shape[1] != 1:
            raise ValueError("window_curve requires exactly one photon bin")
        return self.bin_curve(0)

    def fold(self, differential_flux, *, flux_unit: str = "n/cm2/s/MeV",
             include_lines: bool = False) -> PhotonSourceSpectrum:
        """Fold the pointwise response with a local differential neutron flux.

        The flux must be evaluated at ``neutron_energies`` and use
        neutrons/cm²/s/MeV. Trapezoidal integration returns photons/cm³/s in
        each photon-energy bin. ``include_lines=True`` also retains fixed-energy
        line rates and the remaining binned contribution, without double counting.
        Requires line metadata retained when constructing the matrix.
        """
        flux = np.asarray(differential_flux, dtype=float)
        if flux.shape != self.neutron_energies.shape:
            raise ValueError("differential_flux must match neutron_energies")
        if flux_unit != "n/cm2/s/MeV":
            raise ValueError("flux_unit must be 'n/cm2/s/MeV'")
        if (not np.all(np.isfinite(flux))) or np.any(flux < 0.0):
            raise ValueError("differential_flux must be finite and non-negative")
        energy = self.neutron_energies
        if len(energy) < 2 or not np.all(np.diff(energy) > 0.0):
            raise ValueError("fold requires at least two strictly increasing neutron energies")
        integrand = self.values * flux[:, None]
        rates = np.sum(
            0.5 * (integrand[:-1] + integrand[1:]) * np.diff(energy)[:, None],
            axis=0,
        )

        # Each neutron-energy row uses an independent event-addressed stream.
        # Propagate the diagonal Monte Carlo variance through trapezoidal weights.
        weights = np.empty_like(energy)
        weights[0] = 0.5 * (energy[1] - energy[0])
        weights[-1] = 0.5 * (energy[-1] - energy[-2])
        if len(energy) > 2:
            weights[1:-1] = 0.5 * (energy[2:] - energy[:-2])
        error = np.sqrt(np.sum(
            (self.standard_error * (weights * flux)[:, None]) ** 2,
            axis=0,
        ))
        folded_weights = weights * flux
        lines = _fold_fixed_photon_lines(self, folded_weights) if include_lines else None
        return PhotonSourceSpectrum(
            photon_edges=self.photon_edges.copy(), rates=rates,
            standard_error=error, flux_unit=flux_unit,
            channels_complete=self.channels_complete,
            coverage_status=self.coverage_status,
            decoded_production_rate_density=float(folded_weights @ self.accounted_total),
            aggregate_production_rate_density=(
                None if self.aggregate_available is not True
                else float(folded_weights @ self.production_total)),
            discrete_line_energies=None if lines is None else lines[0],
            discrete_line_rates=None if lines is None else lines[1],
        )

    def plot(self, *, ax=None, log_norm: bool = True,
             discrete_lines: bool = True, line_width: float = 1.5, **kwargs):
        """Plot neutron energy versus emitted photon energy.

        Retained single-line channels are overlaid at their actual photon
        energies with fixed width in points, even within a continuum. Their
        colours show line-integrated production; the heatmap shows production
        per photon bin, using the same colour scale. Coincident line energies
        are summed. Overlay thickness is visual, not a physical energy width.
        Set ``discrete_lines=False`` for the heatmap alone. Without retained
        line data (``include_lines=False``), only the heatmap is drawn.
        """
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.colors import LogNorm
        if ax is None:
            _, ax = plt.subplots()
        centers = 0.5 * (self.photon_edges[:-1] + self.photon_edges[1:])
        rows = np.empty(0, dtype=int)
        line_energies = line_values = np.empty(0)
        if (discrete_lines and self.discrete_line_energies is not None
                and self.discrete_line_values is not None):
            channels, rows = np.nonzero(self.discrete_line_values > 0.0)
            if rows.size:
                # Sum contributions at identical physical photon energies,
                # without merging distinct transitions in the same photon bin.
                coordinates = np.column_stack((
                    rows, self.discrete_line_energies[channels, rows]))
                coordinates, inverse = np.unique(
                    coordinates, axis=0, return_inverse=True)
                line_values = np.bincount(
                    inverse, weights=self.discrete_line_values[channels, rows])
                rows = coordinates[:, 0].astype(int)
                line_energies = coordinates[:, 1]
        positive = self.values[self.values > 0.0]
        if line_values.size:
            positive = np.concatenate((positive, line_values))
        norm = LogNorm(vmin=positive.min(), vmax=positive.max()) \
            if log_norm and positive.size else None
        mesh = ax.pcolormesh(
            self.neutron_energies, centers, self.values.T,
            shading="nearest", norm=norm, **kwargs,
        )
        if rows.size:
            # Match the heatmap's neutron cells, without bridging inactive rows.
            boundaries = mesh.get_coordinates()[0, :, 0]
            segments = np.empty((rows.size, 2, 2))
            segments[:, 0, 0] = boundaries[rows]
            segments[:, 1, 0] = boundaries[rows + 1]
            segments[:, :, 1] = line_energies[:, None]
            lines = LineCollection(
                segments, cmap=mesh.cmap, norm=mesh.norm,
                linewidths=line_width, capstyle="butt",
                zorder=mesh.get_zorder() + 1,
            )
            lines.set_array(line_values)
            ax.add_collection(lines, autolim=False)
        ax.set_xscale("log")
        if np.all(centers > 0.0):
            ax.set_yscale("log")
        ax.set_xlabel("Incident neutron energy (MeV)")
        ax.set_ylabel("Emitted photon energy (MeV)")
        label = ("Macroscopic photon-production cross section\n"
                 + ("(cm⁻¹ per bin or discrete line)" if rows.size
                    else "(cm⁻¹ per bin)"))
        ax.figure.colorbar(mesh, ax=ax, label=label)
        return ax.figure


class Multigroup:
    """Multigroup cross sections and scattering matrix.

    Collapses continuous-energy cross sections into group-averaged constants
    using a weighting spectrum (default: Maxwellian + 1/E + fission).

    Args:
        bounds: Group boundaries in descending order (MeV).
                E.g. [20.0, 1.0, 0.1, 1e-5] for 3 groups.

    Example:
        mg = Multigroup([20.0, 1.0, 0.1, 1e-5])
        mg.collapse(u235)
        data = mg.get_data()
        print(data['sigma_t'])    # total XS per group
        print(data['chi'])        # fission spectrum
    """

    def __init__(self, bounds: List[float]):
        if _alea is None:
            raise RuntimeError("Native extension not available")
        self._mg = _alea.Multigroup(bounds)

    @property
    def n_groups(self) -> int:
        """Number of energy groups."""
        return self._mg.n_groups

    def set_spectrum(self, fn) -> None:
        """Set a custom weighting spectrum for group collapse.

        The default spectrum is Maxwellian + 1/E + Watt fission. Use this
        to override it with any callable.

        Args:
            fn: A callable ``fn(energy_MeV) -> float`` returning the spectrum
                value at the given energy, or ``None`` to reset to the default.

        Example:
            # Flat (constant) weighting
            mg.set_spectrum(lambda e: 1.0)

            # 1/E everywhere
            mg.set_spectrum(lambda e: 1.0 / e)

            # Reset to default
            mg.set_spectrum(None)
        """
        self._mg.set_spectrum(fn)

    def collapse(self, nuclide: Nuclide) -> None:
        """Collapse continuous-energy cross sections into multigroup constants.

        Args:
            nuclide: Nuclide with pointwise cross sections
        """
        self._mg.collapse(nuclide._nuc)

    def scatter(self, g_from: int, g_to: int) -> float:
        """Forward scattering matrix element sigma_s(g_from -> g_to)."""
        return self._mg.scatter(g_from, g_to)

    def scatter_adjoint(self, g_from: int, g_to: int) -> float:
        """Adjoint scattering matrix element (transpose of forward)."""
        return self._mg.scatter_adjoint(g_from, g_to)

    def sample_scatter(self, g_from: int, xi: float, *, adjoint: bool = False) -> int:
        """Sample outgoing group from scattering.

        Args:
            g_from: Incoming group index
            xi: Random number [0, 1)
            adjoint: If True, use adjoint (transposed) matrix

        Returns:
            Outgoing group index
        """
        return self._mg.sample_scatter(g_from, xi, adjoint)

    def get_data(self) -> Dict[str, Any]:
        """Get all multigroup constants as a dictionary.

        Returns:
            Dict with keys: n_groups, bounds, sigma_t, sigma_a, sigma_s,
            sigma_f, nu_sigma_f, chi, scatter_matrix.
        """
        return self._mg.get_data()

    def __repr__(self) -> str:
        return f"Multigroup(n_groups={self.n_groups})"


def parse_zaid(zaid: str) -> Dict[str, Any]:
    """Parse a ZAID string into its components.

    Args:
        zaid: ZAID string, e.g. "92235.80c"

    Returns:
        Dict with Z (atomic number), A (mass number),
        metastable (0=ground), type (table type string).

    Example:
        >>> parse_zaid("92235.80c")
        {'Z': 92, 'A': 235, 'metastable': 0, 'type': 'continuous_neutron'}
    """
    if _alea is None:
        raise RuntimeError("Native extension not available")
    return _alea.parse_zaid(zaid)


def reaction_classify(mt: int) -> str:
    """Classify a reaction MT number.

    Args:
        mt: ENDF reaction MT number

    Returns:
        One of 'absorption', 'scatter', or 'multiply'.

    Example:
        >>> reaction_classify(18)   # fission
        'multiply'
        >>> reaction_classify(102)  # (n,gamma)
        'absorption'
    """
    if _alea is None:
        raise RuntimeError("Native extension not available")
    return _alea.reaction_classify(mt)


def _normalize_library_suffix(library: str, *, argument: str) -> str:
    """Return a library suffix in canonical ``.NNx`` form."""
    if not isinstance(library, str):
        raise TypeError(f"{argument} must be a string")
    suffix = library.strip()
    if not suffix:
        raise ValueError(f"{argument} must not be empty")
    return suffix if suffix.startswith(".") else f".{suffix}"


def material_number_densities(
    material,
    xsdir,
    *,
    density: Optional[float] = None,
    density_unit: Optional[str] = None,
    default_library: Optional[str] = None,
    library: Optional[str] = None,
) -> List[Tuple['Nuclide', float]]:
    """Resolve a geometry ``Material`` into per-nuclide number densities.

    Converts the material's composition (atom or weight fractions) plus a mass
    or atom density into ``(Nuclide, number_density)`` pairs, where the number
    density is in atoms/barn-cm — exactly what :class:`NucMaterial` and
    macroscopic cross-section sums expect.

    Args:
        material: A geometry ``Material`` (exposes ``nuclides``, ``elements``,
            ``weight_fractions``, ``density``; element entries are expanded to
            nuclides in place if present).
        xsdir: An :class:`XsDir`, or a path string to load one.
        density: Density magnitude. Defaults to the material's stored standard
            density. The unit is taken from ``density_unit`` (or inferred from
            the stored value's sign: positive = g/cm³, negative = atoms/b-cm).
        density_unit: ``"g/cm3"`` (mass) or ``"atoms/b-cm"`` (atom). Defaults to
            ``"g/cm3"`` when ``density`` is passed explicitly.
        default_library: Library suffix (e.g. ``".32c"``) for composition
            entries that carry none. Required only if some entry lacks one.
        library: Explicit library suffix override (e.g. ``".32c"``) for every
            resolved nuclide. This is useful when an imported model names a
            different evaluation from the supplied xsdir.

    Returns:
        List of ``(Nuclide, number_density_atoms_per_barn_cm)``.
    """
    if isinstance(xsdir, str):
        xsdir = XsDir(xsdir)
    normalized_default = None if default_library is None else \
        _normalize_library_suffix(default_library, argument="default_library")
    normalized_override = None if library is None else \
        _normalize_library_suffix(library, argument="library")

    # Resolve density magnitude + unit.
    if density is None:
        stored = material.density
        if stored is None:
            raise ValueError(
                "material has no density; pass density=... "
                "(with density_unit='g/cm3' or 'atoms/b-cm')"
            )
        if density_unit is None:
            density_unit = material.density_unit
        density = stored
    else:
        if density_unit is None:
            density_unit = "g/cm3"
        density = abs(density)
    if density_unit not in ("g/cm3", "atoms/b-cm"):
        raise ValueError(
            f"density_unit must be 'g/cm3' or 'atoms/b-cm', got {density_unit!r}"
        )

    # Elements must be explicit nuclides for cross-section lookup.
    entries = list(material.nuclides)
    elements = list(getattr(material, "elements", ()))
    if elements:
        # Expansion is a resolution operation and must not mutate the geometry
        # model. Use an isolated native material to reuse libalea's authoritative
        # natural-abundance table.
        from .model import Model
        temporary_model = Model()
        expanded = temporary_model.add_material(1)
        expanded.weight_fractions = material.weight_fractions
        for entry in entries:
            expanded.add_nuclide(
                entry["zaid"], entry["fraction"], entry.get("library"))
        for entry in elements:
            expanded.add_element(
                entry["Z"], entry["fraction"], entry.get("library"))
        expanded.expand_elements()
        entries = expanded.nuclides
    if not entries:
        raise ValueError("material has no nuclides to resolve")

    nuclides: List['Nuclide'] = []
    fractions: List[float] = []
    masses: List[float] = []  # amu
    for entry in entries:
        stored_library = entry.get("library")
        lib = normalized_override
        if lib is None and stored_library:
            lib = _normalize_library_suffix(
                stored_library, argument="material library suffix")
        if lib is None:
            lib = normalized_default
        if not lib:
            raise ValueError(
                f"nuclide {entry['zaid']} has no library suffix; "
                "pass default_library=... (e.g. '.32c')"
            )
        table = f"{entry['zaid']}{lib}"
        try:
            nuc = Nuclide(xsdir, table)
        except ValueError as exc:
            hint = ""
            if normalized_override is None and stored_library \
                    and normalized_default is not None:
                fallback = f"{entry['zaid']}{normalized_default}"
                hint = (
                    f"; the material requests {lib!r}, so default_library "
                    f"does not replace it. Pass library={normalized_default!r} "
                    f"to explicitly select {fallback!r}")
            raise ValueError(
                f"cannot resolve nuclide {entry['zaid']} with table "
                f"{table!r} in the supplied xsdir{hint}") from exc
        nuclides.append(nuc)
        fractions.append(abs(entry["fraction"]))
        masses.append(nuc.awr * NEUTRON_MASS_AMU)

    total = sum(fractions)
    if total <= 0:
        raise ValueError("material fractions sum to zero")
    fractions = [f / total for f in fractions]  # normalized, same kind as given

    is_mass = density_unit == "g/cm3"
    if material.weight_fractions:
        if is_mass:
            # N_i = rho * w_i * N_A / M_i, then cm^-3 -> barn^-1 cm^-1 (x1e-24)
            densities = [
                density * w * AVOGADRO / M * 1e-24
                for w, M in zip(fractions, masses)
            ]
        else:
            # weight -> atom fractions, then split the total atom density
            atom_unnorm = [w / M for w, M in zip(fractions, masses)]
            s = sum(atom_unnorm)
            densities = [(a / s) * density for a in atom_unnorm]
    else:
        if is_mass:
            m_avg = sum(a * M for a, M in zip(fractions, masses))
            n_total = density * AVOGADRO / m_avg * 1e-24
            densities = [a * n_total for a in fractions]
        else:
            densities = [a * density for a in fractions]

    return list(zip(nuclides, densities))


# Imported at module end so public runtime annotations resolve without a
# construction-time cycle through the experimental package.
from .experimental.responses import NuclearAnalysis as NuclearAnalysis
