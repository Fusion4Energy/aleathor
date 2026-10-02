# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""
Model, Cell, Material, and Universe classes for geometry definition.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Set, Union, TYPE_CHECKING, overload, Mapping, Sequence
from pathlib import Path
import math
import weakref


if TYPE_CHECKING:
    from .geometry import Region
    from .nucdata import NucMaterial
    from .surfaces import Surface

# Import the C extension
try:
    import pyalea._alea as _alea
except ImportError:
    _alea = None

# Import collection classes
from .collections import (
    CellCollection, Cell, CellSimplificationResult, ModelSimplificationResult,
    TraceResult, TraceSegment, VoidResult,
    _coerce_universe_id,
)


_ELEMENT_SYMBOLS = (
    None,
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)


def _element_symbol(z: int) -> str:
    if 0 < z < len(_ELEMENT_SYMBOLS):
        return _ELEMENT_SYMBOLS[z] or f"Z{z}"
    return f"Z{z}"


class Material:
    """Material definition backed by the C system.

    Provides methods to define nuclide/element composition and query
    material properties. All mutations are pushed to C immediately.

    Example:
        mat = model.add_material(1, name="Steel")
        mat.add_element(26, 0.70)   # Fe 70%
        mat.add_element(24, 0.18)   # Cr 18%
        mat.add_element(28, 0.12)   # Ni 12%
        mat.density = 7.8
        mat.weight_fractions = True
    """

    def __init__(self, model: 'Model', mat_index: int, material_id: int,
                 name: Optional[str] = None):
        self._model = model
        self._index = mat_index
        self._id = material_id
        if name is not None:
            self.name = name

    @property
    def id(self) -> int:
        """Material MCNP ID."""
        return self._id

    @property
    def name(self) -> Optional[str]:
        """Material name."""
        return self._model._sys.material_get_name(self._index)

    @name.setter
    def name(self, value: Optional[str]) -> None:
        if value is not None and not isinstance(value, str):
            raise TypeError("material name must be a string or None")
        self._model._sys.material_set_name(self._index, value)

    @property
    def density(self) -> Optional[float]:
        """Nonnegative standard density magnitude, or ``None`` if unset."""
        value = self._model._sys.material_get_density(self._index)
        return None if value is None else abs(value)

    @density.setter
    def density(self, value: float) -> None:
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError("density must be numeric") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("density must be finite and non-negative")
        signed = -value if self.density_unit == "atoms/b-cm" else value
        self._model._sys.material_set_density(self._index, signed)

    @property
    def density_unit(self) -> str:
        """Unit of the standard density magnitude."""
        stored = self._model._material_density_units.get(self._id)
        if stored is not None:
            return stored
        value = self._model._sys.material_get_density(self._index)
        return "atoms/b-cm" if value is not None and value < 0.0 else "g/cm3"

    @density_unit.setter
    def density_unit(self, value: str) -> None:
        if value not in ("g/cm3", "atoms/b-cm"):
            raise ValueError(
                f"density_unit must be 'g/cm3' or 'atoms/b-cm', got {value!r}"
            )
        self._model._material_density_units[self._id] = value
        density = self.density
        if density is not None:
            signed = density if value == "g/cm3" else -density
            self._model._sys.material_set_density(self._index, signed)

    @property
    def weight_fractions(self) -> bool:
        """True if fractions are weight fractions, False for atom fractions."""
        return self._model._sys.material_is_weight_fraction(self._index)

    @weight_fractions.setter
    def weight_fractions(self, value: bool) -> None:
        self._model._sys.material_set_weight_fraction(self._index, value)

    def add_nuclide(self, zaid: int, fraction: float,
                    library: Optional[str] = None) -> 'Material':
        """Add a nuclide to this material.

        Args:
            zaid: ZAID (ZZAAA format, e.g. 92235 for U-235)
            fraction: Atom or weight fraction (positive)
            library: Cross-section library suffix (e.g. ".80c"), or None

        Returns:
            self (for chaining)
        """
        self._model._sys.material_add_nuclide(self._index, zaid, library, fraction)
        return self

    def add_element(self, Z: int, fraction: float,
                    library: Optional[str] = None) -> 'Material':
        """Add an element with natural isotopic composition.

        Args:
            Z: Atomic number (1-118)
            fraction: Atom or weight fraction (positive)
            library: Library suffix for generated nuclides, or None

        Returns:
            self (for chaining)
        """
        self._model._sys.material_add_element(self._index, Z, library, fraction)
        return self

    def expand_elements(self) -> 'Material':
        """Expand element entries to explicit nuclides (natural abundances).

        Returns:
            self (for chaining)
        """
        self._model._sys.material_expand_elements(self._index)
        return self

    @property
    def nuclides(self) -> List[Dict[str, Any]]:
        """List of nuclides: [{zaid, library, fraction}, ...]."""
        return self._model._sys.material_get_nuclides(self._index)

    @property
    def elements(self) -> List[Dict[str, Any]]:
        """List of elements: [{Z, library, fraction}, ...]."""
        return self._model._sys.material_get_elements(self._index)

    @staticmethod
    def _format_composition_entry(kind: str, item: Dict[str, Any]) -> str:
        if kind == "nuclide":
            zaid = int(item["zaid"])
            z = zaid // 1000
            a = zaid % 1000
            label = f"{_element_symbol(z)}{a}"
        else:
            label = f"{_element_symbol(int(item['Z']))}0"

        return f"{label}={item['fraction']:g}"

    def _format_composition(self, limit: int = 6) -> str:
        entries = [
            self._format_composition_entry("nuclide", item)
            for item in self.nuclides
        ]
        entries.extend(
            self._format_composition_entry("element", item)
            for item in self.elements
        )

        if len(entries) > limit:
            shown = entries[:limit]
            shown.append(f"... +{len(entries) - limit} more")
            entries = shown

        return "[" + ", ".join(entries) + "]"

    def plot_xs(self, xsdir, reactions=None, *, density=None,
                density_unit=None, default_library=None, ax=None,
                energy_range=None, loglog: bool = True,
                save: Optional[str] = None, title: Optional[str] = None,
                **kwargs):
        """Plot this material's macroscopic cross sections (cm⁻¹) vs energy (MeV).

        The composition and density are converted to per-nuclide number
        densities (atoms/barn-cm) and summed as Σᵢ Nᵢ·σᵢ(E).

        Args:
            xsdir: An ``XsDir`` (or path string) providing the ACE data.
            reactions: Reaction name(s) or ENDF MT number(s) — same vocabulary
                as :meth:`Nuclide.plot_xs`. Defaults to total/elastic/absorption
                (plus fission when any constituent nuclide is fissile).
            density: Density magnitude; defaults to the material's stored
                density. Unit comes from ``density_unit`` (or, for the stored
                value, its sign: positive = g/cm³, negative = atoms/b-cm).
            density_unit: ``"g/cm3"`` or ``"atoms/b-cm"``.
            default_library: Library suffix (e.g. ``".32c"``) for composition
                entries that carry none.
            ax: Existing matplotlib Axes to draw on (new figure if omitted).
            energy_range: Optional ``(emin, emax)`` in MeV to restrict the grid.
            loglog: Use log-log axes (default True).
            save: Save the figure to this path instead of showing it.
            title: Plot title (defaults to the material's name/id).
            **kwargs: Forwarded to ``Axes.plot`` for each reaction line.

        Returns:
            The matplotlib ``Figure``.

        Example:
            water = model.add_material(1, name="Water")
            water.add_element(1, 2); water.add_element(8, 1); water.density = 1.0
            water.plot_xs("/path/to/xsdir", default_library=".32c")
        """
        from .plotting import plot_material_xs
        return plot_material_xs(
            self, xsdir, reactions, density=density, density_unit=density_unit,
            default_library=default_library, ax=ax, energy_range=energy_range,
            loglog=loglog, save=save, title=title, **kwargs)

    def nuclear(self, xsdir, *, density=None, density_unit=None,
                default_library=None, library=None, kT=None) -> 'NucMaterial':
        """Resolve this model material for nuclear-data calculations.

        The material's elements or nuclides, fraction convention, density, and
        library suffixes are converted into explicit ``Nuclide`` components
        with number densities in atoms/barn-cm.

        Args:
            xsdir: An ``XsDir`` or path to an ACE cross-section directory.
            density: Optional density override. Defaults to this material's
                stored density.
            density_unit: ``"g/cm3"`` or ``"atoms/b-cm"``. When omitted, a
                supplied density is interpreted as g/cm³; a stored density uses
                its sign convention.
            default_library: Library suffix such as ``".32c"`` for entries
                without an explicit suffix.
            library: Explicit library suffix override for every composition
                entry. Use this to resolve an imported model against a
                different evaluation, for example ``library=".32c"``.
            kT: Optional material temperature in MeV. Each nuclide is resolved
                to evaluated tables bracketing this temperature and added as a
                correlated temperature mixture. Extrapolation is rejected.

        Returns:
            A standalone ``NucMaterial`` ready for cross-section, collision,
            and neutron-induced photon calculations.

        Example:
            steel = model.add_material(1, name="Steel", density=7.8)
            steel.add_element(26, 0.70)
            steel.add_element(24, 0.18)
            steel.add_element(28, 0.12)
            nuclear_steel = steel.nuclear(xsdir, default_library=".32c")
        """
        from .nucdata import XsDir, Nuclide, NucMaterial, material_number_densities

        if kT is not None and isinstance(xsdir, str):
            xsdir = XsDir(xsdir)

        resolved = NucMaterial()
        selections = []
        resolution_options = {
            "density": density,
            "density_unit": density_unit,
            "default_library": default_library,
        }
        if library is not None:
            resolution_options["library"] = library
        components = material_number_densities(
            self, xsdir, **resolution_options)
        for nuclide, number_density in components:
            if kT is None:
                resolved.add(nuclide, number_density)
                selections.append({
                    "zaid": nuclide.zaid,
                    "number_density": number_density,
                    "temperature_kT_MeV": nuclide.kT_MeV,
                })
                continue
            bracket = xsdir.find_temperature_bracket(nuclide.zaid, kT)
            if bracket is None:
                raise ValueError(
                    f"no evaluated temperature bracket for {nuclide.zaid} "
                    f"at kT={kT:g} MeV (temperature extrapolation is disabled)"
                )
            lower_entry = bracket["lower"]
            upper_entry = bracket["upper"]
            lower = (nuclide if lower_entry["zaid"] == nuclide.zaid
                     else Nuclide(xsdir, lower_entry["zaid"]))
            upper = (lower if upper_entry["zaid"] == lower.zaid
                     else Nuclide(xsdir, upper_entry["zaid"]))
            resolved.add_temperature_mix(
                lower, upper, bracket["upper_fraction"], number_density)
            selections.append({
                "zaid": nuclide.zaid,
                "number_density": number_density,
                "lower_zaid": lower.zaid,
                "upper_zaid": upper.zaid,
                "upper_fraction": bracket["upper_fraction"],
                "requested_kT_MeV": float(kT),
            })
        source_density = density if density is not None else self.density
        resolved_density_unit = density_unit
        if resolved_density_unit is None:
            if density is not None:
                resolved_density_unit = "g/cm3"
            elif source_density is not None:
                resolved_density_unit = (
                    "g/cm3" if source_density > 0.0 else "atoms/b-cm")
        resolved._provenance = {
            "source": "material",
            "material_id": self.id,
            "material_name": self.name,
            "density": None if source_density is None else abs(source_density),
            "density_unit": resolved_density_unit,
            "density_source": "argument" if density is not None else "material",
            "default_library": default_library,
            "library_override": library,
            "requested_kT_MeV": kT,
            "components": tuple(selections),
        }
        return resolved

    def __repr__(self) -> str:
        fields = [f"id={self._id}"]
        if self.name:
            fields.append(f"name={self.name!r}")
        d = self.density
        if d is not None:
            fields.append(f"density={d:g}")
        fraction_kind = "weight" if self.weight_fractions else "atom"
        fields.append(f"fractions={fraction_kind!r}")
        nn = self._model._sys.material_nuclide_count(self._index)
        ne = self._model._sys.material_element_count(self._index)
        if nn > 0:
            fields.append(f"nuclides={nn}")
        if ne > 0:
            fields.append(f"elements={ne}")
        if nn > 0 or ne > 0:
            fields.append(f"composition={self._format_composition()}")
        return f"Material({', '.join(fields)})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Material):
            return self._model is other._model and self._index == other._index
        return False

    def __hash__(self) -> int:
        return hash((id(self._model), self._index))


class SliceApi:
    """Slice operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    @staticmethod
    def _axis_value(axis: Optional[str], value: Optional[float]) -> Tuple[Optional[str], Optional[float]]:
        if axis is None:
            return None, value
        axis = axis.lower()
        if axis not in ("x", "y", "z"):
            raise ValueError("axis must be 'x', 'y', or 'z'")
        if value is None:
            raise ValueError("value is required when axis is specified")
        return axis, value

    def curves(self, *, axis: Optional[str] = None, value: Optional[float] = None,
               origin: Optional[Tuple[float, float, float]] = None,
               normal: Optional[Tuple[float, float, float]] = None,
               up: Optional[Tuple[float, float, float]] = None,
               bounds: Optional[Tuple[float, float, float, float]] = None) -> Dict[str, Any]:
        """Get analytical curves for an axis-aligned or arbitrary slice."""
        model = self._model
        model._ensure_query_caches()
        if bounds is None:
            raise ValueError("bounds is required")

        axis, value = self._axis_value(axis, value)
        has_axis = axis is not None
        has_plane = origin is not None or normal is not None
        if int(has_axis) + int(has_plane) != 1:
            raise ValueError("Specify either axis+value or origin+normal")

        if axis == "z":
            x_min, x_max, y_min, y_max = bounds
            return model._sys.get_slice_curves_z(value, x_min, x_max, y_min, y_max)
        if axis == "y":
            x_min, x_max, z_min, z_max = bounds
            return model._sys.get_slice_curves_y(value, x_min, x_max, z_min, z_max)
        if axis == "x":
            y_min, y_max, z_min, z_max = bounds
            return model._sys.get_slice_curves_x(value, y_min, y_max, z_min, z_max)

        if origin is None or normal is None:
            raise ValueError("origin and normal are required for an arbitrary slice")
        if up is None:
            up = (0, 0, 1)
        u_min, u_max, v_min, v_max = bounds
        return model._sys.get_slice_curves(
            origin, normal, up, u_min, u_max, v_min, v_max
        )

    def grid(self, *, axis: Optional[str] = None, value: Optional[float] = None,
             origin: Optional[Tuple[float, float, float]] = None,
             normal: Optional[Tuple[float, float, float]] = None,
             up: Optional[Tuple[float, float, float]] = None,
             bounds: Optional[Tuple[float, float, float, float]] = None,
             resolution: Tuple[int, int] = (1000, 1000),
             universe_depth: int = -1) -> Dict[str, Any]:
        """Sample rendering fields on an axis-aligned or arbitrary slice.

        This operation deliberately performs no geometry diagnosis. Use
        :meth:`AnalysisApi.coverage_grid` as the provisional input to the
        bounded diagnostic pipeline. Per-pixel fields are returned as
        one-dimensional NumPy arrays.
        """
        return self._grid_impl(
            axis=axis, value=value, origin=origin, normal=normal, up=up,
            bounds=bounds, resolution=resolution,
            universe_depth=universe_depth, error_mode="none")

    def _grid_impl(self, *, axis: Optional[str] = None,
                   value: Optional[float] = None,
                   origin: Optional[Tuple[float, float, float]] = None,
                   normal: Optional[Tuple[float, float, float]] = None,
                   up: Optional[Tuple[float, float, float]] = None,
                   bounds: Optional[Tuple[float, float, float, float]] = None,
                   resolution: Tuple[int, int] = (1000, 1000),
                   universe_depth: int = -1,
                   error_mode: str = "none") -> Dict[str, Any]:
        """Internal grid dispatcher, including native diagnostic rasters."""
        model = self._model
        model._ensure_query_caches()
        if bounds is None:
            raise ValueError("bounds is required")

        axis, value = self._axis_value(axis, value)
        has_axis = axis is not None
        has_plane = origin is not None or normal is not None
        if int(has_axis) + int(has_plane) != 1:
            raise ValueError("Specify either axis+value or origin+normal")

        if axis == "z":
            x_min, x_max, y_min, y_max = bounds
            nx, ny = resolution
            result = model._sys.find_cells_grid_z(
                value, x_min, x_max, y_min, y_max, nx, ny,
                universe_depth=universe_depth,
                error_mode=error_mode,
                _as_buffers=True,
            )
            result.update(origin=(0.0, 0.0, float(value)),
                          normal=(0.0, 0.0, 1.0),
                          up=(0.0, 1.0, 0.0))
            return result
        if axis == "y":
            x_min, x_max, z_min, z_max = bounds
            nx, nz = resolution
            result = model._sys.find_cells_grid_y(
                value, x_min, x_max, z_min, z_max, nx, nz,
                universe_depth=universe_depth,
                error_mode=error_mode,
                _as_buffers=True,
            )
            result.update(origin=(0.0, float(value), 0.0),
                          normal=(0.0, -1.0, 0.0),
                          up=(0.0, 0.0, 1.0))
            return result
        if axis == "x":
            y_min, y_max, z_min, z_max = bounds
            ny, nz = resolution
            result = model._sys.find_cells_grid_x(
                value, y_min, y_max, z_min, z_max, ny, nz,
                universe_depth=universe_depth,
                error_mode=error_mode,
                _as_buffers=True,
            )
            result.update(origin=(float(value), 0.0, 0.0),
                          normal=(1.0, 0.0, 0.0),
                          up=(0.0, 0.0, 1.0))
            return result

        if origin is None or normal is None:
            raise ValueError("origin and normal are required for an arbitrary slice")
        if up is None:
            up = (0, 0, 1)
        u_min, u_max, v_min, v_max = bounds
        nu, nv = resolution
        result = model._sys.find_cells_grid(
            origin, normal, up, u_min, u_max, v_min, v_max, nu, nv,
            universe_depth=universe_depth,
            error_mode=error_mode,
            _as_buffers=True,
        )
        result.update(origin=tuple(origin), normal=tuple(normal), up=tuple(up))
        return result

    def labels(self, grid_result, min_pixels=100, label_by='cell'):
        """Find optimal cell/material label positions for a slice grid."""
        from .slicing import find_label_positions
        return find_label_positions(self._model, grid_result, min_pixels, label_by)

    def refine_tile_coverage(self, grid_result: Dict[str, Any], *,
                             tile_size: Tuple[int, int] = (16, 16),
                             max_candidates: int = 4096,
                             max_evaluated_candidates: int = 256,
                             max_exact_fallback_pixels: int = 0,
                             chain_candidates: bool = False,
                             path_conditioned: bool = True,
                             use_path_2d_index: bool = False,
                             max_tiles: int = 256,
                             interior_sentinels: int = 32) -> Dict[str, Any]:
        """Boundedly refine fast-grid coverage using spatial tile candidates.

        The selected tiles cover rendered transitions, existing error/undefined
        pixels, and a deterministic set of interior sentinels. ``max_tiles``
        bounds the work. If either this selection or the native exact-fallback
        budget is exhausted, ``diagnostics_incomplete=True`` and unrefined
        pixels are provisional—not clean geometry verdicts.
        """
        required = ("coverage", "errors", "secondary_cell_ids", "origin",
                    "normal", "up")
        missing = [key for key in required if key not in grid_result]
        if missing:
            raise ValueError(
                "grid_result must come from model.analysis.coverage_grid() "
                "or model.analysis.exact_coverage_grid(); "
                f"missing {', '.join(missing)}")
        if len(tile_size) != 2 or tile_size[0] <= 0 or tile_size[1] <= 0:
            raise ValueError("tile_size must contain two positive integers")
        if (max_candidates <= 0 or max_evaluated_candidates < 0 or
                max_exact_fallback_pixels < 0 or
                max_tiles <= 0 or interior_sentinels < 0):
            raise ValueError("candidate and fallback limits must be non-negative")

        normal = tuple(grid_result["normal"])
        if "u_min" in grid_result:
            u_min, u_max = grid_result["u_min"], grid_result["u_max"]
            v_min, v_max = grid_result["v_min"], grid_result["v_max"]
            nu, nv = grid_result["nu"], grid_result["nv"]
        elif normal == (0.0, 0.0, 1.0):
            u_min, u_max = grid_result["x_min"], grid_result["x_max"]
            v_min, v_max = grid_result["y_min"], grid_result["y_max"]
            nu, nv = grid_result["nx"], grid_result["ny"]
        elif normal == (0.0, -1.0, 0.0):
            u_min, u_max = grid_result["x_min"], grid_result["x_max"]
            v_min, v_max = grid_result["z_min"], grid_result["z_max"]
            nu, nv = grid_result["nx"], grid_result["nz"]
        elif normal == (1.0, 0.0, 0.0):
            u_min, u_max = grid_result["y_min"], grid_result["y_max"]
            v_min, v_max = grid_result["z_min"], grid_result["z_max"]
            nu, nv = grid_result["ny"], grid_result["nz"]
        else:
            raise ValueError("grid_result is missing slice-coordinate bounds")

        import numpy as np
        tile_w, tile_h = tile_size
        tile_cols = (int(nu) + tile_w - 1) // tile_w
        tile_rows = (int(nv) + tile_h - 1) // tile_h
        cell_ids = np.asarray(grid_result["cell_ids"]).reshape((nv, nu))
        coverage = np.asarray(grid_result["coverage"]).reshape((nv, nu))
        errors = np.asarray(grid_result["errors"]).reshape((nv, nu))
        transitions = np.zeros((nv, nu), dtype=bool)
        transitions[:, 1:] |= cell_ids[:, 1:] != cell_ids[:, :-1]
        transitions[:, :-1] |= cell_ids[:, 1:] != cell_ids[:, :-1]
        transitions[1:, :] |= cell_ids[1:, :] != cell_ids[:-1, :]
        transitions[:-1, :] |= cell_ids[1:, :] != cell_ids[:-1, :]

        ranked_tiles = []
        center_x = 0.5 * (tile_cols - 1)
        center_y = 0.5 * (tile_rows - 1)
        for ty in range(tile_rows):
            y0, y1 = ty * tile_h, min((ty + 1) * tile_h, nv)
            for tx in range(tile_cols):
                x0, x1 = tx * tile_w, min((tx + 1) * tile_w, nu)
                region_errors = errors[y0:y1, x0:x1]
                region_coverage = coverage[y0:y1, x0:x1]
                error_pixels = int(np.count_nonzero(region_errors))
                nonunique_pixels = int(np.count_nonzero(region_coverage != 1))
                transition_pixels = int(np.count_nonzero(
                    transitions[y0:y1, x0:x1]))
                if np.any(region_errors) or np.any(region_coverage != 1):
                    priority = 0
                    evidence = error_pixels + nonunique_pixels
                elif transition_pixels:
                    priority = 1
                    evidence = transition_pixels
                else:
                    continue
                # Within a class, process dense evidence first.  This is a
                # cheap proxy for local candidate complexity: it spends the
                # bounded budget where the selected grid disagrees most,
                # without an all-tile spatial pre-pass.
                ranked_tiles.append((priority, -evidence,
                                     (tx - center_x) ** 2 + (ty - center_y) ** 2,
                                     ty * tile_cols + tx))

        ranked_tiles.sort()
        evidence_tiles = []
        seen_evidence_tiles = set()
        for _, _, _, index in ranked_tiles:
            if index not in seen_evidence_tiles:
                seen_evidence_tiles.add(index)
                evidence_tiles.append(index)
        visible_evidence_tile_count = len(evidence_tiles)
        # Add evenly distributed sentinels after visible evidence.  They make
        # a contained same-owner overlap discoverable without scanning every
        # visually uniform tile.  Stratification is genuinely two-dimensional:
        # selecting evenly spaced *linear* tile indices would mostly sample a
        # diagonal on a rectangular tile grid.
        tile_count = tile_cols * tile_rows
        sentinel_tiles = []
        if interior_sentinels and tile_count:
            sentinel_count = min(interior_sentinels, tile_count)
            sentinel_rows = min(
                tile_rows,
                max(1, int(round((sentinel_count * tile_rows /
                                  max(tile_cols, 1)) ** 0.5))))
            sentinel_cols = min(tile_cols,
                                max(1, (sentinel_count + sentinel_rows - 1) //
                                    sentinel_rows))
            sentinel_order = 0
            for sy in range(sentinel_rows):
                ty = min(tile_rows - 1,
                         int((sy + 0.5) * tile_rows / sentinel_rows))
                for sx in range(sentinel_cols):
                    if sentinel_order >= sentinel_count:
                        break
                    # Offset successive rows through the strata.  This avoids
                    # aligned samples while remaining deterministic.
                    shifted_sx = (sx + sy) % sentinel_cols
                    tx = min(tile_cols - 1,
                             int((shifted_sx + 0.5) * tile_cols /
                                 sentinel_cols))
                    sentinel_tiles.append(ty * tile_cols + tx)
                    sentinel_order += 1
        sentinel_tiles = list(dict.fromkeys(sentinel_tiles))
        unique_tiles = []
        seen_tiles = set()
        for index in evidence_tiles + sentinel_tiles:
            if index not in seen_tiles:
                seen_tiles.add(index)
                unique_tiles.append(index)

        # Visible transitions can occupy a dense ring around a model and starve
        # the only probes that can reveal a contained same-owner overlap. Keep
        # up to one quarter of a nontrivial budget for the configured 2D
        # sentinel pattern, then backfill with evidence if a stratum overlaps
        # a chosen evidence tile.
        sentinel_slots = min(interior_sentinels, max_tiles // 4)
        selected_tiles = list(evidence_tiles[:max_tiles - sentinel_slots])
        selected_set = set(selected_tiles)
        selected_sentinel_tiles = 0
        for index in sentinel_tiles:
            if len(selected_tiles) >= max_tiles:
                break
            if index in selected_set:
                continue
            selected_tiles.append(index)
            selected_set.add(index)
            selected_sentinel_tiles += 1
        for index in evidence_tiles + sentinel_tiles:
            if len(selected_tiles) >= max_tiles:
                break
            if index in selected_set:
                continue
            selected_tiles.append(index)
            selected_set.add(index)
        tile_mask = np.zeros(tile_count, dtype=np.uint8)
        tile_mask[selected_tiles] = 1

        if path_conditioned:
            refined = self._model._sys.refine_grid_coverage_paths(
                grid_result["origin"], grid_result["normal"], grid_result["up"],
                u_min, u_max, v_min, v_max, nu, nv,
                grid_result["cell_ids"], grid_result["coverage"],
                grid_result["errors"], grid_result["secondary_cell_ids"],
                universe_depth=grid_result.get("universe_depth", -1),
                tile_w=tile_w, tile_h=tile_h,
                max_candidates=max_candidates,
                max_exact_fallback_pixels=max_exact_fallback_pixels,
                use_path_2d_index=use_path_2d_index,
                tile_mask=tile_mask,
            )
            refinement_engine = "path"
        else:
            refined = self._model._sys.refine_grid_coverage_tiles(
                grid_result["origin"], grid_result["normal"], grid_result["up"],
                u_min, u_max, v_min, v_max, nu, nv,
                grid_result["coverage"], grid_result["errors"],
                grid_result["secondary_cell_ids"],
                universe_depth=grid_result.get("universe_depth", -1),
                tile_w=tile_w, tile_h=tile_h,
                max_candidates=max_candidates,
                max_evaluated_candidates=max_evaluated_candidates,
                max_exact_fallback_pixels=max_exact_fallback_pixels,
                chain_candidates=chain_candidates,
                tile_mask=tile_mask,
            )
            refinement_engine = "tile"
        selection_incomplete = len(selected_tiles) < len(unique_tiles)
        provisional_mask = np.asarray(refined["provisional_mask"]).reshape((nv, nu))
        # Native refinement marks tiles skipped by its exact-fallback budget.
        # Mark candidates omitted by the presentation/work budget here too:
        # neither class may be presented as a unique owner or a geometry gap.
        for index in unique_tiles[max_tiles:]:
            ty, tx = divmod(index, tile_cols)
            provisional_mask[ty * tile_h:min((ty + 1) * tile_h, nv),
                             tx * tile_w:min((tx + 1) * tile_w, nu)] = 1
        result = dict(grid_result)
        result.update(coverage=refined["coverage"], errors=refined["errors"],
                      secondary_cell_ids=refined["secondary_cell_ids"],
                      provisional_mask=refined["provisional_mask"],
                      tile_refinement={**refined["stats"],
                                       "engine": refinement_engine,
                                       "path_count": refined.get("path_count", 0)},
                      tile_selection={
                          "candidate_tiles": len(unique_tiles),
                          "visible_evidence_tiles": visible_evidence_tile_count,
                          "selected_tiles": len(selected_tiles),
                          "selected_sentinel_tiles": selected_sentinel_tiles,
                          "omitted_tiles": len(unique_tiles) - len(selected_tiles),
                          "interior_sentinels": interior_sentinels,
                          "strategy": "evidence_density_with_reserved_stratified_sentinels",
                          "incomplete": selection_incomplete,
                      },
                      diagnostics_incomplete=(refined["incomplete"] or
                                              selection_incomplete))
        return result

    def diagnostic_components(self, grid_result: Dict[str, Any], *,
                              max_components: int = 32,
                              scales: Optional[Tuple[float, ...]] = None,
                              required_domain: Optional[
                                  Tuple[float, float, float, float]] = None
                              ) -> Dict[str, Any]:
        """Cluster and confirm bounded grid-diagnostic evidence.

        Only non-provisional overlap/gap pixels are eligible. Connected pixels
        with the same rendered ownership signature form one component; at most
        ``max_components`` representatives are then passed to the complete
        ownership witness query. Gap confirmation additionally requires an
        explicit plane-space ``required_domain=(u_min, u_max, v_min, v_max)``;
        without it an unowned pixel may merely be allowed exterior. Components
        that fail either rule remain inconclusive rather than geometry verdicts.
        """
        if not isinstance(max_components, int) or max_components < 0:
            raise ValueError("max_components must be a non-negative integer")
        if required_domain is not None:
            if len(required_domain) != 4:
                raise ValueError("required_domain must contain u_min, u_max, v_min, v_max")
            required_domain = tuple(float(value) for value in required_domain)
            if (required_domain[0] > required_domain[1] or
                    required_domain[2] > required_domain[3]):
                raise ValueError("required_domain limits must be ordered")
        required = ("cell_ids", "coverage", "errors", "secondary_cell_ids",
                    "origin", "normal", "up")
        missing = [key for key in required if key not in grid_result]
        if missing:
            raise ValueError("grid_result is missing " + ", ".join(missing))

        import numpy as np
        normal = tuple(grid_result["normal"])
        if "u_min" in grid_result:
            u_min, u_max = grid_result["u_min"], grid_result["u_max"]
            v_min, v_max = grid_result["v_min"], grid_result["v_max"]
            nu, nv = int(grid_result["nu"]), int(grid_result["nv"])
        elif normal == (0.0, 0.0, 1.0):
            u_min, u_max = grid_result["x_min"], grid_result["x_max"]
            v_min, v_max = grid_result["y_min"], grid_result["y_max"]
            nu, nv = int(grid_result["nx"]), int(grid_result["ny"])
        elif normal == (0.0, -1.0, 0.0):
            u_min, u_max = grid_result["x_min"], grid_result["x_max"]
            v_min, v_max = grid_result["z_min"], grid_result["z_max"]
            nu, nv = int(grid_result["nx"]), int(grid_result["nz"])
        elif normal == (1.0, 0.0, 0.0):
            u_min, u_max = grid_result["y_min"], grid_result["y_max"]
            v_min, v_max = grid_result["z_min"], grid_result["z_max"]
            nu, nv = int(grid_result["ny"]), int(grid_result["nz"])
        else:
            raise ValueError("grid_result is missing slice-coordinate bounds")

        primary = np.asarray(grid_result["cell_ids"]).reshape((nv, nu))
        coverage = np.asarray(grid_result["coverage"]).reshape((nv, nu))
        errors = np.asarray(grid_result["errors"]).reshape((nv, nu))
        secondary = np.asarray(grid_result["secondary_cell_ids"]).reshape((nv, nu))
        provisional = np.asarray(grid_result.get(
            "provisional_mask", np.zeros(nu * nv, dtype=np.uint8))).reshape((nv, nu))

        # Native grid error codes are intentionally kept ABI-compatible here.
        # Coverage is also considered so a caller that supplied a compatible
        # grid without an error byte still receives conservative evidence.
        def signature(py: int, px: int):
            if provisional[py, px]:
                return None
            error = int(errors[py, px])
            if error == 1 or int(coverage[py, px]) == 2:
                return ("overlap", None, int(primary[py, px]),
                        int(secondary[py, px]))
            if error == 3:
                return ("gap", "undefined_fill", int(primary[py, px]), -1)
            if error == 2 or int(coverage[py, px]) == 0:
                return ("gap", "unowned", int(primary[py, px]), -1)
            return None

        evidence = ((errors != 0) | (coverage != 1)) & (provisional == 0)
        visited = np.zeros((nv, nu), dtype=bool)
        raw_components = []
        for py, px in np.argwhere(evidence):
            py, px = int(py), int(px)
            if visited[py, px]:
                continue
            component_signature = signature(py, px)
            if component_signature is None:
                continue
            stack = [(py, px)]
            visited[py, px] = True
            count = 0
            min_x = max_x = px
            min_y = max_y = py
            # The first pixel is a valid interior pixel-center witness.  This
            # keeps clustering memory bounded even for a pathological full-grid
            # diagnostic region; confirmation remains conservative.
            representative_pixel = (px, py)
            while stack:
                cy, cx = stack.pop()
                count += 1
                min_x, max_x = min(min_x, cx), max(max_x, cx)
                min_y, max_y = min(min_y, cy), max(max_y, cy)
                for ny, nx in ((cy, cx - 1), (cy, cx + 1),
                               (cy - 1, cx), (cy + 1, cx)):
                    if (nx < 0 or nx >= nu or ny < 0 or ny >= nv or
                            visited[ny, nx] or signature(ny, nx) !=
                            component_signature):
                        continue
                    visited[ny, nx] = True
                    stack.append((ny, nx))
            raw_components.append({
                "category": component_signature[0],
                "subtype": component_signature[1],
                "owner_cell_ids": sorted({cell_id for cell_id in
                                            component_signature[2:]
                                            if cell_id >= 0}),
                "pixel_count": count,
                "pixel_bounds": (min_x, max_x, min_y, max_y),
                "representative_pixel": representative_pixel,
            })

        # Larger connected support is stronger and should consume the bounded
        # confirmation budget first; ties are spatially deterministic.
        raw_components.sort(key=lambda item: ({"overlap": 0, "gap": 1}
                                                .get(item["category"], 2),
                                                -item["pixel_count"],
                                                item["pixel_bounds"],
                                                item["category"],
                                                item["subtype"] or ""))

        n = tuple(float(value) for value in normal)
        n_length = math.sqrt(sum(value * value for value in n))
        if n_length == 0.0:
            raise ValueError("slice normal must be non-zero")
        n = tuple(value / n_length for value in n)
        up = tuple(float(value) for value in grid_result["up"])
        dot = sum(up[axis] * n[axis] for axis in range(3))
        v_axis = tuple(up[axis] - dot * n[axis] for axis in range(3))
        v_length = math.sqrt(sum(value * value for value in v_axis))
        if v_length == 0.0:
            raise ValueError("slice up vector must not be parallel to its normal")
        v_axis = tuple(value / v_length for value in v_axis)
        u_axis = (v_axis[1] * n[2] - v_axis[2] * n[1],
                  v_axis[2] * n[0] - v_axis[0] * n[2],
                  v_axis[0] * n[1] - v_axis[1] * n[0])
        origin = tuple(float(value) for value in grid_result["origin"])
        du = (float(u_max) - float(u_min)) / nu
        dv = (float(v_max) - float(v_min)) / nv
        if scales is None:
            local = 0.05 * min(abs(du), abs(dv))
            scales = (local, 2.0 * local, 5.0 * local)
        clean_scales = tuple(float(scale) for scale in scales if float(scale) > 0.0)
        if not clean_scales:
            raise ValueError("scales must contain at least one positive value")

        published = []
        for component in raw_components[:max_components]:
            px, py = component["representative_pixel"]
            u = float(u_min) + (px + 0.5) * du
            v = float(v_min) + (py + 0.5) * dv
            point = tuple(origin[axis] + u * u_axis[axis] + v * v_axis[axis]
                          for axis in range(3))
            outside_required_domain = (
                required_domain is not None and
                not (required_domain[0] <= u <= required_domain[1] and
                     required_domain[2] <= v <= required_domain[3]))
            if (component["category"] == "gap" and
                    (required_domain is None or outside_required_domain)):
                confirmation = {
                    "status": "inconclusive",
                    "evidence_level": "inconclusive",
                    "reason": ("required_domain_unspecified" if
                               required_domain is None else
                               "outside_required_domain"),
                    "center": None,
                    "probes": [],
                    "minimum_confirmed_scale": None,
                    "basis": {"u": u_axis, "v": v_axis},
                }
            else:
                confirmation = self._model.analysis.confirm_witness(
                    point, u=u_axis, v=v_axis, scales=clean_scales,
                    universe_depth=grid_result.get("universe_depth", -1))
            item = dict(component)
            item.update(representative={"pixel": (px, py), "point": point},
                        confirmation=confirmation,
                        evidence_level=confirmation["evidence_level"],
                        status=confirmation["status"])
            if confirmation["evidence_level"].startswith("confirmed"):
                try:
                    item["explanation"] = self._model.analysis.explain_component(
                        item, confirmation=confirmation,
                        universe_depth=grid_result.get("universe_depth", -1))
                except (KeyError, RuntimeError, ValueError):
                    # Explanation enriches an already-confirmed finding; a
                    # missing source card must not suppress its diagnostic.
                    item["explanation"] = None
            published.append(item)
        omitted_component_count = len(raw_components) - len(published)
        return {
            "components": published,
            "component_count": len(raw_components),
            "published_component_count": len(published),
            "omitted_component_count": omitted_component_count,
            "provisional_pixels": int(np.count_nonzero(provisional)),
            "incomplete": bool(
                grid_result.get("diagnostics_incomplete", False) or
                omitted_component_count),
            "confirmation_scales": clean_scales,
            "required_domain": required_domain,
        }

    def local_coverage_components(
            self, *, axis: Optional[str] = None, value: Optional[float] = None,
            origin: Optional[Tuple[float, float, float]] = None,
            normal: Optional[Tuple[float, float, float]] = None,
            up: Optional[Tuple[float, float, float]] = None,
            bounds: Optional[Tuple[float, float, float, float]] = None,
            resolution: Tuple[int, int] = (256, 256), universe_depth: int = -1,
            max_pixels: Optional[int] = None,
            max_scratch_bytes: Optional[int] = None,
            max_workers: int = 0,
            max_components: int = 32,
            required_domain: Optional[Tuple[float, float, float, float]] = None,
            scales: Optional[Tuple[float, ...]] = None) -> Dict[str, Any]:
        """Return compact exact-local geometry findings without a raster payload.

        This is intended for a user-selected bounded region. The native query
        owns and frees its pixel scratch space before returning components, so
        callers never retain cell IDs, coverage bytes, or analytical lines for
        the local scan. ``max_pixels`` and ``max_scratch_bytes`` are hard
        native pre-allocation budgets; ``None`` leaves each limit unlimited.
        """
        if bounds is None:
            raise ValueError("bounds is required")
        if not isinstance(max_components, int) or max_components < 0:
            raise ValueError("max_components must be a non-negative integer")
        if required_domain is not None:
            if len(required_domain) != 4:
                raise ValueError("required_domain must contain four values")
            required_domain = tuple(float(item) for item in required_domain)
        axis, value = self._axis_value(axis, value)
        if int(axis is not None) + int(origin is not None or normal is not None) != 1:
            raise ValueError("Specify either axis+value or origin+normal")
        if axis == "z":
            query_origin, query_normal, query_up = ((0.0, 0.0, float(value)),
                                                     (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
        elif axis == "y":
            query_origin, query_normal, query_up = ((0.0, float(value), 0.0),
                                                     (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))
        elif axis == "x":
            query_origin, query_normal, query_up = ((float(value), 0.0, 0.0),
                                                     (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        else:
            if origin is None or normal is None:
                raise ValueError("origin and normal are required for an arbitrary slice")
            query_origin, query_normal = tuple(origin), tuple(normal)
            query_up = (0.0, 0.0, 1.0) if up is None else tuple(up)

        nu, nv = (int(item) for item in resolution)
        u_min, u_max, v_min, v_max = (float(item) for item in bounds)
        model = self._model
        model._ensure_query_caches()
        native = model._sys.find_local_coverage_components(
            query_origin, query_normal, query_up, u_min, u_max, v_min, v_max,
            nu, nv, universe_depth=universe_depth,
            max_pixels=0 if max_pixels is None else int(max_pixels),
            max_scratch_bytes=(0 if max_scratch_bytes is None
                               else int(max_scratch_bytes)),
            max_workers=int(max_workers))

        n = tuple(float(item) for item in query_normal)
        n_length = math.sqrt(sum(item * item for item in n))
        if n_length == 0.0:
            raise ValueError("slice normal must be non-zero")
        n = tuple(item / n_length for item in n)
        up_vector = tuple(float(item) for item in query_up)
        dot = sum(up_vector[index] * n[index] for index in range(3))
        v_axis = tuple(up_vector[index] - dot * n[index] for index in range(3))
        v_length = math.sqrt(sum(item * item for item in v_axis))
        if v_length == 0.0:
            raise ValueError("slice up vector must not be parallel to its normal")
        v_axis = tuple(item / v_length for item in v_axis)
        u_axis = (v_axis[1] * n[2] - v_axis[2] * n[1],
                  v_axis[2] * n[0] - v_axis[0] * n[2],
                  v_axis[0] * n[1] - v_axis[1] * n[0])
        du, dv = (u_max - u_min) / nu, (v_max - v_min) / nv
        if scales is None:
            local = 0.05 * min(abs(du), abs(dv))
            scales = (local, 2.0 * local, 5.0 * local)
        clean_scales = tuple(float(item) for item in scales if float(item) > 0.0)
        if not clean_scales:
            raise ValueError("scales must contain at least one positive value")

        raw_components = []
        for component in native["components"]:
            kind = component["kind"]
            min_i, min_j, max_i, max_j = component["bounds"]
            category = "gap" if kind == "undefined" else "overlap"
            representative = tuple(int(item) for item in component["representative_pixel"])
            raw_components.append({
                "category": category,
                "subtype": ("unowned" if category == "gap" else kind),
                "owner_cell_ids": sorted({int(component["primary_cell_id"]),
                                             int(component["secondary_cell_id"])} - {-1}),
                "pixel_count": int(component["pixel_count"]),
                "pixel_bounds": (int(min_i), int(max_i), int(min_j), int(max_j)),
                "representative_pixel": representative,
            })
        raw_components.sort(key=lambda item: ({"overlap": 0, "gap": 1}[item["category"]],
                                                -item["pixel_count"], item["pixel_bounds"]))
        published = []
        for component in raw_components[:max_components]:
            px, py = component["representative_pixel"]
            u, v = u_min + (px + 0.5) * du, v_min + (py + 0.5) * dv
            point = tuple(query_origin[index] + u * u_axis[index] + v * v_axis[index]
                          for index in range(3))
            outside = (required_domain is not None and not
                       (required_domain[0] <= u <= required_domain[1] and
                        required_domain[2] <= v <= required_domain[3]))
            if component["category"] == "gap" and (required_domain is None or outside):
                confirmation = {"status": "inconclusive", "evidence_level": "inconclusive",
                                "reason": ("required_domain_unspecified" if required_domain is None
                                           else "outside_required_domain"), "center": None,
                                "probes": [], "minimum_confirmed_scale": None,
                                "basis": {"u": u_axis, "v": v_axis}}
            else:
                confirmation = model.analysis.confirm_witness(
                    point, u=u_axis, v=v_axis, scales=clean_scales,
                    universe_depth=universe_depth)
            item = dict(component)
            item.update(representative={"pixel": (px, py), "point": point},
                        confirmation=confirmation,
                        evidence_level=confirmation["evidence_level"],
                        status=confirmation["status"])
            if confirmation["evidence_level"].startswith("confirmed"):
                try:
                    item["explanation"] = model.analysis.explain_component(
                        item, confirmation=confirmation,
                        universe_depth=universe_depth)
                except (KeyError, RuntimeError, ValueError):
                    item["explanation"] = None
            published.append(item)
        grid = {"u_min": u_min, "u_max": u_max, "v_min": v_min, "v_max": v_max,
                "nu": nu, "nv": nv, "origin": query_origin, "normal": query_normal,
                "up": query_up, "universe_depth": universe_depth}
        omitted_component_count = len(raw_components) - len(published)
        incomplete_points = int(native.get("incomplete_points", 0))
        return {"report": {"components": published, "component_count": len(raw_components),
                             "published_component_count": len(published),
                             "omitted_component_count": omitted_component_count,
                             "provisional_pixels": 0,
                             "incomplete": bool(
                                 omitted_component_count or incomplete_points),
                             "incomplete_point_count": incomplete_points,
                             "confirmation_scales": clean_scales,
                             "required_domain": required_domain,
                             "native_stats": native["point_coverage"],
                             "scratch_bytes": native["scratch_bytes"],
                             "worker_limit": native["worker_limit"]},
                "grid": grid}

    def surface_labels(self, grid_result, margin=20, boundary_by='cell',
                       method='curves'):
        """Find optimal surface label positions for a slice grid.

        ``method='boundary'`` derives the labels from traced boundary
        provenance instead of analytical curves; see
        :func:`aleathor.slicing.find_surface_label_positions`.
        """
        from .slicing import find_surface_label_positions
        return find_surface_label_positions(
            self._model, grid_result, margin, boundary_by, method)

_MESH_RESULT_FIELDS = {
    "material_ids": 1 << 0,
    "cell_ids": 1 << 1,
    "mixed_flags": 1 << 2,
    "dominant_fractions": 1 << 3,
    "sampled_fractions": 1 << 4,
    "sample_counts": 1 << 5,
    "tie_flags": 1 << 6,
    "estimated_errors": 1 << 7,
    "refinement_flags": 1 << 8,
    "cell_fractions": 1 << 9,
}

_MESH_EXPORT_FIELDS = {
    "mixed_flags": 1 << 0,
    "dominant_fractions": 1 << 1,
    "tie_flags": 1 << 2,
    "sample_counts": 1 << 3,
    "material_fractions": 1 << 4,
    "estimated_errors": 1 << 5,
    "refinement_flags": 1 << 6,
}

_DEFAULT_MESH_EXPORT_FIELDS = tuple(
    name for name in _MESH_EXPORT_FIELDS if name != "material_fractions")


def _mesh_field_mask(fields: Optional[Sequence[str]], available: Mapping[str, int],
                     kind: str) -> int:
    if fields is None:
        fields = tuple(available)
    if isinstance(fields, str):
        fields = (fields,)
    mask = 0
    unknown = []
    for field_name in fields:
        if field_name not in available:
            unknown.append(field_name)
        else:
            mask |= available[field_name]
    if unknown:
        choices = ", ".join(sorted(available))
        raise ValueError(f"unknown mesh {kind} field(s) {unknown!r}; choose from {choices}")
    return mask


class MeshApi:
    """Structured and adaptive mesh operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    @staticmethod
    def _options(
        nx: int, ny: int, nz: int,
        bounds: Optional[Tuple[float, float, float, float, float, float]],
        x_nodes: Optional[Sequence[float]],
        y_nodes: Optional[Sequence[float]],
        z_nodes: Optional[Sequence[float]],
        format: str, void_material_id: int, auto_pad: float,
        sampling_mode: str, subsamples_per_axis: int,
        mixed_threshold: float, target_error: float,
        max_refine_depth: int, max_samples_per_voxel: int,
        max_total_samples: int, sampling_seed: int, workers: int,
        ray_grid: Tuple[int, int], ray_directions: Sequence[str],
        ray_sampling: str, ray_samples: int,
        ray_points: Optional[Sequence[Tuple[float, float]]],
    ) -> Dict[str, Any]:
        nodes = {"x_nodes": x_nodes, "y_nodes": y_nodes, "z_nodes": z_nodes}
        dimensions = {"x_nodes": nx, "y_nodes": ny, "z_nodes": nz}
        for name, values in nodes.items():
            if values is not None:
                values = tuple(values)
                if len(values) < 2:
                    raise ValueError(f"{name} must contain at least two values")
                nodes[name] = values
                dimensions[name] = len(values) - 1
        if len(ray_grid) != 2 or ray_grid[0] <= 0 or ray_grid[1] <= 0:
            raise ValueError("ray_grid must contain two positive dimensions")
        if ray_sampling not in {"grid", "sobol", "custom"}:
            raise ValueError("ray_sampling must be 'grid', 'sobol', or 'custom'")
        if ray_samples <= 0:
            raise ValueError("ray_samples must be positive")
        normalized_ray_points = None
        if ray_points is not None:
            normalized_ray_points = tuple(tuple(point) for point in ray_points)
            if not normalized_ray_points or any(len(point) != 2 for point in normalized_ray_points):
                raise ValueError("ray_points must contain one or more (u, v) pairs")
            if any(not (0.0 < float(u) < 1.0 and 0.0 < float(v) < 1.0)
                   for u, v in normalized_ray_points):
                raise ValueError("ray_points must lie strictly inside the normalized unit face")
        if ray_sampling == "custom" and normalized_ray_points is None:
            raise ValueError("ray_points are required when ray_sampling='custom'")
        if ray_sampling != "custom" and normalized_ray_points is not None:
            raise ValueError("ray_points may only be used when ray_sampling='custom'")
        direction_bits = {"x": 1, "y": 2, "z": 4}
        unknown_directions = set(ray_directions) - direction_bits.keys()
        if unknown_directions or not ray_directions:
            raise ValueError("ray_directions must be a non-empty subset of ('x', 'y', 'z')")
        ray_direction_mask = 0
        for direction in ray_directions:
            ray_direction_mask |= direction_bits[direction]
        options: Dict[str, Any] = {
            "nx": dimensions["x_nodes"],
            "ny": dimensions["y_nodes"],
            "nz": dimensions["z_nodes"],
            "format": format,
            "void_material_id": void_material_id,
            "auto_pad": auto_pad,
            "sampling_mode": sampling_mode,
            "subsamples_per_axis": subsamples_per_axis,
            "mixed_threshold": mixed_threshold,
            "target_error": target_error,
            "max_refine_depth": max_refine_depth,
            "max_samples_per_voxel": max_samples_per_voxel,
            "max_total_samples": max_total_samples,
            "sampling_seed": sampling_seed,
            "workers": workers,
            "ray_grid_u": ray_grid[0],
            "ray_grid_v": ray_grid[1],
            "ray_origin_mode": ray_sampling,
            "ray_samples": ray_samples,
            "ray_directions": ray_direction_mask,
            **{name: values for name, values in nodes.items() if values is not None},
        }
        if normalized_ray_points is not None:
            options["ray_points"] = normalized_ray_points
        if bounds is not None:
            if len(bounds) != 6:
                raise ValueError("bounds must contain (xmin, xmax, ymin, ymax, zmin, zmax)")
            options.update(x_min=bounds[0], x_max=bounds[1],
                           y_min=bounds[2], y_max=bounds[3],
                           z_min=bounds[4], z_max=bounds[5],
                           bounds_mode="explicit")
        elif not any(values is not None for values in nodes.values()):
            options["bounds_mode"] = "auto"
        return options

    def export(
        self, filename: Union[str, Path], nx: int = 10, ny: int = 10,
        nz: int = 10,
        bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
        format: str = "gmsh", void_material_id: int = 0,
        auto_pad: float = 0.01, *,
        x_nodes: Optional[Sequence[float]] = None,
        y_nodes: Optional[Sequence[float]] = None,
        z_nodes: Optional[Sequence[float]] = None,
        sampling_mode: str = "subcell", subsamples_per_axis: int = 2,
        mixed_threshold: float = 0.0, target_error: float = 0.05,
        max_refine_depth: int = 3, max_samples_per_voxel: int = 32768,
        max_total_samples: int = 0,
        sampling_seed: int = 0x6A09E667F3BCC909, workers: int = 0,
        ray_grid: Tuple[int, int] = (4, 4),
        ray_directions: Sequence[str] = ("x", "y", "z"),
        ray_sampling: str = "grid", ray_samples: int = 16,
        ray_points: Optional[Sequence[Tuple[float, float]]] = None,
        export_fields: Optional[Sequence[str]] = _DEFAULT_MESH_EXPORT_FIELDS,
        max_fraction_materials: int = 64,
    ) -> None:
        """Sample and export a structured rectilinear mesh.

        ``sampling_mode`` accepts ``"center"``, ``"corners"``, ``"subcell"``,
        ``"stratified"``, ``"adaptive"``, or ``"ray"``. Ray origins use a
        regular grid, a seeded Sobol sequence, or normalized custom points.
        Custom node arrays create a
        nonuniform rectilinear grid. Export fields control the optional Gmsh/VTK
        cell-data arrays; include ``"material_fractions"`` to write dense
        per-material sampled fractions.
        """
        model = self._model
        model._ensure_sys()
        options = self._options(
            nx, ny, nz, bounds, x_nodes, y_nodes, z_nodes, format,
            void_material_id, auto_pad, sampling_mode, subsamples_per_axis,
            mixed_threshold, target_error, max_refine_depth,
            max_samples_per_voxel, max_total_samples, sampling_seed, workers,
            ray_grid, ray_directions, ray_sampling, ray_samples, ray_points)
        options["export_fields"] = _mesh_field_mask(
            export_fields, _MESH_EXPORT_FIELDS, "export")
        options["max_fraction_materials"] = max_fraction_materials
        model._sys.mesh_export_configured(str(filename), options)

    def sample(
        self, nx: int = 10, ny: int = 10, nz: int = 10,
        bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
        void_material_id: int = 0, auto_pad: float = 0.01, *,
        x_nodes: Optional[Sequence[float]] = None,
        y_nodes: Optional[Sequence[float]] = None,
        z_nodes: Optional[Sequence[float]] = None,
        sampling_mode: str = "subcell", subsamples_per_axis: int = 2,
        mixed_threshold: float = 0.0, target_error: float = 0.05,
        max_refine_depth: int = 3, max_samples_per_voxel: int = 32768,
        max_total_samples: int = 0,
        sampling_seed: int = 0x6A09E667F3BCC909, workers: int = 0,
        ray_grid: Tuple[int, int] = (4, 4),
        ray_directions: Sequence[str] = ("x", "y", "z"),
        ray_sampling: str = "grid", ray_samples: int = 16,
        ray_points: Optional[Sequence[Tuple[float, float]]] = None,
        fields: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Sample geometry on a structured rectilinear mesh.

        Result arrays are flat with X varying fastest. ``fields`` selects
        retained arrays; ``None`` retains every available result, including
        packed sampled material and concrete-cell fractions.
        """
        model = self._model
        model._ensure_sys()
        options = self._options(
            nx, ny, nz, bounds, x_nodes, y_nodes, z_nodes, "gmsh",
            void_material_id, auto_pad, sampling_mode, subsamples_per_axis,
            mixed_threshold, target_error, max_refine_depth,
            max_samples_per_voxel, max_total_samples, sampling_seed, workers,
            ray_grid, ray_directions, ray_sampling, ray_samples, ray_points)
        options["fields"] = _mesh_field_mask(fields, _MESH_RESULT_FIELDS, "result")
        return model._sys.mesh_sample_configured(options)

    def sample_adaptive(
        self, nx: int = 1, ny: int = 1, nz: int = 1,
        bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
        void_material_id: int = 0, auto_pad: float = 0.01, *,
        x_nodes: Optional[Sequence[float]] = None,
        y_nodes: Optional[Sequence[float]] = None,
        z_nodes: Optional[Sequence[float]] = None,
        sampling_mode: str = "adaptive", subsamples_per_axis: int = 2,
        mixed_threshold: float = 0.0, target_error: float = 0.05,
        max_refine_depth: int = 3, max_samples_per_voxel: int = 32768,
        max_total_samples: int = 0,
        sampling_seed: int = 0x6A09E667F3BCC909, workers: int = 0,
        ray_grid: Tuple[int, int] = (4, 4),
        ray_directions: Sequence[str] = ("x", "y", "z"),
        ray_sampling: str = "grid", ray_samples: int = 16,
        ray_points: Optional[Sequence[Tuple[float, float]]] = None,
        max_grid_depth: int = 4, max_cells: int = 1_000_000,
        refine_mixed: bool = True, refine_high_error: bool = True,
    ) -> Dict[str, Any]:
        """Build a nonconforming adaptive octree grid.

        The returned arrays contain both internal and leaf cells. Stable IDs are
        one-based; ``parent_ids == 0`` identifies roots and ``child_ids == 0``
        identifies absent children. Packed material and concrete-cell fractions
        are indexed by the same cell-array positions.
        """
        model = self._model
        model._ensure_sys()
        options = self._options(
            nx, ny, nz, bounds, x_nodes, y_nodes, z_nodes, "gmsh",
            void_material_id, auto_pad, sampling_mode, subsamples_per_axis,
            mixed_threshold, target_error, max_refine_depth,
            max_samples_per_voxel, max_total_samples, sampling_seed, workers,
            ray_grid, ray_directions, ray_sampling, ray_samples, ray_points)
        options.update(max_grid_depth=max_grid_depth, max_cells=max_cells,
                       refine_mixed=refine_mixed,
                       refine_high_error=refine_high_error)
        return model._sys.mesh_sample_adaptive(options)

    def export_adaptive(
        self, filename: Union[str, Path], nx: int = 1, ny: int = 1,
        nz: int = 1,
        bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
        format: str = "gmsh", void_material_id: int = 0,
        auto_pad: float = 0.01, *,
        x_nodes: Optional[Sequence[float]] = None,
        y_nodes: Optional[Sequence[float]] = None,
        z_nodes: Optional[Sequence[float]] = None,
        sampling_mode: str = "adaptive", subsamples_per_axis: int = 2,
        mixed_threshold: float = 0.0, target_error: float = 0.05,
        max_refine_depth: int = 3, max_samples_per_voxel: int = 32768,
        max_total_samples: int = 0,
        sampling_seed: int = 0x6A09E667F3BCC909, workers: int = 0,
        ray_grid: Tuple[int, int] = (4, 4),
        ray_directions: Sequence[str] = ("x", "y", "z"),
        ray_sampling: str = "grid", ray_samples: int = 16,
        ray_points: Optional[Sequence[Tuple[float, float]]] = None,
        max_grid_depth: int = 4, max_cells: int = 1_000_000,
        refine_mixed: bool = True, refine_high_error: bool = True,
    ) -> None:
        """Build and export adaptive leaf cells as an unstructured hex grid."""
        model = self._model
        model._ensure_sys()
        options = self._options(
            nx, ny, nz, bounds, x_nodes, y_nodes, z_nodes, format,
            void_material_id, auto_pad, sampling_mode, subsamples_per_axis,
            mixed_threshold, target_error, max_refine_depth,
            max_samples_per_voxel, max_total_samples, sampling_seed, workers,
            ray_grid, ray_directions, ray_sampling, ray_samples, ray_points)
        options.update(max_grid_depth=max_grid_depth, max_cells=max_cells,
                       refine_mixed=refine_mixed,
                       refine_high_error=refine_high_error)
        model._sys.mesh_export_adaptive(str(filename), options)


class IdApi:
    """ID renumbering and offset operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    @staticmethod
    def _positive_int(name, value):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value <= 0 or value > 2_147_483_647:
            raise ValueError(f"{name} must be between 1 and 2147483647")
        return value

    @staticmethod
    def _validate_offset(ids, offset):
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise TypeError("offset must be an integer")
        if any(not 1 <= value + offset <= 2_147_483_647 for value in ids):
            raise ValueError("offset would move an ID outside the positive int range")

    def renumber_cells(self, start_id=1):
        start_id = self._positive_int("start_id", start_id)
        self._model._ensure_sys()
        if start_id + self._model._sys.cell_count - 1 > 2_147_483_647:
            raise ValueError("renumbering would overflow the cell ID range")
        old_ids = [self._model._sys.get_cell_id(i)
                   for i in range(self._model._sys.cell_count)]
        result = self._model._sys.renumber_cells(start_id)
        new_ids = [self._model._sys.get_cell_id(i)
                   for i in range(self._model._sys.cell_count)]
        self._model._remap_cell_ids(dict(zip(old_ids, new_ids)))
        self._model._mark_geometry_changed()
        return result

    def renumber_surfaces(self, start_id=1):
        start_id = self._positive_int("start_id", start_id)
        self._model._ensure_sys()
        if start_id + self._model._sys.surface_count - 1 > 2_147_483_647:
            raise ValueError("renumbering would overflow the surface ID range")
        old_ids = list(self._model._sys.get_surface_ids())
        old_views = self._model.surfaces
        result = self._model._sys.renumber_surfaces(start_id)
        self._model._refresh_native_geometry_views()
        new_ids = list(self._model._sys.get_surface_ids())
        new_views = self._model.surfaces
        for old_id, new_id in zip(old_ids, new_ids):
            if old_id in old_views and new_id in new_views:
                object.__setattr__(new_views[new_id], 'name', old_views[old_id].name)
        self._model._mark_geometry_changed()
        return result

    def offset_cells(self, offset):
        self._model._ensure_sys()
        old_ids = [self._model._sys.get_cell_id(i)
                   for i in range(self._model._sys.cell_count)]
        self._validate_offset(old_ids, offset)
        self._model._sys.offset_cell_ids(offset)
        new_ids = [self._model._sys.get_cell_id(i)
                   for i in range(self._model._sys.cell_count)]
        self._model._remap_cell_ids(dict(zip(old_ids, new_ids)))
        self._model._mark_geometry_changed()

    def offset_surfaces(self, offset):
        self._model._ensure_sys()
        old_ids = list(self._model._sys.get_surface_ids())
        self._validate_offset(old_ids, offset)
        old_views = self._model.surfaces
        self._model._sys.offset_surface_ids(offset)
        self._model._refresh_native_geometry_views()
        new_views = self._model.surfaces
        for old_id in old_ids:
            new_id = old_id + offset
            if old_id in old_views and new_id in new_views:
                object.__setattr__(new_views[new_id], 'name', old_views[old_id].name)
        self._model._mark_geometry_changed()

    def offset_materials(self, offset):
        self._model._ensure_sys()
        count = self._model._sys.material_count()
        old_ids = [self._model._sys.material_get_id(i) for i in range(count)]
        mixture_count = self._model._sys.mixture_count()
        old_mixture_ids = [self._model._sys.mixture_get_id(i)
                           for i in range(mixture_count)]
        self._validate_offset(old_ids + old_mixture_ids, offset)
        self._model._sys.offset_material_ids(offset)
        new_ids = [self._model._sys.material_get_id(i) for i in range(count)]
        wrappers = self._model._materials
        rebuilt = {}
        for index, (old_id, new_id) in enumerate(zip(old_ids, new_ids)):
            material = wrappers.get(old_id)
            if material is not None:
                material._id = new_id
                material._index = index
                rebuilt[new_id] = material
        self._model._materials = rebuilt
        self._model._material_index_map = {
            material_id: index for index, material_id in enumerate(new_ids)
        }
        new_mixture_ids = [self._model._sys.mixture_get_id(i)
                           for i in range(mixture_count)]
        self._model._mixture_names = {
            new_id: self._model._mixture_names[old_id]
            for old_id, new_id in zip(old_mixture_ids, new_mixture_ids)
            if old_id in self._model._mixture_names
        }


class RepairApi:
    """Geometry cleanup and simplification operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    def flatten_universe(self, universe_id: int) -> None:
        self._model._ensure_sys()
        self._model._sys.flatten_universe(universe_id)
        self._model._refresh_native_geometry_views()
        self._model._mark_geometry_changed()

    def simplify(
        self,
        method: str = "symbolic",
        *,
        cells=None,
        universe=None,
        bounds: Optional[Mapping[Any, Sequence[float]]] = None,
        apply: bool = False,
        max_depth: int = 12,
        max_nodes: int = 250_000,
        max_patterns: int = 64,
        max_candidates: int = 256,
        workers: int = 0,
        max_parallel_scratch_bytes: int = 64 * 1024 * 1024,
    ) -> Union[Dict[str, Any], ModelSimplificationResult]:
        """Simplify model cell definitions.

        ``method="symbolic"`` retains the existing mutating algebraic pass.
        ``method="octree_proof"`` analyzes an ordered cell selection in
        parallel and defaults to a read-only dry run. Certified changes are
        installed as one native transaction when ``apply=True``.

        ``cells`` contains cell IDs or :class:`Cell` objects. ``universe``
        filters that selection by the cell-definition universe. ``bounds`` is
        an optional mapping from cell ID (or :class:`Cell`) to a caller-asserted
        complete proof domain.
        """
        self._model._ensure_sys()
        if method == "symbolic":
            if (cells is not None or universe is not None or bounds is not None
                    or apply):
                raise ValueError(
                    "selectors, bounds, and apply are only valid for "
                    "method='octree_proof'")
            result = self._model._sys.simplify_all_cells()
            self._model._refresh_native_geometry_views()
            self._model._mark_geometry_changed()
            return result
        if method != "octree_proof":
            raise ValueError("method must be 'symbolic' or 'octree_proof'")
        if not isinstance(apply, bool):
            raise TypeError("apply must be a bool")

        def integer_limit(name, value, *, positive=False):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < (1 if positive else 0):
                word = "positive" if positive else "non-negative"
                raise ValueError(f"{name} must be {word}")
            return value

        max_depth = integer_limit("max_depth", max_depth)
        max_nodes = integer_limit("max_nodes", max_nodes, positive=True)
        max_patterns = integer_limit("max_patterns", max_patterns)
        max_candidates = integer_limit(
            "max_candidates", max_candidates, positive=True)
        workers = integer_limit("workers", workers)
        max_parallel_scratch_bytes = integer_limit(
            "max_parallel_scratch_bytes", max_parallel_scratch_bytes)

        if universe is not None:
            if isinstance(universe, bool):
                raise TypeError("universe must be an integer ID or Universe")
            if not isinstance(universe, int) and hasattr(universe, "id"):
                universe = universe.id
            if not isinstance(universe, int) or isinstance(universe, bool):
                raise TypeError("universe must be an integer ID or Universe")

        if cells is None:
            selected = list(self._model.cells)
        else:
            if isinstance(cells, (Cell, int)) and not isinstance(cells, bool):
                cells = [cells]
            elif isinstance(cells, (str, bytes)):
                raise TypeError("cells must contain cell IDs or Cell objects")
            try:
                requested = list(cells)
            except TypeError as exc:
                raise TypeError(
                    "cells must contain cell IDs or Cell objects") from exc
            selected = []
            for item in requested:
                if isinstance(item, Cell):
                    if item._model is not self._model:
                        raise ValueError("selected Cell belongs to another model")
                    cell = item
                elif isinstance(item, int) and not isinstance(item, bool):
                    cell = self._model.get_cell(item)
                else:
                    raise TypeError(
                        "cells must contain cell IDs or Cell objects")
                selected.append(cell)

        snapshots = []
        seen_indices = set()
        for cell in selected:
            info = cell._get_info()
            if universe is not None and info["universe_id"] != universe:
                continue
            if cell._index in seen_indices:
                raise ValueError(f"cell {info['cell_id']} was selected twice")
            seen_indices.add(cell._index)
            snapshots.append((cell, dict(info)))

        if bounds is not None and not isinstance(bounds, Mapping):
            raise TypeError("bounds must be a mapping from cell IDs to boxes")
        bounds_by_id = {}
        for key, box in (bounds or {}).items():
            if isinstance(key, Cell):
                if key._model is not self._model:
                    raise ValueError("bounds Cell belongs to another model")
                cell_id = key.id
            elif isinstance(key, int) and not isinstance(key, bool):
                cell_id = key
            else:
                raise TypeError("bounds keys must be cell IDs or Cell objects")
            if cell_id in bounds_by_id:
                raise ValueError(f"duplicate bounds for cell {cell_id}")
            if isinstance(box, (str, bytes)):
                raise TypeError("each bounds value must contain six real numbers")
            try:
                normalized = tuple(box)
            except TypeError as exc:
                raise TypeError(
                    "each bounds value must contain six real numbers") from exc
            if len(normalized) != 6:
                raise ValueError("each bounds value must contain six values")
            values = []
            for value in normalized:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError("bounds values must be real numbers")
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError("bounds values must be finite")
                values.append(value)
            normalized = tuple(values)
            if not (normalized[0] < normalized[1]
                    and normalized[2] < normalized[3]
                    and normalized[4] < normalized[5]):
                raise ValueError("each bounds minimum must be less than its maximum")
            bounds_by_id[cell_id] = normalized
        selected_ids = {info["cell_id"] for _, info in snapshots}
        unused_bounds = set(bounds_by_id) - selected_ids
        if unused_bounds:
            raise ValueError(
                f"bounds supplied for unselected cells: {sorted(unused_bounds)}")

        raw = self._model._sys.simplify_cells_proven(
            [cell._index for cell, _ in snapshots],
            bounds=[bounds_by_id.get(info["cell_id"])
                    for _, info in snapshots],
            apply=apply,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_patterns=max_patterns,
            max_candidates=max_candidates,
            workers=workers,
            max_parallel_scratch_bytes=max_parallel_scratch_bytes,
        )
        receipts = []
        for (cell, info), item in zip(snapshots, raw["results"]):
            witness = item["witness"]
            receipt = CellSimplificationResult(
                cell_id=info["cell_id"],
                universe_id=info["universe_id"],
                method="octree_proof",
                changed=bool(item["changed"]),
                applied=bool(item["applied"]),
                proven_empty=bool(item["proven_empty"]),
                complete=bool(item["complete"]),
                root_node=item["root_node"],
                bounds=tuple(item["bounds"]),
                bounds_source=item["bounds_source"],
                bounds_verified=bool(item["bounds_verified"]),
                bounds_assumption=item["bounds_assumption"],
                last_limit=item["last_limit"],
                witness=None if witness is None else tuple(witness),
                requested_workers=item["requested_workers"],
                actual_workers=item["actual_workers"],
                frontier_task_count=item["frontier_task_count"],
                stats=dict(item["stats"]),
            )
            receipts.append(receipt)
            if receipt.applied:
                from .io import _ImportedRegion
                self._model._regions[info["cell_id"]] = _ImportedRegion(
                    self._model._sys, receipt.root_node)
                cell._invalidate_cache()
        summary = raw["summary"]
        if summary["applied_cells"]:
            self._model._mark_geometry_changed()
        return ModelSimplificationResult(
            method="octree_proof",
            changed=summary["changed_cells"] > 0,
            applied=summary["applied_cells"] > 0,
            complete=summary["inconclusive_cells"] == 0,
            selected_cells=summary["selected_cells"],
            changed_cells=summary["changed_cells"],
            applied_cells=summary["applied_cells"],
            proven_empty_cells=summary["proven_empty_cells"],
            complete_cells=summary["complete_cells"],
            inconclusive_cells=summary["inconclusive_cells"],
            requested_workers=summary["requested_workers"],
            actual_workers=summary["actual_workers"],
            parallel_batch_count=summary["parallel_batch_count"],
            reserved_parallel_scratch_bytes=(
                summary["reserved_parallel_scratch_bytes"]),
            cells=tuple(receipts),
        )

    def split_union_cells(self):
        self._model._ensure_sys()
        result = self._model._sys.split_union_cells()
        self._model._refresh_native_geometry_views()
        self._model._mark_geometry_changed()
        return result

    def expand_macrobodies(self):
        self._model._ensure_sys()
        result = self._model._sys.expand_macrobodies()
        self._model._refresh_native_geometry_views()
        self._model._mark_geometry_changed()
        return result

    def tighten_bboxes(self, tolerance=1.0):
        self._model._ensure_sys()
        result = self._model._sys.tighten_all_bboxes(tolerance)
        self._model._mark_geometry_changed()
        return result

    def tighten_cell_bbox(self, cell_id, tolerance=1.0):
        self._model._ensure_sys()
        idx = self._model._sys.cell_find(cell_id)
        if idx is None:
            raise KeyError(f"Cell {cell_id} not found")
        result = self._model._sys.tighten_cell_bbox(idx, tolerance)
        self._model._mark_geometry_changed()
        return result

    def tighten_bbox_numerical(self, cell_id: int) -> None:
        self._model._ensure_sys()
        idx = self._model._sys.cell_find(cell_id)
        if idx is None:
            raise KeyError(f"Cell {cell_id} not found")
        self._model._sys.tighten_cell_bbox_numerical(idx)
        self._model._mark_geometry_changed()


class VoidApi:
    """Void generation operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    def generate(self,
                 bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
                 max_depth: int = 8,
                 min_size: float = 0.1,
                 probes_per_axis: int = 3,
                 region: Optional['Region'] = None,
                 workers: int = 0,
                 max_parallel_scratch_bytes: int = 64 * 1024 * 1024,
                 ) -> 'VoidResult':
        """Find empty space using deterministic, bounded octree decomposition.

        ``workers=0`` requests the parallel backend maximum and ``workers=1``
        forces serial classification. A zero parallel scratch budget also
        selects the serial path. Candidate ordering and CSG materialization
        remain serial so generated surface and cell IDs are deterministic.

        Do not mutate this model from another thread while generation runs.
        """
        if _alea is None:
            raise RuntimeError("C extension not available")
        if isinstance(workers, bool) or not isinstance(workers, int):
            raise TypeError("workers must be an integer")
        if workers < 0:
            raise ValueError("workers must be non-negative")
        if (isinstance(max_parallel_scratch_bytes, bool) or
                not isinstance(max_parallel_scratch_bytes, int)):
            raise TypeError("max_parallel_scratch_bytes must be an integer")
        if max_parallel_scratch_bytes < 0:
            raise ValueError("max_parallel_scratch_bytes must be non-negative")
        model = self._model
        model._ensure_sys()

        if bounds is not None and region is not None:
            raise ValueError("bounds and region are mutually exclusive")

        bounds_region = None
        if region is not None:
            from .geometry import Region
            if not isinstance(region, Region):
                raise TypeError("region must be a geometry Region")
            bounds_region = region._to_csg(model)

        c_result = _alea.generate_void(
            model._sys,
            bounds=bounds,
            max_depth=max_depth,
            min_size=min_size,
            probes_per_axis=probes_per_axis,
            bounds_region=bounds_region,
            workers=workers,
            max_parallel_scratch_bytes=max_parallel_scratch_bytes,
        )
        return VoidResult(model, c_result)

    def add(self, voids: 'VoidResult') -> int:
        """Commit generated void regions as material-0 cells."""
        model = self._model
        model._ensure_sys()
        if not isinstance(voids, VoidResult):
            raise TypeError("add() expects a VoidResult")
        if voids._model is not model:
            raise ValueError("VoidResult belongs to a different Model")
        added = voids._c_result.add_cells()
        if added:
            model._refresh_native_geometry_views()
            model._mark_geometry_changed()
        return added

    def add_graveyard(self, voids: 'VoidResult') -> int:
        """Add a graveyard cell enclosing generated void bounds."""
        model = self._model
        model._ensure_sys()
        if not isinstance(voids, VoidResult):
            raise TypeError("add_graveyard() expects a VoidResult")
        if voids._model is not model:
            raise ValueError("VoidResult belongs to a different Model")
        added = voids._c_result.add_graveyard()
        if added:
            model._refresh_native_geometry_views()
            model._mark_geometry_changed()
        return added


class ValidationResult:
    """Structured result of a geometry validation run.

    Thin, Matplotlib-free wrapper over the raw dict returned by the C
    validator. The raw dict is preserved on :attr:`data`; the wrapper only
    adds convenience accessors. Error entries are plain dicts with keys such as
    ``type``, ``previous_cell_id``, ``found_cell_id``,
    ``expected_neighbor_cell_id``, ``surface_id``, ``crossing_point``,
    ``sample_point``, ``direction``, ``universe_depth``, and the native
    ``cause``/``cause_id`` when a sample is incomplete.
    """

    #: Error type names emitted by the validator, in enum order.
    ERROR_TYPES = (
        "undefined_after_crossing",
        "overlap_after_crossing",
        "non_adjacent_transition",
        "missing_neighbor",
        "ambiguous_boundary",
        "interior_gap",
        "incomplete_ray",
        "incomplete_slice_sample",
    )

    def __init__(self, data: Dict[str, Any]):
        self.data = data

    @property
    def errors(self) -> List[Dict[str, Any]]:
        """List of error dicts."""
        return self.data.get("errors", [])

    @property
    def truncated(self) -> bool:
        """True if collection stopped at ``max_errors`` before completion."""
        return bool(self.data.get("truncated", False))

    @property
    def incomplete(self) -> bool:
        """True when any requested validation sample could not finish."""
        if (self.truncated or self.data.get("sample_limited_curves", 0) or
                self.data.get("incomplete_rays", 0) or
                self.data.get("incomplete_slice_samples", 0)):
            return True
        if ("incomplete_rays" in self.data and
                "incomplete_slice_samples" in self.data):
            return False
        return any(error.get("type") in
                   {"incomplete_ray", "incomplete_slice_sample"}
                   for error in self.errors)

    @property
    def stats(self) -> Dict[str, Any]:
        """Run counters (crossings checked, adjacency hits, exact queries, ...)."""
        return {k: v for k, v in self.data.items() if k != "errors"}

    @property
    def summary(self) -> Dict[str, int]:
        """Count of errors per type plus a ``total`` entry."""
        out: Dict[str, int] = {}
        for err in self.errors:
            name = err.get("type", "unknown")
            out[name] = out.get(name, 0) + 1
        out["total"] = len(self.errors)
        return out

    def filter(self, type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return errors, optionally restricted to a single ``type`` name."""
        if type is None:
            return list(self.errors)
        return [e for e in self.errors if e.get("type") == type]

    def by_type(self) -> Dict[str, List[Dict[str, Any]]]:
        """Group errors into ``{type_name: [errors]}``."""
        out: Dict[str, List[Dict[str, Any]]] = {}
        for err in self.errors:
            out.setdefault(err.get("type", "unknown"), []).append(err)
        return out

    @staticmethod
    def _component_classification(error: Dict[str, Any]) -> Tuple[str, Optional[str], str]:
        """Map one raw validator event to stable component semantics.

        A boundary sample is evidence, not by itself a finite-extent verdict.
        Adjacency disagreements remain topology evidence until a local
        ownership query confirms a gap or overlap away from the boundary.
        """
        event_type = error.get("type", "unknown")
        if event_type == "overlap_after_crossing":
            return "overlap", None, "boundary_sample"
        if event_type in ("undefined_after_crossing", "interior_gap"):
            return "gap", "unowned", "boundary_sample"
        if event_type in ("incomplete_ray", "incomplete_slice_sample"):
            return "inconclusive", event_type, "inconclusive"
        if event_type == "ambiguous_boundary":
            subtype = ("viewport_edge" if "viewport_edge" in
                       error.get("flag_names", ()) else "boundary")
            return "inconclusive", subtype, "inconclusive"
        return "inconclusive", event_type, "topology_evidence"

    @staticmethod
    def _component_signature(error: Dict[str, Any]) -> Tuple[Any, ...]:
        category, subtype, _ = ValidationResult._component_classification(error)
        event_type = error.get("type", "unknown")
        owners = tuple(sorted(cell_id for cell_id in (
            error.get("previous_cell_id", -1),
            error.get("found_cell_id", -1),
            error.get("secondary_cell_id", -1),
        ) if isinstance(cell_id, int) and cell_id >= 0))
        expected = (error.get("expected_neighbor_cell_id", -1)
                    if event_type in ("non_adjacent_transition", "missing_neighbor")
                    else -1)
        return category, subtype, error.get("primitive_id"), owners, expected

    @staticmethod
    def _component_sort_key(component: Dict[str, Any]) -> Tuple[Any, ...]:
        """Stable presentation order: verdict evidence before topology noise."""
        evidence_rank = {
            "confirmed_extent": 0,
            "confirmed_point": 1,
            "boundary_sample": 2,
            "topology_evidence": 3,
            "inconclusive": 4,
        }.get(component["evidence_level"], 5)
        category_rank = {"gap": 0, "overlap": 0, "inconclusive": 1}.get(
            component["category"], 2)
        return (evidence_rank, category_rank, -component["sample_count"],
                component["primitive_id"] if component["primitive_id"] is not None else -1,
                tuple(component["owner_cell_ids"]), component["subtype"] or "")

    def component_report(self, *, max_components: Optional[int] = None) -> Dict[str, Any]:
        """Cluster raw events and publish a bounded, ranked component report.

        ``max_components`` limits only the presentation payload: all raw
        samples already collected by the validator remain available in
        :attr:`errors`. The report explicitly says how many causal components
        were omitted, so a bounded interactive result cannot be mistaken for a
        clean scan.
        """
        if max_components is not None:
            if not isinstance(max_components, int) or max_components < 0:
                raise ValueError("max_components must be a non-negative integer or None")

        validation_incomplete = self.incomplete
        grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for error in self.errors:
            grouped.setdefault(self._component_signature(error), []).append(error)

        components: List[Dict[str, Any]] = []
        for signature in sorted(grouped, key=repr):
            errors = grouped[signature]
            category, subtype, evidence_level = self._component_classification(errors[0])
            points = [error.get("crossing_point", (0.0, 0.0, 0.0))
                      for error in errors]
            names = sorted({error.get("type", "unknown") for error in errors})
            representative = min(
                errors,
                key=lambda error: (
                    "viewport_edge" in error.get("flag_names", ()),
                    -abs(float(error.get("offset", 0.0))),
                    tuple(error.get("crossing_point", (0.0, 0.0, 0.0))),
                    error.get("type", "unknown"),
                ))
            components.append({
                "category": category,
                "subtype": subtype,
                "evidence_level": evidence_level,
                "primitive_id": errors[0].get("primitive_id"),
                "surface_ids": sorted({error.get("surface_id", -1)
                                       for error in errors
                                       if error.get("surface_id", -1) >= 0}),
                "owner_cell_ids": list(signature[3]),
                "expected_neighbor_cell_id": signature[4],
                "sample_count": len(errors),
                "error_type_counts": {
                    name: sum(error.get("type") == name for error in errors)
                    for name in names
                },
                "validation_incomplete": validation_incomplete,
                "validation_sample_limited_curves": self.data.get(
                    "sample_limited_curves", 0),
                "world_bounds": tuple(
                    value for axis in range(3)
                    for value in (min(point[axis] for point in points),
                                  max(point[axis] for point in points))
                ),
                "representative": dict(representative),
            })
        components.sort(key=self._component_sort_key)
        for rank, component in enumerate(components, start=1):
            component["rank"] = rank

        total = len(components)
        published = components if max_components is None else components[:max_components]
        return {
            "components": published,
            "component_count": total,
            "published_component_count": len(published),
            "omitted_component_count": total - len(published),
            "raw_sample_count": len(self.errors),
            "truncated": self.truncated,
            "sample_limited_curves": self.data.get("sample_limited_curves", 0),
            "incomplete": validation_incomplete,
        }

    def components(self, *, max_components: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return deterministically ranked, optionally bounded components.

        Use :meth:`component_report` when callers must distinguish a bounded
        publication from a clean result.
        """
        return self.component_report(max_components=max_components)["components"]

    def __len__(self) -> int:
        return len(self.errors)

    def __bool__(self) -> bool:
        return len(self.errors) > 0

    def __iter__(self):
        return iter(self.errors)

    def __repr__(self) -> str:
        parts = [f"{name}={count}" for name, count in self.summary.items()
                 if name != "total" and count]
        body = ", ".join(parts) if parts else "no errors"
        suffix = ", incomplete" if self.incomplete else ""
        return f"<ValidationResult {len(self.errors)} errors ({body}){suffix}>"


class RayCoverageResult:
    """Complete ownership coverage for a batch of rays.

    Unlike tracing, which reports the one owner it selects for each interval,
    this reports *every* concrete owner occurrence claiming each elementary
    interval. That is what makes gaps and overlaps visible: a tracer resolves
    to a single self-consistent interpretation and cannot see that two cells
    both claimed the space, or that none did.

    The data is input-order CSR held on :attr:`data` as NumPy arrays:
    ``row_offsets`` indexes rows into intervals, ``owner_offsets`` indexes
    intervals into owner records.
    """

    #: Interval classifications, in native enum order.
    KINDS = (
        "unique",
        "gap",
        "allowed_exterior",
        "overlap",
        "undefined_fill",
        "unresolved",
        "truncated",
    )

    #: Kinds that are geometry findings rather than valid ownership.
    FINDING_KINDS = ("gap", "overlap", "undefined_fill")

    #: High-level diagnostic classification derived from the native interval
    #: kind.  Native ``undefined_fill`` remains an ABI-visible interval kind,
    #: but spatially it is a gap: a container was reached and no terminal child
    #: owner could be resolved.  ``unresolved`` and ``truncated`` deliberately
    #: remain inconclusive rather than being promoted to geometry findings.
    _FINDING_CLASSIFICATIONS = {
        "gap": ("gap", "unowned", "confirmed_extent"),
        "undefined_fill": ("gap", "undefined_fill", "confirmed_extent"),
        "overlap": ("overlap", None, "confirmed_extent"),
        "unresolved": ("inconclusive", "unresolved", "inconclusive"),
        "truncated": ("inconclusive", "truncated", "inconclusive"),
    }

    #: Owner record fields, keyed by their name in a finding's owner dict.
    _OWNER_FIELDS = {
        "cell_id": "owner_cell_ids",
        "material_id": "owner_material_ids",
        "universe_id": "owner_universe_ids",
        "fill_universe": "owner_fill_universes",
        "depth": "owner_depths",
        "occurrence_key": "owner_occurrence_keys",
        "parent_occurrence_key": "owner_parent_occurrence_keys",
        "resolution_flags": "owner_resolution_flags",
    }

    def __init__(self, data: Dict[str, Any]):
        self.data = data

    def __getattr__(self, name: str) -> Any:
        try:
            return self.data[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def row_count(self) -> int:
        return int(self.data["row_count"])

    @property
    def interval_count(self) -> int:
        return int(self.data["interval_count"])

    @property
    def owner_count(self) -> int:
        return int(self.data["owner_count"])

    @property
    def converged(self) -> bool:
        """False when adaptive refinement stopped at a depth/row/spacing limit.

        A False result is still a valid sample, but it must not be reported as
        having sampled the rays to the requested criteria.
        """
        return self.data.get("refinement_status_name") == "complete"

    def kind_names(self) -> List[str]:
        """Classification name for every published interval."""
        return [self.KINDS[k] if k < len(self.KINDS) else "unknown"
                for k in self.data["kinds"]]

    def row_slice(self, row: int) -> slice:
        """Interval indices belonging to ``row``."""
        if row < 0 or row >= self.row_count:
            raise IndexError("coverage row index out of range")
        offsets = self.data["row_offsets"]
        return slice(int(offsets[row]), int(offsets[row + 1]))

    def owner_slice(self, interval: int) -> slice:
        """Owner-record indices claiming ``interval``.

        For a ``truncated`` interval this is the retained prefix; the complete
        count is unknown, and ``owner_count_lower_bounds[interval]`` is the
        minimum known number of claimants.
        """
        if interval < 0 or interval >= self.interval_count:
            raise IndexError("coverage interval index out of range")
        offsets = self.data["owner_offsets"]
        return slice(int(offsets[interval]), int(offsets[interval + 1]))

    def owners(self, interval: int) -> List[Dict[str, int]]:
        """Concrete owner occurrences claiming ``interval``.

        Occurrence keys, not cell IDs, are owner identity: a cell placed twice
        by a lattice appears as two distinct owners with the same cell ID.
        """
        span = self.owner_slice(interval)
        return [{name: int(self.data[key][index]) for name, key in self._OWNER_FIELDS.items()}
                for index in range(span.start, span.stop)]

    @classmethod
    def _finding_classification(cls, kind: str) -> tuple[str, Optional[str], str]:
        """Return ``(category, subtype, evidence_level)`` for an interval.

        The exact coverage sweep proves the published open interval's owner
        classification, hence gap and overlap intervals are
        ``confirmed_extent``.  This does not claim that a finite collection of
        rays validates the whole model; it only describes this interval.
        """
        return cls._FINDING_CLASSIFICATIONS.get(
            kind, ("inconclusive", "unknown", "inconclusive"))

    def findings(self, *, include_unresolved: bool = True) -> List[Dict[str, Any]]:
        """Intervals that are not cleanly owned, with their claimants.

        ``unique`` and ``allowed_exterior`` intervals are valid coverage and are
        never returned. ``unresolved`` and ``truncated`` are not findings either
        — coverage could not be established there — but they do prevent a clean
        verdict, so they are included unless ``include_unresolved`` is False.
        """
        names = self.kind_names()
        row_offsets = self.data["row_offsets"]
        reported = set(self.FINDING_KINDS)
        if include_unresolved:
            reported |= {"unresolved", "truncated"}
        out: List[Dict[str, Any]] = []
        for row in range(self.row_count):
            for interval in range(int(row_offsets[row]), int(row_offsets[row + 1])):
                if names[interval] not in reported:
                    continue
                kind = names[interval]
                category, subtype, evidence_level = self._finding_classification(kind)
                out.append({
                    "row": row,
                    "kind": kind,
                    "category": category,
                    "subtype": subtype,
                    "evidence_level": evidence_level,
                    "t_enter": float(self.data["t_enter"][interval]),
                    "t_exit": float(self.data["t_exit"][interval]),
                    "owner_count_lower_bound":
                        int(self.data["owner_count_lower_bounds"][interval]),
                    "owners": self.owners(interval),
                })
        return out

    def summary(self) -> Dict[str, int]:
        """Interval count per classification name."""
        out: Dict[str, int] = {}
        for name in self.kind_names():
            out[name] = out.get(name, 0) + 1
        return out

    def __bool__(self) -> bool:
        return bool(self.findings(include_unresolved=False))

    def __repr__(self) -> str:
        body = ", ".join(f"{name}={count}" for name, count in self.summary().items())
        suffix = "" if self.converged else ", refinement " + self.data.get(
            "refinement_status_name", "unknown")
        return (f"<RayCoverageResult {self.row_count} rows, "
                f"{self.interval_count} intervals ({body}){suffix}>")


class _FullViewTilePlan(Sequence[Dict[str, Any]]):
    """Implicit centre-out partition of a slice viewport into bounded pages."""

    def __init__(self, bounds: Tuple[float, float, float, float],
                 max_tile_span: float):
        self.bounds = bounds
        u_min, u_max, v_min, v_max = bounds
        self.u_count = max(1, int(math.ceil((u_max - u_min) / max_tile_span)))
        self.v_count = max(1, int(math.ceil((v_max - v_min) / max_tile_span)))
        self.u_step = (u_max - u_min) / self.u_count
        self.v_step = (v_max - v_min) / self.v_count

    def __len__(self) -> int:
        return self.u_count * self.v_count

    def _tile(self, index: int) -> Dict[str, Any]:
        count = len(self)
        if index < 0:
            index += count
        if not 0 <= index < count:
            raise IndexError(index)
        u_rank = index % self.u_count
        v_rank = index // self.u_count
        u_index = _center_out_grid_index(u_rank, self.u_count)
        v_index = _center_out_grid_index(v_rank, self.v_count)
        u_min, u_max, v_min, v_max = self.bounds
        lo = (u_min + u_index * self.u_step,
              v_min + v_index * self.v_step)
        hi = (u_max if u_index + 1 == self.u_count else lo[0] + self.u_step,
              v_max if v_index + 1 == self.v_count else lo[1] + self.v_step)
        return {
            "uv_min": lo,
            "uv_max": hi,
            "sources": [{"kind": "full_view", "index": index,
                         "seed_finding_indices": []}],
            "subdivision_depth": 0,
            "parent_tile_index": None,
            "base_tile_index": index,
            "base_grid_index": v_index * self.u_count + u_index,
        }

    @overload
    def __getitem__(self, index: int) -> Dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> List[Dict[str, Any]]: ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._tile(item)
                    for item in range(*index.indices(len(self)))]
        return self._tile(index)


def _center_out_grid_index(rank: int, count: int) -> int:
    """Map an ordinal to an alternating index around the lower centre."""
    centre = (count - 1) // 2
    if rank == 0:
        return centre
    distance = (rank + 1) // 2
    return centre + distance if rank % 2 else centre - distance


_REFINABLE_ARRANGEMENT_STOP_REASONS = frozenset({
    "max_critical_tile_sources",
    "max_critical_tiles",
    "max_critical_scratch_bytes",
    "max_output_bytes",
    "max_curves_per_tile",
    "max_critical_points",
    "max_critical_probes",
    "max_critical_findings",
    "max_curve_pairs",
    "max_critical_sector_witnesses",
    "numerical_unresolved",
})


def _subdivide_arrangement_tile(tile: Mapping[str, Any], *,
                                min_tile_span: float,
                                parent_tile_index: int
                                ) -> List[Dict[str, Any]]:
    """Split a page on every axis that can remain above the minimum span."""
    u_min, v_min = map(float, tile["uv_min"])
    u_max, v_max = map(float, tile["uv_max"])
    split_u = min_tile_span == 0.0 or 0.5 * (u_max - u_min) >= min_tile_span
    split_v = min_tile_span == 0.0 or 0.5 * (v_max - v_min) >= min_tile_span
    if not split_u and not split_v:
        return []
    u_edges = (u_min, 0.5 * (u_min + u_max), u_max) if split_u else (
        u_min, u_max)
    v_edges = (v_min, 0.5 * (v_min + v_max), v_max) if split_v else (
        v_min, v_max)
    depth = int(tile.get("subdivision_depth", 0)) + 1
    children = []
    for v_index in range(len(v_edges) - 1):
        for u_index in range(len(u_edges) - 1):
            children.append({
                "uv_min": (u_edges[u_index], v_edges[v_index]),
                "uv_max": (u_edges[u_index + 1], v_edges[v_index + 1]),
                "sources": [{"kind": "full_view", "index": -1,
                             "seed_finding_indices": []}],
                "subdivision_depth": depth,
                "parent_tile_index": parent_tile_index,
            })
    return children


def _copy_arrangement_tile(tile: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and detach a pending page restored from a result receipt."""
    try:
        uv_min = tuple(map(float, tile["uv_min"]))
        uv_max = tuple(map(float, tile["uv_max"]))
        depth = int(tile.get("subdivision_depth", 0))
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid pending arrangement tile") from None
    if (len(uv_min) != 2 or len(uv_max) != 2 or
            not all(map(math.isfinite, uv_min + uv_max)) or
            uv_min[0] >= uv_max[0] or uv_min[1] >= uv_max[1] or depth < 0):
        raise ValueError("invalid pending arrangement tile")
    return {
        "uv_min": uv_min,
        "uv_max": uv_max,
        "sources": [dict(source) for source in tile.get("sources", ())],
        "subdivision_depth": depth,
        "parent_tile_index": tile.get("parent_tile_index"),
        **({"base_tile_index": int(tile["base_tile_index"])}
           if tile.get("base_tile_index") is not None else {}),
    }


class AnalysisApi:
    """Diagnostics and analysis operations for a model."""

    #: Adaptive refinement probe signals for :meth:`ray_coverage`.
    REFINE_SIGNATURE = 1 << 0
    REFINE_DISPLACEMENT = 1 << 1
    REFINE_DENSITY = 1 << 2
    REFINE_FINDING = 1 << 3

    #: Transition-screen refinement signals for
    #: :meth:`screen_slice_transitions`.
    TRANSITION_REFINE_SIGNATURE = 1 << 0
    TRANSITION_REFINE_FINDING = 1 << 1

    def __init__(self, model: 'Model'):
        self._model = model

    def slice_error_scan(
            self, *, required_bounds,
            view_bounds=None, axis=None, value=None,
            origin=None, normal=None, up=None,
            tile_columns=1, tile_rows=1, options=None,
            max_index_bytes=0, max_pages=4096,
            max_retained_records=20000, workers=0,
            max_parallel_scratch_bytes=0, filter_boundary_overlaps=False):
        """Open a reusable native query over an explicit required U/V domain.

        Each page is independently classified. The returned scan retains page
        receipts and bounded presentation records for progressive consumers.
        ``options["critical_relative_distance_tolerance"]`` records nearby
        candidate crossings below its relative threshold. Its native default
        is 1e-6. Proximity does not reject a representable thin region and is
        independent of primitive deduplication. The transport crossing policy
        planned for this setting is not yet implemented.
        ``filter_boundary_overlaps=True`` applies libalea's exact-grid
        boundary-ambiguity filter to overlap point witnesses. Native receipts
        remain intact; excluded points are annotated in the retained report.
        """
        from .slice_errors import SliceErrorScan

        if axis is not None:
            if origin is not None or normal is not None or up is not None:
                raise ValueError("choose an axis or an arbitrary slice plane")
            if axis not in ("x", "y", "z") or value is None:
                raise ValueError("axis must be x, y, or z with a value")
            origin, normal, up = self._axis_plane(axis, float(value))
        elif origin is None or normal is None:
            raise ValueError("origin and normal are required for an arbitrary plane")
        elif up is None:
            up = (0.0, 0.0, 1.0)
        self._model._ensure_query_caches()
        return SliceErrorScan(
            self._model._sys, origin, normal, up,
            view_bounds if view_bounds is not None else required_bounds,
            required_bounds, tile_columns=tile_columns, tile_rows=tile_rows,
            options=options, max_index_bytes=max_index_bytes,
            max_pages=max_pages,
            max_retained_records=max_retained_records,
            workers=workers,
            max_parallel_scratch_bytes=max_parallel_scratch_bytes,
            filter_boundary_overlaps=filter_boundary_overlaps)

    def coverage_grid(
            self, *, axis: Optional[str] = None,
            value: Optional[float] = None,
            origin: Optional[Tuple[float, float, float]] = None,
            normal: Optional[Tuple[float, float, float]] = None,
            up: Optional[Tuple[float, float, float]] = None,
            bounds: Optional[Tuple[float, float, float, float]] = None,
            resolution: Tuple[int, int] = (1000, 1000),
            universe_depth: int = -1) -> Dict[str, Any]:
        """Return a fast, provisional slice-coverage raster.

        The result supplies candidate evidence to
        :meth:`SliceApi.refine_tile_coverage`; it is not a clean-geometry
        verdict by itself.
        """
        return self._model.slice._grid_impl(
            axis=axis, value=value, origin=origin, normal=normal, up=up,
            bounds=bounds, resolution=resolution,
            universe_depth=universe_depth, error_mode="fast")

    def exact_coverage_grid(
            self, *, axis: Optional[str] = None,
            value: Optional[float] = None,
            origin: Optional[Tuple[float, float, float]] = None,
            normal: Optional[Tuple[float, float, float]] = None,
            up: Optional[Tuple[float, float, float]] = None,
            bounds: Optional[Tuple[float, float, float, float]] = None,
            resolution: Tuple[int, int] = (1000, 1000),
            universe_depth: int = -1) -> Dict[str, Any]:
        """Return the explicit exact-coverage raster diagnostic.

        Prefer the bounded ``coverage_grid`` → ``refine_tile_coverage``
        pipeline for large or interactive views.
        """
        return self._model.slice._grid_impl(
            axis=axis, value=value, origin=origin, normal=normal, up=up,
            bounds=bounds, resolution=resolution,
            universe_depth=universe_depth, error_mode="full")

    @staticmethod
    def _decorate_transition_result(result: Dict[str, Any]) -> Dict[str, Any]:
        """Add stable public classifications to one native transition result."""
        kind = result["kind"]
        if kind == "valid":
            category, subtype, evidence = "valid", None, "exact_adjacency"
        elif kind == "gap":
            category, subtype, evidence = "gap", "unowned_after", "complete_coverage"
        elif kind == "overlap":
            category, subtype, evidence = "overlap", None, "complete_coverage"
        elif kind == "undefined_fill":
            category, subtype, evidence = "gap", "undefined_fill", "complete_coverage"
        elif kind in {"missing_neighbor", "non_adjacent_transition",
                      "surface_chain_corner", "ambiguous_neighbor"}:
            category, subtype, evidence = "transition", kind, (
                "surface_chain" if kind == "surface_chain_corner"
                else "adjacency_plus_coverage")
        else:
            category, subtype, evidence = "inconclusive", kind, "inconclusive"

        flags = int(result["flags"])
        result.update(
            category=category,
            subtype=subtype,
            evidence_level=evidence,
            stable=bool(flags & (1 << 5)),
            complete=kind not in {"ambiguous_boundary", "unresolved", "truncated"},
            current_before_contains=bool(flags & (1 << 0)),
            current_after_contains=bool(flags & (1 << 1)),
            used_coverage_fallback=bool(flags & (1 << 2)),
            primary_missing=bool(flags & (1 << 3)),
            tied_surface_connects=bool(flags & (1 << 4)),
            candidate_evidence_truncated=bool(flags & (1 << 6)),
            owner_evidence_truncated=bool(flags & (1 << 7)),
        )
        role_names = (
            (1 << 0, "source"), (1 << 1, "primary"),
            (1 << 2, "connecting"))
        for piece in result.get("boundary_pieces", ()):
            # Older pyalea builds have no scope field. These are retained
            # curves near a witness, never classified defect intervals.
            piece.setdefault("evidence_scope", "context")
            piece["roles"] = tuple(
                name for flag, name in role_names
                if int(piece.get("role_flags", 0)) & flag)
        return result

    def coverage_at(self, x: float, y: float, z: float, *,
                    universe_depth: int = -1, max_hits: int = 256) -> Dict[str, Any]:
        """Classify complete ownership at one world-space point.

        Unlike :meth:`Model.cell_at`, this preserves competing hierarchy
        branches. ``owners`` are projected to an explicit ``universe_depth``;
        with ``-1``, they are the terminal leaves of every occurrence branch.
        ``hits`` retains the complete parent/child evidence returned by the
        native resolver.
        """
        return self._coverage_at(
            x, y, z, starting_universe=0,
            universe_depth=universe_depth, max_hits=max_hits)

    def _coverage_at(self, x: float, y: float, z: float, *,
                     starting_universe: int,
                     universe_depth: int = -1,
                     max_hits: int = 256) -> Dict[str, Any]:
        model = self._model
        if isinstance(max_hits, bool) or not isinstance(max_hits, int):
            raise TypeError("max_hits must be an integer")
        model._ensure_query_caches()
        coverage = model._sys.find_all_cells_coverage(
            float(x), float(y), float(z), max_hits=max_hits,
            universe_id=int(starting_universe),
            universe_depth=int(universe_depth))
        kind = coverage["kind"]
        if kind == "overlap":
            category, subtype = "overlap", None
        elif kind == "gap":
            category, subtype = "gap", "unowned"
        elif kind == "undefined_fill":
            category, subtype = "gap", "undefined_fill"
        elif kind == "unique":
            category, subtype = "unique", None
        else:
            category, subtype = "inconclusive", kind
        return {
            "kind": kind,
            "category": category,
            "subtype": subtype,
            "starting_universe": int(starting_universe),
            "universe_depth": int(coverage["target_depth"]),
            "owners": [dict(owner) for owner in coverage["owners"]],
            "hits": [dict(hit) for hit in coverage["hits"]],
            "truncated": bool(coverage["truncated"]),
            "hit_count": int(coverage["hit_count"]),
        }

    def check_transition(self, *, universe: Union[int, 'Universe'],
                         current_cell: int, surface: int,
                         point: Tuple[float, float, float],
                         direction: Tuple[float, float, float],
                         tied_surfaces: Sequence[int] = (),
                         probe_distance: float = 0.0,
                         max_probe_distance: float = 0.0,
                         max_coverage_hits: int = 256) -> Dict[str, Any]:
        """Classify a supplied boundary transition in universe-local coordinates.

        This is the focused diagnostic used to reproduce a transport witness;
        it does not parse an MCNP output file. Normal exact-surface adjacency
        uses the reverse surface index. Complete point coverage is invoked only
        when that fast path is missing or ambiguous.
        """
        universe_id = universe.id if isinstance(universe, Universe) else universe
        if (isinstance(universe_id, bool) or not isinstance(universe_id, int)):
            raise TypeError("universe must be a non-negative integer or Universe")
        if universe_id < 0:
            raise ValueError("universe must be non-negative")
        for name, value in (("current_cell", current_cell), ("surface", surface)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if isinstance(max_coverage_hits, bool) or not isinstance(max_coverage_hits, int):
            raise TypeError("max_coverage_hits must be an integer")
        tied_surfaces = tuple(int(value) for value in tied_surfaces)

        self._model._ensure_query_caches()
        result = self._model._sys.check_transition(
            universe_id, current_cell, surface, point, direction,
            tied_surfaces=tied_surfaces,
            probe_distance=float(probe_distance),
            max_probe_distance=float(max_probe_distance),
            max_coverage_hits=max_coverage_hits)

        return self._decorate_transition_result(result)

    def analyze_mcnp_lost_particles(
            self, source: Union[str, Path, Mapping[str, Any]], *,
            max_coverage_hits: int = 256, workers: int = 0,
            max_parallel_scratch_bytes: int = 64 * 1024 * 1024
            ) -> Dict[str, Any]:
        """Analyze MCNP ``newcel`` lost-particle summaries against this model.

        This is an optional post-run validation and triage aid; the regular
        slice diagnostics do not require MCNP output. ``source`` is an MCNP
        ``outp`` path or the result of
        :func:`aleathor.read_mcnp_lost_particles`. MCNP prints its summary
        point and direction in the active universe's local coordinates. The
        current cell identifies that universe in this model, after which each
        record is diagnosed with the same exact adjacency-plus-coverage
        transition check used by focused slice findings.

        The result preserves raw records, per-record transition evidence, and
        grouped repeated histories. Its three-valued ``geometry_error``
        diagnosis distinguishes confirmed errors, consistent transitions,
        and inconclusive MCNP receipts. For rounded receipts, a bounded
        coordinate-envelope search may recover a plausible witness but never
        promotes that inferred point to a confirmed error. A record whose
        cell or surface is absent from this model is labelled as a model
        mismatch rather than raising.

        Rounded world-event occurrence reconstruction runs as one bounded
        native batch. ``workers=0`` uses the parallel backend maximum; pass
        ``workers=1`` to force serial execution. The parallel scratch limit
        bounds the number of workers selected for that batch.
        """
        from .lost_particles import analyze_mcnp_lost_particles
        return analyze_mcnp_lost_particles(
            self, source, max_coverage_hits=max_coverage_hits,
            workers=workers,
            max_parallel_scratch_bytes=max_parallel_scratch_bytes)

    def confirm_witness(self, point: Tuple[float, float, float], *,
                        u: Tuple[float, float, float] = (1.0, 0.0, 0.0),
                        v: Tuple[float, float, float] = (0.0, 1.0, 0.0),
                        scales: Tuple[float, ...] = (1.0e-3, 1.0e-2, 1.0e-1),
                        universe_depth: int = -1) -> Dict[str, Any]:
        """Confirm whether point ownership persists in a local slice basis.

        The center and four in-plane probes are queried at every positive
        scale. Matching overlap or gap ownership at all four probes proves
        nonzero local support at that scale; a center-only observation remains
        inconclusive rather than becoming a geometry verdict.
        """
        if len(point) != 3 or len(u) != 3 or len(v) != 3:
            raise ValueError("point, u, and v must each contain three coordinates")
        clean_scales = tuple(float(scale) for scale in scales if float(scale) > 0.0)
        if not clean_scales:
            raise ValueError("scales must contain at least one positive value")

        px, py, pz = (float(value) for value in point)
        center = self.coverage_at(px, py, pz, universe_depth=universe_depth)
        def ownership_signature(coverage: Dict[str, Any]) -> Tuple[Any, ...]:
            return (
                coverage["kind"], coverage["subtype"],
                tuple(sorted((owner["cell_id"], owner.get("occurrence_key", 0))
                             for owner in coverage["owners"])),
            )

        center_signature = ownership_signature(center)
        probes: List[Dict[str, Any]] = []
        confirmed_scale = None
        for scale in clean_scales:
            scale_probes = []
            for name, direction in (("+u", u), ("-u", tuple(-x for x in u)),
                                    ("+v", v), ("-v", tuple(-x for x in v))):
                q = tuple(point[axis] + scale * direction[axis]
                          for axis in range(3))
                coverage = self.coverage_at(*q, universe_depth=universe_depth)
                row = {"direction": name, "scale": scale, "point": q,
                       "coverage": coverage}
                probes.append(row)
                scale_probes.append(row)
            if (center["kind"] in ("overlap", "gap", "undefined_fill") and
                    all(ownership_signature(row["coverage"]) == center_signature
                        for row in scale_probes)):
                confirmed_scale = scale
                break

        if confirmed_scale is not None:
            status = ("confirmed_overlap" if center["kind"] == "overlap"
                      else "confirmed_gap")
            evidence = "confirmed_extent"
        elif center["kind"] == "overlap":
            status, evidence = "boundary_only", "inconclusive"
        elif center["kind"] in ("gap", "undefined_fill"):
            status, evidence = "inconclusive", "inconclusive"
        else:
            status, evidence = "inconclusive", "inconclusive"
        return {"status": status, "evidence_level": evidence,
                "reason": (None if confirmed_scale is not None else
                           "insufficient_local_support"),
                "center": center, "probes": probes,
                "minimum_confirmed_scale": confirmed_scale,
                "basis": {"u": tuple(u), "v": tuple(v)}}

    def confirm_component(self, component: Dict[str, Any], *,
                          u: Tuple[float, float, float] = (1.0, 0.0, 0.0),
                          v: Tuple[float, float, float] = (0.0, 1.0, 0.0),
                          scales: Tuple[float, ...] = (1.0e-3, 1.0e-2, 1.0e-1),
                          universe_depth: int = -1) -> Dict[str, Any]:
        """Run bounded witness confirmation for one ``ValidationResult`` component.

        The component's sampled post-boundary point is preferred because it is
        already offset from the mathematical surface. Viewport-edge components
        are deliberately not promoted: their observation support is clipped.
        """
        if not isinstance(component, dict):
            raise TypeError("component must be a dict returned by components()")
        if component.get("subtype") == "viewport_edge":
            return {"status": "inconclusive", "evidence_level": "inconclusive",
                    "reason": "viewport_edge", "component": component}
        representative = component.get("representative", {})
        point = representative.get("sample_point") or representative.get("crossing_point")
        if point is None:
            raise ValueError("component has no representative witness point")
        result = self.confirm_witness(tuple(point), u=u, v=v, scales=scales,
                                      universe_depth=universe_depth)
        result["component"] = component
        return result

    def explain_component(self, component: Dict[str, Any], *,
                          confirmation: Optional[Dict[str, Any]] = None,
                          universe_depth: int = -1) -> Dict[str, Any]:
        """Return a bounded ownership and source-card receipt for a component.

        This is deliberately local: it queries only the representative witness
        and implicated cells/surfaces. It does not expand every curve, cell, or
        source card in the model.
        """
        if not isinstance(component, dict):
            raise TypeError("component must be a dict returned by components()")
        confirmation = (self.confirm_component(component,
                                                universe_depth=universe_depth)
                        if confirmation is None else dict(confirmation))
        coverage = confirmation.get("center")
        if coverage is None:
            representative = component.get("representative", {})
            point = representative.get("sample_point") or representative.get("crossing_point")
            if point is None:
                raise ValueError("component has no representative witness point")
            coverage = self.coverage_at(*point, universe_depth=universe_depth)

        hits = coverage.get("hits", [])
        implicated = set(component.get("owner_cell_ids", ()))
        implicated.update(hit.get("cell_id") for hit in hits
                          if hit.get("cell_id") is not None)
        owners_by_cell: Dict[int, List[Dict[str, Any]]] = {}
        for owner in coverage.get("owners", ()):
            cell_id = owner.get("cell_id")
            if cell_id is None:
                continue
            owners_by_cell.setdefault(int(cell_id), []).append(dict(owner))
        cells: List[Dict[str, Any]] = []
        surface_sets = []
        for cell_id in sorted(implicated):
            try:
                cell_index = self._model._sys.cell_find(cell_id)
                if cell_index is None:
                    continue
                info = dict(self._model._sys.get_cell_by_index(cell_index))
                card = {key: info.get(key) for key in (
                    "cell_id", "material_id", "universe_id", "fill_universe",
                    "comments", "inline_comment", "bbox")}
                # Keep the explanation local to the implicated card. The
                # native printer follows that one root only; publication is
                # capped so a pathological Boolean expression cannot swamp
                # the diagnostic panel.
                expression = self._model._sys.cell_expr(cell_index)
                limit = 512
                card["csg_expression"] = expression[:limit]
                card["csg_expression_truncated"] = len(expression) > limit
                surface_receipt = self._model._sys.cell_surface_ids(
                    cell_index, max_surfaces=32, max_nodes=256)
                card["surface_ids"] = tuple(surface_receipt["surface_ids"])
                card["surface_scan_truncated"] = bool(surface_receipt["truncated"])
                # Cell IDs name definitions, not concrete placements. Preserve
                # the bounded occurrence receipt from the witness so repeated
                # transformed/fill/lattice uses of one definition remain
                # distinguishable in the diagnostic card.
                occurrences = sorted(
                    ({"occurrence_key": int(owner.get("occurrence_key", 0)),
                      "parent_occurrence_key": int(owner.get("parent_occurrence_key", 0)),
                      "universe_id": int(owner.get("universe_id", -1)),
                      "depth": int(owner.get("depth", -1))}
                     for owner in owners_by_cell.get(cell_id, ())),
                     key=lambda item: (item["occurrence_key"],
                                       item["parent_occurrence_key"],
                                       item["depth"]))
                card["occurrences"] = occurrences[:8]
                card["occurrences_truncated"] = len(occurrences) > len(card["occurrences"])
                surface_sets.append(set(card["surface_ids"]))
                cells.append(card)
            except (KeyError, RuntimeError):
                continue

        shared_surface_ids = (set.intersection(*surface_sets)
                              if len(surface_sets) >= 2 else set())
        owner_parent_keys = [int(owner.get("parent_occurrence_key", 0))
                             for owner in coverage.get("owners", ())]
        parent_keys = set(owner_parent_keys)
        surfaces = []
        for surface_id in sorted(set(component.get("surface_ids", ())) |
                                 shared_surface_ids):
            surface = self._model._surfaces.get(surface_id)
            if surface is None:
                from .io import _build_surface_from_node
                surface = _build_surface_from_node(self._model._sys, surface_id)
            surfaces.append({"surface_id": surface_id,
                             "type": type(surface).__name__ if surface else None,
                             "description": str(surface) if surface else None})
        return {"component": component, "confirmation": confirmation,
                "coverage": coverage, "cells": cells, "surfaces": surfaces,
                "shared_surface_ids": sorted(shared_surface_ids),
                "common_parent_occurrence_keys": (
                    sorted(parent_keys) if (len(parent_keys) == 1 and
                                            0 not in parent_keys) else [])}

    def component_reproducer(self, component: Dict[str, Any], *,
                             confirmation: Optional[Dict[str, Any]] = None,
                             universe_depth: int = -1,
                             scope: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Build a JSON-serializable, bounded reproducer for one component.

        ``scope`` is optional caller-owned context such as slice plane, bounds,
        or domain policy. It is recorded verbatim rather than inferred from an
        incomplete component.
        """
        if not isinstance(component, dict):
            raise TypeError("component must be a dict returned by components()")
        confirmation = (self.confirm_component(component,
                                                universe_depth=universe_depth)
                        if confirmation is None else dict(confirmation))
        representative = component.get("representative", {})
        point = representative.get("sample_point") or representative.get("crossing_point")
        if point is None:
            raise ValueError("component has no representative witness point")
        center = confirmation.get("center", {})
        return {
            "schema_version": 1,
            "scope": dict(scope) if scope is not None else None,
            "component": {
                "category": component.get("category"),
                "subtype": component.get("subtype"),
                "primitive_id": component.get("primitive_id"),
                "surface_ids": list(component.get("surface_ids", ())),
                "owner_cell_ids": list(component.get("owner_cell_ids", ())),
                "expected_neighbor_cell_id": component.get("expected_neighbor_cell_id"),
                "validation_incomplete": component.get("validation_incomplete", False),
                "validation_sample_limited_curves": component.get(
                    "validation_sample_limited_curves", 0),
            },
            "witness": {
                "point": list(point),
                "universe_depth": center.get("universe_depth", universe_depth),
                "basis": {key: list(value) for key, value in
                          confirmation.get("basis", {}).items()},
            },
            "confirmation": {
                "status": confirmation.get("status"),
                "evidence_level": confirmation.get("evidence_level"),
                "reason": confirmation.get("reason"),
                "minimum_confirmed_scale": confirmation.get("minimum_confirmed_scale"),
                "coverage_kind": center.get("kind"),
                "coverage_subtype": center.get("subtype"),
                "truncated": center.get("truncated", False),
                "validation_incomplete": component.get("validation_incomplete", False),
                "validation_sample_limited_curves": component.get(
                    "validation_sample_limited_curves", 0),
                "owners": [{"cell_id": owner.get("cell_id"),
                            "occurrence_key": owner.get("occurrence_key")}
                           for owner in center.get("owners", ())],
            },
        }

    def _validator_options(self, *, ray_count, seed, universe_depth, strict,
                           allow_exterior_void, max_errors, max_samples_per_signature,
                           max_crossings, max_breakpoints, sample_offset, t_max,
                           domain_bounds=None, max_samples_per_curve: int = 512) -> Dict[str, Any]:
        options = {
            "ray_count": ray_count,
            "seed": seed,
            "universe_depth": universe_depth,
            "strict": strict,
            "allow_exterior_void": allow_exterior_void,
            "max_errors": max_errors,
            "max_samples_per_signature": max_samples_per_signature,
            "max_samples_per_curve": max_samples_per_curve,
            "max_crossings": max_crossings,
            "max_breakpoints": max_breakpoints,
            "sample_offset": sample_offset,
            "t_max": t_max,
        }
        if domain_bounds is not None:
            bounds = tuple(float(value) for value in domain_bounds)
            if len(bounds) != 6:
                raise ValueError("domain_bounds must be "
                                 "(min_x, max_x, min_y, max_y, min_z, max_z)")
            if any(lo > hi for lo, hi in zip(bounds[0::2], bounds[1::2])):
                raise ValueError("domain_bounds minima must not exceed their maxima")
            options["domain_bounds"] = bounds
        return options

    def validate_geometry(self, *, ray_count: int = 10000, seed: int = 0,
                          universe_depth: int = -1, strict: bool = True,
                          allow_exterior_void: bool = False,
                          max_errors: int = 10000,
                          max_samples_per_signature: int = 4,
                          max_crossings: int = 0,
                          max_breakpoints: int = 0,
                          sample_offset: float = 0.0,
                          t_max: float = 0.0,
                          domain_bounds: Optional[Tuple[float, float, float,
                                                        float, float, float]] = None
                          ) -> ValidationResult:
        """Transport-style geometry validation with auto-generated rays.

        Casts ``ray_count`` deterministic rays (seeded by ``seed``) through the
        model and classifies every surface crossing, reporting gaps, overlaps,
        non-adjacent transitions, missing neighbors and ambiguous boundaries.
        Results are reproducible for a fixed seed and ray count. Validation
        always uses occurrence-aware hierarchy traversal.

        Args:
            max_breakpoints: Maximum raw crossings checked per ray. Zero uses
                libalea's default. Reaching the limit reports an incomplete ray.
            domain_bounds: Closed world-space AABB
                ``(min_x, max_x, min_y, max_y, min_z, max_z)`` inside which
                unowned space is an ``interior_gap`` finding. Without it,
                unowned space cannot be distinguished from legitimate exterior
                void, so voids between cells go unreported.
        """
        model = self._model
        model._ensure_query_caches()
        opts = self._validator_options(
            ray_count=ray_count, seed=seed, universe_depth=universe_depth,
            strict=strict, allow_exterior_void=allow_exterior_void,
            max_errors=max_errors, max_samples_per_signature=max_samples_per_signature,
            max_crossings=max_crossings, max_breakpoints=max_breakpoints,
            sample_offset=sample_offset, t_max=t_max,
            domain_bounds=domain_bounds)
        return ValidationResult(model._sys.validate_geometry(options=opts))

    def validate_ray(self, origin: Tuple[float, float, float],
                     direction: Tuple[float, float, float], *,
                     t_max: float = 0.0, universe_depth: int = -1,
                     strict: bool = True, allow_exterior_void: bool = False,
                     max_errors: int = 10000,
                     max_samples_per_signature: int = 4,
                     max_crossings: int = 0,
                     max_breakpoints: int = 0,
                     sample_offset: float = 0.0,
                     domain_bounds: Optional[Tuple[float, float, float,
                                                   float, float, float]] = None
                     ) -> ValidationResult:
        """Validate geometry along a single ray from ``origin`` in ``direction``.

        ``domain_bounds`` and ``max_breakpoints`` have the same meaning as in
        :meth:`validate_geometry`.
        """
        model = self._model
        model._ensure_query_caches()
        opts = self._validator_options(
            ray_count=0, seed=0, universe_depth=universe_depth, strict=strict,
            allow_exterior_void=allow_exterior_void, max_errors=max_errors,
            max_samples_per_signature=max_samples_per_signature,
            max_crossings=max_crossings, max_breakpoints=max_breakpoints,
            sample_offset=sample_offset, t_max=t_max, domain_bounds=domain_bounds)
        ox, oy, oz = origin
        dx, dy, dz = direction
        return ValidationResult(model._sys.validate_geometry_ray(
            ox, oy, oz, dx, dy, dz, t_max, options=opts))

    def validate_slice(self, *, axis: Optional[str] = None,
                       value: Optional[float] = None,
                       origin: Optional[Tuple[float, float, float]] = None,
                       normal: Optional[Tuple[float, float, float]] = None,
                       up: Optional[Tuple[float, float, float]] = None,
                       bounds: Optional[Tuple[float, float, float, float]] = None,
                       universe_depth: int = -1, strict: bool = True,
                       allow_exterior_void: bool = False,
                       max_errors: int = 10000,
                       max_samples_per_signature: int = 4,
                       max_samples_per_curve: int = 512,
                       sample_offset: float = 0.0,
                       domain_bounds: Optional[Tuple[float, float, float,
                                                     float, float, float]] = None
                       ) -> ValidationResult:
        """Validate geometry by sampling boundary curves on a slice plane.

        Accepts the same plane specification as :meth:`SliceApi.curves`: either
        ``axis`` + ``value`` for an axis-aligned slice, or ``origin`` +
        ``normal`` (+ optional ``up``) for an arbitrary plane. ``bounds`` is
        required. Catches hidden nested overlaps that random rays can miss.
        ``domain_bounds`` has the same meaning as in :meth:`validate_geometry`.
        """
        model = self._model
        model._ensure_query_caches()
        if bounds is None:
            raise ValueError("bounds is required")

        axis, value = SliceApi._axis_value(axis, value)
        has_axis = axis is not None
        has_plane = origin is not None or normal is not None
        if int(has_axis) + int(has_plane) != 1:
            raise ValueError("Specify either axis+value or origin+normal")

        if has_axis:
            origin, normal, up = self._axis_plane(axis, value)
        elif up is None:
            up = (0.0, 0.0, 1.0)

        opts = self._validator_options(
            ray_count=0, seed=0, universe_depth=universe_depth, strict=strict,
            allow_exterior_void=allow_exterior_void, max_errors=max_errors,
            max_samples_per_signature=max_samples_per_signature,
            max_crossings=0, max_breakpoints=0, sample_offset=sample_offset,
            t_max=0.0, domain_bounds=domain_bounds,
            max_samples_per_curve=max_samples_per_curve)
        u_min, u_max, v_min, v_max = bounds
        return ValidationResult(model._sys.validate_geometry_slice(
            origin, normal, up, u_min, u_max, v_min, v_max, options=opts))

    def screen_slice_transitions(self, *, axis: Optional[str] = None,
                                 value: Optional[float] = None,
                                 origin: Optional[Tuple[float, float, float]] = None,
                                 normal: Optional[Tuple[float, float, float]] = None,
                                 up: Optional[Tuple[float, float, float]] = None,
                                 bounds: Optional[Tuple[float, float, float, float]] = None,
                                 horizontal_rays: int = 64,
                                 vertical_rays: int = 64,
                                 max_rays: int = 4096,
                                 max_events: int = 1_000_000,
                                 max_events_per_ray: int = 8192,
                                 max_findings: int = 10_000,
                                 max_components: int = 10_000,
                                 max_output_bytes: int = 64 * 1024 * 1024,
                                 max_scratch_bytes: int = 16 * 1024 * 1024,
                                 max_coverage_fallbacks: int = 10_000,
                                 max_coverage_hits: int = 256,
                                 coverage_uniform_probes_per_ray: int = 0,
                                 coverage_probe_selected_intervals: bool = False,
                                 report_unowned_coverage: bool = False,
                                 max_coverage_probes: int = 10_000,
                                 max_coverage_findings: int = 10_000,
                                 max_coverage_components: int = 10_000,
                                 max_component_links: int = 10_000,
                                 enable_critical_refinement: bool = False,
                                 critical_full_view: bool = False,
                                 max_refinement_frontiers: int = 1024,
                                 max_critical_tiles: int = 256,
                                 max_critical_tile_sources: int = 1024,
                                 max_critical_scratch_bytes: int = 4 * 1024 * 1024,
                                 critical_tile_padding: float = 0.0,
                                 max_curves_per_tile: int = 1024,
                                 max_critical_points: int = 2048,
                                 max_active_boundary_tests: int = 100_000,
                                 max_critical_probes: int = 4096,
                                 max_critical_findings: int = 1024,
                                 max_critical_boundary_evidence: int = 1024,
                                 max_curve_pairs: int = 100_000,
                                 max_critical_sector_witnesses: int = 8192,
                                 occurrence_discovery: str = "sampled",
                                 max_exhaustive_occurrence_hits: int = 256,
                                 critical_probe_radius: float = 0.0,
                                 max_refinement_depth: int = 0,
                                 refine_signals: int = TRANSITION_REFINE_SIGNATURE,
                                 min_transverse_spacing: float = 0.0,
                                 max_row_scratch_bytes: int = 1024 * 1024,
                                 probe_distance: float = 0.0,
                                 max_probe_distance: float = 0.0,
                                 include_void_transitions: bool = False
                                 ) -> Dict[str, Any]:
        """Screen a 2D slice for invalid boundary transitions with bounded memory.

        Horizontal and vertical rays are processed one at a time. Exact valid
        adjacencies are counted and immediately discarded; only transition,
        gap, overlap, or inconclusive findings are retained. ``complete`` and
        ``stop_reason`` must be checked before treating a clean result as a
        clean sampled screen. This first implementation is sampled, not a proof
        that every point of the slice is valid. With
        ``max_refinement_depth > 0``, neighboring rows with different ordered
        boundary identities are bisected until signatures stabilize or an
        explicit depth, spacing, ray, or memory limit is reached. Complete
        all-owner coverage probes are opt-in: use uniform probes to sample for
        hidden overlaps, selected-interval probes for open-region witnesses,
        and ``report_unowned_coverage=True`` only when unowned viewport points
        should be treated as possible gaps rather than exterior void. Retained
        coverage and transition components are cross-linked when a sampled
        interval ends at a reported transition on the same streamed ray.
        ``enable_critical_refinement`` enables bounded suspicious-tile curve
        analysis. Plane lines, circles, and ellipses are partitioned at supported
        same-cell curve intersections, tested against the cell's Boolean
        region on both sides, and retained as finite active segments/arcs.
        Disconnected patches of one surface card remain separate. Unsupported
        intersection families and exhausted active-boundary test budgets are
        retained conservatively as whole curves. Check the independent
        ``critical_complete`` receipt before interpreting a clean critical
        pass. This receipt reports completion of the requested critical probes;
        it does not certify ownership throughout every face of the slice or
        along a retained curve piece. Critical findings also retain bounded
        samples of finite active boundary pieces as contextual geometry. The
        independent ``max_critical_boundary_evidence`` cap limits only this
        visualization evidence; exhausting it does not make classification
        incomplete. ``occurrence_discovery="exhaustive"`` opts into bounded
        structural occurrence traversal for analytical pages; sampled remains
        the default. ``max_exhaustive_occurrence_hits`` bounds universe
        placements per critical tile, including the root; cells in one
        placement share a hit. Reaching the budget can still be complete if
        no further placements need visiting. A truncated traversal or
        unsupported hierarchy leaves ``occurrence_enumeration_complete``
        false without discarding findings.
        ``critical_curve_pair_candidate_count`` counts candidate pairs;
        ``critical_curve_pair_tested_count`` counts intersection solver calls.
        Two surface IDs sharing a primitive in the same placement require no
        pair solve, but their transition findings retain the distinct IDs.
        """
        if bounds is None:
            raise ValueError("bounds is required")
        axis, value = SliceApi._axis_value(axis, value)
        has_axis = axis is not None
        has_plane = origin is not None or normal is not None
        if int(has_axis) + int(has_plane) != 1:
            raise ValueError("Specify either axis+value or origin+normal")
        if has_axis:
            origin, normal, up = self._axis_plane(axis, value)
        elif origin is None or normal is None:
            raise ValueError("origin and normal are both required")
        elif up is None:
            up = (0.0, 0.0, 1.0)

        limits = {
            "horizontal_rays": horizontal_rays,
            "vertical_rays": vertical_rays,
            "max_rays": max_rays,
            "max_events": max_events,
            "max_events_per_ray": max_events_per_ray,
            "max_findings": max_findings,
            "max_components": max_components,
            "max_output_bytes": max_output_bytes,
            "max_scratch_bytes": max_scratch_bytes,
            "max_coverage_fallbacks": max_coverage_fallbacks,
            "max_coverage_hits": max_coverage_hits,
            "coverage_uniform_probes_per_ray": coverage_uniform_probes_per_ray,
            "max_coverage_probes": max_coverage_probes,
            "max_coverage_findings": max_coverage_findings,
            "max_coverage_components": max_coverage_components,
            "max_component_links": max_component_links,
            "max_refinement_frontiers": max_refinement_frontiers,
            "max_critical_tiles": max_critical_tiles,
            "max_critical_tile_sources": max_critical_tile_sources,
            "max_critical_scratch_bytes": max_critical_scratch_bytes,
            "max_curves_per_tile": max_curves_per_tile,
            "max_critical_points": max_critical_points,
            "max_active_boundary_tests": max_active_boundary_tests,
            "max_critical_probes": max_critical_probes,
            "max_critical_findings": max_critical_findings,
            "max_critical_boundary_evidence":
                max_critical_boundary_evidence,
            "max_curve_pairs": max_curve_pairs,
            "max_critical_sector_witnesses":
                max_critical_sector_witnesses,
            "max_exhaustive_occurrence_hits":
                max_exhaustive_occurrence_hits,
            "max_refinement_depth": max_refinement_depth,
            "refine_signals": refine_signals,
            "max_row_scratch_bytes": max_row_scratch_bytes,
        }
        for name, limit in limits.items():
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise TypeError(f"{name} must be an integer")
            if limit < 0:
                raise ValueError(f"{name} must be non-negative")
        if not 1 <= max_coverage_hits <= 16384:
            raise ValueError("max_coverage_hits must be between 1 and 16384")
        known_refine_signals = (self.TRANSITION_REFINE_SIGNATURE |
                                self.TRANSITION_REFINE_FINDING)
        if refine_signals & ~known_refine_signals:
            raise ValueError("refine_signals contains unsupported bits")
        occurrence_discovery = str(occurrence_discovery).strip().lower()
        if occurrence_discovery not in {"sampled", "exhaustive"}:
            raise ValueError(
                "occurrence_discovery must be 'sampled' or 'exhaustive'")
        if (occurrence_discovery == "exhaustive" and
                max_exhaustive_occurrence_hits == 0):
            raise ValueError(
                "max_exhaustive_occurrence_hits must be positive in exhaustive mode")
        min_transverse_spacing = float(min_transverse_spacing)
        if (not math.isfinite(min_transverse_spacing) or
                min_transverse_spacing < 0.0):
            raise ValueError("min_transverse_spacing must be finite and non-negative")
        critical_tile_padding = float(critical_tile_padding)
        if (not math.isfinite(critical_tile_padding) or
                critical_tile_padding < 0.0):
            raise ValueError(
                "critical_tile_padding must be finite and non-negative")
        critical_probe_radius = float(critical_probe_radius)
        if (not math.isfinite(critical_probe_radius) or
                critical_probe_radius < 0.0):
            raise ValueError(
                "critical_probe_radius must be finite and non-negative")

        options = dict(limits)
        options.update(
            probe_distance=float(probe_distance),
            max_probe_distance=float(max_probe_distance),
            min_transverse_spacing=min_transverse_spacing,
            critical_tile_padding=critical_tile_padding,
            critical_probe_radius=critical_probe_radius,
            include_void_transitions=bool(include_void_transitions),
            coverage_probe_selected_intervals=
                bool(coverage_probe_selected_intervals),
            report_unowned_coverage=bool(report_unowned_coverage),
            enable_critical_refinement=bool(enable_critical_refinement),
            critical_full_view=bool(critical_full_view),
            occurrence_discovery=occurrence_discovery,
        )
        self._model._ensure_query_caches()
        u_min, u_max, v_min, v_max = bounds
        result = self._model._sys.transition_slice_screen(
            origin, normal, up, float(u_min), float(u_max),
            float(v_min), float(v_max), options=options)
        result["findings"] = [
            self._decorate_transition_result(finding)
            for finding in result["findings"]
        ]
        result["critical_findings"] = [
            self._decorate_transition_result(finding)
            for finding in result["critical_findings"]
        ]
        for component in result["components"]:
            representative = result["findings"][
                int(component["first_finding_index"])]
            component.update(
                category=representative["category"],
                subtype=representative["subtype"],
                evidence_level=representative["evidence_level"],
                complete=all(
                    finding["complete"]
                    for finding in result["findings"][
                        int(component["first_finding_index"]):
                        int(component["first_finding_index"]) +
                        int(component["finding_count"])])
            )
            component["related_coverage_component_indices"] = []
        for finding in result["coverage_findings"]:
            kind = finding["kind"]
            if finding["truncated"] or kind == "unresolved":
                category, subtype = "inconclusive", (
                    "truncated" if finding["truncated"] else kind)
            elif kind == "overlap":
                category, subtype = "overlap", None
            elif kind == "gap":
                category, subtype = "gap", "unowned"
            elif kind == "undefined_fill":
                category, subtype = "gap", "undefined_fill"
            else:
                category, subtype = kind, None
            finding.update(
                category=category,
                subtype=subtype,
                evidence_level="sampled_point",
                complete=not finding["truncated"] and kind != "unresolved",
            )
        for component in result["coverage_components"]:
            representative = result["coverage_findings"][
                int(component["first_finding_index"])]
            component.update(
                category=representative["category"],
                subtype=representative["subtype"],
                evidence_level="sampled_points",
                complete=all(
                    finding["complete"]
                    for finding in result["coverage_findings"][
                        int(component["first_finding_index"]):
                        int(component["first_finding_index"]) +
                        int(component["finding_count"])])
            )
            component["related_transition_component_indices"] = []
        for link in result["component_links"]:
            transition_index = int(link["transition_component_index"])
            coverage_index = int(link["coverage_component_index"])
            flags = int(link.pop("boundary_side_flags"))
            sides = []
            if flags & 1:
                sides.append("enter")
            if flags & 2:
                sides.append("exit")
            link.update(
                boundary_sides=tuple(sides),
                transition_kind=
                    result["components"][transition_index]["kind"],
                coverage_kind=
                    result["coverage_components"][coverage_index]["kind"],
                evidence_level="shared_selected_interval_boundary",
            )
            result["components"][transition_index][
                "related_coverage_component_indices"].append(coverage_index)
            result["coverage_components"][coverage_index][
                "related_transition_component_indices"].append(
                    transition_index)
        result["sampled"] = True
        result["coverage_sampled"] = bool(
            coverage_uniform_probes_per_ray or
            coverage_probe_selected_intervals)
        return result

    def verify_slice_transition_components(
            self, screen_result: Mapping[str, Any], *,
            axis: Optional[str] = None, value: Optional[float] = None,
            origin: Optional[Tuple[float, float, float]] = None,
            normal: Optional[Tuple[float, float, float]] = None,
            up: Optional[Tuple[float, float, float]] = None,
            bounds: Optional[Tuple[float, float, float, float]] = None,
            max_tile_span: float,
            max_tiles: int = 256,
            rays_per_tile: int = 4,
            max_findings: int = 4096,
            tile_options: Optional[Mapping[str, Any]] = None,
            priority_points: Optional[Sequence[Tuple[float, float]]] = None,
            verification_scope: str = "components",
            max_subdivision_depth: int = 0,
            min_tile_span: float = 0.0,
            resume: bool = False,
            max_workers: int = 1,
            max_parallel_scratch_bytes: int = 0,
            cancelled: Optional[Callable[[], bool]] = None,
            progress: Optional[Callable[[int, int], None]] = None,
            ) -> Dict[str, Any]:
        """Verify retained slice components in bounded, sequential pages.

        ``screen_result`` is the inexpensive viewport-wide result produced by
        :meth:`screen_slice_transitions`. Its retained transition and coverage
        witnesses seed a deterministic component-linked tile plan. Optional
        ``priority_points`` (for example the current selection or viewport
        centre) are scheduled first. Each retained tile is screened
        independently with critical refinement enabled, and only compact page
        receipts and deduplicated critical findings survive the call.
        Consequently, native scratch memory is bounded by one tile rather than
        by the full slice.

        The returned mapping keeps the coarse screen receipt under
        ``screen_complete``/``screen_stop_reason`` and publishes an independent
        ``verification_complete``/``verification_stop_reason`` receipt. A clean
        result is meaningful only when both are complete. ``max_tiles`` is a
        per-call batch size. When ``verification_has_more`` is true, call this
        method again with the returned report as ``screen_result`` and
        ``resume=True``; completed tiles, pages, and deduplicated findings are
        retained. Cancellation is checked between pages and interrupted native
        work leaves the cursor at the first unfinished tile.

        ``verification_scope="full_view"`` instead partitions the complete
        viewport into an implicit bounded grid and forces analytical critical
        analysis of every page, including pages with no coarse-ray finding.
        The plan is computed by ordinal and is not materialized in memory.
        This is the supported-arrangement completeness mode; its clean verdict
        still requires every page and native critical receipt to be complete.
        """
        if bounds is None:
            raise ValueError("bounds is required")
        if isinstance(max_tiles, bool) or not isinstance(max_tiles, int):
            raise TypeError("max_tiles must be an integer")
        if isinstance(rays_per_tile, bool) or not isinstance(rays_per_tile, int):
            raise TypeError("rays_per_tile must be an integer")
        if isinstance(max_findings, bool) or not isinstance(max_findings, int):
            raise TypeError("max_findings must be an integer")
        if isinstance(max_workers, bool) or not isinstance(max_workers, int):
            raise TypeError("max_workers must be an integer")
        if (isinstance(max_subdivision_depth, bool) or
                not isinstance(max_subdivision_depth, int)):
            raise TypeError("max_subdivision_depth must be an integer")
        if (isinstance(max_parallel_scratch_bytes, bool) or
                not isinstance(max_parallel_scratch_bytes, int)):
            raise TypeError("max_parallel_scratch_bytes must be an integer")
        if (max_tiles < 0 or rays_per_tile < 1 or max_findings < 0 or
                max_workers < 1 or max_parallel_scratch_bytes < 0 or
                max_subdivision_depth < 0):
            raise ValueError(
                "max_tiles and max_findings must be non-negative and "
                "rays_per_tile and max_workers must be positive")
        if not isinstance(verification_scope, str):
            raise TypeError("verification_scope must be a string")
        if verification_scope not in ("components", "full_view"):
            raise ValueError(
                "verification_scope must be 'components' or 'full_view'")
        if verification_scope == "full_view" and priority_points:
            raise ValueError(
                "priority_points are not used by full-view verification")
        if (verification_scope != "full_view" and
                (max_subdivision_depth or min_tile_span)):
            raise ValueError(
                "adaptive subdivision is available only for full-view verification")
        max_tile_span = float(max_tile_span)
        if not math.isfinite(max_tile_span) or max_tile_span <= 0.0:
            raise ValueError("max_tile_span must be finite and positive")
        min_tile_span = float(min_tile_span)
        if not math.isfinite(min_tile_span) or min_tile_span < 0.0:
            raise ValueError("min_tile_span must be finite and non-negative")
        if min_tile_span > max_tile_span:
            raise ValueError("min_tile_span cannot exceed max_tile_span")

        u_min, u_max, v_min, v_max = map(float, bounds)
        if (not all(map(math.isfinite, (u_min, u_max, v_min, v_max))) or
                u_min >= u_max or v_min >= v_max):
            raise ValueError("bounds must be finite and ordered")
        axis, value = SliceApi._axis_value(axis, value)
        has_axis = axis is not None
        has_plane = origin is not None or normal is not None
        if int(has_axis) + int(has_plane) != 1:
            raise ValueError("Specify either axis+value or origin+normal")
        if not has_axis and (origin is None or normal is None):
            raise ValueError("origin and normal are both required")

        sources = []
        for kind, key, finding_key in (
                ("transition_component", "components", "findings"),
                ("coverage_component", "coverage_components",
                 "coverage_findings")):
            for index, component in enumerate(screen_result.get(key, ())):
                try:
                    lo = tuple(map(float, component["uv_min"]))
                    hi = tuple(map(float, component["uv_max"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if (len(lo) != 2 or len(hi) != 2 or
                        not all(map(math.isfinite, lo + hi))):
                    continue
                priority = (0 if not component.get("complete", True) else
                            1 if component.get("category") in
                            ("inconclusive", "gap", "overlap") else 2)
                centre_distance = ((0.5 * (lo[0] + hi[0] - u_min - u_max)) ** 2 +
                                   (0.5 * (lo[1] + hi[1] - v_min - v_max)) ** 2)
                seed_points = []
                first = int(component.get("first_finding_index", 0))
                count = int(component.get("finding_count", 0))
                findings = screen_result.get(finding_key, ())
                for finding_index in range(first, min(first + count,
                                                       len(findings))):
                    try:
                        uv = tuple(map(float, findings[finding_index]["uv"]))
                    except (KeyError, TypeError, ValueError):
                        continue
                    if len(uv) == 2 and all(map(math.isfinite, uv)):
                        seed_points.append((finding_index, uv))
                sources.append((priority, centre_distance, kind, index,
                                lo, hi, seed_points))
        sources.sort(key=lambda item: item[:4])

        # Component rectangles are envelopes of sampled witnesses, not exact
        # error areas. Seed one local page at each retained witness and order
        # pages globally, centre-first, so a long component cannot consume the
        # cap with empty cells from its rectangular envelope.
        requests = []
        viewport_centre = (0.5 * (u_min + u_max), 0.5 * (v_min + v_max))
        for point_index, point in enumerate(priority_points or ()):
            try:
                uv = tuple(map(float, point))
            except (TypeError, ValueError):
                raise ValueError(
                    "priority_points must contain finite UV pairs") from None
            if (len(uv) != 2 or not all(map(math.isfinite, uv)) or
                    not u_min <= uv[0] <= u_max or
                    not v_min <= uv[1] <= v_max):
                raise ValueError(
                    "priority_points must contain finite UV pairs inside bounds")
            distance = ((uv[0] - viewport_centre[0]) ** 2 +
                        (uv[1] - viewport_centre[1]) ** 2)
            requests.append((-1, distance, "priority_point", point_index,
                             -1, uv))
        for priority, _distance, kind, index, lo, hi, seed_points in sources:
            if not seed_points:
                seed_points = [(-1, (0.5 * (lo[0] + hi[0]),
                                     0.5 * (lo[1] + hi[1])))]
            for finding_index, uv in seed_points:
                distance = ((uv[0] - viewport_centre[0]) ** 2 +
                            (uv[1] - viewport_centre[1]) ** 2)
                requests.append((priority, distance, kind, index,
                                 finding_index, uv))
        requests.sort(key=lambda item: item[:5])

        tiles_by_bounds: Dict[Tuple[float, ...], Dict[str, Any]] = {}
        half_span = 0.5 * max_tile_span
        for _priority, _distance, kind, index, finding_index, uv in requests:
            tile_lo = (max(u_min, uv[0] - half_span),
                       max(v_min, uv[1] - half_span))
            tile_hi = (min(u_max, uv[0] + half_span),
                       min(v_max, uv[1] + half_span))
            key = tuple(round(number, 14) for number in tile_lo + tile_hi)
            tile = tiles_by_bounds.get(key)
            source = {"kind": kind, "index": index,
                      "seed_finding_indices": [finding_index]}
            if tile is not None:
                matching = next((item for item in tile["sources"]
                                 if item["kind"] == kind and
                                 item["index"] == index), None)
                if matching is None:
                    tile["sources"].append(source)
                else:
                    matching["seed_finding_indices"].append(finding_index)
            else:
                tiles_by_bounds[key] = {
                    "uv_min": tile_lo, "uv_max": tile_hi,
                    "sources": [source],
                }

        if verification_scope == "full_view":
            full_view_plan = _FullViewTilePlan(
                (u_min, u_max, v_min, v_max), max_tile_span)
            all_tiles: Sequence[Dict[str, Any]] = full_view_plan
            normalized_priority_points = ()
        else:
            all_tiles = list(tiles_by_bounds.values())
            normalized_priority_points = tuple(
                tuple(map(float, point)) for point in (priority_points or ()))
        requested_occurrence_discovery = str(
            (tile_options or {}).get(
                "occurrence_discovery", "sampled")).strip().lower()
        if requested_occurrence_discovery not in {"sampled", "exhaustive"}:
            raise ValueError(
                "occurrence_discovery must be 'sampled' or 'exhaustive'")
        plan = {
            "bounds": (u_min, u_max, v_min, v_max),
            "max_tile_span": max_tile_span,
            "priority_points": normalized_priority_points,
            "scope": verification_scope,
            "max_subdivision_depth": max_subdivision_depth,
            "min_tile_span": min_tile_span,
            "plane": (("axis", axis, float(value)) if has_axis else
                      ("plane", tuple(map(float, origin)),
                       tuple(map(float, normal)),
                       tuple(map(float, up or (0.0, 0.0, 1.0))))),
            "tile_count": len(all_tiles),
            "occurrence_discovery": requested_occurrence_discovery,
        }
        if verification_scope == "full_view":
            plan.update(
                ordering="center_out_rows_then_columns",
                grid_shape=(full_view_plan.u_count, full_view_plan.v_count),
                base_tile_count=len(full_view_plan))
        if resume:
            previous_plan = screen_result.get("verification_plan")
            if (isinstance(previous_plan, dict) and
                    "occurrence_discovery" not in previous_plan and
                    requested_occurrence_discovery == "sampled"):
                previous_plan = dict(previous_plan)
                previous_plan["occurrence_discovery"] = "sampled"
            if previous_plan != plan:
                raise ValueError(
                    "resumed verification must use the same plane, bounds, "
                    "tile span, and priority points")
            raw_offset = screen_result.get("verification_next_tile_offset")
            if (isinstance(raw_offset, bool) or
                    not isinstance(raw_offset, int) or
                    raw_offset < 0 or
                    (verification_scope != "full_view" and
                     raw_offset > len(all_tiles))):
                raise ValueError("screen_result has no resumable verification cursor")
            offset = raw_offset
            prior_tiles = list(screen_result.get("critical_tiles", ()))
            prior_pages = list(screen_result.get("verification_pages", ()))
            prior_findings = list(screen_result.get("critical_findings", ()))
            prior_processed = int(screen_result.get(
                "verification_tiles_processed", 0))
            if prior_processed != offset or len(prior_tiles) != offset:
                raise ValueError("screen_result has an inconsistent verification cursor")
            if verification_scope == "full_view":
                base_next = int(screen_result.get(
                    "arrangement_next_base_tile_offset", 0))
                if not 0 <= base_next <= len(all_tiles):
                    raise ValueError(
                        "screen_result has an invalid arrangement base cursor")
                raw_pending = screen_result.get(
                    "arrangement_pending_tiles", ())
                if not isinstance(raw_pending, (list, tuple)):
                    raise ValueError(
                        "screen_result has an invalid arrangement pending queue")
                pending_tiles = [
                    _copy_arrangement_tile(tile) for tile in raw_pending]
                subdivided_pages = int(screen_result.get(
                    "subdivided_verification_page_count", 0))
                verified_arrangement_pages = int(screen_result.get(
                    "verified_arrangement_page_count", 0))
            else:
                base_next = 0
                pending_tiles = []
                subdivided_pages = 0
                verified_arrangement_pages = 0
            incomplete_pages = int(screen_result.get(
                "incomplete_verification_page_count", 0))
            finding_omissions = int(screen_result.get(
                "omitted_critical_finding_count", 0))
            centered_retries = int(screen_result.get(
                "verification_centered_retry_count", 0))
            parallel_batches = int(screen_result.get(
                "verification_parallel_batch_count", 0))
            peak_parallel_workers = int(screen_result.get(
                "verification_peak_parallel_workers", 1))
            peak_parallel_scratch = int(screen_result.get(
                "verification_peak_parallel_scratch_bytes", 0))
            exhaustive_chain_hits = int(screen_result.get(
                "critical_exhaustive_chain_hits", 0))
        else:
            offset = 0
            prior_tiles, prior_pages, prior_findings = [], [], []
            prior_processed = incomplete_pages = finding_omissions = 0
            base_next = 0
            pending_tiles = []
            subdivided_pages = 0
            verified_arrangement_pages = 0
            centered_retries = 0
            parallel_batches = 0
            peak_parallel_workers = 1
            peak_parallel_scratch = 0
            exhaustive_chain_hits = 0
        scheduled_pending_count = 0
        scheduled_base_count = 0
        if verification_scope == "full_view":
            batch_tiles = [
                _copy_arrangement_tile(tile)
                for tile in pending_tiles[:max_tiles]]
            scheduled_pending_count = len(batch_tiles)
            remaining_slots = max_tiles - len(batch_tiles)
            if remaining_slots > 0:
                base_batch = all_tiles[
                    base_next:base_next + remaining_slots]
                batch_tiles.extend(base_batch)
                scheduled_base_count = len(base_batch)
            for local_index, tile in enumerate(batch_tiles):
                tile["sources"] = [{
                    "kind": "full_view", "index": offset + local_index,
                    "seed_finding_indices": []}]
        else:
            batch_tiles = all_tiles[offset:offset + max_tiles]
        queued_before = (len(pending_tiles) + len(all_tiles) - base_next
                         if verification_scope == "full_view" else
                         len(all_tiles) - offset)
        known_tile_count = prior_processed + queued_before
        options = dict(tile_options or {})
        retry_ray_ceiling = int(options.get("max_rays", 0))
        forbidden = {"axis", "value", "origin", "normal", "up", "bounds",
                     "enable_critical_refinement", "critical_full_view"}
        invalid = forbidden.intersection(options)
        if invalid:
            raise ValueError("tile_options cannot override {}".format(
                ", ".join(sorted(invalid))))
        if verification_scope == "full_view":
            options.setdefault("horizontal_rays", 0)
            options.setdefault("vertical_rays", 0)
            options.setdefault("max_rays", 0)
        else:
            options.setdefault("horizontal_rays", rays_per_tile)
            options.setdefault("vertical_rays", rays_per_tile)
            options.setdefault("max_rays", 2 * rays_per_tile)
        options.setdefault("max_critical_tiles", 16)
        options.setdefault("max_critical_findings",
                           min(1024, max(128, max_findings)))
        if (verification_scope == "components" and
                any(item[2] == "coverage_component" for item in sources)):
            options.setdefault("coverage_uniform_probes_per_ray",
                               max(3, rays_per_tile))
            options.setdefault("coverage_probe_selected_intervals", True)
        options["enable_critical_refinement"] = True
        options["critical_full_view"] = verification_scope == "full_view"

        result = dict(screen_result)
        result.update(
            screen_complete=bool(screen_result.get(
                "screen_complete", screen_result.get("complete", False))),
            screen_stop_reason=screen_result.get(
                "screen_stop_reason", screen_result.get(
                    "stop_reason", "unknown")),
            critical_enabled=True,
            critical_scope=("paginated_full_view_arrangement"
                            if verification_scope == "full_view" else
                            "paginated_suspicious_components"),
            critical_stage="sector_coverage",
            critical_findings=prior_findings, critical_tiles=prior_tiles,
            verification_pages=prior_pages,
            verification_plan=plan,
            verification_component_count=(
                0 if verification_scope == "full_view" else len(sources)),
            verification_priority_point_count=len(priority_points or ()),
            verification_tile_count=known_tile_count,
            verification_batch_offset=offset,
            verification_batch_tile_count=len(batch_tiles),
            verification_tiles_queued=queued_before,
            verification_tiles_processed=prior_processed,
            omitted_verification_tile_candidate_count=
                max(0, queued_before - len(batch_tiles)),
            critical_tile_count=len(prior_tiles),
            critical_tile_source_count=sum(
                len(tile["sources"]) for tile in prior_tiles),
            verification_requested_workers=max_workers,
            verification_scope=verification_scope,
            arrangement_grid_shape=(
                plan.get("grid_shape") if verification_scope == "full_view"
                else None),
        )
        seen_findings = set()
        for finding in prior_findings:
            uv = finding.get("uv", (None, None))
            seen_findings.add(tuple(repr(finding.get(name)) for name in (
                "category", "subtype", "universe_id", "current_cell_id",
                "after_cell_id", "source_cell_id", "source_surface_id",
                "primary_surface_id", "source_occurrence_key",
                "source_universe_occurrence_key")) + tuple(
                    round(float(item), 12) if item is not None else None
                    for item in uv))
        hard_stop_reason = "none"
        processed = 0
        batch_incomplete_pages = 0
        new_children: List[Dict[str, Any]] = []
        batch_locals = None
        if (max_workers > 1 and len(batch_tiles) > 1 and
                not (cancelled is not None and cancelled())):
            if has_axis:
                batch_origin, batch_normal, batch_up = self._axis_plane(
                    axis, value)
            else:
                batch_origin, batch_normal = origin, normal
                batch_up = up or (0.0, 0.0, 1.0)
            page_bounds = [
                (tile["uv_min"][0], tile["uv_max"][0],
                 tile["uv_min"][1], tile["uv_max"][1])
                for tile in batch_tiles]
            native_batch = self._model._sys.transition_slice_screen_batch(
                batch_origin, batch_normal, batch_up, page_bounds,
                options=options, requested_workers=max_workers,
                max_parallel_scratch_bytes=max_parallel_scratch_bytes)
            batch_locals = list(native_batch["pages"])
            for local in batch_locals:
                local["critical_findings"] = [
                    self._decorate_transition_result(finding)
                    for finding in local["critical_findings"]]
            parallel_batches += 1
            peak_parallel_workers = max(
                peak_parallel_workers, int(native_batch["actual_workers"]))
            peak_parallel_scratch = max(
                peak_parallel_scratch,
                int(native_batch["reserved_parallel_scratch_bytes"]))
        for local_tile_index, tile in enumerate(batch_tiles):
            if cancelled is not None and cancelled():
                hard_stop_reason = "cancelled"
                break
            tile_index = offset + local_tile_index
            plane = ({"axis": axis, "value": value} if has_axis else
                     {"origin": origin, "normal": normal, "up": up})
            tile_bounds = (tile["uv_min"][0], tile["uv_max"][0],
                           tile["uv_min"][1], tile["uv_max"][1])
            if batch_locals is None:
                try:
                    local = self.screen_slice_transitions(
                        bounds=tile_bounds, **plane, **options)
                except KeyboardInterrupt:
                    hard_stop_reason = "cancelled"
                    break
            else:
                local = batch_locals[local_tile_index]
            processed += 1
            exhaustive_chain_hits += int(local.get(
                "critical_exhaustive_chain_hits", 0))
            native_tiles = local.get("critical_tiles", ())
            requires_rediscovery = any(
                source["kind"] != "priority_point"
                for source in tile["sources"])
            centered_retry = False
            centered_rays = rays_per_tile + 1
            can_center_retry = (
                verification_scope == "components" and
                rays_per_tile % 2 == 0 and
                (retry_ray_ceiling == 0 or
                 retry_ray_ceiling >= 2 * centered_rays))
            if (requires_rediscovery and not native_tiles and
                    local.get("complete", False) and
                    local.get("critical_complete", False) and
                    can_center_retry):
                # Base rays sample bin centres. An even count brackets the
                # witness-centred page midpoint and can miss a sufficiently
                # narrow feature which produced the original coarse witness.
                # Retry only that otherwise-incomplete page with an odd count,
                # which samples the midpoint exactly. This remains one bounded
                # native call and does not retain scratch from the first pass.
                retry_options = dict(options)
                retry_options["horizontal_rays"] = centered_rays
                retry_options["vertical_rays"] = centered_rays
                retry_options["max_rays"] = 2 * centered_rays
                if cancelled is not None and cancelled():
                    hard_stop_reason = "cancelled"
                    processed -= 1
                    break
                try:
                    local = self.screen_slice_transitions(
                        bounds=tile_bounds, **plane, **retry_options)
                except KeyboardInterrupt:
                    hard_stop_reason = "cancelled"
                    processed -= 1
                    break
                native_tiles = local.get("critical_tiles", ())
                centered_retry = True
                centered_retries += 1
            page_complete = bool(local.get("complete", False) and
                                 local.get("critical_complete", False) and
                                 (native_tiles or not requires_rediscovery))
            page_stop_reason = local.get("critical_stop_reason", "unknown")
            if (requires_rediscovery and not native_tiles and
                    page_stop_reason == "none"):
                page_stop_reason = "source_not_rediscovered"
            subdivision_children = []
            if not page_complete:
                effective_stop_reason = (
                    page_stop_reason if page_stop_reason != "none" else
                    local.get("stop_reason", "unknown"))
                if (verification_scope == "full_view" and
                        int(tile.get("subdivision_depth", 0)) <
                        max_subdivision_depth and
                        effective_stop_reason in
                        _REFINABLE_ARRANGEMENT_STOP_REASONS):
                    subdivision_children = _subdivide_arrangement_tile(
                        tile, min_tile_span=min_tile_span,
                        parent_tile_index=tile_index)
                if subdivision_children:
                    new_children.extend(subdivision_children)
                    subdivided_pages += 1
                else:
                    incomplete_pages += 1
                    batch_incomplete_pages += 1
            elif verification_scope == "full_view":
                verified_arrangement_pages += 1
            tile.update(
                processed=True, complete=page_complete,
                subdivided=bool(subdivision_children),
                subdivision_child_count=len(subdivision_children),
                native_critical_tile_count=len(native_tiles),
                native_stop_reason=page_stop_reason)
            result["verification_pages"].append({
                "tile_index": tile_index,
                "complete": page_complete,
                "stop_reason": local.get("stop_reason", "unknown"),
                "critical_stop_reason": page_stop_reason,
                "critical_tile_count": len(native_tiles),
                "critical_finding_count": len(
                    local.get("critical_findings", ())),
                "peak_critical_scratch_bytes": local.get(
                    "peak_critical_scratch_bytes", 0),
                "witness_centered_retry": centered_retry,
                "subdivided": bool(subdivision_children),
                "subdivision_child_count": len(subdivision_children),
                "subdivision_depth": int(tile.get(
                    "subdivision_depth", 0)),
            })
            for finding in local.get("critical_findings", ()):
                uv = finding.get("uv", (None, None))
                identity = tuple(repr(finding.get(name)) for name in (
                    "category", "subtype", "universe_id", "current_cell_id",
                    "after_cell_id", "source_cell_id", "source_surface_id",
                    "primary_surface_id", "source_occurrence_key",
                    "source_universe_occurrence_key")) + tuple(
                        round(float(item), 12) if item is not None else None
                        for item in uv)
                if identity in seen_findings:
                    continue
                seen_findings.add(identity)
                if len(result["critical_findings"]) >= max_findings:
                    finding_omissions += 1
                    continue
                retained = dict(finding)
                retained["native_tile_index"] = retained.get("tile_index")
                retained["tile_index"] = tile_index
                retained["verification_tile_index"] = tile_index
                result["critical_findings"].append(retained)
            result["critical_tiles"].append(tile)
            if progress is not None:
                progress(prior_processed + processed,
                         known_tile_count + len(new_children))

        next_offset = offset + processed
        if verification_scope == "full_view":
            consumed_pending = min(processed, scheduled_pending_count)
            consumed_base = max(0, processed - scheduled_pending_count)
            base_next_after = base_next + consumed_base
            pending_after = [
                _copy_arrangement_tile(tile)
                for tile in pending_tiles[consumed_pending:]]
            pending_after.extend(new_children)
            queued_after = (
                len(pending_after) + len(all_tiles) - base_next_after)
            has_more = queued_after > 0
        else:
            base_next_after = 0
            pending_after = []
            queued_after = len(all_tiles) - next_offset
            has_more = next_offset < len(all_tiles)
        if finding_omissions:
            stop_reason = "max_findings"
        elif hard_stop_reason != "none":
            stop_reason = hard_stop_reason
        elif incomplete_pages:
            stop_reason = "incomplete_pages"
        elif has_more:
            stop_reason = "max_tiles"
        else:
            stop_reason = "none"
        batch_complete = (
            processed == len(batch_tiles) and batch_incomplete_pages == 0 and
            hard_stop_reason == "none" and
            (bool(batch_tiles) or not has_more))
        verification_complete = bool(
            not has_more and incomplete_pages == 0 and
            finding_omissions == 0 and hard_stop_reason == "none")
        result.update(
            verification_tiles_processed=prior_processed + processed,
            verification_tile_count=(
                prior_processed + processed + queued_after),
            verification_tiles_queued=queued_after,
            omitted_verification_tile_candidate_count=
                queued_after,
            verification_next_tile_offset=(next_offset if has_more else None),
            verification_has_more=has_more,
            verification_batch_complete=batch_complete,
            critical_tiles_processed=prior_processed + processed,
            critical_tile_count=len(result["critical_tiles"]),
            critical_tile_source_count=sum(
                len(tile["sources"]) for tile in result["critical_tiles"]),
            incomplete_verification_page_count=incomplete_pages,
            subdivided_verification_page_count=subdivided_pages,
            verified_arrangement_page_count=verified_arrangement_pages,
            verification_centered_retry_count=centered_retries,
            verification_parallel_batch_count=parallel_batches,
            verification_peak_parallel_workers=peak_parallel_workers,
            verification_peak_parallel_scratch_bytes=peak_parallel_scratch,
            omitted_critical_finding_count=finding_omissions,
            critical_finding_count=len(result["critical_findings"]),
            critical_exhaustive_chain_hits=exhaustive_chain_hits,
            critical_boundary_evidence_count=sum(
                bool(finding.get("boundary_pieces"))
                for finding in result["critical_findings"]),
            omitted_critical_boundary_evidence_count=sum(
                bool(finding.get("boundary_evidence_truncated", False))
                for finding in result["critical_findings"]),
            verification_complete=verification_complete,
            verification_stop_reason=stop_reason,
            critical_complete=verification_complete,
            critical_stop_reason=stop_reason,
            complete=bool(result["screen_complete"] and verification_complete),
            arrangement_complete=(
                verification_complete
                if verification_scope == "full_view" else False),
            occurrence_enumeration_mode=(
                "exhaustive_region_chain_v1"
                if requested_occurrence_discovery == "exhaustive" else
                ("sampled_seed_paths" if verification_scope == "full_view"
                 else "component_guided")),
            occurrence_enumeration_complete=bool(
                verification_scope == "full_view" and
                requested_occurrence_discovery == "exhaustive" and
                verification_complete),
            arrangement_next_base_tile_offset=(
                base_next_after if verification_scope == "full_view" else None),
            arrangement_pending_tiles=(
                pending_after if verification_scope == "full_view" else []),
            arrangement_pending_tile_count=(
                len(pending_after) if verification_scope == "full_view" else 0),
            arrangement_base_tiles_queued=(
                len(all_tiles) - base_next_after
                if verification_scope == "full_view" else 0),
        )
        return result

    def verify_slice_arrangement(
            self, screen_result: Mapping[str, Any], **options) -> Dict[str, Any]:
        """Analyze supported 2D arrangements throughout bounded pages.

        This is the explicit whole-viewport counterpart to component-guided
        verification. Every implicit grid page forces native analytical
        critical analysis, even when the coarse ray screen found no witness.
        Concrete universe occurrences use the policy captured in
        ``tile_options``. Sampled discovery remains bounded analytical evidence;
        exhaustive discovery can establish complete occurrence enumeration only
        when every page and hierarchy traversal finishes within its limits.
        All limits, pagination, resume, cancellation, and parallel options are
        forwarded to :meth:`verify_slice_transition_components`. Resource-
        saturated pages are subdivided by default through at most four levels;
        set ``max_subdivision_depth=0`` to retain terminal incomplete pages.
        """
        if "verification_scope" in options:
            raise ValueError(
                "verify_slice_arrangement fixes verification_scope='full_view'")
        options.setdefault("max_subdivision_depth", 4)
        return self.verify_slice_transition_components(
            screen_result, verification_scope="full_view", **options)

    def ray_coverage(self, origins, directions, t_max: float, *,
                     domain: Optional[Tuple[float, float]] = None,
                     report_exterior: bool = False,
                     direction_tags=None, transverse_coordinates=None,
                     max_rows: int = 0, max_intervals: int = 0,
                     max_owners: int = 0, max_output_bytes: int = 0,
                     max_refinement_depth: int = 0, refine_signals: int = 0,
                     endpoint_displacement: float = 0.0,
                     crossing_density: int = 0,
                     min_transverse_spacing: float = 0.0) -> RayCoverageResult:
        """Classify complete ownership along a batch of rays.

        ``origins`` and ``directions`` are array-like of shape ``(n_rays, 3)``;
        directions are normalized as in :meth:`Model.trace_many`. Every
        elementary interval is reported with *all* the concrete owners claiming
        it, so gaps and overlaps become visible — unlike :meth:`Model.trace`,
        which resolves each interval to one owner and cannot show that no cell,
        or more than one, claimed the space.

        Args:
            t_max: Finite, positive distance to classify along each ray.
            domain: ``(t_min, t_max)`` interval along each ray inside which
                ownership is required. Without it, every unowned interval is
                reported as a ``gap``.
            report_exterior: Emit ``allowed_exterior`` intervals rather than
                omitting them. Requires ``domain``.
            direction_tags: Optional per-ray ``uint8`` provenance labels.
            transverse_coordinates: Optional per-ray transverse coordinates,
                used to order and to refine rows.
            max_refinement_depth: Enable deterministic midpoint refinement.
                Refined rows are published between the requested rows, so the
                result's ``row_count`` may exceed ``len(origins)``.
            refine_signals: Bitmask of ``AnalysisApi.REFINE_*`` probe signals.
                0 selects signature difference alone, which cannot see a
                boundary that moves without changing owner identity.

        Returns:
            A :class:`RayCoverageResult`. Check
            :attr:`RayCoverageResult.converged` before reporting a refined
            sample as complete.
        """
        import numpy as np
        model = self._model
        origins = np.ascontiguousarray(origins, dtype=float)
        directions = np.ascontiguousarray(directions, dtype=float)
        if (origins.ndim != 2 or directions.ndim != 2
                or origins.shape != directions.shape or origins.shape[1:] != (3,)):
            raise ValueError("origins and directions must have matching shape (n_rays, 3)")
        norms = np.linalg.norm(directions, axis=1)
        if np.any(norms < 1e-10):
            raise ValueError("directions must be non-zero")
        directions = directions / norms[:, None]
        if not (t_max > 0.0 and math.isfinite(t_max)):
            raise ValueError("t_max must be finite and positive")
        if report_exterior and domain is None:
            raise ValueError("report_exterior requires an explicit domain")
        if direction_tags is not None:
            direction_tags = np.ascontiguousarray(direction_tags, dtype=np.uint8)
        if transverse_coordinates is not None:
            transverse_coordinates = np.ascontiguousarray(transverse_coordinates, dtype=float)
        model._ensure_query_caches()
        return RayCoverageResult(model._sys.ray_coverage_slice(
            origins, directions, float(t_max),
            direction_tags=direction_tags,
            transverse_coordinates=transverse_coordinates,
            domain=None if domain is None else (float(domain[0]), float(domain[1])),
            report_exterior=bool(report_exterior),
            max_rows=int(max_rows), max_intervals=int(max_intervals),
            max_owners=int(max_owners), max_output_bytes=int(max_output_bytes),
            max_refinement_depth=int(max_refinement_depth),
            refine_signals=int(refine_signals),
            endpoint_displacement=float(endpoint_displacement),
            crossing_density=int(crossing_density),
            min_transverse_spacing=float(min_transverse_spacing)))

    @staticmethod
    def _axis_plane(axis: str, value: float):
        """Convert an axis-aligned slice to (origin, normal, up).

        Mirrors the bounds convention of :meth:`SliceApi.curves`: for axis 'z'
        bounds are (x_min, x_max, y_min, y_max), so the in-plane axes are
        (x, y); for 'y' they are (x, z); for 'x' they are (y, z).
        """
        # The C slice plane derives v_axis from `up` and u_axis = v_axis x normal
        # (right-handed). These choices reproduce the axis-aligned convention of
        # alea_slice_plane_init_axis: z -> (u=x, v=y), y -> (u=x, v=z),
        # x -> (u=y, v=z). The y normal is flipped so the cross product keeps
        # u pointing along +x rather than -x.
        if axis == "z":
            return (0.0, 0.0, value), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)
        if axis == "y":
            return (0.0, value, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)
        return (value, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)

    def bounding_sphere(self, tolerance=1.0):
        self._model._ensure_sys()
        return self._model._sys.compute_bounding_sphere(tolerance)

    def estimate_volumes(
        self,
        n_rays: int = 100000,
        *,
        seed: int = 42,
        rng: str = "philox4x32-10",
        workers: Optional[int] = None,
        target_rel_error: Optional[float] = None,
        max_rays: Optional[int] = None,
        batch_size: int = 10000,
        progress: Optional[Callable[[int, int, float], bool]] = None,
        center=None,
        radius: float = 0.0,
    ):
        """Estimate physical volumes per concrete hierarchical placement.

        An explicit enclosing sphere is required: supply a positive ``radius``
        and optionally ``center=(x, y, z)`` (default: origin). It must enclose
        every finite physical placement; enclosure is the caller's responsibility.

        ``seed`` selects a ray-indexed reproducible sample stream. ``rng`` may
        be ``"philox4x32-10"`` (the production default) or
        ``"legacy-lcg32"`` for comparisons with earlier results. ``workers``
        limits parallel execution (``None`` uses the runtime default). When
        ``target_rel_error`` is supplied, estimation stops at a batch boundary
        once every physical path reaches the target, or at ``max_rays``. A
        truthy return from ``progress(completed, maximum, max_error)`` cancels
        the run successfully and returns the partial estimate.

        The returned dict includes path-aligned ``volumes`` and ``rel_errors``
        plus an execution receipt: ``rays_completed``, worker counts,
        ``maximum_relative_error``, ``converged``, ``cancelled``, and the RNG
        algorithm/address-version needed to reproduce the sample stream.
        """
        self._model._ensure_query_caches()
        return self._model._sys.estimate_volumes(
            n_rays=n_rays,
            seed=seed,
            rng=rng,
            workers=0 if workers is None else workers,
            target_rel_error=target_rel_error,
            max_rays=max_rays,
            batch_size=batch_size,
            progress=progress,
            center=None if center is None else tuple(center),
            radius=radius,
        )

    def volume_path_at_point(self, x, y, z):
        """Resolve a world-space point to its concrete volume path, or None."""
        self._model._ensure_query_caches()
        return self._model._sys.volume_path_at_point(x, y, z)

class BackendApi:
    """Low-level backend controls for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    @property
    def config(self) -> Dict[str, Any]:
        self._model._ensure_sys()
        return self._model._sys.get_config()

    @config.setter
    def config(self, settings: Dict[str, Any]) -> None:
        if not isinstance(settings, dict):
            raise TypeError("backend config must be a dict")
        self._model._ensure_sys()
        allowed = set(self._model._sys.get_config())
        unknown = sorted(set(settings) - allowed)
        if unknown:
            raise ValueError(
                "unknown backend config key(s): " + ", ".join(unknown)
            )
        self._model._sys.set_config(settings)

    def set_verbose(self, enabled: bool) -> None:
        self._model._ensure_sys()
        self._model._sys.set_verbose(enabled)

    def build_spatial_index(self) -> 'Model':
        self._model._ensure_sys()
        self._model._sys.build_spatial_index()
        return self._model

    @property
    def volume_path_count(self) -> int:
        """Number of concrete hierarchical volume paths."""
        if self._model._sys is None:
            return 0
        try:
            return self._model._sys.volume_path_count
        except (AttributeError, RuntimeError):
            return 0

    def query_acceleration_stats(self) -> Dict[str, Any]:
        """Inspect the built query-acceleration structure.

        Returns a dict with the hierarchical placement/BLAS/transform/memory
        counts. Builds query acceleration if needed.
        """
        self._model._ensure_query_caches()
        return self._model._sys.query_acceleration_stats()

    def surface_reference_stats(self) -> Dict[str, Any]:
        """Inspect the exact surface-card to cell-reference index.

        The reported reference count is not affected by the pairwise neighbor
        list's dense-surface cutoff or cell-pair deduplication. Builds query
        acceleration if needed.
        """
        self._model._ensure_query_caches()
        return self._model._sys.surface_reference_stats()


@dataclass
class Universe:
    """Live view of a universe defined by a model's cells.

    A universe is the set of cells whose :attr:`~Cell.universe` is this
    universe's ID.  The view is model-bound, so it also works for imported
    models and reflects cells added after the view was obtained.

    A universe definition can be placed more than once through fills or
    lattices. :meth:`plot` therefore uses the universe's local coordinates;
    it does not select one particular world-space placement.
    """
    id: int
    name: Optional[str] = None
    _model: Optional['Model'] = field(default=None, repr=False, compare=False)

    @property
    def cells(self) -> CellCollection:
        """Live collection of cells belonging to this universe."""
        if self._model is None:
            raise RuntimeError("Universe is not attached to a Model")
        return self._model.cells.filter(universe=self.id)

    @property
    def cell_count(self) -> int:
        """Number of cells currently belonging to this universe."""
        return len(self.cells)

    def plot(self, **kwargs):
        """Plot this universe in its local coordinate system.

        Keyword arguments are the same as :meth:`Model.plot`.  The universe
        is extracted as a standalone model before plotting, so a reusable
        universe is never assigned an arbitrary fill or lattice placement.
        """
        if self._model is None:
            raise RuntimeError("Universe is not attached to a Model")
        return self._model.extract_universe(self.id).plot(**kwargs)

    def coverage_at(self, x: float, y: float, z: float, *,
                    universe_depth: int = -1,
                    max_hits: int = 256) -> Dict[str, Any]:
        """Classify ownership from a point in this universe's local frame."""
        if self._model is None:
            raise RuntimeError("Universe is not attached to a Model")
        return self._model.analysis._coverage_at(
            x, y, z, starting_universe=self.id,
            universe_depth=universe_depth, max_hits=max_hits)


@dataclass(frozen=True)
class Transform:
    """Model-bound handle to an MCNP geometry transform.

    Transform values are supplied to :meth:`Model.add_transform` using MCNP's
    three-to-thirteen-value transform representation.  Pass this handle to
    :meth:`Cell.fill_with`; its numeric :attr:`id` remains available when an
    external format requires the underlying transform number.
    """
    id: int
    _model: 'Model' = field(repr=False)


class Model:
    """Complete geometry model.

    The Model class is the main container for a CSG geometry. It holds
    cells, materials, universes, and provides methods for export to
    various formats.

    Example:
        model = Model()

        # Add surfaces (optional - can use inline)
        fuel_surf = Sphere(0, 0, 0, radius=0.5)

        # Add cells
        model.add_cell(
            region=-fuel_surf,  # Inside sphere
            material=1,
            density=10.5,
            name="fuel"
        )

        # Export
        model.export_mcnp("geometry.inp")
    """

    def __init__(self, title: str = "aleathor Model"):
        """
        Args:
            title: Model title (used in exports).
        """
        self._sys = None
        self._title = ""
        self._document_name: Optional[str] = None
        self._comments: Optional[str] = None
        self.title = title
        self._materials: Dict[int, Material] = {}
        # Cache live universe views and their optional Python-side names.
        # Membership is always derived from cells, never from this mapping.
        self._universes: Dict[int, Universe] = {}
        self._surfaces: Dict[int, 'Surface'] = {}

        # Python-side metadata (not stored in C)
        self._names: Dict[int, Optional[str]] = {}       # cell_id -> name
        # MCNP particle importance lives in the native mcnp_model sidecar.
        # This revision only invalidates derived raster lookup caches.
        self._importance_revision = 0
        self._importance_lookup_cache = None
        self._regions: Dict[int, 'Region'] = {}           # cell_id -> Region (optional)

        # File/string loaders attach a lazy, stable source identity here.  The
        # digest is used by resumable diagnostics without affecting programmatic
        # models or forcing large source files to be read a second time at load.
        self._source_path = None
        self._source_stat = None
        self._source_format = None
        self._source_sha256 = None

        # Monotonic identity for in-memory ownership geometry. Diagnostics
        # retain the revision they verified so an edit cannot leave an old
        # clean verdict looking current. Listeners are weak: opening a viewer
        # must not keep its session alive after the UI is closed.
        self._geometry_revision = 0
        self._geometry_revision_listeners = {}
        self._next_geometry_revision_listener = 0

        # Cell wrappers must identify a logical cell, never a mutable native
        # array slot.  Numeric IDs may change during a supported renumbering,
        # so the model owns a separate, monotonic identity token.
        self._cell_token_by_id: Dict[int, int] = {}
        self._cell_id_by_token: Dict[int, int] = {}
        self._cell_index_by_token: Dict[int, int] = {}
        self._next_cell_token = 0

        # Material MCNP ID -> C material index mapping
        self._material_index_map: Dict[int, int] = {}
        # The native material density convention encodes units in the sign.
        # Zero and an unset density have no sign, so retain the explicitly
        # selected unit here until a nonzero value can encode it natively.
        self._material_density_units: Dict[int, str] = {}
        self._mixture_names: Dict[int, str] = {}  # mixture_id -> name

        # Cache keyed by (surface_id, positive) since sense is stored on node
        self._halfspace_node_cache: Dict[Tuple[int, bool], int] = {}

    @property
    def title(self) -> str:
        """Human-readable model title preserved by native ALEA I/O."""
        return self._title

    @title.setter
    def title(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("title must be a string")
        self._title = value
        if self._sys is not None:
            self._sync_native_metadata()

    @property
    def document_name(self) -> Optional[str]:
        """Optional machine-oriented ALEA document name."""
        return self._document_name

    @document_name.setter
    def document_name(self, value: Optional[str]) -> None:
        if value is not None and not isinstance(value, str):
            raise TypeError("document_name must be a string or None")
        self._document_name = value
        if self._sys is not None:
            self._sync_native_metadata()

    @property
    def comments(self) -> Optional[str]:
        """Optional model-level comments preserved by native ALEA I/O."""
        return self._comments

    @comments.setter
    def comments(self, value: Optional[str]) -> None:
        if value is not None and not isinstance(value, str):
            raise TypeError("comments must be a string or None")
        self._comments = value
        if self._sys is not None:
            self._sync_native_metadata()

    def _sync_native_metadata(self) -> None:
        self._sys.model_set_metadata(
            name=self._document_name,
            title=self._title,
            comments=self._comments,
        )

    @property
    def geometry_revision(self) -> int:
        """Monotonic revision of cell-ownership geometry in this model."""
        return self._geometry_revision

    def _add_geometry_revision_listener(self, callback: Callable[[int], None]) -> int:
        """Register a weak callback used by live views; return its removal token."""
        self._next_geometry_revision_listener += 1
        token = self._next_geometry_revision_listener
        try:
            reference = weakref.WeakMethod(callback)
        except TypeError:
            reference = weakref.ref(callback)
        self._geometry_revision_listeners[token] = reference
        return token

    def _remove_geometry_revision_listener(self, token: int) -> None:
        self._geometry_revision_listeners.pop(token, None)

    def _mark_geometry_changed(self) -> None:
        """Advance geometry identity and notify any live diagnostic sessions."""
        self._geometry_revision += 1
        dead = []
        for token, reference in tuple(self._geometry_revision_listeners.items()):
            callback = reference()
            if callback is None:
                dead.append(token)
            else:
                try:
                    callback(self._geometry_revision)
                except Exception:
                    # A presentation listener must never turn a completed
                    # native geometry mutation into an apparent failure.
                    pass
        for token in dead:
            self._geometry_revision_listeners.pop(token, None)

    def _ensure_sys(self):
        """Ensure internal C system exists."""
        if self._sys is None:
            if _alea is None:
                raise RuntimeError("C extension not available")
            self._sys = _alea.System()
            self._sync_native_metadata()

    def _cell_token(self, cell_id: int) -> int:
        """Return the stable identity token for a live native cell ID."""
        token = self._cell_token_by_id.get(cell_id)
        if token is None:
            self._next_cell_token += 1
            token = self._next_cell_token
            self._cell_token_by_id[cell_id] = token
            self._cell_id_by_token[token] = cell_id
        return token

    def _cell_identity_at(self, index: int) -> Tuple[int, int]:
        """Capture ``(cell_id, token)`` before returning a public handle."""
        self._ensure_sys()
        cell_id = self._sys.get_cell_id(index)
        token = self._cell_token(cell_id)
        self._cell_index_by_token[token] = index
        return cell_id, token

    def _resolve_cell_token(self, token: int) -> Tuple[int, int]:
        """Resolve a stable token to its current native ``(index, ID)``."""
        cell_id = self._cell_id_by_token.get(token)
        if cell_id is None:
            raise ReferenceError("cell has been removed from its model")
        index = self._cell_index_by_token.get(token)
        if (index is None or index < 0 or index >= self._sys.cell_count
                or self._sys.get_cell_id(index) != cell_id):
            index = self._sys.cell_find(cell_id)
        # Some derived native systems do not have their ID lookup prepared.
        # Fall back only when the cached O(1) slot and native lookup both miss.
        if index is None:
            index = next((i for i in range(self._sys.cell_count)
                          if self._sys.get_cell_id(i) == cell_id), None)
        if index is None:
            # A native structural operation removed the cell.  Retire the
            # identity so reuse of its number cannot revive an old handle.
            self._cell_id_by_token.pop(token, None)
            self._cell_index_by_token.pop(token, None)
            if self._cell_token_by_id.get(cell_id) == token:
                self._cell_token_by_id.pop(cell_id, None)
            raise ReferenceError("cell has been removed from its model")
        self._cell_index_by_token[token] = index
        return index, cell_id

    def _retire_cell_id(self, cell_id: int) -> None:
        token = self._cell_token_by_id.pop(cell_id, None)
        if token is not None:
            self._cell_id_by_token.pop(token, None)
            self._cell_index_by_token.pop(token, None)

    def _remap_cell_ids(self, mapping: Mapping[int, int]) -> None:
        """Reconcile stable cell identities and ID-keyed Python metadata."""
        old_tokens = dict(self._cell_token_by_id)
        for old_id, new_id in mapping.items():
            token = old_tokens.get(old_id)
            if token is not None:
                self._cell_token_by_id.pop(old_id, None)
                self._cell_token_by_id[new_id] = token
                self._cell_id_by_token[token] = new_id

        def remap_keys(values):
            return {mapping.get(key, key): value for key, value in values.items()}

        self._names = remap_keys(self._names)
        self._regions = remap_keys(self._regions)

    def _refresh_native_geometry_views(self) -> None:
        """Discard Python geometry views invalidated by a native rewrite."""
        self._surfaces.clear()
        self._halfspace_node_cache.clear()
        self._regions.clear()
        if self._sys is None:
            return
        from .io import _ImportedRegion
        for index in range(self._sys.cell_count):
            info = self._sys.get_cell_by_index(index)
            self._regions[info['cell_id']] = _ImportedRegion(
                self._sys, info['root_node'])

    def _ensure_query_caches(self):
        """Ensure C system exists and query acceleration caches are built.

        Called by query methods (point lookups, raycasts, slices, volume
        estimation). The C entry point is idempotent: once a cache bit is
        set, subsequent calls reduce to atomic checks.
        """
        self._ensure_sys()
        self._sys.prepare_query_acceleration()

    def _is_mixture(self, material_id: int) -> bool:
        """Check if a material ID refers to a mixture."""
        if self._sys is None:
            return False
        return self._sys.find_mixture_by_id(material_id) is not None

    def _ensure_material(self, material_id: int) -> int:
        """Ensure a material is registered in the C system.

        Returns the C material index for the given MCNP material ID.
        Returns -1 for void (material_id == 0) or mixtures.
        """
        if isinstance(material_id, bool) or not isinstance(material_id, int):
            raise TypeError("material must be an integer ID or Material")
        if material_id < 0:
            raise ValueError("material ID must be non-negative")
        if material_id == 0:
            return -1
        # Mixtures are separate — don't register as material
        if self._is_mixture(material_id):
            return -1
        if material_id not in self._material_index_map:
            self._ensure_sys()
            existing = self._sys.find_material_by_id(material_id)
            self._material_index_map[material_id] = (
                existing if existing is not None
                else self._sys.add_material(material_id)
            )
        return self._material_index_map[material_id]

    @staticmethod
    def _surface_signature(surface: 'Surface') -> Tuple[Any, ...]:
        from .surfaces import Plane
        if isinstance(surface, Plane):
            return (Plane, (surface.a, surface.b, surface.c, surface.d),
                    surface.boundary)
        return (type(surface), tuple(surface._get_params()), surface.boundary)

    def _validate_surface_definition(self, surface: 'Surface') -> None:
        """Reject reuse of a surface ID for a different definition."""
        existing = self._surfaces.get(surface.id)
        if existing is None and self._sys is not None:
            native_ids = self._sys.get_surface_ids()
            if surface.id in native_ids:
                from .io import _build_surface_from_node
                existing = _build_surface_from_node(self._sys, surface.id)
                if existing is not None:
                    self._surfaces[surface.id] = existing
        if (existing is not None
                and self._surface_signature(existing)
                != self._surface_signature(surface)):
            raise ValueError(
                f"surface ID {surface.id} is already registered with a "
                "different geometry or boundary condition")

    def _get_or_create_halfspace_node(self, surface: 'Surface', positive: bool) -> int:
        """Get or create a CSG node for a halfspace (surface + sense).

        Uses the csg_thor_*_surface functions which create surfaces with both
        positive and negative halfspace nodes, properly registered for raycast.
        """
        self._ensure_sys()
        self._validate_surface_definition(surface)

        cache_key = (surface.id, positive)
        if cache_key in self._halfspace_node_cache:
            return self._halfspace_node_cache[cache_key]

        # Check if surface already created (with opposite sense)
        opposite_key = (surface.id, not positive)
        if opposite_key in self._halfspace_node_cache:
            # Surface already exists, get nodes from cache
            # (both were cached when surface was created)
            return self._halfspace_node_cache[cache_key]

        # Create surface using *_surface functions (returns index, pos_node, neg_node)
        from .surfaces import (
            Plane, Sphere, XCylinder, YCylinder, ZCylinder,
            XCone, YCone, ZCone, RPP, RCC,
            XTorus, YTorus, ZTorus, Quadric, TRC, ELL, REC, WED, RHP, Box
        )

        if isinstance(surface, Sphere):
            _, pos_node, neg_node = self._sys.sphere_surface(
                surface.id, surface.x0, surface.y0, surface.z0, surface.radius
            )
        elif isinstance(surface, ZCylinder):
            _, pos_node, neg_node = self._sys.cylinder_z_surface(
                surface.id, surface.x0, surface.y0, surface.radius
            )
        elif isinstance(surface, XCylinder):
            _, pos_node, neg_node = self._sys.cylinder_x_surface(
                surface.id, surface.y0, surface.z0, surface.radius
            )
        elif isinstance(surface, YCylinder):
            _, pos_node, neg_node = self._sys.cylinder_y_surface(
                surface.id, surface.x0, surface.z0, surface.radius
            )
        elif isinstance(surface, ZCone):
            _, pos_node, neg_node = self._sys.cone_z_surface(
                surface.id, surface.x0, surface.y0, surface.z0, surface.t_sq,
                surface.sheet
            )
        elif isinstance(surface, XCone):
            _, pos_node, neg_node = self._sys.cone_x_surface(
                surface.id, surface.x0, surface.y0, surface.z0, surface.t_sq,
                surface.sheet
            )
        elif isinstance(surface, YCone):
            _, pos_node, neg_node = self._sys.cone_y_surface(
                surface.id, surface.x0, surface.y0, surface.z0, surface.t_sq,
                surface.sheet
            )
        elif isinstance(surface, ZTorus):
            _, pos_node, neg_node = self._sys.torus_z_surface(
                surface.id, surface.x0, surface.y0, surface.z0,
                surface.major_radius, surface.minor_radius
            )
        elif isinstance(surface, XTorus):
            _, pos_node, neg_node = self._sys.torus_x_surface(
                surface.id, surface.x0, surface.y0, surface.z0,
                surface.major_radius, surface.minor_radius
            )
        elif isinstance(surface, YTorus):
            _, pos_node, neg_node = self._sys.torus_y_surface(
                surface.id, surface.x0, surface.y0, surface.z0,
                surface.major_radius, surface.minor_radius
            )
        elif isinstance(surface, RPP):
            _, pos_node, neg_node = self._sys.box_surface(
                surface.id,
                surface.xmin, surface.xmax,
                surface.ymin, surface.ymax,
                surface.zmin, surface.zmax
            )
        elif isinstance(surface, RCC):
            _, pos_node, neg_node = self._sys.rcc_surface(
                surface.id,
                surface.base_x, surface.base_y, surface.base_z,
                surface.height_x, surface.height_y, surface.height_z,
                surface.radius
            )
        elif isinstance(surface, TRC):
            _, pos_node, neg_node = self._sys.trc_surface(
                surface.id,
                surface.base_x, surface.base_y, surface.base_z,
                surface.height_x, surface.height_y, surface.height_z,
                surface.base_radius, surface.top_radius
            )
        elif isinstance(surface, ELL):
            _, pos_node, neg_node = self._sys.ell_surface(
                surface.id,
                surface.v1_x, surface.v1_y, surface.v1_z,
                surface.v2_x, surface.v2_y, surface.v2_z,
                surface.major_axis_len
            )
        elif isinstance(surface, REC):
            _, pos_node, neg_node = self._sys.rec_surface(
                surface.id,
                surface.base_x, surface.base_y, surface.base_z,
                surface.height_x, surface.height_y, surface.height_z,
                surface.axis1_x, surface.axis1_y, surface.axis1_z,
                surface.axis2_x, surface.axis2_y, surface.axis2_z
            )
        elif isinstance(surface, WED):
            _, pos_node, neg_node = self._sys.wed_surface(
                surface.id,
                surface.vertex_x, surface.vertex_y, surface.vertex_z,
                surface.v1_x, surface.v1_y, surface.v1_z,
                surface.v2_x, surface.v2_y, surface.v2_z,
                surface.v3_x, surface.v3_y, surface.v3_z
            )
        elif isinstance(surface, RHP):
            _, pos_node, neg_node = self._sys.rhp_surface(
                surface.id,
                surface.base_x, surface.base_y, surface.base_z,
                surface.height_x, surface.height_y, surface.height_z,
                surface.r1_x, surface.r1_y, surface.r1_z,
                surface.r2_x, surface.r2_y, surface.r2_z,
                surface.r3_x, surface.r3_y, surface.r3_z
            )
        elif isinstance(surface, Box):
            _, pos_node, neg_node = self._sys.box_general_surface(
                surface.id,
                surface.corner_x, surface.corner_y, surface.corner_z,
                surface.v1_x, surface.v1_y, surface.v1_z,
                surface.v2_x, surface.v2_y, surface.v2_z,
                surface.v3_x, surface.v3_y, surface.v3_z
            )
        elif isinstance(surface, Quadric):
            _, pos_node, neg_node = self._sys.quadric_surface(
                surface.id,
                surface.A, surface.B, surface.C,
                surface.D, surface.E, surface.F,
                surface.G, surface.H, surface.J, surface.K
            )
        elif isinstance(surface, Plane):
            _, pos_node, neg_node = self._sys.plane_surface(
                surface.id, surface.a, surface.b, surface.c, -surface.d
            )
        else:
            raise NotImplementedError(f"Surface type {type(surface)} not yet supported")

        self._sys.surface_set_boundary(surface.id, surface.boundary)

        # Cache both nodes for this surface
        self._halfspace_node_cache[(surface.id, True)] = pos_node
        self._halfspace_node_cache[(surface.id, False)] = neg_node
        self._surfaces.setdefault(surface.id, surface)

        return pos_node if positive else neg_node

    # =========================================================================
    # Cell Management
    # =========================================================================

    _IMPORTANCE_PARTICLES = frozenset(("neutron", "photon", "electron"))

    @classmethod
    def _normalize_importance(cls, importance: Optional[Mapping[str, float]]) -> Dict[str, float]:
        """Validate a particle-name to MCNP importance mapping."""
        if importance is None:
            return {}
        if not isinstance(importance, Mapping):
            raise TypeError("importance must be a mapping keyed by particle name")
        normalized = {}
        for particle, value in importance.items():
            if particle not in cls._IMPORTANCE_PARTICLES:
                allowed = ", ".join(sorted(cls._IMPORTANCE_PARTICLES))
                raise ValueError(f"unknown importance particle {particle!r}; expected: {allowed}")
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{particle} importance must be numeric") from exc
            if not math.isfinite(value):
                raise ValueError(f"{particle} importance must be finite")
            if value < 0.0:
                raise ValueError(f"{particle} importance must be non-negative")
            normalized[particle] = value
        return normalized

    def _set_cell_importance(self, cell_id: int, particle: str,
                             importance: float) -> None:
        """Update one MCNP particle importance and invalidate raster lookups."""
        if particle not in self._IMPORTANCE_PARTICLES:
            raise ValueError(f"unknown importance particle {particle!r}")
        try:
            importance = float(importance)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{particle} importance must be numeric") from exc
        if not math.isfinite(importance):
            raise ValueError(f"{particle} importance must be finite")
        if importance < 0.0:
            raise ValueError(f"{particle} importance must be non-negative")
        if self._sys is not None:
            index = self._sys.cell_find(cell_id)
            if index is not None:
                self._sys.cell_set_importance(index, particle, importance)
        self._importance_revision += 1
        self._importance_lookup_cache = None

    def _remove_cell_importance(self, cell_id: int) -> None:
        """Invalidate the raster lookup after native cell removal."""
        self._importance_revision += 1
        self._importance_lookup_cache = None

    def add_cell(self, region: 'Region', cell_id: Optional[int] = None,
                 material: Union[int, Material] = 0, density: float = 0.0,
                 density_unit: str = "g/cm3",
                 name: Optional[str] = None,
                 universe: Union[int, 'Universe'] = 0,
                 fill: Optional[Union[int, Universe]] = None,
                 importance: Optional[Mapping[str, float]] = None,
                 temperature_K: Optional[float] = None) -> Cell:
        """Add a cell to the model.

        Pushes the cell to the C backend immediately.

        Args:
            region: CSG region defining the cell.
            cell_id: Cell number (auto-assigned if None).
            material: Material object or material ID (0 for void).
            density: Material density (positive value).
            density_unit: Density unit — ``"g/cm3"`` (default) or
                ``"atoms/b-cm"``.
            name: Optional cell name.
            universe: Universe this cell belongs to (an ID or Universe view).
            fill: Universe object or universe ID to fill this cell with
                (or None for no fill).
            importance: Mapping of particle name to MCNP importance, e.g.
                ``{'neutron': 1.0, 'photon': 0.0}``.
            temperature_K: Optional cell temperature in kelvin.

        Returns:
            Cell wrapper for the created cell.
        """
        if density_unit not in ("g/cm3", "atoms/b-cm"):
            raise ValueError(
                f"density_unit must be 'g/cm3' or 'atoms/b-cm', got {density_unit!r}"
            )
        try:
            density = float(density)
        except (TypeError, ValueError) as exc:
            raise TypeError("density must be numeric") from exc
        if not math.isfinite(density):
            raise ValueError("density must be finite")
        if temperature_K is not None:
            temperature_K = float(temperature_K)
            if not math.isfinite(temperature_K) or temperature_K <= 0.0:
                raise ValueError("temperature_K must be finite and positive")
        # Accept a Universe object or universe ID (like material below).
        if (hasattr(fill, '_model') and fill._model is not None
                and fill._model is not self):
            raise ValueError("fill universe belongs to a different model")
        fill = _coerce_universe_id(fill)
        if not isinstance(universe, int) and hasattr(universe, 'id'):
            if universe._model is not None and universe._model is not self:
                raise ValueError("universe belongs to a different model")
            universe = universe.id
        if isinstance(universe, bool) or not isinstance(universe, int):
            raise TypeError("universe must be a non-negative integer or Universe object")
        if universe < 0:
            raise ValueError("universe must be a non-negative integer")
        importance = self._normalize_importance(importance)

        # Accept Material object or int
        if isinstance(material, Material):
            if material._model is not self:
                raise ValueError("material belongs to a different model")
            material = material.id

        self._ensure_sys()

        # Auto-assign cell_id
        if cell_id is None:
            # Use C cell count + existing IDs to find next available
            existing_ids = set(self._names.keys())
            for i in range(self._sys.cell_count):
                existing_ids.add(self._sys.get_cell_id(i))
            cell_id = max(existing_ids, default=0) + 1
        else:
            if isinstance(cell_id, bool) or not isinstance(cell_id, int):
                raise TypeError("cell_id must be a positive integer or None")
            if cell_id <= 0 or cell_id > 2_147_483_647:
                raise ValueError("cell_id must be between 1 and 2147483647")
            if (self._sys.cell_find(cell_id) is not None
                    or any(self._sys.get_cell_id(i) == cell_id
                           for i in range(self._sys.cell_count))):
                raise ValueError(f"cell ID {cell_id} is already in use")

        # Register material in C
        mat_index = self._ensure_material(material)

        # Reject all ID conflicts before creating any native surface or cell.
        for surface in region.get_surfaces():
            self._validate_surface_definition(surface)

        # Build CSG node from Python Region
        node_id = region._to_csg(self)

        # Signed density for C
        signed_density = -abs(density) if density_unit == "g/cm3" else abs(density)

        # Push to C
        index = self._sys.add_cell(
            cell_id, node_id,
            material_index=mat_index,
            density=signed_density,
            universe_id=universe
        )
        if temperature_K is not None:
            self._sys.cell_set_temperature(index, temperature_K)

        # Apply mixture if material is a mixture
        if isinstance(material, int) and material != 0 and self._is_mixture(material):
            self._sys.cell_set_mixture(index, material)

        # Apply fill
        if fill is not None:
            self._sys.set_fill(index, fill, 0)

        # Store Python-side metadata
        self._names[cell_id] = name
        if name is not None:
            self._sys.cell_set_name(index, name)
        for particle, value in importance.items():
            self._set_cell_importance(cell_id, particle, value)
        self._regions[cell_id] = region

        # Track surfaces
        for surface in region.get_surfaces():
            self._surfaces.setdefault(surface.id, surface)

        self._mark_geometry_changed()
        return Cell(self, index)

    def insert_component(self, cells: Sequence[Mapping[str, Any]], *,
                         universe: Union[int, 'Universe'] = 0,
                         simplify: bool = True) -> Dict[str, Any]:
        """Insert cells directly into a universe, carving them out of its
        pre-existing ordinary cells.

        ``cells`` is a non-empty sequence of dictionaries accepted by
        :meth:`add_cell`.  Each dictionary must supply ``region`` and may
        supply ``cell_id``, ``material``, ``density``, ``density_unit``,
        ``name``, ``fill``, ``importance``, and ``temperature_K``. The new cells are all placed
        in ``universe``; they are not wrapped in a separate fill universe.

        The union of the incoming regions is subtracted from every existing
        non-lattice cell in the target universe before the incoming cells are
        added.  Thus intentional gaps between incoming cells retain the prior
        geometry.  Existing lattice cells are rejected because their current
        containment path cannot safely apply an arbitrary CSG carve mask.

        Returns a report containing the modified/removed old-cell counts and
        the inserted cell IDs.
        """
        if isinstance(cells, Mapping) or isinstance(cells, (str, bytes)):
            raise TypeError("cells must be a sequence of cell-spec dictionaries")
        try:
            specs = [dict(spec) for spec in cells]
        except (TypeError, ValueError) as exc:
            raise TypeError("cells must be a sequence of cell-spec dictionaries") from exc
        if not specs:
            raise ValueError("cells must contain at least one component cell")

        if not isinstance(universe, int) and hasattr(universe, 'id'):
            if universe._model is not None and universe._model is not self:
                raise ValueError("universe belongs to a different model")
            universe = universe.id
        if isinstance(universe, bool) or not isinstance(universe, int) or universe < 0:
            raise ValueError("universe must be a non-negative integer or Universe object")

        allowed = {
            "region", "cell_id", "material", "density", "density_unit",
            "name", "fill", "importance", "temperature_K", "universe",
        }
        self._ensure_sys()
        existing_ids = {self._sys.get_cell_id(i) for i in range(self._sys.cell_count)}
        target_cells_before = [
            self._sys.get_cell_by_index(i)
            for i in range(self._sys.cell_count)
            if self._sys.get_cell_by_index(i)["universe_id"] == universe
        ]
        target_ids_before = {
            cell["cell_id"] for cell in target_cells_before
        }
        requested_ids: Set[int] = set()
        roots: List[int] = []

        # Reserve every explicit ID before assigning automatic ones.  Without
        # this pass an earlier automatic cell can claim an ID explicitly
        # requested by a later component cell, after which the native API
        # silently renumbers that later cell.
        for position, spec in enumerate(specs):
            cell_id = spec.get("cell_id")
            if cell_id is None:
                continue
            if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
                raise ValueError("component cell_id must be a positive integer or None")
            if cell_id in existing_ids or cell_id in requested_ids:
                raise ValueError(f"component cell_id {cell_id} is already in use")
            requested_ids.add(cell_id)

        next_id = max(existing_ids, default=0) + 1
        assigned_ids = set(requested_ids)
        for spec in specs:
            if spec.get("cell_id") is not None:
                continue
            while next_id in assigned_ids:
                next_id += 1
            spec["cell_id"] = next_id
            assigned_ids.add(next_id)
            next_id += 1

        for position, spec in enumerate(specs):
            unknown = set(spec) - allowed
            if unknown:
                raise TypeError(
                    f"component cell {position} has unsupported fields: "
                    f"{', '.join(sorted(unknown))}")
            if "region" not in spec:
                raise ValueError(f"component cell {position} is missing 'region'")
            region = spec["region"]
            if not hasattr(region, "_to_csg"):
                raise TypeError(f"component cell {position} region must be a Region")
            declared_universe = spec.pop("universe", universe)
            if hasattr(declared_universe, "id") and not isinstance(declared_universe, int):
                declared_universe = declared_universe.id
            if declared_universe != universe:
                raise ValueError("all component cells must belong to the target universe")

            density_unit = spec.get("density_unit", "g/cm3")
            if density_unit not in ("g/cm3", "atoms/b-cm"):
                raise ValueError(
                    "density_unit must be 'g/cm3' or 'atoms/b-cm'")
            try:
                density = float(spec.get("density", 0.0))
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"component cell {position} density must be numeric"
                ) from exc
            if not math.isfinite(density):
                raise ValueError(
                    f"component cell {position} density must be finite"
                )
            spec["density"] = density
            spec["importance"] = self._normalize_importance(spec.get("importance"))
            fill = spec.get("fill")
            if fill is not None:
                if (hasattr(fill, '_model') and fill._model is not None
                        and fill._model is not self):
                    raise ValueError("fill universe belongs to a different model")
                spec["fill"] = _coerce_universe_id(fill)

            # Material registration and CSG creation happen before any target
            # geometry is rewritten.
            material = spec.get("material", 0)
            if isinstance(material, Material):
                if material._model is not self:
                    raise ValueError("material belongs to a different model")
                material = material.id
                spec["material"] = material
            if isinstance(material, bool) or not isinstance(material, int):
                raise TypeError("component material must be an integer or Material")
            self._ensure_material(material)
            for surface in region.get_surfaces():
                self._validate_surface_definition(surface)
            roots.append(region._to_csg(self))

        current = roots
        while len(current) > 1:
            following = []
            for i in range(0, len(current), 2):
                if i + 1 == len(current):
                    following.append(current[i])
                else:
                    following.append(self._sys.create_union(current[i], current[i + 1]))
            current = following
        carve_root = current[0]

        # Register the component cells first, then carve only the cells that
        # existed at entry.  This is equivalent to carving then adding, but it
        # keeps imported systems safe from a mutation between the rewrite and
        # a subsequent cell append.
        original_cell_count = self._sys.cell_count
        inserted = []
        try:
            for spec in specs:
                created = self.add_cell(universe=universe, **spec)
                inserted.append(created.id)

            report = self._sys.carve_universe(
                universe, carve_root, simplify=simplify,
                cell_limit=original_cell_count,
            )
        except Exception:
            # Preserve the pre-existing geometry when the native rewrite
            # rejects the request before committing it.
            for cell_id in reversed(inserted):
                for index in range(self._sys.cell_count - 1, -1, -1):
                    if self._sys.get_cell_id(index) == cell_id:
                        self._sys.cell_remove(index)
                        break
                self._names.pop(cell_id, None)
                self._regions.pop(cell_id, None)
                self._remove_cell_importance(cell_id)
                self._retire_cell_id(cell_id)
            raise

        target_ids_after = {
            self._sys.get_cell_id(i)
            for i in range(self._sys.cell_count)
            if self._sys.get_cell_by_index(i)["universe_id"] == universe
        }
        removed_ids = sorted(target_ids_before - target_ids_after)
        for cell_id in removed_ids:
            self._names.pop(cell_id, None)
            self._regions.pop(cell_id, None)
            self._remove_cell_importance(cell_id)
            self._retire_cell_id(cell_id)

        # Surviving old cells now have native difference/simplified roots.
        # Replace their Python-side regions so Cell.region cannot expose the
        # stale pre-carve expression.
        from .io import _ImportedRegion
        for i in range(self._sys.cell_count):
            info = self._sys.get_cell_by_index(i)
            cell_id = info["cell_id"]
            if cell_id in target_ids_before and cell_id not in removed_ids:
                self._regions[cell_id] = _ImportedRegion(
                    self._sys, info["root_node"])

        report.update(universe=universe, removed_cell_ids=removed_ids,
                      inserted_cell_ids=inserted)
        return report

    def get_cell(self, cell_id: int) -> Cell:
        """Get cell by ID.

        Args:
            cell_id: Cell ID (MCNP cell number)

        Returns:
            Cell for the cell

        Raises:
            KeyError: If cell not found
        """
        self._ensure_sys()
        idx = self._sys.cell_find(cell_id)
        if idx is None:
            raise KeyError(f"Cell {cell_id} not found")
        return Cell(self, idx)

    def __getitem__(self, cell_id: int) -> Cell:
        """Get cell by ID using subscript notation.

        Args:
            cell_id: Cell ID (MCNP cell number)

        Returns:
            Cell for the cell

        Raises:
            KeyError: If cell not found

        Example:
            cell = model[10]
            print(cell.material)
        """
        return self.get_cell(cell_id)

    def remove_cell(self, cell_id: int) -> None:
        """Remove cell by ID."""
        self._ensure_sys()
        idx = self._sys.cell_find(cell_id)
        if idx is not None:
            self._sys.cell_remove(idx)
            self._retire_cell_id(cell_id)
            self._names.pop(cell_id, None)
            self._remove_cell_importance(cell_id)
            self._regions.pop(cell_id, None)
            self._mark_geometry_changed()

    def update_cell(self, cell_id: int,
                    material: Optional[Union[int, Material]] = None,
                    density: Optional[float] = None,
                    density_unit: Optional[str] = None,
                    importance: Optional[Mapping[str, float]] = None) -> Cell:
        """Update cell properties directly in the C backend.

        Args:
            cell_id: Cell ID to update
            material: New Material object or ID (None to keep current)
            density: New density (None to keep current)
            density_unit: New density unit (None to keep current)
            importance: New particle-importance mapping (None to keep current)

        Returns:
            Fresh Cell reflecting the updated cell

        Raises:
            KeyError: If cell not found

        Example:
            model.update_cell(10, material=2, density=5.0)
        """
        self._ensure_sys()
        idx = self._sys.cell_find(cell_id)
        if idx is None:
            raise KeyError(f"Cell {cell_id} not found")

        # Validate the complete request before applying any part of it. Work
        # on a native clone as well, so a later backend failure cannot leave a
        # partially updated cell behind.
        if isinstance(material, Material):
            if material._model is not self:
                raise ValueError("material belongs to a different model")
            material = material.id
        if material is not None:
            if isinstance(material, bool) or not isinstance(material, int):
                raise TypeError("material must be an integer ID or Material")
            if material < 0:
                raise ValueError("material ID must be non-negative")

        normalized_importance = self._normalize_importance(importance)
        signed = None
        if density is not None or density_unit is not None:
            info = self._sys.get_cell_by_index(idx)
            if density is not None:
                try:
                    density = float(density)
                except (TypeError, ValueError) as exc:
                    raise TypeError("density must be numeric") from exc
                if not math.isfinite(density):
                    raise ValueError("density must be finite")
                if density < 0.0:
                    raise ValueError("density must be non-negative")
            d = density if density is not None else abs(info['density'])
            if density_unit is not None:
                if density_unit not in ("g/cm3", "atoms/b-cm"):
                    raise ValueError(
                        f"density_unit must be 'g/cm3' or 'atoms/b-cm', got {density_unit!r}"
                    )
                is_mass = (density_unit == "g/cm3")
            else:
                is_mass = info.get('is_mass_density', True)
            signed = -d if is_mass else d

        original = self._sys
        updated = original.clone()
        mat_index = -1
        if material is not None:
            mixture_index = updated.find_mixture_by_id(material)
            if material == 0:
                mat_index = -1
                updated.cell_set_material(idx, mat_index)
            elif mixture_index is not None:
                updated.cell_set_mixture(idx, material)
            else:
                mat_index = updated.find_material_by_id(material)
                if mat_index is None:
                    mat_index = updated.add_material(material)
                updated.cell_set_material(idx, mat_index)
        if signed is not None:
            updated.cell_set_density(idx, signed)
        for particle, value in normalized_importance.items():
            updated.cell_set_importance(idx, particle, value)

        self._sys = updated
        for region in self._regions.values():
            if getattr(region, '_sys', None) is original:
                region._sys = updated
        if material is not None and material > 0 and mat_index >= 0:
            self._material_index_map[material] = mat_index
        if normalized_importance:
            self._importance_revision += 1
            self._importance_lookup_cache = None

        return Cell(self, idx)

    @property
    def cells(self) -> CellCollection:
        """Get cell collection with filtering support.

        Returns a CellCollection that supports iteration, indexing, and filtering.

        Example:
            for cell in model.cells:
                print(cell.id, cell.material)

            # Filter by field equality (accepts Material objects too)
            fuel_cells = model.cells.filter(material=92)

            # Combine — AND
            model.cells.filter(material=92, universe=0)

            # Operators and negation
            model.cells.filter(density__between=(5, 15))
            model.cells.exclude(material=0)

            # Predicate escape hatch
            model.cells.where(lambda c: c.is_filled)

            len(model.cells)
        """
        self._ensure_sys()
        return CellCollection(self)

    @property
    def surfaces(self) -> Dict[int, 'Surface']:
        """Get all surfaces by ID.

        Returns a dictionary mapping surface IDs to Surface objects.
        For models loaded from MCNP/OpenMC, surfaces are reconstructed
        lazily from the C system on first access — the cell trees are
        walked once to collect the set of surface IDs, then each Surface
        is rebuilt from `node_primitive_data`.
        """
        if self._sys is not None and self._sys.surface_count > 0:
            from .io import _build_surface_from_node
            for sid in self._sys.get_surface_ids():
                if sid in self._surfaces:
                    continue
                surf = _build_surface_from_node(self._sys, sid)
                if surf is not None:
                    self._surfaces[sid] = surf
        return dict(self._surfaces)

    @property
    def slice(self) -> SliceApi:
        """Slice operations."""
        return SliceApi(self)

    @property
    def mesh(self) -> MeshApi:
        """Structured mesh operations."""
        return MeshApi(self)

    @property
    def ids(self) -> IdApi:
        """ID renumbering and offset operations."""
        return IdApi(self)

    @property
    def repair(self) -> RepairApi:
        """Geometry cleanup and simplification operations."""
        return RepairApi(self)

    @property
    def void(self) -> VoidApi:
        """Void generation operations."""
        return VoidApi(self)

    @property
    def analysis(self) -> AnalysisApi:
        """Diagnostics and analysis operations."""
        return AnalysisApi(self)

    @property
    def backend(self) -> BackendApi:
        """Low-level backend controls."""
        return BackendApi(self)

    # =========================================================================
    # Material Management
    # =========================================================================

    def add_material(self, material_id: Optional[int] = None,
                     name: Optional[str] = None,
                     density: Optional[float] = None,
                     density_unit: str = "g/cm3") -> Material:
        """Add a material to the model.

        Args:
            material_id: Material number (positive integer). If ``None``, the
                next free ID is assigned by the backend — the same pattern as
                surfaces. Pass the explicit ID only when you need to match an
                existing numbering (e.g. an MCNP input you intend to merge).
            name: Optional material name.
            density: Optional standard density (g/cm3 if positive).
            density_unit: ``"g/cm3"`` or ``"atoms/b-cm"``.

        Returns:
            Material object for adding nuclides/elements. The assigned ID is
            available as ``mat.id``; pass the object itself to ``add_cell``.

        Example:
            steel = model.add_material(name="Steel", density=7.8)
            steel.add_element(26, 0.70)   # Fe
            steel.add_element(24, 0.18)   # Cr
            steel.add_element(28, 0.12)   # Ni
            model.add_cell(region=..., material=steel, density=7.8)
        """
        if density_unit not in ("g/cm3", "atoms/b-cm"):
            raise ValueError(
                f"density_unit must be 'g/cm3' or 'atoms/b-cm', got {density_unit!r}"
            )
        if density is not None:
            try:
                density = float(density)
            except (TypeError, ValueError) as exc:
                raise TypeError("density must be numeric") from exc
            if not math.isfinite(density) or density < 0.0:
                raise ValueError("density must be finite and non-negative")
        if material_id is None:
            # Auto-assign via the backend (alea_add_material accepts 0 for auto).
            self._ensure_sys()
            mat_index = self._sys.add_material(0)
            material_id = self._sys.material_get_id(mat_index)
            self._material_index_map[material_id] = mat_index
        else:
            if material_id <= 0:
                raise ValueError("Material ID must be positive")
            if material_id in self._materials:
                raise ValueError(f"Material {material_id} already exists")
            mat_index = self._ensure_material(material_id)

        mat = Material(self, mat_index, material_id, name=name)

        mat.density_unit = density_unit
        if density is not None:
            mat.density = density

        self._materials[material_id] = mat
        return mat

    def get_material(self, material_id: int) -> Material:
        """Get material by ID.

        Works for both Python-created and C-loaded materials.
        """
        if material_id in self._materials:
            return self._materials[material_id]

        # Try to find in C system
        self._ensure_sys()
        idx = self._sys.find_material_by_id(material_id)
        if idx is None:
            raise KeyError(f"Material {material_id} not found")
        mat = Material(self, idx, material_id)
        self._materials[material_id] = mat
        return mat

    @property
    def materials(self) -> List[Material]:
        """Get all materials.

        Returns materials from both Python-created and C-loaded sources.
        """
        self._ensure_sys()
        count = self._sys.material_count()
        result = []
        for i in range(count):
            mid = self._sys.material_get_id(i)
            if mid in self._materials:
                result.append(self._materials[mid])
            else:
                mat = Material(self, i, mid)
                self._materials[mid] = mat
                result.append(mat)
        return result

    def add_mixture(self, material_ids: List[int], fractions: List[float],
                    new_id: int = 0, name: Optional[str] = None) -> int:
        """Add a mixture of existing materials.

        Creates a new material as a weighted combination of existing materials.
        Fractions are normalized automatically. The mixture is stored in the
        C backend and will be exported as a combined material card.

        Args:
            material_ids: List of material IDs to mix
            fractions: List of weight fractions (will be normalized)
            new_id: ID for new mixture (0 for auto-assign)
            name: Optional name for the mixture

        Returns:
            Assigned mixture ID

        Example:
            mix_id = model.add_mixture([1, 2], [0.7, 0.3], name="fuel-clad-mix")
        """
        self._ensure_sys()
        mix_id = self._sys.create_mixture(material_ids, fractions, new_id)
        if name:
            self._mixture_names[mix_id] = name
        return mix_id

    # =========================================================================
    # Transform Management
    # =========================================================================

    def add_transform(self, values: Sequence[float], *,
                      transform_id: Optional[int] = None,
                      degrees: bool = False) -> Transform:
        """Create a transform for a universe fill.

        Args:
            values: MCNP transform sequence containing three translation
                values followed, optionally, by rotation values and the
                coordinate-system flag (three to thirteen values total).
            transform_id: Explicit positive MCNP transform number. When
                omitted, the backend assigns an ID and deduplicates identical
                transforms. Supplying an existing ID replaces that transform.
            degrees: Interpret rotation values as angles in degrees instead
                of direction cosines.

        Returns:
            A model-bound :class:`Transform` accepted by
            :meth:`Cell.fill_with`.
        """
        if transform_id is not None:
            if isinstance(transform_id, bool) or not isinstance(transform_id, int):
                raise TypeError(
                    "transform_id must be a positive integer or None")
            if transform_id <= 0:
                raise ValueError("transform_id must be positive")

        self._ensure_sys()
        if transform_id is None:
            assigned_id = self._sys.add_inline_transform(values, degrees=degrees)
        else:
            assigned_id = self._sys.add_transform(
                transform_id, values, degrees=degrees)
        self._mark_geometry_changed()
        return Transform(id=assigned_id, _model=self)

    # =========================================================================
    # Universe Management
    # =========================================================================

    def add_universe(self, universe_id: int, name: Optional[str] = None) -> Universe:
        """Register optional metadata for a universe view.

        A universe is defined by cells added with ``universe=universe_id``;
        this method does not create geometry or make a cell-less universe
        appear in :attr:`universes`.  It remains available to attach a name
        before the cells are added.

        Args:
            universe_id: Universe number.
            name: Optional universe name.

        Returns:
            The created Universe object.
        """
        if isinstance(universe_id, bool) or not isinstance(universe_id, int):
            raise TypeError("universe_id must be a non-negative integer")
        if universe_id < 0:
            raise ValueError("universe_id must be a non-negative integer")
        existing = self._universes.get(universe_id)
        if existing is not None:
            if existing.name is not None:
                raise ValueError(f"Universe {universe_id} already exists")
            existing.name = name
            return existing

        univ = Universe(id=universe_id, name=name, _model=self)
        self._universes[universe_id] = univ
        return univ

    def get_universe(self, universe_id: int) -> Universe:
        """Get a live view of a defined universe by ID."""
        if universe_id not in self._universe_ids():
            raise KeyError(f"Universe {universe_id} not found")
        return self._universe_view(universe_id)

    @property
    def universes(self) -> List[Universe]:
        """Live views of all universes defined by cells, ordered by ID."""
        return [self._universe_view(universe_id)
                for universe_id in self._universe_ids()]

    def _universe_ids(self) -> List[int]:
        """Return IDs defined by cell membership, in deterministic order."""
        return sorted(self.cells.unique_universes())

    def _universe_view(self, universe_id: int) -> Universe:
        """Return the cached live view for a known universe ID."""
        univ = self._universes.get(universe_id)
        if univ is None:
            univ = Universe(id=universe_id, _model=self)
            self._universes[universe_id] = univ
        return univ

    # =========================================================================
    # Queries
    # =========================================================================

    def cell_path_at(self, x: float, y: float, z: float) -> List[Cell]:
        """Return the containment path for a point across hierarchy depths.

        Returns cells at all levels of the universe hierarchy, ordered by
        depth (depth=0 outermost). This is useful for debugging hierarchical
        FILL geometries where a point is contained by parent cells before the
        terminal cell returned by ``cell_at``.

        Args:
            x, y, z: Point coordinates

        Returns:
            List of Cell objects, ordered by depth. Each Cell
            has its depth property set. Empty list if point is in void.

        Example:
            cells = model.cell_path_at(0, 0, 0)
            for cell in cells:
                print(f"depth={cell.depth}: cell {cell.id}, material {cell.material}")
        """
        self._ensure_sys()
        hits = self._sys.find_all_cells(x, y, z)
        result = []
        for hit in hits:
            cv = Cell(self, hit['cell_index'], _depth=hit['depth'])
            result.append(cv)
        return result

    def has_cell_at(self, x: float, y: float, z: float) -> bool:
        """Return whether any cell owns the point.

        Material-zero cells and undefined-fill containers still count as cell
        ownership; true unowned space returns ``False``.
        """
        return self.cell_at(x, y, z) is not None

    # =========================================================================
    # Export
    # =========================================================================

    @staticmethod
    def _expand_all_elements(system) -> None:
        """Expand element entries on an exporter-local native system."""
        count = system.material_count()
        for i in range(count):
            if system.material_element_count(i) > 0:
                system.material_expand_elements(i)

    def _export_system(self):
        """Return an isolated native clone suitable for lossy preparation."""
        self._ensure_sys()
        system = self._sys.clone()
        self._expand_all_elements(system)
        return system

    def _check_export_boundaries(self, target: str) -> None:
        """Reject boundary semantics unsupported by an export target."""
        if target != "serpent":
            return
        unsupported = {
            surface_id: self._sys.surface_get_boundary(surface_id)
            for surface_id in self._sys.get_surface_ids()
            if self._sys.surface_get_boundary(surface_id) != "transmissive"
        }
        if unsupported:
            details = ", ".join(
                f"{surface_id}={boundary}"
                for surface_id, boundary in sorted(unsupported.items()))
            raise ValueError(
                "Serpent export cannot faithfully represent per-surface "
                f"boundary conditions ({details})")

    def export_mcnp(self, filename: Union[str, Path], *,
                    deduplicate: bool = True,
                    universe_depth: int = -1,
                    fill_depth: int = 0) -> None:
        """Export model to MCNP format.

        Args:
            filename: Output file path.
            deduplicate: Deduplicate geometrically equivalent surfaces.
            universe_depth: Universe filter (``-1`` for all, ``0`` for the
                base universe, or a positive maximum depth).
            fill_depth: Fill expansion depth (``0`` for none, ``-1`` to
                flatten fully, or a positive maximum depth).
        """
        system = self._export_system()
        system.export_mcnp(
            str(filename),
            deduplicate=deduplicate,
            universe_depth=universe_depth,
            fill_depth=fill_depth,
        )

    def export_openmc(self, filename: Union[str, Path]) -> None:
        """Export model to OpenMC XML format.

        Args:
            filename: Output file path (geometry.xml).
        """
        self._export_system().export_openmc(str(filename))

    def export_serpent(self, filename: Union[str, Path]) -> None:
        """Export model to Serpent input format.

        Args:
            filename: Output file path.
        """
        self._ensure_sys()
        self._check_export_boundaries("serpent")
        self._export_system().export_serpent(str(filename))

    def export_alea(self, filename: Union[str, Path]) -> None:
        """Export the model in native ALEA XML format."""
        self._ensure_sys()
        self._sys.export_alea(str(filename))

    def to_mcnp_string(self, *, deduplicate: bool = True,
                       universe_depth: int = -1,
                       fill_depth: int = 0) -> str:
        """Generate MCNP input as string.

        Args:
            deduplicate: Deduplicate geometrically equivalent surfaces.
            universe_depth: Universe filter (``-1`` for all, ``0`` for the
                base universe, or a positive maximum depth).
            fill_depth: Fill expansion depth (``0`` for none, ``-1`` to
                flatten fully, or a positive maximum depth).

        Returns:
            MCNP input file contents.
        """
        system = self._export_system()
        return system.export_mcnp_string(
            deduplicate=deduplicate,
            universe_depth=universe_depth,
            fill_depth=fill_depth,
        )

    def to_openmc_string(self) -> str:
        """Generate OpenMC geometry XML as a string."""
        return self._export_system().export_openmc_string()

    def to_serpent_string(self) -> str:
        """Generate Serpent input as a string."""
        self._ensure_sys()
        self._check_export_boundaries("serpent")
        return self._export_system().export_serpent_string()

    def to_alea_string(self) -> str:
        """Generate native ALEA XML in memory."""
        self._ensure_sys()
        return self._sys.export_alea_string()

    # =========================================================================
    # Mesh Export
    # =========================================================================

    # =========================================================================
    # Validation
    # =========================================================================

    def validate_structure(self) -> List[str]:
        """Validate model structure and material references.

        Returns:
            List of warning/error messages.
        """
        issues = []

        # Check for undefined materials in cells
        if self._sys:
            for i in range(self._sys.cell_count):
                info = self._sys.get_cell_by_index(i)
                mat_id = info.get('material_id', 0)
                if (mat_id > 0
                        and self._sys.find_material_by_id(mat_id) is None
                        and self._sys.find_mixture_by_id(mat_id) is None):
                    issues.append(f"Cell {info['cell_id']} uses undefined material {mat_id}")

        # Check C library validation
        self._ensure_sys()
        n_issues = self._sys.validate()
        if n_issues > 0:
            issues.append(f"Internal validation found {n_issues} issues")

        return issues

    # =========================================================================
    # Utilities
    # =========================================================================

    def print_summary(self) -> None:
        """Print model summary."""
        print(str(self))

    def __str__(self) -> str:
        """Human-readable string representation."""
        n_cells = self._sys.cell_count if self._sys else 0
        n_surfaces = self._sys.surface_count if self._sys else len(self._surfaces)
        universe_ids = self._universe_ids()
        n_universes = len(universe_ids) if universe_ids else 1
        return f"Model: {n_cells} cells, {n_surfaces} surfaces, {n_universes} universes"

    def __repr__(self) -> str:
        n_cells = self._sys.cell_count if self._sys else 0
        n_surfaces = self._sys.surface_count if self._sys else len(self._surfaces)
        return f"Model(title='{self.title}', cells={n_cells}, surfaces={n_surfaces})"

    # =========================================================================
    # Cell Filtering (C-backed for performance)
    # =========================================================================

    def get_cells_by_material(self, material_id: int) -> List[int]:
        """Get indices of all cells with the given material ID.

        Args:
            material_id: Material ID to filter by

        Returns:
            List of cell indices
        """
        self._ensure_sys()
        return self._sys.get_cells_by_material(material_id)

    def get_cells_by_universe(self, universe_id: int) -> List[int]:
        """Get indices of all cells in the given universe.

        Args:
            universe_id: Universe ID to filter by

        Returns:
            List of cell indices
        """
        self._ensure_sys()
        return self._sys.get_cells_by_universe(universe_id)

    def get_cells_filling_universe(self, universe_id: int) -> List[int]:
        """Get indices of all cells that FILL the given universe.

        Returns cells where fill_universe == universe_id, i.e., cells that
        contain this universe as their fill content.

        Args:
            universe_id: Universe ID to search for

        Returns:
            List of cell indices
        """
        self._ensure_sys()
        if universe_id <= 0:
            raise ValueError("fill universe must be a positive integer")
        return self._sys.get_cells_filling_universe(universe_id)

    def get_cells_in_bbox(self, bounds: Tuple[float, float, float, float, float, float]) -> List[int]:
        """Get indices of cells whose bounding boxes intersect the given region.

        Args:
            bounds: (x_min, x_max, y_min, y_max, z_min, z_max)

        Returns:
            List of cell indices
        """
        self._ensure_query_caches()
        x_min, x_max, y_min, y_max, z_min, z_max = bounds
        return self._sys.get_cells_in_bbox(x_min, x_max, y_min, y_max, z_min, z_max)

    # =========================================================================
    # Extraction Operations
    # =========================================================================

    def extract_universe(self, universe_id: int) -> 'Model':
        """Extract a universe hierarchy into a locally queryable new Model.

        The requested universe becomes universe 0 in the returned model, while
        universes reached through fills and lattices retain their IDs.  Thus
        ordinary top-level operations such as :meth:`cell_at`, :meth:`plot`,
        and :attr:`slice` interpret their coordinates in the requested
        universe's local frame.

        Args:
            universe_id: Universe ID to extract

        Returns:
            New model rooted at the requested universe.
        """
        self._ensure_sys()
        new_sys = self._sys.extract_universe(universe_id)
        new_model = Model(title=f"Universe {universe_id}")
        new_model._sys = new_sys
        return new_model

    def extract_region(self, bounds: Tuple[float, float, float, float, float, float]) -> 'Model':
        """Extract cells in a bounding box region into a new Model.

        Args:
            bounds: (x_min, x_max, y_min, y_max, z_min, z_max)

        Returns:
            New Model with the extracted cells
        """
        self._ensure_sys()
        x_min, x_max, y_min, y_max, z_min, z_max = bounds
        new_sys = self._sys.extract_region(x_min, x_max, y_min, y_max, z_min, z_max)
        new_model = Model(title=f"Region [{x_min:.1f},{x_max:.1f}]x[{y_min:.1f},{y_max:.1f}]x[{z_min:.1f},{z_max:.1f}]")
        new_model._sys = new_sys
        return new_model

    # =========================================================================
    # Design Document API - Queries
    # =========================================================================

    def cell_at(self, x: float, y: float, z: float) -> Optional[Cell]:
        """Find the cell containing a point.

        Args:
            x, y, z: Point coordinates

        Returns:
            Cell for the deepest cell containing the point, or None if the
            point is in true void (no cell contains it).

            In an MCNP undefined region — a fill or lattice container whose
            filling universe has no cell at the point — the container cell is
            returned with ``cell.undefined_fill == True``. (Before 2026-07
            these points returned None.)

        Example:
            cell = model.cell_at(0, 0, 0)
            if cell:
                print(f"Point is in cell {cell.id}, material {cell.material}")
                if cell.undefined_fill:
                    print("  (undefined fill region)")
        """
        self._ensure_query_caches()
        result = self._sys.find_cell(x, y, z)
        if result is None:
            return None
        cell_idx, _, flags = result
        return Cell(self, cell_idx, _undefined_fill=bool(flags & 0x1))

    def trace(self, origin: Optional[Tuple[float, float, float]] = None,
              direction: Optional[Tuple[float, float, float]] = None,
              start: Optional[Tuple[float, float, float]] = None,
              end: Optional[Tuple[float, float, float]] = None,
              max_distance: float = 0,
              include_paths: bool = False) -> TraceResult:
        """Trace a ray through the geometry.

        Can be called in two ways:
        1. With origin and direction: trace(origin=(0,0,0), direction=(1,0,0))
        2. With start and end points: trace(start=(0,0,0), end=(100,0,0))

        Args:
            origin: Ray origin point (x, y, z)
            direction: Ray direction vector (dx, dy, dz)
            start: Start point for point-to-point trace
            end: End point for point-to-point trace
            max_distance: Maximum trace distance (0 = infinite)
            include_paths: Attach the resolved hierarchy path to each segment.
                This enables hierarchy-depth selection and detailed ownership
                diagnostics.

        Returns:
            TraceResult containing segments along the ray

        Example:
            # Trace with direction
            result = model.trace(origin=(0,0,0), direction=(1,0,0))

            # Trace between points
            result = model.trace(start=(0,0,0), end=(100,0,0))

            # Iterate segments
            for seg in result:
                print(f"{seg.cell}: {seg.length} cm")
        """
        self._ensure_sys()

        # Determine origin and direction
        ray_args = origin is not None or direction is not None
        segment_args = start is not None or end is not None
        if ray_args and segment_args:
            raise ValueError(
                "trace accepts either (origin, direction) or (start, end), not both"
            )
        if start is not None and end is not None:
            # Point-to-point mode
            ox, oy, oz = start
            ex, ey, ez = end
            dx, dy, dz = ex - ox, ey - oy, ez - oz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)
            if dist < 1e-10:
                raise ValueError("start and end must be distinct")
            # Normalize direction
            dx, dy, dz = dx/dist, dy/dist, dz/dist
            max_distance = dist
        elif origin is not None and direction is not None:
            ox, oy, oz = origin
            dx, dy, dz = direction
            # Normalize direction
            norm = math.sqrt(dx*dx + dy*dy + dz*dz)
            if norm < 1e-10:
                raise ValueError("direction must be non-zero")
            dx, dy, dz = dx/norm, dy/norm, dz/norm
        else:
            raise ValueError("Must provide either (origin, direction) or (start, end)")

        self._ensure_query_caches()

        # The public tracer uses hierarchical ownership resolution. The raw
        # global crossing pipeline remains a backend implementation detail.
        segments = self._sys.raycast_hier_fast(
            ox, oy, oz, dx, dy, dz, t_max=max_distance,
            include_paths=include_paths)
        return TraceResult(self, segments,
                           origin=(ox, oy, oz), direction=(dx, dy, dz))

    def classify_ray_intervals(self, origin: Tuple[float, float, float],
                               direction: Tuple[float, float, float],
                               max_distance: float) -> List[Dict[str, Any]]:
        """Classify elementary ray intervals by complete cell ownership.

        The geometry-error oracle for a single ray: collects every surface
        crossing along the ray (global pipeline, including fill-transformed
        and synthetic lattice boundaries), determines the complete
        containing-cell set of each interval, and merges consecutive
        intervals with identical owner sets. Unlike :meth:`trace` — which
        resolves one owner per segment by precedence — this reports:

        - ``'gap'``: no cell contains the interval,
        - ``'overlap'``: two or more cells claim it (``cell_id`` and
          ``overlap_cell_id`` are the claimant pair), including overlaps in
          isolation (a cell fully inside another) that segments cannot see,
        - ``'undefined_fill'``: a container whose filling universe has no
          content there,
        - ``'ok'`` otherwise.

        Cost is one complete point resolution per elementary interval —
        far cheaper than per-pixel checks, but slower than a plain trace.

        Returns:
            List of dicts with ``t_enter``, ``t_exit``, ``kind`` (string),
            ``cell_id``, ``overlap_cell_id``, ``depth``.
        """
        ox, oy, oz = origin
        dx, dy, dz = direction
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if norm < 1e-10:
            raise ValueError("direction must be non-zero")
        dx, dy, dz = dx / norm, dy / norm, dz / norm
        self._ensure_query_caches()
        raw = self._sys.classify_ray_intervals(ox, oy, oz, dx, dy, dz,
                                               max_distance)
        kind_names = {0: 'ok', 1: 'gap', 2: 'overlap', 3: 'undefined_fill'}
        for f in raw:
            f['kind'] = kind_names.get(f['kind'], f['kind'])
        return raw

    def trace_many(self, origins, directions, max_distance: float = 0,
                   include_paths: bool = False):
        """Trace independent rays in one native, parallel batch.

        ``origins`` and ``directions`` are array-like objects of shape
        ``(n_rays, 3)``.  Returns one :class:`TraceResult` per input ray.
        Directions are normalized to match :meth:`trace`. Set
        ``include_paths=True`` to retain the resolved hierarchy path for each
        segment.
        """
        import numpy as np
        origins = np.asarray(origins, dtype=float)
        directions = np.asarray(directions, dtype=float)
        if origins.ndim != 2 or directions.ndim != 2 or origins.shape != directions.shape or origins.shape[1:] != (3,):
            raise ValueError("origins and directions must have matching shape (n_rays, 3)")
        norms = np.linalg.norm(directions, axis=1)
        if np.any(norms < 1e-10):
            raise ValueError("directions must be non-zero")
        directions = directions / norms[:, None]
        self._ensure_query_caches()
        segments = self._sys.raycast_hier_fast_batch(
            origins, directions, t_max=max_distance, include_paths=include_paths)
        return [TraceResult(self, ray, origin=tuple(origin), direction=tuple(direction))
                for origin, direction, ray in zip(origins, directions, segments)]

    def render_3d(self, **kwargs):
        """Render the model with libalea's native CPU ray renderer.

        Keyword arguments are forwarded to ``System.render_3d``.  The return
        value always contains an ``(height, width, 3)`` uint8 ``rgb`` image.
        Set ``auxiliary=True`` to also obtain depth, cell-ID, material-ID, and
        world-space normal arrays. ``clips`` accepts up to 16 native
        ``(nx, ny, nz, d)`` planes and retains their half-spaces. ``clip_mode``
        combines them with ``"and"`` (default) or ``"or"``. Material and cell
        filters use ``material_filter_mode`` / ``material_ids`` and
        ``cell_filter_mode`` / ``cell_ids``; modes are ``"all"``, ``"include"``
        or ``"exclude"``. ``density_min`` and ``density_max`` apply an inclusive
        density-magnitude range. Hidden geometry is also excluded from shadows.
        The higher-level viewer accepts point/normal :class:`aleathor.ClipPlane`.
        """
        self._ensure_query_caches()
        if "custom_colors" not in kwargs:
            from .colors import model_color_mapper, normalize_color_by

            color_by = normalize_color_by(kwargs.get("color_by", "material"))
            identifiers = []
            if color_by == "material":
                identifiers = sorted(material.id for material in self.materials
                                     if material.id > 0)
            elif color_by == "cell":
                identifiers = sorted(cell.id for cell in self.cells
                                     if cell.id > 0)
            elif color_by == "universe":
                identifiers = sorted(universe.id for universe in self.universes
                                     if universe.id > 0)
            if identifiers:
                kwargs["custom_colors"] = model_color_mapper(self).native_colors(
                    color_by, identifiers)
        return self._sys.render_3d(**kwargs)

    # =========================================================================
    # Design Document API - Export
    # =========================================================================

    def save(self, filename: Union[str, Path], format: Optional[str] = None) -> None:
        """Save model to file.

        Auto-detects format from extension or uses explicit format.

        Args:
            filename: Output file path
            format: Export format ('mcnp', 'openmc', 'serpent', or 'alea').
                If None, detected from extension.

        Example:
            model.save("output.inp")              # MCNP (default)
            model.save("geometry.xml")            # OpenMC (from extension)
            model.save("geometry.alea.xml")       # Native ALEA XML
            model.save("geometry.serp")           # Serpent (from extension)
            model.save("output", format="mcnp")   # Explicit format
        """
        path = Path(filename)

        supported = {'alea', 'openmc', 'serpent', 'mcnp'}
        # Determine format
        if format is None:
            ext = path.suffix.lower()
            if path.name.lower().endswith('.alea.xml'):
                format = 'alea'
            elif ext in ('.xml',):
                format = 'openmc'
            elif ext in ('.serp', '.sss', '.serpent'):
                format = 'serpent'
            else:
                format = 'mcnp'

        else:
            if not isinstance(format, str):
                raise TypeError("format must be a string or None")
            format = format.lower()
            if format not in supported:
                expected = ", ".join(sorted(supported))
                raise ValueError(
                    f"unknown export format {format!r}; expected one of: {expected}"
                )

        if format == 'alea':
            self.export_alea(filename)
        elif format == 'openmc':
            self.export_openmc(filename)
        elif format == 'serpent':
            self.export_serpent(filename)
        elif format == 'mcnp':
            self.export_mcnp(filename)

    # =========================================================================
    # Design Document API - Plotting (delegates to plotting module)
    # =========================================================================

    def plot(self,
             axis: Optional[str] = None,
             value: Optional[float] = None,
             origin: Optional[Tuple[float, float, float]] = None,
             normal: Optional[Tuple[float, float, float]] = None,
             up: Optional[Tuple[float, float, float]] = None,
             bounds: Optional[Tuple[float, float, float, float]] = None,
             show_colors: bool = True,
             color_by: Optional[str] = None,
             show_colorbar: bool = False,
             colorbar_orientation: str = 'horizontal',
             show_legend: bool = False,
             legend_ncol: Optional[int] = None,
             resolution: Union[int, Tuple[int, int]] = 1000,
             show_contours: bool = True,
             universe_depth: int = -1,
             title: Optional[str] = None,
             save: Optional[str] = None,
             ax=None,
             overlay=None,
             overlay_extent: Optional[Tuple[float, float, float, float]] = None,
             overlay_cmap: str = 'jet',
             overlay_norm: Optional[str] = None,
             overlay_alpha: float = 1.0,
             overlay_vmin: Optional[float] = None,
             overlay_vmax: Optional[float] = None,
             overlay_label: Optional[str] = None,
             contour_by: Optional[str] = 'cell',
             show_cell_labels: bool = False,
             show_material_labels: bool = False,
             show_surface_labels: bool = False,
             surface_label_method: str = 'curves',
             label_min_pixels: int = 100,
             label_margin: int = 20,
             errors: bool = False,
             **kwargs):
        """Plot a 2D slice of the geometry.

        Choose one axis-aligned plane with ``axis=`` and ``value=``. For an
        arbitrary plane, use ``origin=`` and ``normal=`` and optionally ``up=``.
        If no plane is given, the default is ``axis="z", value=0``.

        Args:
            axis: Axis for an axis-aligned slice: ``"x"``, ``"y"``, or
                ``"z"``.
            value: Coordinate value for the axis-aligned slice.
            origin: Point on an arbitrary slice plane.
            normal: Normal vector for an arbitrary slice plane.
            up: Up direction for arbitrary-plane plotting.
            bounds: Plot bounds ``(min1, max1, min2, max2)`` in slice
                coordinates. Defaults to ``(-10, 10, -10, 10)``.
            show_colors: If True, draw colored regions. If False, draw contours only.
            color_by: Field used for filled-region coloring: ``"cell"``
                (default), ``"material"``, ``"density"``, ``"universe"``,
                ``"fill"``, ``"importance:neutron"``,
                ``"importance:photon"``, or ``"importance:electron"``.
                Values are taken from the sampled cell selected by
                ``universe_depth``.
            show_colorbar: Show a scalar colorbar for continuous fields or
                overlay data. Not valid for categorical fields; use
                ``show_legend``.
            colorbar_orientation: ``"horizontal"`` or ``"vertical"``.
            show_legend: Show an outside legend for categorical fields.
            legend_ncol: Number of columns in the categorical legend. ``None``
                auto-selects based on entry count.
            resolution: Grid resolution. An ``int`` applies to both axes
                (e.g. ``resolution=200`` is equivalent to ``(200, 200)``); a
                tuple is passed through as ``(h, v)``.
            show_contours: Draw cell/material boundary contours.
            errors: Check the displayed bounds for gaps and overlaps, then
                draw confirmed error boundaries as red dotted lines. The plot
                bounds are also the required coverage bounds, so uncovered
                space inside them is treated as a gap.
            universe_depth: Universe hierarchy depth. ``-1`` means innermost,
                ``0`` means root only, positive values select that depth. If a
                point has no cell exactly at the requested positive depth, the
                deepest available cell not deeper than that depth is used.
            title: Plot title. ``None`` uses an automatic slice title; use an
                empty string to suppress the title.
            save: Output image path. If omitted, the figure is displayed when
                this method created it.
            ax: Existing matplotlib axes. If omitted, a new figure is created.
            overlay: Optional 2D scalar array, for tally/dose/flux overlays.
            overlay_extent: Extent for ``overlay`` as
                ``(min1, max1, min2, max2)``. Defaults to geometry bounds.
            overlay_cmap: Colormap for ``overlay``.
            overlay_norm: Use ``"log"`` for logarithmic overlay scaling.
            overlay_alpha: Overlay opacity.
            overlay_vmin, overlay_vmax: Overlay color scale limits.
            overlay_label: Colorbar label for overlay data.
            contour_by: Boundary field: ``"cell"`` (the default) or
                ``"material"``.
            show_cell_labels: Label visible cell regions.
            show_material_labels: Label visible material regions.
            show_surface_labels: Label visible surfaces.
            surface_label_method: How surface labels are placed: ``'curves'``
                (default) from analytical plane/surface intersections, or
                ``'boundary'`` from traced boundary provenance, which labels
                each connected arc separately at the cost of an extra
                sampling pass. See :meth:`SliceApi.surface_labels`.
            label_min_pixels: Minimum connected-region size for cell/material
                labels.
            label_margin: Minimum pixel margin from the grid edge for surface
                labels.
            **kwargs: Additional low-level rendering options such as
                ``cmap``, ``contour_color``, and ``contour_width``. Geometry
                evidence can be inspected separately through
                ``model.analysis`` and the diagnostic overlay helpers.

        Returns:
            The matplotlib ``Axes`` containing the plot.

        Examples:
            ``model.plot(axis="z", value=0, bounds=(-10, 10, -10, 10))``
            ``model.plot(axis="z", value=0, title="Midplane")``
            ``model.plot(axis="z", value=0, bounds=(-5, 5, -5, 5), errors=True)``
            ``model.plot(axis="z", value=0, color_by="material", show_legend=True)``
            ``model.plot(axis="z", value=0, color_by="density", show_colorbar=True)``
            ``model.plot(origin=(0, 0, 0), normal=(1, 1, 0), bounds=(-5, 5, -5, 5))``
        """
        from .plotting import plot as _plot
        return _plot(
            self,
            axis=axis,
            value=value,
            origin=origin,
            normal=normal,
            up=up,
            bounds=bounds,
            show_colors=show_colors,
            color_by=color_by,
            show_colorbar=show_colorbar,
            colorbar_orientation=colorbar_orientation,
            show_legend=show_legend,
            legend_ncol=legend_ncol,
            resolution=resolution,
            show_contours=show_contours,
            errors=errors,
            universe_depth=universe_depth,
            title=title,
            save=save,
            ax=ax,
            overlay=overlay,
            overlay_extent=overlay_extent,
            overlay_cmap=overlay_cmap,
            overlay_norm=overlay_norm,
            overlay_alpha=overlay_alpha,
            overlay_vmin=overlay_vmin,
            overlay_vmax=overlay_vmax,
            overlay_label=overlay_label,
            contour_by=contour_by,
            show_cell_labels=show_cell_labels,
            show_material_labels=show_material_labels,
            show_surface_labels=show_surface_labels,
            surface_label_method=surface_label_method,
            label_min_pixels=label_min_pixels,
            label_margin=label_margin,
            **kwargs,
        )

    def plot_views(self, bounds=None, save=None, **kwargs):
        """Plot three orthogonal views (XY, XZ, YZ)."""
        from .plotting import plot_views as _plot_views
        return _plot_views(self, bounds=bounds, save=save, **kwargs)


# Resolve public forward annotations after all mutually dependent classes are
# defined. This keeps ``typing.get_type_hints`` usable without import cycles
# during class construction.
from .geometry import Region as Region
from .surfaces import Surface as Surface
from .nucdata import NucMaterial as NucMaterial
from . import collections as _collections_module

_collections_module.Model = Model
_collections_module.Transform = Transform
_collections_module.NucMaterial = NucMaterial
