# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""
Model, Cell, Material, and Universe classes for geometry definition.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Set, Union, TYPE_CHECKING, overload
from pathlib import Path
import math


if TYPE_CHECKING:
    from .geometry import Region
    from .surfaces import Surface

# Import the C extension
try:
    import _alea
except ImportError:
    _alea = None

# Import collection classes
from .collections import (
    CellCollection, Cell, TraceResult, TraceSegment, VoidResult,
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
        self._name = name

    @property
    def id(self) -> int:
        """Material MCNP ID."""
        return self._id

    @property
    def name(self) -> Optional[str]:
        """Material name."""
        return self._name

    @name.setter
    def name(self, value: Optional[str]) -> None:
        self._name = value

    @property
    def density(self) -> Optional[float]:
        """Material standard density, or None if not set."""
        return self._model._sys.material_get_density(self._index)

    @density.setter
    def density(self, value: float) -> None:
        self._model._sys.material_set_density(self._index, value)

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

    def __repr__(self) -> str:
        fields = [f"id={self._id}"]
        if self._name:
            fields.append(f"name={self._name!r}")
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
            return self._model is other._model and self._id == other._id
        return False

    def __hash__(self) -> int:
        return hash((id(self._model), self._id))


@dataclass
class _CellData:
    """Internal cell data storage.

    A cell is a region of space with a specific material assignment.
    This is the internal dataclass; users interact via :class:`Cell`
    (in ``collections.py``).

    Attributes:
        id: Cell number (must be positive).
        region: CSG region defining the cell geometry.
        material: Material number (0 for void).
        density: Material density (always positive).
        density_unit: Density unit — ``"g/cm3"`` or ``"atoms/b-cm"``.
        name: Optional cell name.
        universe: Universe this cell belongs to.
        fill: Universe to fill this cell with.
        fill_transform: Transform to apply to fill.
        importance: Importance for particle transport.
    """
    id: int
    region: 'Region'
    material: int = 0
    density: float = 0.0
    density_unit: str = "g/cm3"
    name: Optional[str] = None
    universe: int = 0
    fill: Optional[int] = None
    fill_transform: Optional[int] = None
    importance: float = 1.0

    def __post_init__(self):
        if self.id <= 0:
            raise ValueError("Cell ID must be positive")

    @property
    def is_void(self) -> bool:
        """Check if cell is void (no material)."""
        return self.material == 0

    @property
    def is_filled(self) -> bool:
        """Check if cell is filled with another universe."""
        return self.fill is not None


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
             universe_depth: int = -1,
             error_mode: str = "none") -> Dict[str, Any]:
        """Sample cells/materials on an axis-aligned or arbitrary slice grid.

        ``error_mode`` controls geometry diagnostics: ``"none"`` returns only
        cell/material IDs, ``"fast"`` adds fast coverage/error arrays, and
        ``"full"`` uses exact coverage, boundary ambiguity filtering,
        component classification, and analytical ``'error_lines'`` when
        available. Per-pixel fields are returned as one-dimensional NumPy
        arrays (``intc`` IDs and ``uint8`` diagnostics).
        """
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

    def surface_labels(self, grid_result, margin=20, boundary_by='cell'):
        """Find optimal surface label positions for a slice grid."""
        from .slicing import find_surface_label_positions
        return find_surface_label_positions(
            self._model, grid_result, margin, boundary_by)

    def check_overlaps(self, grid_result, universe_depth=-1):
        """Run comprehensive overlap detection on a slice grid."""
        from .slicing import check_grid_overlaps
        return check_grid_overlaps(self._model, grid_result, universe_depth)


class MeshApi:
    """Structured mesh operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    def export(self, filename: Union[str, Path], nx: int = 10, ny: int = 10,
               nz: int = 10,
               bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
               format: str = "gmsh", void_material_id: int = 0,
               auto_pad: float = 0.01) -> None:
        """Export geometry as a structured mesh."""
        model = self._model
        model._ensure_sys()
        kwargs = dict(filename=str(filename), nx=nx, ny=ny, nz=nz,
                      format=format, void_material_id=void_material_id,
                      auto_pad=auto_pad)
        if bounds is not None:
            kwargs.update(x_min=bounds[0], x_max=bounds[1],
                          y_min=bounds[2], y_max=bounds[3],
                          z_min=bounds[4], z_max=bounds[5])
        model._sys.mesh_export(**kwargs)

    def sample(self, nx: int = 10, ny: int = 10, nz: int = 10,
               bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
               void_material_id: int = 0,
               auto_pad: float = 0.01) -> Dict[str, Any]:
        """Sample geometry on a structured mesh."""
        model = self._model
        model._ensure_sys()
        kwargs = dict(nx=nx, ny=ny, nz=nz,
                      void_material_id=void_material_id,
                      auto_pad=auto_pad)
        if bounds is not None:
            kwargs.update(x_min=bounds[0], x_max=bounds[1],
                          y_min=bounds[2], y_max=bounds[3],
                          z_min=bounds[4], z_max=bounds[5])
        result = model._sys.mesh_sample(_as_buffers=True, **kwargs)
        return result


class IdApi:
    """ID renumbering and offset operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    def renumber_cells(self, start_id=1):
        self._model._ensure_sys()
        return self._model._sys.renumber_cells(start_id)

    def renumber_surfaces(self, start_id=1):
        self._model._ensure_sys()
        return self._model._sys.renumber_surfaces(start_id)

    def offset_cells(self, offset):
        self._model._ensure_sys()
        self._model._sys.offset_cell_ids(offset)

    def offset_surfaces(self, offset):
        self._model._ensure_sys()
        self._model._sys.offset_surface_ids(offset)

    def offset_materials(self, offset):
        self._model._ensure_sys()
        self._model._sys.offset_material_ids(offset)


class RepairApi:
    """Geometry cleanup and simplification operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    def flatten_universe(self, universe_id: int) -> None:
        self._model._ensure_sys()
        self._model._sys.flatten_universe(universe_id)

    def simplify(self) -> Dict[str, Any]:
        self._model._ensure_sys()
        return self._model._sys.flatten_all_cells()

    def split_union_cells(self):
        self._model._ensure_sys()
        return self._model._sys.split_union_cells()

    def expand_macrobodies(self):
        self._model._ensure_sys()
        return self._model._sys.expand_macrobodies()

    def tighten_bboxes(self, tolerance=1.0):
        self._model._ensure_sys()
        return self._model._sys.tighten_all_bboxes(tolerance)

    def tighten_cell_bbox(self, cell_id, tolerance=1.0):
        self._model._ensure_sys()
        idx = self._model._sys.cell_find(cell_id)
        if idx is None:
            raise KeyError(f"Cell {cell_id} not found")
        return self._model._sys.tighten_cell_bbox(idx, tolerance)

    def tighten_bbox_numerical(self, cell_id: int) -> None:
        self._model._ensure_sys()
        idx = self._model._sys.cell_find(cell_id)
        if idx is None:
            raise KeyError(f"Cell {cell_id} not found")
        self._model._sys.tighten_cell_bbox_numerical(idx)


class VoidApi:
    """Void generation operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    def generate(self,
                 bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
                 max_depth: int = 8,
                 min_size: float = 0.1,
                 probes_per_axis: int = 3,
                 region: Optional['Region'] = None) -> 'VoidResult':
        """Find empty space in the geometry using octree decomposition."""
        if _alea is None:
            raise RuntimeError("C extension not available")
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
        return voids._c_result.add_cells()

    def add_graveyard(self, voids: 'VoidResult') -> int:
        """Add a graveyard cell enclosing generated void bounds."""
        model = self._model
        model._ensure_sys()
        if not isinstance(voids, VoidResult):
            raise TypeError("add_graveyard() expects a VoidResult")
        if voids._model is not model:
            raise ValueError("VoidResult belongs to a different Model")
        return voids._c_result.add_graveyard()


class ValidationResult:
    """Structured result of a geometry validation run.

    Thin, Matplotlib-free wrapper over the raw dict returned by the C
    validator. The raw dict is preserved on :attr:`data`; the wrapper only
    adds convenience accessors. Error entries are plain dicts with keys such as
    ``type``, ``previous_cell_id``, ``found_cell_id``,
    ``expected_neighbor_cell_id``, ``surface_id``, ``crossing_point``,
    ``sample_point``, ``direction`` and ``universe_depth``.
    """

    #: Error type names emitted by the validator, in enum order.
    ERROR_TYPES = (
        "undefined_after_crossing",
        "overlap_after_crossing",
        "non_adjacent_transition",
        "missing_neighbor",
        "ambiguous_boundary",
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
        suffix = ", truncated" if self.truncated else ""
        return f"<ValidationResult {len(self.errors)} errors ({body}){suffix}>"


class AnalysisApi:
    """Diagnostics and analysis operations for a model."""

    def __init__(self, model: 'Model'):
        self._model = model

    def _validator_options(self, *, ray_count, seed, universe_depth, strict,
                           allow_exterior_void, hierarchical, max_errors,
                           max_crossings, sample_offset, t_max) -> Dict[str, Any]:
        return {
            "ray_count": ray_count,
            "seed": seed,
            "universe_depth": universe_depth,
            "strict": strict,
            "allow_exterior_void": allow_exterior_void,
            "hierarchical": hierarchical,
            "max_errors": max_errors,
            "max_crossings": max_crossings,
            "sample_offset": sample_offset,
            "t_max": t_max,
        }

    def validate_geometry(self, *, ray_count: int = 10000, seed: int = 0,
                          universe_depth: int = -1, strict: bool = True,
                          allow_exterior_void: bool = False,
                          hierarchical: bool = False, max_errors: int = 10000,
                          max_crossings: int = 0, sample_offset: float = 0.0,
                          t_max: float = 0.0) -> ValidationResult:
        """Transport-style geometry validation with auto-generated rays.

        Casts ``ray_count`` deterministic rays (seeded by ``seed``) through the
        model and classifies every surface crossing, reporting gaps, overlaps,
        non-adjacent transitions, missing neighbors and ambiguous boundaries.
        Results are reproducible for a fixed seed and ray count.
        """
        model = self._model
        model._ensure_query_caches()
        opts = self._validator_options(
            ray_count=ray_count, seed=seed, universe_depth=universe_depth,
            strict=strict, allow_exterior_void=allow_exterior_void,
            hierarchical=hierarchical, max_errors=max_errors,
            max_crossings=max_crossings, sample_offset=sample_offset, t_max=t_max)
        return ValidationResult(model._sys.validate_geometry(options=opts))

    def validate_ray(self, origin: Tuple[float, float, float],
                     direction: Tuple[float, float, float], *,
                     t_max: float = 0.0, universe_depth: int = -1,
                     strict: bool = True, allow_exterior_void: bool = False,
                     hierarchical: bool = False, max_errors: int = 10000,
                     max_crossings: int = 0,
                     sample_offset: float = 0.0) -> ValidationResult:
        """Validate geometry along a single ray from ``origin`` in ``direction``."""
        model = self._model
        model._ensure_query_caches()
        opts = self._validator_options(
            ray_count=0, seed=0, universe_depth=universe_depth, strict=strict,
            allow_exterior_void=allow_exterior_void, hierarchical=hierarchical,
            max_errors=max_errors, max_crossings=max_crossings,
            sample_offset=sample_offset, t_max=t_max)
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
                       hierarchical: bool = False, max_errors: int = 10000,
                       sample_offset: float = 0.0) -> ValidationResult:
        """Validate geometry by sampling boundary curves on a slice plane.

        Accepts the same plane specification as :meth:`SliceApi.curves`: either
        ``axis`` + ``value`` for an axis-aligned slice, or ``origin`` +
        ``normal`` (+ optional ``up``) for an arbitrary plane. ``bounds`` is
        required. Catches hidden nested overlaps that random rays can miss.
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
            allow_exterior_void=allow_exterior_void, hierarchical=hierarchical,
            max_errors=max_errors, max_crossings=0, sample_offset=sample_offset,
            t_max=0.0)
        u_min, u_max, v_min, v_max = bounds
        return ValidationResult(model._sys.validate_geometry_slice(
            origin, normal, up, u_min, u_max, v_min, v_max, options=opts))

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

    def find_overlaps(self, max_pairs: int = 100) -> List[Tuple[Cell, Cell]]:
        model = self._model
        model._ensure_sys()
        pairs = model._sys.find_overlaps(max_pairs)
        return [(Cell(model, idx1), Cell(model, idx2)) for idx1, idx2 in pairs]

    def bounding_sphere(self, tolerance=1.0):
        self._model._ensure_sys()
        return self._model._sys.compute_bounding_sphere(tolerance)

    def estimate_cell_volumes(self, n_rays=100000, center=None, radius=None):
        """Estimate the volume of each cell definition.

        Per-cell volume is only meaningful when every cell appears once, i.e. a
        geometry without fills/lattices (or one that has been flattened). When a
        cell definition is placed at many locations its per-definition total has
        no single physical meaning; use :meth:`estimate_path_volumes` for
        per-placement volumes instead.
        """
        model = self._model
        model._ensure_query_caches()
        if center is None or radius is None:
            cx, cy, cz, r = self.bounding_sphere()
            if center is None:
                center = (cx, cy, cz)
            if radius is None:
                radius = r
        ox, oy, oz = center
        return model._sys.estimate_cell_volumes(ox, oy, oz, radius, n_rays)

    def estimate_path_volumes(self, n_rays=100000):
        """Estimate volumes per concrete hierarchical placement (volume path).

        Returns a dict with ``volumes``, ``rel_errors`` and ``paths`` (one
        path-identity dict per entry).
        """
        self._model._ensure_query_caches()
        return self._model._sys.estimate_path_volumes(n_rays)

    def volume_path_at_point(self, x, y, z):
        """Resolve a world-space point to its concrete volume path, or None."""
        self._model._ensure_query_caches()
        return self._model._sys.volume_path_at_point(x, y, z)

    def remove_cells_by_volume(self, volumes, threshold):
        self._model._ensure_sys()
        return self._model._sys.remove_cells_by_volume(volumes, threshold)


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
        self._model._ensure_sys()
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
        self.title = title
        self._materials: Dict[int, Material] = {}
        # Cache live universe views and their optional Python-side names.
        # Membership is always derived from cells, never from this mapping.
        self._universes: Dict[int, Universe] = {}
        self._surfaces: Dict[int, 'Surface'] = {}

        # Python-side metadata (not stored in C)
        self._names: Dict[int, Optional[str]] = {}       # cell_id -> name
        self._importances: Dict[int, float] = {}          # cell_id -> importance
        self._importance_revision = 0
        self._importance_lookup_cache = None
        self._regions: Dict[int, 'Region'] = {}           # cell_id -> Region (optional)

        # Material MCNP ID -> C material index mapping
        self._material_index_map: Dict[int, int] = {}
        self._mixture_names: Dict[int, str] = {}  # mixture_id -> name

        # Internal C system (created lazily)
        self._sys = None
        # Cache keyed by (surface_id, positive) since sense is stored on node
        self._halfspace_node_cache: Dict[Tuple[int, bool], int] = {}

    def _ensure_sys(self):
        """Ensure internal C system exists."""
        if self._sys is None:
            if _alea is None:
                raise RuntimeError("C extension not available")
            self._sys = _alea.System()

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
        if material_id == 0:
            return -1
        # Mixtures are separate — don't register as material
        if self._is_mixture(material_id):
            return -1
        if material_id not in self._material_index_map:
            self._ensure_sys()
            self._material_index_map[material_id] = self._sys.add_material(material_id)
        return self._material_index_map[material_id]

    def _get_or_create_halfspace_node(self, surface: 'Surface', positive: bool) -> int:
        """Get or create a CSG node for a halfspace (surface + sense).

        Uses the csg_thor_*_surface functions which create surfaces with both
        positive and negative halfspace nodes, properly registered for raycast.
        """
        self._ensure_sys()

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
                surface.id, surface.x0, surface.y0, surface.z0, surface.t_sq
            )
        elif isinstance(surface, XCone):
            _, pos_node, neg_node = self._sys.cone_x_surface(
                surface.id, surface.x0, surface.y0, surface.z0, surface.t_sq
            )
        elif isinstance(surface, YCone):
            _, pos_node, neg_node = self._sys.cone_y_surface(
                surface.id, surface.x0, surface.y0, surface.z0, surface.t_sq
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

        # Cache both nodes for this surface
        self._halfspace_node_cache[(surface.id, True)] = pos_node
        self._halfspace_node_cache[(surface.id, False)] = neg_node
        self._surfaces[surface.id] = surface

        return pos_node if positive else neg_node

    # =========================================================================
    # Cell Management
    # =========================================================================

    def _set_cell_importance(self, cell_id: int, importance: float) -> None:
        """Update importance metadata and invalidate its raster lookup."""
        self._importances[cell_id] = importance
        self._importance_revision += 1
        self._importance_lookup_cache = None

    def _remove_cell_importance(self, cell_id: int) -> None:
        """Remove importance metadata and invalidate its raster lookup."""
        if cell_id in self._importances:
            self._importances.pop(cell_id)
            self._importance_revision += 1
            self._importance_lookup_cache = None

    def add_cell(self, region: 'Region', cell_id: Optional[int] = None,
                 material: Union[int, Material] = 0, density: float = 0.0,
                 density_unit: str = "g/cm3",
                 name: Optional[str] = None,
                 universe: Union[int, 'Universe'] = 0,
                 fill: Optional[Union[int, Universe]] = None,
                 importance: float = 1.0) -> Cell:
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
            importance: Particle importance.

        Returns:
            Cell wrapper for the created cell.
        """
        if density_unit not in ("g/cm3", "atoms/b-cm"):
            raise ValueError(
                f"density_unit must be 'g/cm3' or 'atoms/b-cm', got {density_unit!r}"
            )
        # Accept a Universe object or universe ID (like material below).
        fill = _coerce_universe_id(fill)
        if not isinstance(universe, int) and hasattr(universe, 'id'):
            universe = universe.id
        if isinstance(universe, bool) or not isinstance(universe, int):
            raise TypeError("universe must be a non-negative integer or Universe object")
        if universe < 0:
            raise ValueError("universe must be a non-negative integer")

        # Accept Material object or int
        if isinstance(material, Material):
            material = material.id

        self._ensure_sys()

        # Auto-assign cell_id
        if cell_id is None:
            # Use C cell count + existing IDs to find next available
            existing_ids = set(self._names.keys())
            for i in range(self._sys.cell_count):
                existing_ids.add(self._sys.get_cell_id(i))
            cell_id = max(existing_ids, default=0) + 1

        # Register material in C
        mat_index = self._ensure_material(material)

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

        # Apply mixture if material is a mixture
        if isinstance(material, int) and material != 0 and self._is_mixture(material):
            self._sys.cell_set_mixture(index, material)

        # Apply fill
        if fill is not None:
            self._sys.set_fill(index, fill, 0)

        # Store Python-side metadata
        self._names[cell_id] = name
        self._set_cell_importance(cell_id, importance)
        self._regions[cell_id] = region

        # Track surfaces
        for surface in region.get_surfaces():
            self._surfaces[surface.id] = surface

        return Cell(self, index)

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
            self._names.pop(cell_id, None)
            self._remove_cell_importance(cell_id)
            self._regions.pop(cell_id, None)

    def update_cell(self, cell_id: int,
                    material: Optional[Union[int, Material]] = None,
                    density: Optional[float] = None,
                    density_unit: Optional[str] = None,
                    importance: Optional[float] = None) -> Cell:
        """Update cell properties directly in the C backend.

        Args:
            cell_id: Cell ID to update
            material: New Material object or ID (None to keep current)
            density: New density (None to keep current)
            density_unit: New density unit (None to keep current)
            importance: New importance (None to keep current)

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

        if material is not None:
            if isinstance(material, Material):
                material = material.id
            mat_index = self._ensure_material(material)
            self._sys.cell_set_material(idx, mat_index)
        if density is not None or density_unit is not None:
            # Need current values to compute signed density
            info = self._sys.get_cell_by_index(idx)
            d = abs(density) if density is not None else abs(info['density'])
            if density_unit is not None:
                if density_unit not in ("g/cm3", "atoms/b-cm"):
                    raise ValueError(
                        f"density_unit must be 'g/cm3' or 'atoms/b-cm', got {density_unit!r}"
                    )
                is_mass = (density_unit == "g/cm3")
            else:
                is_mass = info.get('is_mass_density', True)
            signed = -d if is_mass else d
            self._sys.cell_set_density(idx, signed)
        if importance is not None:
            self._set_cell_importance(cell_id, importance)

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
        if not self._surfaces and self._sys is not None and self._sys.surface_count > 0:
            from .io import _build_surface_from_node
            for sid in self._sys.get_surface_ids():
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
                     density: Optional[float] = None) -> Material:
        """Add a material to the model.

        Args:
            material_id: Material number (positive integer). If ``None``, the
                next free ID is assigned by the backend — the same pattern as
                surfaces. Pass the explicit ID only when you need to match an
                existing numbering (e.g. an MCNP input you intend to merge).
            name: Optional material name.
            density: Optional standard density (g/cm3 if positive).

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

    def contains_point(self, x: float, y: float, z: float) -> bool:
        """Check if point is inside any cell (not void)."""
        return self.cell_at(x, y, z) is not None

    # =========================================================================
    # Export
    # =========================================================================

    def _expand_all_elements(self) -> None:
        """Expand element entries to nuclides for all materials before export."""
        count = self._sys.material_count()
        for i in range(count):
            if self._sys.material_element_count(i) > 0:
                self._sys.material_expand_elements(i)

    def export_mcnp(self, filename: Union[str, Path]) -> None:
        """Export model to MCNP format.

        Args:
            filename: Output file path.
        """
        self._ensure_sys()
        self._expand_all_elements()
        self._sys.export_mcnp(str(filename))

    def export_openmc(self, filename: Union[str, Path]) -> None:
        """Export model to OpenMC XML format.

        Args:
            filename: Output file path (geometry.xml).
        """
        self._ensure_sys()
        self._expand_all_elements()
        self._sys.export_openmc(str(filename))

    def export_serpent(self, filename: Union[str, Path]) -> None:
        """Export model to Serpent input format.

        Args:
            filename: Output file path.
        """
        self._ensure_sys()
        self._expand_all_elements()
        self._sys.export_serpent(str(filename))

    def to_mcnp_string(self) -> str:
        """Generate MCNP input as string.

        Returns:
            MCNP input file contents.
        """
        self._ensure_sys()
        # Use temporary file approach for now
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.inp', delete=False) as f:
            self.export_mcnp(f.name)
            f.flush()
            with open(f.name, 'r') as rf:
                content = rf.read()
            import os
            os.unlink(f.name)
            return content

    # =========================================================================
    # Mesh Export
    # =========================================================================

    # =========================================================================
    # Validation
    # =========================================================================

    def validate(self) -> List[str]:
        """Validate model for common issues.

        Returns:
            List of warning/error messages.
        """
        issues = []

        # Check for undefined materials in cells
        if self._sys:
            for i in range(self._sys.cell_count):
                info = self._sys.get_cell_by_index(i)
                mat_id = info.get('material_id', 0)
                if mat_id > 0 and mat_id not in self._materials:
                    issues.append(f"Cell {info['cell_id']} uses undefined material {mat_id}")

        # Check for overlaps
        overlaps = self.analysis.find_overlaps()
        for c1, c2 in overlaps:
            issues.append(f"Cells {c1.id} and {c2.id} overlap")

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
        """Extract a universe and all universes it references into a new Model.

        Args:
            universe_id: Universe ID to extract

        Returns:
            New Model with the extracted universe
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
              cell_aware: bool = False,
              global_pipeline: bool = False,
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
            cell_aware: Deprecated/no-op. Tracing now always uses the fast
                hierarchical pipeline, which already tests only the surfaces of
                cells along the ray. Pass ``global_pipeline=True`` to force the
                legacy global surface-BVH raycast instead.
            global_pipeline: If True, use the legacy global surface-BVH raycast
                (``alea_raycast``). Much slower on large models; kept only for
                comparison/compatibility.
            include_paths: Attach the resolved hierarchy path to each segment.
                This enables hierarchy-depth selection and detailed ownership
                diagnostics. Not available with ``global_pipeline=True``.

        Returns:
            TraceResult containing segments along the ray

        Example:
            # Trace with direction
            result = model.trace(origin=(0,0,0), direction=(1,0,0))

            # Trace between points
            result = model.trace(start=(0,0,0), end=(100,0,0))

            # Cell-aware trace (faster)
            result = model.trace(origin=(0,0,0), direction=(1,0,0), cell_aware=True)

            # Iterate segments
            for seg in result:
                print(f"{seg.cell}: {seg.length} cm")
        """
        self._ensure_sys()

        # Determine origin and direction
        if start is not None and end is not None:
            # Point-to-point mode
            ox, oy, oz = start
            ex, ey, ez = end
            dx, dy, dz = ex - ox, ey - oy, ez - oz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)
            if dist < 1e-10:
                return TraceResult(self, [], origin=(ox, oy, oz),
                                   direction=(0.0, 0.0, 0.0))
            # Normalize direction
            dx, dy, dz = dx/dist, dy/dist, dz/dist
            max_distance = dist
        elif origin is not None and direction is not None:
            ox, oy, oz = origin
            dx, dy, dz = direction
            # Normalize direction
            norm = math.sqrt(dx*dx + dy*dy + dz*dz)
            if norm < 1e-10:
                return TraceResult(self, [], origin=(ox, oy, oz),
                                   direction=(0.0, 0.0, 0.0))
            dx, dy, dz = dx/norm, dy/norm, dz/norm
        else:
            raise ValueError("Must provide either (origin, direction) or (start, end)")

        self._ensure_query_caches()

        # Call C raycast. The fast hierarchical pipeline tests only surfaces of
        # cells along the ray and is the default; the global surface-BVH path is
        # available behind global_pipeline for comparison/compatibility.
        if global_pipeline:
            if include_paths:
                raise ValueError("include_paths requires the hierarchical ray tracer")
            result = self._sys.raycast(ox, oy, oz, dx, dy, dz, max_distance)
            return TraceResult(self, result['segments'],
                               origin=(ox, oy, oz), direction=(dx, dy, dz),
                               hits=result['hits'])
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
        world-space normal arrays.
        """
        self._ensure_query_caches()
        return self._sys.render_3d(**kwargs)

    # =========================================================================
    # Design Document API - Export
    # =========================================================================

    def save(self, filename: Union[str, Path], format: Optional[str] = None) -> None:
        """Save model to file.

        Auto-detects format from extension or uses explicit format.

        Args:
            filename: Output file path
            format: Export format ('mcnp', 'openmc', or 'serpent').
                If None, detected from extension.

        Example:
            model.save("output.inp")              # MCNP (default)
            model.save("geometry.xml")            # OpenMC (from extension)
            model.save("geometry.serp")           # Serpent (from extension)
            model.save("output", format="mcnp")   # Explicit format
        """
        path = Path(filename)

        # Determine format
        if format is None:
            ext = path.suffix.lower()
            if ext in ('.xml',):
                format = 'openmc'
            elif ext in ('.serp', '.sss', '.serpent'):
                format = 'serpent'
            else:
                format = 'mcnp'

        if format == 'openmc':
            self.export_openmc(filename)
        elif format == 'serpent':
            self.export_serpent(filename)
        else:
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
             error_mode: str = "none",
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
             label_min_pixels: int = 100,
             label_margin: int = 20,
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
                ``"fill"``, or ``"importance"``. Values are taken from the
                sampled cell selected by ``universe_depth``.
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
            error_mode: Geometry diagnostic mode: ``"none"``, ``"fast"``, or
                ``"full"``.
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
            label_min_pixels: Minimum connected-region size for cell/material
                labels.
            label_margin: Minimum pixel margin from the grid edge for surface
                labels.
            **kwargs: Additional low-level plotting options such as
                ``cmap``, ``contour_color``, and ``contour_width``.

        Returns:
            The matplotlib ``Axes`` containing the plot.

        Examples:
            ``model.plot(axis="z", value=0, bounds=(-10, 10, -10, 10))``
            ``model.plot(axis="z", value=0, title="Midplane")``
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
            error_mode=error_mode,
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
            label_min_pixels=label_min_pixels,
            label_margin=label_margin,
            **kwargs,
        )

    def plot_views(self, bounds=None, save=None, **kwargs):
        """Plot three orthogonal views (XY, XZ, YZ)."""
        from .plotting import plot_views as _plot_views
        return _plot_views(self, bounds=bounds, save=save, **kwargs)
