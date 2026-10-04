# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""
Collection classes for cells, surfaces, and universes.

These provide Pythonic iteration, filtering, and selection over model contents.
Collections are views into the model - modifying the model updates the collection.
"""

from __future__ import annotations
from typing import (
    TYPE_CHECKING, Iterator, List, Optional, Tuple, Union,
    Callable, Any, Dict, Set
)
from dataclasses import dataclass, field
from collections.abc import MutableMapping
import math

if TYPE_CHECKING:
    from .model import Model, Transform, Universe
    from .nucdata import NucMaterial

try:
    import pyalea._alea as _alea
except ImportError:
    _alea = None


@dataclass(frozen=True)
class CellVolumeEstimate:
    """Deterministic interval estimate of one cell's universe-local volume."""

    cell_id: int
    universe_id: int
    method: str
    volume: float
    lower_bound: float
    upper_bound: float
    unresolved_volume: float
    relative_uncertainty: float
    bounds: Tuple[float, float, float, float, float, float]
    bounds_source: str
    complete_cell_domain: bool
    converged: bool
    resource_limit_reached: bool
    bounds_search_expansions: int
    requested_workers: int
    actual_workers: int
    stats: Dict[str, Any]
    split_strategy: str = "adaptive"
    evaluation_limit_reached: bool = False
    memory_limit_reached: bool = False


@dataclass(frozen=True)
class CellSimplificationResult:
    """Receipt for a proof-assisted, universe-local cell simplification."""

    cell_id: int
    universe_id: int
    method: str
    changed: bool
    applied: bool
    proven_empty: bool
    complete: bool
    root_node: int
    bounds: Tuple[float, float, float, float, float, float]
    bounds_source: str
    bounds_verified: bool
    bounds_assumption: str
    last_limit: str
    witness: Optional[Tuple[float, float, float]]
    requested_workers: int
    actual_workers: int
    frontier_task_count: int
    stats: Dict[str, int]


@dataclass(frozen=True)
class ModelSimplificationResult:
    """Aggregate receipt for an ordered batch of cell simplifications."""

    method: str
    changed: bool
    applied: bool
    complete: bool
    selected_cells: int
    changed_cells: int
    applied_cells: int
    proven_empty_cells: int
    complete_cells: int
    inconclusive_cells: int
    requested_workers: int
    actual_workers: int
    parallel_batch_count: int
    reserved_parallel_scratch_bytes: int
    cells: Tuple[CellSimplificationResult, ...]


def _coerce_universe_id(value) -> Optional[int]:
    """Coerce a universe-like value to a positive universe ID, or ``None``.

    Accepts an int ID, ``None`` (meaning "no fill"), or any object exposing
    an integer ``.id`` (a ``Universe`` or ``UniverseView``). This mirrors the
    way ``Material`` objects are accepted wherever a material is expected, so
    you can fill a cell with a universe object instead of juggling raw IDs.

    Raises:
        TypeError: if ``value`` is neither an int, ``None``, nor an object
            with an ``.id`` attribute.
        ValueError: if the resolved ID is not a positive integer.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("fill universe must be an int ID or Universe, not bool")
    if not isinstance(value, int) and hasattr(value, 'id'):
        value = value.id
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(
            "fill must be a universe ID (int) or Universe object, "
            f"got {type(value).__name__}"
        )
    if value <= 0:
        raise ValueError("fill universe must be a positive integer, or None")
    return value


@dataclass
class Cell:
    """Mutable view of a cell in the model.

    Provides access to cell properties and supports mutation via property
    setters. Mutations are pushed to the C backend immediately and invalidate
    this object's cached info so the next read reflects the change.

    Attributes:
        id: Cell ID (MCNP cell number)
        material: Material ID (0 for void)
        density: Material density
        temperature: Cell temperature in Kelvin, or None
        universe: Universe this cell belongs to
        fill: Universe ID filling this cell (None if not filled)
        fill_transform: Transform applied to the fill (None for identity)
        region: Python Region object for Python-built cells; imported cells
            expose a printable C-backed region when available
        importance: Mutable MCNP particle-importance mapping
        depth: Hierarchy depth (0 = root universe)
    """
    _model: 'Model'
    _index: int
    _depth: int = field(default=0, repr=False)
    _info: Optional[Dict[str, Any]] = field(default=None, repr=False, compare=False)
    _cell_id: Optional[int] = field(default=None, repr=False, compare=False)
    _token: Optional[int] = field(default=None, repr=False, compare=False)
    _undefined_fill: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._model._ensure_sys()
        if self._token is None:
            if self._cell_id is None:
                self._cell_id, self._token = self._model._cell_identity_at(
                    self._index)
            else:
                self._token = self._model._cell_token(self._cell_id)

    def _resolve_index(self) -> int:
        """Resolve this logical cell identity to its current native slot."""
        self._model._ensure_sys()
        self._index, self._cell_id = self._model._resolve_cell_token(self._token)
        return self._index

    @property
    def undefined_fill(self) -> bool:
        """True when this Cell was returned by a point query in an undefined
        fill region: the cell is a fill/lattice container whose filling
        universe has no cell at the queried point (an MCNP undefined region).
        Always False for cells not obtained from a point query."""
        return self._undefined_fill

    @property
    def id(self) -> int:
        """Cell ID (MCNP cell number)."""
        return self._get_info()['cell_id']

    @property
    def material(self) -> int:
        """Material ID (0 for void)."""
        return self._get_info()['material_id']

    @material.setter
    def material(self, value) -> None:
        from .model import Material
        if isinstance(value, Material):
            if value._model is not self._model:
                raise ValueError("material belongs to a different model")
            value = value.id
        mat_index = self._model._ensure_material(value)
        self._model._sys.cell_set_material(self._resolve_index(), mat_index)
        self._invalidate_cache()

    @property
    def density(self) -> float:
        """Material density (always positive)."""
        return self._get_info()['density']

    @density.setter
    def density(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("density must be finite")
        info = self._get_info()
        signed = -abs(value) if info.get('is_mass_density', True) else abs(value)
        self._model._sys.cell_set_density(self._resolve_index(), signed)
        self._invalidate_cache()

    @property
    def density_unit(self) -> str:
        """Density unit — ``"g/cm3"`` or ``"atoms/b-cm"``."""
        info = self._get_info()
        if info.get('is_mass_density', True):
            return "g/cm3"
        return "atoms/b-cm"

    @density_unit.setter
    def density_unit(self, value: str) -> None:
        if value not in ("g/cm3", "atoms/b-cm"):
            raise ValueError(
                f"density_unit must be 'g/cm3' or 'atoms/b-cm', got {value!r}"
            )
        info = self._get_info()
        current_density = abs(info['density'])
        signed = -current_density if value == "g/cm3" else current_density
        self._model._sys.cell_set_density(self._resolve_index(), signed)
        self._invalidate_cache()

    @property
    def temperature_K(self) -> Optional[float]:
        """Cell temperature in Kelvin, or ``None`` when it is not set."""
        return self._get_info().get('temperature')

    @temperature_K.setter
    def temperature_K(self, value: Optional[float]) -> None:
        self._model._ensure_sys()
        if value is None:
            self._model._sys.cell_clear_temperature(self._resolve_index())
        else:
            value = float(value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("temperature must be finite and positive")
            self._model._sys.cell_set_temperature(self._resolve_index(), value)
        self._invalidate_cache()

    @property
    def has_temperature(self) -> bool:
        """Whether a cell temperature was explicitly set."""
        return bool(self._get_info().get('has_temperature', False))

    def nuclear(self, xsdir, *, default_library=None, library=None,
                kT=None) -> 'NucMaterial':
        """Resolve this cell's local material for nuclear-data calculations.

        The cell density overrides the reusable material's density. When
        ``kT`` is omitted, an explicitly set cell temperature is converted
        from Kelvin to kT in MeV. If the cell has no temperature, the ACE
        tables selected by the composition/library suffix are used unchanged.

        Args:
            xsdir: An ``XsDir`` or path to an ACE cross-section directory.
            default_library: Library suffix for composition entries without
                an explicit suffix.
            library: Explicit library suffix override for every nuclide in
                the material, such as ``".32c"`` when an imported model
                contains references to another evaluation.
            kT: Optional explicit temperature override in MeV.
        """
        if self.is_material_void:
            raise ValueError(f"cell {self.id} is void and has no nuclear material")
        if self.is_filled:
            raise ValueError(
                f"cell {self.id} is filled by a universe and does not define "
                "one local nuclear material")
        if self._model._is_mixture(self.material):
            raise ValueError(
                f"cell {self.id} uses material mixture {self.material}, which "
                "cannot yet be resolved as one NucMaterial")

        from .nucdata import BOLTZMANN_MEV_PER_K

        if kT is None and self.temperature_K is not None:
            kT = self.temperature_K * BOLTZMANN_MEV_PER_K
        material = self._model.get_material(self.material)
        options = {"default_library": default_library, "kT": kT}
        if library is not None:
            options["library"] = library
        if self.density > 0.0:
            options.update(density=self.density,
                           density_unit=self.density_unit)
        resolved = material.nuclear(xsdir, **options)
        resolved._provenance.update({
            "source": "cell",
            "cell_id": self.id,
            "cell_density": self.density,
            "cell_density_unit": self.density_unit,
            "cell_density_fallback": self.density <= 0.0,
            "cell_temperature_K": self.temperature_K,
        })
        return resolved

    @property
    def universe(self) -> int:
        """Universe this cell belongs to."""
        return self._get_info()['universe_id']

    @property
    def fill(self) -> Optional[int]:
        """Universe ID filling this cell, or None."""
        fill = self._get_info().get('fill_universe', 0)
        return fill if fill > 0 else None

    @fill.setter
    def fill(self, value) -> None:
        """Set the fill. Accepts a universe ID, a Universe/UniverseView object,
        or ``None`` to remove the fill — mirroring how ``material`` accepts a
        Material object."""
        if (hasattr(value, '_model') and value._model is not None
                and value._model is not self._model):
            raise ValueError("universe belongs to a different model")
        fill_id = _coerce_universe_id(value)
        self._model._sys.set_fill(
            self._resolve_index(), fill_id if fill_id is not None else 0, 0)
        self._invalidate_cache()
        self._model._mark_geometry_changed()

    @property
    def fill_transform(self) -> Optional['Transform']:
        """Transform applied to this cell's fill, or ``None`` for identity."""
        transform_id = self._get_info().get('fill_transform', 0)
        if transform_id <= 0:
            return None
        from .model import Transform
        return Transform(id=transform_id, _model=self._model)

    @property
    def name(self) -> Optional[str]:
        """Cell name (if assigned during construction)."""
        native = self._model._sys.cell_get_name(self._resolve_index())
        return native if native is not None else self._model._names.get(self.id)

    @name.setter
    def name(self, value: Optional[str]) -> None:
        if value is not None and not isinstance(value, str):
            raise TypeError("cell name must be a string or None")
        self._model._sys.cell_set_name(self._resolve_index(), value)
        self._model._names[self.id] = value

    @property
    def bounds(self) -> Tuple[float, float, float, float, float, float]:
        """Bounding box (xmin, xmax, ymin, ymax, zmin, zmax)."""
        return self._get_info().get('bbox', (0, 0, 0, 0, 0, 0))

    @property
    def is_material_void(self) -> bool:
        """True if this owned cell has material ID zero."""
        return self.material == 0

    @property
    def is_filled(self) -> bool:
        """True if cell is filled with another universe."""
        return self.fill is not None

    @property
    def region(self) -> Any:
        """Python Region object for the cell.

        For models constructed via the Python API, returns the Region used
        to define the cell. For models loaded from file, returns a C-backed
        imported Region that can be printed and queried.
        """
        cell_id = self.id
        region = self._model._regions.get(cell_id)
        if region is None:
            from .io import _ImportedRegion
            region = _ImportedRegion(self._model._sys,
                                     self._get_info()['root_node'])
            self._model._regions[cell_id] = region
        return region

    @property
    def importance(self) -> 'ParticleImportance':
        """Mutable MCNP importance mapping keyed by particle name.

        The keys are ``'neutron'``, ``'photon'``, and ``'electron'`` and
        each defaults to ``1.0``. For example,
        ``cell.importance['photon'] = 0.5`` writes MCNP ``IMP:P``.
        """
        return ParticleImportance(self)

    @property
    def depth(self) -> int:
        """Hierarchy depth (0 = root universe).

        Set by cell_path_at() for hierarchical queries. For cells obtained
        via iteration or get_cell(), this is always 0.
        """
        return self._depth

    @property
    def is_lattice(self) -> bool:
        """True if this cell defines a lattice."""
        return self._get_info().get('lat_type', 0) != 0

    @property
    def lattice_type(self) -> int:
        """Lattice type: 0=none, 1=rectangular, 2=hexagonal."""
        return self._get_info().get('lat_type', 0)

    @property
    def lattice_pitch(self) -> Optional[Tuple[float, float, float]]:
        """Lattice element pitch (x, y, z), or None if not a lattice."""
        return self._get_info().get('lat_pitch')

    @property
    def lattice_fill(self) -> Optional[List[int]]:
        """Lattice fill universe IDs, or None if not a lattice."""
        return self._get_info().get('lat_fill')

    @property
    def lattice_lower_left(self) -> Optional[Tuple[float, float, float]]:
        """Lattice lower-left corner, or None if not a lattice."""
        return self._get_info().get('lat_lower_left')

    @property
    def lattice_dims(self) -> Optional[Tuple[int, int, int, int, int, int]]:
        """Lattice dimensions (imin,imax,jmin,jmax,kmin,kmax), or None if not a lattice."""
        return self._get_info().get('lat_fill_dims')

    @property
    def lattice_outer_universe(self) -> Optional[int]:
        """OpenMC universe outside finite lattice bounds, or None."""
        return self._get_info().get('lat_outer_universe')

    @property
    def comments(self) -> Optional[str]:
        """Comment lines preceding this cell (from MCNP 'C' lines), or None."""
        return self._get_info().get('comments')

    @comments.setter
    def comments(self, value: Optional[str]) -> None:
        self._model._ensure_sys()
        self._model._sys.set_comment(self._resolve_index(), value)
        self._invalidate_cache()

    @property
    def inline_comment(self) -> Optional[str]:
        """Inline comment (from MCNP '$' comment), or None."""
        return self._get_info().get('inline_comment')

    @inline_comment.setter
    def inline_comment(self, value: Optional[str]) -> None:
        self._model._ensure_sys()
        self._model._sys.set_inline_comment(self._resolve_index(), value)
        self._invalidate_cache()

    def expr(self, style: str = "mcnp") -> str:
        """Get CSG expression string for this cell.

        Args:
            style: Output style — ``"mcnp"`` (default) or ``"openmc"``.

        Returns:
            Human-readable CSG expression string.
        """
        self._model._ensure_sys()
        if style == "openmc":
            return self._model._sys.cell_expr(self._resolve_index(),
                                              union_op=" | ", inter_op=" ", compl_op="~")
        return self._model._sys.cell_expr(self._resolve_index())

    def estimate_volume(
        self,
        method: str = "octree",
        *,
        split_strategy: str = "adaptive",
        max_evaluations: int = 16_000_000,
        max_memory_bytes: int = 64 * 1024 * 1024,
        bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
        relative_tolerance: float = 1e-3,
        absolute_tolerance: float = 0.0,
        max_depth: int = 14,
        min_size: float = 0.0,
        samples_per_axis: int = 2,
        workers: int = 0,
        max_parallel_scratch_bytes: int = 64 * 1024 * 1024,
    ) -> CellVolumeEstimate:
        """Estimate this cell definition's volume in its own universe.

        ``bounds`` is optional. When supplied it is the universe-local
        integration domain and the returned volume is clipped to that box.
        Without it, finite cell bounds are used or discovered automatically.
        ``split_strategy`` selects adaptive interval-based axes, conventional
        octree subdivision, or binary longest-axis subdivision. ``max_depth``
        bounds the number of halvings per axis. ``max_evaluations`` counts
        classified boxes and speculative axis probes; ``max_memory_bytes``
        bounds explicit integration queue and batch storage.
        """
        if method != "octree":
            raise ValueError("method must be 'octree'")

        if split_strategy not in ("adaptive", "octree", "longest_axis"):
            raise ValueError("split_strategy must be 'adaptive', 'octree', or 'longest_axis'")

        def real_number(name: str, value: Any) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number")
            result = float(value)
            if not math.isfinite(result):
                raise ValueError(f"{name} must be finite")
            return result

        def nonnegative_number(name: str, value: Any) -> float:
            result = real_number(name, value)
            if result < 0.0:
                raise ValueError(f"{name} must be non-negative")
            return result

        def nonnegative_integer(name: str, value: Any) -> int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
            return value

        max_evaluations = nonnegative_integer("max_evaluations", max_evaluations)
        max_memory_bytes = nonnegative_integer("max_memory_bytes", max_memory_bytes)
        if not 1 <= max_evaluations <= 2**64 - 1:
            raise ValueError("max_evaluations must be between 1 and 2**64 - 1")
        if not 1024 <= max_memory_bytes <= 2**64 - 1:
            raise ValueError("max_memory_bytes must be between 1024 and 2**64 - 1")
        relative_tolerance = nonnegative_number(
            "relative_tolerance", relative_tolerance)
        absolute_tolerance = nonnegative_number(
            "absolute_tolerance", absolute_tolerance)
        min_size = nonnegative_number("min_size", min_size)
        max_depth = nonnegative_integer("max_depth", max_depth)
        if max_depth > (2**31 - 1) // 3:
            raise ValueError("max_depth must be at most 715827882")
        workers = nonnegative_integer("workers", workers)
        max_parallel_scratch_bytes = nonnegative_integer(
            "max_parallel_scratch_bytes", max_parallel_scratch_bytes)
        samples_per_axis = nonnegative_integer(
            "samples_per_axis", samples_per_axis)
        if not 1 <= samples_per_axis <= 32:
            raise ValueError("samples_per_axis must be between 1 and 32")

        normalized_bounds = None
        if bounds is not None:
            if isinstance(bounds, (str, bytes)):
                raise TypeError("bounds must be a sequence of six real numbers")
            try:
                values = tuple(bounds)
            except TypeError as exc:
                raise TypeError(
                    "bounds must be a sequence of six real numbers") from exc
            if len(values) != 6:
                raise ValueError("bounds must contain exactly six values")
            normalized_bounds = tuple(
                real_number(f"bounds[{i}]", value)
                for i, value in enumerate(values))
            if not (normalized_bounds[0] < normalized_bounds[1]
                    and normalized_bounds[2] < normalized_bounds[3]
                    and normalized_bounds[4] < normalized_bounds[5]):
                raise ValueError("each bounds minimum must be less than its maximum")

        info = self._get_info()
        self._model._ensure_sys()
        raw = self._model._sys.estimate_cell_volume(
            self._resolve_index(),
            bounds=normalized_bounds,
            split_strategy=split_strategy,
            max_evaluations=max_evaluations,
            max_memory_bytes=max_memory_bytes,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
            max_depth=max_depth,
            min_size=min_size,
            samples_per_axis=samples_per_axis,
            workers=workers,
            max_parallel_scratch_bytes=max_parallel_scratch_bytes,
        )
        return CellVolumeEstimate(
            cell_id=info['cell_id'],
            universe_id=info['universe_id'],
            method="octree",
            volume=raw['volume'],
            lower_bound=raw['lower_bound'],
            upper_bound=raw['upper_bound'],
            unresolved_volume=raw['unresolved_volume'],
            relative_uncertainty=raw['relative_uncertainty'],
            bounds=tuple(raw['bounds']),
            bounds_source=raw['bounds_source'],
            complete_cell_domain=bool(raw['complete_cell_domain']),
            converged=bool(raw['converged']),
            resource_limit_reached=bool(raw['resource_limit_reached']),
            bounds_search_expansions=raw['bounds_search_expansions'],
            requested_workers=raw['requested_workers'],
            actual_workers=raw['actual_workers'],
            stats=dict(raw['stats']),
            split_strategy=raw['split_strategy'],
            evaluation_limit_reached=bool(raw['evaluation_limit_reached']),
            memory_limit_reached=bool(raw['memory_limit_reached']),
        )

    def simplify(
        self,
        method: str = "octree_proof",
        *,
        bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
        apply: bool = False,
        max_depth: int = 12,
        max_nodes: int = 250_000,
        max_patterns: int = 64,
        max_candidates: int = 256,
        workers: int = 0,
        max_parallel_scratch_bytes: int = 64 * 1024 * 1024,
    ) -> CellSimplificationResult:
        """Discover and certify a simpler definition of this cell.

        Candidate expressions are inferred from spatial sign patterns, then
        accepted only when an interval-octree proof shows that their symmetric
        difference from the current expression is empty. The default is a
        read-only dry run; pass ``apply=True`` to install certified changes.

        The operation is local to the cell's own universe. Explicit ``bounds``
        are a caller assertion that the box is a complete proof domain, not a
        clipping box. ``bounds_verified`` reports whether aleathor could also
        verify that assertion from conservative support bounds.
        """
        if method != "octree_proof":
            raise ValueError("method must be 'octree_proof'")
        if not isinstance(apply, bool):
            raise TypeError("apply must be a bool")

        def nonnegative_integer(name: str, value: Any, *, positive=False) -> int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < (1 if positive else 0):
                qualifier = "positive" if positive else "non-negative"
                raise ValueError(f"{name} must be {qualifier}")
            return value

        max_depth = nonnegative_integer("max_depth", max_depth)
        max_nodes = nonnegative_integer("max_nodes", max_nodes, positive=True)
        max_patterns = nonnegative_integer("max_patterns", max_patterns)
        max_candidates = nonnegative_integer(
            "max_candidates", max_candidates, positive=True)
        workers = nonnegative_integer("workers", workers)
        max_parallel_scratch_bytes = nonnegative_integer(
            "max_parallel_scratch_bytes", max_parallel_scratch_bytes)

        normalized_bounds = None
        if bounds is not None:
            if isinstance(bounds, (str, bytes)):
                raise TypeError("bounds must be a sequence of six real numbers")
            try:
                values = tuple(bounds)
            except TypeError as exc:
                raise TypeError(
                    "bounds must be a sequence of six real numbers") from exc
            if len(values) != 6:
                raise ValueError("bounds must contain exactly six values")
            normalized = []
            for i, value in enumerate(values):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"bounds[{i}] must be a real number")
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"bounds[{i}] must be finite")
                normalized.append(value)
            normalized_bounds = tuple(normalized)
            if not (normalized_bounds[0] < normalized_bounds[1]
                    and normalized_bounds[2] < normalized_bounds[3]
                    and normalized_bounds[4] < normalized_bounds[5]):
                raise ValueError("each bounds minimum must be less than its maximum")

        info = self._get_info()
        self._model._ensure_sys()
        raw = self._model._sys.simplify_cell_proven(
            self._resolve_index(),
            bounds=normalized_bounds,
            apply=apply,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_patterns=max_patterns,
            max_candidates=max_candidates,
            workers=workers,
            max_parallel_scratch_bytes=max_parallel_scratch_bytes,
        )
        if raw['applied']:
            from .io import _ImportedRegion
            self._model._regions[info['cell_id']] = _ImportedRegion(
                self._model._sys, raw['root_node'])
            self._invalidate_cache()
            self._model._mark_geometry_changed()
        witness = raw['witness']
        return CellSimplificationResult(
            cell_id=info['cell_id'],
            universe_id=info['universe_id'],
            method="octree_proof",
            changed=bool(raw['changed']),
            applied=bool(raw['applied']),
            proven_empty=bool(raw['proven_empty']),
            complete=bool(raw['complete']),
            root_node=raw['root_node'],
            bounds=tuple(raw['bounds']),
            bounds_source=raw['bounds_source'],
            bounds_verified=bool(raw['bounds_verified']),
            bounds_assumption=raw['bounds_assumption'],
            last_limit=raw['last_limit'],
            witness=None if witness is None else tuple(witness),
            requested_workers=raw['requested_workers'],
            actual_workers=raw['actual_workers'],
            frontier_task_count=raw['frontier_task_count'],
            stats=dict(raw['stats']),
        )

    def _get_info(self) -> Dict[str, Any]:
        """Get authoritative cell information from the native system."""
        # Cell data can be changed through another handle or Model.update_cell;
        # reading it afresh keeps all handles coherent without per-handle cache
        # invalidation machinery.
        self._info = self._model._sys.get_cell_by_index(self._resolve_index())
        return self._info

    def _invalidate_cache(self) -> None:
        """Clear cached info (called after cell mutation)."""
        self._info = None

    def fill_with(self, universe,
                  transform: Union[int, 'Transform'] = 0) -> None:
        """Fill this cell with a universe.

        Args:
            universe: Universe object or universe ID (int).
            transform: Transform returned by :meth:`Model.add_transform`, or
                a transform ID. The default ``0`` is the identity transform.
        """
        fill_id = _coerce_universe_id(universe)
        if (hasattr(universe, '_model') and universe._model is not None
                and universe._model is not self._model):
            raise ValueError("universe belongs to a different model")
        if fill_id is None:
            raise ValueError("fill universe must be a positive integer")

        from .model import Transform
        if isinstance(transform, Transform):
            if transform._model is not self._model:
                raise ValueError("transform belongs to a different model")
            transform_id = transform.id
        else:
            if isinstance(transform, bool) or not isinstance(transform, int):
                raise TypeError(
                    "transform must be a Transform or non-negative integer ID")
            if transform < 0:
                raise ValueError("transform ID must be non-negative")
            transform_id = transform

        self._model._sys.set_fill(self._resolve_index(), fill_id, transform_id)
        self._invalidate_cache()
        self._model._mark_geometry_changed()

    def unfill(self) -> None:
        """Remove the fill from this cell."""
        self.fill = None

    def contains(self, x: float, y: float, z: float) -> bool:
        """Return whether any concrete occurrence contains a world point.

        The complete hierarchy is resolved from the root universe. Unlike the
        normal single-owner point query, this retains competing overlap branches
        and parent fill cells, so every placed occurrence of this cell is
        considered. Use :meth:`contains_local` to evaluate only this cell's CSG
        definition in its own universe coordinates.

        Raises:
            RuntimeError: If the hierarchy contains too many hits to establish
                that no occurrence of this cell contains the point.
        """
        self._model._ensure_query_caches()
        target_index = self._resolve_index()
        capacity = 256
        maximum_capacity = 16384
        while True:
            coverage = self._model._sys.find_all_cells_coverage(
                float(x), float(y), float(z), max_hits=capacity,
                universe_id=0, universe_depth=-1)
            if any(int(hit["cell_index"]) == target_index
                   for hit in coverage["hits"]):
                return True
            if not coverage["truncated"]:
                return False
            if capacity >= maximum_capacity:
                raise RuntimeError(
                    "global cell containment is inconclusive: the point "
                    "intersects at least {} hierarchy hits".format(
                        maximum_capacity))
            capacity = min(maximum_capacity, capacity * 2)

    def contains_local(self, x: float, y: float, z: float) -> bool:
        """Evaluate this cell's CSG definition in universe-local coordinates.

        This does not resolve fills, transforms, lattice placements, competing
        cells, or root-universe ownership. A reusable cell definition therefore
        has one local answer even when it has no concrete global placement.
        """
        info = self._get_info()
        self._model._ensure_sys()
        return bool(self._model._sys.point_inside(
            int(info["root_node"]), float(x), float(y), float(z)))

    def __repr__(self) -> str:
        info = self._get_info()
        fields = [f"id={info['cell_id']}"]

        name = self._model._names.get(info['cell_id'])
        if name:
            fields.append(f"name={name!r}")

        material_id = info['material_id']
        if material_id:
            fields.append(f"material={material_id}")
        else:
            fields.append("void=True")

        density = info.get('density', 0.0)
        if density:
            fields.append(f"density={density:g}")
            unit = "g/cm3" if info.get('is_mass_density', True) else "atoms/b-cm"
            fields.append(f"density_unit={unit!r}")

        temperature = info.get('temperature')
        if temperature is not None:
            fields.append(f"temperature_K={temperature:g}")

        fields.append(f"universe={info['universe_id']}")

        fill = info.get('fill_universe', 0)
        if fill > 0:
            fields.append(f"fill={fill}")

        lat_type = info.get('lat_type', 0)
        if lat_type:
            fields.append(f"lattice={lat_type}")

        if self._depth:
            fields.append(f"depth={self._depth}")

        return f"Cell({', '.join(fields)})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Cell):
            return self._model is other._model and self._token == other._token
        return False

    def __hash__(self) -> int:
        return hash((id(self._model), self._token))


class ParticleImportance(MutableMapping):
    """Live mapping view over one cell's MCNP particle importances."""

    _PARTICLES = ('neutron', 'photon', 'electron')

    def __init__(self, cell: Cell):
        self._cell = cell

    def __getitem__(self, particle: str) -> float:
        if particle not in self._PARTICLES:
            raise KeyError(particle)
        return float(self._cell._get_info().get('importance', {}).get(particle, 1.0))

    def __setitem__(self, particle: str, value: float) -> None:
        if particle not in self._PARTICLES:
            raise KeyError(particle)
        self._cell._model._set_cell_importance(self._cell.id, particle, value)
        self._cell._invalidate_cache()

    def __delitem__(self, particle: str) -> None:
        raise TypeError("particle importances cannot be deleted; assign 1.0 instead")

    def __iter__(self):
        return iter(self._PARTICLES)

    def __len__(self) -> int:
        return len(self._PARTICLES)


class CellCollection:
    """Collection of cells with filtering capabilities.

    Supports iteration, indexing, and filtering operations.
    Filter methods return new CellCollection instances that can be chained.

    Example:
        # Iterate all cells
        for cell in model.cells:
            print(cell.id, cell.material)

        # Filter by field equality
        fuel_cells = model.cells.filter(material=92)

        # Chain filters (AND) — same as passing both kwargs in one call
        u0_fuel = model.cells.filter(material=92).filter(universe=0)

        # Operators and negation
        heavy = model.cells.filter(density__gt=5)
        non_void = model.cells.exclude(material=0)

        # Arbitrary predicates via .where()
        named = model.cells.where(lambda c: c.name and c.name.startswith("fuel"))

        # Count / first / one
        len(fuel_cells)
        fuel_cells.first()
        fuel_cells.filter(universe=0).one()
    """

    def __init__(self, model: 'Model', indices: Optional[List[int]] = None):
        """
        Args:
            model: Parent model
            indices: Cell indices to include (None = all cells)
        """
        self._model = model
        # A filtered collection is a snapshot of logical identities.  Native
        # indices compact after deletion and therefore cannot safely be kept.
        self._tokens = None if indices is None else [
            model._cell_identity_at(index)[1] for index in indices
        ]

    def _get_indices(self) -> List[int]:
        """Get list of cell indices in this collection."""
        if self._tokens is not None:
            indices = []
            for token in self._tokens:
                try:
                    index, _ = self._model._resolve_cell_token(token)
                except ReferenceError:
                    continue
                indices.append(index)
            return indices
        # All cells
        self._model._ensure_sys()
        return list(range(self._model._sys.cell_count))

    def __len__(self) -> int:
        return len(self._get_indices())

    def __iter__(self) -> Iterator[Cell]:
        for idx in self._get_indices():
            yield Cell(self._model, idx)

    def __getitem__(self, cell_id: int) -> Cell:
        """Get a cell by its ID.

        Args:
            cell_id: Cell ID (MCNP cell number)

        Returns:
            Cell object

        Raises:
            KeyError: If cell ID not found in this collection
        """
        cell = self.get(cell_id)
        if cell is None:
            raise KeyError(f"Cell {cell_id} not found")
        return cell

    def __contains__(self, cell: Cell) -> bool:
        if not isinstance(cell, Cell):
            return False
        if cell._model is not self._model:
            return False
        if self._tokens is None:
            try:
                cell._resolve_index()
            except ReferenceError:
                return False
            return True
        return cell._token in self._tokens

    def __repr__(self) -> str:
        return f"CellCollection({len(self)} cells)"

    # =========================================================================
    # Filtering
    # =========================================================================

    def filter(self, **kwargs) -> 'CellCollection':
        """Filter cells by field equality or operator.

        Returns a new ``CellCollection`` containing the cells that match
        **all** of the supplied conditions (AND). Chain calls to add further
        conditions, or use :meth:`exclude` for the negated form.

        Supported fields: ``material``, ``universe``, ``fill``, ``density``,
        ``importance:neutron``, ``importance:photon``,
        ``importance:electron``, ``name``, ``is_material_void``, ``is_filled``. Use the
        ``field__op`` form for operators: ``__eq`` (default), ``__ne``,
        ``__gt``, ``__ge``, ``__lt``, ``__le``, ``__in`` (iterable),
        ``__between`` (``(lo, hi)`` inclusive), ``__startswith``,
        ``__endswith``, ``__contains``.

        ``material`` accepts either a material ID or a ``Material`` object.
        ``fill=None`` selects cells with no fill (mirrors ``cell.fill``);
        use ``exclude(fill=None)`` for "any fill".

        Example:
            model.cells.filter(material=fuel)              # by object
            model.cells.filter(material__in=[1, 2])         # multi
            model.cells.filter(universe=0, material=1)      # AND
            model.cells.filter(density__between=(5, 15))
            model.cells.filter(name__startswith="fuel_")
        """
        return self._apply_filters(kwargs, negate=False)

    def exclude(self, **kwargs) -> 'CellCollection':
        """Inverse of :meth:`filter` — keep cells that do *not* match.

        Example:
            model.cells.exclude(material=0)        # non-void
            model.cells.exclude(fill=None)         # cells that have any fill
        """
        return self._apply_filters(kwargs, negate=True)

    def where(self, predicate: Callable[[Cell], bool]) -> 'CellCollection':
        """Filter cells with an arbitrary predicate.

        Use this as the escape hatch when :meth:`filter` is not expressive
        enough (e.g. cross-field comparisons or expensive computations).

        Example:
            model.cells.where(lambda c: 5 < c.density < 15 and c.name)
        """
        filtered = [
            idx for idx in self._get_indices()
            if predicate(Cell(self._model, idx))
        ]
        return CellCollection(self._model, filtered)

    # ----- internals ---------------------------------------------------------

    _FIELD_GETTERS = {
        'material':    lambda c: c.material,
        'universe':    lambda c: c.universe,
        'fill':        lambda c: c.fill,
        'density':     lambda c: c.density,
        'importance:neutron': lambda c: c.importance['neutron'],
        'importance:photon': lambda c: c.importance['photon'],
        'importance:electron': lambda c: c.importance['electron'],
        'name':        lambda c: c.name,
        'is_material_void': lambda c: c.is_material_void,
        'is_filled':   lambda c: c.is_filled,
    }

    @staticmethod
    def _coerce_material(value):
        # Allow passing Material objects (or iterables of them) directly.
        if hasattr(value, 'id') and not isinstance(value, (int, bool)):
            return value.id
        return value

    @classmethod
    def _make_check(cls, key: str, value):
        if '__' in key:
            field, op = key.split('__', 1)
        else:
            field, op = key, 'eq'

        if field not in cls._FIELD_GETTERS:
            allowed = ', '.join(sorted(cls._FIELD_GETTERS))
            raise TypeError(
                f"Unknown filter field {field!r}; expected one of: {allowed}"
            )

        getter = cls._FIELD_GETTERS[field]

        if field == 'material':
            if op == 'in':
                value = [cls._coerce_material(v) for v in value]
            else:
                value = cls._coerce_material(value)

        if field == 'fill' and op == 'eq' and isinstance(value, int) \
                and not isinstance(value, bool) and value <= 0:
            raise ValueError("fill universe must be a positive integer or None")

        if op == 'eq':
            return lambda c: getter(c) == value
        if op == 'ne':
            return lambda c: getter(c) != value
        if op == 'gt':
            return lambda c: getter(c) is not None and getter(c) > value
        if op == 'ge':
            return lambda c: getter(c) is not None and getter(c) >= value
        if op == 'lt':
            return lambda c: getter(c) is not None and getter(c) < value
        if op == 'le':
            return lambda c: getter(c) is not None and getter(c) <= value
        if op == 'in':
            members = set(value)
            return lambda c: getter(c) in members
        if op == 'between':
            lo, hi = value
            return lambda c: getter(c) is not None and lo <= getter(c) <= hi
        if op == 'startswith':
            return lambda c: (getter(c) or "").startswith(value)
        if op == 'endswith':
            return lambda c: (getter(c) or "").endswith(value)
        if op == 'contains':
            return lambda c: value in (getter(c) or "")
        raise TypeError(f"Unknown filter operator {op!r} on field {field!r}")

    def _apply_filters(self, kwargs: dict, negate: bool) -> 'CellCollection':
        if not kwargs:
            return CellCollection(self._model, list(self._get_indices()))
        checks = [self._make_check(k, v) for k, v in kwargs.items()]

        def keep(cell):
            ok = all(check(cell) for check in checks)
            return not ok if negate else ok

        filtered = [
            idx for idx in self._get_indices()
            if keep(Cell(self._model, idx))
        ]
        return CellCollection(self._model, filtered)

    # =========================================================================
    # Lookup / aggregates
    # =========================================================================

    def get(self, cell_id: int) -> Optional[Cell]:
        """Get a cell by its ID, or ``None`` if not in this collection.

        Uses O(1) lookup via the C library when called on an unfiltered
        collection; falls back to linear scan for filtered subsets.
        """
        self._model._ensure_sys()

        if self._tokens is None:
            idx = self._model._sys.cell_find(cell_id)
            if idx is None:
                return None
            return Cell(self._model, idx)

        for token in self._tokens:
            try:
                idx, current_id = self._model._resolve_cell_token(token)
            except ReferenceError:
                continue
            if current_id == cell_id:
                return Cell(self._model, idx, _cell_id=current_id, _token=token)
        return None

    def count(self) -> int:
        """Number of cells in this collection. Same as ``len(coll)``."""
        return len(self)

    def first(self) -> Optional[Cell]:
        """First cell in iteration order, or ``None`` if empty."""
        for cell in self:
            return cell
        return None

    def one(self) -> Cell:
        """Return the single cell in this collection.

        Raises ``ValueError`` if the collection is empty or has more than one
        cell. Useful after a filter that should match exactly one cell.
        """
        n = len(self)
        if n == 0:
            raise ValueError("CellCollection.one(): no cells matched")
        if n > 1:
            raise ValueError(f"CellCollection.one(): expected 1 cell, got {n}")
        return next(iter(self))

    def take(self, n: int) -> 'CellCollection':
        """First ``n`` cells in iteration order, as a new collection."""
        if n < 0:
            raise ValueError("take(n) requires n >= 0")
        return CellCollection(self._model, list(self._get_indices())[:n])

    def ids(self) -> List[int]:
        """Cell IDs in iteration order (list, length matches the collection)."""
        return [Cell(self._model, idx).id for idx in self._get_indices()]

    def unique_materials(self) -> Set[int]:
        """Set of distinct material IDs referenced by cells in this collection."""
        return {Cell(self._model, idx).material for idx in self._get_indices()}

    def unique_universes(self) -> Set[int]:
        """Set of distinct universe IDs referenced by cells in this collection."""
        return {Cell(self._model, idx).universe for idx in self._get_indices()}

    def to_list(self) -> List[Cell]:
        """Convert to a list of Cell objects."""
        return list(self)


@dataclass(frozen=True)
class TracePathEntry:
    """One resolved cell occurrence on a hierarchical ray path."""
    cell: Optional[Cell]
    cell_id: int
    material_id: int
    universe_id: int
    fill_universe: int
    depth: int
    is_lattice: bool
    lattice_origin: Tuple[float, float, float]
    occurrence_key: int


@dataclass
class TraceSegment:
    """A segment of a ray trace through geometry.

    Attributes:
        cell: The cell this segment passes through (None for void)
        t_enter: Entry distance along ray
        t_exit: Exit distance along ray
        material: Material ID (0 for void)
        density: Material density
        enter_surface_id: Boundary crossed at t_enter (-1 none, 0 synthetic, >0 physical)
        exit_surface_id: Boundary crossed at t_exit (-1 none, 0 synthetic, >0 physical)
        resolution_flags: Bit flags qualifying the resolution (0 = fully
            resolved; bit 0x1 = undefined fill, see ``undefined_fill``)
        path: Resolved root-to-leaf hierarchy path when tracing requested
            ``include_paths=True``. Empty for ordinary or void traces.
    """
    cell: Optional[Cell]
    t_enter: float
    t_exit: float
    material: int
    density: float
    enter_surface_id: int = -1
    exit_surface_id: int = -1
    resolution_flags: int = 0
    path: Tuple[TracePathEntry, ...] = ()

    @property
    def undefined_fill(self) -> bool:
        """True when this segment's cell is a fill/lattice container whose
        filling universe has no cell here (an MCNP undefined region). The
        container is the deepest cell that actually contains the segment."""
        return bool(self.resolution_flags & 0x1)

    @property
    def length(self) -> float:
        """Length of this segment."""
        if self.t_exit > 1e30:
            return float('inf')
        return self.t_exit - self.t_enter

    @property
    def is_unowned(self) -> bool:
        """True if no cell owns this segment."""
        return self.cell is None

    @property
    def parent(self) -> Optional[TracePathEntry]:
        """Immediate parent occurrence, or ``None`` for root/void segments."""
        return self.path[-2] if len(self.path) >= 2 else None

    @property
    def container_cell(self) -> Optional[Cell]:
        """Immediate containing cell, if this segment was resolved through a fill."""
        parent = self.parent
        return parent.cell if parent is not None else None

    def cell_at_depth(self, universe_depth: int) -> Optional[Cell]:
        """Return the resolved cell at a requested hierarchy depth.

        ``-1`` selects the leaf. Positive depths fall back to the deepest
        available path entry not deeper than the requested depth.
        """
        if not self.path:
            return self.cell if universe_depth == -1 else None
        if universe_depth == -1:
            return self.path[-1].cell
        selected = None
        for entry in self.path:
            if entry.depth <= universe_depth:
                selected = entry
            else:
                break
        return selected.cell if selected is not None else None

    def __repr__(self) -> str:
        cell_str = f"cell={self.cell.id}" if self.cell else "void"
        return f"TraceSegment({cell_str}, length={self.length:.4f})"


class TraceResult:
    """Result of a ray trace through geometry.

    Supports iteration over segments and provides convenience methods
    for analyzing the trace.

    Example:
        trace = model.trace(origin=(0,0,0), direction=(1,0,0))

        for seg in trace:
            print(f"{seg.cell.id}: {seg.length} cm")

        # Total path length through material
        fuel_length = trace.path_length(material=92)
    """

    def __init__(self, model: 'Model', segments: List[Dict[str, Any]],
                 origin: Optional[Tuple[float, float, float]] = None,
                 direction: Optional[Tuple[float, float, float]] = None,
                 hits: Optional[List[Dict[str, Any]]] = None):
        self._model = model
        self._raw_segments = segments
        self._segments: Optional[List[TraceSegment]] = None
        # Capture logical identities while the trace's native indices and IDs
        # still describe the model that produced it. Numeric trace fields stay
        # snapshots; attached Cell handles follow surviving identities only.
        def capture_token(cell_id, index=None):
            if index is None and cell_id >= 0:
                index = model._sys.cell_find(cell_id)
            if index is None and cell_id >= 0:
                index = next((i for i in range(model._sys.cell_count)
                              if model._sys.get_cell_id(i) == cell_id), None)
            if index is None or index < 0:
                return None
            return model._cell_identity_at(index)[1]

        for segment in self._raw_segments:
            cell_id = segment.get('cell_id', -1)
            token = capture_token(cell_id)
            if token is not None:
                segment['_cell_token'] = token
            for entry in segment.get('path', ()):
                path_index = entry.get('cell_index')
                token = capture_token(entry.get('cell_id', -1), path_index)
                if token is not None:
                    entry['_cell_token'] = token
        # Ray geometry — needed for depth-aware plotting (universe_depth lookup
        # of the cell at each segment's midpoint). May be None if the trace
        # was constructed without them.
        self._origin = origin
        self._direction = direction
        self._hits = hits

    @property
    def hits(self) -> Optional[List[Dict[str, Any]]]:
        """Raw global surface-crossing list ``[{'t', 'surface_id'}, ...]``.

        These are the elementary breakpoints underneath the segments: every
        surface crossing along the ray, sorted, including crossings that did
        not change cell ownership (which the segments merge over). Only
        recorded by the global pipeline — ``None`` for the default fast
        hierarchical tracer, which tests only the current cell's surfaces.
        """
        return self._hits

    @property
    def origin(self) -> Optional[Tuple[float, float, float]]:
        """Ray origin in world coordinates, if known."""
        return self._origin

    @property
    def direction(self) -> Optional[Tuple[float, float, float]]:
        """Unit ray direction in world coordinates, if known."""
        return self._direction

    def _build_segments(self) -> List[TraceSegment]:
        """Convert raw segments to TraceSegment objects.

        Always returns Cell for consistency.
        """
        if self._segments is not None:
            return self._segments

        self._segments = []
        for seg in self._raw_segments:
            cell_id = seg['cell_id']
            cell = None
            token = seg.get('_cell_token')
            if token is not None:
                try:
                    idx, current_id = self._model._resolve_cell_token(token)
                except ReferenceError:
                    pass
                else:
                    cell = Cell(self._model, idx, _cell_id=current_id,
                                _token=token)

            path = []
            for entry in seg.get('path', ()):
                path_cell = None
                path_token = entry.get('_cell_token')
                if path_token is not None:
                    try:
                        path_index, current_id = self._model._resolve_cell_token(
                            path_token)
                    except ReferenceError:
                        pass
                    else:
                        path_cell = Cell(
                            self._model, path_index, _cell_id=current_id,
                            _token=path_token)
                path.append(TracePathEntry(
                    cell=path_cell,
                    cell_id=entry['cell_id'],
                    material_id=entry['material_id'],
                    universe_id=entry['universe_id'],
                    fill_universe=entry['fill_universe'],
                    depth=entry['depth'],
                    is_lattice=bool(entry['is_lattice']),
                    lattice_origin=tuple(entry['lattice_origin']),
                    occurrence_key=entry['occurrence_key'],
                ))

            self._segments.append(TraceSegment(
                cell=cell,
                t_enter=seg['t_enter'],
                t_exit=seg['t_exit'],
                material=seg['material_id'],
                density=seg['density'],
                enter_surface_id=seg.get('enter_surface_id', -1),
                exit_surface_id=seg.get('exit_surface_id', -1),
                resolution_flags=seg.get('resolution_flags', 0),
                path=tuple(path),
            ))

        return self._segments

    def __len__(self) -> int:
        return len(self._raw_segments)

    def __iter__(self) -> Iterator[TraceSegment]:
        for seg in self._build_segments():
            yield seg

    def __getitem__(self, key: int) -> TraceSegment:
        return self._build_segments()[key]

    def path_length(self, material: Optional[int] = None) -> float:
        """Calculate total path length through material.

        Args:
            material: Material ID to sum (None = all materials)

        Returns:
            Total path length in cm
        """
        total = 0.0
        for seg in self._build_segments():
            if seg.t_exit > 1e30:
                continue
            if material is None or seg.material == material:
                total += seg.length
        return total

    def cells_hit(self) -> List[Optional[Cell]]:
        """Get list of cells hit by the ray (in order)."""
        return [seg.cell for seg in self._build_segments()]

    def materials_hit(self) -> Set[int]:
        """Get set of materials encountered."""
        return {seg.material for seg in self._build_segments()}

    def plot(self, ax=None, color_by: Optional[str] = None,
             label_by: str = 'cell', show_labels: bool = True,
             show_surfaces: bool = True, show_legend: bool = True,
             legend_ncol: Optional[int] = None,
             t_max: float = None,
             figsize: Optional[Tuple[float, float]] = None,
             universe_depth: int = -1,
             title: Optional[str] = 'Ray path through geometry'):
        """Plot ray path as 1D bar chart.

        Args:
            ax: Matplotlib axes (creates new if None)
            color_by: Color segments by ``'material'``, ``'cell'``, or
                ``'density'``.
            label_by: Label bars by ``'cell'`` or ``'material'``.
            show_labels: Show cell/material labels inside ray segments.
            show_surfaces: Show boundary markers for enter/exit surface IDs.
            show_legend: Show legend mapping colors to materials
            legend_ncol: Number of columns in the legend. ``None`` auto-fits
                entries to the figure width.
            t_max: Maximum t value to show
            figsize: Figure size (width, height) in inches. Only used when
                ``ax`` is None. Defaults to ``(10, 2)``.
            universe_depth: Universe hierarchy depth used to choose the cell
                shown for each segment. ``-1`` (default) keeps the deepest
                cell from the trace; ``0`` selects the root cell; positive
                values select that depth, clamped to the available lineage.
                Adjacent segments resolving to the same cell at this depth
                are merged into a single bar.
            title: Plot title. Use ``None`` for no title.

        Returns:
            Matplotlib Axes
        """
        from .plotting import plot_ray_path
        return plot_ray_path(self, ax=ax, color_by=color_by,
                             label_by=label_by, show_labels=show_labels,
                             show_surfaces=show_surfaces, show_legend=show_legend,
                             legend_ncol=legend_ncol,
                             t_max=t_max, figsize=figsize,
                             universe_depth=universe_depth, title=title)

    def __repr__(self) -> str:
        return f"TraceResult({len(self)} segments)"


class VoidResult:
    """Result of void generation — a collection of axis-aligned bounding boxes
    covering empty space in the geometry.

    Supports iteration over boxes, merging, and conversion to CSG nodes.
    Commit generated voids through ``model.void.add(voids)`` so model
    mutations stay explicit on the void API.

    Example:
        voids = model.void.generate(bounds=(-10, 10, -10, 10, -10, 10))
        print(f"Found {len(voids)} void boxes")

        for box in voids:
            xmin, xmax, ymin, ymax, zmin, zmax = box
            print(f"  [{xmin:.1f}, {xmax:.1f}] x [{ymin:.1f}, {ymax:.1f}] x [{zmin:.1f}, {zmax:.1f}]")

        # Merge adjacent boxes to reduce count
        voids.merge()
    """

    def __init__(self, model: 'Model', c_result):
        self._model = model
        self._c_result = c_result

    @property
    def box_count(self) -> int:
        """Number of void boxes."""
        return self._c_result.box_count

    @property
    def execution_stats(self) -> Dict[str, int]:
        """Worker selection and bounded-scratch facts for generation."""
        return dict(self._c_result.execution_stats)

    def __len__(self) -> int:
        return self._c_result.box_count

    def get_box(self, index: int) -> Tuple[float, float, float, float, float, float]:
        """Get a single void box by index.

        Args:
            index: Box index (0-based)

        Returns:
            Tuple (xmin, xmax, ymin, ymax, zmin, zmax)
        """
        return self._c_result.get_box(index)

    def get_boxes(self) -> List[Tuple[float, float, float, float, float, float]]:
        """Get all void boxes.

        Returns:
            List of (xmin, xmax, ymin, ymax, zmin, zmax) tuples
        """
        return self._c_result.get_boxes()

    def merge(self) -> int:
        """Merge adjacent void boxes to reduce count while balancing complexity.

        Returns:
            Number of boxes after merging
        """
        return self._c_result.merge()

    def to_node(self) -> int:
        """Convert void result to a CSG node (union of boxes).

        Returns:
            Node ID in the C system
        """
        return self._c_result.to_node()

    def total_volume(self) -> float:
        """Compute total volume of all void boxes.

        Returns:
            Total void volume in cm^3
        """
        total = 0.0
        for box in self._c_result.get_boxes():
            xmin, xmax, ymin, ymax, zmin, zmax = box
            total += (xmax - xmin) * (ymax - ymin) * (zmax - zmin)
        return total

    def __iter__(self) -> Iterator[Tuple[float, float, float, float, float, float]]:
        for box in self._c_result.get_boxes():
            yield box

    def __getitem__(self, index: int) -> Tuple[float, float, float, float, float, float]:
        return self._c_result.get_box(index)

    def __repr__(self) -> str:
        return f"VoidResult({self.box_count} boxes)"
