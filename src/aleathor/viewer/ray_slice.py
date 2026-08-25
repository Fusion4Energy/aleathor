# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Renderer-independent compact ray-slice data."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional, Tuple

import numpy as np

from .plane import SlicePlane


Bounds = Tuple[float, float, float, float]

# Per-interval diagnostic flags published by native ray-slice validation.
RAY_SLICE_DIAG_FAST_DIRECTION_MISMATCH = 1 << 0
RAY_SLICE_DIAG_COVERAGE_GAP = 1 << 1
RAY_SLICE_DIAG_COVERAGE_OVERLAP = 1 << 2
RAY_SLICE_DIAG_COVERAGE_UNDEFINED_FILL = 1 << 3
RAY_SLICE_DIAG_COVERAGE_UNRESOLVED = 1 << 4
RAY_SLICE_DIAG_COVERAGE_TRUNCATED = 1 << 5
RAY_SLICE_DIAG_COVERAGE_ALLOWED_EXTERIOR = 1 << 6

#: Confirmed coverage findings. UNRESOLVED and TRUNCATED are excluded on
#: purpose: coverage could not be established there, which is neither a
#: geometry finding nor a clean result.
RAY_SLICE_DIAG_COVERAGE_FINDINGS = (RAY_SLICE_DIAG_COVERAGE_GAP |
                                    RAY_SLICE_DIAG_COVERAGE_OVERLAP |
                                    RAY_SLICE_DIAG_COVERAGE_UNDEFINED_FILL)

# Which optional fields the native result published.
RAY_SLICE_FIELD_FAST_FORWARD = 1 << 0
RAY_SLICE_FIELD_FAST_REVERSE = 1 << 1
RAY_SLICE_FIELD_OCCURRENCE_KEYS = 1 << 2
RAY_SLICE_FIELD_COVERAGE = 1 << 3
RAY_SLICE_FIELD_ADAPTIVE_ROWS = 1 << 4

# Adaptive refinement probe signals for validate_ray_slice(refine_signals=...).
RAY_SLICE_REFINE_SIGNATURE = 1 << 0
RAY_SLICE_REFINE_DISPLACEMENT = 1 << 1
RAY_SLICE_REFINE_DENSITY = 1 << 2
RAY_SLICE_REFINE_FINDING = 1 << 3


@dataclass(frozen=True)
class RaySliceResult:
    """Continuous slice-U intervals stored in a row-oriented CSR layout."""

    plane: SlicePlane
    bounds: Bounds
    row_v_centers: np.ndarray
    row_offsets: np.ndarray
    u_enter: np.ndarray
    u_exit: np.ndarray
    cell_ids: np.ndarray
    material_ids: np.ndarray
    densities: np.ndarray
    enter_surface_ids: np.ndarray
    exit_surface_ids: np.ndarray
    resolution_flags: np.ndarray
    projected_cell_ids: np.ndarray
    projected_material_ids: np.ndarray
    projected_universe_ids: np.ndarray
    projected_fill_universes: np.ndarray
    projected_depths: np.ndarray
    projected_is_lattice: np.ndarray
    projected_occurrence_keys: np.ndarray
    importances: np.ndarray
    trace_seconds: float
    segment_path_offsets: Optional[np.ndarray] = None
    path_cell_ids: Optional[np.ndarray] = None
    path_material_ids: Optional[np.ndarray] = None
    path_universe_ids: Optional[np.ndarray] = None
    path_fill_universes: Optional[np.ndarray] = None
    path_depths: Optional[np.ndarray] = None
    path_is_lattice: Optional[np.ndarray] = None
    path_lattice_origins: Optional[np.ndarray] = None
    path_occurrence_keys: Optional[np.ndarray] = None

    @property
    def row_count(self) -> int:
        return int(self.row_v_centers.size)

    @property
    def segment_count(self) -> int:
        return int(self.u_enter.size)

    @property
    def row_height(self) -> float:
        return (self.bounds[3] - self.bounds[2]) / self.row_count

    def row_slice(self, row: int) -> slice:
        """Return the interval slice for one screen-V row."""
        if row < 0 or row >= self.row_count:
            raise IndexError("ray-slice row index out of range")
        return slice(int(self.row_offsets[row]), int(self.row_offsets[row + 1]))

    def display_values(self, category: str) -> np.ndarray:
        """Return values resolved at the requested hierarchy depth."""
        values = {
            "cell": self.projected_cell_ids,
            "material": self.projected_material_ids,
            "density": self.densities,
            "universe": self.projected_universe_ids,
            "fill": self.projected_fill_universes,
            "importance": self.importances,
        }
        try:
            return values[str(category).lower()]
        except KeyError as exc:
            raise ValueError(
                "ray slice category must be 'cell', 'material', 'density', "
                "'universe', 'fill', or 'importance'"
            ) from exc

    def filter_mask(self, category: str, identifiers, *, action: str = "include") -> np.ndarray:
        """Return a presentation-only mask for compact intervals.

        The underlying native result is unchanged, so callers can update an
        include/exclude filter without retracing the slice.
        """
        action = str(action).lower()
        if action not in {"include", "exclude"}:
            raise ValueError("ray-slice filter action must be 'include' or 'exclude'")
        selected = np.asarray(tuple(identifiers), dtype=np.int64)
        mask = np.isin(self.display_values(category), selected)
        return ~mask if action == "exclude" else mask


@dataclass(frozen=True)
class RaySliceValidationResult:
    """Diagnostic intervals for one compact ray slice.

    ``render`` is the forward trace produced by the same native call, so
    enabling validation does not trace the normal viewer slice twice.

    The bidirectional check is trace-consistency evidence only: both directions
    can agree on the same incomplete ownership interpretation. Only the coverage
    check classifies gaps and overlaps, and its intervals carry the
    ``RAY_SLICE_DIAG_COVERAGE_*`` flags.

    With adaptive refinement, refined rows are published between the requested
    ones, so :attr:`row_count` exceeds ``render.row_count`` and rows must be
    located through :attr:`row_transverse_coordinates` and
    :attr:`row_base_indices` (``-1`` marks a refined row) rather than by index.
    """

    render: RaySliceResult
    row_offsets: np.ndarray
    u_enter: np.ndarray
    u_exit: np.ndarray
    flags: np.ndarray
    fast_forward_cell_ids: np.ndarray
    fast_reverse_cell_ids: np.ndarray
    fast_forward_occurrence_keys: np.ndarray
    fast_reverse_occurrence_keys: np.ndarray
    validation_seconds: float
    u_enter_forward_surface_ids: Optional[np.ndarray] = None
    u_enter_reverse_surface_ids: Optional[np.ndarray] = None
    u_exit_forward_surface_ids: Optional[np.ndarray] = None
    u_exit_reverse_surface_ids: Optional[np.ndarray] = None
    u_enter_provenance_flags: Optional[np.ndarray] = None
    u_exit_provenance_flags: Optional[np.ndarray] = None
    used_directional_cache: bool = False
    coverage_owner_counts: Optional[np.ndarray] = None
    row_transverse_coordinates: Optional[np.ndarray] = None
    row_direction_tags: Optional[np.ndarray] = None
    row_base_indices: Optional[np.ndarray] = None
    refinement_status: str = "not_requested"
    fields: int = 0

    @property
    def row_count(self) -> int:
        return int(self.row_offsets.size) - 1

    @property
    def interval_count(self) -> int:
        return int(self.u_enter.size)

    @property
    def has_coverage(self) -> bool:
        """True when intervals carry complete-coverage classifications."""
        return bool(self.fields & RAY_SLICE_FIELD_COVERAGE)

    @property
    def is_adaptive(self) -> bool:
        """True when published rows include refined rows and row provenance."""
        return bool(self.fields & RAY_SLICE_FIELD_ADAPTIVE_ROWS)

    @property
    def refinement_converged(self) -> bool:
        """False when refinement stopped at a depth, row, or spacing limit.

        The published rows remain valid, but they are an explicitly
        refinement-limited sample of the viewport, not the requested criteria.
        """
        return self.refinement_status in ("not_requested", "converged")

    def row_slice(self, row: int) -> slice:
        if row < 0 or row >= self.row_count:
            raise IndexError("ray-slice validation row index out of range")
        return slice(int(self.row_offsets[row]), int(self.row_offsets[row + 1]))

    def coverage_findings(self) -> np.ndarray:
        """Indices of intervals carrying a confirmed coverage finding."""
        return np.flatnonzero(self.flags & RAY_SLICE_DIAG_COVERAGE_FINDINGS)


def _native_plane(plane: SlicePlane) -> Tuple[Tuple[float, float, float],
                                               Tuple[float, float, float],
                                               Tuple[float, float, float]]:
    """Return origin, normal, and V/up vectors preserving public U/V axes."""
    if plane.axis == "z":
        return (0.0, 0.0, float(plane.value)), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)
    if plane.axis == "y":
        # C constructs U as V x N. Negative Y preserves the public X/Z view.
        return (0.0, float(plane.value), 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)
    if plane.axis == "x":
        return (float(plane.value), 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    if plane.origin is None or plane.normal is None:
        raise ValueError("arbitrary ray slice requires plane origin and normal")
    return tuple(plane.origin), tuple(plane.normal), tuple(plane.up or (0.0, 0.0, 1.0))


def trace_ray_slice(model, plane: SlicePlane, bounds: Bounds, *, n_rays: int = 200,
                    universe_depth: int = -1, include_paths: bool = False,
                    max_segments: int = 0, max_path_entries: int = 0,
                    max_output_bytes: int = 0) -> RaySliceResult:
    """Trace an arbitrary-plane slice into compact continuous intervals."""
    if not isinstance(plane, SlicePlane):
        raise TypeError("plane must be a SlicePlane")
    if int(n_rays) < 1:
        raise ValueError("n_rays must be positive")
    u_min, u_max, v_min, v_max = (float(value) for value in bounds)
    if not np.isfinite((u_min, u_max, v_min, v_max)).all() or u_max <= u_min or v_max <= v_min:
        raise ValueError("ray-slice bounds must be finite and increasing")
    if int(max_segments) < 0 or int(max_path_entries) < 0 or int(max_output_bytes) < 0:
        raise ValueError("ray-slice limits must be non-negative")
    system = getattr(model, "_sys", None)
    if system is None or not hasattr(system, "trace_ray_slice_compact"):
        raise RuntimeError("the active AleaTHOR native extension lacks compact ray-slice support")

    origin, normal, up = _native_plane(plane)
    started = perf_counter()
    raw = system.trace_ray_slice_compact(
        origin, normal, up, u_min, u_max, v_min, v_max, int(n_rays),
        projected_depth=int(universe_depth), include_paths=bool(include_paths),
        max_segments=int(max_segments), max_path_entries=int(max_path_entries),
        max_output_bytes=int(max_output_bytes),
    )
    return _ray_slice_result_from_raw(model, plane, (u_min, u_max, v_min, v_max), raw,
                                      trace_seconds=perf_counter() - started)


def trace_ray_slice_grid(model, plane: SlicePlane, bounds: Bounds, *, nu: int, nv: int,
                         universe_depth: int = -1, max_segments: int = 0,
                         max_output_bytes: int = 0):
    """Trace and rasterize a slice using libalea's fused native path.

    The returned dictionary deliberately matches the shared viewer grid
    contract.  Compact intervals remain available through :func:`trace_ray_slice`
    for validation, filtering, and continuous segment presentation.
    """
    if not isinstance(plane, SlicePlane):
        raise TypeError("plane must be a SlicePlane")
    nu, nv = int(nu), int(nv)
    if nu < 1 or nv < 1:
        raise ValueError("ray-slice raster dimensions must be positive")
    u_min, u_max, v_min, v_max = (float(value) for value in bounds)
    if not np.isfinite((u_min, u_max, v_min, v_max)).all() or u_max <= u_min or v_max <= v_min:
        raise ValueError("ray-slice bounds must be finite and increasing")
    if int(max_segments) < 0 or int(max_output_bytes) < 0:
        raise ValueError("ray-slice limits must be non-negative")
    system = getattr(model, "_sys", None)
    if system is None or not hasattr(system, "trace_ray_slice_grid"):
        raise RuntimeError("the active AleaTHOR native extension lacks ray-slice raster support")
    origin, normal, up = _native_plane(plane)
    grid = system.trace_ray_slice_grid(
        origin, normal, up, u_min, u_max, v_min, v_max, nu, nv,
        projected_depth=int(universe_depth), max_segments=int(max_segments),
        max_output_bytes=int(max_output_bytes),
    )
    # libalea uses -1 as its generic fill-universe void default; the shared
    # Python grid contract historically exposes 0 for void fill IDs.
    grid["fill_universe_ids"][grid["cell_ids"] < 0] = 0
    grid["origin"], grid["normal"], grid["up"] = origin, normal, up
    grid["importances"] = _cell_importances(model, grid["cell_ids"])
    return grid


def validate_ray_slice(model, plane: SlicePlane, bounds: Bounds, *, n_rays: int = 200,
                       universe_depth: int = -1, include_agreements: bool = False,
                       max_trace_intervals: int = 0, max_path_entries: int = 0,
                       max_output_intervals: int = 0,
                       max_output_bytes: int = 0, include_provenance: bool = False,
                       cache_width: int = 0, bidirectional: bool = True,
                       coverage: bool = False,
                       coverage_domain: Optional[Tuple[float, float]] = None,
                       coverage_unowned_is_exterior: bool = False,
                       coverage_report_exterior: bool = False,
                       max_coverage_owners: int = 0, max_coverage_rows: int = 0,
                       refinement_depth: int = 0, refine_signals: int = 0,
                       refine_displacement: float = 0.0,
                       refine_crossing_density: int = 0,
                       min_transverse_spacing: float = 0.0
                       ) -> RaySliceValidationResult:
    """Run native slice validation.

    By default this compares forward/reverse fast hierarchical traces, which is
    trace-consistency evidence only.  Set ``coverage=True`` to also classify
    each row with the complete-coverage sweep: it is the only check that reports
    gaps and overlaps, since both trace directions can agree on the same
    incomplete ownership interpretation.

    Set ``include_provenance`` to also return canonical endpoint surface
    metadata from libalea's reusable directional cache.

    Args:
        coverage_domain: ``(u_min, u_max)`` range in view U inside which
            ownership is required.  Unowned space inside it is a gap; outside
            it is allowed exterior.  The viewport is an observation window, not
            a validation domain, so coverage requires exactly one of this or
            ``coverage_unowned_is_exterior``.
        coverage_unowned_is_exterior: Treat all unowned space as allowed
            exterior; never a gap.
        coverage_report_exterior: Emit allowed-exterior intervals rather than
            omitting them.
        refinement_depth: Maximum adaptive refinement waves.  Above 0 the
            result publishes refined rows between the requested rows, so
            ``result.row_count`` exceeds ``n_rays`` and rows must be read
            through the published row provenance.
        refine_signals: Bitmask of ``RAY_SLICE_REFINE_*`` probe signals.  0
            selects signature difference alone.
    """
    if not isinstance(plane, SlicePlane):
        raise TypeError("plane must be a SlicePlane")
    if int(n_rays) < 1:
        raise ValueError("n_rays must be positive")
    u_min, u_max, v_min, v_max = (float(value) for value in bounds)
    if not np.isfinite((u_min, u_max, v_min, v_max)).all() or u_max <= u_min or v_max <= v_min:
        raise ValueError("ray-slice bounds must be finite and increasing")
    limits = (max_trace_intervals, max_path_entries, max_output_intervals,
              max_output_bytes, max_coverage_owners, max_coverage_rows,
              refinement_depth, refine_crossing_density)
    if any(int(limit) < 0 for limit in limits):
        raise ValueError("ray-slice validation limits must be non-negative")
    if int(cache_width) < 0:
        raise ValueError("cache_width must be non-negative")
    if not bidirectional and not coverage:
        raise ValueError("validation requires the bidirectional or the coverage check")
    if coverage and (coverage_domain is not None) == bool(coverage_unowned_is_exterior):
        raise ValueError("coverage validation requires exactly one of coverage_domain "
                         "or coverage_unowned_is_exterior")
    if coverage_domain is not None:
        domain_u_min, domain_u_max = (float(value) for value in coverage_domain)
        if not (domain_u_min < domain_u_max):
            raise ValueError("coverage_domain must be a non-empty increasing U range")
        coverage_domain = (domain_u_min, domain_u_max)
    system = getattr(model, "_sys", None)
    if system is None or not hasattr(system, "validate_ray_slice_compact"):
        raise RuntimeError("the active AleaTHOR native extension lacks compact ray-slice validation support")
    origin, normal, up = _native_plane(plane)
    started = perf_counter()
    raw = system.validate_ray_slice_compact(
        origin, normal, up, u_min, u_max, v_min, v_max, int(n_rays),
        projected_depth=int(universe_depth), include_agreements=bool(include_agreements),
        max_trace_intervals=int(max_trace_intervals), max_path_entries=int(max_path_entries),
        max_output_intervals=int(max_output_intervals), max_output_bytes=int(max_output_bytes),
        include_provenance=bool(include_provenance), cache_width=int(cache_width),
        bidirectional=bool(bidirectional), coverage=bool(coverage),
        coverage_domain=coverage_domain,
        coverage_unowned_is_exterior=bool(coverage_unowned_is_exterior),
        coverage_report_exterior=bool(coverage_report_exterior),
        max_coverage_owners=int(max_coverage_owners),
        max_coverage_rows=int(max_coverage_rows),
        refinement_depth=int(refinement_depth), refine_signals=int(refine_signals),
        refine_displacement=float(refine_displacement),
        refine_crossing_density=int(refine_crossing_density),
        min_transverse_spacing=float(min_transverse_spacing),
    )
    elapsed = perf_counter() - started
    render = _ray_slice_result_from_raw(model, plane, (u_min, u_max, v_min, v_max), raw["render"],
                                        trace_seconds=elapsed)
    return RaySliceValidationResult(
        render=render, row_offsets=raw["row_offsets"], u_enter=raw["u_enter"],
        u_exit=raw["u_exit"], flags=raw["flags"],
        fast_forward_cell_ids=raw["fast_forward_cell_ids"],
        fast_reverse_cell_ids=raw["fast_reverse_cell_ids"],
        fast_forward_occurrence_keys=raw["fast_forward_occurrence_keys"],
        fast_reverse_occurrence_keys=raw["fast_reverse_occurrence_keys"],
        validation_seconds=elapsed,
        u_enter_forward_surface_ids=raw.get("u_enter_forward_surface_ids"),
        u_enter_reverse_surface_ids=raw.get("u_enter_reverse_surface_ids"),
        u_exit_forward_surface_ids=raw.get("u_exit_forward_surface_ids"),
        u_exit_reverse_surface_ids=raw.get("u_exit_reverse_surface_ids"),
        u_enter_provenance_flags=raw.get("u_enter_provenance_flags"),
        u_exit_provenance_flags=raw.get("u_exit_provenance_flags"),
        used_directional_cache=bool(raw.get("used_directional_cache", False)),
        coverage_owner_counts=raw.get("coverage_owner_counts"),
        row_transverse_coordinates=raw.get("row_transverse_coordinates"),
        row_direction_tags=raw.get("row_direction_tags"),
        row_base_indices=raw.get("row_base_indices"),
        refinement_status=str(raw.get("refinement_status_name", "not_requested")),
        fields=int(raw.get("fields", 0)),
    )


def _ray_slice_result_from_raw(model, plane: SlicePlane, bounds: Bounds, raw, *,
                               trace_seconds: float) -> RaySliceResult:
    u_min, u_max, v_min, v_max = bounds
    row_count = int(raw["row_count"])
    row_v_centers = np.linspace(v_min, v_max, row_count, endpoint=False)
    row_v_centers += (v_max - v_min) / (2 * row_count)
    path_lattice_origins = raw.get("path_lattice_origins_xyz")
    if path_lattice_origins is not None:
        path_lattice_origins = path_lattice_origins.reshape((-1, 3))
    importances = _cell_importances(model, raw["projected_cell_ids"])
    return RaySliceResult(
        plane=plane, bounds=bounds, row_v_centers=row_v_centers,
        row_offsets=raw["row_offsets"], u_enter=raw["u_enter"], u_exit=raw["u_exit"],
        cell_ids=raw["cell_ids"], material_ids=raw["material_ids"], densities=raw["densities"],
        enter_surface_ids=raw["enter_surface_ids"], exit_surface_ids=raw["exit_surface_ids"],
        resolution_flags=raw["resolution_flags"],
        projected_cell_ids=raw["projected_cell_ids"],
        projected_material_ids=raw["projected_material_ids"],
        projected_universe_ids=raw["projected_universe_ids"],
        projected_fill_universes=raw["projected_fill_universes"],
        projected_depths=raw["projected_depths"],
        projected_is_lattice=raw["projected_is_lattice"],
        projected_occurrence_keys=raw["projected_occurrence_keys"],
        importances=importances,
        trace_seconds=trace_seconds,
        segment_path_offsets=raw.get("segment_path_offsets"),
        path_cell_ids=raw.get("path_cell_ids"), path_material_ids=raw.get("path_material_ids"),
        path_universe_ids=raw.get("path_universe_ids"),
        path_fill_universes=raw.get("path_fill_universes"), path_depths=raw.get("path_depths"),
        path_is_lattice=raw.get("path_is_lattice"),
        path_lattice_origins=path_lattice_origins,
        path_occurrence_keys=raw.get("path_occurrence_keys"),
    )


def _cell_importances(model, cell_ids: np.ndarray) -> np.ndarray:
    """Map cell IDs through a model-cached dense or sparse importance table."""
    values = np.asarray(cell_ids)
    revision = getattr(model, "_importance_revision", 0)
    cached = getattr(model, "_importance_lookup_cache", None)
    if cached is None or cached[0] != revision:
        system = getattr(model, "_sys", None)
        count = int(system.cell_count) if system is not None else 0
        cell_info = (system.get_cell_by_index(index) for index in range(count))
        pairs = [(int(info["cell_id"]), float(
            info.get("importance", {}).get("neutron", 1.0)))
                 for info in cell_info]
        ids = np.fromiter((pair[0] for pair in pairs), dtype=np.int64,
                          count=count)
        importance_values = np.fromiter(
            (pair[1] for pair in pairs), dtype=float, count=count)
        if ids.size:
            order = np.argsort(ids)
            ids, importance_values = ids[order], importance_values[order]
        max_id = int(ids[-1]) if ids.size else -1
        dense_limit = min(4_000_000, max(4096, ids.size * 16))
        if max_id >= 0 and max_id <= dense_limit:
            lookup = np.zeros(max_id + 1, dtype=float)
            nonnegative = ids >= 0
            lookup[ids[nonnegative]] = importance_values[nonnegative]
            cached = (revision, "dense", lookup, None)
        else:
            cached = (revision, "sparse", ids, importance_values)
        model._importance_lookup_cache = cached

    output = np.zeros(values.shape, dtype=float)
    flat_values = values.reshape(-1)
    flat_output = output.reshape(-1)
    valid = flat_values >= 0
    if cached[1] == "dense":
        lookup = cached[2]
        valid &= flat_values < lookup.size
        flat_output[valid] = lookup[flat_values[valid]]
    else:
        ids, importance_values = cached[2], cached[3]
        requested = flat_values[valid]
        positions = np.searchsorted(ids, requested)
        matched = positions < ids.size
        matched[matched] &= ids[positions[matched]] == requested[matched]
        resolved = np.zeros(requested.size, dtype=float)
        resolved[matched] = importance_values[positions[matched]]
        flat_output[valid] = resolved
    return output
