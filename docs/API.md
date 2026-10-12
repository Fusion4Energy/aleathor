<!--
SPDX-FileCopyrightText: 2026 F4E

SPDX-License-Identifier: EUPL-1.2
-->

# API Reference

Every public class, method, and function in aleathor, grouped by what you're trying to do.

**Conventions**:
- All geometry operations require the bundled `pyalea._alea` C extension. If it is unavailable, `RuntimeError` is raised.
- Cell IDs are MCNP-numbered (positive integers). Cell indices are 0-based internal positions.
- Methods that query the geometry automatically rebuild the internal C system if changes are pending.

---

## Loading Models

### Parallel runtime

```python
aleathor.parallel_max_threads() -> int
aleathor.set_parallel_threads(threads: int) -> int
```

`ALEA_NUM_THREADS` selects the initial process worker limit. Call
`set_parallel_threads()` before the first parallel operation to override it;
zero restores hardware detection. Per-operation nonzero worker arguments take
precedence for active work and scratch accounting, while zero uses the process
limit. They do not shrink the persistent native thread team; set the process
limit before first use when total created threads must be bounded.

### ath.load

```python
ath.load(filename, *, format=None, populate_regions=True) -> Model
```

Load a geometry file, auto-detecting format from extension. `.alea.xml` files
are read as native ALEA XML, other `.xml` files as OpenMC, and everything else
as MCNP (`.inp`, `.i`, `.mcnp`, or no extension). Pass `format="mcnp"`,
`"openmc"`, or `"alea"` to override inference; unknown explicit values raise.

### ath.read_mcnp

```python
ath.read_mcnp(filename: str) -> Model
```

Parse an MCNP input file. Handles cell cards, surface cards, data cards (materials, transforms), `LIKE BUT`, cell complements (`#cell`), macrobodies, universe fills, and lattices.

### ath.read_mcnp_string

```python
ath.read_mcnp_string(content: str) -> Model
```

Parse MCNP input from a string instead of a file.

### ath.read_openmc

```python
ath.read_openmc(filename: str) -> Model
```

Parse an OpenMC XML geometry file.

### ath.read_openmc_string

```python
ath.read_openmc_string(content: str) -> Model
```

Parse OpenMC XML input from a string instead of a file.

### Native ALEA XML

```python
ath.read_alea(filename: str, *, populate_regions: bool = True) -> Model
ath.read_alea_string(content: str, *, populate_regions: bool = True) -> Model
```

Load libalea's native XML interchange format. Its conventional suffix is
`.alea.xml`. Titles and cell/material names are editable through the Python
model and preserved by ALEA export. Nuclides need an explicit library suffix;
export rejects compositions that the native format cannot represent.

---

## Model

### Constructor

```python
Model(title: str = "aleathor Model")
```

Create an empty model. Cells, materials, and surfaces are added programmatically.

### Properties

```python
model.title         # str: Model title
model.cells         # CellCollection: all cells, with filtering support
model.surfaces      # Dict[int, Surface]: all surfaces by ID
model.materials     # List[Material]: all materials
model.universes     # List[Universe]: live views of cell-defined universes
model.backend.config        # Dict[str, Any]: system configuration (getter/setter)
model.backend.volume_path_count  # int: concrete hierarchical volume paths
```

`Model.title` is Python-side descriptive metadata used by representations and
plotting. Native text exporters currently emit their own format header; setting
`Model.title` does not change that header.

---

## Cell Management

### model.add_cell

```python
model.add_cell(
    region: Region,
    cell_id: int = None,      # Auto-assigned if None
    material: int = 0,         # 0 = void
    density: float = 0.0,
    density_unit: str = "g/cm3",
    name: str = None,
    universe: int = 0,
    fill: int = None,          # Universe to fill with
    importance: Mapping[str, float] = None,
    temperature: float = None,
) -> Cell
```

Add a cell to the model and push it to the C backend. `density` is passed as a positive magnitude; `density_unit` controls whether it is stored as mass density (`"g/cm3"`, negative in MCNP syntax) or atom density (`"atoms/b-cm"`, positive in MCNP syntax). Returns a `Cell` view.

### model.get_cell

```python
model.get_cell(cell_id: int) -> Cell
model[cell_id] -> Cell    # Subscript notation
```

Get cell by MCNP cell ID. Returns a `Cell`. Raises `KeyError` if not found.

### model.update_cell

```python
model.update_cell(
    cell_id: int,
    material: int = None,     # None = keep current
    density: float = None,
    density_unit: str = None,
    importance: Mapping[str, float] = None,
) -> Cell
```

Update cell properties in the C backend. Only provided fields are changed. Returns a fresh `Cell`. Raises `KeyError` if not found.

### model.remove_cell

```python
model.remove_cell(cell_id: int) -> None
```

Remove cell by ID. No-op if not found.

`Cell` handles identify a model-owned cell rather than a native array slot.
They survive cell-index compaction and ID renumbering, and their hash remains
stable. A handle retained after removal raises `ReferenceError`; creating a new
cell with the same numeric ID does not revive it. `model.cells` is live, while
`filter()`, `exclude()`, `where()`, and `take()` capture a fixed selection of
identities and omit members that are later deleted.

Imported/native-backed regions belong to their source model. Passing one to
`add_cell()` on another model raises `ValueError`; rebuild the geometry from
ordinary Python surfaces when cross-model reuse is needed.

---

## Material Management

### model.add_material

```python
model.add_material(
    material_id: int = None,    # None → auto-assign next free ID
    name: str = None,
    density: float = None,
) -> Material
```

Add a material. If `material_id` is `None` (the default), the backend assigns the next free ID. Pass an explicit positive integer only when you need to match an existing numbering. Raises `ValueError` if an explicit ID already exists or is `<= 0`. The returned `Material` can be passed directly to `add_cell(material=...)` — no need to track the numeric ID.

### model.get_material

```python
model.get_material(material_id: int) -> Material
```

Get material by ID. Raises `KeyError` if not found.

### model.add_mixture

```python
model.add_mixture(
    material_ids: List[int],
    fractions: List[float],
    new_id: int = 0,          # 0 = auto-assign
    name: str = None,
) -> int
```

Add a weighted mixture of existing materials. Fractions are normalized automatically. Returns the assigned material ID.

---

## Universe Management

### model.add_universe

```python
model.add_universe(universe_id: int, name: str = None) -> Universe
```

Register optional metadata for a universe. A universe becomes defined when at
least one cell belongs to it (for example,
`model.add_cell(..., universe=universe_id)`). Registering a name alone does
not create geometry or add a cell-less universe to `model.universes`.

### model.get_universe

```python
model.get_universe(universe_id: int) -> Universe
```

---

## Point Queries

Most code should use `cell_at()`. Use `cell_path_at()` only when you need to inspect the nested universe path that led to the returned cell.

### model.cell_at

```python
model.cell_at(x: float, y: float, z: float) -> Optional[Cell]
```

Find the terminal cell containing the point. This is the normal point query: it follows universe fills and returns the innermost cell reached by that traversal. Returns `None` if no cell claims the point.

Use this for questions like "which cell/material contains this coordinate?"

### model.cell_path_at

```python
model.cell_path_at(x: float, y: float, z: float) -> List[Cell]
```

Return the containment path through nested universes. Results are ordered by depth, where `0` is the outermost/root-level cell. Each `Cell` has its `depth` property set.

Use this for debugging FILL/universe nesting. In a non-nested model, this usually returns either an empty list or a one-cell list.

### model.has_cell_at

```python
model.has_cell_at(x: float, y: float, z: float) -> bool
```

Check whether any cell owns the point. A material-zero cell and an
undefined-fill container both count as owned; true unowned space does not.

## Geometry Validation

Transport-style geometry validation casts rays (or samples a slice plane) and
classifies every surface crossing, catching the same class of errors a particle
transport code exposes during tracking: gaps, overlaps, and invalid transitions.
It is opt-in and does not affect ordinary queries or plotting.

The analysis namespace separates sampled screening, point confirmation, and
bounded verification. These methods do not share a single boolean notion of
"valid": inspect completion, scope, truncation, and evidence fields in their
results.

| Method | Purpose |
| --- | --- |
| `coverage_at(x, y, z, ...)` | Complete ownership classification at one point, subject to its explicit hit cap. |
| `coverage_grid(...)` / `exact_coverage_grid(...)` | Sampled raster classification / exact point classification over a raster. |
| `check_transition(...)` | Classify one boundary transition. |
| `slice_error_scan(...)` | Create a resumable, bounded page scan; use it as a context manager and inspect its report. |
| `screen_slice_transitions(...)` | Advanced bounded transition screening with explicit resource statistics. |
| `verify_slice_transition_components(...)` | Verify selected transition components from screening output. |
| `verify_slice_arrangement(...)` | Verify the requested bounded slice arrangement. |
| `confirm_witness(...)` / `confirm_component(...)` | Strengthen one sampled witness or component without implying whole-domain coverage. |
| `explain_component(...)` / `component_reproducer(...)` | Produce an explanation or compact reproducer for a confirmed component. |
| `analyze_mcnp_lost_particles(...)` | Correlate parsed MCNP lost-particle records with local geometry evidence. |

Budget exhaustion, unsupported geometry, cancellation, or omitted components
must be treated as incomplete. Only result fields explicitly stating complete
scope support a clean whole-domain conclusion.

### model.analysis.validate_geometry

```python
model.analysis.validate_geometry(
    *,
    ray_count: int = 10000,
    seed: int = 0,
    universe_depth: int = -1,
    strict: bool = True,
    allow_exterior_void: bool = False,
    max_errors: int = 10000,
    max_crossings: int = 0,
    sample_offset: float = 0.0,
    t_max: float = 0.0,
    domain_bounds: tuple | None = None,
) -> ValidationResult
```

Cast `ray_count` deterministic rays (seeded by `seed`) and validate every
crossing. Results are reproducible for a fixed seed and ray count. Set
`allow_exterior_void=True` for models without a graveyard so rays leaving the
geometry are not reported as undefined space. Validation always uses
occurrence-aware hierarchy traversal.

`domain_bounds` is a closed world-space AABB
`(min_x, max_x, min_y, max_y, min_z, max_z)` inside which unowned space is
reported as an `interior_gap` error. Without it, a void between cells cannot be
distinguished from legitimate exterior space and goes unreported:

```python
# Two concentric cells with an unowned band between radius 2 and 4.
model.analysis.validate_geometry(ray_count=200, allow_exterior_void=True)
# -> <ValidationResult 0 errors (no errors)>
model.analysis.validate_geometry(ray_count=200, allow_exterior_void=True,
                                 domain_bounds=(-3, 3, -3, 3, -3, 3))
# -> <ValidationResult 400 errors (interior_gap=400)>
```

### model.analysis.validate_ray

```python
model.analysis.validate_ray(origin, direction, *, t_max=0.0, **options) -> ValidationResult
```

Validate geometry along a single ray. Accepts the same keyword options as
`validate_geometry` (except `ray_count`/`seed`).

### model.analysis.validate_slice

```python
model.analysis.validate_slice(
    *, axis=None, value=None, origin=None, normal=None, up=None,
    bounds=None, **options,
) -> ValidationResult
```

Validate by sampling the analytical boundary curves on a slice plane. Accepts
the same plane specification as `model.slice.curves` (`axis`+`value` or
`origin`+`normal`); `bounds` is required. Catches hidden nested overlaps that
random rays can miss.

### ValidationResult

A Matplotlib-free wrapper over the raw validator dict (`result.data`):

| Member | Description |
| --- | --- |
| `errors` | List of error dicts. |
| `summary` | `{error_type: count, "total": n}`. |
| `stats` | Run counters: `crossings_checked`, `adjacency_hits`, `exact_queries`, `ambiguous_crossings`, `truncated`. |
| `truncated` | `True` if collection stopped at `max_errors`. |
| `filter(type=...)` | Errors, optionally restricted to one type. |
| `by_type()` | `{type: [errors]}`. |
| `len(result)`, `bool(result)`, iteration | Number of errors / has-errors / iterate errors. |

Each error dict contains: `type`, `type_id`, `source`, `source_id`,
`previous_cell_id`, `found_cell_id`, `expected_neighbor_cell_id`,
`secondary_cell_id`, `found_cell_count`, `surface_id`, `primitive_id`,
`universe_id`, `universe_depth`, `crossing_point`, `sample_point`, `direction`,
`t`, `offset`, `curve_index`, `component_index`, `uv`, `flags`, `flag_names`.

`source` is one of `ray`, `slice_curve`, `initial_point`, or `unknown`. For
slice events, `t` is the curve parameter, `curve_index`/`component_index`
identify the boundary curve, and `uv` is the slice-plane coordinate; for ray
events `curve_index` is `None` and `t` is the ray distance. `primitive_id` is
`None` when not applicable.

Error `type` values are: `undefined_after_crossing`, `overlap_after_crossing`,
`non_adjacent_transition`, `missing_neighbor`, `ambiguous_boundary`,
`interior_gap`.

### model.analysis.ray_coverage

```python
model.analysis.ray_coverage(
    origins, directions, t_max, *,
    domain: tuple | None = None,
    report_exterior: bool = False,
    direction_tags=None,
    transverse_coordinates=None,
    max_rows=0, max_intervals=0, max_owners=0, max_output_bytes=0,
    max_refinement_depth=0, refine_signals=0,
    endpoint_displacement=0.0, crossing_density=0,
    min_transverse_spacing=0.0,
) -> RayCoverageResult
```

Classify complete ownership along a batch of rays. `origins` and `directions`
are array-like of shape `(n_rays, 3)`; directions are normalized as in
`model.trace_many`.

This answers the question tracing cannot. `model.trace` resolves every interval
to the one owner it selects, so it cannot show that two cells both claimed the
space, or that none did. `ray_coverage` reports *every* concrete owner
occurrence claiming each elementary interval, which is what makes gaps and
overlaps visible.

`domain` is `(t_min, t_max)` along each ray, marking where ownership is
required. Without it every unowned interval is a `gap`. `report_exterior`
emits `allowed_exterior` intervals rather than omitting them, and requires
`domain`.

`max_refinement_depth` enables deterministic midpoint refinement, which
publishes extra rows between the requested ones — check
`result.converged` before reporting a refined sample as complete.

```python
result = model.analysis.ray_coverage(
    [[-10, 0, 0]], [[1, 0, 0]], 20.0, domain=(4.0, 16.0))

for finding in result.findings():
    print(finding["kind"], finding["t_enter"], finding["t_exit"],
          [owner["cell_id"] for owner in finding["owners"]])
# gap 6.0 8.0 []
# gap 12.0 14.0 []
```

### RayCoverageResult

A wrapper over the raw input-order CSR dict (`result.data`): `row_offsets`
indexes rows into intervals, `owner_offsets` indexes intervals into owner
records. Raw arrays are also reachable as attributes (`result.t_enter`, ...).

| Member | Description |
| --- | --- |
| `row_count`, `interval_count`, `owner_count` | CSR dimensions. |
| `kind_names()` | Classification name per interval. |
| `row_slice(row)`, `owner_slice(interval)` | CSR spans. |
| `owners(interval)` | Owner dicts claiming one interval. |
| `findings(include_unresolved=True)` | Intervals that are not cleanly owned. |
| `summary()` | `{kind_name: count}`. |
| `converged` | `False` if refinement hit a depth/row/spacing limit. |
| `bool(result)` | Whether any confirmed finding exists. |

Interval `kind` values are `unique`, `gap`, `allowed_exterior`, `overlap`,
`undefined_fill`, `unresolved`, and `truncated`. `unresolved` and `truncated`
are not findings: coverage could not be established there, so they neither
confirm an error nor permit a clean verdict. For a `truncated` interval the
published owners are a retained prefix — use `owner_count_lower_bounds` for the
minimum known number of claimants.

Owner records carry `cell_id`, `material_id`, `universe_id`, `fill_universe`,
`depth`, `occurrence_key`, `parent_occurrence_key`, and `resolution_flags`.
Occurrence keys, not cell IDs, are owner identity: a cell placed twice by a
lattice appears as two owners sharing one cell ID.

### Plotting geometry errors

```python
ax = model.plot(axis="z", value=0.0, bounds=(-10, 10, -10, 10))
result = model.analysis.validate_geometry(ray_count=5000)
ath.plot_validation_overlay(ax, result, axis="z", value=0.0, legend=True)
```

For the standard geometry-error view, use:

```python
ax = model.plot(
    axis="z", value=0.0,
    bounds=(-10, 10, -10, 10),
    errors=True,
)
```

This runs the verified native check over the plot bounds and draws confirmed
gap and overlap boundaries as red dotted lines. The plot bounds define the
area that must be covered, so uncovered space inside them is a gap. Void cells
count as covered. Point witnesses and region shading are hidden because they
are evidence samples, not the extent of an error.

Use `model.analysis.slice_error_scan(...)` when you need page receipts,
parallel limits, retained witnesses, or exported evidence. The resulting
report can be drawn explicitly with `plot_slice_error_report`; its
`show_regions`, `show_unresolved`, and `show_witnesses` options enable those
detailed layers.

For a previously computed validator result,
`plot_validation_overlay` projects each error point onto the slice plane and
draws per-type markers.

### Validator-sourced error lines

The slice error-line overlay can be produced from the validator instead of the
C grid checker, making the validator the single source of truth:

```python
# Reconstruct error-line segments from validator slice events:
result = model.analysis.validate_slice(axis="z", value=0.0,
                                       bounds=(-10, 10, -10, 10))
lines = ath.validation_error_lines(result, axis="z", value=0.0)

# Draw the geometry and diagnostic result as two explicit steps:
ax = model.plot(axis="z", value=0.0, bounds=(-10, 10, -10, 10))
ath.plot_validation_error_lines(ax, result, axis="z", value=0.0)
```

`validation_error_lines` reconstructs lines from structured validator events:
events are grouped by boundary curve (`curve_index`), ordered along the curve
by its parameter `t`, and split into segments on parameter gaps. All undefined
space is reported, including
the outer boundary of a graveyard-less model. To suppress exterior exits for
such a model, call `validate_slice(..., allow_exterior_void=True)` yourself and
draw with `plot_validation_error_lines(ax, result, axis=..., value=...)`, the
lower-level helper that renders reconstructed lines on existing axes.

---

## Ray Tracing

### model.trace

```python
model.trace(
    origin: Tuple[float, float, float] = None,
    direction: Tuple[float, float, float] = None,
    start: Tuple[float, float, float] = None,
    end: Tuple[float, float, float] = None,
    max_distance: float = 0,       # 0 = infinite
    include_paths: bool = False,
) -> TraceResult
```

Trace a ray through the geometry. Call in one of two ways:

- **Direction mode**: `trace(origin=(0,0,0), direction=(1,0,0))`
- **Point-to-point mode**: `trace(start=(0,0,0), end=(100,0,0))`

The direction is normalized internally. In point-to-point mode,
`max_distance` is set automatically. The two input forms are mutually
exclusive, and zero directions or zero-length segments are rejected.

---

## Cell Filtering

C-backed for performance. Return lists of cell **indices** (not IDs).

```python
model.get_cells_by_material(material_id: int) -> List[int]
model.get_cells_by_universe(universe_id: int) -> List[int]
model.get_cells_filling_universe(universe_id: int) -> List[int]
model.get_cells_in_bbox(bounds: Tuple[float, float, float, float, float, float]) -> List[int]
```

For most use cases, prefer `model.cells.filter(material=...)` etc., which return chainable `CellCollection` objects with `Cell` iteration.

---

## Extraction

### model.extract_universe

```python
model.extract_universe(universe_id: int) -> Model
```

Extract a universe and its fill/lattice descendants into a new `Model`. The
requested universe becomes the extracted model's root universe, so all normal
queries and plots use that universe's local coordinate system.

### model.extract_region

```python
model.extract_region(bounds: Tuple[float, ...]) -> Model
```

Extract cells whose bounding boxes intersect the given `(xmin, xmax, ymin, ymax, zmin, zmax)` region into a new `Model`.

---

## Slice API

All slice functions take a `bounds` tuple of `(min1, max1, min2, max2)` defining the viewport in the slice plane.

### Analytical Curves

```python
model.slice.curves(axis="z", value=z, bounds=bounds) -> dict
model.slice.curves(axis="y", value=y, bounds=bounds) -> dict
model.slice.curves(axis="x", value=x, bounds=bounds) -> dict
model.slice.curves(origin=origin, normal=normal, up=up, bounds=bounds) -> dict
```

Return a dict with `'curves'` (list of curve dicts, each with `'type'`, `'surface_id'`, and geometry-specific fields) and bounds info.

### Grid Queries

```python
model.slice.grid(axis="z", value=z, bounds=bounds, resolution=(1000,1000),
                 universe_depth=-1) -> dict
model.slice.grid(axis="y", value=y, bounds=bounds, ...) -> dict
model.slice.grid(axis="x", value=x, bounds=bounds, ...) -> dict
model.slice.grid(origin=origin, normal=normal, up=up, bounds=bounds, ...) -> dict
```

Sample rendering fields on a 2D pixel grid. This method never runs geometry
diagnostics. Returns a dict with:

| Key | Type | Description |
|-----|------|-------------|
| `cell_ids` | `numpy.ndarray` (`intc`) | Cell ID at each pixel (-1 = void) |
| `material_ids` | `numpy.ndarray` (`intc`) | Material ID at each pixel (0 = void) |
| `nx`, `ny` (or `nu`, `nv`) | `int` | Grid dimensions |
| `x_min`, `x_max`, ... | `float` | Viewport bounds |

**`universe_depth`**: `-1` = innermost cell, `0` = root only, `N` = cells at depth N.

The arrays are flat, row-major buffers of length `nx * ny` (or `nu * nv`).

### Coverage Grid Diagnostics

```python
seed = model.analysis.coverage_grid(
    axis="z", value=z, bounds=bounds, resolution=(1000, 1000))
refined = model.slice.refine_tile_coverage(seed)
report = model.slice.diagnostic_components(refined)
```

`analysis.coverage_grid()` returns fast provisional `errors`, `coverage`, and
`secondary_cell_ids` arrays for the bounded refinement pipeline. It is not a
clean-geometry verdict by itself. `analysis.exact_coverage_grid()` exposes the
explicit whole-raster exact diagnostic for small offline grids; prefer bounded
refinement for large or interactive views.

### Label Positioning

```python
model.slice.labels(
    grid_result: dict,
    min_pixels: int = 100,
    label_by: str = "cell",
) -> List[dict]
```

Find optimal label positions for regions in a grid. Use `label_by="cell"` or `label_by="material"`. Returns list of `{'id', 'px', 'py', 'pixel_count'}`. The `min_pixels` parameter filters out tiny regions.

```python
model.slice.surface_labels(
    grid_result: dict,
    margin: int = 20,
    boundary_by: str | None = "cell",
    method: str = "curves",
) -> List[dict]
```

Find label positions for surfaces on a slice plane. By default, candidates are
filtered against visible cell boundaries, suppressing CSG-hidden surfaces. Use
`boundary_by="material"` to match material contours or `None` for unfiltered
analytical curves. Returns a list of `{'id', 'px', 'py'}`.

`method` selects how a position is found:

| `method` | How it works | Cost | Trade-offs |
|---|---|---|---|
| `"curves"` (default) | Intersects each surface with the slice plane analytically, then searches along the curve for a point that coincides with a rendered boundary. | Proportional to the number of curves in the viewport. | Needs an analytical curve for the surface; a surface split into several arcs is labelled once. |
| `"sparse"` | Samples a bounded number of rendered transition edges and attributes each with an exact bidirectional short-edge trace. | Bounded by 128 provenance queries in the Python API. | Every emitted label is certified, but extremely dense views may omit lower-support contours. Requires `boundary_by`. |
| `"boundary"` | Traces every transition in the rendered grid back to the surface that produced it, then labels each connected arc at the point nearest its centroid. | Roughly a third of the slice render itself. | Labels only genuine boundaries and works for any surface, but transitions into undefined space are coverage gaps, not boundaries, and stay unlabelled. Requires `boundary_by`. |

Systems with more than 50,000 surface cards automatically use the bounded
`"sparse"` backend whenever a rendered boundary field is available, including
when the viewer control still says `"curves"` or `"boundary"`. This prevents a
large-model label toggle from materializing tens of thousands of curves or a
full viewport boundary map. Results are cached on the supplied grid, so repeat
presentation toggles do not repeat provenance queries.

The interactive viewer uses `"sparse"` as its default surface-label placement.
Its Labels panel exposes one immediate **Surface labels** toggle; the
analytical and fully traced methods remain available under **Advanced surface
placement**. The lower-level `model.slice.surface_labels()` API keeps
`"curves"` as its compatibility default.

`method="boundary"` adds `'edge_count'` to each label: the number of grid edges
in the labelled arc. `method="sparse"` reports its sampled support estimate in
the same field.

## Plotting

Plotting uses `matplotlib` and `numpy`, which are installed as regular package dependencies. Import check: `ath.HAS_PLOTTING`.

### model.plot

```python
model.plot(
    axis: str = None, value: float = None, # Axis-aligned slice
    origin=None, normal=None, up=None, # Arbitrary plane
    bounds=None,                       # (min1, max1, min2, max2)
    show_colors: bool = True,
    color_by: str = "cell",           # cell, material, density, universe, fill,
                                      # importance:neutron/photon/electron
    show_colorbar: bool = False,
    colorbar_orientation: str = "horizontal",
    show_legend: bool = False,
    show_contours: bool = True,
    contour_color: str = 'black',
    contour_width: float = 0.5,
    contour_style: str = 'solid',     # solid, dashed, dashdot, dotted, or tuple
    universe_depth: int = -1,
    title: str = None,                 # None uses automatic slice title
    save: str = None,                  # Save to file at the grid resolution
    ax=None,                           # Existing matplotlib Axes
    overlay=None,                      # 2D array for tally overlay
    overlay_extent=None,
    overlay_cmap: str = 'jet',
    overlay_norm: str = None,          # 'log' for logarithmic
    overlay_alpha: float = 1.0,
    overlay_vmin=None, overlay_vmax=None,
    overlay_label: str = None,
    contour_by: str = 'cell',          # 'cell' (default) or 'material'
) -> Axes
```

Plot a geometry slice. If no plane is specified, defaults to
`axis="z", value=0`. Returns the matplotlib `Axes`. This API does not run
geometry diagnostics; use `model.analysis.coverage_grid`,
`model.analysis.exact_coverage_grid`, or `model.analysis.validate_slice`
explicitly and draw the result with the corresponding plotting helper.
Use `title="..."` to override the automatic slice title, or `title=""` to suppress it.
For raster exports, `save` preserves the requested `resolution` in the plotted
slice rather than limiting it to the on-screen Matplotlib DPI.

Use `color_by` to choose the filled-region values: `"cell"` (default),
`"material"`, `"density"`, `"universe"`, `"fill"`,
`"importance:neutron"`, `"importance:photon"`, or
`"importance:electron"`. Categorical fields (`"cell"`, `"material"`,
`"universe"`, `"fill"`) are remapped to dense palette indices so sparse IDs
do not collapse onto the same matplotlib color. Use `show_legend=True` for
categorical fields. Use `show_colorbar=True` for continuous fields (`"density"`
and the particle-specific importance fields) and overlays; colorbars are
horizontal by default.

These values come from the sampled cell selected by `universe_depth`: `-1` means the innermost/deepest cell, `0` means the root cell, and positive depths select that hierarchy level.

Contours follow cell boundaries by default. Use `contour_by='material'` to
draw only material boundaries.

Also available as a module-level function:

```python
from aleathor.plotting import plot
ax = plot(model, axis="z", value=0, bounds=(-10, 10, -10, 10))
```

### model.plot_views

```python
model.plot_views(
    bounds=None,    # (xmin, xmax, ymin, ymax, zmin, zmax) — 6-element
    save: str = None,
    **kwargs,       # Passed to plot()
) -> Figure
```

Plot three orthogonal views (XY at z=0, XZ at y=0, YZ at x=0). Returns the matplotlib `Figure`.

### Low-level plotting functions

```python
from aleathor.plotting import (
    plot_slice_curves,     # Vector plot of analytical curves
    plot_slice_filled,     # Grid-based filled plot with contours
    plot_curve,            # Plot a single curve
    plot_ray_path,         # 1D bar chart of ray trace segments
    plot_ray_slice_segments, # 2D ray slice drawn as segment rectangles
    filter_boundary_curves,            # Filter to true cell boundaries
    filter_boundary_curves_arbitrary,  # Same for arbitrary planes
    count_surfaces,        # Count unique surfaces in curves result
    count_cells,           # Count unique cells in grid result
    count_materials,       # Count unique materials in grid result
    get_slice_stats,       # All three counts at once
)
```

### plot_slice_curves

```python
plot_slice_curves(
    curves_result: dict,
    ax=None,
    color: str = 'black',
    linewidth: float = 0.5,
    title: str = None,
    xlabel: str = None, ylabel: str = None,
    xlim=None, ylim=None,
) -> Axes
```

Plot analytical surface boundaries as vector graphics.

### plot_slice_filled

```python
plot_slice_filled(
    grid_result: dict,
    ax=None,
    cmap: str = 'tab20',
    color_by: str = "cell",
    show_colorbar: bool = False,
    colorbar_orientation: str = "horizontal",
    show_legend: bool = False,
    show_colors: bool = True,
    show_contours: bool = True,
    contour_color: str = 'black',
    contour_width: float = 0.5,
    contour_style: str = 'solid',
    show_errors: bool = True,
    overlap_color: str = 'red',
    undefined_color: str = 'orange',
    error_contour_style: str = 'dashed',
    title: str = None,
    overlay=None,                    # 2D array for tally data
    overlay_cmap: str = 'jet',
    overlay_norm: str = None,
    overlay_alpha: float = 1.0,
    overlay_vmin=None, overlay_vmax=None,
    overlay_label: str = None,
    contour_by: str = 'cell',
    color_mapper: ColorMapper = None,
) -> Axes
```

Grid-based filled plot with contour lines. The recommended way to visualize geometry slices. Low-level grids natively support `color_by="cell"` and `color_by="material"`; derived fields such as density and universe are added automatically by `model.plot()`. `model.plot()` retains categorical cell/material/universe/fill colors for the lifetime of a model, including across slice positions and `plot_views()` calls. Use `show_legend=True` for categorical colors and `show_colorbar=True` for continuous colors.

`plot_slice_filled()` retains its low-level sampled-grid error controls. The
high-level `model.plot(errors=True)` uses the verified native boundary check
instead.

Every model owns one `aleathor.colors.ColorMapper`, shared by `model.plot()`, ray plots, the
2D viewer, and native 3D rendering. Pass that mapper explicitly only when
using the low-level `plot_slice_filled()` function without a model.

### plot_ray_path

```python
plot_ray_path(
    trace,  # TraceResult or list of segment dicts
    ax=None,
    color_by: str = "material",
    label_by: str = "cell",
    show_labels: bool = True,
    show_surfaces: bool = True,
    show_legend: bool = True,
    t_max: float = None,
    figsize: tuple = None,            # (width, height) in inches; only used if ax is None
    universe_depth: int = -1,         # -1 = deepest cell (default); 0 = root; >0 clamped to lineage
    title: str = "Ray path through geometry",
) -> Axes
```

Plot ray path as a 1D bar chart showing material transitions.
Accepts a `TraceResult` from `model.trace()`, or a list of raw segment dicts
(with keys `t_enter`, `t_exit`, `cell_id`, `material_id`).
Use `color_by="material"`, `color_by="cell"`, or `color_by="density"` for bar colors.
Use `label_by="cell"` or `label_by="material"` for bar text labels.
Use `show_labels=False` to hide text inside the bars.
Use `show_surfaces=True` to draw compact boundary markers for `enter_surface_id`
and `exit_surface_id`; physical surfaces are labeled as `S<id>`, and synthetic
lattice boundaries are labeled as `synthetic`.
Use `title=None` to suppress the title.

Also available as `trace.plot()`.

### plot_ray_slice_segments

```python
plot_ray_slice_segments(
    model,
    axis: str = "z",
    value: float = 0,
    bounds=(-10, 10, -10, 10),
    n_rays: int = 200,
    color_by: str = "cell",
    show_contours: bool = True,
    contour_color: str = "black",
    contour_width: float = 0.2,
    contour_by: str = "cell",
    error_mode: str = "none",
    overlap_color: str = "red",
    error_contour_style: str = "dashed",
    universe_depth: int = -1,
    coverage_domain: tuple | None = None,
    show_legend: bool = False,
    ax=None,
) -> Axes
```

Plot a ray-traced 2D slice without allocating a dense image grid. One ray is
traced per displayed row, and each finite non-void ray interval is drawn as a
Matplotlib rectangle. This keeps the ray direction continuous until rendering
and only requires choosing `n_rays`, instead of `(pixels_along_ray, n_rays)`.
Contours are drawn as owner-change lines derived from the traced intervals;
they are not the edges of every rendered segment rectangle. Use
`contour_by="cell"` for cell boundaries or `contour_by="material"` for
material boundaries.

Both ray-slice plotting functions accept `error_mode` values `"bidirectional"`,
`"coverage"`, and `"both"`. `overlap_color` and `error_contour_style` control
the diagnostic overlay in every case.

`"bidirectional"` compares the native forward and reverse traces and outlines
intervals whose resolved owners differ. This is a ray-consistency diagnostic,
not a geometry-error classification: both directions can agree on the same
incomplete ownership interpretation.

`"coverage"` runs the complete-coverage sweep, which is the check that reports
gaps and overlaps. It needs to know where ownership is required;
`coverage_domain=(u_min, u_max)` states that, and defaults to the plotted U
bounds. `"both"` runs the two checks together.

Use `plot_ray_slice()` when you explicitly want an image-like raster array.
Use `plot_ray_slice_segments()` when memory use matters or when the traced
intervals are the natural object to inspect.

---

## Export

### model.export_mcnp

```python
model.export_mcnp(
    filename: str,
    *,
    deduplicate: bool = True,
    universe_depth: int = -1,
    fill_depth: int = 0,
) -> None
```

### model.export_openmc

```python
model.export_openmc(filename: str) -> None
```

### model.export_serpent

```python
model.export_serpent(filename: str) -> None
```

### model.export_alea

```python
model.export_alea(filename: str) -> None
```

Export native ALEA XML. `model.to_alea_string()` returns the same format in
memory.

### model.save

```python
model.save(filename: str, format: str = None) -> None
```

Auto-detects format from extension. `.alea.xml` = ALEA, `.xml` = OpenMC,
`.serp`/`.sss`/`.serpent` = Serpent, everything else = MCNP. Override with
`format='mcnp'`, `format='openmc'`, `format='serpent'`, or `format='alea'`.

### model.to_mcnp_string

```python
model.to_mcnp_string(
    *,
    deduplicate: bool = True,
    universe_depth: int = -1,
    fill_depth: int = 0,
) -> str
```

Generate MCNP input directly in memory. The MCNP options have the same meaning
as on `export_mcnp()`.

### model.to_openmc_string / model.to_serpent_string / model.to_alea_string

```python
model.to_openmc_string() -> str
model.to_serpent_string() -> str
model.to_alea_string() -> str
```

Generate OpenMC XML, Serpent input, or native ALEA XML directly in memory.

Surface boundaries accept `"transmissive"`, `"reflective"`, and `"vacuum"`.
MCNP and OpenMC exports preserve the supported native boundary metadata.
Serpent's current exporter has no faithful per-surface mapping, so exporting a
model containing a non-transmissive boundary raises `ValueError` instead of
silently discarding it. Imported `white` or `periodic` boundaries remain
visible on reconstructed surface views and round-trip through their native
source formats, but cannot be assigned by the stabilized Python constructor.

### File-level I/O functions

```python
ath.write_mcnp(
    model,
    filename,
    *,
    deduplicate=True,
    universe_depth=-1,
    fill_depth=0,
) -> None
ath.write_openmc(model, filename) -> None
ath.write_alea(model, filename) -> None
ath.write_serpent(model, filename) -> None
```

---

## Mesh API

The mesh API supports uniform and nonuniform structured rectilinear grids plus
nonconforming adaptive octree grids. Composition values are deterministic point
sampling estimates, not exact material volumes. Flat structured arrays use X as
the fastest-varying index.

Sampling modes are `"center"`, `"corners"`, `"subcell"`, `"stratified"`,
`"adaptive"`, and `"ray"`. The adaptive estimator increases samples within each structured
voxel until `target_error` or a configured limit is reached.

### model.mesh.sample

```python
mesh = model.mesh.sample(
    nx=10, ny=10, nz=10,
    bounds = None,                       # None infers the root-world AABB
    x_nodes = None, y_nodes = None, z_nodes = None,
    sampling_mode="subcell",
    subsamples_per_axis=2,
    mixed_threshold=0.0,
    target_error=0.05,
    max_refine_depth=3,
    max_samples_per_voxel=32768,
    max_total_samples=0,                 # zero means unlimited
    sampling_seed=0x6A09E667F3BCC909,
    workers=0,                           # runtime default; one forces serial
    ray_grid=(4, 4),                     # regular sub-face grid for "ray"
    ray_directions=("x", "y", "z"),
    ray_sampling="grid",                 # "grid", "sobol", or "custom"
    ray_samples=16,                      # origins/tile for Sobol
    ray_points=None,                     # normalized pairs for custom mode
    fields = None,                       # None retains every result field
)
```

`material_ids` is the dominant sampled material. `cell_ids` is the dominant cell
within that material. Ties choose the lowest material/cell ID and are recorded in
`tie_flags`.

Available `fields` names are `material_ids`, `cell_ids`, `mixed_flags`,
`dominant_fractions`, `sampled_fractions`, `sample_counts`, `tie_flags`,
`estimated_errors`, `refinement_flags`, and `cell_fractions`. Sampled material
fractions use a packed
representation: voxel `i` owns the slice
`fraction_offsets[i]:fraction_offsets[i + 1]` of `fraction_material_ids` and
`fraction_values`.

Concrete-cell fractions use the analogous `cell_fraction_offsets`,
`cell_fraction_cell_ids`, `cell_fraction_material_ids`, and
`cell_fraction_values` arrays. Cells sharing one material remain distinct.

`sampling_mode="ray"` traces axis-aligned rays through complete mesh columns.
`ray_sampling="grid"` places the `ray_grid=(u, v)` regular tensor grid at
sub-face centers. `ray_sampling="sobol"` uses `ray_samples` points from a
seeded two-dimensional Sobol sequence. `ray_sampling="custom"` uses
`ray_points`, a nonempty sequence of normalized `(u, v)` pairs strictly inside
the unit face; the same pattern is scaled into every transverse voxel-face
tile. `ray_directions` selects any nonempty subset of `("x", "y", "z")`.
Segment track lengths are split at mesh planes and normalized into voxel
material and cell fractions. Threaded builds process independent columns in
parallel; results are deterministic across worker counts. Streaming visitors
are not yet supported for ray sampling.

Pass one or more node arrays for a nonuniform grid. The corresponding dimension
is inferred from the array length.

### model.mesh.export

```python
model.mesh.export(
    "geometry.vtk",
    nx=10, ny=10, nz=10,
    bounds = None,
    format="vtk",                        # "gmsh" or "vtk"
    sampling_mode="adaptive",
    export_fields=("mixed_flags", "dominant_fractions", "sample_counts"),
)
```

The structured exporter accepts the same grid and estimator options as `sample`.
Available `export_fields` are `mixed_flags`, `dominant_fractions`, `tie_flags`,
`sample_counts`, `material_fractions`, `estimated_errors`, and
`refinement_flags`. Dense material fractions are protected by
`max_fraction_materials` (default 64).

### Adaptive octree grids

```python
grid = model.mesh.sample_adaptive(
    nx=1, ny=1, nz=1,
    bounds=(-10, 10, -10, 10, -10, 10),
    max_grid_depth=4,
    max_cells=1_000_000,
    refine_mixed=True,
    refine_high_error=True,
)

model.mesh.export_adaptive(
    "adaptive.msh",
    bounds=(-10, 10, -10, 10, -10, 10),
    format="gmsh",
)
```

Adaptive results contain aligned NumPy arrays for all internal and leaf cells:
`ids`, `parent_ids`, `child_ids`, `levels`, `is_leaf`, `flags`, `bounds`,
`material_ids`, `cell_ids`, `mixed_flags`, `tie_flags`, `refinement_flags`,
`dominant_fractions`, `estimated_errors`, and `sample_counts`. They also expose
the same packed `fraction_*` and `cell_fraction_*` composition arrays as the
structured result; their offsets align with adaptive cell-array indices and
include internal nodes as well as leaves. IDs are one-based; zero parent/child
IDs are sentinels. `export_adaptive` writes leaf cells as an unstructured Gmsh
2.2 or VTK legacy hexahedral grid.

---

## Geometry Transforms

### Universe-fill transforms

```python
transform = model.add_transform(
    (10.0, 0.0, 0.0),       # MCNP translation/rotation value sequence
    transform_id=None,       # Auto-assign and deduplicate by default
    degrees=False,
)
cell.fill_with(universe, transform=transform)
```

`add_transform()` returns a model-bound `Transform` handle. An explicit
positive `transform_id` creates or replaces that numbered MCNP transform;
omitting it lets the backend assign an ID and reuse an identical transform.
`fill_with()` continues to accept a numeric transform ID for compatibility,
with `0` meaning the identity transform. A handle from another model is
rejected. `cell.fill_transform` returns the active handle, or `None` when the
fill uses the identity transform.

### Renumbering

```python
model.ids.renumber_cells(start_id: int = 1) -> int
model.ids.renumber_surfaces(start_id: int = 1) -> int
```

Reassign IDs starting from `start_id`, preserving order. Returns the count.

### Offsetting

```python
model.ids.offset_cells(offset: int) -> None
model.ids.offset_surfaces(offset: int) -> None
model.ids.offset_materials(offset: int) -> None
```

Add a fixed offset to all IDs. Useful when merging models.

### Splitting and expanding

```python
model.repair.split_union_cells() -> int
```

Split cells with top-level unions into multiple simpler cells. Returns number of new cells created.

```python
model.repair.expand_macrobodies() -> int
```

Expand all macrobodies to primitive surfaces. Returns number expanded.

### Bounding boxes

```python
model.repair.tighten_bboxes(tolerance: float = 1.0) -> int
```

Tighten all cell bounding boxes via interval arithmetic. Returns number tightened.

```python
model.repair.tighten_cell_bbox(cell_id: int, tolerance: float = 1.0)
    -> Tuple[float, float, float, float, float, float]
```

Tighten a single cell's bounding box. Returns `(xmin, xmax, ymin, ymax, zmin, zmax)`. Raises `KeyError` if cell not found.

```python
model.repair.tighten_bbox_numerical(cell_id: int) -> None
```

Tighten a cell's bounding box using numerical sampling. This is a fallback for cells where interval arithmetic gives loose bounds (e.g., cells with complex boolean expressions). Raises `KeyError` if cell not found, `RuntimeError` on failure.

### Fill mutation

Use the cell view API for fills:

```python
cell = model.cells[10]
cell.fill = 5
cell.fill = None
cell.fill_with(universe, transform=3)
```

---

## Volume Estimation

### model.analysis.bounding_sphere

```python
model.analysis.bounding_sphere(tolerance: float = 1.0)
    -> Tuple[float, float, float, float]
```

Compute a tight bounding sphere. Returns `(cx, cy, cz, radius)`.

### model.analysis.estimate_volumes

```python
model.analysis.estimate_volumes(
    n_rays: int = 100000, *, center=None, radius: float = 0.0, **options
) -> dict
```

Estimate physical volumes using Cauchy-Crofton random ray tracing. A finite,
positive `radius` is required; `center=(x, y, z)` defaults to the origin.
The caller must choose a sphere enclosing every finite physical placement,
including children clipped by their parent fills. Enclosure is not automatically
certified. Query acceleration is prepared automatically. Returns
`{'volumes': list, 'rel_errors': list, 'paths': list}`. Each path describes one
concrete placement and includes its `path_id`, `cell_id`, material, universe,
fill ancestry, transform, and lattice coordinates. This identity remains
unambiguous when a cell definition is reused in fills or lattices.

### model.analysis.volume_path_at_point

```python
model.analysis.volume_path_at_point(x: float, y: float, z: float) -> dict | None
```

Resolve a world-space point to its concrete volume path (the same identity used
by `estimate_volumes`), or `None` if no cell contains the point.

---

## Void Generation

### model.void.generate

```python
model.void.generate(
    bounds: Tuple[float, float, float, float, float, float] = None,
    max_depth: int = 8,
    min_size: float = 0.1,
    probes_per_axis: int = 3,
    region: Region = None,
    workers: int = 0,
    max_parallel_scratch_bytes: int = 64 * 1024 * 1024,
) -> VoidResult
```

Find empty space in the geometry using octree decomposition. Identifies axis-aligned bounding boxes covering regions not occupied by any cell. If `bounds` and `region` are both None, uses the system's automatic bounding box.

Use `bounds` for an axis-aligned bbox. Use `region` to supply an existing finite CSG region, such as `-outer_box` or `-outer_sphere`; this lets void merging reuse that region instead of generating a new box clip.

Octree classification uses bounded tinypar workers. `workers=0` requests the
backend maximum and `workers=1`
forces serial classification. A zero `max_parallel_scratch_bytes` also forces
the serial path. Candidate ordering and CSG construction remain serial, so
parallel scheduling does not change generated boxes, surfaces, or later cell
IDs. Do not mutate the same model from another thread while generation runs.

### VoidResult

| Property / Method | Returns | Description |
|---|---|---|
| `len(voids)` | `int` | Number of void boxes |
| `voids.box_count` | `int` | Number of void boxes |
| `voids.execution_stats` | `dict` | Requested/actual workers, frontier tasks, batches, and bounded scratch |
| `voids[i]` | `tuple` | Get box by index `(xmin, xmax, ymin, ymax, zmin, zmax)` |
| `voids.get_box(i)` | `tuple` | Get box by index |
| `voids.get_boxes()` | `list[tuple]` | All boxes |
| `voids.merge()` | `int` | Merge adjacent boxes, returns new count |
| `voids.to_node()` | `int` | Convert to CSG node (union of boxes) |
| `voids.total_volume()` | `float` | Sum of all box volumes |
| `for box in voids` | `tuple` | Iterate over boxes |

Commit generated voids through the model:

```python
added = model.void.add(voids)
model.void.add_graveyard(voids)
```

---

## Spatial Indexing

Query methods (`cell_at`, `trace`, `slice.grid`, `get_cells_in_bbox`, `estimate_*`, `plot`) build their acceleration caches lazily on first use. There is no public preparation entry point — you do not need to call anything before issuing queries.

### model.backend.build_spatial_index

```python
model.backend.build_spatial_index() -> Model
```

Build the hierarchical spatial index and query caches. Returns `self` for chaining. Rarely needed in user code; query methods handle this automatically.

### model.backend.query_acceleration_stats

```python
model.backend.query_acceleration_stats() -> dict
```

Inspect the built query-acceleration structure. Returns the hierarchical placement/BLAS/transform/memory counts. Builds query acceleration if needed.

### model.repair.flatten_universe

```python
model.repair.flatten_universe(universe_id: int) -> None
```

Expand all fills in a universe. After flattening, all cells are in the specified universe with no fills.

### model.repair.simplify

```python
model.repair.simplify() -> dict
model.repair.simplify(
    method="octree_proof",
    *,
    cells=None,
    universe=None,
    bounds=None,
    apply=False,
    max_depth=12,
    max_nodes=250_000,
    max_patterns=64,
    max_candidates=256,
    workers=0,
    max_parallel_scratch_bytes=64 * 1024 * 1024,
) -> ModelSimplificationResult
```

With no arguments, run the fast symbolic simplifier on all cells. It applies complement
elimination, double-negation removal, idempotent/absorption reductions, subtree
deduplication, and more. This mutating mode returns a dict with statistics:

| Key | Type | Meaning |
|-----|------|---------|
| `nodes_before` | `int` | Total CSG nodes before simplification |
| `nodes_after` | `int` | Total CSG nodes after simplification |
| `complements_eliminated` | `int` | Complement nodes removed |
| `double_negations` | `int` | Double negations eliminated |
| `idempotent_reductions` | `int` | Idempotent reductions (A & A = A) |
| `absorption_reductions` | `int` | Absorption reductions (A & universe = A) |
| `subtrees_deduplicated` | `int` | Duplicate subtrees merged |
| `cell_complements_expanded` | `int` | Cell complements expanded inline |
| `contradictions_found` | `int` | Contradictions reduced to empty |
| `tautologies_found` | `int` | Tautologies reduced to universe |
| `empty_cells_removed` | `int` | Empty cells removed |
| `union_branches_absorbed` | `int` | Union branches absorbed |
| `union_common_factors` | `int` | Common factors extracted from unions |
| `union_branches_subsumed` | `int` | Union branches subsumed |

With `method="octree_proof"`, run the exact proof-assisted simplifier over all
cell definitions, or select definitions by cell ID/`Cell` with `cells=` and by
their local universe with `universe=`. The default is a read-only dry run.
Independent cells are analyzed in parallel; `apply=True` materializes every
certified result before publishing any root, then invalidates geometry caches
once. Results retain selection order.

`bounds` is a mapping from cell ID (or `Cell`) to a six-value bounding box. Each
box is the caller's assertion of a complete proof domain for that cell, not a
clipping box. Cells omitted from the mapping use automatic support discovery.
The returned `ModelSimplificationResult` contains aggregate counts and an
ordered `cells` tuple of `CellSimplificationResult` proof receipts. Certified
empty cells are reported but are not deleted.

---

## Validation

### model.validate_structure

```python
model.validate_structure() -> List[str]
```

Check for undefined materials and native structural validation errors. Returns
a list of warning/error messages (empty = valid). Use
`model.analysis.validate_geometry()` or `validate_slice()` for spatial overlap
and gap diagnostics.

---

## Configuration

### model.backend.config

```python
# Read
cfg = model.backend.config    # Returns dict

# Write (only provided keys are changed)
model.backend.config = {'log_level': 3, 'abs_tol': 1e-8}
```

### model.backend.set_verbose

```python
model.backend.set_verbose(enabled: bool) -> None
```

Enable/disable verbose output from the C library.

---

## Utilities

```python
model.print_summary() -> None
str(model)        # "Model: 45 cells, 89 surfaces, 3 universes"
repr(model)       # "Model(title='...', cells=45, surfaces=89)"
```

---

## Cell

Mutable view of a cell in the C system. Returned by `model.get_cell()`, `model.cell_at()`, and iteration over `model.cells`.

### Properties

```python
cell.id: int              # Cell ID (MCNP cell number)
cell.material: int        # Material ID (0 for void)         [read-write]
cell.density: float       # Material density                 [read-write]
cell.density_unit: str    # "g/cm3" or "atoms/b-cm"          [read-write]
cell.universe: int        # Universe this cell belongs to
cell.fill: Optional[int]  # Fill universe (None if not filled) [read-write]
cell.name: Optional[str]  # Cell name                        [read-write]
cell.bounds: Tuple[float, float, float, float, float, float]  # Bounding box
cell.is_material_void: bool   # True if material == 0
cell.is_filled: bool      # True if fill is set
cell.importance: MutableMapping[str, float]  # neutron/photon/electron [read-write]
cell.depth: int           # Hierarchy depth (0 = root)
cell.region               # Region or _ImportedRegion
```

### Lattice properties

Only populated for cells that define a lattice (`lat_type != 0`). For non-lattice cells, these return `None` or `0`/`False`.

```python
cell.is_lattice: bool                     # True if this cell defines a lattice
cell.lattice_type: int                    # 0=none, 1=rectangular, 2=hexagonal
cell.lattice_pitch: Optional[Tuple[float, float, float]]    # Element pitch (x, y, z)
cell.lattice_fill: Optional[List[int]]    # Universe IDs filling lattice elements
cell.lattice_lower_left: Optional[Tuple[float, float, float]]  # Lower-left corner
cell.lattice_dims: Optional[Tuple[int, int, int, int, int, int]]  # (imin,imax,jmin,jmax,kmin,kmax)
cell.lattice_outer_universe: Optional[int]  # OpenMC universe outside finite bounds
```

#### Comment Properties

```python
cell.comments: Optional[str]        # "C" comment lines before the cell (from MCNP)
cell.inline_comment: Optional[str]  # Inline "$" comment (from MCNP)
```

### Methods

```python
cell.contains(x: float, y: float, z: float) -> bool        # Any world-space occurrence
cell.contains_local(x: float, y: float, z: float) -> bool  # Cell-local CSG definition
cell.fill_with(universe, transform: int = 0) -> None
cell.unfill() -> None
cell.expr(style: str = "mcnp") -> str  # Get CSG expression string ("mcnp" or "openmc")
cell.estimate_volume(
    method: str = "octree",
    *,
    split_strategy: str = "adaptive",
    max_evaluations: int = 16000000,
    max_memory_bytes: int = 67108864,
    bounds: tuple[float, float, float, float, float, float] | None = None,
    relative_tolerance: float = 1e-3,
    absolute_tolerance: float = 0.0,
    max_depth: int = 14,
    min_size: float = 0.0,
    samples_per_axis: int = 2,
    workers: int = 0,
    max_parallel_scratch_bytes: int = 67108864,
) -> CellVolumeEstimate

cell.simplify(
    method: str = "octree_proof",
    *,
    bounds: tuple[float, float, float, float, float, float] | None = None,
    apply: bool = False,
    max_depth: int = 12,
    max_nodes: int = 250000,
    max_patterns: int = 64,
    max_candidates: int = 256,
    workers: int = 0,
    max_parallel_scratch_bytes: int = 67108864,
) -> CellSimplificationResult
```

`contains()` resolves the complete hierarchy from the root universe and returns
true when any concrete occurrence of the cell contains the supplied world-space
point. It retains competing overlap branches and also recognizes containing
parent fill cells; it does not mean that the normal single-owner resolver chose
this cell. If hierarchy evidence reaches the internal safety cap before a
negative answer can be established, it raises `RuntimeError` rather than
returning a false negative.

`contains_local()` evaluates the cell's CSG expression in libalea through
`pyalea.System.point_inside()`, using coordinates in the cell's own universe.
The native CSG result is inside when it is less than or equal to zero, including
the boundary. It does not apply placement transforms,
resolve fills or lattices, or consider competing cells. Use it for the geometry
of a reusable cell definition and `contains()` for concrete world-space
placements.

`estimate_volume()` evaluates the cell definition in its own universe-local
coordinates. It is deterministic and read-only. For bounded cells it uses the
cell's finite CSG bounding box; otherwise it tries plane-constraint and adaptive
bound discovery. Pass `bounds=(xmin, xmax, ymin, ymax, zmin, zmax)` to override
discovery or deliberately compute a clipped volume for an unbounded cell.

The result includes the sampled `volume`, conservative `lower_bound` and
`upper_bound`, `unresolved_volume`, `converged`, `resource_limit_reached`, the
integration `bounds` and their source, and traversal/parallel statistics.
`complete_cell_domain` is false when explicit bounds do not enclose the entire
cell, or when adaptive search isolated an envelope without proving global
boundedness. This cell-local
quantity is distinct from `model.analysis.estimate_volumes()`, which estimates
each concrete placement in the global filled/lattice hierarchy.

Subdivision uses a deterministic queue of unresolved boxes and bounded batches.
`split_strategy="adaptive"` selects useful axes from locally unresolved CSG
boundaries and measured interval tightening. For an aligned cylinder bounded by
end planes, it can refine its cross-section without repeating work along its
length. `"octree"` splits all three axes, and `"longest_axis"` splits one longest
eligible edge. `method="octree"` remains the compatibility name for this interval
integration family; the returned `split_strategy` identifies the subdivision.
The default strategy is now adaptive and the default `max_depth` increased from
10 to 14. Existing explicit depth values retain their meaning as maximum
halvings per axis. `stats["deepest_level"]` records actual subdivision operations
along the deepest path; `stats["max_axis_depth"]` reports the deepest halvings
for X, Y, and Z separately.

`max_evaluations` limits integration interval evaluations, including speculative
axis probes. `max_memory_bytes` limits explicit integration queue and batch
allocations; its minimum is 1024 bytes. These limits exclude geometry storage,
bounds discovery, and the parallel backend's thread stacks. Point samples are
not charged as interval evaluations. The separate parallel scratch option
controls worker selection. `stats["peak_memory_bytes"]` is allocated integration
storage, not process resident memory. Exhaustion retains every pending box in
the returned bounds. `evaluation_limit_reached` and `memory_limit_reached`
identify the resource that stopped refinement. Statistics count unresolved
leaves stopped by depth, minimum size, or midpoint precision separately; several
conditions can apply.

For adaptive and longest-axis subdivision, `min_size` prevents splitting an
edge at or below that size while permitting other eligible axes to refine.
Conventional octree subdivision retains the existing shortest-edge stopping
rule. Split priorities and accumulation order do not depend on worker count.
Sampling is delayed until terminal leaves or until it can affect a stopping
decision; every convergence decision uses the sampled estimate.

`relative_uncertainty` is the full bound width divided by the estimated volume,
not a symmetric plus-or-minus error or statistical confidence interval. More
samples can improve the estimate but do not narrow these interval bounds.
Convergence requires `unresolved_volume <= max(absolute_tolerance,
relative_tolerance * abs(volume))`. Tight tolerances can still exhaust resources,
especially for thin shells. Check `converged` before treating the requested
tolerance as achieved. These bounds use the engine's floating-point interval
calculations; they are not a formal proof of outward rounding at every step.

```python
result = cell.estimate_volume(max_depth=14, max_evaluations=2_000_000)
print(result.lower_bound, result.upper_bound, result.converged)
print(result.evaluation_limit_reached, result.memory_limit_reached)
```

`simplify()` is an exact, proof-assisted operation on the cell definition in
its own universe. Spatial sign patterns propose cheaper associative union or
intersection expressions; a candidate is accepted only if a deterministic
interval-octree proof certifies its symmetric difference with the current
expression as empty. It never replaces geometry with voxels and has no
approximation or tolerance mode.

The default is a read-only dry run. `changed=True, applied=False` means a
certified rewrite was found but not installed. With `apply=True`, the certified
root is installed transactionally and the cell's Python region view and query
caches are refreshed. A disproven proposal includes a deterministic `witness`;
an exhausted proof remains unchanged and reports `complete=False` plus a
`last_limit` such as `"depth"`, `"nodes"`, or `"domain"`.
`proven_empty=True` reports an empty definition but never deletes the cell;
cell removal remains an explicit model-repair decision.

For this method explicit `bounds` are not clipping bounds. They assert that the
box contains the complete support relevant to the equivalence proof. The
receipt reports `bounds_source="explicit"`,
`bounds_assumption="caller_asserted_complete_domain"`, and whether the library
could independently verify the assertion in `bounds_verified`.

---

## CellCollection

Collection of cells with filtering.

### Basic operations

```python
len(collection)                    # Number of cells
collection[cell_id]                # Cell by ID
for cell in collection: ...        # Iterate Cells
cell_view in collection            # Membership test
```

### Filtering

```python
collection.filter(**kwargs) -> CellCollection     # AND of equality / operator conditions
collection.exclude(**kwargs) -> CellCollection    # inverse of filter
collection.where(predicate) -> CellCollection     # arbitrary callable predicate
```

`filter` and `exclude` accept the following fields: `material`, `universe`,
`fill`, `density`, `importance:neutron`, `importance:photon`,
`importance:electron`, `name`, `is_material_void`, and `is_filled`. Suffix the field with
one of `__eq` (default), `__ne`, `__gt`, `__ge`, `__lt`, `__le`, `__in`,
`__between`, `__startswith`, `__endswith`, or `__contains` for non-equality
operators.

The `material` field accepts either an integer ID or a `Material` object. `fill=None` matches cells with no fill (mirroring `cell.fill`); use `exclude(fill=None)` for "any fill".

Examples:

```python
model.cells.filter(material=fuel_mat)            # by Material object
model.cells.filter(material__in=[1, 2])           # multi-value
model.cells.filter(universe=0, material=1)        # AND
model.cells.filter(density__between=(5, 15))
model.cells.filter(**{"importance:neutron__lt": 1.0})
model.cells.filter(name__startswith="fuel_")
model.cells.exclude(material=0)                   # non-void
model.cells.where(lambda c: c.is_filled and c.name)
```

Filters can be chained (also AND): `model.cells.filter(material=1).filter(universe=0)`.

### Utility

```python
collection.get(cell_id: int) -> Optional[Cell]   # Get by ID, None if missing
collection.count() -> int                        # Same as len()
collection.first() -> Optional[Cell]
collection.one() -> Cell                         # Raises if not exactly one
collection.take(n: int) -> CellCollection        # First n cells
collection.ids() -> List[int]                    # In iteration order
collection.unique_materials() -> Set[int]
collection.unique_universes() -> Set[int]
collection.to_list() -> List[Cell]
```

---

## TraceResult

Result of a ray trace through geometry.

### Iteration

```python
len(result)             # Number of segments
result[0]               # First TraceSegment
for seg in result: ...  # Iterate segments
```

### Analysis

```python
result.path_length(material: int = None) -> float
```

Total path length through a specific material, or all materials if `material=None`.

```python
result.cells_hit() -> List[Optional[Cell]]
result.materials_hit() -> Set[int]
```

### Plotting

```python
result.plot(
    ax=None,
    color_by="material",
    label_by="cell",
    show_labels=True,
    show_surfaces=True,
    show_legend=True,
    t_max=None,
    title="Ray path through geometry",
) -> Axes
```

Plot the ray path as a 1D bar chart. Shorthand for `plot_ray_path(result, ...)`.

---

## TraceSegment

A segment of a ray trace.

### Properties

```python
seg.cell: Optional[Cell]  # Cell (None for void)
seg.t_enter: float             # Entry distance along ray
seg.t_exit: float              # Exit distance along ray
seg.material: int              # Material ID (0 for void)
seg.density: float             # Material density
seg.enter_surface_id: int      # Boundary at t_enter (-1 none, 0 synthetic, >0 physical)
seg.exit_surface_id: int       # Boundary at t_exit (-1 none, 0 synthetic, >0 physical)
seg.length: float              # t_exit - t_enter
seg.is_unowned: bool           # True if cell is None
```

---

## Surface Classes

All surfaces inherit from `Surface` and support:

```python
-surface    # Negative halfspace (inside)
+surface    # Positive halfspace (outside)
surface.interior()  # Same as -surface
surface.exterior()  # Same as +surface
surface.evaluate(point)  # Signed implicit function
```

Built-in surface evaluation is provided by libalea through the bundled
`pyalea` binding. Negative and positive values identify the two halfspaces and
zero identifies the boundary. The magnitude is not generally a Euclidean
distance and can use different units for different surface types. Standalone
evaluation does not create or mutate a `Model`.

Invalid geometry, non-finite values, and incorrect parameter or point sequence
lengths raise `ValueError`. Non-sequence inputs or elements that cannot be
converted to numbers raise `TypeError`. If finite inputs produce a non-finite
native result, evaluation raises `ArithmeticError`.

### Primitives

```python
Plane(a, b, c, d, name=None, boundary='transmissive')
XPlane(x0, ...)
YPlane(y0, ...)
ZPlane(z0, ...)

Sphere(x0, y0, z0, radius, ...)
XCylinder(y0, z0, radius, ...)
YCylinder(x0, z0, radius, ...)
ZCylinder(x0, y0, radius, ...)
XCone(x0, y0, z0, t_sq, sheet=0, ...)
YCone(x0, y0, z0, t_sq, sheet=0, ...)
ZCone(x0, y0, z0, t_sq, sheet=0, ...)
XTorus(x0, y0, z0, major_radius, minor_radius, ...)
YTorus(x0, y0, z0, major_radius, minor_radius, ...)
ZTorus(x0, y0, z0, major_radius, minor_radius, ...)
Quadric(A, B, C, D, E, F, G, H, J, K, ...)
```

### Macrobodies

```python
RPP(xmin, xmax, ymin, ymax, zmin, zmax, ...)
RCC(base_x, base_y, base_z, height_x, height_y, height_z, radius, ...)
TRC(base_x, base_y, base_z, height_x, height_y, height_z, base_radius, top_radius, ...)
ELL(v1_x, v1_y, v1_z, v2_x, v2_y, v2_z, major_axis_len, ...)
REC(base_x, ..., height_x, ..., axis1_x, ..., axis2_x, ..., ...)
WED(vertex_x, ..., v1_x, ..., v2_x, ..., v3_x, ..., ...)
RHP(base_x, ..., height_x, ..., r1_x, ..., r2_x, ..., r3_x, ..., ...)
Box(corner_x, ..., v1_x, ..., v2_x, ..., v3_x, ..., ...)
```

---

## Region Classes

### Halfspace

```python
Halfspace(surface, positive)   # Created by -surface or +surface
```

Properties: `surface`, `positive`.

### Intersection

```python
region_a & region_b    # Creates Intersection([a, b])
```

Property: `regions` (list of child regions). Nested intersections are flattened.

### Union

```python
region_a | region_b    # Creates Union([a, b])
```

Property: `regions` (list). Nested unions are flattened.

### Complement

```python
~region    # Creates Complement(region)
```

Double negation is eliminated: `~~region` returns the original region.

### All Regions

```python
(x, y, z) in region         # Point containment test
region.get_surfaces()        # Set of all referenced surfaces
```

---

## Macroscopic photon-production cross sections and sources

The optional nuclear-data workflow uses continuous-energy neutron ACE tables
with decoded photon-production data:

```python
import numpy as np
from aleathor.nucdata import XsDir, Nuclide, NucMaterial

xsdir = XsDir("/path/to/xsdir")
iron = Nuclide(xsdir, "26056.32c")
steel = NucMaterial().add(iron, number_density=0.08)

neutron_energies = np.geomspace(1e-3, 20.0, 200)  # MeV
curve = steel.macroscopic_photon_production_xs(
    neutron_energies,
    photon_window=(0.9, 1.1),
    samples_per_channel=4096,
    seed=17,
)
curve.plot()
```

When the composition already exists as a model `Material`, resolve it directly
instead of rebuilding the nuclide mixture by hand:

```python
steel = model.add_material(1, name="Steel", density=7.8)
steel.add_element(26, 0.70)
steel.add_element(24, 0.18)
steel.add_element(28, 0.12)
steel.weight_fractions = True

nuclear_steel = steel.nuclear(
    xsdir,
    default_library=".32c",
    kT=5.17e-8,  # MeV (about 600 K)
)
curve = nuclear_steel.macroscopic_photon_production_xs(
    neutron_energies,
    photon_window=(0.9, 1.1),
)
```

`Material.nuclear()` accepts the same `density`, `density_unit`, and
`default_library` resolution options as `Material.plot_xs()`. Library suffixes
are accepted with or without the leading dot and are normalized internally.
`default_library` fills only composition entries that do not already name a
library. Use the explicit `library` override when an imported model refers to
a different evaluation than the supplied xsdir:

```python
# The imported material may contain entries such as 13027.31c.
# Resolve every isotope with the FENDL-3.2c tables in this xsdir.
nuclear_first_wall = first_wall.nuclear(xsdir, library=".32c")
```

If a stored table cannot be found, the exception reports the complete table
name and suggests the override when a default was supplied. Its optional
`kT` is always in MeV. For every nuclide, the directory selects evaluated
tables bracketing that temperature and libalea forms a correlated temperature
mixture. It does not extrapolate beyond the available evaluations. Correlating
the two tables is important in the unresolved-resonance region: both tables
use the same probability-table quantile during an evaluation.

The temperature-selection primitives are also available directly:

```python
entry = xsdir.find_temperature("26056.80c", kT=2.53e-8,
                               abs_tolerance=1e-10)
bracket = xsdir.find_temperature_bracket("26056.80c", kT=5.17e-8)

iron_low = Nuclide(xsdir, bracket["lower"]["zaid"])
iron_high = Nuclide(xsdir, bracket["upper"]["zaid"])
steel = NucMaterial().add_temperature_mix(
    iron_low, iron_high, bracket["upper_fraction"], number_density=0.08)
```

Use `add_temperature_mix()` instead of two independently weighted `add()`
calls so unresolved-resonance sampling remains correlated. In-place
`Nuclide.doppler_broaden()` rejects data containing URR probability tables,
because broadening only the pointwise cross sections would produce inconsistent
temperature data.

The returned `NucMaterial` has explicit ACE nuclides and number densities and
is independent of the geometry model.

Cells carry their local density and may carry an explicit temperature in
Kelvin. `Cell.nuclear()` uses both automatically:

```python
first_wall = model.add_cell(
    region=first_wall_region,
    material=steel,
    density=7.8,
    temperature_K=600.0,
)
nuclear_first_wall = first_wall.nuclear(xsdir, default_library=".32c")
```

The cell temperature is converted to kT in MeV before selecting evaluated
tables. An explicit `cell.nuclear(..., kT=...)` overrides it. If no cell
temperature is set, the library tables named by the material are used without
temperature interpolation. `cell.temperature_K = None` clears the value.

`macroscopic_photon_production_xs()` calculates a cross section for the selected
photon window versus incident neutron energy, without applying neutron flux.

`curve.values` is the macroscopic photon-production cross section in cm⁻¹: expected
photons in the selected window per centimetre of neutron path. The
`curve.yield_per_collision` property divides by the material's total
macroscopic cross section. It is an expected photon count and may exceed one;
it is not the probability that at least one matching photon is emitted.

`macroscopic_photon_production_xs()` returns a
`MacroscopicPhotonProductionCurve`. Use multiple photon bins to construct a
`MacroscopicPhotonProductionMatrix` and fold it with a local differential
neutron flux. Matrix entries have units cm⁻¹, already integrated over their
photon bins; they are not differential cross sections in cm⁻¹/MeV:

```python
response = steel.macroscopic_photon_production_matrix(
    neutron_energies,
    photon_edges=np.linspace(0.0, 20.0, 201),
)
source = response.fold(local_flux)  # local_flux: n/cm²/s/MeV
source.rates                       # photons/cm³/s in each photon bin
```

`response.plot()` overlays discrete single-line channels at their physical
photon energies with a fixed thickness, including where they overlap a
continuum. The heatmap colours represent production per photon bin; overlay
colours represent production integrated over each line, using the same scale.
Coincident lines are summed. Thickness is a display choice, not energy
broadening. Use `response.plot(line_width=2)` to change it, or
`response.plot(discrete_lines=False)` to show only the heatmap.

Line metadata is retained by default for ACE laws 2 and 3 in
`response.discrete_line_energies` (MeV) and `response.discrete_line_values`
(cm⁻¹). Both have shape `(production channels, neutron energies)`; zero
production marks inactive, out-of-range, or other channels. Pass
`include_lines=False` to `macroscopic_photon_production_matrix()` to omit these arrays. The
`photon_source()` workflow omits them by default. Tabular spectra remain
represented by the heatmap. `response.discrete_line_fixed` is a boolean array
of shape `(production channels,)`, classifying fixed-energy lines from their
emission laws.

To preserve fixed-energy lines through the neutron-spectrum fold, opt in:

```python
source = response.fold(local_flux, include_lines=True)
source.plot(discrete_lines=True)
# The streaming calculation supports the same option:
# source = steel.photon_source(spectrum, photon_edges, include_lines=True)
```

`source.rates` always contains the complete bin-integrated spectrum.
With `include_lines=True`, `source.discrete_line_energies` contains exact
fixed-line energies in MeV and `source.discrete_line_rates` contains integrated
rates in photons/cm³/s per line. Coincident energies are combined; distinct
lines in the same bin remain separate. `source.remaining_rates` contains the
remaining contribution in each photon bin. Depositing the retained lines into
the original bins and adding `remaining_rates` reproduces `rates`, within
floating-point precision. These arrays are read-only. Line rates use the same
flux-weighted trapezoidal neutron integration as the binned response.

`source.plot()` displays the full binned spectrum using its actual bin edges.
`source.plot(discrete_lines=True)` displays the remaining bins and stems at
fixed-line energies, counting each contribution once. Stem heights are
integrated line rates, not differential densities or detector peak heights;
their visual thickness does not represent physical broadening. The remaining
bins include continuum, energy-dependent lines, and other distributions.
The first version retains fixed single-line ACE law 2 channels; primary
photons whose energy depends on neutron energy, law 3 channels, and discrete
components of tabular distributions remain binned. Only lines inside
`photon_edges` are retained, with the same bin-boundary rules as the matrix.

Requesting line preservation from a matrix built with `include_lines=False`,
or requesting a discrete-line plot from a source folded without line retention,
raises `ValueError`. A retained empty line array means no fixed lines contribute
to the supplied spectrum and range. `standard_error` remains the sampling
error for each complete bin; retained fixed-line channels are integrated
directly and add no sampling variance. Evaluated nuclear-data uncertainties
are not included.

`response.production_total` contains the aggregate response published in the
ACE table when available; for components without one, it falls back to the
decoded sum. `response.accounted_total` is the sum of channels with decoded
spectra. `response.channels_complete` uses a native-grid audit, so harmless
off-grid interpolation differences do not imply missing channels. The largest
difference on the requested grid is available as
`response.maximum_requested_grid_relative_difference`. A failed native audit is
rejected unless `allow_partial=True` is requested explicitly. Use
`nuclide.photon_production_audit()` for the detailed microscopic audit report.
`response.coverage_status` distinguishes `"verified"`, `"unverified"` (no
published aggregate to compare against), and `"inconsistent"` (failed audit).
Unverified responses remain available by default but do not claim complete
channel coverage. Their requested-grid relative difference is `NaN` because
there is no independent aggregate reference.

All photon-production calculations integrate supported discrete and tabular
spectra directly and sample remaining distributions. There is no `method`
selector. `samples_per_channel` and `seed` control only the sampling fallback;
they do not affect directly integrated channels. Contributions are weighted
by their exact production cross sections. `standard_error` reports sampling
error only, not uncertainty in the evaluated nuclear data. The same seed
reproduces the sampled results.

When the main result is a source under one pointwise neutron spectrum, use the
direct source calculation. It processes bounded neutron-energy blocks rather
than retaining the full response matrix:

```python
from aleathor.experimental.spectra import NeutronSpectrum

spectrum = NeutronSpectrum.pointwise(neutron_energies, local_flux)
source = steel.photon_source(spectrum, photon_edges)
source.rates  # photons/cm³/s per gamma bin
source.total_rate_density                    # only inside photon_edges
source.decoded_production_rate_density       # all decoded gamma energies
source.outside_range_rate_density            # decoded production outside bins
source.aggregate_production_rate_density     # None if no published aggregate
source.aggregate_gap_rate_density           # aggregate minus decoded, or None
source.coverage_status                       # verified/unverified/inconsistent

report = source.contributors(
    photon_window=(0.9, 1.1),
    group_by=("isotope", "reaction", "neutron_interval"),
)
report.records  # contribution, fraction, and sampling error for each row
```

The contributor query evaluates only the selected gamma window. It can also
group by any combination of `"isotope"`, `"reaction"`,
`"neutron_interval"`, and `"channel"`, and accepts `isotope=` and
`reaction_mt=` filters. Neutron intervals are adjacent intervals of the input
spectrum grid. The source object keeps a snapshot of the material components
and spectrum, so later additions to the original material do not alter its
queries. `memory_budget_bytes` limits the working response block; attribution
queries recompute the selected window rather than storing all joint components.
The most recent focused response is retained within that budget so switching
groupings can reuse it. Call `source.clear_attribution_cache()` to release it.
Attribution output is limited to 100,000 rows by default. For a detailed
channel-by-neutron-energy breakdown, first identify the leading isotope and
reaction, then pass them through `isotope=` and `reaction_mt=` before grouping
by `("channel", "neutron_interval")`. This avoids constructing the product of
every channel and every neutron interval. Increase `max_records=` explicitly
only when that larger result is intentional.
The reported outside-range rate describes gamma-bin coverage. The aggregate
gap describes nuclear-data channel coverage. They are separate quantities;
neither is folded into the bin rates or silently normalized away.

### Which reactions produce the photons?

Use the source's contributor report for a ranked, human-readable answer:

```python
report = source.contributors(
    photon_window=(0.9, 1.1),  # MeV
    group_by=("isotope", "reaction"),
)
print(report.table())          # ranked isotope + reaction table
report.plot()                  # leading contributions with sampling errors
report.to_dicts()              # plain records for pandas or serialization
```

The default grouping combines isotope and parent neutron reaction. Add
`"channel"` for individual ACE production channels and
`"neutron_interval"` to identify the incident-energy intervals responsible
for a gamma window. Each row reports its absolute contribution, sampling
standard error, fractional share, and a readable source label.

See `examples/15_material_responses_and_photon_production.ipynb` for a complete workflow and
normalization discussion.

### Inspecting decoded nuclear data

The core API also exposes read-only quantities that do not require a neutron
spectrum or geometry integration:

```python
audit = nuclear_first_wall.audit([16, 102])
audit.reaction_availability
audit.response_availability
audit.capability_coverage
audit.components[0]["capability_report"]

u235.nu_bar(14.1)          # total neutrons per fission
u235.prompt_nu_bar(14.1)   # prompt component
u235.delayed_nu_bar(14.1)  # delayed component, or zero if unavailable

capture = nuclear_first_wall.macroscopic_xs(102, neutron_energies)
alpha = nuclear_first_wall.particle_production_xs("alpha", neutron_energies)
heating = nuclear_first_wall.heating_response(neutron_energies)
damage = nuclear_first_wall.damage_energy_response(neutron_energies)
```

Availability uses `present_in_all`, `present_in_some`, or `present_in_none`.
These labels describe which constituent nuclide tables contain the data; they
do not grade the evaluation. For example, fission being present in uranium but
not oxygen is the expected `present_in_some` result. MT 201--207, MT 301, and
MT 444 appear under `response_availability`, not `reaction_availability`,
because they are derived production or energy-weighted responses rather than
mutually exclusive collision reactions.

`capture` and `alpha` have units of cm⁻¹. Particle-production values are
expected emitted particles per unit neutron path, not probabilities for a
mutually exclusive collision. `heating` and `damage` are energy-weighted
responses in MeV/cm. These methods only evaluate curves: applying a flux,
integrating energy or volume, and choosing normalization remain the caller's
responsibility.

Thermal scattering tables can be inspected independently:

```python
from aleathor.nucdata import ThermalScattering

water_sab = ThermalScattering(xsdir, "lwtr.20t")
water_sab.temperature_K
sigma = water_sab.xs_values("total", thermal_neutron_energies)  # barns
```

This does not automatically associate the S(alpha,beta) table with a material;
it is a read-only view of the evaluated table.

## Experimental workflows

Spectrum containers, engineering analyses, and detector response folding live
under `aleathor.experimental`. These APIs are under development and may change
without compatibility guarantees. They are no longer exported from the
top-level `aleathor` namespace. The former `aleathor.spectra`,
`aleathor.responses`, and `aleathor.detectors` imports move to the corresponding
`aleathor.experimental` submodules.

Core nuclear data, `Material.nuclear()`, `Cell.nuclear()`, direct response
curves, and the neutron-to-photon response APIs remain in their existing
locations. `NucMaterial.analyze()` is the convenience bridge into the
experimental spectrum-folding workflow.

Use `nuclear_material.macroscopic_xs(102, neutron_energies)` for the macroscopic
capture cross section: `.values` contains cm⁻¹, `.energies` contains MeV, and
`.components` retains nuclide contributions. No flux is applied. This method
replaces the former material-level `reaction_response()` name.

### Reaction rates, heating, and material comparisons

Use a typed spectrum to state whether values are pointwise differential flux,
group integrals, or discrete lines. Internal energies are MeV; when
`energy_unit="eV"` or `"keV"` is supplied, differential values are understood
per that input energy unit and converted consistently.

```python
from aleathor.experimental import NeutronSpectrum, Reaction, compare_materials

flux = NeutronSpectrum.pointwise(
    neutron_energy,
    differential_flux,  # n/cm²/s/MeV because the default energy unit is MeV
)
analysis = nuclear_first_wall.analyze(flux)

audit = nuclear_first_wall.audit([16, 102])
audit.reaction_availability  # {16: "present_in_all", 102: "present_in_all"}
nuclear_first_wall.provenance         # density, temperature, and ACE selections

capture = analysis.reaction_rate(102)
capture.value                         # reactions/cm³/s
capture.contributor_records(group_by="isotope")
capture.spectral_contributions().plot(per="lethargy")

rates = analysis.reaction_rates([Reaction(16), Reaction(102)])
heating = analysis.heating()
heating.value_W_cm3

comparison = compare_materials(
    {"EUROFER": eurofer, "316L": steel316},
    spectrum=flux,
    responses=[16, 102],
)
comparison.ratios(reference="EUROFER")
```

These calculations use the same prescribed local flux for every material.
They do not calculate how replacing a material changes the transported neutron
spectrum. Group-integrated neutron spectra are represented explicitly but need
a compatible collapsed response; pointwise cross sections are not silently
treated as group averages. The audit reports requested reactions through
`reaction_availability` as `"present_in_all"`, `"present_in_some"`, or
`"present_in_none"` across the selected tables. A
reaction absent from every material component raises during rate evaluation;
it is not silently reported as a zero rate.

### Detector response folding

A detector response matrix maps incident particle energy to measured-energy
bins. Its rows are incident energies and its columns are measured bins:

```python
from aleathor.experimental import IncidentSpectrum, ResponseMatrix

detector = ResponseMatrix(
    incident_energies=photon_energy,       # MeV
    measured_edges=pulse_height_edges,     # MeV
    values=response_matrix,                # counts per incident photon
    particle="photon",
)
incident = IncidentSpectrum.pointwise(
    photon_energy,
    photons_at_detector,                   # photons/s/MeV
)
prediction = detector.fold(
    incident,
    live_time=95.0,
    real_time=100.0,
)
prediction.count_rates
prediction.expected_counts
prediction.counts_in_window(0.9, 1.1)      # bin-aligned measured window
```

`ResponseMatrix` consumes a particle rate crossing the response's reference
surface. `EffectiveAreaResponse` instead consumes a flux in particles/cm²/s
and stores response values in cm². This distinction prevents detector area or
efficiency from being applied twice. Pointwise rates are integrated, group
rates require exactly matching response groups, and discrete line strengths
are evaluated without assigning an artificial line width.

`live_time` controls expected counts. `real_time`, when supplied, must be at
least the live time. `sample_counts(seed=...)` generates an optional Poisson
observation; the prediction itself remains deterministic. Input covariance and
independent response-matrix standard errors are propagated to count-rate
covariance. Matrices can be saved with `to_npz()` and loaded with
`ResponseMatrix.from_npz()`. The saved schema retains whether the calibration
is a per-particle response or an effective area.

---

## Material

```python
mat = model.add_material(1, name="Steel", density=7.8)
mat.add_element(26, 0.70)
mat.add_nuclide(26056, 0.90)
mat.expand_elements()
```

```python
mat.id: int
mat.name: Optional[str]
mat.density: Optional[float]       # nonnegative magnitude
mat.density_unit: str             # "g/cm3" or "atoms/b-cm"
mat.weight_fractions: bool
mat.nuclides: List[dict]
mat.elements: List[dict]
```

Pass `density_unit` to `add_material()` or assign it explicitly. Signed
transport-file density conventions are handled only at I/O boundaries.

---

## Dataclass: Universe

```python
@dataclass
class Universe:
    id: int
    name: Optional[str] = None
    cells: CellCollection  # Live cells whose ``cell.universe == id``
    cell_count: int

    def plot(**kwargs) -> Axes
```

`Universe` is a live model-bound view, including for imported models. Its
`plot()` method uses local universe coordinates; a universe reused in multiple
fills or lattice elements has no single implicit world-space placement.

```python
# Plot z=0 in universe 7's own coordinate system, independently of placement.
model.get_universe(7).plot(
    axis="z", value=0.0, bounds=(-2, 2, -2, 2)
)
```

---

## Logging

```python
ath.enable_logging()                 # Set INFO level
ath.disable_logging()                # Silence
ath.set_log_level(ath.LOG_DEBUG)     # Specific level
ath.get_log_level() -> int
```

### Log level constants

| Constant | Value | Meaning |
|----------|-------|---------|
| `ath.LOG_NONE` | 0 | No output |
| `ath.LOG_ERROR` | 1 | Errors only |
| `ath.LOG_WARN` | 2 | Warnings and above |
| `ath.LOG_INFO` | 3 | Informational |
| `ath.LOG_DEBUG` | 4 | Debug detail |
| `ath.LOG_TRACE` | 5 | Full trace |

---

## Constants

### Grid/Cell identification

| Constant | Value | Meaning |
|----------|-------|---------|
| `ath.CELL_VOID` | -1 | Void pixel in grid |
| `ath.CELL_UNDEFINED` | -2 | Undefined region |
| `ath.CELL_OVERLAP` | -3 | Overlapping cells |

### Grid error flags

| Constant | Value | Meaning |
|----------|-------|---------|
| `ath.GRID_ERROR_OK` | 0 | No error |
| `ath.GRID_ERROR_OVERLAP` | 1 | Overlap detected |
| `ath.GRID_ERROR_UNDEFINED` | 2 | Undefined region |

---

## Module: slicing

Helpers used internally by `model.slice`. Available for advanced use.

```python
from aleathor.slicing import (
    find_label_positions,
    find_surface_label_positions,
    _extract_slice_params,       # DRY helper for grid dimension dispatch
)
```

### _extract_slice_params

```python
_extract_slice_params(grid_result: dict)
    -> Tuple[nu, nv, origin, normal, up, u_min, u_max, v_min, v_max]
```

Extract unified slice parameters from any grid result dict (z, y, x, or arbitrary). Handles the dispatch logic for different grid dimension keys (`nx`/`ny`, `nx`/`nz`, `ny`/`nz`, `nu`/`nv`).

## MPI cluster (optional)

Build from source with `USE_MPI=1 python setup.py build_ext --inplace`, then run
one Python process per rank with `mpiexec`. Import `aleathor.cluster` and call
`initialize()` before creating a `ClusterSession`. Every rank in the session's
communicator must enter `read_mcnp`, `read_openmc`, `estimate_volumes`,
`render_3d`, and `validate_geometry` in matching order. Close the session
collectively before `finalize()`.

`ClusterSession(comm=...)` accepts an `mpi4py` intracommunicator when `mpi4py`
is installed. With no communicator, it uses `MPI_COMM_WORLD` and does not need
`mpi4py`. Volume results are returned on every rank. Render and geometry
validation results are returned on the group root; other ranks receive `None`.
The current cluster renderer exposes `width`, `height`, `eye`, `target`, `up`,
and `custom_colors`.

`estimate_volumes` requires a finite positive `radius` and accepts an optional
`center=(x, y, z)` (default: origin). The caller must ensure every finite
physical instance fits inside this sphere. Missing or invalid radii are rejected
collectively; the Python API does not derive a sampling sphere automatically.
