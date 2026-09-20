<!--
SPDX-FileCopyrightText: 2026 F4E

SPDX-License-Identifier: EUPL-1.2
-->

# Architecture

This document explains how the aleathor Python package works internally. Read this if you want to contribute, understand the design decisions, or debug issues at the boundary between Python and C.

## The Big Picture

aleathor Python is a thin layer over a C geometry engine ([libalea](https://github.com/giovanni-mariano/aleathor/tree/main/csrc/libalea)). The package structure:

```
src/aleathor/
    __init__.py        Public API surface, optional imports
    model.py           Model, Material, Universe, and C-backed model operations
    collections.py     Cell, CellCollection, TraceResult, TraceSegment
    surfaces.py        Surface classes (Sphere, RPP, ZCylinder, etc.)
    geometry.py        Region classes (Halfspace, Intersection, Union, Complement)
    io.py              File I/O (read_mcnp, write_openmc, etc.)
    slicing.py         DRY helper for slice parameter extraction
    plotting.py        matplotlib visualization
csrc/libalea/bindings/python/
    package/pyalea/    Public native-binding package and type information
    src/               CPython extension sources owned by libalea
```

The `pyalea._alea` C extension wraps `libalea` functions into Python-callable methods on a `System` class. The Python `Model` class owns a `System` instance (`model._sys`) and manages the translation between Python objects and C data.

## Model State

The `Model` class is C-backed. Geometry cells are pushed into `_sys` as soon as they are added, and queries operate on `_sys`. Python keeps lightweight side metadata for information that is not fully owned by the C system.

```
Model                         C side
├── _sys: pyalea.System  ───► cells, CSG nodes, primitives, materials,
│                            fills, universes, and acceleration structures
├── _regions: Dict[int, Region]      Python region or imported-region view
├── _surfaces: Dict[int, Surface]    Python-created surfaces by ID
├── _materials: Dict[int, Material]  Material wrappers by material ID
├── _names: Dict[int, str]           Python-side cell names
└── cell identity maps               Stable tokens to current native IDs/slots
```

Particle importances are authoritative native cell metadata keyed by particle.
Filtered collections retain stable identity tokens rather than array indices;
ID operations reconcile the Python maps after the native operation succeeds.

### When you build geometry in Python

```python
model.add_cell(region=-sphere, material=1, density=10.5)
```

1. `region._to_csg(model)` creates or reuses C CSG nodes.
2. The material is ensured in the C material table.
3. `_sys.add_cell(...)` creates the C-backed cell immediately.
4. Particle importances are written to the native cell metadata. Python keeps
   the name, region, and surface references.
5. A `Cell` view is returned.

### When you query the geometry

```python
cell = model.cell_at(0, 0, 0)
```

1. `_ensure_query_caches()` prepares universe, spatial, raycast, and slice caches if needed.
2. `_sys.find_cell(x, y, z)` performs the C query.
3. The returned cell index is wrapped in a `Cell` object.

### When you load from a file

```python
model = ath.read_mcnp("geometry.inp")
```

The C parser builds the system directly. `_populate_regions()` then attaches `_ImportedRegion` wrappers to each loaded cell ID so users can inspect or reuse imported CSG regions from Python.

This is important: loaded models don't duplicate geometry in Python. The `Cell` objects returned by queries go straight to the C system.

## Query Cache Lifecycle

```
cell_at() / trace() / slice.grid() / plot()
        │
        ▼
    _ensure_query_caches()
        │
        ├── _sys.build_universe_index()
        ├── _sys.build_spatial_index()
        ├── _sys.prepare_raycast()
        └── _sys.prepare_slice()
```

The model no longer rebuilds all C cells from a Python `_cells` dictionary on each edit. Cell edits are applied directly to `_sys`; query preparation only builds acceleration structures.

The cache `_halfspace_node_cache` maps `(surface_id, positive)` to C node IDs. This prevents recreating the same surface primitive when multiple cells reference it.

## _get_or_create_halfspace_node

This is the bridge between Python `Surface` objects and C primitives. It's a large isinstance chain (~150 lines) that dispatches on surface type:

```python
def _get_or_create_halfspace_node(self, surface, positive):
    cache_key = (surface.id, positive)
    if cache_key in self._halfspace_node_cache:
        return self._halfspace_node_cache[cache_key]

    if isinstance(surface, Sphere):
        _, pos_node, neg_node = self._sys.sphere_surface(...)
    elif isinstance(surface, ZCylinder):
        _, pos_node, neg_node = self._sys.cylinder_z_surface(...)
    # ... etc for all ~20 surface types
```

Each `_surface()` call creates the C primitive and returns both sense nodes. Both are cached. When a cell references `-S5`, the cache returns the `neg_node` directly without creating anything.

Built-in `Surface.evaluate(point)` also uses libalea, through pyalea's checked
standalone primitive evaluator. It packs the immutable Python surface fields
directly and does not allocate a `System` or register a surface ID. The result
is a signed implicit value: its sign defines the halfspace, while its magnitude
is not promised to be Euclidean distance. Custom `Surface` subclasses retain
their own Python `evaluate()` implementation.

## Cell Views

`Cell` (in `collections.py`) is the public API type. It holds a reference to the
`Model` and a stable identity token. The token resolves to the cell's current
native index and numeric ID on access, so retained handles follow the same cell
through array compaction and renumbering. Access after removal raises
`ReferenceError`; reusing the numeric ID creates a different identity.

Property access (`cell.material`, `cell.bounds`) reads current data from the C
system. Property setters (`cell.material = 2`, `cell.density = 5.0`,
`cell.fill = 10`) update that system directly. The following sketch omits the
dataclass fields and initialization details:

```python
class Cell:
    def __init__(self, model, index, _depth=0):
        self._model = model
        self._index = index
        self._depth = _depth
        self._cell_id, self._token = model._cell_identity_at(index)

    def _resolve_index(self):
        self._index, self._cell_id = self._model._resolve_cell_token(self._token)
        return self._index

    def _get_info(self):
        return self._model._sys.get_cell_by_index(self._resolve_index())

    @property
    def material(self):
        return self._get_info()['material_id']
```

`Cell.contains_local(x, y, z)` passes the cell's CSG root node and universe-local
coordinates to `pyalea.System.point_inside()`. In libalea, `alea_point_inside()`
calls `alea_contains_point()`, which evaluates the native CSG tree, including
primitive halfspaces and boolean operations. A result less than or equal to
zero counts as inside. Bounding-box rejection and boolean short-circuiting can
skip unnecessary evaluations. This path does not resolve universe placements.

`Cell.contains(x, y, z)` instead queries native hierarchy coverage from the root
universe at a world point. It considers all concrete occurrences, including
competing overlap branches and parent fill cells. See the
[containment API](API.md#methods) for the coordinate and error contracts.

## CellCollection

`CellCollection` provides a live all-cells view or a selection of stable cell
identity tokens. Its constructor converts supplied native indices into tokens:

```python
class CellCollection:
    def __init__(self, model, indices=None):
        self._model = model
        self._tokens = None if indices is None else [
            model._cell_identity_at(index)[1] for index in indices
        ]
```

When the selection is `None`, iteration is a live view of all current cells.
Filtering methods capture stable cell identities, so native index compaction
cannot redirect a selection to a different cell. Deleted members are omitted.

The `by_material()` and `by_universe()` filters call C functions (`get_cells_by_material`, etc.) for performance rather than iterating in Python.

## TraceResult and TraceSegment

Ray tracing is delegated entirely to C. The Python side:

1. Normalizes the direction vector
2. Calls the native ray tracer (`cell_aware` is a compatibility no-op)
3. Gets back a list of segment dicts from C
4. Wraps each in a `TraceSegment` (which lazily creates a `Cell` for the cell)

```python
class TraceSegment:
    @property
    def cell(self):
        if self._cell_idx < 0:
            return None  # void
        return Cell(self._model, self._cell_idx)
```

## The Slicing Module

`slicing.py` exists to eliminate code triplication. Three functions — `find_label_positions`, `find_surface_label_positions`, and `check_grid_overlaps` — all need to extract the same set of parameters (dimensions, origin, normal, up, bounds) from a grid result dict. The dict format differs depending on whether it came from a Z, Y, X, or arbitrary slice.

The `_extract_slice_params()` helper handles this dispatch once:

```python
def _extract_slice_params(grid_result):
    if 'nx' in grid_result and 'ny' in grid_result:
        # Z-slice: nx, ny -> nu, nv; z -> origin; normal=(0,0,1)
    elif 'nx' in grid_result and 'nz' in grid_result:
        # Y-slice: nx, nz -> nu, nv; y -> origin; normal=(0,1,0)
    elif 'ny' in grid_result and 'nz' in grid_result:
        # X-slice: ny, nz -> nu, nv; x -> origin; normal=(1,0,0)
    elif 'nu' in grid_result and 'nv' in grid_result:
        # Arbitrary plane: direct extraction
```

Slice methods that delegate to `slicing.py` are: `slice.labels`, `slice.surface_labels`, and `slice.check_overlaps`. These are justified because they contain non-trivial dispatch logic over the grid result shape.

## The Plotting Module

`plotting.py` is separated from `model.py` to keep plotting code out of the core model object. The module is imported lazily when plotting is requested.

The key functions are:

- `plot()`: high-level orchestrator. Calls `slice.grid()`, then delegates to `plot_slice_filled()` or `plot_slice_curves()`.
- `plot_views()`: creates a 1x3 subplot figure with XY, XZ, YZ slices.
- `plot_slice_filled()`: the workhorse. Takes a grid result, creates an image with cell/material coloring, overlays contour lines, handles error highlighting, and supports tally overlay.

Model delegates to these via lazy imports:

```python
def plot(self, axis="z", value=0, **kwargs):
    from .plotting import plot as _plot
    return _plot(self, axis=axis, value=value, **kwargs)
```

## Panel/Bokeh Slice Viewer

The interactive slice viewer keeps committed state separate from editable UI
state. `ViewConfig` is the immutable canonical representation used for render
requests, history, named views, and versioned JSON configuration.

The canonical viewport is a world-space three-dimensional `center` plus a
two-dimensional full U/V `extent`. `SlicePlane.origin` remains the stable
coordinate-system origin for arbitrary planes; it is not the viewport center.
Coordinate-plane plots derive real world-coordinate ranges (X/Y for PZ, X/Z
for PY, and Y/Z for PX). Arbitrary-plane axes display U/V offsets from the
current viewport center, while glyphs, picking, saved bounds, and diagnostics
retain stable plane-local U/V coordinates. Exported image axes use the same
center-relative convention. Plane origin/rotation pivot controls are world
XYZ; coordinate slices have a separate world slice-position control. View
center is only framing; its two visible controls use in-plane world coordinates
for coordinate slices and origin-relative U/V for other planes. It is projected
onto the selected plane on Apply. Four-value bounds are derived at the render and diagnostic
boundary because the native slice, tiling, and evidence APIs operate on an
exact rectangular domain.

```
SliceViewer / ViewerState
        │
        ▼
SliceSession ── draft Param values, commands, status, results
        │                 │
        │ committed ViewConfig
        ▼                 ▼
PanelSliceViewer       BokehSlicePlot
controls and shell     stable sources, glyphs, plot events
```

`SliceSession.apply()` is transactional: it applies a draft configuration to
the facade only while rendering, and restores the previous committed viewer
configuration and result if rendering fails. `load_draft()` changes editable
controls only; reset, history, named views, and JSON loading all commit through
the same apply path.

Interactive navigation has a separate latest-intent path. One immutable
viewport configuration may render while one replaceable navigation request is
pending; repeated range events replace that pending request instead of starting
concurrent native work or being dropped. An obsolete successful render is not
committed or added to history when a newer viewport is waiting. Stop, geometry
invalidation, and component closure clear pending navigation.

`SliceViewer` owns zero or one `PanelSliceViewer`; calling `show()` replaces and
closes the previous component. `PanelSliceViewer` owns its session, watcher
disposal, context, and composition. `BokehSlicePlot` owns Bokeh sources and
event callbacks, and sends frontend model updates through
`FrontendContext.deliver()`.

`FrontendContext` is presentation-only. It records Python runtime facts,
best-effort host hints, and browser-reported capabilities separately, then
updates existing controls without changing a `ViewConfig`, history entry, or
render result. Every displayed viewer has its own scoped browser probe and DOM
root, so fullscreen behavior cannot target another viewer output. Its
programmatic diagnostics expose dependency versions, delivery path, and safe
capability facts without including environment values or model data.

Panel and Bokeh have an explicit shared layout contract. Panel owns the shell,
control rail, and CSS-pixel box offered to the plot; Bokeh owns its inner frame,
data ranges, and equal-unit rendering. In normal document flow both use
`scale_width` by default, or `fixed` when the user selects an explicit plot
width; the height follows the slice aspect ratio in either case. Element
fullscreen switches only that viewer's sizing chain to `stretch_both` and
restores the normal responsive or fixed mode on exit.

The browser owns live ranges while a pan, box zoom, or debounced wheel gesture
is active. Each gesture creates a browser token before movement can race a
worker completion; Python echoes the token observed when an explicit view
render starts. A completed command may reset ranges only when its token still
matches the browser's current gesture context. Display-resolution, label, and
same-extent image publications update pixels and metadata without requesting a
range reset.

Vector contours are retained as four owned, read-only float64 columns. Run
starts and stops are found across complete boundary masks with NumPy, preserving
horizontal-then-vertical segment order without constructing per-segment Python
tuples. The plot publishes those contiguous columns directly through Bokeh's
binary ndarray path; compatibility iteration and PNG export materialize line
pairs only when a caller actually needs them.

`ViewerPerformanceProfiler` is an opt-in bounded recorder shared by the facade,
render service, session, and plot adapter. Render requests retain their request
IDs through sampling and publication. Python durations use `perf_counter`;
browser paint and gesture-to-paint durations use `performance.now` and are
reported without subtracting timestamps across the two clocks. The normal path
does not publish browser timing packets while profiling is disabled. Some
Python spans deliberately nest (for example frontend preparation can run while
a session publication notifies subscribers), so phase durations are not meant
to be added blindly.

When an interactive Bokeh range is retained across an inner-frame resize, a
browser-local callback preserves its center and data-units-per-pixel scale
while expanding or contracting both ranges together. Bokeh's normal
`DataRange1d` result remains the input for auto-ranged values, followed by the
same browser-local equal-unit reconciliation used for interactive ranges. This
presentation correction does not alter the committed viewport, render resolution,
`ViewConfig`, or history.

Axis tick spacing is also presentation-only. The plot adapter gives both axes
one shared `SingleIntervalTicker` and updates its major interval from the
reconciled data-units-per-pixel scale using pleasant decimal steps. Its shared
minor subdivision keeps X/U and Y/V numeric tick intervals identical while
allowing them to adapt together as the user zooms.

## _ImportedRegion

When geometry is loaded from a file, cells reference `_ImportedRegion` objects instead of Python-created `Region` trees. An `_ImportedRegion` is a thin wrapper around a C system and CSG node ID:

```python
class _ImportedRegion(Region):
    def __init__(self, sys, node_id):
        self._sys = sys
        self._node_id = node_id

    def _to_csg(self, model):
        return self._node_id
```

This is why loaded models are efficient: they don't duplicate the CSG tree in Python. The `_to_csg()` method returns the existing C node directly.

`_ImportedRegion` also supports lazy reconstruction of a Python `Region` tree (the `.tree` property) for inspection. This walks the C CSG tree and creates `Halfspace`, `Intersection`, `Union`, and `Complement` objects.

## Surface Deduplication

The C library automatically deduplicates surfaces during loading (canonicalizing coefficients, hashing, and matching within tolerance). This is transparent to the Python side.

For programmatically-built geometry, deduplication happens implicitly through the `_halfspace_node_cache`: if you create two `Sphere` objects with the same parameters but different Python IDs, they'll get different C surface entries. This is acceptable because programmatic models rarely have duplicate surfaces.

## Interrupt Support

The C library checks a global interrupt flag during long operations. The Python binding installs a SIGINT handler:

1. User presses Ctrl+C
2. Python's default SIGINT handler raises `KeyboardInterrupt`
3. But if we're inside a C call, Python can't raise immediately
4. The binding calls `alea_interrupt()` — sets the C flag
5. The C operation returns `ALEA_ERR_INTERRUPTED`
6. The binding calls `alea_clear_interrupt()` and raises `KeyboardInterrupt`

This allows clean termination of grid queries and ray traces that might take seconds on large models.

## Module Boundaries

```
__init__.py  ─── re-exports public API
    │
    ├── model.py ────── Model, Cell, Material, Universe
    │     │
    │     ├── geometry.py ──── Region, Halfspace, Intersection, Union, Complement
    │     ├── surfaces.py ──── Surface, Sphere, RPP, ZCylinder, ...
    │     ├── collections.py ── Cell, CellCollection, TraceResult, TraceSegment
    │     └── slicing.py ───── _extract_slice_params, find_label_positions, ...
    │
    ├── io.py ──────── read_mcnp, write_openmc, _ImportedRegion
    │
    └── plotting.py ── plot, plot_views, plot_slice_filled, ...
```

Dependencies flow downward. `plotting.py` depends on `model.py` (via `Model` type hints) but only through `TYPE_CHECKING` — no runtime import cycle. `slicing.py` similarly uses `TYPE_CHECKING` for the `Model` type.

The native extension (`pyalea._alea`) is imported with a try/except in modules that need it. If unavailable, `_alea` is `None` internally and C-backed operations raise `RuntimeError`.

## Build System

The package uses a custom `setup.py` that:

1. Compiles `libalea` in the `csrc/libalea/` submodule.
   - GNU-style builds use `make full` and produce `bin/libalea_full.a`.
   - Windows MSVC builds use `build-msvc.ps1`, `nmake`, and `Makefile.msvc`,
     producing `bin/libalea_full.lib`.
   - Windows conda builds set `WINDOWS_CLANG_CL=1` and use the conda `clang-cl`
     toolchain while still targeting the MSVC ABI.
2. Builds libalea's CPython extension (`pyalea._alea`) linking against the full
   static library for the active toolchain.
3. Bundles the upstream `pyalea` package alongside the `aleathor` package.

Release wheels and the self-contained release source archive are built from
the same recursive checkout. Installing the source archive always recompiles
libalea and `pyalea._alea`; `PORTABLE=0` never downloads a precompiled binding.

Aleathor always enables libalea's bundled native tinypar worker backend. The
Python binding does not link a separate parallel runtime.

Void generation prepares hierarchy caches on the caller thread, constructs a
stable octree frontier in octant order, and classifies complete frontier
subtrees with bounded parallel workers. Candidate collection and CSG
materialization remain serial because they append shared nodes, primitives,
surfaces, and automatic IDs. This split preserves byte-stable result ordering
and transactional rollback independently of worker scheduling.

```bash
python3 setup.py build_ext --inplace   # Development build
pip install -e .                        # Editable install
```

The C binding uses the Python C API directly (no CFFI, no ctypes, no Cython). It is maintained in the libalea submodule; `pyalea_binding.c` is the extension entry point and includes feature-focused binding files such as `_bind_core.c`, `_bind_io.c`, `_bind_raycast.c`, `_bind_slice.c`, `_bind_mesh.c`, and `_bind_void.c`.

The binding includes headers for all library modules:
- `alea.h` — core system, cells, surfaces, CSG operations, simplification
- `alea_slice.h` — 2D slice curves and grid queries
- `alea_raycast.h` — ray tracing
- `alea_mesh.h` — structured rectilinear and adaptive-octree sampling and
  export (Gmsh/VTK)

Key binding sections (organized by C API area):
- **Cell info**: `get_cell`, `get_cell_by_index`, `get_cells` — includes lattice fields (`lat_type`, `lat_pitch`, `lat_fill`, etc.) when `lat_type != 0`
- **CSG simplification**: `simplify_all_cells` — simplifies CSG trees and removes proven-empty cells
- **Primitive data**: `node_primitive_data` — returns type-specific dict for all 21 primitive types
- **BBox tightening**: `tighten_cell_bbox`, `tighten_all_bboxes`, `tighten_cell_bbox_numerical` — interval-arithmetic and numerical fallback
- **Mesh module**: `mesh_export` (one-shot export to file), `mesh_sample` (sample and return data)
