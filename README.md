# aleathor

aleathor is a Python package for inspecting, debugging, and converting CSG
geometry models used in particle transport workflows.

The library is aimed at existing MCNP/OpenMC-style models: load a geometry,
query cells and materials, trace rays, inspect universe paths, plot slices, and
export or sample the model when needed.

aleathor is currently alpha software. Use it with independent checks before
relying on conversion or analysis results in production work.

## Status

Current capabilities include:

- MCNP input loading
- OpenMC XML loading, currently alpha
- point queries with `cell_at()`
- nested universe path queries with `cell_path_at()`
- ray tracing through cells and materials
- 2-D slice plotting
- temperature-aware ACE materials, neutron-to-photon response matrices, and prompt-source folding
- experimental spectrum-folded reaction rates, heating, attribution, material comparisons, and detector responses under `aleathor.experimental`
- MCNP, OpenMC, and Serpent export

See [Current Status](docs/STATUS.md) for the detailed state of the codebase.

## Installation

Windows users can install prebuilt release wheels for Python 3.12, 3.13, and
3.14. Native worker threads are provided by libalea's bundled tinypar backend,
so no separate parallel runtime is required.

For source installs, clone with submodules:

```bash
git clone --recurse-submodules https://github.com/giovanni-mariano/aleathor.git
cd aleathor
pip install -e .
```

Requirements:

- Python >= 3.10
- a C11 compiler
- the platform build tool: `make` on Linux/macOS, Visual Studio Build Tools on
  Windows, or an activated conda compiler environment

`matplotlib` and `numpy` are installed as package dependencies.

See [Installation](docs/INSTALLATION.md) for release-wheel instructions and
complete Linux, macOS, Windows MSVC, and conda/no-admin source-build
instructions.
The `conda-linux-environment.yml`, `conda-macos-environment.yml`, and
`conda-windows-environment.yml` files provide the conda toolchain environments
used by the documentation.

### Build Options

| Variable | Default | Effect |
|----------|---------|--------|
| `PORTABLE` | `1` | When `0`, compile with `-march=native`. Do not distribute wheels built this way. |
| `CONDA_CLANG` | `0` | On Windows, when `1`, build with an activated conda clang-cl toolchain instead of Visual Studio discovery. |

At runtime, `ALEA_NUM_THREADS` sets the process worker limit. It can also be
configured before the first parallel operation with
`aleathor.set_parallel_threads(n)`; zero restores hardware detection. A
per-operation `workers` argument limits active participants and scratch for that
operation but does not resize the persistent native team.

Example:

```bash
PORTABLE=0 pip install -e .
```

For a source build from PyPI:

```bash
PORTABLE=0 pip install --no-binary aleathor aleathor
```

## Quick Start

```python
import aleathor as ath

model = ath.load("model.inp")

print(model)
print(f"cells: {len(model.cells)}")
print(f"surfaces: {len(model.surfaces)}")

cell = model.cell_at(0.0, 0.0, 0.0)
if cell is not None:
    print(cell)
```

Trace a ray:

```python
trace = model.trace(start=(-100.0, 0.0, 0.0), end=(100.0, 0.0, 0.0))

for segment in trace:
    print(segment.cell, segment.length, segment.material)
```

Plot a slice:

```python
model.plot(axis="z", value=0.0, bounds=(-100, 100, -100, 100), color_by="material")
```

Open the interactive 2D viewer with a world-space center and an in-plane
width/height extent:

```python
view = ath.viewer(
    model,
    axis="z",
    center=(100.0, 200.0, 300.0),
    extent=(40.0, 20.0),
)
view.show()
```

The Canvas viewer owns an independent copy of the full viewer workflow rather
than adapting the Bokeh plot. It currently presents the same control rail,
plane modes, rendering and filtering options, label controls, point collection,
named views, configuration/export controls, status area, and searchable,
paginated legend. These files live under `viewer_js` so the implementation can
replace the Bokeh frontend without retaining a permanent compatibility layer.

Geometry-diagnostic controls and their session workflow are present, while the
specialized diagnostic markers, boundaries, evidence and component overlays
are still being ported to typed Canvas layers. Until those layers land, running
a diagnostic produces the textual workspace but not full plot-overlay parity.

The experimental Canvas viewer has a separate entry point and leaves the
Panel/Bokeh viewer unchanged:

```python
view = ath.viewer_js(model, axis="z", value=0, bounds=(-10, 10, -10, 10))
view.show()
```

Its plot area is implemented in vanilla JavaScript. Canvas draws the raster,
axes, adaptive ticks, grid, labels, selection and coordinate tooltip. Drag to
pan, select **Box zoom** (or hold Shift while dragging), use the mouse wheel to
zoom, and click to inspect exact geometry ownership. Browser-owned Back/Forward
history transforms the last completed frame immediately. **Responsive / HiDPI
canvas** is intentionally opt-in: it resizes the backing buffer for the browser
device-pixel ratio and requests a matching native render. **Save PNG** captures
the complete displayed Canvas, including axes and overlays.

The Canvas always uses an equal physical scale on its two slice axes: one
centimetre along X/U occupies the same screen distance as one centimetre along
Y/V. If the plot and requested view have different aspect ratios, the viewer
expands one visible axis around the same center instead of stretching geometry.

Contours remain native vectors and are transferred as compact float32 segment
columns. The browser caches them as a `Path2D`, avoiding the broken or dotted
lines that can result from baking one-pixel contours into the sampled raster.
The **Stop** action clears queued work and requests libalea's cooperative native
interrupt; cancellation latency is bounded by the next interrupt check and the
interrupt currently applies process-wide. Fullscreen is dispatched directly
from the browser click because the Fullscreen API requires user activation.

Call `view.enable_performance_profiling()` before displaying the component to
record Canvas frame publication, browser paint, and final-interaction latency;
retrieve the measurements with `view.performance_profile()`.

Coordinate-plane axes display real X/Y/Z values. Arbitrary-plane axes display
U/V offsets from the current view center, including in PNG exports. Picking
still reports world XYZ, and the legacy `bounds=(u_min, u_max, v_min, v_max)`
input remains in stable plane-local coordinates referenced to the plane origin.
The plane controls separate world slice position or origin/rotation pivot from
view framing. Pan or use **Center view here** to frame the slice. The visible
**View center** fields use the two in-plane world coordinates for coordinate
slices, or U/V measured from the plane origin for other planes. Changing framing
does not move the plane or pivot.
The Display controls fill the available horizontal space by default; choose
**Fixed width** there to set the on-screen plot width in pixels. Its height
continues to follow the slice aspect ratio.
Fullscreen uses the available width and scrolls vertically, keeping the plot's
aspect ratio and placing selection, legend, and diagnostics below the viewer.
It preserves the committed center/extent and resamples at the settled canvas
resolution (including display pixel density), without editing view history or
the configured sampling fields. The previous image stays visible while rendering;
rapid pan and zoom input is coalesced so the latest completed gesture is rendered
after any work already in flight.
Exiting fullscreen restores the selected normal display width mode.

To diagnose interaction latency, enable the bounded viewer profiler before
displaying the component:

```python
view.enable_performance_profiling()
view.show()
# Pan or zoom, then inspect or save this JSON-safe dictionary.
profile = view.performance_profile()
```

The report separates native sampling, coloring, contours and labels from queue
waiting, document dispatch, Python frontend preparation, and browser paint.
`browser_interaction` is measured entirely with the browser clock from gesture
start through the painted matching result. Profiling is disabled by default.

The 2D viewer's **Geometry issues** workspace retains checks while navigating
between slices. Finding focus and context actions resample the requested local
bounds, and local verification creates a linked child check without redefining
the parent's checked area. Manual review labels remain separate from computed
evidence. Compact investigation JSON files preserve check history and open as
read-only evidence when the loaded model cannot be strongly matched.
Related boundary evidence is presented with the actual after-side owners and
keeps occurrence-aware groups and individual samples available for navigation;
internal missing-cell sentinels are not presented as real cells. The compact
plot explanation uses A / boundary / B roles, while raw occurrence and native
tile details remain in the evidence tab. Full 2D verification continues across
bounded native batches after one explicit start and can be paused without
discarding completed evidence. Selecting another finding while a batch runs
queues its context render for the next safe boundary.

Open the lightweight Panel 3D viewer in a notebook:

```python
view = ath.viewer3d(model, width=640, height=480)
view.show()
```

Viewer rendering uses the requested resolution without a `max_pixels` cap.
For 2D grid rendering, use `pixel_size`; ray slices use its width and
`ray_rows` for their height. For 3D, use `width` and `height`.
Older saved 2D views still load, but their `max_pixels` field is ignored.
The 3D renderer follows the geometry hierarchy to visible cells and has no
`universe_depth` option. Diagnostic scan budgets are configured separately.

The 3D viewer can retain a world-space half-space with a clipping plane:

```python
clip = ath.ClipPlane(
    point=(0.0, 0.0, 0.0),
    normal=(1.0, 0.0, 0.0),
    keep="positive",
)
view = ath.viewer3d(model, clip_planes=(clip,))
view.show()
```

Up to 16 clip planes may be supplied. Use `clip_mode="and"` to retain their
intersection (the default), or `clip_mode="or"` to retain their union. The
Panel viewer can add, remove and edit all configured planes.

Material and resolved-cell visibility filters are available programmatically
and in the Panel viewer. For example,
`material_filter_mode="exclude", material_ids=(2, 7)` hides those materials;
`cell_filter_mode="include", cell_ids=(10, 20)` shows only those resolved
cells. Hidden geometry does not cast shadows.

The 3D viewer displays frames from the native exact-CSG ray renderer directly
in a Panel image pane; it does not use a Bokeh plot or tessellate the geometry.
Use the camera fields and **Fit model** / **Render** controls to update the
view. The lower-right world-axis marker follows the rendered camera, and
**Save PNG** downloads the displayed frame with that marker. The same facade
can be used without a UI through `view.render()`.

Get raw slice data:

```python
grid = model.slice.grid(
    axis="z",
    value=0.0,
    bounds=(-100, 100, -100, 100),
    resolution=(300, 300),
)
```

## API Shape

`Model` owns the geometry. The common API stays on `Model`:

```python
model.cells
model.materials
model.surfaces

model.add_cell(...)
model.add_material(...)
model.cell_at(x, y, z)
model.cell_path_at(x, y, z)
model.trace(...)
model.plot(...)
model.save("out.inp")
```


Cells and materials are live views into the model. Mutating them updates the
backend model immediately:

```python
cell = model.cells[10]
cell.material = 2
cell.fill = 5
cell.fill = None

mat = model.get_material(1)
mat.density = 10.5
mat.add_nuclide(92235, 0.04)
```

Surfaces created in Python are immutable geometry definitions.

## Documentation

Local documentation files:

- [Tutorial](docs/TUTORIAL.md)
- [Concepts](docs/CONCEPTS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [API Reference](docs/API.md)
- [Current Status](docs/STATUS.md)


## Development Note

This package was developed with support from AI tools.
