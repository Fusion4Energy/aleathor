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
- MCNP, OpenMC, native ALEA XML, and Serpent export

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

- Python >= 3.12
- a C11 compiler
- the platform build tool: `make` on Linux/macOS, Visual Studio Build Tools on
  Windows, or an activated conda compiler environment

NumPy is the only mandatory Python runtime dependency. Install plotting with
`pip install -e ".[plotting]"` or the complete notebook viewer with
`pip install -e ".[notebook]"`.

See [Installation](docs/INSTALLATION.md) for release-wheel instructions and
complete Linux, macOS, Windows MSVC, and conda source-build
instructions.
The `conda-linux-environment.yml`, `conda-macos-environment.yml`, and
`conda-windows-environment.yml` files provide the conda toolchain environments
used by the documentation.

### Build Options

| Variable | Default | Effect |
|----------|---------|--------|
| `PORTABLE` | `1` | When `0`, compile with `-march=native`. Do not distribute wheels built this way. |
| `WINDOWS_CLANG_CL` | `0` | On Windows, when `1`, build with clang-cl instead of Visual Studio compiler discovery. Requires the Windows SDK and MSVC C++ headers/libraries; see [Installation](docs/INSTALLATION.md#windows-with-clang-cl). |

At runtime, `ALEA_NUM_THREADS` sets the process worker limit. It can also be
configured before the first parallel operation with
`aleathor.set_parallel_threads(n)`; zero restores hardware detection. A
per-operation `workers` argument limits active participants and scratch for that
operation but does not resize the persistent native team.

Example:

```bash
PORTABLE=0 pip install -e .
```

For a source build from an unpacked GitHub Release source archive:

```bash
PORTABLE=0 python -m pip install --no-cache-dir .
```

## Examples

Start with **01** for the basics. For geometry errors, use **15** for the
interactive viewer or **19** for plots and scripted checks.

| Notebook | Focus |
| --- | --- |
| [01 · Getting started](examples/01_getting_started.ipynb) | Build, query, plot, and export a model |
| [02 · Loading and querying](examples/02_loading_and_querying.ipynb) | Load MCNP models and inspect cells and materials |
| [03 · Cell mutation](examples/03_cell_mutation.ipynb) | Edit cells, materials, and universe fills |
| [04 · Visualization](examples/04_visualization.ipynb) | Slice plots, arbitrary planes, and ray paths |
| [05 · Advanced features](examples/05_advanced.ipynb) | Volumes, mixtures, void generation, and simplification |
| [06 · Nuclear data](examples/06_nuclear_data.ipynb) | Inspect ACE tables and material response curves |
| [07 · Jupyter viewer](examples/07_jupyter_viewer.ipynb) | Explore geometry in the interactive 2-D viewer |
| [08 · Ray tracing](examples/08_trace_and_trace_many.ipynb) | Single and batched rays through nested geometry |
| [09 · Ray-slice plots](examples/09_plot_ray_slice.ipynb) | Ray-based rendering and sampled diagnostics |
| [12 · 3-D viewer and rendering](examples/12_render_3d.ipynb) | Camera controls, clipping, visibility filters, and PNG export |
| [13 · Advanced ray coverage](examples/13_coverage_diagnostics.ipynb) | Ownership along sampled rays and required-domain policies |
| [14 · Filtering](examples/14_filtering.ipynb) | Select cells by properties and predicates |
| [15 · Interactive geometry checks](examples/15_jupyter_geometry_diagnostics.ipynb) | Check an area, navigate error locations, and inspect evidence |
| [16 · Lost-particle analysis](examples/16_lost_particle_analysis.ipynb) | Parse and investigate MCNP lost-particle reports |
| [17 · Neutron-to-photon response](examples/17_neutron_to_photon_response.ipynb) | Photon sources under prescribed fluxes and source attribution |
| [18 · Material response rates](examples/18_engineering_and_detector_analysis.ipynb) | Apply a local neutron flux to a cell's material; no detector calculation |
| [19 · Verified slice errors](examples/19_verified_slice_geometry_errors.ipynb) | `model.plot(errors=True)`, bounded scans, and classification evidence |

Install `.[notebook]` to run the notebook viewers. Notebooks **06**, **17**, and
**18** use optional external nuclear data and skip those sections when no
xsdir is configured. See the [examples guide](examples/README.md) for data
settings, execution instructions, and distributed examples, or the
[cheatsheet](examples/cheatsheet.py) for a compact API reference.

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
`ray_rows` for their height. For 3D, use `width` and `height` for the
rendered pixel resolution. The 3D notebook viewport stays 640×480 display
pixels; the image fits inside it without stretching.
PNG export keeps the scene at the rendered resolution and adds a 120-pixel
axis-marker margin on the right.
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
view. The world-axis marker sits to the right of the scene and follows the
rendered camera. **Save PNG** places it in a right-side margin, preserving the
scene pixels. The same facade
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
model.save("out.alea.xml")
```

Native ALEA XML stores cell settings inside a `<parameters>` container, with
named elements such as `<temperature value="600" units="K" />` and
`<importance particle="neutron" value="1" />`. Earlier ALEA XML files with
direct `<importance>` children, generic `<parameter name="...">` entries, or a
cell `temperature` attribute must be migrated to this format. See the
[native format specification](csrc/libalea/docs/ALEA_XML_FORMAT.md) for the
supported settings and MCNP mappings.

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

### MPI cluster build (experimental)

Build from source with `USE_MPI=1 python setup.py build_ext --inplace` and an
MPI compiler wrapper (`MPICC=mpicc` by default). Ordinary builds do not link
MPI. A cluster script must run on every participating MPI rank, for example
`mpiexec -n 2 python script.py`. The `mpi4py` package is needed only when
passing a custom communicator to `ClusterSession`.

```python
from aleathor import cluster

cluster.initialize()
try:
    with cluster.ClusterSession() as session:
        model = session.read_mcnp("model.i" if session.is_root else None)
        # Choose a sphere enclosing all finite placements in your model.
        result = session.estimate_volumes(
            model, max_rays=100000, center=(0, 0, 0), radius=500)
        image = session.render_3d(model, width=640, height=480)
        validation = session.validate_geometry(model, ray_count=10000)
        if session.is_root:
            print(result)
            print(image["rgb"].shape, len(validation.errors))
finally:
    cluster.finalize()
```

Every member of a session must enter its operations and close it in matching
order. The input is read by the group root and parsed on each rank, so each
rank stores the complete model. Close sessions before finalizing the runtime.
MPI calls must occur on the thread that initialized the cluster runtime.
Volume results are returned on every rank; rendering and validation results
are returned on the group root. The initial cluster renderer accepts width,
height, eye, target, up, and custom colors; the remaining serial render controls
will follow.

## License

aleathor is licensed under EUPL-1.2. Distributions bundle the libalea engine
and its pyalea bindings, which are licensed separately under MPL-2.0. Both
license texts are included in source and binary distributions.
