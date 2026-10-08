# aleathor

aleathor is a Python package for inspecting, debugging, and converting CSG
geometry models used in particle transport workflows.The library can load a geometry from MCNP/OpenMC input files,
query cells and materials, trace rays, inspect universe paths, plot slices, and
export the model when needed.


## Installation

Install aleathor with pip:

```bash
pip install aleathor
```

Python >= 3.12 is required. Plotting, the interactive viewer, and notebook
support are included in the standard installation.

Native worker threads are provided by libalea's bundled tinypar backend,
so no separate parallel runtime is required. For developer installation,
see [Install from source](#install-from-source-for-developers).

`ALEA_NUM_THREADS` sets the process worker limit. It can also be
configured before the first parallel operation with
`aleathor.set_parallel_threads(n)`; zero restores hardware detection. A
per-operation `workers` argument limits active participants and scratch for that
operation but does not resize the persistent native team.

## Examples

Start with **01** for the basics. For geometry errors, use **13** for the
interactive viewer or **16** for plots and scripted checks.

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
| [10 · 3-D viewer and rendering](examples/10_render_3d.ipynb) | Camera controls, clipping, visibility filters, and PNG export |
| [11 · Advanced ray coverage](examples/11_coverage_diagnostics.ipynb) | Ownership along sampled rays and required-domain policies |
| [12 · Filtering](examples/12_filtering.ipynb) | Select cells by properties and predicates |
| [13 · Interactive geometry checks](examples/13_jupyter_geometry_diagnostics.ipynb) | Check an area, navigate error locations, and inspect evidence |
| [14 · Lost-particle analysis](examples/14_lost_particle_analysis.ipynb) | Parse and investigate MCNP lost-particle reports |
| [15 · Material responses and photon production](examples/15_material_responses_and_photon_production.ipynb) | Cell material rates, photon-energy windows, neutron spectra, and reaction attribution |
| [16 · Verified slice errors](examples/16_verified_slice_geometry_errors.ipynb) | `model.plot(errors=True)`, bounded scans, and classification evidence |

Notebooks **06** and **15** use the included [ACE data](examples/data/ace/README.md).
See the [examples guide](examples/README.md) for data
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

Pan and zoom to frame the slice; use **Geometry issues** to check gaps and
overlaps. See the [2D viewer notebook](examples/07_jupyter_viewer.ipynb) and
[geometry investigation guide](docs/GEOMETRY_INVESTIGATION.md) for details.

Open the interactive 3D viewer:

```python
view = ath.viewer3d(model, width=640, height=480)
view.show()
```

Set `width` and `height` to control render resolution. See the
[3D viewer notebook](examples/10_render_3d.ipynb) for camera controls,
clipping, visibility filters, and PNG export.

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


## Install from source (for developers)

Clone the [F4E repository](https://github.com/Fusion4Energy/aleathor) with its
submodules and install an editable development environment:

```bash
git clone --recurse-submodules https://github.com/Fusion4Energy/aleathor.git
cd aleathor
pip install -e ".[dev]"
```

Source builds require Python >= 3.12, a C11 compiler, and the platform build
tool: `make` on Linux/macOS, Visual Studio Build Tools on Windows, or an
activated conda compiler environment.

See [Installation](docs/INSTALLATION.md) for complete Linux, macOS, Windows
MSVC, and conda source-build instructions. The `conda-linux-environment.yml`,
`conda-macos-environment.yml`, and `conda-windows-environment.yml` files provide
the conda toolchain environments used by the documentation.

### Build Options

| Variable | Default | Effect |
|----------|---------|--------|
| `PORTABLE` | `1` | When `0`, compile with `-march=native`. Do not distribute wheels built this way. |
| `WINDOWS_CLANG_CL` | `0` | On Windows, when `1`, build with clang-cl instead of Visual Studio compiler discovery. Requires the Windows SDK and MSVC C++ headers/libraries; see [Installation](docs/INSTALLATION.md#windows-with-clang-cl). |

For example, to build for the local CPU:

```bash
PORTABLE=0 pip install -e ".[dev]"
```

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
