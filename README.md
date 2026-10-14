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

Choose a starting point:

- **Explore a model:** [load and query](examples/02_loading_and_querying.ipynb), then open the [2D viewer](examples/06_jupyter_viewer.ipynb) or [3D viewer](examples/08_render_3d.ipynb).
- **Build and edit a model:** [getting started](examples/01_getting_started.ipynb), then [replace a cell material](examples/03_cell_mutation.ipynb).
- **Work with nuclear data:** [material cross sections](examples/13_nuclear_data.ipynb), then [calculate a photon source](examples/14_material_responses_and_photon_production.ipynb).

For geometry errors, use the [interactive check](examples/10_jupyter_geometry_diagnostics.ipynb) or [plot gaps and overlaps](examples/12_verified_slice_geometry_errors.ipynb).

The [examples guide](examples/README.md) includes running instructions, the full index, and advanced workflows.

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

Pan and zoom to frame the slice; use **Geometry check** to check gaps and
overlaps. **Check area** processes parallel batches, using all available native
threads by default within the scratch-memory budget. Pause takes effect after
the current batch; completed pages are retained
for resume. The worker and memory caps are in **More → Advanced diagnostic safety
caps**; a worker cap of `0` uses all available threads, and `1` forces serial
execution. Checking quality does not limit worker count. See the
[2D viewer notebook](examples/06_jupyter_viewer.ipynb) and
[geometry investigation guide](docs/GEOMETRY_INVESTIGATION.md) for details.

Open the interactive 3D viewer:

```python
view = ath.viewer3d(model, width=640, height=480)
view.show()
```

Set `width` and `height` to control render resolution. See the
[3D viewer notebook](examples/08_render_3d.ipynb) for camera controls,
clipping, visibility filters, and PNG export.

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
