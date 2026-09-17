# Notebook examples

The notebooks are ordered by workflow, not by API module. Every geometry
notebook is self-contained or uses data committed to this repository. Run a
notebook from either the repository root or the `examples/` directory.

For an MPI example, install from source with an MPI compiler available and run
from the repository root:

```bash
USE_MPI=1 python -m pip install -e .
mpiexec -n 4 python examples/cluster_volumes.py \
    --rays 10000 --radius 10 tests/data/sphere_simple.inp
```

Each rank runs the script. Rank zero reads the input file, all ranks estimate
volumes, and rank zero prints the result. The example also accepts `--format`,
`--center`, `--batch`, `--workers`, `--seed`, `--target-rel-error`, `--csv`, and
`-o`/`--output`, like libalea's C `cluster_volumes` example. The sampling
sphere must contain every finite instance being estimated. The default
`MPI_COMM_WORLD` session does not require `mpi4py`. Build and launch with the
same MPI implementation.

For a distributed 3D render, run:

```bash
mpiexec -n 4 python examples/cluster_render.py \
    tests/data/sphere_simple.inp sphere.png 640 480
```

The same script can run within a Slurm allocation using `srun --mpi=pmix -n 4`
when the site's MPI and Slurm PMIx installations are compatible. Use `--eye`,
`--target`, and `--up` to set the camera; only rank zero saves the PNG.

| Notebook | Focus | External data |
|---|---|---|
| `01_getting_started.ipynb` | Build, query, plot, and export a model | None |
| `02_loading_and_querying.ipynb` | Load MCNP, inspect collections, and filter cells | Repository test model |
| `03_cell_mutation.ipynb` | Live cell/material mutation and a parameter study | None |
| `04_visualization.ipynb` | Axis-aligned and arbitrary slices, views, and traces | None |
| `05_advanced.ipynb` | Surfaces, volume estimates, mixtures, configuration, and voids | None |
| `06_nuclear_data.ipynb` | ACE table selection, capabilities, fission yields, material responses, thermal scattering, and temperature handling | Optional `ALEATHOR_XSDIR`; optional thermal table |
| `07_jupyter_viewer.ipynb` | Interactive Panel/Bokeh slice viewer | None |
| `08_trace_and_trace_many.ipynb` | Hierarchical single and batched ray tracing | None |
| `09_plot_ray_slice.ipynb` | Ray-traced slices and error overlays | Repository example model |
| `12_render_3d.ipynb` | Native CPU rendering and auxiliary image buffers | None |
| `13_coverage_diagnostics.ipynb` | Exact ownership and coverage-domain semantics | None |
| `14_filtering.ipynb` | Declarative `CellCollection` filtering | None |
| `15_jupyter_geometry_diagnostics.ipynb` | Guided, certifiable 2-D geometry checks | None |
| `16_lost_particle_analysis.ipynb` | MCNP `outp` parsing and focused lost-particle triage | None |
| `17_neutron_to_photon_response.ipynb` | Gamma-window responses, ranked reaction contributors, and prompt photon sources from local neutron flux | Optional `ALEATHOR_XSDIR` |
| `18_engineering_and_detector_analysis.ipynb` | Macroscopic cross sections and photon production folded with plain NumPy flux arrays (thermal, slowing down, and D–T peak); experimental cross-section helper | Local nuclear-data xsdir; optional differential-flux CSV |

The missing numbers 10 and 11 are intentional. Those files were developer
scratch notebooks: one duplicated the plotting and rendering tutorials using
local production files, while the other demonstrated the private `model._sys`
interface. Public workflows now live in notebooks 08, 09, 12, and 13.

## Running the examples

Use the environment in which aleathor is installed, select its Jupyter kernel,
and choose **Run All**. Plot and widget results are deliberately not committed;
this avoids stale binary/widget payloads and makes the code itself reviewable.

The nuclear-data notebook is safe to run without an ACE installation. To enable
its dataset-dependent sections:

```bash
export ALEATHOR_XSDIR=/path/to/ace/xsdir
jupyter lab
```

If the library uses a suffix other than `.80c`, also set
`ALEATHOR_U235_ZAID`, `ALEATHOR_U238_ZAID`, and `ALEATHOR_O16_ZAID`.

Maintainers can run the static notebook contract with:

```bash
python scripts/check_notebook_examples.py
```

Add `--execute` to run every code cell in a fresh kernel. The execution check
uses the installed `python3` Jupyter kernel and does not modify the notebooks.
