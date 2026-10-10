# Notebook examples

The maintained notebooks below are ordered by workflow, not by API module.
Their geometry examples are self-contained or use repository data. Run
notebooks from the `examples/` directory; notebook 15 uses paths relative to it.

## Start here

- Learn the basics with **01**, then explore models with **07** (2-D) or **10** (3-D).
- Find geometry errors with **13** (interactive) or **16** (plots and scripts).
- Use **08**, **09**, and **11** for advanced ray/ownership analysis, not as substitutes for a full-area slice check.
- For nuclear data, start with **06**, then **15** for macroscopic cross sections, photon sources, and reaction attribution under a prescribed neutron flux.

`model.plot(..., errors=True)` draws confirmed error boundaries as red dotted
lines. Both this plot and the viewer's default **Check area** require cell
coverage inside the displayed rectangle. Exterior space inside it counts as a
gap; material-0 cells count as covered. A failed or unresolved check is not a
clean verdict, and a 2-D result does not certify the entire 3-D model.

## Distributed examples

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

## Notebook index

| Notebook | Focus | Data |
|---|---|---|
| `01_getting_started.ipynb` | Build, query, plot, and export a model | None |
| `02_loading_and_querying.ipynb` | Load MCNP, inspect collections, and filter cells | Repository test model |
| `03_cell_mutation.ipynb` | Live cell/material mutation and a parameter study | None |
| `04_visualization.ipynb` | Axis-aligned and arbitrary slices, views, and traces | None |
| `05_advanced.ipynb` | Surfaces, volume estimates, mixtures, configuration, and voids | None |
| `06_nuclear_data.ipynb` | ACE table selection, capabilities, fission yields, material responses, thermal scattering, and temperature handling | Included ACE tables; optional external thermal table |
| `07_jupyter_viewer.ipynb` | Interactive Panel/Bokeh slice viewer | None |
| `08_trace_and_trace_many.ipynb` | Hierarchical single and batched ray tracing | None |
| `09_plot_ray_slice.ipynb` | Ray-traced slices and error overlays | Repository example model |
| `10_render_3d.ipynb` | 3-D viewer, clipping, material/cell/density filters, buffers, and PNG export | None |
| `11_coverage_diagnostics.ipynb` | Advanced ownership along sampled rays and domain semantics | Repository example model |
| `12_filtering.ipynb` | Declarative `CellCollection` filtering | None |
| `13_jupyter_geometry_diagnostics.ipynb` | Current Geometry check workflow, locations, scope, and evidence | None |
| `14_lost_particle_analysis.ipynb` | MCNP `outp` parsing and focused lost-particle triage | None |
| `15_material_responses_and_photon_production.ipynb` | Tungsten model cell's macroscopic cross sections, photon matrix, mixed neutron flux, and reaction attribution | Included ACE tables |
| `16_verified_slice_geometry_errors.ipynb` | One-call error plotting, bounded native scans, and retained evidence | None |

The maintained sequence runs from 01 to 16. Private developer notebooks and
scripts stay in the ignored `.local-only/` directory. Copies, untitled notebooks,
backups, and Jupyter checkpoints are not maintained examples and are not
executed by the example checker.

## Running the examples

Use the environment in which aleathor is installed, select its Jupyter kernel,
and choose **Run All**. Plot and widget results are deliberately not committed;
this avoids stale binary/widget payloads and makes the code itself reviewable.

Notebooks 06 and 15 automatically use the five FENDL-3.2c tables in
[`data/ace`](data/ace/README.md), unpacking the compressed files on first use.
Notebook 15 keeps its settings directly in the first code cell: edit `xsdir_path`
to use another library, and `library` to select its table suffix. The example starts
with a tungsten spherical-shell model at 19.25 g/cm³ and resolves its material
with `wall_cell.nuclear()`. It uses that material, one neutron grid, photon grid,
selected photon window, and mixed neutron flux throughout. Flux fractions and
matrix colour limits are also set in that cell.

For notebook 06, use environment variables to select your own data instead:

```bash
export ALEATHOR_XSDIR=/path/to/ace/xsdir
jupyter lab
```

The defaults use `.32c` tables. Set `ALEATHOR_U235_ZAID`,
`ALEATHOR_U238_ZAID`, and `ALEATHOR_O16_ZAID` for notebook 06.
`ALEATHOR_THERMAL_ZAID` enables the optional thermal-table section in 06
when using an external xsdir containing that table. The included subset has
no thermal tables or additional temperatures. Notebook 06 skips ACE sections
if data are missing; notebook 15 requires its selected data.
Notebook 15 identifies the experimental spectrum-container import used for attribution.

Maintainers can run the static notebook contract with:

```bash
python scripts/check_notebook_examples.py
```

Add `--execute` to run every code cell in a fresh kernel. Pass
`--kernel <name>` (or set `ALEATHOR_NOTEBOOK_KERNEL`) to select the environment
explicitly. The checker does not modify the notebooks.

CI uses the included ACE data. To run the nuclear notebooks locally with the
included data or your configured override:

```bash
python scripts/check_notebook_examples.py --execute \
    examples/06_nuclear_data.ipynb \
    examples/15_material_responses_and_photon_production.ipynb
```

A successful run with skipped ACE sections does not validate numerical results
for your data library. Example energy grids, fluxes, and sample counts are
illustrative; check data completeness and convergence for your application.
