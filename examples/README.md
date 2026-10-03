# Notebook examples

The maintained notebooks below are ordered by workflow, not by API module.
Their geometry examples are self-contained or use repository data. Run a
notebook from either the repository root or the `examples/` directory.

## Start here

- Learn the basics with **01**, then explore models with **07** (2-D) or **12** (3-D).
- Find geometry errors with **15** (interactive) or **19** (plots and scripts).
- Use **08**, **09**, and **13** for advanced ray/ownership analysis, not as substitutes for a full-area slice check.
- For nuclear data, start with **06**, then **17** for photon sources or **18** for a prescribed flux applied to a geometry material.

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
| `12_render_3d.ipynb` | 3-D viewer, clipping, material/cell/density filters, buffers, and PNG export | None |
| `13_coverage_diagnostics.ipynb` | Advanced ownership along sampled rays and domain semantics | Repository example model |
| `14_filtering.ipynb` | Declarative `CellCollection` filtering | None |
| `15_jupyter_geometry_diagnostics.ipynb` | Current Geometry check workflow, locations, scope, and evidence | None |
| `16_lost_particle_analysis.ipynb` | MCNP `outp` parsing and focused lost-particle triage | None |
| `17_neutron_to_photon_response.ipynb` | Photon response, prescribed neutron fluxes, and source attribution | Optional `ALEATHOR_XSDIR` and `ALEATHOR_RESPONSE_ZAID` |
| `18_engineering_and_detector_analysis.ipynb` | Cell material responses and local source rates; no detector calculation | Optional `ALEATHOR_XSDIR` and `ALEATHOR_WALL_ZAID` |
| `19_verified_slice_geometry_errors.ipynb` | One-call error plotting, bounded native scans, and retained evidence | None |

Numbering gaps are intentional. The two `10_*` notebooks, `CModel_plots`,
`16_lost_particle_analysis_copy`, `Copy1`, `Untitled`, backups, and Jupyter
checkpoints are local/developer artifacts, not maintained examples. They are
not executed by the example checker.

## Running the examples

Use the environment in which aleathor is installed, select its Jupyter kernel,
and choose **Run All**. Plot and widget results are deliberately not committed;
this avoids stale binary/widget payloads and makes the code itself reviewable.

Notebooks 06, 17, and 18 skip their ACE-dependent sections when no xsdir is
configured. To enable them with your own data:

```bash
export ALEATHOR_XSDIR=/path/to/ace/xsdir
jupyter lab
```

The defaults use `.32c` tables. Set `ALEATHOR_U235_ZAID`,
`ALEATHOR_U238_ZAID`, and `ALEATHOR_O16_ZAID` for notebook 06;
`ALEATHOR_RESPONSE_ZAID` (default `26056.32c`) for 17; and
`ALEATHOR_WALL_ZAID` (default `74184.32c`, a W-184 table) for 18.
`ALEATHOR_THERMAL_ZAID` enables the optional thermal-table section in 06.
Notebook 17 explicitly identifies its experimental spectrum-container import.

Maintainers can run the static notebook contract with:

```bash
python scripts/check_notebook_examples.py
```

Add `--execute` to run every code cell in a fresh kernel. Pass
`--kernel <name>` (or set `ALEATHOR_NOTEBOOK_KERNEL`) to select the environment
explicitly. The checker does not modify the notebooks.

CI runs the maintained notebooks without external nuclear data. To validate
the data-dependent paths locally, configure the variables above and run:

```bash
python scripts/check_notebook_examples.py --execute \
    examples/06_nuclear_data.ipynb \
    examples/17_neutron_to_photon_response.ipynb \
    examples/18_engineering_and_detector_analysis.ipynb
```

A successful run with skipped ACE sections does not validate numerical results
for your data library. Example energy grids, fluxes, and sample counts are
illustrative; check data completeness and convergence for your application.
