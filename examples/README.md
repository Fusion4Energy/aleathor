# Examples

Choose the task you want to try. Each notebook runs independently; you do not need to follow the numbering in order.

## Explore a model

Start with [02 · Inspect a layered shield](02_loading_and_querying.ipynb) to locate the source, shielding, and water pool. Then choose:

- [06 · Interactive 2D viewer](06_jupyter_viewer.ipynb) to locate and inspect fuel-pin cladding.
- [08 · Interactive 3D viewer](08_render_3d.ipynb) to reveal an off-centre core and find the thinnest side of its shield.
- [10 · Find geometry errors](10_jupyter_geometry_diagnostics.ipynb) to inspect mismatched shielding blocks interactively, or [12 · Plot gaps and overlaps](12_verified_slice_geometry_errors.ipynb) for a static plot of the same defects.

## Build and edit a model

Start with [01 · Build and inspect a fuel pin](01_getting_started.ipynb), then use [03 · Edit a cell material](03_cell_mutation.ipynb) to compare iron and tungsten shielding and [04 · Plot slices](04_visualization.ipynb) to explore a torus in different planes. Use [05 · Geometry recipes](05_geometry_recipes.ipynb) for volumes, mixtures, void generation, and simplification.

## Work with nuclear data

Start with [13 · Material cross sections](13_nuclear_data.ipynb), then [14 · Calculate and explain a photon source](14_material_responses_and_photon_production.ipynb). Notebook 14 uses a mixed neutron flux and ends with optional reaction attribution. Both use the downloaded [ACE data](data/ace/README.md).

## Run a notebook

Install aleathor, select its Python environment as your Jupyter kernel, and run the cells in order. Notebook and viewer support are included in the standard installation.

Run from `examples/`; the nuclear-data notebooks use paths relative to that directory and download missing tables on first use. To use another data library, change `xsdir_path` and the table suffixes in the notebook.

The geometry checks assess only the chosen 2D area. Exterior space inside that area counts as a gap, while material-0 cells count as covered. Read the result status: an unresolved or failed check cannot establish that the area is clean.

## Notebook index

| Notebook | Task |
|---|---|
| `01_getting_started.ipynb` | Build, inspect, and export a finite fuel-pin segment |
| `02_loading_and_querying.ipynb` | Locate shielding layers and materials in an MCNP model |
| `03_cell_mutation.ipynb` | Replace a shield material and compare areal density |
| `04_visualization.ipynb` | Compare horizontal, vertical, and tilted cuts through a torus |
| `05_geometry_recipes.ipynb` | Surface gallery, volumes, mixtures, void generation, and simplification |
| `06_jupyter_viewer.ipynb` | Locate cladding in the 2D viewer and confirm it with a query |
| `08_render_3d.ipynb` | Reveal an off-centre core, inspect its shield, and save a 3D view |
| `10_jupyter_geometry_diagnostics.ipynb` | Find a gap and overlap between shielding blocks |
| `11_lost_particle_analysis.ipynb` | Investigate a lost-particle report at coincident surfaces |
| `12_verified_slice_geometry_errors.ipynb` | Expose mismatched shielding blocks with `errors=True` |
| `13_nuclear_data.ipynb` | Calculate UO2 capture cross sections and a total mean free path |
| `14_material_responses_and_photon_production.ipynb` | Calculate a source under a mixed neutron flux, compare photon windows, and optionally attribute production to reactions |

## Advanced examples

These are independent recipes and detailed analysis workflows. Sampled ray checks describe their rays; use the area-check examples above to assess a full slice area.

| Notebook | Task |
|---|---|
| `07_trace_and_trace_many.ipynb` | Trace single and batched rays through nested geometry |
| `09_coverage_diagnostics.ipynb` | Inspect ownership and coverage along sampled rays |
| `15_advanced_slice_scans.ipynb` | Run bounded slice scans and inspect retained evidence |
| `16_advanced_nuclear_data.ipynb` | Inspect ACE tables, capabilities, yields, responses, and thermal scattering |

Notebook 14 uses NumPy arrays for the core source calculation and an experimental spectrum container only in its optional attribution section. Example grids and fluxes are illustrative; check data completeness and convergence for your application.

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

## Maintaining the examples

The [cheatsheet](cheatsheet.py) is a compact API reference. Private developer notebooks, backups, and checkpoints are not maintained examples.

Run the static notebook checks from the repository root:

```bash
python scripts/check_notebook_examples.py
```

Add `--execute` to run code cells in fresh kernels, and `--kernel <name>` to select an environment. Pass notebook paths to check only those files. By default, the checker does not modify notebooks.

Saved outputs and execution counts are allowed so plots and results can be
viewed on GitHub. Interactive viewers still require a live notebook kernel.
To optionally remove saved outputs, execution metadata, and empty code cells, use:

```bash
python scripts/check_notebook_examples.py --clean
```

This preserves nonempty code and explanatory text. Pass notebook paths to clean
only those files.

Empty code cells are allowed too; neither outputs nor empty cells are required.
Tests and assertions about internal behavior belong in the test suite.

CI prepares nuclear data with `python examples/data/ace/prepare_ci.py`, using
the checksum-pinned neutron and thermal data bundle committed to this repository.
Users and notebook setup use `examples/data/ace/prepare.py` to download only
missing tables. Both scripts verify the same pinned checksums and build the same
local index. CI runs all nuclear notebooks and the real-data photon check;
data preparation requires no network access, and verification errors fail the job. See the
[ACE data instructions](data/ace/README.md) for details.
