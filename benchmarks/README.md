# Performance benchmarks

`benchmark_cell_simplification.py` measures large associative intersections,
multi-branch union coverage, deterministic worker scaling, and a deliberately
inconclusive coincident-boundary proof. It also measures a 32-cell,
four-universe native batch to expose outer-cell parallel scaling. It uses dry
runs, so repeated samples do not mutate the benchmark geometry.

Run the maintained geometry-rendering benchmark locally with:

```bash
uv run python benchmarks/benchmark_rendering.py
```

It reports median, minimum, and maximum time for C slice-grid sampling,
Matplotlib filled rendering, viewer rendering, and 3D mesh sampling. The
benchmark creates its geometry internally, needs no external data, and uses
the non-interactive Matplotlib backend.

To establish a baseline on a dedicated machine:

```bash
uv run python benchmarks/benchmark_rendering.py \
  --repeats 10 --write-baseline benchmarks/baseline.json
```

Compare a later run against it and fail above the default 25% regression:

```bash
uv run python benchmarks/benchmark_rendering.py \
  --baseline benchmarks/baseline.json --max-regression 1.25
```

Do not compare timings across developer laptops or hosted CI runners: CPU
model, thread count, BLAS/OpenMP configuration, and thermal state make such
thresholds noisy. Commit or enforce a baseline only on a pinned performance
runner. Cross-section plotting is intentionally excluded from this default
suite because it requires a representative licensed ACE library; add a
separate data-pinned benchmark when that dataset is available in CI.

## Parallel void generation

Compare serial and bounded OpenMP octree classification on a deterministic
array of solid spheres:

```bash
PYTHONPATH=src python benchmarks/benchmark_void_generation.py \
  --cells 27 --depth 6 --workers 4 --repeats 3
```

The benchmark drops each uncommitted `VoidResult` between repetitions so the
transactional CSG additions are rolled back. It verifies exact box ordering
between serial and parallel runs and prints the selected-worker statistics.
Build AleaTHOR with `USE_OPENMP=1` before testing more than one worker.

## Large-model geometry diagnostics

Use the opt-in diagnostic benchmark for a representative MCNP deck. It reports
load and grid stages separately, including peak RSS and diagnostic-array sizes.
It does not use the viewer, so it is the reproducible starting point when a
surface-label or error-overlay action is suspected of consuming too much memory.

```bash
PYTHONPATH=src python benchmarks/benchmark_geometry_diagnostics.py \
  /path/to/model.i --axis z --value 60 \
  --bounds -10 1700 -700 700 --resolution 1000 \
  --modes none fast --include-surface-labels \
  --output /tmp/geometry-diagnostics.json
```

For a large model, `--surface-label-method curves` still selects the bounded
sparse path when a rendered boundary grid is available; the report's
`surface_labels.cache_keys` makes that choice observable.

The analytical slice validator is intentionally excluded by default because it
constructs and samples analytical curves. Run it only as an explicit deep scan
with bounded findings and crossings:

```bash
PYTHONPATH=src python benchmarks/benchmark_geometry_diagnostics.py \
  /path/to/model.i --axis z --value 60 \
  --bounds -10 1700 -700 700 --resolution 1000 \
  --include-slice-validator --max-errors 12 --max-crossings 5000
```

## MCNP lost-particle analysis

Use the opt-in lost-particle benchmark with a representative model and MCNP
`outp`. It prepares query caches before the measured repetitions, compares
complete reports across worker configurations, and reports median, minimum,
and maximum warm-analysis times.

```bash
PYTHONPATH=src python benchmarks/benchmark_mcnp_lost_particles.py \
  /path/to/model.i /path/to/outp --workers 1 4 --repeats 3 \
  --output /tmp/lost-particle-benchmark.json
```

Build AleaTHOR with `USE_OPENMP=1` before comparing multiple workers. As with
the rendering benchmark, compare timings only on the same machine and build.

## Ray-slice scheduling comparison

`benchmark_ray_slice.py` measures warmed compact ray slices on a supplied model.
It sets the requested worker count before loading either native backend and
checks every returned array for repeatability. Use `--output static.json` with
an older build, then `--baseline static.json` with the candidate build to check
matching arrays and report time ratios:

```bash
python benchmarks/benchmark_ray_slice.py MODEL.i --workers 4 --rays 64 256 1024 --output static.json
python benchmarks/benchmark_ray_slice.py MODEL.i --workers 4 --rays 64 256 1024 --baseline static.json
```

Select the builds through their Python environments or `PYTHONPATH`. The script
does not change production scheduling. Repeat for 1, 2 and 4 workers and several
slice positions (`--axis`, `--position`, `--bounds`). Use `--include-paths` to
exercise full-path retention. Model loading and output hashing are not timed.
For small differences, alternate build order and control background activity.

## Viewer pipeline scaling

Use `benchmark_viewer_pipeline.py` to separate native scaling from serial Python
publication work. Every worker count runs in a fresh process so OpenMP or
TinyPar reads the requested limit before initializing its pool:

```bash
python benchmarks/benchmark_viewer_pipeline.py \
  --workers 1 2 4 8 --resolution 1000 --repeats 5
```

On HPC, supply the actual model and worker counts:

```bash
python benchmarks/benchmark_viewer_pipeline.py --model MODEL.i \
  --workers 8 56 --resolution 1000 --repeats 5 \
  --output /tmp/viewer-pipeline.json
```

`pipeline` includes rendering and Python/Bokeh source preparation.
`precomputed_publication` reuses the last result and estimates the local serial
floor. Network transfer and browser paint require the live profiler described in
the main README; they are deliberately not inferred from subprocess timings.
