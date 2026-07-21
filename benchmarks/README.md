# Performance benchmarks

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
