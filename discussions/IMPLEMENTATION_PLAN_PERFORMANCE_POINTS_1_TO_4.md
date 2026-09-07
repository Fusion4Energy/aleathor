# Implementation plan: performance review points 1–4

Date: 2026-09-07

## Implementation status

The planned first-stage implementation is complete on both backends:

| Point | Main | TinyPar | Status |
| --- | --- | --- | --- |
| 1. Effective display target | Aleathor `005c972` | Aleathor `9805715` | Complete |
| 2. Monotonic validation sweep | libalea `195ef3d` | libalea `0d6b703` | Stage 2A complete; the optional ordered-boundary merge remains future work |
| 3. Incremental adaptive coverage | libalea `ac5ca65` | libalea `9c95bd1` | Complete |
| 4. Deterministic validator batches | libalea `a434ad1` | libalea `6e9cbbd` | Complete |

Outer branch pointers were updated by Aleathor commits `ccb654b` on `main` and
`c035e60` on `tinypar-backend`.

Validation completed after implementation:

- full OpenMP libalea unit suite;
- full OpenMP libalea integration suite;
- focused TinyPar raycast and geometry-validator suites;
- 689 passed and 22 skipped in the full Aleathor Python suite;
- focused AddressSanitizer and UndefinedBehaviorSanitizer raycast and
  geometry-validator suites (leak detection disabled because LeakSanitizer is
  unavailable under the execution environment's tracing/sandbox mechanism).

Scope: implement the first four recommendations in
[`LIBALEA_PERFORMANCE_AND_GEOMETRY_DIAGNOSTICS_REVIEW.md`](LIBALEA_PERFORMANCE_AND_GEOMETRY_DIAGNOSTICS_REVIEW.md):

1. Stop repeated 2D display renders in ray mode.
2. Remove repeated interval searches from ray-slice validation.
3. Avoid retracing retained rows during adaptive coverage.
4. Stop scheduling whole-model validation after deterministic limits are met.

The four changes should be delivered independently, in that order. Each commit
must preserve current public results and resource-limit semantics. Points 2–4
belong in `libalea`; point 1 belongs in the outer Aleathor repository.

## Cross-cutting rules

- Treat output equivalence as a requirement, not an aspiration. Native CSR
  arrays, finding order, occurrence keys, flags, counters, truncation state,
  and refinement status must remain equivalent.
- Preserve transactional publication: if a native operation fails, the caller's
  last successful result must remain untouched.
- Preserve deterministic results across worker counts and backends.
- Keep cancellation checks at least as responsive as they are now.
- Do not weaken geometry checks or reduce default sampling to obtain a speedup.
- Establish a focused benchmark before changing each native algorithm, then
  measure on the same build, machine, fixture, and worker count afterward.
- Implement and validate on `libalea/main` first. Port the native commits to
  `feature/tinypar-backend`, adapting only the parallel dispatch layer. Then
  update the outer repository's embedded `csrc/libalea` revision on each
  corresponding outer branch.

## Delivery sequence

| Change | Repository | Risk | Dependency |
| --- | --- | --- | --- |
| 1. Effective display target | Aleathor | Low | None |
| 2. Monotonic validation sweep | libalea | Medium | None |
| 3. Incremental adaptive coverage | libalea | High | Prefer point 2 first for clearer profiling |
| 4. Deterministic validator batches | libalea | Medium–high | None, but land after point 3 |

Each point should be its own reviewable commit or small commit series. Do not
combine all four into one change.

---

## Point 1: stop repeated 2D ray-mode display renders

### Problem and invariant

`SliceSession.render_display()` compares the browser-requested size with
`RenderResult.stats.resolution`. For grid rendering those normally match. For
ray rendering the actual height is `ray_rows`, so a request such as `1400 x
900` can legitimately produce a `1400 x 200` sampled image. Completion calls
`render_display()` again, the comparison never succeeds, and another render is
scheduled.

The required invariant is:

> Once a completed result matches the effective sampling target of the newest
> display request, no additional display render is scheduled.

Browser dimensions and sampled raster dimensions must remain distinct concepts.
The fix must not make ray rendering use the browser height; `ray_rows` remains
the deliberate sampling control.

Relevant code:

- [`SliceSession.render_display`](../src/aleathor/viewer/panel/session.py#L695)
- [`SliceSession._finish_refresh`](../src/aleathor/viewer/panel/session.py#L755)
- [`SliceRenderService._sample_grid`](../src/aleathor/viewer/render.py#L140)
- [`ViewerConfig.to_render_request`](../src/aleathor/viewer/config.py#L248)

### Proposed design

1. Add one pure, central helper in the render layer that derives the effective
   sampled resolution from a `RenderRequest`:

   - First apply the existing pixel-size/device-pixel-ratio normalization.
   - For grid mode, return the normalized width and height.
   - For ray mode, return normalized width and `ray_rows`.

   Both `render()` and session-side deduplication must use this helper so their
   interpretation cannot diverge.

2. In `render_display()`:

   - Normalize and remember the latest browser size as today.
   - Build the request from the committed configuration.
   - Calculate its effective sampled resolution.
   - Skip rendering when the current raw result has that resolution and belongs
     to the current committed render state.

3. Preserve current resize coalescing:

   - A resize received while rendering only replaces `_display_pixel_size`.
   - Completion issues at most one follow-up render for the newest size.
   - If the newest size maps to the same effective target, completion issues no
     follow-up.

4. Keep failure and cancellation behavior unchanged: clear a pending display
   target only for a failed or cancelled display request, and always clear busy
   state.

5. Do not use `RenderResult.stats.resolution` as a proxy for the browser's CSS
   size. It describes sampled data and should keep that meaning.

An optional later hardening is to give `RenderResult` an internal request or
sampling key. That is unnecessary for this focused fix if the session compares
the effective target and committed state correctly.

### Tests

Add tests near the existing display-resolution tests in
[`tests/test_viewer_core.py`](../tests/test_viewer_core.py#L3340):

1. **Ray render terminates:** request `64 x 64` with `ray_rows=8`; after one
   completion there is no second identical render queued, and the result is
   `64 x 8`.
2. **Ray width resize rerenders once:** resize from width 64 to 96 with unchanged
   height and rows; exactly one new render produces `96 x 8`.
3. **Height-only resize does not resample ray data:** two browser heights mapping
   to the same width and `ray_rows` do not trigger a second native render. This
   codifies the current meaning of `ray_rows`.
4. **Busy coalescing:** several width changes while a worker is active publish
   only the newest effective target.
5. **Grid behavior unchanged:** retain the current grid resize and allocation
   failure tests.
6. **Close/cancel safety:** a queued callback after `close()` does not schedule a
   successor render.

Use a call-counting fake render service or dispatcher queue rather than relying
on timing.

### Acceptance criteria

- The reproduced endless scheduling case stops after the required render.
- Grid and ray resize tests pass in synchronous and dispatched session modes.
- `ray_rows` remains independent of browser height.
- Existing history, viewport, and pending-control semantics do not change.

---

## Point 2: replace repeated interval searches with a monotonic sweep

### Problem and invariant

After collecting and sorting row boundaries, validation queries the selected
owner and coverage classification at each midpoint. Every query currently scans
its interval list from the start. With `S` intervals, the post-trace row work can
grow toward `O(S²)`.

The invariant is exact equivalence of every published interval field:

- `u_enter` and `u_exit`;
- diagnostic flags;
- forward and reverse cell IDs and occurrence keys;
- coverage owner counts;
- adjacent interval coalescing;
- boundary provenance added later in the function.

Relevant code:

- [`view_owner_at`](../csrc/libalea/src/geo_validator/ray_slice_validation.c#L283)
- [`coverage_flags_at_u`](../csrc/libalea/src/geo_validator/ray_slice_validation.c#L184)
- [row boundary construction](../csrc/libalea/src/geo_validator/ray_slice_validation.c#L996)

### Proposed design

Implement this in two stages to reduce semantic risk.

#### Stage 2A: cursor-based owner lookup

1. Introduce small internal cursor types for selected traces and coverage rows.
   A cursor stores the valid interval range and the current interval index.

2. Provide an `owner_at_monotonic_u()` equivalent that accepts nondecreasing
   query coordinates:

   - Forward trace intervals advance from their first element.
   - Reverse trace intervals must be traversed from the opposite end because
     converting reverse-ray distance to view-U reverses their ordering.
   - Coverage intervals advance from `coverage_begin` to `coverage_end`.
   - Apply exactly the existing open/expanded containment comparisons and
     tolerance.

3. Initialize the three cursors once per row and advance them while walking the
   already sorted unique boundary intervals.

4. Retain the existing boundary array and `qsort` in this stage. This changes
   lookup complexity without simultaneously changing boundary ordering or
   tolerance deduplication.

This reduces the repeated lookup portion from approximately `O(S²)` to `O(S)`,
while total post-trace work remains `O(S log S)` because of boundary sorting.

#### Stage 2B: optional ordered boundary merge

Only after Stage 2A has equivalence coverage and benchmark evidence:

1. Represent the forward, reversed-reverse, and coverage boundaries as ordered
   streams.
2. Merge the streams with view endpoints using a small k-way merge.
3. Preserve the current rule that boundaries within `tolerance` collapse to the
   first retained coordinate.
4. Reuse one growable boundary scratch allocation across rows, or emit intervals
   directly if doing so does not complicate equivalence.

Stage 2B removes `qsort` and per-row allocation, giving linear row processing.
It should be a separate commit because Stage 2A captures most of the pathological
gain with lower risk.

### Tests

1. Expand the compact ray-slice unit tests for:

   - no intervals;
   - one interval;
   - touching and tolerance-near boundaries;
   - gaps between selected intervals;
   - reverse traces with different occurrence keys;
   - coverage gaps, overlaps, allowed exterior, and agreements;
   - refined coverage-only rows with no selected trace;
   - merged adjacent findings;
   - nested fills and synthetic lattice boundaries.

2. Add a test-only reference path or fixture-generated expected arrays and
   compare every published field, not only finding counts.

3. Run the same inputs with and without a directional event cache; boundary
   provenance must remain identical.

4. Extend `test_raycast_perf.c` with a dense-crossing row family whose interval
   count scales geometrically. Report post-processing time separately if
   practical. Validate that doubling crossings no longer produces near-
   quadratic growth.

### Acceptance criteria

- All published validation arrays are identical for the equivalence corpus.
- Sanitizer builds find no cursor underflow or out-of-range access, especially
  for reverse rows and empty lists.
- Dense-row scaling shows the quadratic lookup component is gone.
- Main and TinyPar return identical receipts.

---

## Point 3: incrementally retain adaptive-coverage rows

### Problem and invariant

Adaptive coverage currently rebuilds all rows at every depth. If row counts are
`N0, N1, ... Nfinal`, the current trace count is approximately their sum. The
desired trace count is `Nfinal`: every unique row is traced once during one
adaptive operation.

The published result must remain a single, owned CSR object ordered by
transverse coordinate. It must not alias reusable executor arenas or temporary
midpoint results.

Relevant code:

- [serial adaptive builder](../csrc/libalea/src/raycast/ray_coverage.c#L878)
- [executor adaptive builder](../csrc/libalea/src/raycast/ray_coverage.c#L1220)
- [coverage result ownership](../csrc/libalea/src/raycast/raycast.h#L978)
- [existing adaptive tests](../csrc/libalea/tests/unit/test_raycast.c#L2723)

### Proposed design

#### 3A. Add a backend-neutral CSR merge primitive

Create an internal helper that builds the next complete coverage result from:

- the current ordered rows and their owned CSR result;
- the midpoint rows traced in the current wave and their owned CSR result;
- the refinement marks or an explicit old/new row mapping;
- the operation-wide limits.

The helper should:

1. Preflight row, interval, owner, and exact published-byte totals with overflow
   checks.
2. Enforce `max_rows`, `max_intervals`, `max_owners`, and `max_bytes` against the
   combined next result—not separately per fragment.
3. Allocate a fresh transactional candidate.
4. Copy old and inserted row spans in final order while rebasing both CSR offset
   levels.
5. Copy all owner fields, including occurrence keys, parent keys, resolution
   flags, and lower-bound counts.
6. Publish only after the entire candidate is valid.

Deep-copying retained rows at each wave is acceptable for the first version.
It removes repeated geometry traversal while keeping ownership straightforward.
In-place insertion can be considered later only if copying proves material.

#### 3B. Change the adaptive loop

1. Trace the initial rows once into `current`.
2. Compute refinement marks from `current` using the existing policy.
3. Generate the next ordered row description as today, but also construct a
   compact array containing only inserted midpoint rows.
4. Trace only that midpoint array using the serial builder or executor builder.
5. Merge `current` and the midpoint result into `next` using the common helper.
6. Free the old owned results, replace `current` with `next`, and repeat.
7. On convergence or a refinement limit, transactionally transfer `current` to
   the caller exactly as today.

Serial and parallel adaptive functions should share the refinement and merge
logic. Their only difference should be the callback used to trace a batch of new
rows.

#### 3C. Resource and failure semantics

- A failure while tracing or merging a refinement wave must leave the caller's
  previous result untouched.
- The temporary midpoint fragment must not make published limits accidentally
  per-fragment. Combined-limit preflight is authoritative.
- Executor arenas remain reusable staging and never become aliased by the
  published result.
- Interruption during midpoint tracing or copying fails transactionally with the
  existing interrupted status.
- `refinement_status` continues to distinguish complete, maximum depth, maximum
  rows, and minimum spacing.

### Tests

1. **Byte-for-byte equivalence:** retain a reference implementation during
   development and compare all result arrays for multiple policies and depths.
2. **Trace-once accounting:** add narrow internal instrumentation or a test
   callback around the row-builder seam. Assert that the number of traced rows
   equals the final unique row count, not the sum of all intermediate counts.
3. **No-refinement case:** initial rows are traced once and directly published.
4. **Multiple waves:** exercise both localized and near-global refinement.
5. **Limits at merge:** test exact and one-less limits for rows, intervals,
   owners, and bytes.
6. **Transactional failure:** allocation/limit failure retains the prior caller
   result, matching the existing coverage test pattern.
7. **Serial/executor parity:** compare all arrays and status values across one
   worker, multiple OpenMP workers, and TinyPar.
8. **Occurrence-rich fixtures:** nested fills and lattices verify that all owner
   metadata survives CSR rebasing.

### Benchmark

Add an adaptive benchmark reporting:

- initial and final row counts;
- inserted rows per wave;
- total rows actually traced;
- interval and owner counts;
- serial and parallel elapsed time;
- peak published and staging bytes if available.

Use at least one case with several refinement waves and expensive hierarchy
queries. A simple sphere with one refinement level is insufficient to show the
benefit.

### Acceptance criteria

- Each unique adaptive row is traced once per operation.
- Results and refinement statuses match the reference implementation exactly.
- All operation-wide limits and transactional guarantees remain intact.
- A multi-wave benchmark demonstrates reduced geometry-query time; any added
  CSR-copy cost is reported separately.

---

## Point 4: deterministic batched whole-model validation

### Problem and invariant

The parallel validator generates and validates every requested ray before
merging. Global limits can stop the merge, but they cannot prevent later rays
from already consuming CPU and memory.

The key invariant is:

> For a fixed model, options, and seed, batched parallel validation must produce
> the same public result as serial validation at the exact same stopping point,
> regardless of worker count or backend.

Relevant code:

- [`alea_validate_geometry`](../csrc/libalea/src/geo_validator/geo_validator.c#L1525)
- [parallel per-ray execution](../csrc/libalea/src/geo_validator/geo_validator.c#L1603)
- [deterministic merge and boundary rerun](../csrc/libalea/src/geo_validator/geo_validator.c#L1630)
- [existing serial/parallel equality test](../csrc/libalea/tests/integration/test_geo_validator.c#L610)

### Proposed design

#### 4A. Factor one deterministic batch operation

Create an internal batch helper that owns arrays sized to a bounded capacity:

- generated rays;
- per-ray results;
- per-ray statuses.

For each batch:

1. Generate rays sequentially from the existing RNG in global ray order.
2. Initialize exactly the active per-ray result slots.
3. Validate active rays in parallel with the existing unlimited per-ray worker
   options.
4. Merge them on the caller thread in global ray order.
5. If a candidate can cross a cumulative limit, retain the current behavior of
   rerunning only that boundary ray against the cumulative result.
6. Stop before generating or scheduling another batch once `result->truncated`
   is set.
7. Free/reset every per-ray result before reusing the batch arrays.

Generating rays a batch at a time preserves the RNG sequence for every executed
ray while avoiding storage for rays that will never be needed.

#### 4B. Choose a bounded internal batch size

Start with an internal heuristic, not a new public option. The batch must be:

- large enough to keep all workers occupied despite uneven ray cost;
- small enough to bound speculative work after the deterministic stopping ray;
- capped by remaining requested rays and safe integer conversions.

A reasonable starting point for measurement is several dynamic chunks per
worker with an absolute minimum such as 32–64 rays. Select the final multiplier
from the benchmark matrix rather than treating that number as fixed by design.

Do not batch the existing single-worker path unless code sharing makes it
clearer; that path already stops immediately and serves as the equivalence
reference.

#### 4C. Share control flow across OpenMP and TinyPar

Keep ray generation, batch iteration, cleanup, ordered merge, limit handling,
and boundary-ray rerun backend-neutral. Isolate only the parallel dispatch:

- OpenMP uses its existing dynamic scheduling inside the active batch.
- TinyPar calls `alea_parallel_for()` over the active batch.

This structure minimizes branch drift and makes the same batching tests apply to
both implementations.

#### 4D. Failure and cancellation behavior

- Check interruption before generation, during worker processing, and between
  batches.
- If an executed ray fails before deterministic truncation, preserve the current
  failure behavior and clean every initialized result.
- Never inspect uninitialized capacity slots.
- Use overflow-safe batch allocation and index conversion.
- If a later ray in the current speculative batch fails but an earlier ray
  deterministically truncates the result, define and test the intended behavior.
  The preferred behavior is compatibility with the current ordered merge:
  evidence after the stopping point must not affect the published result.

### Tests

1. Expand serial/parallel receipt equality across:

   - worker counts 1, 2, and the available maximum;
   - multiple seeds;
   - clean, overlap, gap, undefined-fill, nested-fill, and lattice fixtures;
   - maximum errors reached in the first batch, at a batch boundary, and after
     several batches;
   - maximum crossings reached at the same positions;
   - per-signature suppression and zero/unlimited sampling settings.

2. Compare all public result fields and each error structure byte-for-byte, as
   the current equality test already does for one case.

3. Add a test seam or internal statistic for rays actually validated. Assert
   that an early-truncating model executes no later batches. Allow at most one
   active batch of speculative rays beyond the deterministic stopping point.

4. Exercise cancellation between batches and during a batch under sanitizers.

5. Verify clean/unlimited validation still executes the requested ray count and
   produces the same receipt.

### Benchmark

Measure at least these cases:

| Case | Purpose |
| --- | --- |
| Clean model, no early stop | Detect batching overhead/regression |
| Error on early rays, low `max_errors` | Measure avoided work |
| Low `max_crossings` | Exercise boundary-ray rerun |
| Uneven nested/lattice rays | Tune dynamic batch size |
| 1, 2, 4, and maximum workers | Confirm scaling and determinism |

Record elapsed time, rays requested, rays actually validated, batch count,
crossings, retained errors, suppressed samples, and peak per-ray workspace.

### Acceptance criteria

- Public receipts match serial validation exactly for the test matrix.
- An early-limited request validates no more than one active batch beyond its
  serial stopping point.
- Peak ray/result workspace is proportional to batch size rather than total
  requested rays.
- Clean unlimited workloads do not regress materially; choose an explicit
  threshold from repeated benchmark variance before merging.
- OpenMP and TinyPar pass the same deterministic receipt tests.

---

## Benchmark and measurement protocol

Before implementing points 2–4, capture a JSON or text baseline from the exact
same optimized build. Use a writable Matplotlib configuration directory for
Python rendering benchmarks so import-cache warnings do not distort setup time.

For every benchmark:

1. Prepare geometry acceleration before timing.
2. Warm up lazy caches.
3. Exclude fixture loading and result printing from the timed region.
4. Run enough repetitions to report median, minimum, and dispersion.
5. Record compiler, optimization flags, backend, thread count, CPU, and fixture.
6. Validate result equivalence outside the timed region.
7. Report phase counters—rows, intervals, owners, rays, crossings, and retained
   findings—so a faster result cannot conceal reduced work.

No fixed speedup target should be chosen before representative baselines exist.
The non-negotiable structural targets are:

- Point 2: eliminate repeated from-start interval scans.
- Point 3: trace each unique adaptive row once.
- Point 4: bound speculative validation to the active batch.

## Full validation matrix

After each native point:

1. Run the focused libalea unit and integration tests.
2. Run sanitizer builds for memory and undefined behavior.
3. Run the complete libalea C test suite on the relevant backend.
4. Rebuild the Aleathor binding against that exact libalea revision.
5. Run Python ray-slice and geometry-validator tests.
6. Run the full Aleathor Python test suite.
7. Repeat native and Python tests after porting to TinyPar.
8. Compare benchmark receipts and timing with the saved baseline.

For point 1, run the focused viewer tests first, then the full Python suite in
both regular notebook and asynchronous-dispatch configurations. A manual
JupyterLab resize check is useful, but it is not a substitute for the
call-counting regression tests.

## Suggested commit structure

1. **Aleathor:** `Fix ray display resize render coalescing`
2. **libalea:** `Use monotonic cursors in ray-slice validation`
3. **libalea (optional follow-up):** `Merge ordered ray-slice boundaries`
4. **libalea:** `Reuse adaptive coverage rows across refinements`
5. **libalea:** `Batch deterministic parallel geometry validation`
6. **TinyPar ports:** port commits 2–5 individually, resolving only backend
   dispatch differences.
7. **Outer repository:** update the embedded libalea revision and record the
   matching main/TinyPar commit pairs.

This ordering gives each optimization a clear correctness boundary, benchmark,
and rollback point.
