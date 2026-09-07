# libalea performance and geometry-diagnostics review

Date: 2026-09-07

This is a read-only review of the Aleathor codebase, with emphasis on
`csrc/libalea`, execution time, and geometry-error detection. The principal
native findings were also checked against the TinyPar branch where applicable.

The opportunities below are source-confirmed unless explicitly described as
requiring profiling. No speedup figures are claimed without representative
large-model measurements.

## Executive summary

The largest opportunities are eliminating repeated work and improving
algorithmic complexity:

1. Fix a repeated-render loop in the 2D ray viewer.
2. Replace repeated interval-list searches in ray-slice validation with a
   linear sweep.
3. Retain completed adaptive-coverage rays instead of tracing them again at
   every refinement level.
4. Process whole-model validation in deterministic batches so reporting limits
   can stop additional work.
5. Use spatially pruned same-cell curve pairing and consistent global budgets.
6. Replace sampled occurrence discovery if full geometry-detection completeness
   is required.

The guiding principle should be to preserve diagnostic strength while removing
duplicate computation, rather than improving time by silently examining less
geometry.

## High-priority findings

### 1. The 2D resize handler can repeatedly render the same ray image

This is a performance bug rather than only an optimization opportunity.

The resize handler compares the requested browser dimensions with the rendered
image dimensions. Ray rendering, however, takes its height from `ray_rows`,
independently of the requested browser height. After rendering finishes, the
handler sees a permanent size mismatch and requests another render.

This was reproduced with a requested size of `64 x 64` and eight ray rows. Two
renders completed, a third completion was already queued, and every result was
still `64 x 8`.

Recommendation: deduplicate display rendering using the effective sampling
configuration. In ray mode that identity must account for the independent row
count. Add a ray-mode regression test; the current resize tests exercise grid
mode.

Relevant code:

- [`SliceSession.render_display`](../src/aleathor/viewer/panel/session.py#L695)
- [`SliceRenderService._sample_grid`](../src/aleathor/viewer/render.py#L140)
- [`ViewerConfig.to_render_request`](../src/aleathor/viewer/config.py#L248)

### 2. Ray-slice validation repeatedly searches intervals from the beginning

The validator creates a sorted boundary list, then examines each elementary
interval between adjacent boundaries. For every interval, it searches the
forward trace, reverse trace, and coverage intervals again from their
beginnings.

For a row with many crossings, this approaches quadratic work in the number of
intervals after the expensive tracing work has already completed.

Recommendation: normalize the reverse ordering once and merge the ordered
interval streams with monotonic cursors. Preserve the existing tolerance,
occurrence identity, directional-mismatch semantics, and coverage flags.

Relevant code:

- [`view_owner_at`](../csrc/libalea/src/geo_validator/ray_slice_validation.c#L283)
- [`coverage_flags_at_u`](../csrc/libalea/src/geo_validator/ray_slice_validation.c#L184)
- [boundary-interval loop](../csrc/libalea/src/geo_validator/ray_slice_validation.c#L1042)

### 3. Adaptive coverage retraces previously completed rays

Each adaptive-refinement iteration adds midpoint rows and then rebuilds
coverage for the entire expanded row set. Previously traced rows are therefore
traced again at every refinement depth. Executor scratch storage is reused, but
completed ray results are not.

Recommendation: retain immutable coverage receipts for existing rows, trace
only newly inserted midpoint rows, and merge the ordered results. Reuse must be
restricted to an identical geometry revision, ray, domain, and coverage policy.

This pattern also exists in the TinyPar implementation.

Relevant code:

- [adaptive executor loop](../csrc/libalea/src/raycast/ray_coverage.c#L1236)
- [midpoint refinement](../csrc/libalea/src/raycast/ray_coverage.c#L1270)

### 4. Parallel whole-model validation performs work later discarded by limits

Parallel workers process the entire ray set before results are merged in ray
order. Worker options retain every per-ray finding, while global crossing,
error, and signature limits are applied only after all workers have finished.

As a result, asking for a bounded number of errors can still incur almost the
full validation workload and allocate all per-ray result storage. The boundary
ray can also be run a second time when its result crosses a cumulative limit.

The ordered merge is intentional because it makes the public receipt
deterministic. A shared racing stop flag would alter those semantics.

Recommendation: process bounded windows of rays in parallel, merge each window
in deterministic ray order, and stop scheduling later windows after reaching a
limit. Keep the exact boundary-ray handling and signature suppression rules.

This issue is also present on the TinyPar branch.

Relevant code:

- [unlimited worker options and parallel loop](../csrc/libalea/src/geo_validator/geo_validator.c#L1603)
- [ordered limited merge](../csrc/libalea/src/geo_validator/geo_validator.c#L1630)

## Geometry-error detection

### 5. Same-cell analytical curve pairing has avoidable quadratic work

The same-cell curve pass traverses all curve pairs before rejecting pairs from
different cells, identical sources, or disjoint bounding boxes. The subsequent
cross-cell pass already uses a sorted-U broad phase with early termination, but
the same-cell pass does not benefit from that ordering.

There is also a budget inconsistency worth correcting: the local same-cell pair
allowance is reset per tile, while `critical_curve_pairs_tested` is cumulative.
The cross-cell pass checks the cumulative global limit; the same-cell pass does
not. Rejected comparisons also consume execution time without consuming the
solver budget.

Recommendation:

- Group curves by cell and perform a bounding-box sweep inside each group.
- Apply one consistent global intersection-solver budget.
- Report candidate comparisons separately from actual solver calls.
- Check cancellation during long candidate searches.

Relevant code:

- [same-cell pair pass](../csrc/libalea/src/geo_validator/transition_slice_critical.c#L4817)
- [cross-cell broad phase](../csrc/libalea/src/geo_validator/transition_slice_critical.c#L4863)

### 6. Full-view analytical checking cannot yet enumerate every occurrence

The analytical checker discovers concrete universe occurrences from a `3 x 3`
set of seed points in each tile. A sufficiently small transformed or repeated
child occurrence between seed points can be missed, even when all planned tiles
have been processed.

The repository contains a regression demonstrating a small child-universe
overlap that is found by an exact point query but missed by both the coarse
slice and sampled arrangement discovery. Certification correctly returns
`inconclusive`, not `verified_clean`.

Recommendation: introduce conservative, hierarchy-based occurrence enumeration
for each tile, including transformed fills and lattice instances. Spatial bounds
should prune candidates, but sample points should not be the sole mechanism for
discovering occurrences.

This is primarily a completeness project rather than a pure optimization. It
may initially inspect more geometry; spatial indexing and caching will be
important to make it practical.

Relevant code:

- [`collect_tile_occurrence_curves`](../csrc/libalea/src/geo_validator/transition_slice_critical.c#L4393)
- [`verify_slice_arrangement` documentation](../src/aleathor/model.py#L3706)
- [unseeded-child regression](../tests/test_diagnostic_certification.py#L119)
- [certification rules](../src/aleathor/diagnostics.py#L30)

### 7. Path lookup and transition fallback allocate avoidable work

#### Slice-path interning

A path hash is calculated, but lookup still scans all existing path records.
With many distinct placements, interning can approach `selected pixels x
distinct paths` work. The selected-path pass is also serial and scans the
raster, even when only a limited set of tiles is selected.

Recommendation: use a real hash index, retaining exact transform comparison to
resolve hash collisions. A last-path shortcut may help coherent rows. If this
stage must be parallelized, use worker-local tables followed by deterministic
ID remapping.

Relevant code:

- [`slice_path_table_intern`](../csrc/libalea/src/slice/slice_api.c#L494)
- [selected path scan](../csrc/libalea/src/slice/slice_api.c#L1332)

#### Transition coverage fallback

Each coverage fallback allocates and frees four temporary arrays. This is not
performed for every transition, but it can create noticeable allocator churn
when fallbacks are frequent.

Recommendation: pass a reusable, growable worker workspace through the local
transition checker.

Relevant code:

- [`transition_after_coverage`](../csrc/libalea/src/geo_validator/transition_validation.c#L133)

## General execution and rendering

### 8. Primitive evaluation reconstructs a temporary payload in a hot path

Each primitive-node evaluation obtains a typed payload by zeroing a complete
primitive-data union and copying the relevant member. It then dispatches the
temporary union to the primitive evaluator. Performance counters are also
incremented unconditionally.

For simple primitives, this setup may be significant compared with the actual
distance calculation. Compiler optimization and workload composition matter,
so this should be profiled before redesign.

Recommendation: benchmark direct typed evaluation from stored payloads and a
runtime- or build-gated counter path. Retain a common semantic implementation so
point evaluation, ray casting, and BVH behavior cannot drift numerically.

Relevant code:

- [`eval_primitive_node`](../csrc/libalea/src/core/alea_eval.c#L41)
- [`alea_primitive_copy_data`](../csrc/libalea/src/core/alea_system.c#L611)

### 9. 3D rendering has avoidable output-processing and transport work

The viewer always requests auxiliary buffers. After native rendering, the
binding creates and copies RGB, depth, cell-ID, material-ID, and normal arrays.
The Panel viewer then encodes the RGB result as PNG and base64.

Recommendations:

- Request only the auxiliary fields needed by enabled interactions.
- Transfer ownership of compatible native buffers to NumPy instead of copying.
- Tone-map directly into the final NumPy RGB allocation.
- Measure ray tracing, tone mapping, NumPy transfer, PNG compression, and
  base64 conversion separately.

Auxiliary data should not be removed blindly. Pixel inspection currently uses
cell IDs, material IDs, depth, and optionally the normal. Computing a normal for
lighting is also distinct from storing and exporting a full normal image:
disabling the exported normal buffer need not remove lighting or shadows.

The native renderer already uses an any-hit query for shadow rays, which is an
appropriate existing optimization.

Relevant code:

- [3D render configuration](../src/aleathor/viewer3d/state.py#L109)
- [native-to-NumPy copies](../src/aleathor/_binding/_bind_render.c#L291)
- [PNG/base64 conversion](../src/aleathor/viewer3d/panel.py#L31)
- [pixel inspection](../src/aleathor/viewer3d/viewer.py#L60)
- [shadow any-hit query](../csrc/libalea/src/render/render3d.c#L464)

### 10. The 2D render cache does not reuse samples by request identity

The render service samples geometry on every render and then stores the result
under a generated cache reference. The cache is useful for later presentation
operations, but it is not a request-keyed geometry cache.

Recommendation: consider a small cache keyed by geometry revision, plane,
bounds, effective sampling resolution, universe policy, and error semantics.
Color, contour, and label-only changes could then reuse the sampled grid. Do not
reuse geometry diagnostics when their domain or geometry revision changed.

Also, a display-only rerender currently clears all diagnostic state after
success. Preserving diagnostic evidence tied to an unchanged geometry revision,
plane, and domain would avoid forcing expensive recomputation.

Relevant code:

- [`SliceRenderService.render`](../src/aleathor/viewer/render.py#L85)
- [refresh completion](../src/aleathor/viewer/panel/session.py#L755)

## Existing strengths to preserve

Several important optimizations and correctness safeguards are already present:

- Hierarchical ray traversal uses bounded queries and coherence state in major
  sampling paths.
- The 3D renderer uses first-visible-hit queries for primary solid rays and
  any-hit queries for shadows rather than collecting unnecessary full traces.
- Parallel geometry validation merges in deterministic ray order.
- Geometry certification does not promote incomplete or sampled evidence to a
  clean result.
- Directional forward/reverse disagreement remains trace-consistency evidence;
  it is not incorrectly promoted to confirmed coverage error.
- Geometry resource saturation, unresolved evidence, and incomplete occurrence
  enumeration remain explicit.

Optimizations must preserve occurrence keys, transformed-instance identity,
tolerances, deterministic receipts, and the distinction between a completed
bounded analysis and a proof of clean geometry.

## Benchmark observations

The existing deterministic rendering benchmark was run at `256 x 256`, mesh
resolution 32, with one warm-up and three measured repetitions. Median times on
the review machine were:

| Operation | Median time |
| --- | ---: |
| Native slice grid | 5.2 ms |
| Viewer render service | 20.3 ms |
| Matplotlib filled slice | 128.0 ms |
| 32-cubed mesh sample | 70.4 ms |

These numbers only describe the benchmark's small concentric-sphere model.
They are not representative of large transformed, repeated, or diagnostically
difficult models and do not demonstrate the speedup of any recommendation.

The benchmark suite would be more useful with separate cases for:

- grid and ray rendering;
- dense boundary-crossing rows;
- nested transformed fills and repeated lattice instances;
- adaptive coverage with several refinement levels;
- early diagnostic limits versus complete validation;
- same-cell and cross-cell analytical curve scaling;
- native 3D tracing versus array transfer and PNG/base64 encoding;
- warm interactive resize sequences, including ray mode.

## Recommended implementation order

1. Fix the 2D ray-mode repeated-render loop.
2. Replace repeated ray-validation interval searches with a linear sweep.
3. Retain completed adaptive-coverage rows across refinements.
4. Introduce deterministic batches for globally limited validation.
5. Improve same-cell curve broad-phase pruning and budget accounting.
6. Replace linear path interning and reuse transition fallback workspaces.
7. Profile primitive-payload handling and 3D output processing before changing
   those architectures.
8. Treat complete hierarchy occurrence enumeration as a separate substantial
   geometry-diagnostics project.

## Validation performed during the review

- Six targeted certification and resize tests passed.
- The ray-mode resize loop was reproduced independently.
- The main adaptive-coverage and whole-model validation patterns were checked
  on the TinyPar branch as well as the current OpenMP-oriented main branch.
- No source files were modified as part of the review.
