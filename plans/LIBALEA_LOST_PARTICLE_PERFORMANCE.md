# Libalea plan for lost-particle analysis performance

## Status

- [x] Establish a reproducible scalar baseline.
- [x] Add the grouped occurrence-resolution C API.
- [x] Refactor the scalar resolver to reuse a cache-prepared helper.
- [x] Implement bounded serial point-set aggregation.
- [x] Add bounded OpenMP execution across point sets.
- [x] Add native and Python binding tests.
- [x] Integrate the batch API into `analyze_mcnp_lost_particles()`.
- [x] Compare complete serial and parallel batched reports.
- [x] Re-profile and decide whether follow-up batching is justified.

## Objective

Reduce the runtime of `Model.analysis.analyze_mcnp_lost_particles()` without
changing its report schema, classifications, evidence, grouping, ordering, or
failure semantics.

The first libalea target is hierarchy-occurrence reconstruction. For each
eligible MCNP record, AleaTHOR currently calls
`alea_volume_path_resolve_cell_at_point()` for the centre and 26 surrounding
points in the printed-coordinate rounding envelope. The E-Lite report contains
296 records, so this path can cross the Python/C boundary and traverse the
hierarchy up to 7,992 times.

Libalea should accept all record point sets in one bounded batch, prepare query
caches once, resolve sets in parallel when requested, and return one aggregate
occurrence result per record.

## Non-goals

The first patch will not:

- Parse MCNP output or know about MCNP rounding conventions.
- Change `alea_volume_path_resolve_cell_at_point()` semantics.
- Construct the global concrete volume-path index.
- Cache or reuse a final diagnosis between different particle records.
- Redesign hierarchy traversal or lattice lookup.
- Batch transition checks or rounding-recovery containment queries before
  profiling shows that they remain material.
- Change the default worker policy in the AleaTHOR public API.

## Performance baseline

Before changing libalea, add an AleaTHOR benchmark that reports cold and warm
analysis separately. It must measure at least:

- Model/query-cache preparation.
- MCNP parsing.
- Candidate comparison.
- Occurrence reconstruction.
- Surface projection.
- Transition checking.
- Rounding recovery.
- Grouping/report assembly.
- Total elapsed time and peak resident memory.

The benchmark must support a committed synthetic case and an opt-in E-Lite run
that accepts model and `outp` paths. Timing data must not be added to the normal
lost-particle report schema.

## Public C API

Add the following types and function to `csrc/libalea/include/alea.h`. Names may
be adjusted to match libalea conventions during review, but the data and
semantics are required.

```c
typedef enum {
    ALEA_VOLUME_PATH_NONE = 0,
    ALEA_VOLUME_PATH_UNIQUE = 1,
    ALEA_VOLUME_PATH_MULTIPLE = 2
} alea_volume_path_status_t;

typedef struct {
    size_t point_offset;
    size_t point_count;
    int target_cell_id;
    int target_universe_id;
} alea_volume_path_point_set_t;

typedef struct {
    alea_volume_path_status_t status;
    size_t tested_point_count;
    size_t matching_occurrence_count;
    alea_volume_path_t unique_path;
} alea_volume_path_point_set_result_t;

typedef struct {
    size_t point_set_count;
    size_t completed_point_set_count;
    size_t requested_workers;
    size_t actual_workers;
    uint64_t reserved_scratch_bytes_per_worker;
    uint64_t reserved_parallel_scratch_bytes;
} alea_volume_path_point_set_batch_stats_t;

int alea_volume_path_resolve_cell_point_sets(
    alea_system_t* sys,
    const double* points_xyz,
    size_t point_count,
    const alea_volume_path_point_set_t* point_sets,
    size_t point_set_count,
    size_t requested_workers,
    uint64_t max_parallel_scratch_bytes,
    alea_volume_path_point_set_result_t* results,
    alea_volume_path_point_set_batch_stats_t* out_stats);
```

`points_xyz` is a flat array of `3 * point_count` doubles. Each descriptor
selects a contiguous range of those points and applies one target cell and
universe to the entire range.

Each set normally represents one lost-particle record and its 27
rounding-envelope samples. The API remains generic: libalea does not assign any
meaning to those samples beyond resolving the same target occurrence at a set
of points.

## Scalar resolver refactor

In `csrc/libalea/src/core/alea_public_api.c`, extract the traversal portion of
the existing scalar API into a private helper:

```c
static int volume_path_resolve_cell_at_point_prepared(
    alea_system_t* sys,
    double x,
    double y,
    double z,
    int target_cell_id,
    int target_universe_id,
    alea_volume_path_t* out_path);
```

The helper assumes `ALEA_CACHE_HIER_SPATIAL` has already been prepared. It must
not build or mutate caches.

The existing public scalar function will validate its arguments, prepare the
hierarchy cache, and call the helper. Its return values and observable behavior
must remain unchanged.

The new batch function will validate every descriptor and prepare the hierarchy
cache exactly once before entering any parallel region. No worker may race
through query-cache construction.

## Point-set aggregation semantics

For each point in a set:

1. Call `volume_path_resolve_cell_at_point_prepared()`.
2. Increment the tested-point count.
3. If the point has one occurrence, compare its path with previously observed
   paths using the existing `volume_paths_same_identity()` helper.
4. Retain structurally distinct paths in worker-local scratch storage.
5. Record whether any individual point returned `MULTIPLE`.
6. Continue through the complete point set even after ambiguity is established,
   so counts remain identical to the scalar implementation.

The aggregate result is:

- `NONE` when no point resolves the target occurrence.
- `UNIQUE` when all matching points resolve to one structural occurrence and no
  point is individually ambiguous.
- `MULTIPLE` when an individual point is ambiguous or different points resolve
  to distinct structural occurrences.

The matching count is calculated as:

```c
max(distinct_unique_path_count,
    any_individually_multiple ? 2 : 0)
```

Do not cap `distinct_unique_path_count` at two. AleaTHOR exposes the actual
aggregate count in `matching_occurrence_count`.

`unique_path` is valid only for a `UNIQUE` result. It and all result structures
must otherwise be zero-initialized so uninitialized memory never crosses a
binding boundary.

Input order defines the first retained path and all result positions. Worker
scheduling must not affect output.

## Scratch-memory policy

One worker needs enough scratch storage for the structurally distinct paths in
the largest point set:

```text
max_points_in_any_set * sizeof(alea_volume_path_t)
```

Before allocation:

- Validate `point_offset <= point_count`.
- Validate `set.point_count <= point_count - point_offset` without overflowing.
- Check every size multiplication and addition.
- Reject a non-empty batch with null input or output arrays.

Follow the existing libalea bounded-batch convention:

- `requested_workers == 0` requests the OpenMP runtime maximum.
- Without OpenMP, use one worker.
- Inside an existing OpenMP region, use one worker.
- Never use more workers than point sets.
- A zero parallel scratch budget selects one worker.
- Otherwise reduce the worker count until reserved parallel scratch fits within
  `max_parallel_scratch_bytes`.
- Report requested, actual, per-worker, and total reserved scratch.

The scratch allocation is owned by the batch call and released on every exit
path.

## Parallel execution

Parallelize across point sets, not across points within a set. This creates one
OpenMP region for a complete report, avoids a parallel-region startup for every
record, and keeps aggregation state worker-local.

```c
#pragma omp parallel num_threads(workers) if(workers > 1)
{
    #pragma omp single
    actual_workers = (size_t)omp_get_num_threads();

    #pragma omp for schedule(static)
    for (size_t set = 0; set < point_set_count; set++) {
        statuses[set] = resolve_one_point_set_prepared(...);
    }
}
```

All geometry caches must be immutable during the parallel region. Concurrent
geometry mutation is outside the API contract and should be documented as
unsupported.

## Error handling

Workers must not compete to write shared libalea error state.

- Store a local success/failure status for each point set.
- Do not call `alea_set_error_detail()` from worker code.
- After the parallel region, scan statuses in input order.
- If a set failed, publish one deterministic error identifying the first failed
  point-set index and return `-1`.
- Otherwise set `completed_point_set_count` and return `0`.
- Check interruption at safe boundaries and publish interruption errors only
  after leaving the parallel region.

Any callee reachable from the prepared helper must be audited for writes to
global error state or lazy cache mutation before enabling more than one worker.
If the audit finds either, land the serial batch first and defer OpenMP until
the dependency is made read-only or errors become thread-local.

## Initial libalea files

The first implementation should touch only:

- `csrc/libalea/include/alea.h`
- `csrc/libalea/src/core/alea_public_api.c`
- `csrc/libalea/tests/unit/test_spatial_hier.c`

No initial change to `alea_spatial_hier.c` should be necessary. The prepared
helper should continue using:

- `alea_hier_spatial_visit_universe_point_candidates()`.
- Existing universe BLAS structures.
- Existing fill and lattice traversal.
- Existing structural path identity comparison.

If a source file split is preferable during review, the new implementation may
move to a dedicated core source file, but the first patch should avoid that
additional build-system change.

## Libalea tests

Add native tests covering:

- An empty batch.
- One point and one point set.
- Multiple sets targeting different cells and universes.
- No matching occurrence.
- Several points resolving to the same occurrence.
- Different points resolving to distinct occurrences.
- One point individually resolving as multiple.
- Ordinary transformed fills.
- Nested transformed fills.
- Lattice occurrences.
- Duplicate transforms under distinct placement chains.
- Point-set ranges ending exactly at `point_count`.
- Invalid offsets, lengths, null pointers, and overflow guards.
- A scratch budget that forces serial execution.
- Results with one worker versus multiple workers.
- Results with OpenMP enabled versus disabled.
- Equivalence with a scalar-loop reference implementation.

The scalar-loop reference must aggregate paths using the same structural
identity definition but call only the pre-existing public scalar API.

Run sanitizers where supported:

- AddressSanitizer and UndefinedBehaviorSanitizer for all batch tests.
- ThreadSanitizer for the parallel batch tests, if the OpenMP toolchain supports
  that combination reliably.

## AleaTHOR binding and integration

These changes are outside libalea but are required to realize the performance
gain.

In `src/aleathor/_binding/_bind_raycast.c`:

- Accept a sequence of point-set descriptors and flat points.
- Allocate native input and output arrays with overflow checks.
- Release the GIL around the complete batch call.
- Convert only one aggregate result per point set to Python.
- Convert `unique_path` to a dictionary only for `UNIQUE` results.
- Return batch statistics for benchmarks and diagnostics.

Register the binding in
`src/aleathor/_binding/aleathor_binding.c`.

In `src/aleathor/lost_particles.py`:

- Build all eligible 27-point envelopes first.
- Submit them in one or more bounded batches.
- Map results back to records by input ordinal.
- Preserve the transform-evidence fallback when a point set returns `NONE`.
- Preserve event-surface mismatch and precision-unavailable fast exits.
- Preserve every existing `occurrence_reconstruction` field.
- Keep a scalar internal path temporarily for report-equivalence tests.

## Correctness gate

Before removing or disabling the scalar integration path, compare complete
returned report mappings for scalar and batched execution.

The comparison must cover:

- Every record and nested evidence mapping.
- Every occurrence status and count.
- Structural hierarchy paths and lattice steps.
- Diagnosis and transition classification.
- Group membership and representative selection.
- Summary counters.
- Record and group ordering.

For E-Lite, the known high-level result must remain:

- 296 analyzed records.
- 149 confirmed geometry errors.
- 42 consistent transitions.
- 105 records needing review.
- 139 confirmed non-adjacent transitions.
- 10 confirmed gaps.
- 0 confirmed overlaps.

These counts are necessary but not sufficient; complete report equality is the
acceptance condition.

## Performance gate

Measure cold and warm runs independently. Use at least three warm repetitions
and compare medians on the same machine and build configuration.

Initial acceptance targets:

- At least 4x faster occurrence reconstruction on E-Lite.
- At least 2x faster total warm lost-particle analysis.
- No more than 10% increase in peak RSS.
- No more than 15% slowdown for a small report.
- Identical results for one worker and the selected parallel worker count.

If the serial batch removes Python conversion overhead but does not approach the
occurrence target, enable and measure bounded OpenMP. Do not redesign hierarchy
lookup until the batched parallel baseline is available.

## Benchmark-gated libalea follow-ups

### Boolean containment batch

If rounding recovery remains significant, add a public or validator-internal
Boolean-only batch evaluator. It should accept one CSG root node and a flat
point array and return only inside/outside flags. The existing internal
`alea_evaluate_points_batch()` also computes material for inside points and is
therefore not the desired interface without adjustment.

This would replace repeated `point_inside` binding calls made while checking
before/after samples for rounded-witness recovery.

### Transition-check batch

If transition checking remains significant, add a batch API next to
`alea_check_transition_local()` in `alea_geo_validator.h` and
`transition_validation.c`. Each descriptor must retain its own universe, cell,
surface, point, direction, tied surfaces, probe distances, and coverage limits.

Before parallelizing it, remove or isolate calls that write shared error state.
Results must remain indexed by input ordinal and deterministic across worker
counts.

### Placement lookup by universe

If transform-evidence fallback is significant, avoid scanning every hierarchy
placement in
`alea_hier_spatial_resolve_universe_placement_from_transform_evidence()`.
Build an immutable universe-to-placement index with the hierarchy spatial cache
and scan only placements of the requested universe. This is not part of the
first patch because transform evidence is currently a fallback after
containment-based recovery fails.

## Commit sequence

1. `Benchmark lost-particle analysis stages`
2. `Add scalar-equivalent volume path point-set API`
3. `Test grouped hierarchy occurrence resolution`
4. `Add bounded OpenMP point-set resolution`
5. `Bind grouped occurrence resolution in AleaTHOR`
6. `Use grouped resolution for lost-particle reports`
7. `Verify E-Lite report and performance`
8. Add containment or transition batching only if the new profile justifies it.

The libalea changes should be committed inside the `csrc/libalea` repository
first. AleaTHOR should then update the submodule pointer in the integration
commit.
