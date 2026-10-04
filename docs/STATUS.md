<!--
SPDX-FileCopyrightText: 2026 F4E

SPDX-License-Identifier: EUPL-1.2
-->

# Current Status

aleathor is in alpha. The codebase is usable, but the public API is still being refined and some workflows need more validation on large production models.

## Available Now

- MCNP input parsing from files and strings.
- OpenMC XML parsing from files and strings.
- Programmatic CSG model construction with surfaces, regions, cells, materials, and universes.
- Point queries with `model.cell_at()` and hierarchy inspection with `model.cell_path_at()`.
- Ray tracing through geometry with `model.trace()`.
- Cell collection filtering by material, universe, fill, bounding box, and custom predicates.
- Axis-aligned and arbitrary-plane slice sampling.
- Matplotlib/numpy slice plotting, contours, labels, multi-view plots, and optional tally overlays. Plotting dependencies are installed with aleathor.
- MCNP, OpenMC XML, native ALEA XML, and Serpent export through `model.save()`
  and explicit export methods.
- Structured mesh sampling and export to Gmsh or VTK.
- Volume estimation, bounding-box tightening, ID renumbering, and void-region generation helpers.
- Transport-style geometry validation with `model.analysis.validate_geometry()`, `validate_ray()`, and `validate_slice()`, returning structured `ValidationResult` errors (gaps, overlaps, non-adjacent transitions, missing neighbors, ambiguous boundaries). Results can be overlaid on slices with `plot_validation_overlay`.

## Experimental Or Still Evolving

- OpenMC and Serpent conversion paths need broader real-world validation.
- Overlap detection is sampling-based unless you use grid-level checks on a selected slice.
- `Cell.estimate_volume()` is a deterministic, universe-local adaptive interval
  estimate with explicit lower/upper bounds and an unresolved-volume receipt.
  Stochastic physical-placement estimates are separate analysis operations and
  report their sampling uncertainty.
- Imported cells expose a reconstructed or C-backed region view, but not every piece of original input formatting is preserved.
- The Python API may still change before a stable release.

## Point Query Names

Use `model.cell_at(x, y, z)` for normal "what material/cell is here?" queries. It returns the terminal cell reached after following universe fills.

Use `model.cell_path_at(x, y, z)` when debugging nested universes. It returns the full containment path, ordered from the outermost cell to the innermost cell, with `cell.depth` set on each result.

## 0.2 stabilization migration notes

- Retained `Cell` objects now follow logical cells across compaction and
  renumbering. Access after removal raises `ReferenceError`; a reused numeric ID
  is a new identity. Filtered collections keep their original identities and
  omit deleted members instead of retargeting array slots.
- Reusing one surface ID with different geometry or boundary metadata raises
  `ValueError`. Native-backed imported regions and model-owned `Material`,
  `Universe`, and `Transform` objects cannot be passed to another model.
- All built-in surface evaluation now uses libalea's checked standalone
  evaluator. `Box`, `WED`, `REC`, and `RHP` therefore return meaningful signed
  implicit values; code that relied on their former placeholder zero result
  must be corrected. Magnitudes are not generally Euclidean distances.
  RPP now returns the maximum face constraint instead of Euclidean corner
  distance, ELL returns its normalized quadratic implicit value, and RCC/TRC
  include cap constraints. Code should use the sign unless it explicitly knows
  the primitive's equation.
- The Y-axis slice plane now publishes the positive-Y basis normal, matching
  its `y - value` signed coordinate and the positive X/Y/Z axis convention.
- Particle importance is a mapping keyed by `neutron`, `photon`, and `electron`,
  not a scalar. Values must be finite and non-negative.
- Serpent export rejects non-transmissive per-surface boundaries because the
  current exporter cannot represent them faithfully.
