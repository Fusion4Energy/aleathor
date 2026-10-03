<!--
SPDX-FileCopyrightText: 2026 F4E

SPDX-License-Identifier: EUPL-1.2
-->

# Tutorial

This tutorial shows the current aleathor workflow: build or load a CSG model, query it, plot slices, trace rays, and export results. The API is still alpha, so conversion and large-model workflows should be validated against your transport code before production use.

All examples assume:

```python
import aleathor as ath
```

## 1. Build A Small Model

You can start from an existing MCNP/OpenMC file, but a small Python-built model is the clearest first example:

```python
model = ath.Model("Sphere in box")

sphere = ath.Sphere(0, 0, 0, radius=5.0)
box = ath.RPP(-10, 10, -10, 10, -10, 10)

fuel = -sphere
moderator = -box & +sphere

model.add_cell(fuel, material=1, density=10.5, name="fuel")
model.add_cell(moderator, material=2, density=1.0, name="moderator")

print(model)
```

In Python, `density` is a positive magnitude. By default it is treated as mass density (`density_unit="g/cm3"`), which is written with MCNP's negative density syntax on export. Use `density_unit="atoms/b-cm"` for atom density.

## 2. Define Materials

For exports to include material cards, you must define materials. The simplest pattern is to let aleathor assign the IDs:

```python
fuel_mat = model.add_material(name="UO2", density=10.97)
fuel_mat.add_nuclide(92235, 0.045, "80c")   # ZAID, fraction, library suffix
fuel_mat.add_nuclide(92238, 0.955, "80c")
fuel_mat.add_element(8, 2.0)                # natural oxygen

water = model.add_material(name="Light water", density=0.997)
water.weight_fractions = True                # switch to weight fractions
water.add_element(1, 0.111)
water.add_element(8, 0.889)
```

`add_material(...)` returns a `Material` you keep as a Python reference, just like the surface objects. Pass it directly to `add_cell` — you do not need to track the numeric ID:

```python
model.add_cell(fuel,      material=fuel_mat, density=10.97, name="fuel")
model.add_cell(moderator, material=water,    density=0.997, name="moderator")
```

If you need to match an existing numbering (typically when extending an MCNP input you have loaded), pass the ID explicitly:

```python
model.add_material(7, name="Steel", density=7.8)   # forces ID = 7
```

For homogenized regions, build a mixture from existing materials:

```python
mix = model.add_mixture([fuel_mat.id, water.id], [0.7, 0.3], name="fuel-water mix")
```

## 3. Load Existing Geometry

For real work, the usual entry point is an existing geometry file:

```python
model = ath.load("geometry.inp")       # MCNP by default
model = ath.load("geometry.xml")       # OpenMC from .xml extension
```

You can also be explicit:

```python
model = ath.read_mcnp("geometry.inp")
model = ath.read_openmc("geometry.xml")
```

Or load MCNP text directly:

```python
mcnp_input = """1 1 -10.0 -1
2 0 1

1 SO 5.0

"""
model = ath.read_mcnp_string(mcnp_input)
```

The returned `Model` is ready for queries. Query acceleration is prepared automatically when needed.

## 4. Query Points

Use `cell_at()` for the normal "what is here?" question:

```python
cell = model.cell_at(0.0, 0.0, 0.0)
if cell is None:
    print("Point is in void or undefined space")
else:
    print(f"Cell {cell.id}, material {cell.material}, density {cell.density}")
```

Use `cell_path_at()` only when debugging nested universes and FILLs:

```python
for cell in model.cell_path_at(0.0, 0.0, 0.0):
    print(f"depth={cell.depth}: cell={cell.id}, universe={cell.universe}")
```

In a flat model this is usually a one-cell list. In a nested model it shows the path from the outer container to the terminal cell.

If you already know the cell ID:

```python
cell = model[1]              # Same as model.get_cell(1)
print(cell.material)
print(cell.bounds)
```

## 5. Filter Cells

`model.cells` is a `CellCollection`:

```python
for cell in model.cells:
    print(cell.id, cell.material, cell.universe)

fuel_cells   = model.cells.filter(material=1)      # accepts Material objects too
root_cells   = model.cells.filter(universe=0)
filled_cells = model.cells.exclude(fill=None)      # cells with any fill

# Operators: __gt, __ge, __lt, __le, __ne, __in, __between, __startswith, __endswith, __contains
dense   = model.cells.filter(density__gt=5.0)
mid     = model.cells.filter(density__between=(5, 15))
non_air = model.cells.exclude(material__in=[0, 7])

# Predicate escape hatch
named = model.cells.where(lambda c: c.name and c.name.startswith("fuel"))

print(model.cells.ids())                # list, in iteration order
print(model.cells.unique_materials())   # set of distinct material IDs
print(model.cells.unique_universes())   # set of distinct universe IDs
print(fuel_cells.count(), fuel_cells.first())
```

Prefer `model.cells` for user code; it returns `Cell` views rather than backend indices.

## 6. Plot Slices

Plotting is installed with aleathor and uses matplotlib/numpy.

```python
model.plot(axis="z", value=0, bounds=(-10, 10, -10, 10))
model.plot(axis="y", value=0, bounds=(-10, 10, -10, 10))
model.plot(axis="x", value=0, bounds=(-10, 10, -10, 10))
```

Useful options:

```python
model.plot(axis="z", value=0, bounds=(-10, 10, -10, 10), color_by="material")
model.plot(axis="z", value=0, bounds=(-10, 10, -10, 10), color_by="density")

model.plot(
    axis="z",
    value=0,
    bounds=(-10, 10, -10, 10),
    color_by="material",
    show_legend=True,
    contour_by="cell",
)

model.plot_views(bounds=(-10, 10, -10, 10, -10, 10), save="views.png")
```

![Material slice at z = 0](assets/tutorial_slice_materials.png)

For raw slice data:

```python
grid = model.slice.grid(
    axis="z",
    value=0,
    bounds=(-10, 10, -10, 10),
    resolution=(200, 200),
)

cell_ids = grid["cell_ids"]
material_ids = grid["material_ids"]

```

For arbitrary planes, use `origin`, `normal`, and optionally `up`:

```python
model.plot(
    origin=(0, 0, 0),
    normal=(1, 1, 0),
    up=(0, 0, 1),
    bounds=(-10, 10, -10, 10),
)
```

## 7. Trace Rays

Trace from an origin along a direction:

```python
trace = model.trace(
    origin=(-10, 0, 0),
    direction=(1, 0, 0),
    max_distance=20,
)

for seg in trace:
    if seg.cell is None:
        print(f"void: {seg.length:.3f}")
    else:
        print(f"cell {seg.cell.id}: material {seg.material}, length {seg.length:.3f}")
```

Or trace between two points:

```python
trace = model.trace(start=(-10, 0, 0), end=(10, 0, 0))
```

Analyze the result:

```python
print(trace.path_length())              # Total non-void path length
print(trace.path_length(material=1))    # Path through material 1
print(trace.materials_hit())
print(trace.cells_hit())
```

The point-to-point and origin/direction forms are mutually exclusive. A zero
direction or zero-length segment raises `ValueError` instead of producing an
empty result.

![Ray trace through the model](assets/tutorial_trace.png)

## 8. Mutate Cells

Cells are C-backed views. Property setters update the C backend directly:

```python
cell = model[1]
cell.material = 3
cell.density = 7.8
cell.density_unit = "g/cm3"
cell.name = "steel"
```

You can also update through the model:

```python
model.update_cell(1, material=3, density=7.8)
```

FILL can be changed through the `Cell` view:

```python
cell.fill_with(5)    # set FILL universe
cell.unfill()        # remove FILL
```

## 9. Universes And FILLs

Define reusable geometry in one universe, then fill a container cell with that universe:

```python
pin = ath.Model("Pin")

fuel = ath.Sphere(0, 0, 0, radius=0.4)
clad = ath.ZCylinder(0, 0, radius=0.5)
box = ath.RPP(-1, 1, -1, 1, -1, 1)

pin.add_cell(-fuel, material=1, density=10.0, universe=1, name="fuel")
pin.add_cell(-clad & +fuel, material=2, density=6.5, universe=1, name="clad")
pin.add_cell(-box, fill=1, universe=0, name="pin container")

print(pin.cell_at(0, 0, 0))
print([c.id for c in pin.cell_path_at(0, 0, 0)])
```

`cell_at()` returns the terminal cell. `cell_path_at()` shows the parent/container cells as well.

## 10. Export

Use `save()` and let aleathor choose the format from the extension:

```python
model.save("geometry.inp")      # MCNP
model.save("geometry.xml")      # OpenMC
model.save("geometry.alea.xml") # Native ALEA XML
model.save("geometry.serp")     # Serpent
```

MCNP text can also be generated as a string:

```python
mcnp_text = model.to_mcnp_string()
```

Format conversion uses the same load/save API, but remains alpha:

```python
model = ath.load("input.inp")
model.save("geometry.xml")
```

Always inspect and validate converted output before using it for production transport runs.

The explicit methods `export_mcnp()`, `export_openmc()`, `export_alea()`, and
`export_serpent()` are also available when you do not want extension-based
detection.

## 11. Validation

Use the structured geometry validator to find overlaps and other ownership
errors:

```python
result = model.analysis.validate_geometry(ray_count=10_000)
for error in result.errors:
    if error["type"] == "overlap_after_crossing":
        print(error)
```

Slice-level checks can mark overlap or undefined pixels:

```python
grid = model.analysis.coverage_grid(
    axis="z",
    value=0,
    bounds=(-10, 10, -10, 10),
    resolution=(200, 200),
)

refined = model.slice.refine_tile_coverage(grid)
report = model.slice.diagnostic_components(refined)
```

For an interactive investigation, open `ath.viewer(model)` and expand **Geometry
issues**. Each completed check is retained for the notebook session. Changing
slice hides an incompatible check without deleting it; returning to that plane
restores the latest compatible evidence. Selecting a finding renders its local
bounds rather than merely enlarging the overview raster.

Use **Verify this area** to create a linked child check. This does not change the
coverage or completion of its parent check. **Reviewed** and **Needs
investigation** are manual annotations and likewise never alter the computed
diagnostic verdict. Witness rechecks are retained as follow-up history instead
of replacing the original evidence.

The findings browser organizes similar boundary evidence into related families
without claiming that disconnected occurrences form one physical defect. Expand
the selection with Previous/Next sample when several retained witnesses support
the family. For overlaps, the row names the actual after-side owner cells rather
than showing an internal unresolved-cell value. The plot-adjacent explanation
uses A for the before sample, a star for the retained boundary witness, and B for
the after sample. **Context**, **Inspect closer**, and **Check overview** each
rerender their requested bounds; use **Show all evidence** when queued pages and
other findings are useful alongside the selected evidence.

After **Verify full 2D arrangement** is started, the viewer automatically
continues across bounded native batches. Completed evidence is published between
batches, and a finding selected during native work is rendered at the next safe
boundary. **Pause verification** requests a cooperative stop and retains completed
progress. A later **Resume paused verification** continues the captured check
scope and numerical policy. The advanced saved-run limit exists for deliberately
bounded or legacy workflows; zero means continuous execution.

**Save investigation** writes a compact JSON workspace containing checks,
links, annotations, findings, and continuation state, but not large diagnostic
raster arrays. A workspace reloaded against the same strongly identified source
model can continue; if source compatibility cannot be proven, it opens as
read-only historical evidence. This workspace is distinct from a diagnostic
receipt and from an arrangement checkpoint.

## 12. Mesh Sampling And Export

Sample a structured mesh without writing a file:

```python
mesh = model.mesh.sample(
    nx=50,
    ny=50,
    nz=50,
    bounds=(-10, 10, -10, 10, -10, 10),
)

materials = mesh["material_ids"]
cells = mesh["cell_ids"]
mixed = mesh["mixed_flags"]
fractions = mesh["dominant_fractions"]
```

For large structured models, axis-aligned track-length sampling is available.
`ray_grid=(4, 4)` places a regular 4-by-4 grid of rays at sub-face centers in
every transverse voxel-face tile. Each ray crosses a complete mesh column:

```python
mesh = model.mesh.sample(
    nx=180,
    ny=180,
    nz=100,
    bounds=(-1800, 1800, -1800, 1800, -1000, 1000),
    sampling_mode="ray",
    ray_grid=(4, 4),
    ray_directions=("x", "y", "z"),
    workers=0,
)

# Sparse material fractions for voxel i.
i = 0
begin, end = mesh["fraction_offsets"][i:i + 2]
material_ids = mesh["fraction_material_ids"][begin:end]
material_fractions = mesh["fraction_values"][begin:end]

# Sparse concrete-cell fractions for the same voxel.
begin, end = mesh["cell_fraction_offsets"][i:i + 2]
cell_ids = mesh["cell_fraction_cell_ids"][begin:end]
cell_materials = mesh["cell_fraction_material_ids"][begin:end]
cell_fractions = mesh["cell_fraction_values"][begin:end]
```

Ray fractions are normalized track-length estimates. A ray grid of `(u, v)`
uses `u * v` rays per requested direction and voxel. Origins are placed at the
centers of regular sub-face tiles, never on a mesh boundary.

Choose Sobol origins when you want to increase coverage without requiring a
square tensor grid:

```python
mesh = model.mesh.sample(
    nx=180, ny=180, nz=100,
    bounds=(-1800, 1800, -1800, 1800, -1000, 1000),
    sampling_mode="ray",
    ray_sampling="sobol",
    ray_samples=64,
    sampling_seed=20260903,
    workers=0,
)
```

Or provide a reusable face pattern in normalized coordinates. Coordinates must
lie strictly inside the unit face so rays do not start on tile boundaries:

```python
mesh = model.mesh.sample(
    nx=180, ny=180, nz=100,
    bounds=(-1800, 1800, -1800, 1800, -1000, 1000),
    sampling_mode="ray",
    ray_sampling="custom",
    ray_points=((0.25, 0.25), (0.75, 0.25),
                (0.25, 0.75), (0.75, 0.75)),
    workers=0,
)
```

`sample_adaptive` returns these same packed material and concrete-cell
fractions for every internal and leaf octree cell. Index them with the adaptive
cell-array index in exactly the same way as the structured example above.

Use deterministic stratified or adaptive composition estimates, select retained
diagnostics, or provide nonuniform node positions:

```python
mesh = model.mesh.sample(
    x_nodes=(-10, -5, -1, 0, 1, 5, 10),
    y_nodes=(-10, 0, 10),
    z_nodes=(-10, 0, 10),
    sampling_mode="adaptive",
    target_error=0.02,
    workers=0,
    fields=("material_ids", "cell_ids", "mixed_flags",
            "dominant_fractions", "estimated_errors"),
)
```

Export to Gmsh or VTK:

```python
model.mesh.export(
    "geometry.msh",
    nx=50,
    ny=50,
    nz=50,
    bounds=(-10, 10, -10, 10, -10, 10),
)

model.mesh.export(
    "geometry.vtk",
    nx=50,
    ny=50,
    nz=50,
    bounds=(-10, 10, -10, 10, -10, 10),
    format="vtk",
)
```

Build a nonconforming adaptive octree when refinement should also change the
mesh topology:

```python
adaptive = model.mesh.sample_adaptive(
    bounds=(-10, 10, -10, 10, -10, 10),
    max_grid_depth=4,
    max_cells=250_000,
)

leaf_bounds = adaptive["bounds"][adaptive["is_leaf"].astype(bool)]

model.mesh.export_adaptive(
    "geometry-adaptive.msh",
    bounds=(-10, 10, -10, 10, -10, 10),
)
```

## 13. Advanced Operations

These are useful once you are working on larger or imported models:

```python
stats = model.repair.simplify()
model.repair.expand_macrobodies()
model.repair.tighten_bboxes(tolerance=1.0)
```

`model.repair.simplify()` performs fast symbolic rewrites over all cells. For
spatial simplification with explicit equivalence proofs, first run a read-only
model proposal and then opt into one transactional mutation:

```python
proposal = model.repair.simplify(
    method="octree_proof",
    universe=0,       # optional universe-local definition filter
    workers=4,
)
if proposal.changed and proposal.complete:
    applied = model.repair.simplify(
        method="octree_proof", universe=0, workers=4, apply=True)
```

Use `cells=[10, 20]` to select cell IDs. For an unbounded definition whose
complete domain you know, pass a per-cell assertion such as
`bounds={10: (-5, 5, -5, 5, -5, 5)}`. For a single definition, the equivalent
convenience API is `model.cells[10].simplify()`.

The octree is only a proof mechanism; it does not approximate the geometry.
`expand_macrobodies()` turns MCNP macrobodies into primitive surfaces where
supported; `tighten_bboxes()` improves cell bounding boxes used by spatial
queries.

## 14. Logging

```python
ath.enable_logging()
ath.set_log_level(ath.LOG_DEBUG)
ath.disable_logging()
```

## Next Steps

- Read [Concepts](CONCEPTS.md) for surfaces, sense, regions, cells, and universes.
- Read [API Reference](API.md) for the complete public API.
- Read [Current Status](STATUS.md) for alpha-stage caveats.

For runnable, end-to-end examples, see `examples/` in the repository:

- `examples/01_getting_started.ipynb` — build a PWR pin cell with materials, plot, and export.
- `examples/02_loading_and_querying.ipynb` — load an MCNP input and inspect cells.
- `examples/03_cell_mutation.ipynb` — mutation, FILLs, and a density parameter study via ray tracing.
- `examples/04_visualization.ipynb` — slices, multi-view, arbitrary planes, and ray-path bar charts (`trace.plot()`).
- `examples/05_advanced.ipynb` — surfaces, enclosed volume estimation, mixtures, void generation, proof-assisted simplification, and backend configuration.
- `examples/06_nuclear_data.ipynb` — optional ACE-backed pointwise and macroscopic cross sections.
- `examples/07_jupyter_viewer.ipynb` — self-contained interactive Panel/Bokeh slice viewer.
- `examples/08_trace_and_trace_many.ipynb` — hierarchical single and batched ray tracing.
- `examples/09_plot_ray_slice.ipynb` — ray-traced slices and diagnostic overlays.
- `examples/12_render_3d.ipynb` — 3-D viewer controls, clipping, material/cell/density filters, auxiliary buffers, and PNG export.
- `examples/13_coverage_diagnostics.ipynb` — advanced ownership along sampled rays and required-domain semantics; not exhaustive slice/model verification.
- `examples/14_filtering.ipynb` — declarative cell filtering and collection helpers.
- `examples/15_jupyter_geometry_diagnostics.ipynb` — interactive Geometry check, required-area policy, location navigation, and evidence export.
- `examples/16_lost_particle_analysis.ipynb` — parse MCNP `outp` lost-particle records and diagnose them against a model.
- `examples/17_neutron_to_photon_response.ipynb` — optional ACE-backed photon responses, prescribed fluxes, and source attribution.
- `examples/18_engineering_and_detector_analysis.ipynb` — cell material responses and local rates under a prescribed flux; no detector transport.
- `examples/19_verified_slice_geometry_errors.ipynb` — `model.plot(errors=True)`, native slice scans, and classification receipts.
- `examples/cheatsheet.py` — selected public API workflows as a copy-paste reference.
- `examples/README.md` — maintained-example index, learning paths, and execution instructions.
