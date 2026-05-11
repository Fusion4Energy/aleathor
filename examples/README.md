# aleathor examples

This directory has two kinds of files:

- **Notebooks (`01_*.ipynb` … `06_*.ipynb`)** — a guided tour. Read in order.
- **Scripts (`*.py`)** — copy-paste reference and standalone tools.

If you already know MCNP or OpenMC, skim the **OpenMC ↔ aleathor** table
below first, then open `cheatsheet.py` to see the API in one page. The
notebooks add narrative and runnable plots.

---

## Notebooks (learning track)

| #  | Notebook                          | What you learn                                                                 |
|----|-----------------------------------|--------------------------------------------------------------------------------|
| 01 | `01_getting_started.ipynb`        | Build a PWR pin cell from scratch: materials, surfaces, CSG cells, plot, MCNP export. |
| 02 | `02_loading_and_querying.ipynb`   | Load an existing MCNP input, inspect cells/materials, filter via `CellCollection`. |
| 03 | `03_cell_mutation.ipynb`          | Mutate cells/materials, fill with universes, run a density parameter study via ray tracing. |
| 04 | `04_visualization.ipynb`          | Axis-aligned and arbitrary-plane slices, multi-view layout, ray-path plots, slice stats. |
| 05 | `05_advanced.ipynb`               | Surface gallery, volume estimation, sub-region extraction, mixtures, validation, void generation. |
| 06 | `06_nuclear_data.ipynb`           | xsdir + ACE workflow: pointwise XS, multigroup collapse, Doppler broadening, MC sampling. |

Notebook 06 needs ACE data and a real `xsdir` path — edit the
`XsDir("/path/to/xsdir")` line before running.

## Scripts

| File                  | Purpose                                                                              |
|-----------------------|--------------------------------------------------------------------------------------|
| `cheatsheet.py`       | The full public API in ~150 lines. Look here first when you forget a method name.    |
| `plot_geometry.py`    | Standalone CLI plotter. Takes an MCNP/OpenMC file and renders slices. `--help` for options. |
| `step_to_mcnp.py`     | Convert a STEP file to MCNP via OCP (OpenCascade). Handles primitive surfaces only.  |

---

## OpenMC ↔ aleathor

| OpenMC concept                        | aleathor equivalent                                |
|---------------------------------------|----------------------------------------------------|
| `openmc.Material(name=...)`           | `model.add_material(name=..., density=...)` — ID auto-assigned, like surfaces |
| `mat.add_nuclide("U235", 0.045)`      | `mat.add_nuclide(92235, 0.045, "80c")`             |
| `mat.add_element("O", 2.0)`           | `mat.add_element(8, 2.0)`                          |
| `mat.set_density("g/cm3", ...)`       | `mat.density = ...` (g/cm³ default; pass `density_unit="atoms/b-cm"` to `add_cell` for atom density) |
| `openmc.ZCylinder(r=0.4)`             | `ath.ZCylinder(0, 0, radius=0.4)`                  |
| `-surface` (region inside)            | `-surface` (same)                                  |
| `+surface` (region outside)           | `+surface` (same)                                  |
| `region & region`                     | `&` (same)                                         |
| `region \| region`                    | `\|` (same)                                        |
| `~region`                             | `~` (same)                                         |
| `openmc.Cell(region=..., fill=mat)`   | `model.add_cell(region=..., material=mat)`         |
| `openmc.Universe(cells=[...])`        | `model.add_universe(id)` + `cell.universe = id`    |
| `cell.fill = universe`                | `cell.fill_with(universe_id)`                      |
| `Model.export_to_xml()`               | `model.save("out.xml")` or `model.export_openmc(...)` |
| `Geometry.find(point)`                | `model.cell_at(*point)` / `model.cell_path_at(*point)` |

## MCNP ↔ aleathor

| MCNP card             | aleathor                                                                  |
|-----------------------|---------------------------------------------------------------------------|
| `M1 92235.80c 0.045`  | `mat = model.add_material(1); mat.add_nuclide(92235, 0.045, "80c")`       |
| `1 1 -10.97 -10`      | `model.add_cell(region=-surf10, material=1, density=10.97)`               |
| `10 SO 5.0`           | `ath.Sphere(0, 0, 0, radius=5.0)`                                         |
| `RPP -10 10 -10 10 -10 10` | `ath.RPP(-10, 10, -10, 10, -10, 10)`                                 |
| `FILL=2` on a cell    | `cell.fill_with(2)`                                                       |
| `IMP:N=0.5`           | `cell.importance = 0.5`                                                   |

---

## Tips

- **Imports**: every notebook starts with `import aleathor as ath`. Some
  also import `matplotlib.pyplot as plt` and `numpy as np` for custom plots.
- **Density convention**: `density` is always positive (g/cm³ by default).
  Aleathor handles the MCNP sign convention internally on export.
- **Material as object vs ID**: `add_cell(..., material=...)` accepts either
  a `Material` returned by `add_material(...)` or its integer ID. Prefer the
  object form when building from scratch — IDs are auto-assigned, so you do
  not need to track them. Use integer IDs when extending a loaded model whose
  materials already have specific numbers.
- **Mutation**: changes to cells or materials are persisted in the
  Python-side `_CellData` and the C system is rebuilt on the next query.
  Filling set via `fill_with()` survives this rebuild.
