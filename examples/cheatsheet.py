#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Giovanni MARIANO
#
# SPDX-License-Identifier: MPL-2.0

"""
aleathor cheatsheet — the public API in one file.

Audience: MCNP/OpenMC users who already know CSG. This file is a
copy-paste reference, not a tutorial. Each section is independent;
run a single block to see it work.

The guided learning path is in 01..06_*.ipynb. See README.md for the
order and OpenMC ↔ aleathor mapping.
"""

import aleathor as ath

# -----------------------------------------------------------------------------
# 1. Build a model from scratch
# -----------------------------------------------------------------------------
model = ath.Model("Pin cell")

# Materials — IDs are auto-assigned (pass an explicit int only when you need
# to match an existing numbering). Atom fractions by default; set
# weight_fractions=True for wt%.
fuel = model.add_material(name="UO2", density=10.97)
fuel.add_nuclide(92235, 0.045, "80c")
fuel.add_nuclide(92238, 0.955, "80c")
fuel.add_element(8, 2.0)                       # natural oxygen

clad = model.add_material(name="Zircaloy-4", density=6.56)
clad.weight_fractions = True
clad.add_element(40, 0.9823)
clad.add_element(50, 0.0145)

water = model.add_material(name="Water", density=0.997)
water.add_element(1, 2.0); water.add_element(8, 1.0)

# Surfaces (MCNP/OpenMC names: planes, cylinders, spheres, cones, tori, macrobodies).
pellet = ath.ZCylinder(0, 0, radius=0.41)
gap    = ath.ZCylinder(0, 0, radius=0.42)
outer  = ath.ZCylinder(0, 0, radius=0.48)
box    = ath.RPP(-0.63, 0.63, -0.63, 0.63, -1, 1)

# Cells — CSG operators: -surf (inside), +surf (outside), &, |, ~
model.add_cell(region=-pellet,         material=fuel,  density=10.97, name="fuel")
model.add_cell(region=-gap & +pellet,  material=0,     density=0,     name="gap")
model.add_cell(region=-outer & +gap,   material=clad,  density=6.56,  name="clad")
model.add_cell(region=-box & +outer,   material=water, density=0.997, name="moderator")

# -----------------------------------------------------------------------------
# 2. Load and save
# -----------------------------------------------------------------------------
# model = ath.load("input.inp")        # MCNP (auto-detected by extension)
# model = ath.load("geometry.xml")     # OpenMC
# model.save("out.inp")                # MCNP
# model.save("out.xml")                # OpenMC
# model.save("out.serp")               # Serpent

# -----------------------------------------------------------------------------
# 3. Query
# -----------------------------------------------------------------------------
model.cell_at(0, 0, 0)                 # innermost cell
model.cell_path_at(0, 0, 0)            # full lineage through FILL nesting
model[1].contains(0.3, 0, 0)           # point-in-cell test
model.cells.filter(material=1).ids()           # equality (accepts Material objects too)
model.cells.filter(universe=0)
model.cells.exclude(fill=None)                 # cells that have any fill
model.cells.filter(density__between=(5, 15))   # range / __gt / __lt / __in / __ne
model.cells.exclude(material=0)                # non-void
model.cells.where(lambda c: c.is_filled)       # arbitrary predicate
model.cells.unique_materials()                 # set of distinct material IDs
model.cells.first(); model.cells.one(); model.cells.count()
model.materials                                # list of Material
model.get_material(1).nuclides

# -----------------------------------------------------------------------------
# 4. Mutate (cells and materials are live — changes mark the model dirty)
# -----------------------------------------------------------------------------
cell = model[2]
cell.material = 3
cell.density = 8.0
cell.importance = 0.5
cell.name = "renamed"
cell.fill_with(7)                      # set FILL universe
cell.unfill()

mat = model.get_material(2)
mat.density = 6.6
mat.expand_elements()                  # element → explicit nuclides

# -----------------------------------------------------------------------------
# 5. Trace a ray
# -----------------------------------------------------------------------------
trace = model.trace(start=(-1, 0, 0), end=(1, 0, 0))
for seg in trace:
    if seg.length < 1e10:
        print(seg.cell.name if seg.cell else "void", seg.length, "cm")
trace.path_length(material=1)          # total path in material 1

# -----------------------------------------------------------------------------
# 6. Plot
# -----------------------------------------------------------------------------
# model.plot(axis="z", value=0, bounds=(-1, 1, -1, 1))
# model.plot(axis="z", value=0, bounds=(-1, 1, -1, 1),
#            color_by="material", show_legend=True)
# model.plot_views(bounds=(-1, 1, -1, 1, -1, 1), save="views.png")
#
# Arbitrary plane:
# model.plot(origin=(0, 0, 0), normal=(1, 1, 0), up=(0, 0, 1),
#            bounds=(-1, 1, -1, 1))
#
# Ray-path bar plot (wide figsize → line-of-sight layout):
# trace.plot(figsize=(20, 1.5))

# -----------------------------------------------------------------------------
# 7. Analysis & repair
# -----------------------------------------------------------------------------
model.validate()                                 # list of issue strings
model.analysis.bounding_sphere()                 # (cx, cy, cz, r)
model.analysis.estimate_cell_volumes(n_rays=50_000)
model.analysis.find_overlaps(max_pairs=20)
model.repair.simplify()
model.repair.tighten_bboxes(tolerance=1.0)

# -----------------------------------------------------------------------------
# 8. Sub-region extraction and mixtures
# -----------------------------------------------------------------------------
# sub = model.extract_region((-5, 5, -5, 5, -5, 5))
# mix_id = model.add_mixture([1, 2], [0.85, 0.15], new_id=10, name="UO2-Zirc")

# -----------------------------------------------------------------------------
# 9. Void generation (octree fill of undefined space)
# -----------------------------------------------------------------------------
# voids = model.void.generate(region=-box, max_depth=4, min_size=0.5)
# voids.merge()
# model.void.add(voids)                  # commit as material-0 cells

# -----------------------------------------------------------------------------
# 10. Nuclear data (xsdir + ACE)
# -----------------------------------------------------------------------------
# from aleathor.nucdata import XsDir, Nuclide, NucMaterial, Multigroup
# xs = XsDir("/path/to/xsdir")
# u235 = Nuclide(xs, "92235.80c")
# u235.xs_total(1.0); u235.xs_reaction(18, 1.0); u235.nu_bar(1.0)
# u238 = Nuclide(xs, "92238.80c", cached=False)
# u238.doppler_broaden(5.17e-8)          # kT in MeV
#
# fuel_xs = NucMaterial()
# fuel_xs.add(u235, 0.001105); fuel_xs.add(u238, 0.02234)
# fuel_xs.xs_total(0.0253e-6); fuel_xs.mean_free_path(1.0)
#
# mg = Multigroup([20.0, 0.821, 5.53e-3, 6.25e-7, 1e-11])
# mg.collapse(u235); mg.get_data()

# -----------------------------------------------------------------------------
# 11. Backend config / logging
# -----------------------------------------------------------------------------
# model.backend.config = {"log_level": 3, "abs_tol": 1e-9}
# ath.enable_logging(); ath.set_log_level(ath.LOG_DEBUG)


if __name__ == "__main__":
    print(model)
    for c in model.cells:
        print(f"  Cell {c.id}: mat={c.material} rho={c.density:.3f} {c.name!r}")
