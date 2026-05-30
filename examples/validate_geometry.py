#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Giovanni MARIANO
#
# SPDX-License-Identifier: MPL-2.0

"""
Transport-style geometry validation example.

Builds three small models that exercise the validator:
  1. a clean, fully nested geometry (no errors),
  2. a nested-overlap geometry (inner cell not excluded from the outer cell),
  3. a geometry with an undefined gap between two shells,

runs the validator on each, prints a structured summary, and -- if Matplotlib
is available -- saves a slice with the validator errors overlaid.

Usage:
    python validate_geometry.py [output_dir]
"""

import sys

import aleathor as ath


def clean_model():
    m = ath.Model("clean")
    a = ath.Sphere(0, 0, 0, radius=3.0)
    b = ath.Sphere(0, 0, 0, radius=6.0)
    m.add_cell(region=-a, material=1, density=1.0, name="core")
    m.add_cell(region=-b & +a, material=2, density=1.0, name="shell")
    return m


def overlap_model():
    m = ath.Model("overlap")
    big = ath.Sphere(0, 0, 0, radius=8.0)
    small = ath.Sphere(0, 0, 0, radius=3.0)
    # 'big' does not exclude 'small': the inner sphere volume is claimed twice.
    m.add_cell(region=-big, material=1, density=1.0, name="big")
    m.add_cell(region=-small, material=2, density=2.0, name="small")
    return m


def gap_model():
    m = ath.Model("gap")
    s2 = ath.Sphere(0, 0, 0, radius=2.0)
    s4 = ath.Sphere(0, 0, 0, radius=4.0)
    s6 = ath.Sphere(0, 0, 0, radius=6.0)
    m.add_cell(region=-s2, material=1, density=1.0, name="core")
    # Nothing fills 2 < r < 4: an undefined gap.
    m.add_cell(region=-s6 & +s4, material=2, density=1.0, name="shell")
    return m


def report(name, result):
    print(f"\n=== {name} ===")
    print(f"  {result!r}")
    print(f"  summary: {result.summary}")
    print(f"  stats:   {result.stats}")
    if result:
        e = result.errors[0]
        print(f"  first error: type={e['type']} prev_cell={e['previous_cell_id']} "
              f"surface={e['surface_id']} at sample_point={e['sample_point']}")


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."

    # Clean geometry: allow exterior void since there is no graveyard, so rays
    # leaving the outer sphere are not reported as undefined.
    report("clean (exterior void allowed)",
           clean_model().analysis.validate_geometry(
               ray_count=5000, seed=1, allow_exterior_void=True))

    overlaps = overlap_model().analysis.validate_geometry(
        ray_count=5000, seed=1, allow_exterior_void=True)
    report("nested overlap", overlaps)

    report("undefined gap",
           gap_model().analysis.validate_geometry(
               ray_count=5000, seed=1, allow_exterior_void=False))

    # Optional: overlay validator errors on a slice.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not available; skipping plot)")
        return

    model = overlap_model()
    fig, ax = plt.subplots(figsize=(6, 6))
    model.plot(axis="z", value=0.0, bounds=(-10, 10, -10, 10),
               error_mode="full", error_layers="lines", ax=ax)
    ath.plot_validation_overlay(ax, overlaps, axis="z", value=0.0, legend=True)
    path = f"{out_dir.rstrip('/')}/validation_overlay.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nSaved overlay plot to {path}")


if __name__ == "__main__":
    main()
