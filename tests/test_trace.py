# SPDX-FileCopyrightText: 2026 Giovanni MARIANO
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for ray trace results."""

import pytest


def _surface_trace_model():
    import aleathor as at

    model = at.Model("Trace surfaces")
    inner = at.Sphere(0, 0, 0, 5, surface_id=11)
    outer = at.Sphere(0, 0, 0, 10, surface_id=22)
    model.add_cell(region=-inner, material=1, density=1.0, name="inner")
    model.add_cell(region=+inner & -outer, material=2, density=2.0, name="outer")
    return model


@pytest.mark.parametrize("cell_aware", [False, True])
def test_trace_segments_expose_surface_ids(cell_aware):
    model = _surface_trace_model()

    trace = model.trace(
        origin=(-15, 0, 0),
        direction=(1, 0, 0),
        max_distance=30,
        cell_aware=cell_aware,
    )

    raw_exit_surface_ids = {
        seg["exit_surface_id"] for seg in trace._raw_segments
        if seg["exit_surface_id"] > 0
    }
    public_exit_surface_ids = {
        seg.exit_surface_id for seg in trace
        if seg.exit_surface_id > 0
    }

    assert {11, 22}.issubset(raw_exit_surface_ids)
    assert {11, 22}.issubset(public_exit_surface_ids)
