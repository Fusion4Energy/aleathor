# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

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


def test_trace_many_uses_parallel_compact_batch_with_paths():
    model = _surface_trace_model()
    origins = [(-15, 0, 0), (15, 0, 0)]
    directions = [(1, 0, 0), (-1, 0, 0)]

    traces = model.trace_many(
        origins, directions, max_distance=30, include_paths=True)

    assert len(traces) == 2
    assert all(len(trace) == 5 for trace in traces)
    assert all(segment.path for trace in traces for segment in trace
               if segment.cell is not None)
    assert all(entry.cell is not None
               for trace in traces for segment in trace
               for entry in segment.path)
    assert [segment.cell.id if segment.cell else None
            for segment in traces[0]] == [
        segment.cell.id if segment.cell else None for segment in traces[1]]
