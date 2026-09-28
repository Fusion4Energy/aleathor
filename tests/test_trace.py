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


def test_trace_segments_expose_surface_ids():
    model = _surface_trace_model()

    trace = model.trace(
        origin=(-15, 0, 0),
        direction=(1, 0, 0),
        max_distance=30,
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


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"origin": (0, 0, 0), "direction": (0, 0, 0)}, "non-zero"),
        ({"start": (0, 0, 0), "end": (0, 0, 0)}, "distinct"),
        ({
            "origin": (0, 0, 0), "direction": (1, 0, 0),
            "start": (0, 0, 0), "end": (1, 0, 0),
        }, "not both"),
    ],
)
def test_trace_rejects_ambiguous_or_degenerate_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _surface_trace_model().trace(**kwargs)


def test_trace_distinguishes_unowned_space_from_material_void_cell():
    import aleathor as at

    model = at.Model()
    model.add_cell(-at.Sphere(0, 0, 0, 2), material=0)
    trace = model.trace(start=(-3, 0, 0), end=(3, 0, 0))

    owned_void = next(segment for segment in trace if segment.cell is not None)
    unowned = next(segment for segment in trace if segment.cell is None)
    assert owned_void.cell.is_material_void
    assert not owned_void.is_unowned
    assert unowned.is_unowned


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
