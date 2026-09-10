# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Rendering, inspection, and Panel/Bokeh interactive viewing for aleathor.

Core rendering and inspection remain available without displaying a UI. The
Panel component is imported lazily when ``show()`` is called.
"""

from __future__ import annotations

from .state import ViewerState
from .plane import SlicePlane
from .profiling import ViewerPerformanceEvent, ViewerPerformanceProfiler
from .viewport import Viewport2D
from .render import ContourSegments, RenderRequest, RenderResult, SliceRenderService
from .selection import SelectionSet, SelectedPoint
from .ray_slice import RaySliceResult, RaySliceValidationResult, trace_ray_slice, validate_ray_slice
from .viewer import SliceViewer, viewer


def lost_particle_report_view(report, *, model=None, location_extent=100.0,
                              location_pixel_size=(500, 500)):
    """Create a notebook report with optional synchronized 2D geometry."""
    from .lost_particle_report import lost_particle_report_view as build
    return build(
        report, model=model, location_extent=location_extent,
        location_pixel_size=location_pixel_size)

__all__ = [
    "ViewerState",
    "SlicePlane",
    "ViewerPerformanceEvent",
    "ViewerPerformanceProfiler",
    "Viewport2D",
    "ContourSegments",
    "RenderRequest",
    "RenderResult",
    "SelectionSet",
    "SelectedPoint",
    "RaySliceResult",
    "RaySliceValidationResult",
    "trace_ray_slice",
    "validate_ray_slice",
    "SliceRenderService",
    "SliceViewer",
    "viewer",
    "lost_particle_report_view",
]
