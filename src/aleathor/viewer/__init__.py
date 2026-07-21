# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Interactive viewer support for aleathor models.

The viewer package is intentionally optional. Core render and inspection code is
available with aleathor's base dependencies; notebook backends import their GUI
dependencies lazily when ``show()`` is called.
"""

from __future__ import annotations

from .state import ViewerState
from .plane import SlicePlane
from .render import RenderRequest, RenderResult, SliceRenderService
from .selection import SelectionSet, SelectedPoint
from .ray_slice import RaySliceResult, RaySliceValidationResult, trace_ray_slice, validate_ray_slice
from .viewer import SliceViewer, viewer

__all__ = [
    "ViewerState",
    "SlicePlane",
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
]
