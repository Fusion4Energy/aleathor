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
from .viewer import SliceViewer, viewer

__all__ = [
    "ViewerState",
    "SlicePlane",
    "RenderRequest",
    "RenderResult",
    "SelectionSet",
    "SelectedPoint",
    "SliceRenderService",
    "SliceViewer",
    "viewer",
]
