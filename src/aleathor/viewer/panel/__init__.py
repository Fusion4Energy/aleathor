# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Public entry point for the Panel/Bokeh slice viewer.

Only ``PanelSliceViewer`` is exported here.  ``SliceViewer.show()`` imports it
lazily so rendering and inspection code can be used without constructing a UI.
Keep this module intentionally small: adding Panel setup, state, or widgets
here would make importing the Panel package perform work unexpectedly.
"""

from .component import PanelSliceViewer

__all__ = ["PanelSliceViewer"]
