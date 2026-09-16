# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Own the top-level Panel component and its lifetime.

``PanelSliceViewer`` is returned by ``JavaScriptSliceViewer.show()``. It is
the boundary that makes the viewer usable in a notebook or a Panel server.  It
owns one duplicated session, one frontend context, and one Canvas view; closing it
must close all three exactly once.  Add a new top-level integration here, not
in the computational viewer facade.  Keep widget binding and layout details in
``view.py`` and session commands in ``session.py``.
"""

from __future__ import annotations

import panel as pn

from .full_view import PanelCanvasView


class PanelSliceViewer(pn.viewable.Viewer):
    """Notebook-composable Panel shell for one slice-viewer session."""

    def __init__(self, session, context=None, *, compact=False, **params):
        super().__init__(**params)
        self.session = session
        self.context = context
        self._canvas_view = PanelCanvasView(
            session, context=context, compact=compact)
        self._layout = None
        self._closed = False

    @classmethod
    def from_viewer(cls, viewer, *, compact=False):
        """Create the fully initialized Panel component for ``viewer``."""
        from .context import FrontendContext
        from .session import SliceSession

        session = SliceSession(viewer)
        session.apply(plane=False, record_history=False)
        return cls(session, context=FrontendContext(), compact=compact)

    def __panel__(self):
        if self._layout is None:
            self._layout = self._canvas_view.show()
        return self._layout

    def clear_selection_markers(self) -> None:
        self._canvas_view.clear_selection_markers()

    def set_external_result(self, result) -> None:
        """Display a result rendered through the programmatic viewer facade."""
        if not self._closed:
            self.session.set_external_result(result)

    def set_external_points(self, data) -> None:
        """Display caller-owned markers over the geometry slice."""
        if not self._closed:
            self._canvas_view.set_external_points(data)

    def close(self) -> None:
        """Dispose all component-owned resources; safe to call repeatedly."""
        if self._closed:
            return
        self._closed = True
        self._canvas_view.close()
        if self.context is not None:
            self.context.close()
        self.session.close()
        self._layout = None
