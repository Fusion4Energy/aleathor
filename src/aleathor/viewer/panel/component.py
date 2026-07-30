# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Top-level declarative Panel component for a slice viewer session."""

from __future__ import annotations

import panel as pn

from .view import PanelBokehView


class PanelSliceViewer(pn.viewable.Viewer):
    """Notebook-composable Panel shell for one slice-viewer session."""

    def __init__(self, session, context=None, **params):
        super().__init__(**params)
        self.session = session
        self.context = context
        self._bokeh_view = PanelBokehView(session, context=context)
        self._layout = None
        self._closed = False

    @classmethod
    def from_viewer(cls, viewer):
        """Create the fully initialized Panel component for ``viewer``."""
        from .context import FrontendContext
        from .session import SliceSession

        session = SliceSession(viewer)
        session.apply(plane=False, record_history=False)
        return cls(session, context=FrontendContext())

    def __panel__(self):
        if self._layout is None:
            self._layout = self._bokeh_view.show()
        return self._layout

    def clear_selection_markers(self) -> None:
        self._bokeh_view.clear_selection_markers()

    def set_external_result(self, result) -> None:
        """Display a result rendered through the programmatic viewer facade."""
        if not self._closed:
            self.session.set_external_result(result)

    def close(self) -> None:
        """Dispose all component-owned resources; safe to call repeatedly."""
        if self._closed:
            return
        self._closed = True
        self._bokeh_view.close()
        if self.context is not None:
            self.context.close()
        self.session.close()
        self._layout = None
