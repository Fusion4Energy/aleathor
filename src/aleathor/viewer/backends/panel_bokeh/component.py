# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Top-level declarative Panel component for a slice session."""

from __future__ import annotations

import panel as pn

from .view import PanelBokehView


class PanelSliceViewer(pn.viewable.Viewer):
    """Notebook-composable Panel shell for one :class:`SliceSession`.

    The existing Bokeh integration remains behind a single contained adapter
    during the staged migration. Subsequent component work moves control
    composition and reactive bindings out of that adapter without changing
    the shell's public behavior.
    """

    def __init__(self, session, context=None, **params):
        super().__init__(**params)
        self.session = session
        self.context = context
        self._bokeh_view = PanelBokehView(session, context=context)
        self._layout = None

    def __panel__(self):
        if self._layout is None:
            self._layout = self._bokeh_view.show()
        return self._layout

    def clear_selection_markers(self) -> None:
        self._bokeh_view.clear_selection_markers()

    def close(self) -> None:
        """Dispose contained presentation resources; safe to call repeatedly."""
        self._bokeh_view.close()
        if self.context is not None:
            self.context.close()
        self._layout = None
