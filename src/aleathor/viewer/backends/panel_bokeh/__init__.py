# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Panel/Bokeh viewer backend."""

class PanelBokehBackend:
    """Backend adapter; all UI work lives in :class:`PanelBokehView`."""

    single_document = True

    def __init__(self):
        self.view_model = None
        self.view = None
        self._closed = False

    def show(self, viewer):
        from .component import PanelSliceViewer
        from .context import FrontendContext
        from .session import SliceSession

        if self._closed:
            raise RuntimeError("closed Panel backend cannot be shown")
        self._dispose_current()
        self.view_model = SliceSession(viewer)
        self.view_model.apply(plane=False, record_history=False)
        self.view = PanelSliceViewer(self.view_model, context=FrontendContext())
        return self.view

    def update_image(self, result):
        if not self._closed and self.view_model is not None:
            self.view_model.set_external_result(result)

    def update_legend(self, legend):
        """Compatibility hook; the Panel/Bokeh backend no longer shows a legend."""

    def set_busy(self, busy: bool) -> None:
        if busy and self.view_model is not None:
            self.view_model.status_text = "Rendering…"

    def clear_selection_markers(self) -> None:
        if self.view is not None:
            self.view.clear_selection_markers()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._dispose_current()

    def _dispose_current(self) -> None:
        """Close the current single-document component without closing backend."""
        if self.view is not None:
            self.view.close()
        if self.view_model is not None:
            self.view_model.close()
        self.view = None
        self.view_model = None
