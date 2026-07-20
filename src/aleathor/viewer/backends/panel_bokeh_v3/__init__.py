# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Experimental MVVM Panel/Bokeh viewer backend."""

class PanelBokehV3Backend:
    """Backend adapter; all UI work lives in :class:`PanelBokehV3View`."""

    single_document = True

    def __init__(self):
        self.view_model = None
        self.view = None
        self._closed = False

    def show(self, viewer):
        from .view import PanelBokehV3View
        from .view_model import SliceViewModel

        if self._closed:
            raise RuntimeError("closed Panel V3 backend cannot be shown")
        self.view_model = SliceViewModel(viewer)
        self.view_model.apply(plane=False, record_history=False)
        self.view = PanelBokehV3View(self.view_model)
        return self.view.show()

    def update_image(self, result):
        if not self._closed and self.view_model is not None:
            self.view_model.set_external_result(result)

    def update_legend(self, legend):
        if self.view is not None and self.view.legend is not None:
            from .view import _legend_text
            self.view.legend.object = _legend_text(legend)

    def set_busy(self, busy: bool) -> None:
        if busy and self.view_model is not None:
            self.view_model.status_text = "Rendering…"

    def clear_selection_markers(self) -> None:
        if self.view is not None:
            self.view.clear_selection_markers()

    def close(self) -> None:
        self._closed = True
