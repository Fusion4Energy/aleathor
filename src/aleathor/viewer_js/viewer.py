# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Public facade for the dedicated JavaScript slice viewer."""

from __future__ import annotations

from dataclasses import replace

from aleathor.viewer.viewer import SliceViewer


class JavaScriptSliceViewer(SliceViewer):
    """Slice viewer displayed by the Canvas frontend instead of Bokeh."""

    def build_render_request(self, pixel_size=None):
        """Keep contours vectorized for continuous browser-side strokes."""
        return replace(
            super().build_render_request(pixel_size), contour_mode="vector")

    def show(self):
        """Return this viewer's notebook-composable Canvas component."""
        from .component import PanelSliceViewer

        if self._component is None:
            self._component = PanelSliceViewer.from_viewer(self)
        return self._component


def viewer_js(model, **kwargs) -> JavaScriptSliceViewer:
    """Create a dedicated vanilla-JavaScript 2D slice viewer."""
    return JavaScriptSliceViewer(model, **kwargs)
