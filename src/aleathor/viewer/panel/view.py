# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Panel/Bokeh view; it only maps ViewModel state to components."""

from __future__ import annotations

from importlib import resources
from uuid import uuid4

from .controls import build_controls
from .plot import BokehSlicePlot


SELECTION_BAR_HEIGHT = 205
SELECTION_CONTENT_HEIGHT = 200


class PanelBokehView:
    def __init__(self, view_model, context=None):
        self.vm = view_model
        self.context = context
        self.pn = None
        self.figure = None
        self.source = None
        self.contours = None
        self.validation = None
        self.labels = None
        self.surface_labels = None
        self.selection = None
        self.image_renderer = None
        self.contour_renderer = None
        self.validation_renderer = None
        self.status = None
        self.selection_text = None
        self.selection_bar = None
        self.collection_text = None
        self.catalog_detail = None
        self.plot_pane = None
        self.rail = None
        self.plot = BokehSlicePlot(view_model, context=context)
        self._watchers = []
        self._closed = False
        self._root_class = "aleathor-panel-root-{}".format(uuid4().hex)
        self._fullscreen = None
        self._capability_probe = None

    def _watch(self, owner, callback, names):
        watcher = owner.param.watch(callback, names)
        self._watchers.append((owner, watcher))

    def show(self):
        import panel as pn
        self.pn = pn
        pn.extension(raw_css=[resources.files(__package__).joinpath("styles.css").read_text()])
        if self.context is not None:
            self._capability_probe = self.context.attach(".{}".format(self._root_class))
        self.plot_pane = self.plot.show()

        self.status = pn.pane.Markdown(
            pn.bind(lambda value: value, self.vm.param.status_text), css_classes=["aleathor-panel-status"],
            sizing_mode="stretch_width", min_height=28)
        self.selection_text = pn.pane.Markdown(
            pn.bind(lambda value: value, self.vm.param.selection_text), sizing_mode="stretch_width", min_width=0,
            styles={"overflow-wrap": "anywhere"})
        self.collection_text = pn.pane.Markdown(
            pn.bind(lambda value: value, self.vm.param.collection_text), sizing_mode="stretch_width", min_width=0,
            styles={"overflow-wrap": "anywhere"})
        # Temporarily disabled with the catalogue sections.
        # self.catalog_detail = pn.pane.Markdown(
        #     self.vm.catalog_detail_text, sizing_mode="stretch_width", min_width=0,
        #     styles={"overflow-wrap": "anywhere"})
        self._watch(self.vm, self._result_changed, "render_result")
        # self.vm.param.watch(lambda event: self._set_catalog_detail(event.new), "catalog_detail_text")
        self._watch(self.vm, lambda _event: self.plot.sync_selection_markers(), "selection_revision")

        controls = build_controls(self)
        self.rail = pn.Column(controls, css_classes=["aleathor-panel-rail"], width=290)
        selection_content = pn.Column(
            self.selection_text, self.collection_text,
            css_classes=["aleathor-panel-selection-content"],
            height=SELECTION_CONTENT_HEIGHT, min_width=0)
        self.selection_bar = pn.Row(
            pn.pane.Markdown("**Selection**", width=80),
            selection_content,
            css_classes=["aleathor-panel-selection"],
            sizing_mode="stretch_width", height=SELECTION_BAR_HEIGHT)
        # catalog_detail = pn.Row(
        #     pn.pane.Markdown("**Details**", width=80), self.catalog_detail,
        #     css_classes=["aleathor-panel-selection"], sizing_mode="stretch_width")
        status_row = pn.Row(self.status, sizing_mode="stretch_width", min_height=28)
        stage = pn.Column(self.plot_pane, status_row, self.selection_bar,
                          css_classes=["aleathor-panel-stage"], sizing_mode="stretch_width", min_width=0)
        toggle = pn.widgets.Toggle(name="Controls", value=True)
        self._watch(toggle, lambda event: setattr(self.rail, "visible", event.new), "value")
        topbar = self._topbar(toggle)
        main = pn.FlexBox(self.rail, stage, flex_wrap="nowrap", align_items="flex-start", gap="12px",
                          css_classes=["aleathor-panel-main"], sizing_mode="stretch_width")
        objects = [topbar, main]
        if self._capability_probe is not None:
            objects.append(self._capability_probe)
        return pn.Column(*objects, css_classes=["aleathor-panel-root", self._root_class], sizing_mode="stretch_width")

    def _topbar(self, toggle):
        pn = self.pn
        back = pn.widgets.Button(name="Back")
        forward = pn.widgets.Button(name="Forward")
        back.disabled, forward.disabled = not self.vm.can_go_back, not self.vm.can_go_forward
        refresh = pn.widgets.Button(name="Refresh", button_type="primary")
        reset = pn.widgets.Button(name="Reset view")
        fullscreen = pn.widgets.Button(name="Fullscreen")
        rendering = pn.indicators.LoadingSpinner(value=False, size=22, width=22, height=22)
        back.on_click(lambda _event: self.vm.go_history(-1))
        forward.on_click(lambda _event: self.vm.go_history(1))
        self._watch(self.vm, lambda event: setattr(back, "disabled", not event.new), "can_go_back")
        self._watch(self.vm, lambda event: setattr(forward, "disabled", not event.new), "can_go_forward")
        rendering_label = {True: "Rendering...", False: ""}
        self._watch(self.vm, lambda event: setattr(rendering, "value", event.new), "is_rendering")
        self._watch(self.vm, lambda event: setattr(rendering, "label", rendering_label[event.new]), "is_rendering")
        refresh.on_click(lambda _event: self.vm.refresh())
        reset.on_click(lambda _event: self.vm.reset())
        fullscreen.js_on_click(args={
            "fullscreen": fullscreen, "status": self.status,
            "probe": self._capability_probe,
        }, code="""
const root = document.querySelector('.%s')
const setLabel = () => {
  fullscreen.label = document.fullscreenElement === root ? 'Exit fullscreen' : 'Fullscreen'
}
const refreshLayout = () => {
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const doc = fullscreen.document
    for (const model of doc?.roots?.() ?? []) {
      globalThis.Bokeh?.index?.[model.id]?.invalidate_layout?.()
    }
    window.dispatchEvent(new Event('resize'))
  }))
}
const fullscreenChanged = () => {
  setLabel()
  refreshLayout()
}
const reject = () => {
  fullscreen.visible = false
  status.object = 'Fullscreen is unavailable here; use Controls to hide the control rail.'
  if (probe) probe.action_failure = 'fullscreen_rejected'
}
if (!root || document.fullscreenEnabled === false || !root.requestFullscreen) {
  reject()
} else if (document.fullscreenElement === root) {
  document.exitFullscreen().then(refreshLayout).catch(reject)
} else {
  root.requestFullscreen().then(refreshLayout).catch(reject)
}
if (root && !root.dataset.aleathorFullscreenListener) {
  root.dataset.aleathorFullscreenListener = 'true'
  root.addEventListener('fullscreenchange', fullscreenChanged)
}
""" % self._root_class)
        self._fullscreen = fullscreen
        self._update_fullscreen_action(getattr(self.context, "capabilities", None))
        if self.context is not None:
            self.context.watch(self._update_fullscreen_action)
        items = [toggle, back, forward, refresh, reset, fullscreen]
        items.append(rendering)
        return pn.FlexBox(*items,
                          flex_wrap="wrap", gap="6px", css_classes=["aleathor-panel-topbar"])

    def _update_fullscreen_action(self, capabilities) -> None:
        """Apply frontend facts to already-created actions without rendering."""
        if self._fullscreen is None:
            return
        capabilities = capabilities or getattr(self.context, "capabilities", None)
        if capabilities is None:
            return
        is_vscode = capabilities.host_hint.lower() == "vscode"
        browser_reported = getattr(self.context, "browser_capabilities_reported", True)
        supports_fullscreen = not is_vscode and (
            capabilities.fullscreen or not browser_reported)
        self._fullscreen.visible = supports_fullscreen

    def _clear_selection(self):
        self.vm.clear_selection()
        self.plot.clear_selection_markers()

    def clear_selection_markers(self):
        """Optional facade hook used when selection is cleared externally."""
        self.plot.clear_selection_markers()
        self.vm.refresh_selection_summary()

    def close(self) -> None:
        """Release top-level Param watchers and invalidate the plot adapter."""
        if self._closed:
            return
        self._closed = True
        for owner, watcher in self._watchers:
            owner.param.unwatch(watcher)
        self._watchers.clear()
        self.plot.close()

    def _result_changed(self, event):
        self.plot.apply_result(event.new)

    def _set_status(self, value):
        if self.status is not None:
            self.status.object = value

    def _set_selection_text(self, value):
        if self.selection_text is not None:
            self.selection_text.object = value

    def _set_collection_text(self, value):
        if self.collection_text is not None:
            self.collection_text.object = value

    def _set_catalog_detail(self, value):
        if self.catalog_detail is not None:
            self.catalog_detail.object = value

    def update_image(self, result):
        self._result_changed(type("Event", (), {"new": result})())
