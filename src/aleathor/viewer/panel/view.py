# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Compose the Panel shell and bind a session to visible components.

``PanelBokehView`` lays out the top bar, control rail, plot stage, and feedback
rows.  It maps Param state into widgets and delegates drawing to
``BokehSlicePlot``.  It owns all watchers created for those bindings, so new
bindings must use ``_watch`` and cleanup belongs in ``close()``.  Keep this
module declarative: session transitions belong in ``session.py`` and Bokeh
glyph/source changes belong in ``plot.py``.
"""

from __future__ import annotations

from importlib import resources
from uuid import uuid4

from .controls import build_controls
from .issues import build_geometry_issues
from .plot import BokehSlicePlot
from .presentation import LEGEND_PAGE_SIZE, color_legend_view


# The legend's controls plus one 50-ID page need more vertical room than the
# former selection-only row. The list itself remains scrollable for narrower
# viewports where wrapping produces additional rows.
SELECTION_BAR_HEIGHT = 270
SELECTION_CONTENT_HEIGHT = 265


class PanelBokehView:
    def __init__(self, view_model, context=None, *, compact=False):
        self.vm = view_model
        self.context = context
        self.compact = bool(compact)
        self.pn = None
        self.figure = None
        self.source = None
        self.contours = None
        self.validation = None
        self.diagnostics = None
        self.provisional = None
        self.labels = None
        self.surface_labels = None
        self.selection = None
        self.image_renderer = None
        self.contour_renderer = None
        self.validation_renderer = None
        self.status = None
        self.selection_text = None
        self.selection_bar = None
        self.issue_navigator = None
        self.issues_workspace = None
        self.issues_panel = None
        self.legend_bar = None
        self.legend_title = None
        self.legend_content = None
        self.legend_search = None
        self.legend_previous = None
        self.legend_next = None
        self.legend_page_text = None
        self.legend_controls = None
        self._legend_page = 0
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
        self.stage = None
        self.main = None
        self.root = None

    def _watch(self, owner, callback, names):
        watcher = owner.param.watch(callback, names)
        self._watchers.append((owner, watcher))

    def show(self):
        import panel as pn
        self.pn = pn
        extension_options = {
            "raw_css": [resources.files(__package__).joinpath(
                "styles.css").read_text()],
        }
        notebook_comms = (
            self.context.panel_notebook_comms
            if self.context is not None else None)
        if notebook_comms is not None:
            extension_options["comms"] = notebook_comms
        pn.extension(**extension_options)
        document = pn.state.curdoc
        dispatcher = None
        if document is not None:
            dispatcher = (
                lambda operation, document=document:
                document.add_next_tick_callback(operation))
        else:
            # Live notebook widget callbacks run on an asyncio kernel loop.
            # Retain that loop now so worker completions can safely return to
            # the UI thread even though pn.state.curdoc is thread-local.
            try:
                from asyncio import get_running_loop
                loop = get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                dispatcher = loop.call_soon_threadsafe
        if dispatcher is not None:
            self.vm.set_diagnostic_dispatcher(dispatcher)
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
        self.legend_title = pn.pane.Markdown("**Color legend**", width=80)
        self.legend_content = pn.pane.HTML(sizing_mode="stretch_width", min_width=0)
        self.legend_search = pn.widgets.TextInput(label="Exact ID", placeholder="Find visible ID", width=145)
        self.legend_previous = pn.widgets.Button(label="Previous", width=82)
        self.legend_next = pn.widgets.Button(label="Next", width=64)
        self.legend_page_text = pn.pane.HTML(min_width=70)
        self.legend_controls = pn.Row(
            self.legend_search, self.legend_previous, self.legend_next, self.legend_page_text,
            css_classes=["aleathor-panel-legend-controls"], sizing_mode="stretch_width")
        self._watch(self.legend_search, lambda _event: self._reset_legend_page(), "value")
        self._watch(self.legend_previous, lambda _event: self._change_legend_page(-1), "clicks")
        self._watch(self.legend_next, lambda _event: self._change_legend_page(1), "clicks")
        # Temporarily disabled with the catalogue sections.
        # self.catalog_detail = pn.pane.Markdown(
        #     self.vm.catalog_detail_text, sizing_mode="stretch_width", min_width=0,
        #     styles={"overflow-wrap": "anywhere"})
        self._watch(self.vm, self._result_changed, "render_result")
        self._watch(self.vm, self._diagnostics_changed,
                    ["diagnostic_report", "diagnostic_grid",
                     "deep_diagnostic_report", "deep_diagnostic_grid",
                     "transition_diagnostic_report",
                     "diagnostic_finding_filter"])
        # self.vm.param.watch(lambda event: self._set_catalog_detail(event.new), "catalog_detail_text")
        self._watch(self.vm, lambda _event: self.plot.sync_selection_markers(), "selection_revision")
        self._watch(self.vm, lambda _event: self.plot.sync_diagnostic_selection(),
                    ["diagnostic_selected_component_index",
                     "diagnostic_selected_critical_index"])
        self._watch(self.vm, self._diagnostic_focus_changed,
                    "diagnostic_focus_revision")

        controls = build_controls(self)
        self._watch(
            self.vm,
            lambda _event: self.plot.set_display_width(
                self.vm.plot_size_mode, self.vm.plot_width),
            ["plot_size_mode", "plot_width"])
        self.plot.set_display_width(
            self.vm.plot_size_mode, self.vm.plot_width)
        self.issues_workspace = build_geometry_issues(self)
        self.issues_panel = self.issues_workspace
        selection_content = pn.Column(
            self.selection_text, self.collection_text,
            css_classes=["aleathor-panel-selection-content"],
            height=SELECTION_CONTENT_HEIGHT, min_width=0)
        selection_column = pn.Column(
            pn.pane.Markdown("**Selection**"), selection_content,
            css_classes=["aleathor-panel-feedback-column", "aleathor-panel-selection-column"],
            styles={"flex": "0 1 30%"}, sizing_mode="stretch_width", min_width=0)
        legend_column = pn.Column(
            self.legend_title, self.legend_controls, self.legend_content,
            css_classes=["aleathor-panel-feedback-column", "aleathor-panel-color-legend"],
            styles={"flex": "1 1 70%"}, sizing_mode="stretch_width", min_width=0)
        self.legend_bar = legend_column
        self.selection_bar = pn.Row(
            selection_column, legend_column,
            css_classes=["aleathor-panel-selection", "aleathor-panel-feedback-row"],
            sizing_mode="stretch_width", height=SELECTION_BAR_HEIGHT, min_width=0)
        self._update_color_legend(self.vm.render_result)
        # catalog_detail = pn.Row(
        #     pn.pane.Markdown("**Details**", width=80), self.catalog_detail,
        #     css_classes=["aleathor-panel-selection"], sizing_mode="stretch_width")
        self.rail = pn.Column(
            controls, css_classes=["aleathor-panel-rail"], width=290, min_width=0)
        status_row = pn.Row(self.status, sizing_mode="stretch_width", min_height=28)
        issue_text = pn.pane.Markdown(
            self.vm.diagnostic_navigator_text, sizing_mode="stretch_width",
            min_width=180)
        issue_detail = pn.pane.Markdown(
            self.vm.diagnostic_detail_text, sizing_mode="stretch_width",
            min_width=260)
        issue_previous = pn.widgets.Button(label="Previous issue", width=105)
        issue_next = pn.widgets.Button(label="Next issue", width=88)
        issue_context = pn.widgets.Button(label="Context", width=80)
        issue_detail_view = pn.widgets.Button(label="Inspect closer", width=105)
        issue_overview = pn.widgets.Button(label="Check overview", width=115)
        issue_verify = pn.widgets.Button(label="Verify this area", width=115)
        issue_previous.on_click(
            lambda _event: self.vm.select_relative_diagnostic_result(-1))
        issue_next.on_click(
            lambda _event: self.vm.select_relative_diagnostic_result(1))
        issue_context.on_click(lambda _event: self.vm.show_diagnostic_context())
        issue_detail_view.on_click(
            lambda _event: self.vm.show_diagnostic_detail())
        issue_overview.on_click(lambda _event: self.vm.show_diagnostic_overview())
        issue_verify.on_click(
            lambda _event: self.vm.start_local_diagnostic_verification())

        def update_issue_navigator(_event=None):
            visible = bool(self.vm.diagnostic_navigator_text)
            self.issue_navigator.visible = visible
            issue_text.object = self.vm.diagnostic_navigator_text
            issue_detail.object = self.vm.diagnostic_detail_text
            disabled = bool(self.vm.diagnostic_stale)
            for button in (issue_previous, issue_next, issue_context,
                           issue_detail_view, issue_overview):
                button.disabled = disabled
            issue_verify.disabled = bool(
                disabled or self.vm.diagnostic_running or
                self.vm.diagnostic_focus_bounds is None)

        issue_view_actions = pn.FlexBox(
            issue_context, issue_detail_view, issue_overview,
            flex_wrap="wrap", gap="6px")
        issue_navigation_actions = pn.FlexBox(
            issue_previous, issue_next, issue_verify,
            flex_wrap="wrap", gap="6px")
        self.issue_navigator = pn.Column(
            issue_text, issue_detail, issue_view_actions,
            issue_navigation_actions,
            css_classes=["aleathor-issue-navigator"],
            sizing_mode="stretch_width", max_width=720)
        self._watch(self.vm, update_issue_navigator,
                    ["diagnostic_navigator_text", "diagnostic_detail_text",
                     "diagnostic_stale", "diagnostic_running", "is_rendering",
                     "diagnostic_focus_bounds"])
        update_issue_navigator()
        # Keep fixed-size Bokeh panes out of a sibling flex row. A fixed plot
        # cannot shrink with its flex slot, so wrapping could place the issue
        # card over space still occupied by the canvas. This strict ordering
        # makes the inspector plot-adjacent without competing for plot width.
        plot_workspace = pn.Column(
            self.plot_pane, status_row, self.issue_navigator,
            css_classes=["aleathor-plot-investigation"],
            sizing_mode="stretch_width", min_width=0)
        self.stage = pn.Column(
            plot_workspace,
            css_classes=["aleathor-panel-stage"], sizing_mode="stretch_width", min_width=0)
        # Construct the fullscreen sizing chain before registering callbacks
        # so every browser transition can update the same scoped models.
        self.root = pn.Column(
            css_classes=["aleathor-panel-root", self._root_class],
            sizing_mode="stretch_width")
        self.main = pn.FlexBox(
            self.rail, self.stage, flex_wrap="nowrap", align_items="flex-start", gap="12px",
            css_classes=["aleathor-panel-main"], sizing_mode="stretch_width")
        toggle = pn.widgets.Toggle(label="Controls", value=not self.compact)
        self.rail.visible = toggle.value
        self._watch(toggle, lambda event: setattr(self.rail, "visible", event.new), "value")
        # Toggle locally too, without changing the plot's aspect-based sizing.
        toggle.jscallback(args={
            "rail": self.rail, "figure": self.plot.figure,
            "plot_pane": self.plot_pane, "stage": self.stage,
            "main": self.main, "root_model": self.root,
            "display_layout": self.plot.display_layout,
        }, value="""
const root = document.querySelector('.%s')
rail.visible = source.value
requestAnimationFrame(() => requestAnimationFrame(() => {
  globalThis.Bokeh?.index?.[figure.id]?.invalidate_layout?.()
}))
""" % self._root_class)
        topbar = self._topbar(toggle)
        # Feedback has its own row: it is neither part of the controls rail
        # nor a child competing with Bokeh inside the plot stage.
        objects = [topbar, self.main]
        if not self.compact:
            objects.extend([self.selection_bar, self.issues_workspace])
        if self._capability_probe is not None:
            objects.append(self._capability_probe)
        self.root.objects = objects
        return self.root

    def _topbar(self, toggle):
        pn = self.pn
        back = pn.widgets.Button(label="Back")
        forward = pn.widgets.Button(label="Forward")
        back.disabled, forward.disabled = not self.vm.can_go_back, not self.vm.can_go_forward
        refresh = pn.widgets.Button(label="Refresh", color="primary")
        reset = pn.widgets.Button(label="Reset view")
        fullscreen = pn.widgets.Button(label="Fullscreen")
        rendering = pn.indicators.LoadingSpinner(value=False, size=22, width=22, height=22)
        stop = pn.widgets.Button(
            label="Stop", color="danger", width=62, disabled=not self.vm.is_rendering)
        activity = pn.Row(rendering, stop, margin=0)
        back.on_click(lambda _event: self.vm.go_history(-1))
        forward.on_click(lambda _event: self.vm.go_history(1))
        self._watch(self.vm, lambda event: setattr(back, "disabled", not event.new), "can_go_back")
        self._watch(self.vm, lambda event: setattr(forward, "disabled", not event.new), "can_go_forward")
        rendering_label = {True: "Rendering...", False: ""}
        self._watch(self.vm, lambda event: setattr(rendering, "value", event.new), "is_rendering")
        self._watch(self.vm, lambda event: setattr(rendering, "label", rendering_label[event.new]), "is_rendering")
        self._watch(self.vm, lambda event: setattr(stop, "disabled", not event.new), "is_rendering")
        stop.on_click(lambda _event: self.vm.cancel_current_action())
        refresh.on_click(lambda _event: self.vm.refresh())
        reset.on_click(lambda _event: self._reset_view())
        reset.js_on_click(args={
            "figure": self.plot.figure,
            "initial_bounds": list(self.vm.initial.bounds),
        }, code="""
requestAnimationFrame(() => {
  const [x0, x1, y0, y1] = initial_bounds
  const width = figure.inner_width
  const height = figure.inner_height
  const dataWidth = Math.abs(x1 - x0)
  const dataHeight = Math.abs(y1 - y0)
  if (![width, height, x0, x1, y0, y1].every(Number.isFinite) ||
      width <= 0 || height <= 0 || dataWidth <= 0 || dataHeight <= 0)
    return
  const scale = Number.isFinite(figure.aspect_scale) && figure.aspect_scale > 0
    ? figure.aspect_scale : 1
  const unitsPerPixel = Math.max(dataWidth / width, dataHeight / (height * scale))
  const xSpan = unitsPerPixel * width
  const ySpan = unitsPerPixel * height * scale
  const xCenter = (x0 + x1) / 2
  const yCenter = (y0 + y1) / 2
  figure.x_range.have_updated_interactively = false
  figure.y_range.have_updated_interactively = false
  figure.x_range.setv({start: xCenter - xSpan / 2, end: xCenter + xSpan / 2})
  figure.y_range.setv({start: yCenter - ySpan / 2, end: yCenter + ySpan / 2})
})
""")
        fullscreen.js_on_click(args={
            "fullscreen": fullscreen, "status": self.status,
            "probe": self._capability_probe,
            "figure": self.plot.figure, "plot_pane": self.plot_pane,
            "stage": self.stage, "main": self.main, "rail": self.rail,
            "root_model": self.root,
            "display_layout": self.plot.display_layout,
        }, code="""
const root = document.querySelector('.%s')
const setLabel = () => {
  fullscreen.label = document.fullscreenElement === root ? 'Exit fullscreen' : 'Fullscreen'
}
const setSizing = (fullscreenActive) => {
  figure._aleathor_plot_pane = plot_pane
  figure._aleathor_fullscreen = fullscreenActive
  figure.match_aspect = !fullscreenActive
  if (!fullscreenActive) {
    const bounds = display_layout.data
    figure.aspect_ratio = (bounds.x1[0] - bounds.x0[0]) / (bounds.y1[0] - bounds.y0[0])
  }
  // Use the rail model because the fullscreen root and rail are separated by
  // Panel shadow roots. `overflow: visible` on both axes is intentional: CSS
  // converts visible to auto when the other axis remains hidden.
  rail.styles = fullscreenActive ? {'overflow': 'visible', 'max-height': 'none'} : {}
  const fixed = display_layout.data.mode[0] === 'fixed'
  const normalSizing = fixed ? 'fixed' : 'scale_width'
  const models = [[figure, plot_pane], normalSizing]
  for (const model of models[0]) {
    if (model != null && model.sizing_mode !== models[1])
      model.sizing_mode = models[1]
  }
  {
    const normalWidth = fixed ? display_layout.data.width[0] : null
    const normalHeight = fixed ? display_layout.data.height[0] : null
    figure.width = null
    plot_pane.width = null
    figure.height = null
    plot_pane.height = null
    figure.frame_width = normalWidth
    figure.frame_height = normalHeight
    for (const model of [stage, main, root_model]) {
      if (model != null && model.sizing_mode !== 'stretch_width')
        model.sizing_mode = 'stretch_width'
    }
  }
  // Set these on the models: descendant CSS cannot cross Panel shadow roots.
  main.styles = fullscreenActive ? {'flex': '0 0 auto', 'max-height': 'none'} : {}
  stage.styles = fullscreenActive ? {'overflow': 'visible', 'max-height': 'none'} : {}
  for (const model of [figure, plot_pane])
    model.styles = fullscreenActive ? {'max-height': 'none'} : {}
  const alignment = 'flex-start'
  if (main.align_items !== alignment)
    main.align_items = alignment
  // A transition can leave the measured width unchanged. Still run the
  // bounds/resolution coordinator after updating the fullscreen state.
  display_layout.data = {...display_layout.data,
    revision: [display_layout.data.revision[0] + 1]}
}
const refreshLayout = () => {
  requestAnimationFrame(() => requestAnimationFrame(() => {
    // The viewer has its own root and must not invalidate every notebook
    // output. The figure's inner-frame callback handles range reconciliation.
    globalThis.Bokeh?.index?.[figure.id]?.invalidate_layout?.()
  }))
}
const fullscreenChanged = () => {
  setSizing(document.fullscreenElement === root)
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
  document.exitFullscreen().catch(reject)
} else {
  root.requestFullscreen().catch(reject)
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
        items = [toggle, back, forward, refresh, reset, fullscreen, activity]
        return pn.FlexBox(*items,
                          flex_wrap="wrap", gap="6px", css_classes=["aleathor-panel-topbar"])

    def _reset_view(self) -> None:
        """Restore the initial application configuration and render it."""
        self.vm.reset()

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

    def set_external_points(self, data) -> None:
        """Publish a point overlay owned by an embedding component."""
        self.plot.set_external_points(data)

    def close(self) -> None:
        """Release top-level Param watchers and invalidate the plot adapter."""
        if self._closed:
            return
        self._closed = True
        for owner, watcher in self._watchers:
            owner.param.unwatch(watcher)
        self._watchers.clear()
        self.plot.close()
        self.vm.set_diagnostic_dispatcher(None)

    def _result_changed(self, event):
        self.plot.apply_result(event.new)
        self._legend_page = 0
        if self.legend_search is not None and self.legend_search.value:
            self.legend_search.value = ""
        self._update_color_legend(event.new)

    def _diagnostics_changed(self, _event):
        self.plot.apply_diagnostics(self.vm.diagnostic_report,
                                    self.vm.diagnostic_grid,
                                    self.vm.deep_diagnostic_report,
                                    self.vm.deep_diagnostic_grid,
                                    self.vm.transition_diagnostic_report,
                                    self.vm.diagnostic_finding_filter)

    def _diagnostic_focus_changed(self, _event):
        bounds = self.vm.diagnostic_focus_bounds
        self.plot.focus_bounds(bounds)
        self.vm.render_diagnostic_focus()

    def _reset_legend_page(self):
        self._legend_page = 0
        self._update_color_legend(self.vm.render_result)

    def _change_legend_page(self, change):
        self._legend_page = max(0, self._legend_page + change)
        self._update_color_legend(self.vm.render_result)

    def _update_color_legend(self, result):
        if result is None or self.legend_content is None:
            return
        state = color_legend_view(
            result, self.legend_search.value if self.legend_search is not None else "",
            self._legend_page, LEGEND_PAGE_SIZE)
        self._legend_page = state["page"]
        self.legend_title.object = "**{}**".format(state["title"])
        self.legend_content.object = state["html"]
        categorical = state["kind"] == "categorical"
        self.legend_controls.visible = categorical
        if categorical:
            self.legend_previous.disabled = state["page"] <= 0
            self.legend_next.disabled = state["page"] >= state["pages"] - 1
            if state["total"]:
                first = state["page"] * LEGEND_PAGE_SIZE + 1
                last = min(state["total"], first + LEGEND_PAGE_SIZE - 1)
                self.legend_page_text.object = "{}–{} of {} visible".format(first, last, state["total"])
            else:
                self.legend_page_text.object = "0 visible"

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
