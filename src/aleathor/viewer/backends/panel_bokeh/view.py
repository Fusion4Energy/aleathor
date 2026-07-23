# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Panel/Bokeh view; it only maps ViewModel state to components."""

from __future__ import annotations

from importlib import resources

import numpy as np

from .model import frame_size, vertical_angle_plane


class PanelBokehView:
    def __init__(self, view_model):
        self.vm = view_model
        self.pn = None
        self.figure = None
        self._column_data_source = None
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
        self.collection_text = None
        self.catalog_detail = None
        self.plot_pane = None
        self.rail = None
        self._ranges_updating = False

    def show(self):
        import panel as pn
        from bokeh.events import RangesUpdate, Tap
        from bokeh.models import BasicTickFormatter, ColumnDataSource, WheelZoomTool
        from bokeh.plotting import figure

        self.pn = pn
        self._column_data_source = ColumnDataSource
        pn.extension(raw_css=[resources.files(__package__).joinpath("styles.css").read_text()])
        result = self.vm.render_result
        self.source = ColumnDataSource(_image_data(result))
        self.contours = ColumnDataSource(_contour_data(result))
        self.validation = ColumnDataSource(_validation_data(result))
        self.labels = ColumnDataSource(_label_data(result, kind=None))
        self.surface_labels = ColumnDataSource(_label_data(result, kind="surface"))
        self.selection = ColumnDataSource({"x": [], "y": []})
        width, height = frame_size(result.extent, self.vm.frame_box)
        self.figure = figure(
            title="viewer", x_range=result.extent[:2], y_range=result.extent[2:],
            frame_width=width, frame_height=height,
            tools="pan,wheel_zoom,box_zoom,tap,reset,save",
            active_scroll="wheel_zoom", active_tap="tap", toolbar_location="above",
        )
        wheel = self.figure.select_one(WheelZoomTool)
        if wheel is not None:
            wheel.zoom_on_axis = False
        self.figure.xaxis.formatter = BasicTickFormatter(use_scientific=False)
        self.figure.yaxis.formatter = BasicTickFormatter(use_scientific=False)
        self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = _axis_labels(self.vm.viewer.plane)
        self.figure.grid.grid_line_alpha = 0.25
        self.figure.grid.grid_line_dash = "dotted"
        self.image_renderer = self.figure.image_rgba(
            image="image", x="x", y="y", dw="dw", dh="dh", source=self.source)
        self.image_renderer.level = "image"
        self.contour_renderer = self.figure.segment(
            x0="x0", y0="y0", x1="x1", y1="y1", source=self.contours,
            line_color="black", line_width=1.25, line_cap="square")
        self.validation_renderer = self.figure.quad(
            left="left", right="right", bottom="bottom", top="top", source=self.validation,
            fill_color="#ff3d3d", fill_alpha=0.42, line_color="#ff3d3d", line_alpha=0.9,
            line_width=1.0)
        self.label_renderer = self.figure.text(x="x", y="y", text="text", source=self.labels, text_color="white",
                                               text_align="center", text_baseline="middle", background_fill_color="black",
                                               background_fill_alpha=0.45, text_font_size="{}pt".format(result.label_font_size))
        self.surface_label_renderer = self.figure.text(
            x="x", y="y", text="text", source=self.surface_labels, text_color="white",
            text_align="center", text_baseline="middle", background_fill_color="#8b0000",
            background_fill_alpha=0.7, text_font_style="bold",
            text_font_size="{}pt".format(result.label_font_size))
        self.figure.scatter(x="x", y="y", source=self.selection, marker="cross", size=12,
                            line_color="white", line_width=2)
        self.figure.on_event(RangesUpdate, self._ranges_changed)
        self.figure.on_event(Tap, self._tap)

        self.status = pn.pane.Markdown(
            self.vm.status_text, css_classes=["aleathor-panel-status"],
            sizing_mode="stretch_width", min_height=28)
        self.selection_text = pn.pane.Markdown(
            self.vm.selection_text, sizing_mode="stretch_width", min_width=0,
            styles={"overflow-wrap": "anywhere"})
        self.collection_text = pn.pane.Markdown(
            self.vm.collection_text, sizing_mode="stretch_width", min_width=0,
            styles={"overflow-wrap": "anywhere"})
        # Temporarily disabled with the catalogue sections.
        # self.catalog_detail = pn.pane.Markdown(
        #     self.vm.catalog_detail_text, sizing_mode="stretch_width", min_width=0,
        #     styles={"overflow-wrap": "anywhere"})
        self.plot_pane = pn.pane.Bokeh(self.figure, sizing_mode="fixed")
        self.vm.param.watch(self._result_changed, "render_result")
        self.vm.param.watch(lambda event: self._set_status(event.new), "status_text")
        self.vm.param.watch(lambda event: self._set_selection_text(event.new), "selection_text")
        self.vm.param.watch(lambda event: self._set_collection_text(event.new), "collection_text")
        # self.vm.param.watch(lambda event: self._set_catalog_detail(event.new), "catalog_detail_text")
        self.vm.param.watch(lambda _event: self._sync_selection_markers(), "selection_revision")

        controls = self._controls()
        self.rail = pn.Column(controls, css_classes=["aleathor-panel-rail"], width=290)
        selection_bar = pn.Row(
            pn.pane.Markdown("**Selection**", width=80),
            pn.Column(self.selection_text, self.collection_text, sizing_mode="stretch_width", min_width=0),
            css_classes=["aleathor-panel-selection"], sizing_mode="stretch_width")
        # catalog_detail = pn.Row(
        #     pn.pane.Markdown("**Details**", width=80), self.catalog_detail,
        #     css_classes=["aleathor-panel-selection"], sizing_mode="stretch_width")
        status_row = pn.Row(self.status, sizing_mode="stretch_width", min_height=28)
        stage = pn.Column(self.plot_pane, status_row, selection_bar,
                          css_classes=["aleathor-panel-stage"], sizing_mode="stretch_width", min_width=0)
        toggle = pn.widgets.Toggle(name="Controls", value=True)
        toggle.param.watch(lambda event: setattr(self.rail, "visible", event.new), "value")
        topbar = self._topbar(toggle)
        main = pn.FlexBox(self.rail, stage, flex_wrap="nowrap", align_items="flex-start", gap="12px",
                          css_classes=["aleathor-panel-main"], sizing_mode="stretch_width")
        return pn.Column(topbar, main, css_classes=["aleathor-panel-root"], sizing_mode="stretch_width")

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
        self.vm.param.watch(lambda event: setattr(back, "disabled", not event.new), "can_go_back")
        self.vm.param.watch(lambda event: setattr(forward, "disabled", not event.new), "can_go_forward")
        rendering_label = {True: "Rendering...", False: ""}
        self.vm.param.watch(lambda event: setattr(rendering, "value", event.new), "is_rendering") #, label="Rendering..."
        self.vm.param.watch(lambda event: setattr(rendering, "label", rendering_label[event.new]), "is_rendering")
        refresh.on_click(lambda _event: self.vm.refresh())
        reset.on_click(lambda _event: self.vm.reset())
        fullscreen.js_on_click(code="""
const root = document.querySelector('.aleathor-panel-root')
if (root && document.fullscreenEnabled !== false) {
  if (document.fullscreenElement === root) document.exitFullscreen()
  else root.requestFullscreen().catch(() => {})
}
""")
        return pn.FlexBox(toggle, back, forward, refresh, reset, fullscreen, rendering,
                          flex_wrap="wrap", gap="6px", css_classes=["aleathor-panel-topbar"])

    def _controls(self):
        """Compose controls; each section owns its widgets and local watchers."""
        pn = self.pn
        sections = (
            ("Plane", self._plane_controls()),
            ("Viewport", self._viewport_controls()),
            ("Display", self._display_controls()),
            ("Labels", self._label_controls()),
            ("Filters", self._filter_controls()),
            ("Errors & Diagnostics", self._diagnostic_controls()),
            ("Inspect & Collection", self._inspection_controls()),
            ("Views", self._view_controls()),
            ("Export", self._export_controls()),
        )
        accordion = pn.Accordion(
            *sections, active=[0], toggle=True, width=275, css_classes=["aleathor-panel-controls"])
        apply_changes = pn.widgets.Button(name="Apply changes", button_type="primary", width=230)
        apply_changes.on_click(lambda _event: self.vm.apply(plane=True))
        # Temporarily disabled catalogue sections.  Keep the implementation
        # below while the Cells/Surfaces/Materials presentation is refined.
        # catalogue = pn.Accordion(
        #     ("Cells", self._catalog_controls("cell")),
        #     ("Surfaces", self._catalog_controls("surface")),
        #     ("Materials", self._catalog_controls("material")),
        #     active=[], css_classes=["aleathor-panel-details"])
        return pn.Column(accordion, apply_changes)

    def _catalog_controls(self, kind):
        """Build an exact-ID lookup that keeps catalogue data server-side."""
        pn, vm = self.pn, self.vm
        title = kind.title()
        query = pn.widgets.TextInput(name="{} ID".format(title), placeholder="Enter an exact ID", width=230)
        matches = pn.Column(pn.pane.Markdown("Enter an ID to look it up."), sizing_mode="stretch_width")

        def update_matches(event=None):
            identifier = vm.catalog_match(kind, query.value)
            if identifier is None:
                message = "Enter an exact ID to look it up." if not query.value.strip() else "No matching {}.".format(kind)
                matches.objects = [pn.pane.Markdown(message)]
                return
            button = pn.widgets.Button(name="{} {}".format(title, identifier), width=230)

            def select_item(_event, item_id=identifier):
                vm.select_catalog_item(kind, item_id)
                self._set_catalog_detail(vm.catalog_detail_text)

            button.on_click(select_item)
            matches.objects = [button]

        query.param.watch(update_matches, "value")
        return pn.Column(query, matches)

    def _plane_controls(self):
        pn, vm = self.pn, self.vm
        plane_fields = pn.Column()
        basis_summary = pn.pane.Markdown()

        def update_basis_summary(_event=None):
            if vm.plane_mode == "Axis":
                basis_summary.object = ""
                return
            try:
                plane = vm.draft_plane()
                basis_summary.object = _basis_text(plane)
            except (TypeError, ValueError) as exc:
                basis_summary.object = "Invalid plane: `{}`".format(exc)

        def sync_manual_basis(event):
            """Carry the current plane basis into Manual mode's N and V inputs."""
            if event.new != "Manual" or event.old == "Manual":
                return
            if event.old == "Vertical angle":
                plane = vertical_angle_plane(vm.origin, vm.vertical_axis, vm.vertical_angle)
                normal, up = plane.normal, plane.up
            else:
                normal, up = _axis_basis_for_manual(vm.axis)
            vm.normal_x, vm.normal_y, vm.normal_z = normal
            vm.up_x, vm.up_y, vm.up_z = up

        # Construct each mode only once. Recreating parameter widgets on every
        # mode change created accumulating bindings and visible notebook lag.
        axis_fields = pn.Column(
            _select_widget(vm, "axis", "Axis"), _vector_widgets(vm, "origin"),
            pn.pane.Markdown("The selected axis uses its matching Origin component."),
        )
        vertical_fields = pn.Column(
            _vector_widgets(vm, "origin"), _select_widget(vm, "vertical_axis", "Vertical axis"),
            _number_widget(vm, "vertical_angle", "Angle (°)"),
        )
        manual_fields = pn.Column(
            _vector_widgets(vm, "origin"), _vector_widgets(vm, "normal", "N"),
            _vector_widgets(vm, "up", "V"),
        )
        fields_by_mode = {
            "Axis": axis_fields,
            "Vertical angle": vertical_fields,
            "Manual": manual_fields,
        }

        def update_plane_fields(_event=None):
            plane_fields.objects = [fields_by_mode[vm.plane_mode]]
            if vm.plane_mode != "Axis":
                plane_fields.append(basis_summary)

        vm.param.watch(sync_manual_basis, "plane_mode")
        vm.param.watch(update_plane_fields, "plane_mode")
        vm.param.watch(update_basis_summary, [
            "plane_mode", "origin_x", "origin_y", "origin_z", "vertical_axis", "vertical_angle",
            "normal_x", "normal_y", "normal_z", "up_x", "up_y", "up_z"])
        update_basis_summary()
        update_plane_fields()
        return pn.Column(_select_widget(vm, "plane_mode", "Plane mode"), plane_fields)

    def _display_controls(self):
        pn, vm = self.pn, self.vm
        ray_options = pn.Column()

        def update_ray_options(_event=None):
            ray_options.objects = ([_number_widget(vm, "ray_rows", "Ray rows"),
                                    ]
                                   if vm.render_method == "Ray trace" else [])

        vm.param.watch(update_ray_options, "render_method")
        update_ray_options()
        return pn.Column(
            _select_widget(vm, "render_method", "Render method"), ray_options,
            _select_widget(vm, "color_by", "Color by"), _select_widget(vm, "line_by", "Line by"),
            _number_widget(vm, "universe_depth", "Universe depth"),
            pn.pane.Markdown("`-1` = innermost resolved cell; `0` = root universe."),
        )

    def _filter_controls(self):
        vm = self.vm
        return self.pn.Column(
            self.pn.pane.Markdown("Filter changes take effect when you apply changes."),
            _select_widget(vm, "filter_mode", "Category"),
            _select_widget(vm, "filter_action", "Action"),
            _string_widget(vm, "filter_ids", "Material/universe IDs"),
        )

    def _diagnostic_controls(self):
        pn, vm = self.pn, self.vm
        return pn.Column(
            _select_widget(vm, "ray_validation", "Ray validation"),
            pn.pane.Markdown(
                "Fast bidirectional applies to Ray trace rendering and is experimental; "
                "tangent contacts can produce false positives."),
        )

    def _view_controls(self):
        pn, vm = self.pn, self.vm
        saved_views = pn.pane.Markdown(vm.saved_views_text, sizing_mode="stretch_width", min_width=0)
        vm.param.watch(lambda event: setattr(saved_views, "object", event.new), "saved_views_text")
        save_view = pn.widgets.Button(name="Save named view")
        restore_view = pn.widgets.Button(name="Restore view")
        delete_view = pn.widgets.Button(name="Delete view")
        save_config = pn.widgets.Button(name="Save JSON configuration")
        load_config = pn.widgets.Button(name="Load JSON configuration")
        save_view.on_click(lambda _event: vm.save_named_view())
        restore_view.on_click(lambda _event: vm.restore_named_view())
        delete_view.on_click(lambda _event: vm.delete_named_view())
        save_config.on_click(lambda _event: vm.export_view_config())
        load_config.on_click(lambda _event: vm.load_view_config())
        return pn.Column(
            _string_widget(vm, "view_name", "View name"),
            pn.Row(save_view, restore_view), delete_view, saved_views,
            pn.pane.Markdown("#### Configuration"),
            _string_widget(vm, "view_config_filename", "JSON file"),
            load_config, save_config,
        )

    def _viewport_controls(self):
        pn, vm = self.pn, self.vm
        viewport_fields = pn.Column()

        def update_viewport_fields(_event=None):
            if vm.viewport_mode == "Bounds":
                viewport_fields.objects = [
                    _number_widget(vm, "u_min", "U min"), _number_widget(vm, "u_max", "U max"),
                    _number_widget(vm, "v_min", "V min"), _number_widget(vm, "v_max", "V max"),
                ]
            else:
                viewport_fields.objects = [
                    pn.pane.Markdown("The current viewport center is retained."),
                    _number_widget(vm, "u_span", "U span"), _number_widget(vm, "v_span", "V span"),
                ]

        vm.param.watch(update_viewport_fields, "viewport_mode")
        update_viewport_fields()
        viewport = pn.Column(_select_widget(vm, "viewport_mode", "Edit viewport as"), viewport_fields)
        zoom_in, zoom_out = pn.widgets.Button(name="Zoom in"), pn.widgets.Button(name="Zoom out")
        zoom_in.on_click(lambda _event: vm.zoom(0.5))
        zoom_out.on_click(lambda _event: vm.zoom(2.0))
        viewport.append(pn.Row(zoom_in, zoom_out))
        return viewport

    def _label_controls(self):
        vm = self.vm
        return self.pn.Column(
            _select_widget(vm, "label_by", "Labels"),
            _number_widget(vm, "label_min_pixels", "Label min px"),
            _bool_widget(vm, "show_surface_labels", "Surface labels"),
            _number_widget(vm, "label_font_size", "Font size (pt)"),
        )

    def _inspection_controls(self):
        pn, vm = self.pn, self.vm
        inspect = pn.Column(
            pn.pane.Markdown("Click the slice to inspect a point."),
            _bool_widget(vm, "collect_points", "Collect points"),
            _string_widget(vm, "selection_group", "Selection group"),
            _string_widget(vm, "selection_export_filename", "CSV file"),
        )
        save_group = pn.widgets.Button(name="Save group")
        delete_group = pn.widgets.Button(name="Delete group")
        clear_selection = pn.widgets.Button(name="Clear")
        save_group.on_click(lambda _event: vm.save_selection_group())
        delete_group.on_click(lambda _event: vm.delete_selection_group())
        clear_selection.on_click(lambda _event: self._clear_selection())
        export_csv = pn.widgets.Button(name="Export CSV")
        export_csv.on_click(lambda _event: vm.export_selection_csv())
        inspect.extend([pn.Row(save_group, delete_group), pn.Row(clear_selection, export_csv)])
        return inspect

    def _export_controls(self):
        pn, vm = self.pn, self.vm
        export = pn.widgets.Button(name="Save high-quality PNG", button_type="primary")
        export.on_click(lambda _event: vm.export_png())
        return pn.Column(
            pn.pane.Markdown("Apply changes before exporting a new draft view."),
            _string_widget(vm, "export_filename", "PNG file"),
            _bool_widget(vm, "export_metadata", "Write JSON metadata"), export,
        )

    def _tap(self, event):
        self.vm.inspect(event.x, event.y)
        self._sync_selection_markers((event.x, event.y))

    def _clear_selection(self):
        self.vm.clear_selection()
        self.selection.data = {"x": [], "y": []}

    def clear_selection_markers(self):
        """Optional facade hook used when selection is cleared externally."""
        self.selection.data = {"x": [], "y": []}
        self.vm.refresh_selection_summary()

    def _sync_selection_markers(self, fallback=None):
        points = list(self.vm.viewer.selections)
        if points:
            self.selection.data = {"x": [point.uv[0] for point in points],
                                   "y": [point.uv[1] for point in points]}
        elif fallback is not None:
            self.selection.data = {"x": [fallback[0]], "y": [fallback[1]]}
        else:
            self.selection.data = {"x": [], "y": []}

    def _ranges_changed(self, event):
        if self._ranges_updating:
            return
        self.vm.set_viewport_draft(
            (event.x0, event.x1, event.y0, event.y1), constrain_to_current_aspect=True)
        self.vm.apply(plane=False)

    def _result_changed(self, event):
        result = event.new
        if result is None or self.source is None:
            return
        # Keep the image source model stable.  Bokeh's image glyph caches the
        # source it was created with, so replacing that model can update the
        # overlays while leaving the previous RGBA buffer on the canvas.
        # Assigning ``data`` emits a ColumnDataChanged event and invalidates
        # the image cache for every new plane render.
        self.source.data = _image_data(result)
        self.contours = self._column_data_source(_contour_data(result))
        self.validation = self._column_data_source(_validation_data(result))
        self.labels = self._column_data_source(_label_data(result, kind=None))
        self.surface_labels = self._column_data_source(_label_data(result, kind="surface"))
        self.contour_renderer.data_source = self.contours
        self.validation_renderer.data_source = self.validation
        self.label_renderer.data_source = self.labels
        self.surface_label_renderer.data_source = self.surface_labels
        self.label_renderer.glyph.text_font_size = "{}pt".format(result.label_font_size)
        self.surface_label_renderer.glyph.text_font_size = "{}pt".format(result.label_font_size)
        self.contour_renderer.visible = result.contour_mode == "vector"
        width, height = frame_size(result.extent, self.vm.frame_box)
        self.figure.frame_width, self.figure.frame_height = width, height
        self._ranges_updating = True
        try:
            self.figure.x_range.start, self.figure.x_range.end = result.extent[:2]
            self.figure.y_range.start, self.figure.y_range.end = result.extent[2:]
        finally:
            self._ranges_updating = False
        self.figure.xaxis.axis_label, self.figure.yaxis.axis_label = _axis_labels(self.vm.viewer.plane)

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


def _select_widget(vm, name, title):
    pn = __import__("panel")
    return pn.widgets.Select.from_param(vm.param[name], name=title, width=230)


def _number_widget(vm, name, title, width=230):
    pn = __import__("panel")
    parameter = vm.param[name]
    widget = pn.widgets.IntInput if parameter.__class__.__name__ == "Integer" else pn.widgets.FloatInput
    return widget.from_param(parameter, name=title, width=width)


def _string_widget(vm, name, title):
    pn = __import__("panel")
    widget = pn.widgets.TextInput(name=title, value=getattr(vm, name), width=230)

    def update_model(event):
        if getattr(vm, name) != event.new:
            setattr(vm, name, event.new)

    def update_widget(event):
        if widget.value != event.new:
            widget.value = event.new

    # ``value_input`` updates as the user types; ``value`` only commits after
    # Enter or blur and was causing Save actions to use stale default names.
    widget.param.watch(update_model, "value_input")
    widget.param.watch(update_model, "value")
    vm.param.watch(update_widget, name)
    return widget


def _bool_widget(vm, name, title):
    pn = __import__("panel")
    return pn.widgets.Toggle.from_param(vm.param[name], name=title)


def _vector_widgets(vm, prefix, title=None):
    pn = __import__("panel")
    return pn.Column(pn.pane.Markdown("#### {}".format(title or prefix.title())), pn.Row(
        _number_widget(vm, "{}_x".format(prefix), "X", 74),
        _number_widget(vm, "{}_y".format(prefix), "Y", 74),
        _number_widget(vm, "{}_z".format(prefix), "Z", 74),
    ))


def _image_data(result):
    x0, x1, y0, y1 = result.extent
    # A separate buffer is required even when the render result happens to be
    # contiguous: Bokeh can otherwise retain the previous binary image buffer
    # across document patches.
    array = np.array(result.image_rgba, dtype=np.uint8, copy=True, order="C")
    image = array.view(dtype=np.uint32).reshape(array.shape[:2])
    return {"image": [image], "x": [x0], "y": [y0], "dw": [x1 - x0], "dh": [y1 - y0]}


def _contour_data(result):
    segments = result.contour_segments or []
    return {
        "x0": [start[0] for start, _end in segments],
        "y0": [start[1] for start, _end in segments],
        "x1": [end[0] for _start, end in segments],
        "y1": [end[1] for _start, end in segments],
    }


def _validation_data(result):
    rectangles = result.validation_intervals or []
    return {
        "left": [item[0] for item in rectangles], "right": [item[1] for item in rectangles],
        "bottom": [item[2] for item in rectangles], "top": [item[3] for item in rectangles],
    }


def _label_data(result, kind=None):
    labels = result.labels or []
    if kind is None:
        labels = [item for item in labels if item.get("kind") != "surface"]
    else:
        labels = [item for item in labels if item.get("kind") == kind]
    return {"x": [item["x"] for item in labels], "y": [item["y"] for item in labels], "text": [item["text"] for item in labels]}


def _legend_text(legend):
    if not legend:
        return "No legend."
    entries = []
    for entry in legend[:30]:
        red, green, blue, alpha = entry.color
        entries.append(
            "<span style='white-space:nowrap;margin-right:0.8em'>"
            "<span style='display:inline-block;width:0.8em;height:0.8em;"
            "background:rgba({},{},{},{});border:1px solid #888'></span> "
            "<code>{}</code></span>".format(red, green, blue, alpha / 255.0, entry.label))
    suffix = " … {} more".format(len(legend) - 30) if len(legend) > 30 else ""
    return "### Legend\n\n<div>" + "".join(entries) + suffix + "</div>"


def _axis_labels(plane):
    labels = {"z": ("X", "Y"), "y": ("X", "Z"), "x": ("Y", "Z")}
    return labels.get(plane.axis, ("U", "V"))


def _format_vector(vector):
    return "(" + ", ".join("{:.3g}".format(float(value)) for value in vector) + ")"


def _basis_text(plane):
    """Format the origin and unit U/V/N vector endpoints for the plane controls."""
    if plane.origin is None or plane.normal is None:
        raise ValueError("basis display requires an arbitrary plane")
    origin = tuple(float(value) for value in plane.origin)
    normal = np.asarray(plane.normal, dtype=float)
    normal_length = np.linalg.norm(normal)
    if normal_length <= 1e-15:
        raise ValueError("normal vector cannot have zero length")
    u_end = plane.to_world(1.0, 0.0)
    v_end = plane.to_world(0.0, 1.0)
    n_end = tuple(origin[index] + normal[index] / normal_length for index in range(3))
    return (
        "Origin = `{}`  \n"
        "U: `{}` → `{}`  \n"
        "V: `{}` → `{}`  \n"
        "N: `{}` → `{}`".format(
            _format_vector(origin), _format_vector(origin), _format_vector(u_end),
            _format_vector(origin), _format_vector(v_end),
            _format_vector(origin), _format_vector(n_end)))


def _axis_basis_for_manual(axis):
    """Return the public axis-plane N/V orientation for Manual mode."""
    axis = str(axis).lower()
    normals = {"x": (1.0, 0.0, 0.0), "y": (0.0, -1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    ups = {"x": (0.0, 0.0, 1.0), "y": (0.0, 0.0, 1.0), "z": (0.0, 1.0, 0.0)}
    if axis not in normals:
        raise ValueError("axis must be 'x', 'y', or 'z'")
    return normals[axis], ups[axis]
