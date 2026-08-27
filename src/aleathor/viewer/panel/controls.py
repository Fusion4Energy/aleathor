# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Build the Panel control rail from one ``SliceSession``.

Each section translates a user gesture into a session command or Param value;
the session remains the authority for draft and committed state.  This module
does not own watcher lifetimes: register every watcher through ``view._watch``
so ``PanelBokehView.close()`` can release it.  Add or rearrange controls here,
but put rendering rules in ``session.py`` and visual layout outside the rail in
``view.py``.
"""

import json
import panel as pn

from .geometry import axis_basis_for_manual, axis_rotation_plane
from .presentation import basis_text, diagnostic_result_catalog


class SliceControls:
    """Compose the control rail while delegating lifecycle ownership to its view."""

    def __init__(self, view):
        self.view = view
        self.label_by_widget = None

    @property
    def pn(self):
        return self.view.pn

    @property
    def vm(self):
        return self.view.vm

    def _watch(self, owner, callback, names):
        self.view._watch(owner, callback, names)

    def _set_catalog_detail(self, value):
        self.view._set_catalog_detail(value)

    def _clear_selection(self):
        self.view._clear_selection()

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

        self._watch(query, update_matches, "value")
        return pn.Column(query, matches)

    def _plane_controls(self):
        pn, vm = self.pn, self.vm
        plane_fields = pn.Column()
        basis_summary = pn.pane.Markdown()

        def update_basis_summary(_event=None):
            if vm.plane_mode == "Coordinate plane":
                basis_summary.object = ""
                return
            try:
                plane = vm.draft_plane()
                basis_summary.object = basis_text(plane)
            except (TypeError, ValueError) as exc:
                basis_summary.object = "Invalid plane: `{}`".format(exc)

        def sync_manual_basis(event):
            """Carry the current plane basis into Custom plane's N and V inputs."""
            if event.new != "Custom plane" or event.old == "Custom plane":
                return
            if event.old == "Rotate about axis":
                plane = axis_rotation_plane(vm.origin, vm.rotation_axis, vm.rotation_angle)
                normal, up = plane.normal, plane.up
            else:
                normal, up = axis_basis_for_manual(vm.axis)
            vm.normal_x, vm.normal_y, vm.normal_z = normal
            vm.up_x, vm.up_y, vm.up_z = up

        # Construct each mode only once. Recreating parameter widgets on every
        # mode change created accumulating bindings and visible notebook lag.
        axis_fields = pn.Column(
            _select_widget(vm, "axis", "Slice axis", self._watch), _vector_widgets(vm, "origin"),
            pn.pane.Markdown("The selected axis uses its matching Origin component."),
        )
        vertical_fields = pn.Column(
            _vector_widgets(vm, "origin"),
            _select_widget(vm, "rotation_axis", "Rotation axis", self._watch),
            _number_widget(vm, "rotation_angle", "Angle (°)"),
        )
        manual_fields = pn.Column(
            _vector_widgets(vm, "origin"), _vector_widgets(vm, "normal", "N"),
            _vector_widgets(vm, "up", "V"),
        )
        flip_normal = pn.widgets.Button(name="Flip normal", width=140)
        flip_normal.on_click(lambda _event: vm.flip_custom_plane_normal())
        manual_fields.append(flip_normal)
        mcnp_basis_fields = pn.Column(
            pn.pane.Markdown(
                "Enter the MCNP-style in-plane basis vectors directly. The viewer "
                "derives the normal as **U × V**."),
            _vector_widgets(vm, "origin"),
            _vector_widgets(vm, "mcnp_u", "U (horizontal)"),
            _vector_widgets(vm, "mcnp_v", "V (vertical)"),
        )
        two_point_fields = pn.Column(
            pn.pane.Markdown(
                "Point 1 is the origin of the selected rotation axis. Point 2 "
                "sets the rotation angle around that axis."),
            _select_widget(vm, "rotation_axis", "Rotation axis", self._watch),
        )
        point_fields = pn.Column(
            pn.pane.Markdown(
                "Enter three non-collinear world-space points, or use **Pick from plot** "
                "and click the current slice. Point 1→Point 2 defines horizontal; "
                "apply changes after all three points are set."),
        )
        pick_buttons = []
        for index in range(1, 3):
            button = pn.widgets.Button(name="Pick from plot", width=140)
            button.on_click(lambda _event, point_index=index: vm.pick_plane_point(point_index))
            pick_buttons.append((index, button))
            two_point_fields.append(pn.Column(
                _vector_widgets(vm, "point{}".format(index), "Point {}".format(index)), button))
        for index in range(1, 4):
            button = pn.widgets.Button(name="Pick from plot", width=140)
            button.on_click(lambda _event, point_index=index: vm.pick_plane_point(point_index))
            pick_buttons.append((index, button))
            point_fields.append(pn.Column(
                _vector_widgets(vm, "point{}".format(index), "Point {}".format(index)), button))

        def update_pick_buttons(_event=None):
            active = vm.picking_plane_point
            for index, button in pick_buttons:
                button.name = "Click the plot…" if active == index else "Pick from plot"
                button.button_type = "primary" if active == index else "default"

        fields_by_mode = {
            "Coordinate plane": axis_fields,
            "Rotate about axis": vertical_fields,
            "Custom plane": manual_fields,
            "MCNP basis": mcnp_basis_fields,
            "Plane from 2 points": two_point_fields,
            "Plane from 3 points": point_fields,
        }

        def update_plane_fields(_event=None):
            plane_fields.objects = [fields_by_mode[vm.plane_mode]]
            if vm.plane_mode != "Coordinate plane":
                plane_fields.append(basis_summary)

        self._watch(vm, sync_manual_basis, "plane_mode")
        self._watch(vm, update_plane_fields, "plane_mode")
        self._watch(vm, update_pick_buttons, "picking_plane_point")
        self._watch(vm, update_basis_summary, [
            "plane_mode", "origin_x", "origin_y", "origin_z", "rotation_axis", "rotation_angle",
            "normal_x", "normal_y", "normal_z", "up_x", "up_y", "up_z",
            "mcnp_u_x", "mcnp_u_y", "mcnp_u_z", "mcnp_v_x", "mcnp_v_y", "mcnp_v_z",
            "point1_x", "point1_y", "point1_z", "point2_x", "point2_y", "point2_z",
            "point3_x", "point3_y", "point3_z"])
        update_basis_summary()
        update_pick_buttons()
        update_plane_fields()
        return pn.Column(
            _select_widget(vm, "plane_mode", "Plane mode", self._watch), plane_fields)

    def _display_controls(self):
        pn, vm = self.pn, self.vm
        render_options = pn.Column()

        def update_render_options(_event=None):
            render_options.objects = (
                [_number_widget(vm, "grid_resolution", "Resolution")]
                if vm.render_method == "Grid" else
                [_number_widget(vm, "ray_rows", "Ray rows")]
            )

        self._watch(vm, update_render_options, "render_method")
        update_render_options()
        return pn.Column(
            _select_widget(vm, "render_method", "Render method", self._watch), render_options,
            _select_widget(vm, "color_by", "Color by", self._watch),
            _select_widget(vm, "line_by", "Line by", self._watch),
            _number_widget(vm, "universe_depth", "Universe depth"),
            pn.pane.Markdown("`-1` = innermost resolved cell; `0` = root universe."),
        )

    def _filter_controls(self):
        vm = self.vm
        return self.pn.Column(
            self.pn.pane.Markdown("Filter changes take effect when you apply changes."),
            _select_widget(vm, "filter_mode", "Category", self._watch),
            _select_widget(vm, "filter_action", "Action", self._watch),
            _string_widget(vm, "filter_ids", "Material/universe IDs", self._watch),
        )

    def _diagnostic_controls(self):
        pn, vm = self.pn, self.vm
        action = vm.diagnostic_primary_action()
        run = pn.widgets.Button(
            name=action["label"], button_type="warning", width=230,
            disabled=action["disabled"])
        deep = pn.widgets.Button(name="Deep scan selected component", width=230, disabled=True)
        recheck = pn.widgets.Button(name="Recheck selected boundary", width=230, disabled=True)
        focus_first = pn.widgets.Button(
            name="Focus highest-priority finding", width=230, disabled=True)
        cancel = pn.widgets.Button(name="Cancel geometry check", width=230, disabled=True)
        clear = pn.widgets.Button(name="Clear geometry results", width=230)
        export_receipt = pn.widgets.Button(name="Export diagnostic receipt", width=230)
        save_checkpoint = pn.widgets.Button(
            name="Save arrangement checkpoint", width=230, disabled=True)
        load_checkpoint = pn.widgets.Button(
            name="Load arrangement checkpoint", width=230)
        summary = pn.pane.Markdown(
            vm.diagnostic_summary_text, sizing_mode="stretch_width",
            css_classes=["aleathor-diagnostic-summary"])
        detail = pn.pane.Markdown(vm.diagnostic_detail_text, sizing_mode="stretch_width")
        evidence_text = pn.widgets.TextAreaInput(
            name="Local diagnostic receipt", value=vm.diagnostic_selected_evidence_text,
            height=190, width=230)
        cards_text = pn.widgets.TextAreaInput(
            name="Involved MCNP-style cards", value=vm.diagnostic_selected_cards_text,
            height=240, width=230)
        copy_evidence = pn.widgets.Button(
            name="Copy local evidence", width=230)
        copy_cards = pn.widgets.Button(
            name="Copy involved cards", width=230)

        clipboard_code = """
const value = target.value ?? ""
if (!value)
  return
if (navigator.clipboard && window.isSecureContext) {
  navigator.clipboard.writeText(value)
} else {
  const node = document.createElement("textarea")
  node.value = value
  node.style.position = "fixed"
  node.style.opacity = "0"
  document.body.appendChild(node)
  node.select()
  document.execCommand("copy")
  node.remove()
}
"""
        copy_evidence.jscallback(
            args={"target": evidence_text}, clicks=clipboard_code)
        copy_cards.jscallback(args={"target": cards_text}, clicks=clipboard_code)
        selected_actions = pn.Column(
            pn.pane.Markdown(
                "Coordinates are copied in their labelled world or active-universe "
                "frame. Card text is normalized from the loaded model; it is not a "
                "verbatim source-file excerpt."),
            evidence_text, copy_evidence, cards_text, copy_cards,
            visible=bool(vm.diagnostic_selected_evidence_text),
            sizing_mode="stretch_width")
        profile_help = pn.pane.Markdown(sizing_mode="stretch_width")
        domain_fields = pn.Column()
        results_header = pn.pane.Markdown("No diagnostic results.")
        results = pn.Column(
            sizing_mode="stretch_width", height=320,
            styles={"overflow-y": "auto"})
        result_buttons = {}
        run.on_click(lambda _event: vm.start_guided_geometry_check())
        deep.on_click(lambda _event: vm.start_deep_scan_selected_component())
        recheck.on_click(lambda _event: vm.rerun_selected_critical_finding())
        cancel.on_click(lambda _event: vm.cancel_bounded_diagnostics())
        clear.on_click(lambda _event: vm.clear_bounded_diagnostics())
        export_receipt.on_click(lambda _event: vm.export_diagnostic_receipt())
        save_checkpoint.on_click(
            lambda _event: vm.export_arrangement_checkpoint())
        load_checkpoint.on_click(
            lambda _event: vm.load_arrangement_checkpoint())
        self._watch(vm, lambda event: setattr(summary, "object", event.new),
                    "diagnostic_summary_text")
        self._watch(vm, lambda event: setattr(detail, "object", event.new),
                    "diagnostic_detail_text")

        def update_selected_actions(_event=None):
            evidence_text.value = vm.diagnostic_selected_evidence_text
            cards_text.value = vm.diagnostic_selected_cards_text
            available = bool(vm.diagnostic_selected_evidence_text)
            selected_actions.visible = available
            copy_evidence.disabled = not available
            copy_cards.disabled = not bool(vm.diagnostic_selected_cards_text)

        self._watch(vm, update_selected_actions,
                    ["diagnostic_selected_evidence_text",
                     "diagnostic_selected_cards_text"])
        update_selected_actions()
        def update_primary_action(_event=None):
            action = vm.diagnostic_primary_action()
            run.name = action["label"]
            run.disabled = action["disabled"]
            run.button_type = (
                "primary" if action["action"] in {"verify", "resume"}
                else "warning")

        self._watch(vm, update_primary_action,
                    ["diagnostic_running", "diagnostic_stale",
                     "transition_diagnostic_report"])
        update_primary_action()

        def update_checkpoint_actions(_event=None):
            report = vm.transition_diagnostic_report or {}
            export_receipt.disabled = bool(
                vm.diagnostic_running or vm.diagnostic_stale or
                (vm.diagnostic_report is None and
                 vm.transition_diagnostic_report is None))
            save_checkpoint.disabled = bool(
                vm.diagnostic_running or vm.diagnostic_stale or
                report.get("verification_scope") != "full_view")
            load_checkpoint.disabled = bool(vm.diagnostic_running)

        self._watch(vm, update_checkpoint_actions,
                    ["diagnostic_running", "diagnostic_stale",
                     "diagnostic_report", "transition_diagnostic_report"])
        update_checkpoint_actions()
        self._watch(vm, lambda event: setattr(cancel, "disabled", not event.new),
                    "diagnostic_running")
        self._watch(vm, lambda event: setattr(
            deep, "disabled", vm.diagnostic_running or vm.diagnostic_stale or (
                vm.diagnostic_selected_component_index < 0 and
                vm.diagnostic_selected_bounds is None)),
                    ["diagnostic_running", "diagnostic_stale",
                     "diagnostic_selected_component_index",
                     "diagnostic_selected_bounds"])
        self._watch(vm, lambda event: setattr(
            recheck, "disabled", vm.diagnostic_running or vm.diagnostic_stale or
            vm.diagnostic_selected_critical_index < 0),
                    ["diagnostic_running", "diagnostic_stale",
                     "diagnostic_selected_critical_index"])

        def update_result_selection(_event=None):
            selected = (("coverage", vm.diagnostic_selected_component_index)
                        if vm.diagnostic_selected_component_index >= 0 else
                        ("critical", vm.diagnostic_selected_critical_index))
            for key, button in result_buttons.items():
                button.button_type = "primary" if key == selected else "default"

        def update_results(_event=None):
            catalog = diagnostic_result_catalog(
                vm.diagnostic_report, vm.transition_diagnostic_report,
                finding_filter=vm.diagnostic_finding_filter,
                sort_by=vm.diagnostic_result_sort,
                maximum=vm.diagnostic_max_results)
            rows = catalog["rows"]
            focus_first.disabled = bool(
                vm.diagnostic_running or vm.diagnostic_stale or not rows)
            result_buttons.clear()
            objects = []
            for row in rows:
                button = pn.widgets.Button(
                    name=row["label"], width=230, align="start",
                    disabled=vm.diagnostic_stale)
                button.on_click(lambda _event, source=row["source"],
                                index=row["index"]:
                                vm.select_diagnostic_result(
                                    source, index, focus=True))
                result_buttons[(row["source"], row["index"])] = button
                objects.append(button)
            results.objects = objects or [
                pn.pane.Markdown("No findings match the current filter.")]
            if catalog["omitted"]:
                results_header.object = (
                    "Showing **{} of {}** grouped results; {} omitted by the "
                    "viewer cap.".format(
                        len(rows), catalog["total"], catalog["omitted"]))
            else:
                results_header.object = "**{}** grouped result(s).".format(
                    catalog["total"])
            update_result_selection()

        def focus_first_result(_event=None):
            catalog = diagnostic_result_catalog(
                vm.diagnostic_report, vm.transition_diagnostic_report,
                finding_filter=vm.diagnostic_finding_filter,
                sort_by=vm.diagnostic_result_sort, maximum=1)
            if catalog["rows"]:
                row = catalog["rows"][0]
                vm.select_diagnostic_result(
                    row["source"], row["index"], focus=True)

        focus_first.on_click(focus_first_result)

        self._watch(vm, update_results,
                    ["diagnostic_report", "transition_diagnostic_report",
                     "diagnostic_finding_filter", "diagnostic_result_sort",
                     "diagnostic_max_results", "diagnostic_running",
                     "diagnostic_stale"])
        self._watch(vm, update_result_selection,
                    ["diagnostic_selected_component_index",
                     "diagnostic_selected_critical_index"])
        update_results()

        def update_domain_fields(_event=None):
            if vm.diagnostic_required_domain == "Custom U/V domain is required":
                domain_fields.objects = [
                    _number_widget(vm, "diagnostic_domain_u_min", "Required U min"),
                    _number_widget(vm, "diagnostic_domain_u_max", "Required U max"),
                    _number_widget(vm, "diagnostic_domain_v_min", "Required V min"),
                    _number_widget(vm, "diagnostic_domain_v_max", "Required V max"),
                ]
            else:
                domain_fields.objects = []

        self._watch(vm, update_domain_fields, "diagnostic_required_domain")
        update_domain_fields()
        profile_descriptions = {
            "Fast": "Complete sparse screening, then verify a centre-first limited batch with explicit partial status.",
            "Balanced": "Screen at approximately 2.5-unit ray spacing and continue every planned verification page.",
            "Thorough": "Denser screening and stronger local numerical budgets; cancellable, but not a mathematical proof.",
        }

        def update_profile_help(_event=None):
            profile_help.object = profile_descriptions[vm.diagnostic_quality]

        self._watch(vm, update_profile_help, "diagnostic_quality")
        update_profile_help()
        advanced = pn.Accordion((
            "Advanced diagnostic safety caps",
            pn.Column(
                _select_widget(vm, "diagnostic_deep_mode", "Deep-scan method", self._watch),
                _select_widget(vm, "diagnostic_required_domain", "Gap domain", self._watch),
                domain_fields,
                _number_widget(vm, "diagnostic_max_pixels", "Maximum fast-grid pixels"),
                _number_widget(vm, "diagnostic_max_tiles", "Maximum refinement tiles"),
                _number_widget(vm, "diagnostic_max_components", "Maximum retained components"),
                _number_widget(vm, "diagnostic_transition_rays", "Maximum rays per direction"),
                _number_widget(vm, "diagnostic_max_critical_tiles", "Verification batch size cap"),
                _number_widget(vm, "diagnostic_verification_batches", "Batch-count cap (0 = unlimited)"),
                _number_widget(vm, "diagnostic_critical_tile_span", "Maximum critical tile span"),
                _number_widget(vm, "diagnostic_arrangement_tile_span", "Full-view arrangement page span"),
                _number_widget(vm, "diagnostic_arrangement_batches", "Full-view batches per action (0 = unlimited)"),
                _number_widget(vm, "diagnostic_arrangement_subdivision_depth", "Full-view subdivision depth"),
                _number_widget(vm, "diagnostic_max_curves_per_tile", "Curves per critical tile"),
                _number_widget(vm, "diagnostic_critical_scratch_bytes", "Critical scratch bytes"),
                _number_widget(vm, "diagnostic_max_workers", "OpenMP worker cap"),
                _number_widget(vm, "diagnostic_parallel_scratch_bytes", "Aggregate parallel scratch bytes"),
                _number_widget(vm, "diagnostic_checkpoint_autosave_seconds", "Checkpoint autosave interval (s)"),
                _number_widget(vm, "diagnostic_deep_max_pixels", "Deep-scan max pixels"),
                _number_widget(vm, "diagnostic_deep_max_scratch_bytes", "Deep-scan scratch bytes"),
                _number_widget(vm, "diagnostic_deep_max_workers", "Deep-scan worker cap"),
                _number_widget(vm, "diagnostic_deep_max_tiles", "Deep-scan maximum tiles"),
                _number_widget(vm, "diagnostic_max_results", "Maximum result-list rows"),
            )), active=[])
        how_it_works = pn.Accordion((
            "How geometry checking works",
            pn.pane.Markdown(
                "The first action screens the complete visible slice and verifies "
                "prioritized suspicious regions. The next action analytically "
                "covers every visible arrangement page. A clean verdict is shown "
                "only after that full pass completes. Red triangles are gaps, "
                "magenta diamonds are overlaps, orange crosses are non-adjacent "
                "transitions, yellow circles are unresolved, and blue regions are "
                "queued or provisional. Gap claims require an explicitly declared "
                "required domain.")), active=[])
        checkpoint_controls = pn.Accordion((
            "Checkpoint and reproducibility",
            pn.Column(
                pn.pane.Markdown(
                    "Save or load once to arm atomic autosave. Progress is then "
                    "saved at action completion and periodically during long runs."),
                _string_widget(vm, "diagnostic_checkpoint_filename",
                               "Checkpoint JSON", self._watch),
                load_checkpoint, save_checkpoint,
                _string_widget(vm, "diagnostic_export_filename",
                               "Receipt JSON", self._watch),
                export_receipt,
            )), active=[])
        return pn.Column(
            pn.pane.Markdown("#### Bounded geometry diagnostics"),
            _select_widget(vm, "diagnostic_quality", "Quality", self._watch),
            _select_widget(vm, "diagnostic_finding_filter", "Show findings", self._watch),
            profile_help,
            run, cancel, clear,
            pn.pane.Markdown("#### Diagnostic verdict"), summary,
            pn.pane.Markdown("#### Results"),
            _select_widget(vm, "diagnostic_result_sort", "Sort by", self._watch),
            focus_first, results_header, results,
            pn.pane.Markdown("#### Selected diagnostic"), detail,
            deep, recheck, selected_actions,
            checkpoint_controls, advanced, how_it_works,
        )

    def _view_controls(self):
        pn, vm = self.pn, self.vm
        saved_views = pn.pane.Markdown(vm.saved_views_text, sizing_mode="stretch_width", min_width=0)
        self._watch(vm, lambda event: setattr(saved_views, "object", event.new), "saved_views_text")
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
            _string_widget(vm, "view_name", "View name", self._watch),
            pn.Row(save_view, restore_view), delete_view, saved_views,
            pn.pane.Markdown("#### Configuration"),
            _string_widget(vm, "view_config_filename", "JSON file", self._watch),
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

        self._watch(vm, update_viewport_fields, "viewport_mode")
        update_viewport_fields()
        viewport = pn.Column(
            _select_widget(vm, "viewport_mode", "Edit viewport as", self._watch),
            viewport_fields)
        zoom_in, zoom_out = pn.widgets.Button(name="Zoom in"), pn.widgets.Button(name="Zoom out")
        zoom_in.on_click(lambda _event: vm.zoom(0.5))
        zoom_out.on_click(lambda _event: vm.zoom(2.0))
        viewport.append(pn.Row(zoom_in, zoom_out))
        return viewport

    def _label_controls(self):
        vm = self.vm
        self.label_by_widget = _select_widget(vm, "label_by", "Labels", self._watch)
        return self.pn.Column(
            self.label_by_widget,
            _number_widget(vm, "label_min_pixels", "Label min px"),
            _bool_widget(vm, "show_surface_labels", "Surface labels"),
            _select_widget(vm, "surface_label_method", "Surface labels from", self._watch),
            _number_widget(vm, "label_font_size", "Font size (pt)"),
        )

    def _inspection_controls(self):
        pn, vm = self.pn, self.vm
        inspect = pn.Column(
            pn.pane.Markdown("Click the slice to inspect a point."),
            _bool_widget(vm, "collect_points", "Collect points"),
            _string_widget(vm, "selection_group", "Selection group", self._watch),
            _string_widget(vm, "selection_export_filename", "CSV file", self._watch),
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
            _string_widget(vm, "export_filename", "PNG file", self._watch),
            _bool_widget(vm, "export_metadata", "Write JSON metadata"), export,
        )


def _select_widget(vm, name, title, watch):
    parameter = vm.param[name]
    widget = pn.widgets.Select(
        name=title, options=parameter.objects, value=getattr(vm, name), width=230)

    def update_model(event):
        if getattr(vm, name) != event.new:
            setattr(vm, name, event.new)

    def update_widget(event):
        if widget.value != event.new:
            widget.value = event.new

    # Explicit watchers avoid the first-event loss observed with from_param in
    # some notebook comm implementations, and give the view ownership of both
    # directions so they are detached on close.
    watch(widget, update_model, "value")
    watch(vm, update_widget, name)
    return widget


def _number_widget(vm, name, title, width=230):
    parameter = vm.param[name]
    widget = pn.widgets.IntInput if parameter.__class__.__name__ == "Integer" else pn.widgets.FloatInput
    return widget.from_param(parameter, name=title, width=width)


def _string_widget(vm, name, title, watch):
    widget = pn.widgets.TextInput(name=title, value=getattr(vm, name), width=230)

    def update_model(event):
        if getattr(vm, name) != event.new:
            setattr(vm, name, event.new)

    def update_widget(event):
        if widget.value != event.new:
            widget.value = event.new

    # ``value_input`` updates as the user types; ``value`` only commits after
    # Enter or blur and was causing Save actions to use stale default names.
    # All explicit Param watchers are registered with the view lifecycle.  A
    # rendered notebook can therefore be closed without retaining widgets or
    # session callbacks after repeated displays.
    watch(widget, update_model, "value_input")
    watch(widget, update_model, "value")
    watch(vm, update_widget, name)
    return widget


def _bool_widget(vm, name, title):
    return pn.widgets.Toggle.from_param(vm.param[name], name=title)


def _vector_widgets(vm, prefix, title=None):
    return pn.Column(pn.pane.Markdown("#### {}".format(title or prefix.title())), pn.Row(
        _number_widget(vm, "{}_x".format(prefix), "X", 74),
        _number_widget(vm, "{}_y".format(prefix), "Y", 74),
        _number_widget(vm, "{}_z".format(prefix), "Z", 74),
    ))

def build_controls(view):
    """Build the established control order for a Panel slice viewer."""
    controls = SliceControls(view)
    pn = controls.pn
    sections = (
        ("Plane", controls._plane_controls()),
        ("Viewport", controls._viewport_controls()),
        ("Display", controls._display_controls()),
        ("Labels", controls._label_controls()),
        ("Filters", controls._filter_controls()),
        ("Errors & Diagnostics", controls._diagnostic_controls()),
        ("Inspect & Collection", controls._inspection_controls()),
        ("Views", controls._view_controls()),
        ("Export", controls._export_controls()),
    )
    accordion = pn.Accordion(
        *sections, active=[0], toggle=True, width=275, css_classes=["aleathor-panel-controls"])
    apply_changes = pn.widgets.Button(name="Apply changes", button_type="primary", width=230)
    # Apply is sent as one browser-side request containing the current label
    # mode.  In notebook comms, a Select change and a closely following button
    # event can otherwise arrive out of order and make the label mode appear
    # one selection behind (most visibly for cell <-> none).
    apply_request = pn.widgets.TextInput(value="", visible=False)
    apply_changes.js_on_click(args={
        "label_by": controls.label_by_widget,
        "request": apply_request,
    }, code="""
request.value = JSON.stringify({
  nonce: `${Date.now()}-${Math.random()}`,
  label_by: label_by.value,
})
""")

    def apply_snapshot(event):
        _apply_control_snapshot(controls.vm, event.new)

    controls._watch(apply_request, apply_snapshot, "value")
    return pn.Column(accordion, apply_changes, apply_request)


def _apply_control_snapshot(vm, payload):
    """Apply a browser-captured control snapshot as one server transaction."""
    try:
        snapshot = json.loads(payload)
        label_by = snapshot["label_by"]
        if label_by not in vm.param.label_by.objects:
            raise ValueError("unsupported label category")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        vm.status_text = "Apply changes failed: {}".format(exc)
        return
    vm.label_by = label_by
    vm.apply(plane=True)
