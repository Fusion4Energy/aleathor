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
from .presentation import (basis_text, investigation_header_text,
                           investigation_presentation_state,
                           diagnostic_result_catalog,
                           diagnostic_row_contains)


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
        query = pn.widgets.TextInput(label="{} ID".format(title), placeholder="Enter an exact ID", width=230)
        matches = pn.Column(pn.pane.Markdown("Enter an ID to look it up."), sizing_mode="stretch_width")

        def update_matches(event=None):
            identifier = vm.catalog_match(kind, query.value)
            if identifier is None:
                message = "Enter an exact ID to look it up." if not query.value.strip() else "No matching {}.".format(kind)
                matches.objects = [pn.pane.Markdown(message)]
                return
            button = pn.widgets.Button(label="{} {}".format(title, identifier), width=230)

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
        slice_positions = {
            axis: _number_widget(vm, "origin_" + axis, "Slice position (world {})".format(axis.upper()))
            for axis in ("x", "y", "z")
        }
        slice_position = pn.Column(slice_positions[vm.axis])

        def update_slice_position(_event=None):
            slice_position.objects = [slice_positions[vm.axis]]

        self._watch(vm, update_slice_position, "axis")
        axis_fields = pn.Column(
            _select_widget(vm, "axis", "Slice axis", self._watch),
            slice_position,
        )
        vertical_fields = pn.Column(
            _vector_widgets(vm, "origin", "Rotation pivot (world XYZ)"),
            _select_widget(vm, "rotation_axis", "Rotation axis", self._watch),
            _number_widget(vm, "rotation_angle", "Angle (°)"),
        )
        manual_fields = pn.Column(
            _vector_widgets(vm, "origin", "Plane origin (world XYZ)"), _vector_widgets(vm, "normal", "N"),
            _vector_widgets(vm, "up", "V"),
        )
        flip_normal = pn.widgets.Button(label="Flip normal", width=140)
        flip_normal.on_click(lambda _event: vm.flip_custom_plane_normal())
        manual_fields.append(flip_normal)
        mcnp_basis_fields = pn.Column(
            pn.pane.Markdown(
                "Enter the MCNP-style in-plane basis vectors directly. The viewer "
                "derives the normal as **U × V**."),
            _vector_widgets(vm, "origin", "Plane origin (world XYZ)"),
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
            button = pn.widgets.Button(label="Pick from plot", width=140)
            button.on_click(lambda _event, point_index=index: vm.pick_plane_point(point_index))
            pick_buttons.append((index, button))
            two_point_fields.append(pn.Column(
                _vector_widgets(vm, "point{}".format(index), "Point {}".format(index)), button))
        for index in range(1, 4):
            button = pn.widgets.Button(label="Pick from plot", width=140)
            button.on_click(lambda _event, point_index=index: vm.pick_plane_point(point_index))
            pick_buttons.append((index, button))
            point_fields.append(pn.Column(
                _vector_widgets(vm, "point{}".format(index), "Point {}".format(index)), button))

        def update_pick_buttons(_event=None):
            active = vm.picking_plane_point
            for index, button in pick_buttons:
                button.label = "Click the plot…" if active == index else "Pick from plot"
                button.color = "primary" if active == index else "default"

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
            _select_widget(vm, "plane_mode", "Plane mode", self._watch),
            plane_fields,
            pn.pane.Markdown("#### Viewport"),
            self._viewport_controls())

    def _display_controls(self):
        pn, vm = self.pn, self.vm
        render_options = pn.Column()
        plot_size_options = pn.Column()

        def update_render_options(_event=None):
            render_options.objects = (
                [_number_widget(vm, "grid_resolution", "Resolution")]
                if vm.render_method == "Grid" else
                [_number_widget(vm, "ray_rows", "Ray rows")]
            )

        self._watch(vm, update_render_options, "render_method")

        def update_plot_size_options(_event=None):
            plot_size_options.objects = (
                [_number_widget(vm, "plot_width", "Plot width (px)")]
                if vm.plot_size_mode == "Fixed width" else [])

        self._watch(vm, update_plot_size_options, "plot_size_mode")
        update_render_options()
        update_plot_size_options()
        color_options = {
            "cell": "cell", "material": "material", "density": "density",
            "universe": "universe", "IMP_N": "importance:neutron",
            "IMP_P": "importance:photon", "IMP_E": "importance:electron",
        }
        depth_options = {
            ("Innermost resolved cell" if depth == -1 else
             "Depth 0 (root)" if depth == 0 else "Depth {}".format(depth)): depth
            for depth in vm.param.universe_depth.objects
        }
        return pn.Column(
            pn.pane.Markdown("#### On-screen plot size"),
            _select_widget(vm, "plot_size_mode", "Width", self._watch),
            plot_size_options,
            pn.pane.Markdown(
                "The height follows the slice aspect ratio. This does not change "
                "the U/V area or sampling resolution."),
            pn.pane.Markdown("#### Rendering"),
            _select_widget(vm, "render_method", "Render method", self._watch), render_options,
            _select_widget(vm, "color_by", "Color by", self._watch,
                           options=color_options),
            _select_widget(vm, "line_by", "Line by", self._watch),
            _select_widget(vm, "universe_depth", "Universe depth", self._watch,
                           options=depth_options),
            pn.pane.Markdown("Only hierarchy depths available in this model are listed."),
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
        action = vm.investigation_primary_action()
        run = pn.widgets.Button(
            label=action["label"], color="warning", width=190,
            disabled=action["disabled"])
        verified_run = pn.widgets.Button(label="Verify native boundaries", width=190)
        verified_clear = pn.widgets.Button(label="Clear native scan", width=135)
        verified_export = pn.widgets.Button(
            label="Export native evidence", width=160)
        verified_status = pn.pane.Markdown(
            vm.verified_slice_status, sizing_mode="stretch_width", min_width=180)
        def verified_action(_event):
            if vm.verified_slice_page_running and not vm.verified_slice_running:
                return
            if vm.verified_slice_running:
                vm.pause_verified_slice_scan()
            elif vm.verified_slice_report is not None:
                vm.resume_verified_slice_scan()
            else:
                vm.start_verified_slice_scan()
        verified_run.on_click(verified_action)
        verified_clear.on_click(lambda _event: vm.clear_verified_slice_scan())
        verified_export.on_click(
            lambda _event: vm.export_verified_slice_report())
        def update_verified_controls(_event=None):
            report = vm.verified_slice_report
            verified_run.label = (
                "Pause requested…" if vm.verified_slice_page_running and
                not vm.verified_slice_running else
                "Pause native scan" if vm.verified_slice_running else
                "Resume native scan" if report is not None and not report["finished"]
                else "Verify native boundaries")
            verified_clear.disabled = report is None
            verified_export.disabled = report is None
            verified_run.disabled = bool(
                vm.verified_slice_page_running and
                not vm.verified_slice_running)
            verified_status.object = vm.verified_slice_status
        self._watch(vm, update_verified_controls,
                    ["verified_slice_report", "verified_slice_running",
                     "verified_slice_page_running",
                     "verified_slice_status"])
        update_verified_controls()
        deep = pn.widgets.Button(label="Deep scan selected component", disabled=True)
        recheck = pn.widgets.Button(label="Recheck selected boundary", disabled=True)
        verify_area = pn.widgets.Button(
            label="Recheck neighborhood", disabled=True)
        undo_remove = pn.widgets.Button(label="Undo remove", disabled=True)
        focus_first = pn.widgets.Button(
            label="Show first finding", disabled=True)
        cancel = pn.widgets.Button(label="Cancel", width=72, disabled=True)
        previous = pn.widgets.Button(label="Previous", width=86, disabled=True)
        next_result = pn.widgets.Button(label="Next", width=64, disabled=True)
        location_position = pn.pane.Markdown(min_width=110)
        sample_previous = pn.widgets.Button(label="Previous sample", width=120,
                                            disabled=True)
        sample_next = pn.widgets.Button(label="Next sample", width=100,
                                        disabled=True)
        sample_status = pn.pane.Markdown(visible=False, min_width=180)
        show_context = pn.widgets.Button(label="Show context", width=105,
                                         disabled=True)
        inspect_closer = pn.widgets.Button(label="Zoom in", width=85,
                                           disabled=True)
        show_overview = pn.widgets.Button(label="Show checked area", width=135,
                                          disabled=True)
        clear = pn.widgets.Button(label="Clear geometry results")
        check_selector = pn.widgets.Select(
            label="Previous checks", options=vm.diagnostic_check_choices(),
            value=vm.diagnostic_active_check_id, sizing_mode="stretch_width")
        export_investigation = pn.widgets.Button(
            label="Export investigation", color="primary")
        export_receipt = pn.widgets.Button(label="Export legacy receipt")
        save_checkpoint = pn.widgets.Button(
            label="Save arrangement checkpoint", disabled=True)
        load_checkpoint = pn.widgets.Button(
            label="Load arrangement checkpoint")
        save_workspace = pn.widgets.Button(label="Save investigation")
        load_workspace = pn.widgets.Button(label="Load investigation")
        expanded = pn.widgets.Toggle(label="More", value=False, width=75)
        show_on_plot = pn.widgets.Toggle(
            label="Show on plot", value=vm.diagnostic_overlays_visible,
            width=105, color="default")
        show_all_evidence = pn.widgets.Toggle(
            label="Advanced details", value=vm.diagnostic_advanced_visible,
            width=125,
            color="default")
        show_unchecked = pn.widgets.Toggle(
            label="Show unchecked areas", value=vm.diagnostic_unchecked_visible,
            width=155, color="default")
        header_status = pn.pane.Markdown(
            investigation_header_text(
                vm.investigation_snapshot,
                running=(vm.diagnostic_running or vm.verified_slice_running or
                         vm.verified_slice_page_running),
                stale=vm.diagnostic_stale),
            sizing_mode="stretch_width", min_width=180,
            css_classes=["aleathor-issues-header-status"])
        scope_status = pn.pane.Markdown(
            vm.investigation_scope_text(), sizing_mode="stretch_width",
            min_width=260, css_classes=["aleathor-issues-scope-status"])
        progress_status = pn.pane.Markdown(
            sizing_mode="stretch_width", visible=False,
            css_classes=["aleathor-issues-progress"])
        quality = pn.widgets.Select(
            label="Quality",
            options={
                "Quick check": "Fast",
                "Standard check (recommended)": "Balanced",
                "Thorough verification": "Thorough",
            }, value=vm.diagnostic_quality, width=230)

        def update_quality_model(event):
            if vm.diagnostic_quality != event.new:
                vm.diagnostic_quality = event.new

        def update_quality_widget(event):
            if quality.value != event.new:
                quality.value = event.new

        self._watch(quality, update_quality_model, "value")
        self._watch(vm, update_quality_widget, "diagnostic_quality")
        summary = pn.pane.Markdown(
            vm.diagnostic_summary_text, sizing_mode="stretch_width",
            css_classes=["aleathor-diagnostic-summary"])
        detail = pn.pane.Markdown(vm.diagnostic_detail_text, sizing_mode="stretch_width")
        followup_text = pn.pane.Markdown(
            vm.diagnostic_followup_text, sizing_mode="stretch_width")
        review_status = pn.widgets.Select(
            label="Review status", options=list(
                vm.param.diagnostic_review_status.objects),
            value=vm.diagnostic_review_status, width=210, disabled=True)
        evidence_text = pn.widgets.TextAreaInput(
            label="Retained diagnostic receipt",
            value=vm.diagnostic_selected_evidence_text,
            height=280, sizing_mode="stretch_width")
        cards_text = pn.widgets.TextAreaInput(
            label="Normalized MCNP-style input",
            value=vm.diagnostic_selected_cards_text,
            height=280, sizing_mode="stretch_width")
        copy_evidence = pn.widgets.Button(
            label="Copy local evidence")
        copy_cards = pn.widgets.Button(
            label="Copy involved cards")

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
        evidence_tabs = pn.Tabs(
            ("Evidence", pn.Column(
                evidence_text, copy_evidence,
                sizing_mode="stretch_width", margin=0)),
            ("Involved cards", pn.Column(
                cards_text, copy_cards,
                sizing_mode="stretch_width", margin=0)),
            dynamic=True, sizing_mode="stretch_width",
            css_classes=["aleathor-issues-evidence-tabs"])
        selected_actions = pn.Column(
            pn.pane.Markdown(
                "Coordinates are copied in their labelled world or active-universe "
                "frame. Card text is normalized from the loaded model; it is not a "
                "verbatim source-file excerpt."),
            evidence_tabs,
            visible=bool(vm.diagnostic_selected_evidence_text),
            sizing_mode="stretch_width",
            css_classes=["aleathor-issues-evidence"])
        profile_help = pn.pane.Markdown(sizing_mode="stretch_width")
        legacy_settings = pn.Column()
        legacy_limits = pn.Column()
        native_settings = pn.Column()
        domain_fields = pn.Column()
        results_header = pn.pane.Markdown("No diagnostic results.")
        results = pn.Column(
            sizing_mode="stretch_width",
            css_classes=["aleathor-issues-list"])
        result_buttons = {}
        page_state = {"index": 0, "rows": []}
        page_size = 15
        page_previous = pn.widgets.Button(label="Previous page", width=105)
        page_next = pn.widgets.Button(label="Next page", width=86)
        page_text = pn.pane.Markdown(min_width=110)
        auto_expand = {"armed": False, "done": False, "baseline": None}
        overlay_state = {"hidden_for_stale": False}

        def start_check(_event):
            auto_expand["armed"] = True
            auto_expand["done"] = False
            auto_expand["baseline"] = (
                id(vm.diagnostic_report), id(vm.transition_diagnostic_report),
                id(vm.investigation_snapshot))
            vm.start_geometry_investigation()

        run.on_click(start_check)
        deep.on_click(lambda _event: vm.start_deep_scan_selected_component())
        recheck.on_click(lambda _event: vm.rerun_selected_critical_finding())
        verify_area.on_click(
            lambda _event: vm.start_local_diagnostic_verification())
        show_context.on_click(lambda _event: vm.show_diagnostic_context())
        inspect_closer.on_click(lambda _event: vm.show_diagnostic_detail())
        show_overview.on_click(lambda _event: vm.show_diagnostic_overview())
        cancel.on_click(lambda _event: vm.cancel_bounded_diagnostics())
        clear.on_click(lambda _event: vm.clear_bounded_diagnostics())
        undo_remove.on_click(lambda _event: vm.undo_remove_diagnostic_check())

        check_selector_state = {"updating": False}

        def activate_check(event):
            if check_selector_state["updating"]:
                return
            vm.activate_diagnostic_check(event.new)

        def update_check_selector(_event=None):
            check_selector_state["updating"] = True
            try:
                check_selector.options = vm.diagnostic_check_choices()
                check_selector.value = vm.diagnostic_active_check_id
                check_selector.disabled = bool(vm.diagnostic_running or vm.is_rendering)
            finally:
                check_selector_state["updating"] = False

        self._watch(check_selector, activate_check, "value")
        self._watch(vm, update_check_selector,
                    ["diagnostic_check_revision", "diagnostic_active_check_id",
                     "diagnostic_running", "is_rendering"])
        update_check_selector()
        export_receipt.on_click(lambda _event: vm.export_diagnostic_receipt())
        export_investigation.on_click(lambda _event: vm.export_investigation())
        save_checkpoint.on_click(
            lambda _event: vm.export_arrangement_checkpoint())
        load_checkpoint.on_click(
            lambda _event: vm.load_arrangement_checkpoint())
        save_workspace.on_click(
            lambda _event: vm.export_diagnostic_workspace())
        load_workspace.on_click(
            lambda _event: vm.load_diagnostic_workspace())
        self._watch(vm, lambda event: setattr(summary, "object", event.new),
                    "diagnostic_summary_text")
        self._watch(vm, lambda event: setattr(detail, "object", event.new),
                    "diagnostic_detail_text")
        self._watch(vm, lambda event: setattr(followup_text, "object", event.new),
                    "diagnostic_followup_text")

        review_state = {"updating": False}

        def set_review(event):
            if not review_state["updating"]:
                vm.set_selected_diagnostic_review(event.new)

        def update_review(_event=None):
            review_state["updating"] = True
            try:
                review_status.value = vm.diagnostic_review_status
                review_status.disabled = bool(
                    vm.diagnostic_running or vm.diagnostic_stale or
                    (vm.diagnostic_selected_component_index < 0 and
                     vm.diagnostic_selected_critical_index < 0 and
                     not vm.diagnostic_selected_native_kind))
            finally:
                review_state["updating"] = False

        self._watch(review_status, set_review, "value")
        self._watch(vm, update_review,
                    ["diagnostic_review_status", "diagnostic_running",
                     "diagnostic_stale", "diagnostic_selected_component_index",
                     "diagnostic_selected_critical_index",
                     "diagnostic_selected_native_kind"])
        update_review()

        def update_header(_event=None):
            running = bool(
                vm.diagnostic_running or vm.verified_slice_running or
                vm.verified_slice_page_running)
            header_status.object = investigation_header_text(
                vm.investigation_snapshot,
                running=running,
                stale=vm.diagnostic_stale)
            native_status = vm.verified_slice_status
            progress_status.object = native_status
            progress_status.visible = bool(
                native_status != "No verified slice scan." and
                (running or vm.verified_slice_report is None or
                 not vm.verified_slice_report.get("finished", False)))
            if (not running and vm.verified_slice_report is not None and
                    vm.verified_slice_report.get("finished", False) and
                    not vm.verified_slice_report.get("scope_classified", False)):
                progress_status.object = (
                    "Some areas could not be fully checked. Select a Needs review "
                    "location to inspect it, or check a smaller area.")
                progress_status.visible = True
            tone = investigation_presentation_state(
                vm.investigation_snapshot, running=running,
                stale=vm.diagnostic_stale)
            header.css_classes = [
                "aleathor-issues-header",
                "aleathor-issues-state-{}".format(tone),
            ]
            summary.css_classes = [
                "aleathor-diagnostic-summary",
                "aleathor-issues-state-{}".format(tone),
            ]
            show_on_plot.disabled = bool(vm.diagnostic_stale)
            if vm.diagnostic_stale and show_on_plot.value:
                overlay_state["hidden_for_stale"] = True
                show_on_plot.value = False
            elif (not vm.diagnostic_stale and
                  overlay_state["hidden_for_stale"]):
                overlay_state["hidden_for_stale"] = False
                show_on_plot.value = True
            if (auto_expand["armed"] and not auto_expand["done"] and
                    not vm.diagnostic_stale and
                    (id(vm.diagnostic_report),
                     id(vm.transition_diagnostic_report),
                     id(vm.investigation_snapshot)) !=
                    auto_expand["baseline"]):
                catalog = diagnostic_result_catalog(
                    vm.diagnostic_report, vm.transition_diagnostic_report,
                    finding_filter=vm.diagnostic_finding_filter,
                    sort_by=vm.diagnostic_result_sort, maximum=1,
                    investigation_snapshot=vm.investigation_snapshot)
                if catalog["rows"]:
                    auto_expand["done"] = True
                    auto_expand["armed"] = False
                    row = catalog["rows"][0]
                    vm.select_diagnostic_result(
                        row["source"], row["index"], focus=False)
                elif not (vm.diagnostic_running or vm.verified_slice_running or
                          vm.verified_slice_page_running):
                    auto_expand["armed"] = False

        self._watch(vm, update_header,
                    ["investigation_snapshot", "diagnostic_running",
                     "verified_slice_running", "verified_slice_page_running",
                     "verified_slice_status", "diagnostic_stale"])

        def update_scope(_event=None):
            scope_status.object = vm.investigation_scope_text()

        self._watch(vm, update_scope,
                    ["diagnostic_active_check_id", "diagnostic_check_revision",
                     "render_result", "diagnostic_required_domain",
                     "diagnostic_domain_u_min", "diagnostic_domain_u_max",
                     "diagnostic_domain_v_min", "diagnostic_domain_v_max"])

        def update_expansion(event):
            body.visible = bool(event.new)
            workspace.visible = bool(event.new or page_state["rows"])
            expanded.label = (
                "Less" if event.new else "More")

        def update_overlay_visibility(event):
            vm.diagnostic_overlays_visible = bool(event.new)
            self.view.plot.set_diagnostics_visible(bool(event.new))

        def update_all_evidence_visibility(event):
            vm.diagnostic_advanced_visible = bool(event.new)
            self.view.plot.set_all_diagnostics_visible(bool(event.new))

        def update_unchecked_visibility(event):
            vm.diagnostic_unchecked_visible = bool(event.new)
            self.view.plot.set_unchecked_areas_visible(bool(event.new))

        self._watch(expanded, update_expansion, "value")
        self._watch(show_on_plot, update_overlay_visibility, "value")
        self._watch(show_all_evidence, update_all_evidence_visibility, "value")
        self._watch(show_unchecked, update_unchecked_visibility, "value")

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
            action = vm.investigation_primary_action()
            run.label = action["label"]
            run.disabled = action["disabled"]
            run.color = (
                "primary" if action["action"] in {
                    "verify", "resume", "resume_native"}
                else "warning")
            cancel.visible = bool(
                vm.diagnostic_running and action["action"] == "running")
            native = (vm.verified_slice_report is not None or
                      (vm.diagnostic_report is None and
                       vm.transition_diagnostic_report is None and
                       vm._diagnostic_required_domain(vm.committed_config) is not None))
            quality.visible = not native
            profile_help.visible = not native
            legacy_settings.visible = legacy_limits.visible = not native
            native_settings.visible = native

        self._watch(vm, update_primary_action,
                    ["diagnostic_running", "diagnostic_stale",
                     "diagnostic_execution_state",
                     "transition_diagnostic_report", "diagnostic_report",
                     "verified_slice_report", "verified_slice_running",
                     "verified_slice_page_running",
                     "diagnostic_required_domain",
                     "diagnostic_active_check_id"])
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
            save_workspace.disabled = bool(
                vm.diagnostic_running or not vm.diagnostic_checks)
            load_workspace.disabled = bool(
                vm.diagnostic_running or vm.is_rendering)

        self._watch(vm, update_checkpoint_actions,
                    ["diagnostic_running", "diagnostic_stale",
                     "diagnostic_report", "transition_diagnostic_report",
                     "diagnostic_check_revision", "is_rendering"])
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
        self._watch(vm, lambda event: setattr(
            verify_area, "disabled",
            vm.diagnostic_running or vm.verified_slice_running or
            vm.verified_slice_page_running or vm.diagnostic_stale or
            vm.diagnostic_focus_bounds is None or
            (vm.diagnostic_selected_component_index < 0 and
             vm.diagnostic_selected_critical_index < 0 and
             not vm.diagnostic_selected_native_kind)),
                    ["diagnostic_running", "verified_slice_running",
                     "verified_slice_page_running", "diagnostic_stale",
                     "diagnostic_focus_bounds",
                     "diagnostic_selected_component_index",
                     "diagnostic_selected_critical_index",
                     "diagnostic_selected_native_kind"])

        def update_framing_actions(_event=None):
            selected = bool(
                vm.diagnostic_selected_component_index >= 0 or
                vm.diagnostic_selected_critical_index >= 0 or
                vm.diagnostic_selected_native_kind)
            show_context.disabled = bool(
                vm.diagnostic_stale or not selected or
                vm.diagnostic_selected_bounds is None)
            inspect_closer.disabled = show_context.disabled
            show_overview.disabled = bool(
                vm.diagnostic_stale or not vm.diagnostic_active_check_id)

        self._watch(vm, update_framing_actions,
                    ["diagnostic_stale", "diagnostic_selected_bounds",
                     "diagnostic_selected_component_index",
                     "diagnostic_selected_critical_index",
                     "diagnostic_selected_native_kind",
                     "diagnostic_active_check_id"])
        update_framing_actions()

        def update_undo(_event=None):
            undo_remove.disabled = not vm.can_undo_remove_diagnostic_check()

        self._watch(vm, update_undo, "diagnostic_check_revision")
        update_undo()

        def update_result_selection(_event=None):
            selected = (("coverage", vm.diagnostic_selected_component_index)
                        if vm.diagnostic_selected_component_index >= 0 else
                        ("critical", vm.diagnostic_selected_critical_index)
                        if vm.diagnostic_selected_critical_index >= 0 else
                        ("native", vm.diagnostic_selected_native_kind))
            for key, (button, row) in result_buttons.items():
                button.color = (
                    "primary" if diagnostic_row_contains(row, selected)
                    else "default")
            rows = page_state["rows"]
            selected_index = next((index for index, row in enumerate(rows)
                                   if diagnostic_row_contains(row, selected)),
                                  None)
            location_position.object = (
                "Location **{} of {}**".format(selected_index + 1, len(rows))
                if selected_index is not None else "**{} locations**".format(len(rows)))
            previous.disabled = bool(
                vm.diagnostic_stale or selected_index in (None, 0))
            next_result.disabled = bool(
                vm.diagnostic_stale or not rows or
                (selected_index is not None and selected_index >= len(rows) - 1))
            navigation = vm.diagnostic_sample_navigation()
            sample_status.object = navigation["label"]
            sample_status.visible = navigation["count"] > 1
            sample_previous.visible = navigation["count"] > 1
            sample_next.visible = navigation["count"] > 1
            sample_previous.disabled = bool(
                vm.diagnostic_stale or navigation["position"] <= 0)
            sample_next.disabled = bool(
                vm.diagnostic_stale or navigation["count"] < 2 or
                navigation["position"] >= navigation["count"] - 1)

        def render_result_page():
            rows = page_state["rows"]
            pages = max(1, (len(rows) + page_size - 1) // page_size)
            page_state["index"] = min(page_state["index"], pages - 1)
            start = page_state["index"] * page_size
            shown = rows[start:start + page_size]
            result_buttons.clear()
            objects = []
            for row in shown:
                button = pn.widgets.Button(
                    label=row["label"], sizing_mode="stretch_width",
                    align="start", disabled=vm.diagnostic_stale)
                button.on_click(lambda _event, source=row["source"],
                                index=row["index"]:
                                vm.select_diagnostic_result(
                                    source, index, focus=True))
                result_buttons[(row["source"], row["index"])] = (button, row)
                objects.append(button)
            results.objects = objects or [
                pn.pane.Markdown(
                    "Run a check to find geometry errors." if vm.investigation_snapshot is None else
                    "No findings match the current filter." if vm.diagnostic_finding_filter != "All" else
                    "No findings in this check.")]
            page_previous.disabled = page_state["index"] == 0
            page_next.disabled = page_state["index"] >= pages - 1
            page_text.object = "Page **{} of {}**".format(
                page_state["index"] + 1, pages)
            page_previous.visible = page_next.visible = page_text.visible = pages > 1
            update_result_selection()

        def update_results(_event=None):
            catalog = diagnostic_result_catalog(
                vm.diagnostic_report, vm.transition_diagnostic_report,
                finding_filter=vm.diagnostic_finding_filter,
                sort_by=vm.diagnostic_result_sort,
                maximum=vm.diagnostic_max_results,
                investigation_snapshot=vm.investigation_snapshot)
            rows = catalog["rows"]
            compact_selection.visible = bool(rows)
            workspace.visible = bool(rows or expanded.value)
            page_state["rows"] = rows
            focus_first.disabled = bool(
                vm.diagnostic_stale or not rows)
            selected = (("coverage", vm.diagnostic_selected_component_index)
                        if vm.diagnostic_selected_component_index >= 0 else
                        ("critical", vm.diagnostic_selected_critical_index)
                        if vm.diagnostic_selected_critical_index >= 0 else
                        ("native", vm.diagnostic_selected_native_kind))
            selected_index = next((index for index, row in enumerate(rows)
                                   if diagnostic_row_contains(row, selected)),
                                  None)
            if selected_index is not None:
                page_state["index"] = selected_index // page_size
            if catalog["omitted"]:
                results_header.object = (
                    "Showing **{} of {}** finding groups; **{}** more are "
                    "hidden by the viewer limit.".format(
                        len(rows), catalog["total"], catalog["omitted"]))
            else:
                group_count = catalog["total"]
                results_header.object = (
                    "**{} location{}**".format(group_count, "" if group_count == 1 else "s"))
            render_result_page()

        def select_relative(change):
            rows = page_state["rows"]
            if not rows:
                return
            selected = (("coverage", vm.diagnostic_selected_component_index)
                        if vm.diagnostic_selected_component_index >= 0 else
                        ("critical", vm.diagnostic_selected_critical_index)
                        if vm.diagnostic_selected_critical_index >= 0 else
                        ("native", vm.diagnostic_selected_native_kind))
            current = next((index for index, row in enumerate(rows)
                            if diagnostic_row_contains(row, selected)), -1)
            target = min(max(current + change, 0), len(rows) - 1)
            row = rows[target]
            page_state["index"] = target // page_size
            render_result_page()
            vm.select_diagnostic_result(row["source"], row["index"], focus=True)

        def change_page(change):
            page_state["index"] = max(0, page_state["index"] + change)
            render_result_page()

        previous.on_click(lambda _event: select_relative(-1))
        next_result.on_click(lambda _event: select_relative(1))
        sample_previous.on_click(
            lambda _event: vm.select_relative_diagnostic_sample(-1))
        sample_next.on_click(
            lambda _event: vm.select_relative_diagnostic_sample(1))
        page_previous.on_click(lambda _event: change_page(-1))
        page_next.on_click(lambda _event: change_page(1))

        def focus_first_result(_event=None):
            catalog = diagnostic_result_catalog(
                vm.diagnostic_report, vm.transition_diagnostic_report,
                finding_filter=vm.diagnostic_finding_filter,
                sort_by=vm.diagnostic_result_sort, maximum=1,
                investigation_snapshot=vm.investigation_snapshot)
            if catalog["rows"]:
                row = catalog["rows"][0]
                vm.select_diagnostic_result(
                    row["source"], row["index"], focus=True)

        focus_first.on_click(focus_first_result)

        self._watch(vm, update_results,
                    ["diagnostic_report", "transition_diagnostic_report",
                     "investigation_snapshot",
                     "diagnostic_finding_filter", "diagnostic_result_sort",
                     "diagnostic_max_results", "diagnostic_running",
                     "diagnostic_stale"])
        self._watch(vm, update_result_selection,
                    ["diagnostic_selected_component_index",
                     "diagnostic_selected_critical_index",
                     "diagnostic_selected_native_kind"])

        def update_domain_fields(_event=None):
            if vm.diagnostic_required_domain == "Custom U/V domain is required":
                domain_fields.objects = [
                    _number_widget(vm, "diagnostic_domain_u_min", "Required U min"),
                    _number_widget(vm, "diagnostic_domain_u_max", "Required U max"),
                    _number_widget(vm, "diagnostic_domain_v_min", "Required V min"),
                    _number_widget(vm, "diagnostic_domain_v_max", "Required V max"),
                    pn.pane.Markdown("Domain bounds use stable plane-local coordinates, not the center-relative axis offsets."),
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
        legacy_limits.objects = [pn.Column(
            _select_widget(vm, "diagnostic_deep_mode", "Deep-scan method", self._watch),
            _number_widget(vm, "diagnostic_max_pixels", "Maximum fast-grid pixels"),
            _number_widget(vm, "diagnostic_max_tiles", "Maximum refinement tiles"),
            _number_widget(vm, "diagnostic_max_components", "Maximum retained components"),
            _number_widget(vm, "diagnostic_transition_rays", "Maximum rays per direction"),
            _number_widget(vm, "diagnostic_max_critical_tiles", "Verification batch size cap"),
            _number_widget(vm, "diagnostic_verification_batches", "Batch-count cap (0 = unlimited)"),
            _number_widget(vm, "diagnostic_critical_tile_span", "Maximum critical tile span"),
            _number_widget(vm, "diagnostic_arrangement_tile_span", "Full-view arrangement page span"),
            _number_widget(
                vm, "diagnostic_relative_distance_tolerance",
                "Close-crossing report threshold"),
            _number_widget(
                vm, "diagnostic_arrangement_batches",
                "Saved run limit (0 = continuous)"),
            _number_widget(vm, "diagnostic_arrangement_subdivision_depth", "Full-view subdivision depth"),
            _number_widget(vm, "diagnostic_max_curves_per_tile", "Curves per critical tile"),
            _number_widget(
                vm, "diagnostic_max_exhaustive_occurrence_hits",
                "Exhaustive occurrence-hit cap"),
            _number_widget(vm, "diagnostic_critical_scratch_bytes", "Critical scratch bytes"),
            _number_widget(vm, "diagnostic_max_workers", "Parallel worker cap"),
            _number_widget(vm, "diagnostic_parallel_scratch_bytes", "Aggregate parallel scratch bytes"),
            _number_widget(vm, "diagnostic_checkpoint_autosave_seconds", "Checkpoint autosave interval (s)"),
            _number_widget(vm, "diagnostic_deep_max_pixels", "Deep-scan max pixels"),
            _number_widget(vm, "diagnostic_deep_max_scratch_bytes", "Deep-scan scratch bytes"),
            _number_widget(vm, "diagnostic_deep_max_workers", "Deep-scan worker cap"),
            _number_widget(vm, "diagnostic_deep_max_tiles", "Deep-scan maximum tiles"),
            _number_widget(vm, "diagnostic_max_results", "Maximum result-list rows"),
            _number_widget(
                vm, "diagnostic_retained_grid_bytes",
                "Retained diagnostic-grid bytes"),
            pn.pane.Markdown("#### Specialized follow-ups"),
            pn.pane.Markdown(
                "Backend-specific actions retained for advanced diagnosis. "
                "The normal selected-finding action is Recheck neighborhood."),
            pn.FlexBox(deep, recheck, flex_wrap="wrap", gap="6px"),
        )]
        native_settings.objects = [pn.Column(
            _number_widget(vm, "diagnostic_arrangement_tile_span", "Area per check step"),
            _number_widget(vm, "diagnostic_relative_distance_tolerance", "Close-crossing threshold"),
            _number_widget(vm, "diagnostic_max_results", "Maximum listed locations"),
            pn.FlexBox(verified_run, verified_clear, verified_export,
                       flex_wrap="wrap", gap="6px"),
            verified_status,
        )]
        advanced_content = pn.Column(native_settings, legacy_limits)
        how_it_works_content = pn.pane.Markdown(
                "**Check area** chooses the supported analysis route internally. "
                "The verdict is derived from retained evidence and category-specific "
                "coverage; finishing a work queue alone never proves the area clear. "
                "Gap claims require the explicit cell-coverage area above, and a "
                "void-material cell counts as coverage. A point proves a problem at "
                "that location, while a boundary piece proves only its retained "
                "extent. Related locations do not imply one connected defect. "
                "Amber areas still need review. Advanced evidence and numerical "
                "limits are available here without changing those meanings.")
        checkpoint_content = pn.Column(
            pn.pane.Markdown(
                "Export the selected check as a readable Markdown report, "
                "machine-readable JSON evidence, and—when the geometry revision "
                "is current—an annotated PNG of its captured area."),
            _string_widget(vm, "investigation_export_filename",
                           "Investigation export base", self._watch),
            export_investigation,
            pn.pane.Markdown(
                "Save or load once to arm atomic autosave. Progress is then "
                "saved at action completion and periodically during long runs."),
            _string_widget(vm, "diagnostic_checkpoint_filename",
                           "Checkpoint JSON", self._watch),
            pn.Row(load_checkpoint, save_checkpoint),
            _string_widget(vm, "diagnostic_export_filename",
                           "Legacy receipt JSON", self._watch),
            export_receipt,
            pn.pane.Markdown("#### Investigation workspace"),
            pn.pane.Markdown(
                "Saves compact retained checks, links, review annotations, and "
                "follow-up history. Large diagnostic raster arrays are omitted."),
            _string_widget(vm, "diagnostic_workspace_filename",
                           "Investigation JSON", self._watch),
            pn.Row(load_workspace, save_workspace),
        )
        finding_key = pn.pane.HTML(
            '<div class="aleathor-issues-key" aria-label="Finding symbols">'
            '<span class="aleathor-key-overlap">◆ <b>Overlap</b></span>'
            '<span class="aleathor-key-gap">× <b>Gap</b></span>'
            '<span class="aleathor-key-review">? <b>Needs review</b></span>'
            '</div>', sizing_mode="stretch_width")
        finding_options = pn.Accordion(
            ("Filter and sort", pn.Column(
                _select_widget(vm, "diagnostic_finding_filter",
                               "Show findings", self._watch),
                _select_widget(vm, "diagnostic_result_sort",
                               "Sort by", self._watch),
                margin=0)),
            active=[], toggle=True, sizing_mode="stretch_width")
        finding_controls = pn.Column(
            check_selector,
            pn.pane.Markdown("#### Findings"), finding_key,
            results_header, results,
            focus_first,
            pn.Row(page_previous, page_next, page_text), finding_options,
            css_classes=["aleathor-issues-findings"],
            sizing_mode="stretch_width", min_width=280)
        finding_details = pn.Accordion(
            ("Details", pn.Column(
                review_status, selected_actions,
                sizing_mode="stretch_width", margin=0)),
            active=[], toggle=True, sizing_mode="stretch_width",
            css_classes=["aleathor-issues-selected-evidence"])
        selected_detail = pn.Column(
            pn.FlexBox(inspect_closer, show_overview,
                       flex_wrap="wrap", gap="6px"),
            pn.FlexBox(sample_status, sample_previous, sample_next,
                       flex_wrap="wrap", gap="6px", align_items="center"),
            verify_area,
            followup_text,
            css_classes=["aleathor-issues-detail"],
            sizing_mode="stretch_width", min_width=320)
        analyst_workspace = pn.FlexBox(
            finding_controls, selected_detail, flex_wrap="wrap", gap="16px",
            css_classes=["aleathor-issues-columns"],
            sizing_mode="stretch_width")
        coverage_scope = _select_widget(
            vm, "diagnostic_required_domain", "Check for", self._watch,
            options={
                "Overlaps only":
                    "No required domain (gaps inconclusive)",
                "Overlaps and uncovered space in this view":
                    "Displayed viewport is required",
                "Overlaps and uncovered space in a custom area":
                    "Custom U/V domain is required",
            })
        coverage_help = pn.pane.Markdown(
            "Uncovered space is reported only inside an area where every point "
            "must belong to a cell. Void-material cells count as covered.")
        scope_controls = pn.Column(
            pn.pane.Markdown("#### Check scope"), coverage_scope,
            coverage_help, domain_fields,
            css_classes=["aleathor-issues-scope"],
            sizing_mode="stretch_width")
        check_settings_content = pn.Column(
            pn.pane.Markdown(
                "Settings below apply to the next check. Continuing a retained "
                "check uses the scope and safety policy captured when it began."),
            quality, profile_help, legacy_settings,
            pn.Row(clear, undo_remove))
        legacy_settings.objects = [pn.Column(
            _select_widget(
                vm, "diagnostic_occurrence_discovery",
                "Occurrence discovery", self._watch),
            pn.pane.Markdown(
                "Exhaustive discovery can find small placed regions missed by "
                "the samples. It can take longer and uses explicit memory and "
                "work limits. This setting applies to the next check."))]
        supporting_controls = pn.Accordion(
            ("Check settings", check_settings_content),
            ("Plot evidence", pn.FlexBox(
                show_on_plot, show_unchecked, show_all_evidence,
                flex_wrap="wrap", gap="6px")),
            ("Checkpoint and reproducibility", checkpoint_content),
            ("Advanced diagnostic safety caps", advanced_content),
            ("How geometry checking works", how_it_works_content),
            active=[], toggle=True, sizing_mode="stretch_width",
            css_classes=["aleathor-issues-support"])
        result_summary = pn.Column(
            pn.pane.Markdown("#### Result"), summary,
            css_classes=["aleathor-issues-result"],
            sizing_mode="stretch_width")
        body = pn.Column(
            scope_controls, result_summary, analyst_workspace,
            supporting_controls,
            visible=False, sizing_mode="stretch_width",
            css_classes=["aleathor-issues-body"])
        show_context.label = "Locate"
        compact_selection = pn.Column(
            detail,
            pn.FlexBox(previous, next_result, location_position, show_context,
                       flex_wrap="wrap", gap="6px", align_items="center"),
            finding_details,
            visible=False, sizing_mode="stretch_width",
            css_classes=["aleathor-issues-current"])
        header_primary = pn.FlexBox(
            pn.pane.Markdown("**Geometry check**"), header_status, run, cancel, expanded,
            flex_wrap="wrap", gap="6px", align_items="center",
            css_classes=["aleathor-issues-header-primary"],
            sizing_mode="stretch_width")
        header = pn.Column(
            header_primary, progress_status, scope_status,
            css_classes=["aleathor-issues-header"],
            sizing_mode="stretch_width")
        self.view.issues_header = header
        workspace = pn.Column(
            compact_selection, body, css_classes=["aleathor-issues-workspace"],
            sizing_mode="stretch_width", min_width=0)
        update_results()
        update_header()
        return workspace

    def _view_controls(self):
        pn, vm = self.pn, self.vm
        saved_views = pn.pane.Markdown(vm.saved_views_text, sizing_mode="stretch_width", min_width=0)
        self._watch(vm, lambda event: setattr(saved_views, "object", event.new), "saved_views_text")
        save_view = pn.widgets.Button(label="Save named view")
        restore_view = pn.widgets.Button(label="Restore view")
        delete_view = pn.widgets.Button(label="Delete view")
        save_config = pn.widgets.Button(label="Save JSON configuration")
        load_config = pn.widgets.Button(label="Load JSON configuration")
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
        pick_center = pn.widgets.Button(label="Pick from plot", width=140)
        pick_center.on_click(lambda _event: vm.pick_view_center())

        def update_pick_center(_event=None):
            pick_center.label = (
                "Click the plot…" if vm.picking_view_center else "Center view here")
            pick_center.color = "primary" if vm.picking_view_center else "default"

        self._watch(vm, update_pick_center, "picking_view_center")
        update_pick_center()
        center_u = pn.widgets.FloatInput(label="X", width=110)
        center_v = pn.widgets.FloatInput(label="Y", width=110)
        center_help = pn.pane.Markdown()
        syncing_center = False

        def update_center(_event=None):
            nonlocal syncing_center
            if syncing_center:
                return
            syncing_center = True
            try:
                plane = vm.draft_plane()
                u, v, _distance = plane.from_world(vm.viewport.center)
                names = {"x": ("Y", "Z"), "y": ("X", "Z"), "z": ("X", "Y")}
                center_u.label, center_v.label = names.get(plane.axis, ("U", "V"))
                center_u.value, center_v.value = u, v
                center_u.disabled = center_v.disabled = False
                center_help.object = ("World coordinates." if plane.axis is not None else
                                      "U/V measured from the plane origin, not the plot center.")
            except (TypeError, ValueError):
                center_u.disabled = center_v.disabled = True
                center_help.object = "Define a valid plane to edit the view center."
            finally:
                syncing_center = False

        def edit_center(_event):
            nonlocal syncing_center
            if syncing_center:
                return
            try:
                point = vm.draft_plane().to_world(center_u.value, center_v.value)
            except (TypeError, ValueError):
                return
            syncing_center = True
            try:
                vm.center_x, vm.center_y, vm.center_z = point
            finally:
                syncing_center = False

        self._watch(center_u, edit_center, "value")
        self._watch(center_v, edit_center, "value")
        self._watch(vm, update_center, [
            "center_x", "center_y", "center_z", "plane_mode", "axis",
            "origin_x", "origin_y", "origin_z", "rotation_axis", "rotation_angle",
            "normal_x", "normal_y", "normal_z", "up_x", "up_y", "up_z",
            "mcnp_u_x", "mcnp_u_y", "mcnp_u_z", "mcnp_v_x", "mcnp_v_y", "mcnp_v_z",
            "point1_x", "point1_y", "point1_z", "point2_x", "point2_y", "point2_z",
            "point3_x", "point3_y", "point3_z"])
        update_center()
        viewport = pn.Column(
            pn.Column(pn.pane.Markdown("View center"), pn.Row(center_u, center_v), center_help),
            pick_center,
            pn.Row(_number_widget(vm, "extent_u", "U width", 110),
                   _number_widget(vm, "extent_v", "V height", 110)))
        zoom_in = pn.widgets.Button(label="Zoom in", width=105)
        zoom_out = pn.widgets.Button(label="Zoom out", width=105)
        zoom_in.on_click(lambda _event: vm.zoom(0.5))
        zoom_out.on_click(lambda _event: vm.zoom(2.0))
        viewport.append(pn.Row(zoom_in, zoom_out))
        return viewport

    def _label_controls(self):
        pn, vm = self.pn, self.vm
        self.label_by_widget = _select_widget(
            vm, "label_by", "Cell / material labels", self._watch,
            options={"None": "none", "Cell labels": "cell",
                     "Material labels": "material"})
        surface_labels = _bool_widget(
            vm, "show_surface_labels", "Surface labels")
        method = _select_widget(
            vm, "surface_label_method", "Placement method", self._watch)
        method_help = pn.pane.Markdown(sizing_mode="stretch_width")
        method_descriptions = {
            "Fast (bounded sparse)": (
                "**Recommended.** Samples a capped set of visible boundaries, "
                "so enabling surface labels stays responsive on large models."),
            "Analytical curves": (
                "Intersects every visible analytical surface curve. This can be "
                "slower on models with many surfaces."),
            "Traced boundaries": (
                "Attributes every rendered transition and may label more "
                "disconnected arcs, at the cost of an extra sampling pass."),
        }

        def update_method_help(_event=None):
            method_help.object = method_descriptions[vm.surface_label_method]

        self._watch(vm, update_method_help, "surface_label_method")
        update_method_help()
        advanced = pn.Accordion(
            ("Advanced surface placement", pn.Column(method, method_help)),
            active=[], toggle=True, sizing_mode="stretch_width")
        return pn.Column(
            self.label_by_widget,
            _number_widget(vm, "label_min_pixels", "Minimum region size (px)"),
            surface_labels,
            pn.pane.Markdown(
                "Surface labels use fast bounded placement by default and update "
                "without rendering the slice again."),
            advanced,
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
        save_group = pn.widgets.Button(label="Save group")
        delete_group = pn.widgets.Button(label="Delete group")
        clear_selection = pn.widgets.Button(label="Clear")
        save_group.on_click(lambda _event: vm.save_selection_group())
        delete_group.on_click(lambda _event: vm.delete_selection_group())
        clear_selection.on_click(lambda _event: self._clear_selection())
        export_csv = pn.widgets.Button(label="Export CSV")
        export_csv.on_click(lambda _event: vm.export_selection_csv())
        inspect.extend([pn.Row(save_group, delete_group), pn.Row(clear_selection, export_csv)])
        return inspect

    def _export_controls(self):
        pn, vm = self.pn, self.vm
        export = pn.widgets.Button(label="Save high-quality PNG", color="primary")
        export.on_click(lambda _event: vm.export_png())
        return pn.Column(
            pn.pane.Markdown("Apply changes before exporting a new draft view."),
            _string_widget(vm, "export_filename", "PNG file", self._watch),
            _bool_widget(vm, "export_metadata", "Write JSON metadata"),
            _bool_widget(
                vm, "export_diagnostic_overlays",
                "Include visible diagnostic layers"),
            export,
        )


def _select_widget(vm, name, title, watch, options=None):
    parameter = vm.param[name]
    widget = pn.widgets.Select(
        label=title, options=options or parameter.objects,
        value=getattr(vm, name), width=230)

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
    widget = pn.widgets.TextInput(label=title, value=getattr(vm, name), width=230)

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
        ("Display", controls._display_controls()),
        ("Labels", controls._label_controls()),
        ("Filters", controls._filter_controls()),
        ("Inspect & Collection", controls._inspection_controls()),
        ("Views", controls._view_controls()),
        ("Export", controls._export_controls()),
    )
    accordion = pn.Accordion(
        *sections, active=[0], toggle=True, width=275, css_classes=["aleathor-panel-controls"])
    apply_changes = pn.widgets.Button(label="Apply changes", color="primary", width=230)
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
