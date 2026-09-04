# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Standalone notebook presentation for analyzed MCNP lost particles."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

import panel as pn

from ..lost_particles import MCNP_LOST_PARTICLE_ANALYSIS_SCHEMA
from .panel.presentation import (LOST_PARTICLE_FILTERS,
                                 lost_particle_group_catalog,
                                 lost_particle_group_detail,
                                 lost_particle_group_technical_detail,
                                 lost_particle_selected_record,
                                 lost_particle_summary_text)


def _validate_report(report) -> None:
    if not isinstance(report, Mapping):
        raise TypeError("report must be an analyzed lost-particle report mapping")
    if report.get("schema") != MCNP_LOST_PARTICLE_ANALYSIS_SCHEMA:
        raise ValueError("report is not an analyzed MCNP lost-particle report")


def _catalog_options(catalog) -> dict[str, int]:
    """Build unique, readable labels for Panel's basic Select widget."""
    options = {}
    count = len(catalog.get("group_index", ()))
    for row in range(count):
        group_index = int(catalog["group_index"][row])
        title = catalog.get("title", catalog["finding"])[row]
        label = "{} · {} · {} histories · {} · S{} · U{}".format(
            catalog["priority"][row], title,
            catalog["count"][row], catalog["transition"][row],
            catalog["surface"][row], catalog["universe"][row])
        if label in options:
            label += " · case {}".format(group_index)
        options[label] = group_index
    return options


def _occurrence_options(report, record_indices) -> dict[str, int]:
    records = {int(record.get("record_index", -1)): record
               for record in report.get("records", ())}
    options = {}
    for record_index in record_indices:
        record = records.get(int(record_index), {})
        occurrence = record.get("occurrence_reconstruction") or {}
        placement = str(occurrence.get("status", "local_only")).replace("_", " ")
        label = "History {} · record {} · {}".format(
            record.get("history_number", "?"), record_index, placement)
        options[label] = int(record_index)
    return options


def _world_witness(group, record):
    """Return a trustworthy world point/direction, or ``(None, None)``."""
    if record is None:
        return None, None
    occurrence = record.get("occurrence_reconstruction") or {}
    event = record.get("event_log") or {}
    status = str(occurrence.get("status", ""))
    if status.startswith("resolved_") and event.get("world_point") is not None:
        point = event["world_point"]
        direction = event.get("world_direction")
    elif int(group.get("universe_id", -1)) == 0 and record.get("point") is not None:
        point = record["point"]
        direction = record.get("direction")
    else:
        return None, None
    point = tuple(float(value) for value in point)
    if len(point) != 3 or not all(isfinite(value) for value in point):
        return None, None
    if direction is not None:
        direction = tuple(float(value) for value in direction)
        if len(direction) != 3 or not all(isfinite(value) for value in direction):
            direction = None
    return point, direction


def _location_axis(direction) -> str:
    """Choose a coordinate plane that keeps most particle motion in view."""
    if direction is None or not any(abs(value) > 1e-15 for value in direction):
        return "z"
    return min(zip(("x", "y", "z"), direction), key=lambda item: abs(item[1]))[0]


def _location_overlay(report, group, plane, selected_record_index, extent):
    records = {
        int(record.get("record_index", -1)): record
        for record in report.get("records", ())
    }
    data = {
        "x": [], "y": [], "marker": [], "size": [], "color": [],
        "alpha": [], "label": [],
    }
    in_plane_tolerance = max(1e-8, 0.005 * max(extent))
    for record_index in group.get("record_indices", ()):
        record = records.get(int(record_index))
        point, _direction = _world_witness(group, record)
        if point is None:
            continue
        u, v, distance = plane.from_world(point)
        selected = int(record_index) == int(selected_record_index)
        in_plane = abs(distance) <= in_plane_tolerance
        data["x"].append(u)
        data["y"].append(v)
        data["marker"].append("star" if selected else "circle")
        data["size"].append(22 if selected else 11)
        data["color"].append("#e53935" if selected else "#ffb300")
        data["alpha"].append(1.0 if selected or in_plane else 0.28)
        suffix = "" if in_plane else " · projected; {:.4g} from slice".format(
            abs(distance))
        data["label"].append("History {}{}".format(
            record.get("history_number", "?"), suffix))
    return data


class LostParticleReportView(pn.viewable.Viewer):
    """Grouped report browser with optional synchronized geometry context."""

    def __init__(self, report, context=None, *, model=None,
                 location_extent=100.0, location_pixel_size=(500, 500),
                 **params):
        _validate_report(report)
        super().__init__(**params)
        self.report = report
        self.context = context
        self.model = model
        extent = ((float(location_extent), float(location_extent))
                  if isinstance(location_extent, (int, float)) else
                  tuple(float(value) for value in location_extent))
        if (len(extent) != 2 or not all(isfinite(value) and value > 0.0
                                        for value in extent)):
            raise ValueError("location_extent must contain two positive values")
        pixel_size = tuple(int(value) for value in location_pixel_size)
        if len(pixel_size) != 2 or min(pixel_size) < 1:
            raise ValueError(
                "location_pixel_size must contain two positive integers")
        self.location_extent = extent
        self.location_pixel_size = pixel_size
        self.location_component = None
        self.location_viewer = None
        self.selected_group_index = -1
        self._group_indices = []
        self._publishing = False
        self._watchers = []
        self._closed = False

        self.summary = pn.pane.Markdown(
            lost_particle_summary_text(report), sizing_mode="stretch_width")
        self.finding_filter = pn.widgets.Select(
            label="Triage", options=list(LOST_PARTICLE_FILTERS),
            value="All cases", width=230)
        self.search = pn.widgets.TextInput(
            label="Find cell, surface, universe, or diagnosis",
            placeholder="Filter cases…", width=340)
        initial = lost_particle_group_catalog(report)
        self.finding = pn.widgets.Select(
            label="Ranked case", options={}, sizing_mode="stretch_width")
        self.occurrence = pn.widgets.Select(
            label="Occurrence in selected case", options={},
            sizing_mode="stretch_width")
        self.catalog_status = pn.pane.Markdown(
            "", sizing_mode="stretch_width")
        self.detail = pn.pane.Markdown(
            "Select a ranked case to inspect its evidence.",
            sizing_mode="stretch_width",
            styles={"overflow-wrap": "anywhere"})
        self.technical_detail = pn.pane.Markdown(
            "", sizing_mode="stretch_width", height=430,
            styles={"overflow-y": "auto", "overflow-wrap": "anywhere"})
        self.technical = pn.Accordion(
            ("Technical evidence", self.technical_detail), active=[],
            toggle=True, sizing_mode="stretch_width")
        self.location = pn.Column(sizing_mode="stretch_width")

        self._watchers = [
            (self.finding_filter,
             self.finding_filter.param.watch(self._refresh, "value")),
            (self.search, self.search.param.watch(self._refresh, "value")),
            (self.finding, self.finding.param.watch(self._select, "value")),
            (self.occurrence,
             self.occurrence.param.watch(self._select_occurrence, "value")),
        ]
        controls = pn.FlexBox(
            self.finding_filter, self.search, flex_wrap="wrap",
            gap="8px", align_items="end", sizing_mode="stretch_width")
        guide = pn.pane.Markdown(
            "Start with **high-priority** cases. Each case explains what happened "
            "and what to inspect next. Open **Technical evidence** only when you "
            "need coordinates, hierarchy placement, surface signs, or individual "
            "particle histories.",
            sizing_mode="stretch_width")
        report_objects = [
            self.summary, guide, controls, self.catalog_status, self.finding,
            self.occurrence, self.detail]
        if self.model is not None:
            report_objects.append(self.location)
        report_objects.append(self.technical)
        self._root = pn.Card(
            *report_objects,
            title="MCNP lost-particle report", collapsed=False,
            sizing_mode="stretch_width")
        self._publish_catalog(initial)

    def __panel__(self):
        return self._root

    def _publish_catalog(self, catalog) -> None:
        previous = self.selected_group_index
        self._group_indices = [int(value)
                               for value in catalog.get("group_index", ())]
        if previous in self._group_indices:
            row = self._group_indices.index(previous)
        else:
            row = 0 if self._group_indices else -1
        selected = self._group_indices[row] if row >= 0 else None
        self._publishing = True
        try:
            self.finding.options = _catalog_options(catalog)
            self.finding.value = selected
        finally:
            self._publishing = False
        self.catalog_status.object = "**{} case(s) shown.** Ranked by actionability, then occurrence count.".format(
            len(self._group_indices))
        self._select_group(selected if selected is not None else -1)

    def _refresh(self, _event=None) -> None:
        catalog = lost_particle_group_catalog(
            self.report, finding_filter=self.finding_filter.value,
            search=self.search.value)
        self._publish_catalog(catalog)

    def _select(self, event) -> None:
        if not self._publishing:
            self._select_group(-1 if event.new is None else int(event.new))

    def _select_group(self, group_index: int) -> None:
        self.selected_group_index = int(group_index)
        group = next((item for item in self.report.get("groups", ())
                      if int(item.get("group_index", -1)) == int(group_index)), None)
        record_indices = list((group or {}).get("record_indices", ()))
        preferred = lost_particle_selected_record(self.report, group_index)
        preferred_index = (None if preferred is None else
                           int(preferred.get("record_index", -1)))
        if preferred_index not in {int(value) for value in record_indices}:
            preferred_index = int(record_indices[0]) if record_indices else None
        self._publishing = True
        try:
            self.occurrence.options = _occurrence_options(
                self.report, record_indices)
            self.occurrence.value = preferred_index
        finally:
            self._publishing = False
        self.detail.object = lost_particle_group_detail(
            self.report, self.selected_group_index,
            record_index=preferred_index)
        self.technical_detail.object = lost_particle_group_technical_detail(
            self.report, self.selected_group_index,
            record_index=preferred_index)
        self._update_location(group, preferred)

    def _select_occurrence(self, event) -> None:
        if self._publishing:
            return
        record_index = None if event.new is None else int(event.new)
        self.detail.object = lost_particle_group_detail(
            self.report, self.selected_group_index,
            record_index=record_index)
        self.technical_detail.object = lost_particle_group_technical_detail(
            self.report, self.selected_group_index,
            record_index=record_index)
        group = next((item for item in self.report.get("groups", ())
                      if int(item.get("group_index", -1)) ==
                      self.selected_group_index), None)
        record = next((item for item in self.report.get("records", ())
                       if int(item.get("record_index", -1)) ==
                       int(record_index)), None) if record_index is not None else None
        self._update_location(group, record)

    def _update_location(self, group, record) -> None:
        if self.model is None:
            return
        point, direction = _world_witness(group or {}, record)
        if point is None:
            if self.location_component is not None:
                self.location_component.close()
                self.location_component = None
                self.location_viewer = None
            self.location.objects = [pn.pane.Markdown(
                "#### Location\nA world-space position is unavailable for this "
                "occurrence. Its coordinates are local to an unresolved universe "
                "placement.")]
            return

        from .panel.component import PanelSliceViewer
        from .plane import SlicePlane
        from .viewer import SliceViewer

        axis = _location_axis(direction)
        axis_index = {"x": 0, "y": 1, "z": 2}[axis]
        plane = SlicePlane.from_axis(axis, point[axis_index])
        selected_index = int(record.get("record_index", -1))
        overlay = _location_overlay(
            self.report, group, plane, selected_index, self.location_extent)
        heading = pn.pane.Markdown(
            "#### Location\nThe red star is the selected loss. Amber points are "
            "other occurrences in this case; faded points are projected from "
            "outside the current {}-slice.".format(axis.upper()))

        if self.location_component is None:
            self.location_viewer = SliceViewer(
                self.model, axis=axis, center=point,
                extent=self.location_extent,
                pixel_size=self.location_pixel_size,
                color_by="material", line_by="cell")
            self.location_component = PanelSliceViewer.from_viewer(
                self.location_viewer, compact=True)
        else:
            session = self.location_component.session
            session.plane_mode = "Coordinate plane"
            session.axis = axis
            session.center_x, session.center_y, session.center_z = point
            session.extent_u, session.extent_v = self.location_extent
            session.apply(plane=True, record_history=False)
        self.location_component.set_external_points(overlay)
        self.location.objects = [heading, self.location_component]

    def close(self) -> None:
        """Detach component-owned parameter watchers."""
        if self._closed:
            return
        self._closed = True
        for owner, watcher in self._watchers:
            owner.param.unwatch(watcher)
        self._watchers.clear()
        if self.location_component is not None:
            self.location_component.close()
            self.location_component = None
            self.location_viewer = None
        if self.context is not None:
            self.context.close()


def lost_particle_report_view(report, *, model=None, location_extent=100.0,
                              location_pixel_size=(500, 500)):
    """Return a report component, optionally with synchronized 2D geometry."""
    # Panel checks extension state before invoking ``Viewer.__panel__`` during
    # notebook display, so initialize it before returning the component.
    _validate_report(report)
    from .panel.context import FrontendContext

    context = FrontendContext()
    extension_options = {}
    if context.panel_notebook_comms is not None:
        extension_options["comms"] = context.panel_notebook_comms
    pn.extension(**extension_options)
    return LostParticleReportView(
        report, context=context, model=model,
        location_extent=location_extent,
        location_pixel_size=location_pixel_size)
