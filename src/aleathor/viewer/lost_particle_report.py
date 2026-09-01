# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Standalone notebook presentation for analyzed MCNP lost particles."""

from __future__ import annotations

from collections.abc import Mapping

import panel as pn

from ..lost_particles import MCNP_LOST_PARTICLE_ANALYSIS_SCHEMA
from .panel.presentation import (LOST_PARTICLE_FILTERS,
                                 lost_particle_group_catalog,
                                 lost_particle_group_detail,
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
        finding = str(catalog["finding"][row]).replace("_", " ").capitalize()
        label = "{} · Case #{} · {} · {}× · U{} · {} · S{}".format(
            catalog["priority"][row], group_index, finding,
            catalog["count"][row], catalog["universe"][row],
            catalog["transition"][row], catalog["surface"][row])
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


class LostParticleReportView(pn.viewable.Viewer):
    """Independent grouped-report browser with no geometry-viewer coupling."""

    def __init__(self, report, context=None, **params):
        _validate_report(report)
        super().__init__(**params)
        self.report = report
        self.context = context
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
            sizing_mode="stretch_width", height=430,
            styles={"overflow-y": "auto", "overflow-wrap": "anywhere"})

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
            "**How to use this report:** start with **P1** cases, which reproduce "
            "a geometry defect. **P2** cases need model-revision or precision "
            "checks. **P3** means the printed transition is coherent in the loaded "
            "model, but the MCNP loss remains unexplained and was not reproduced. "
            "Repeated histories are grouped; use the occurrence selector to compare "
            "their individual witnesses.",
            sizing_mode="stretch_width")
        self._root = pn.Card(
            self.summary, guide, controls, self.catalog_status, self.finding,
            self.occurrence, self.detail,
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

    def _select_occurrence(self, event) -> None:
        if self._publishing:
            return
        record_index = None if event.new is None else int(event.new)
        self.detail.object = lost_particle_group_detail(
            self.report, self.selected_group_index,
            record_index=record_index)

    def close(self) -> None:
        """Detach component-owned parameter watchers."""
        if self._closed:
            return
        self._closed = True
        for owner, watcher in self._watchers:
            owner.param.unwatch(watcher)
        self._watchers.clear()
        if self.context is not None:
            self.context.close()


def lost_particle_report_view(report):
    """Return an independent Panel component for an analyzed MCNP report."""
    # Panel checks extension state before invoking ``Viewer.__panel__`` during
    # notebook display, so initialize it before returning the component.
    _validate_report(report)
    from .panel.context import FrontendContext

    context = FrontendContext()
    extension_options = {}
    if context.panel_notebook_comms is not None:
        extension_options["comms"] = context.panel_notebook_comms
    pn.extension(**extension_options)
    return LostParticleReportView(report, context=context)
