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
        label = "#{} · {} · {} · {}× · U{} · cells {}".format(
            group_index, catalog["severity"][row], finding,
            catalog["count"][row], catalog["universe"][row],
            catalog["transition"][row])
        options[label] = group_index
    return options


class LostParticleReportView(pn.viewable.Viewer):
    """Independent grouped-report browser with no geometry-viewer coupling."""

    def __init__(self, report, **params):
        _validate_report(report)
        super().__init__(**params)
        self.report = report
        self.selected_group_index = -1
        self._group_indices = []
        self._publishing = False
        self._watchers = []
        self._closed = False

        self.summary = pn.pane.Markdown(
            lost_particle_summary_text(report), sizing_mode="stretch_width")
        self.finding_filter = pn.widgets.Select(
            label="Show", options=list(LOST_PARTICLE_FILTERS),
            value="All findings", width=180)
        self.search = pn.widgets.TextInput(
            label="Cell, surface, universe or type",
            placeholder="Filter findings…", width=300)
        initial = lost_particle_group_catalog(report)
        self.finding = pn.widgets.Select(
            label="Grouped finding", options={}, sizing_mode="stretch_width")
        self.detail = pn.pane.Markdown(
            "Select a grouped finding to inspect its evidence.",
            sizing_mode="stretch_width", height=230,
            styles={"overflow-y": "auto", "overflow-wrap": "anywhere"})

        self._watchers = [
            (self.finding_filter,
             self.finding_filter.param.watch(self._refresh, "value")),
            (self.search, self.search.param.watch(self._refresh, "value")),
            (self.finding, self.finding.param.watch(self._select, "value")),
        ]
        controls = pn.FlexBox(
            self.finding_filter, self.search, flex_wrap="wrap",
            gap="8px", align_items="end", sizing_mode="stretch_width")
        self._root = pn.Card(
            self.summary, controls, self.finding, self.detail,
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
        self.detail.object = lost_particle_group_detail(
            self.report, self.selected_group_index)

    def close(self) -> None:
        """Detach component-owned parameter watchers."""
        if self._closed:
            return
        self._closed = True
        for owner, watcher in self._watchers:
            owner.param.unwatch(watcher)
        self._watchers.clear()


def lost_particle_report_view(report):
    """Return an independent Panel component for an analyzed MCNP report."""
    return LostParticleReportView(report)
