"""Native slice pages retain their evidence and incomplete coverage."""

from dataclasses import replace
import json
import time
from threading import Event

import matplotlib
import pytest
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import aleathor as ath
from aleathor.slice_errors import slice_error_overlay
from aleathor.slice_errors import SliceErrorScan
from aleathor.viewer.panel.presentation import verified_slice_data


def _halfspace_model():
    model = ath.Model("slice pages")
    model.add_cell(region=-ath.XPlane(0), material=0)
    return model


@pytest.mark.parametrize("complete_before_navigation", [True, False])
def test_native_check_overlays_follow_their_slice(complete_before_navigation):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model("slice-specific error overlays")
    model.add_cell(region=-ath.XPlane(-0.25), material=0)
    session = SliceSession(SliceViewer(
        model, bounds=(-1, 1, -1, 1), pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    component.__panel__()
    plot = component._bokeh_view.plot
    try:
        session.diagnostic_arrangement_tile_span = 1.0
        session.diagnostic_max_workers = 1
        session.start_geometry_investigation()
        session._run_verified_slice_page()
        if complete_before_navigation:
            while session.verified_slice_running:
                session._run_verified_slice_page()
        check = session._active_diagnostic_check()
        assert plot.verified_slice_lines.data["xs"]

        # Framing changes within the same plane keep its evidence visible.
        session.zoom(0.5)
        session.apply(record_history=False)
        assert session.diagnostic_active_check_id == check.check_id
        assert plot.verified_slice_lines.data["xs"]

        session.step_slice(1)
        assert session.diagnostic_active_check_id == ""
        assert session.verified_slice_report is None
        assert session.investigation_snapshot is None
        for source in (plot.verified_slice_lines, plot.verified_slice_regions,
                       plot.verified_slice_witnesses, plot.verified_slice_boxes):
            assert not any(len(values) for values in source.data.values())

        # A scan finishing after navigation must update only the saved check.
        while session.verified_slice_running:
            session._run_verified_slice_page()
        assert check.native_slice_report["finished"]
        assert session.verified_slice_report is None
        assert not plot.verified_slice_lines.data["xs"]

        session.step_slice(-1)
        assert session.diagnostic_active_check_id == check.check_id
        assert session.verified_slice_report is check.native_slice_report
        assert plot.verified_slice_lines.data["xs"]

        session.activate_diagnostic_check("")
        assert session.verified_slice_report is None
        assert not plot.verified_slice_lines.data["xs"]
        assert check in session.diagnostic_checks
        session.activate_diagnostic_check(check.check_id)
        assert plot.verified_slice_lines.data["xs"]
        session.remove_active_diagnostic_check()
        assert session.verified_slice_report is None
        assert session.investigation_snapshot is None
        assert not plot.verified_slice_lines.data["xs"]
    finally:
        component.close()


def test_viewer_uses_native_boundary_filter_without_hiding_finite_overlaps():
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model("shared boundary")
    sphere = ath.Sphere(0, 0, 0, radius=2)
    box = ath.RPP(-6, 6, -4, 4, -2, 2)
    model.add_cell(region=-sphere, material=1, density=1)
    model.add_cell(region=-box & +sphere, material=0)
    session = SliceSession(SliceViewer(model, bounds=(-5, 5, -3, 3), pixel_size=(8, 8)))
    session.start_geometry_investigation()
    while session.verified_slice_running:
        session._run_verified_slice_page()
    report = session.verified_slice_report
    assert sum(page["boundary_only_overlap_count"] for page in report["pages"]) >= 2
    assert "overlap" not in session.investigation_snapshot.verdict.confirmed_categories
    assert not report["certified_clean"]  # Unsupported geometry still requires review.
    assert not verified_slice_data(report)["witnesses"]["x"]
    session.close()

    # A very thin but finite overlap must survive the native filter.
    model = ath.Model("thin overlap")
    model.add_cell(region=-ath.XPlane(5e-7), material=0)
    model.add_cell(region=+ath.XPlane(-5e-7), material=0)
    with model.analysis.slice_error_scan(
            axis="z", value=0, required_bounds=(-1, 1, -1, 1),
            filter_boundary_overlaps=True) as scan:
        scan.run_page(0)
        assert scan.report()["confirmed_overlap_witness_count"] > 0


def test_native_locations_keep_separate_overlaps_selectable_with_cards():
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession
    from aleathor.viewer.panel.presentation import diagnostic_result_catalog

    model = ath.Model("two overlaps")
    model.add_cell(region=-ath.ZPlane(2), material=0)
    model.add_cell(region=+ath.XPlane(-4) & -ath.XPlane(-3), material=0)
    model.add_cell(region=+ath.XPlane(3) & -ath.XPlane(4), material=0)
    session = SliceSession(SliceViewer(model, bounds=(-5, 5, -3, 3), pixel_size=(8, 8)))
    session.start_geometry_investigation()
    while session.verified_slice_running:
        session._run_verified_slice_page()
    rows = diagnostic_result_catalog(
        None, None, investigation_snapshot=session.investigation_snapshot)["rows"]
    assert len(rows) == 2
    assert {row["cell_ids"] for row in rows} == {(1, 2), (1, 3)}
    session.select_diagnostic_result("native", rows[0]["index"], focus=True)
    first = session.diagnostic_selected_bounds
    first_key = session.diagnostic_selected_native_kind
    assert session.diagnostic_selected_cards_text
    session.select_relative_diagnostic_result(1)
    second = session.diagnostic_selected_bounds
    assert session.diagnostic_selected_native_kind != first_key
    assert first[1] < second[0] or second[1] < first[0]
    session.close()


def test_native_plot_controls_and_start_failure_are_visible():
    import panel as pn
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(_halfspace_model(), pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    component.__panel__()
    view = component._bokeh_view
    quality = view.issues_workspace[1][-1][0][1]
    assert quality.name == "Quality"
    assert not quality.visible
    plot = view.plot
    assert not plot.verified_slice_renderers[0].visible
    assert not plot.verified_boxes_renderer.visible
    plot.set_unchecked_areas_visible(True)
    assert plot.verified_boxes_renderer.visible
    plot.set_all_diagnostics_visible(True)
    assert plot.verified_slice_renderers[0].visible
    session.verified_slice_status = "This area is too large to check at once. Zoom in."
    assert view.issues_header[1].visible
    assert "Zoom in" in view.issues_header[1].object
    assert not view.issues_workspace.visible
    component.close()


def _dispatch_until(queue, predicate, *, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if queue:
            queue.pop(0)()
        elif time.monotonic() >= deadline:
            raise AssertionError("timed out waiting for dispatched native work")
        else:
            time.sleep(0.001)


def test_native_pages_keep_pending_and_verified_segments_separate():
    model = _halfspace_model()
    with model.analysis.slice_error_scan(
            axis="z", value=0, required_bounds=(-1, 1, -1, 1),
            view_bounds=(-0.25, 0.25, -0.25, 0.25),
            tile_columns=2, tile_rows=1) as scan:
        initial = scan.report()
        assert not initial["finished"]
        assert len(slice_error_overlay(initial)["pending"]) == 2
        scan.run_page(0)
        partial = scan.report()
        assert partial["completed_page_indices"] == [0]
        assert len(slice_error_overlay(partial)["pending"]) == 1
        assert not partial["certified_clean"]
        scan.run_page(1)
        final = scan.report()
    assert final["finished"] and final["scope_classified"]
    assert not final["certified_clean"]
    overlay = slice_error_overlay(final)
    assert len(overlay["lines"]) == 1
    assert len(overlay["regions"]) == 1
    assert not overlay["pending"]
    assert overlay["lines"][0]["scope"] == "verified_interval"
    assert overlay["witnesses"]
    assert all(item["scope"] == "verified_point"
               for item in overlay["witnesses"])
    data = verified_slice_data(final)
    assert len(data["lines"]["xs"]) == 1
    assert data["lines"]["color"] == ["#d32f2f"]
    assert data["lines"]["dash"] == ["dotted"]
    assert data["witnesses"]["x"]
    assert set(data["witnesses"]["marker"]) == {"x"}
    assert not data["boxes"]["left"]


def test_unsupported_page_remains_unresolved_and_is_not_clean():
    model = ath.Model("curved")
    model.add_cell(region=-ath.Sphere(0, 0, 0, radius=2), material=0)
    with model.analysis.slice_error_scan(
            axis="z", value=0, required_bounds=(-2, 2, -2, 2)) as scan:
        scan.run_page(0)
        report = scan.report()
    assert report["finished"]
    assert not report["scope_classified"]
    assert report["unresolved_page_count"] == 1
    assert not report["certified_clean"]
    overlay = slice_error_overlay(report)
    assert overlay["unresolved"]
    assert overlay["unclassified"]


def test_localized_numerical_regions_preserve_source_and_page_scope():
    report = {
        "query_id": "numerical-localization",
        "pages": [{
            "receipt": {
                "query_id": "numerical-localization", "page_index": 0,
                "core_uv_min": (-1.0, -1.0),
                "core_uv_max": (1.0, 1.0),
            },
            "intervals": [], "circles": [],
            "regions": [{
                "kind": "unresolved", "uv_min": (0.1, -0.4),
                "uv_max": (0.2, 0.6), "uv_min_uncertainty": (1e-12, 1e-12),
                "uv_max_uncertainty": (1e-12, 1e-12),
                "polygon_uv": [], "owner_cell_ids": [],
                "numerical_cause": "unrepresentable_probes",
                "source_cell_id": 1310, "source_surface_id": 1313,
                "source_primitive_id": 17, "source_occurrence_key": 42,
                "source_universe_occurrence_key": 7,
            }],
            "unresolved": [{
                "uv_min": (-1.0, -1.0), "uv_max": (1.0, 1.0),
                "reason": "numerical_unresolved",
            }],
        }],
        "completed_page_indices": [0], "page_count": 1,
    }
    overlay = slice_error_overlay(report)
    localized, = overlay["unresolved"]
    page_scope, = overlay["unclassified"]
    assert localized["scope"] == "localized_numerical"
    assert localized["reason"] == "unrepresentable_probes"
    assert localized["source_cell_id"] == 1310
    assert localized["source_surface_id"] == 1313
    assert localized["source_occurrence_key"] == 42
    assert localized["uv_min"] == (0.1, -0.4)
    assert page_scope["scope"] == "unclassified_page"
    assert page_scope["uv_min"] == (-1.0, -1.0)

    assert not verified_slice_data(report)["boxes"]["left"]
    data = verified_slice_data(report, finding_filter="Unresolved")
    assert data["boxes"]["left"] == [0.1, -1.0]
    assert data["boxes"]["fill_alpha"] == [0.12, 0.0]
    assert "cell 1310" in data["boxes"]["label"][0]

    figure, ax = plt.subplots()
    ath.plot_slice_error_report(
        ax, report, show_regions=True, show_unresolved=True)
    assert len(ax.patches) == 2
    assert ax.patches[0].get_facecolor()[3] > 0
    assert ax.patches[1].get_facecolor()[3] == 0
    plt.close(figure)


def test_isolated_sphere_draws_verified_circle_with_bounded_error():
    model = ath.Model("circular gap")
    model.add_cell(region=-ath.Sphere(0, 0, 0, radius=0.5), material=0)
    with model.analysis.slice_error_scan(
            axis="z", value=0, required_bounds=(-1, 1, -1, 1)) as scan:
        scan.run_page(0)
        report = scan.report()
    assert report["scope_classified"]
    assert not report["certified_clean"]
    assert report["defect_circle_count"] == 1
    overlay = slice_error_overlay(report, max_circle_error=0.001)
    assert overlay["lines"]
    assert all(item["scope"] == "verified_circle_drawing"
               for item in overlay["lines"])
    assert max(item["drawing_error"] for item in overlay["lines"]) <= 0.002
    limited = slice_error_overlay(report, maximum_lines=12,
                                  max_circle_error=0.001)
    assert limited["lines"] == []
    assert limited["omitted_lines"] > 0


def test_tiled_sphere_draws_only_arcs_inside_each_page():
    model = ath.Model("tiled circular gap")
    model.add_cell(region=-ath.Sphere(0, 0, 0, radius=0.75), material=0)
    with model.analysis.slice_error_scan(
            axis="z", value=0, required_bounds=(-1, 1, -1, 1),
            tile_columns=2, tile_rows=2) as scan:
        for index in range(4):
            scan.run_page(index)
        report = scan.report()
    assert report["scope_classified"]
    assert report["defect_circle_count"] == 4
    overlay = slice_error_overlay(report, max_circle_error=0.001)
    assert overlay["lines"]
    assert not overlay["omitted_lines"]
    for line in overlay["lines"]:
        page = report["pages"][line["page_index"]]
        lo, hi = (page["receipt"]["core_uv_min"],
                  page["receipt"]["core_uv_max"])
        for point in line["uv_start"], line["uv_end"]:
            assert lo[0] <= point[0] <= hi[0]
            assert lo[1] <= point[1] <= hi[1]
    fine = len(overlay["lines"])
    coarse = len(slice_error_overlay(report, max_circle_error=0.01)["lines"])
    assert fine > coarse


def test_crossing_spheres_draw_overlap_and_gap_arcs_separately():
    model = ath.Model("crossing spheres")
    model.add_cell(region=-ath.Sphere(-0.3, 0, 0, radius=0.6), material=0)
    model.add_cell(region=-ath.Sphere(0.3, 0, 0, radius=0.6), material=0)
    with model.analysis.slice_error_scan(
            axis="z", value=0, required_bounds=(-1, 1, -1, 1)) as scan:
        scan.run_page(0)
        report = scan.report()
    assert report["scope_classified"]
    assert report["defect_circle_count"] == 4
    assert not report["certified_clean"]
    arcs = report["pages"][0]["circles"]
    assert len(arcs) == 4
    assert sum(arc["inside_kind"] == "overlap" for arc in arcs) == 2
    assert sum(arc["outside_kind"] == "gap" for arc in arcs) == 2
    overlay = slice_error_overlay(report, max_circle_error=0.001)
    assert overlay["lines"] and not overlay["omitted_lines"]
    assert {line["kind"] for line in overlay["lines"]} == {"gap", "overlap"}
    assert all(line["drawing_error"] < 0.002 for line in overlay["lines"])


def test_plane_sphere_pair_draws_split_verified_boundaries():
    model = ath.Model("mixed plane and sphere")
    model.add_cell(region=-ath.XPlane(0), material=0)
    model.add_cell(region=-ath.Sphere(0, 0, 0, radius=0.6), material=0)
    with model.analysis.slice_error_scan(
            axis="z", value=0, required_bounds=(-1, 1, -1, 1)) as scan:
        scan.run_page(0)
        report = scan.report()
    assert report["scope_classified"]
    assert report["defect_circle_count"] == 2
    page, = report["pages"]
    assert len(page["intervals"]) == 3
    overlay = slice_error_overlay(report, max_circle_error=0.001)
    assert not overlay["omitted_lines"]
    assert {line["kind"] for line in overlay["lines"]} == {"gap", "overlap"}
    assert any(line["scope"] == "verified_interval"
               for line in overlay["lines"])
    assert any(line["scope"] == "verified_circle_drawing"
               for line in overlay["lines"])


def test_off_page_arc_does_not_count_as_omitted_drawing():
    model = ath.Model("circle clipped by page")
    model.add_cell(region=-ath.XPlane(0.4), material=0)
    model.add_cell(region=-ath.Sphere(0, 0, 0, radius=0.6), material=0)
    with model.analysis.slice_error_scan(
            axis="z", value=0,
            required_bounds=(-0.8, 0.2, -1, 1)) as scan:
        scan.run_page(0)
        report = scan.report()
    assert report["scope_classified"]
    page, = report["pages"]
    assert len(page["intervals"]) == 0
    assert len(page["circles"]) == 2
    overlay = slice_error_overlay(report, max_circle_error=0.001)
    assert overlay["lines"]
    assert not overlay["omitted_lines"]


def test_matplotlib_draws_each_verified_interval_without_joining():
    from matplotlib.collections import PathCollection

    model = _halfspace_model()
    with model.analysis.slice_error_scan(
            axis="z", value=0, required_bounds=(-1, 1, -1, 1),
            tile_columns=2) as scan:
        scan.run_page(0)
        scan.run_page(1)
        report = scan.report()
    figure, ax = plt.subplots()
    ath.plot_slice_error_report(ax, report)
    segments = [segment for collection in ax.collections
                if hasattr(collection, "get_segments")
                for segment in collection.get_segments()]
    assert len(segments) == 1
    assert tuple(segments[0][0]) == tuple(
        slice_error_overlay(report)["lines"][0]["uv_start"])
    assert not ax.patches
    assert not any(isinstance(collection, PathCollection)
                   for collection in ax.collections)
    plt.close(figure)


def test_model_plot_errors_checks_and_draws_its_bounds():
    model = _halfspace_model()
    ax = model.plot(axis="z", value=0, bounds=(-1, 1, -1, 1),
                    resolution=16, errors=True)
    assert any(hasattr(collection, "get_segments") and
               collection.get_segments() for collection in ax.collections)
    assert not ax.patches
    plt.close(ax.figure)


def test_panel_session_pages_pause_resume_and_invalidate(tmp_path):
    from bokeh.models import ColumnDataSource
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    model = _halfspace_model()
    model._source_sha256 = "c" * 64
    model._source_format = "synthetic"
    session = SliceSession(SliceViewer(
        model, bounds=(-1, 1, -1, 1), pixel_size=(8, 8)))
    queue = []
    session.set_diagnostic_dispatcher(queue.append)
    session.diagnostic_arrangement_tile_span = 1.0
    session.diagnostic_max_workers = 1
    assert session.investigation_scope_text() == (
        "Z = 0 · U [-1, 1] · V [-1, 1] · cell coverage required")
    assert session.investigation_primary_action()["label"] == "Check area"
    session.start_geometry_investigation()
    assert session.verified_slice_running
    assert session.investigation_primary_action()["action"] == "pause_native"
    assert session.verified_slice_report["page_count"] == 4
    _dispatch_until(
        queue, lambda: len(
            session.verified_slice_report["completed_page_indices"]) == 1)
    assert len(session.verified_slice_report["completed_page_indices"]) == 1
    session.committed_config = replace(
        session.committed_config, color_by="cell")
    session.pause_verified_slice_scan()
    if queue:
        queue.pop(0)()
    assert len(session.verified_slice_report["completed_page_indices"]) == 1
    session.resume_verified_slice_scan()
    _dispatch_until(
        queue, lambda: not session.verified_slice_running and
        not session.verified_slice_page_running)
    assert session.verified_slice_report["finished"]
    assert session.investigation_snapshot.verdict.state == "problems_found"
    assert len(session.diagnostic_checks) == 1
    retained = session.diagnostic_checks[0]
    assert retained.native_slice_report["finished"]
    assert retained.investigation_snapshot is session.investigation_snapshot
    native_kind = session.investigation_snapshot.verdict.confirmed_categories[0]
    session.select_diagnostic_result("native", native_kind, focus=True)
    assert session.diagnostic_selected_native_kind.startswith("native:")
    assert session.diagnostic_selected_evidence_text
    assert session.diagnostic_selected_bounds is not None
    assert retained.selected_native_kind == session.diagnostic_selected_native_kind
    line_data = verified_slice_data(session.verified_slice_report)["lines"]
    assert line_data["kind"]
    plot = BokehSlicePlot(session)
    plot.verified_slice_lines = ColumnDataSource(line_data)
    session.diagnostic_selected_native_kind = ""
    plot._verified_line_selected("indices", [], [0])
    from aleathor.viewer.panel.presentation import diagnostic_result_catalog
    locations = diagnostic_result_catalog(None, None, investigation_snapshot=session.investigation_snapshot)["rows"]
    assert any(row["index"] == session.diagnostic_selected_native_kind and
               line_data["evidence_id"][0] in row["indices"] for row in locations)
    assert session.investigation_primary_action() == {
        "action": "start_native", "label": "Run check again",
        "disabled": False}
    destination = tmp_path / "verified.json"
    session.verified_slice_export_filename = str(destination)
    session.export_verified_slice_report()
    exported = json.loads(destination.read_text())
    assert exported["schema"] == "aleathor.verified-slice-errors.v1"
    assert exported["historical"] is False
    assert exported["checked_bounds"] == [-1, 1, -1, 1]
    assert exported["report"]["page_count"] == 4
    assert exported["report"]["pages"]
    workspace = tmp_path / "native-investigation.json"
    session.diagnostic_workspace_filename = str(workspace)
    session.export_diagnostic_workspace()
    saved_workspace = json.loads(workspace.read_text())
    assert saved_workspace["schema"] == \
        "aleathor.geometry-investigation-workspace.v3"
    assert saved_workspace["checks"][0]["native_slice_report"]["finished"]

    restored = SliceSession(SliceViewer(
        model, bounds=(-1, 1, -1, 1), pixel_size=(8, 8)))
    restored.diagnostic_workspace_filename = str(workspace)
    restored.load_diagnostic_workspace()
    restored_check = restored._active_diagnostic_check()
    assert restored_check.native_slice_report["finished"]
    assert restored.investigation_snapshot.verdict.state == "problems_found"
    assert restored.diagnostic_selected_native_kind
    assert restored.investigation_primary_action()["action"] == "start_native"
    restored.close()

    bundle = tmp_path / "engineering-check"
    session.investigation_export_filename = str(bundle)
    session.export_investigation()
    markdown = bundle.with_suffix(".md").read_text()
    evidence = json.loads(bundle.with_suffix(".json").read_text())
    assert bundle.with_suffix(".png").is_file()
    assert "Problems found" in markdown
    assert "## Checked scope" in markdown
    assert "Gap" in markdown
    assert evidence["schema"] == \
        "aleathor.geometry-investigation-export.v1"
    assert evidence["snapshot"]["verdict"]["state"] == "problems_found"
    assert evidence["check"]["native_slice_report"]["finished"]
    model.add_cell(region=+ath.XPlane(0), material=0)
    assert session.verified_slice_report is None
    historical_bundle = tmp_path / "historical-check"
    session.investigation_export_filename = str(historical_bundle)
    session.export_investigation()
    assert not historical_bundle.with_suffix(".png").exists()
    assert "Historical" in historical_bundle.with_suffix(".md").read_text()
    historical_evidence = json.loads(
        historical_bundle.with_suffix(".json").read_text())
    assert historical_evidence["historical"] is True
    session.close()


@pytest.mark.parametrize("workers", [1, 2])
def test_panel_continues_after_failed_page_and_retries_it(monkeypatch, workers):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    class Query:
        page_count = 2
        fail_page = True

        def run_page(self, index):
            if index == 0 and self.fail_page:
                raise RuntimeError("injected page failure")
            receipt = {
                "query_id": 7, "geometry_generation": 1,
                "page_index": index, "requested_work_complete": True,
                "scope_classified": True, "output_complete": True,
                "region_count": 0}
            return {"receipt": receipt, "intervals": [], "regions": [],
                    "unresolved": [], "context_findings": []}

        def close(self):
            pass

    class System:
        def slice_error_query(self, *args, **kwargs):
            return Query()

    def factory(_self, **kwargs):
        return SliceErrorScan(
            System(), (0, 0, 0), (0, 0, 1), (0, 1, 0),
            kwargs["view_bounds"], kwargs["required_bounds"],
            tile_columns=2)

    monkeypatch.setattr(type(_halfspace_model().analysis),
                        "slice_error_scan", factory)
    session = SliceSession(SliceViewer(
        _halfspace_model(), bounds=(-1, 1, -1, 1), pixel_size=(8, 8)))
    monkeypatch.setattr(ath, "parallel_max_threads", lambda: 4)
    session.diagnostic_max_workers = workers
    queue = []
    session.set_diagnostic_dispatcher(queue.append)
    session.diagnostic_required_domain = "Displayed viewport is required"
    session.start_verified_slice_scan()
    _dispatch_until(
        queue, lambda: not session.verified_slice_running and
        not session.verified_slice_page_running)
    report = session.verified_slice_report
    assert report["completed_page_indices"] == [1]
    assert report["failed_pages"] == {0: "injected page failure"}
    Query.fail_page = False
    session.resume_verified_slice_scan()
    _dispatch_until(
        queue, lambda: not session.verified_slice_running and
        not session.verified_slice_page_running)
    assert session.verified_slice_report["finished"]
    assert session.verified_slice_report["certified_clean"]
    session.close()


def test_native_page_is_worker_scheduled_and_pause_waits_safely(monkeypatch):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    started = Event()
    release = Event()

    class Query:
        page_count = 4

        def run_pages(self, indices, *, workers, max_parallel_scratch_bytes):
            assert len(indices) == workers == 2
            assert max_parallel_scratch_bytes == 32 * 1024 * 1024
            return {
                "pages": [self.run_page(index) for index in indices],
                "stats": {"actual_workers": 2,
                          "reserved_parallel_scratch_bytes": 8 * 1024 * 1024},
            }

        def run_page(self, index):
            started.set()
            assert release.wait(5.0)
            return {
                "receipt": {
                    "query_id": 17, "geometry_generation": 1,
                    "page_index": index, "requested_work_complete": True,
                    "scope_classified": True, "output_complete": True,
                    "region_count": 0,
                },
                "intervals": [], "circles": [], "regions": [],
                "witnesses": [], "unresolved": [], "context_findings": [],
            }

        def close(self):
            pass

    class System:
        def slice_error_query(self, *args, **kwargs):
            return Query()

    def factory(_self, **kwargs):
        return SliceErrorScan(
            System(), (0, 0, 0), (0, 0, 1), (0, 1, 0),
            kwargs["view_bounds"], kwargs["required_bounds"],
            tile_columns=4, workers=kwargs["workers"],
            max_parallel_scratch_bytes=kwargs["max_parallel_scratch_bytes"])

    monkeypatch.setattr(type(_halfspace_model().analysis),
                        "slice_error_scan", factory)
    session = SliceSession(SliceViewer(
        _halfspace_model(), bounds=(-1, 1, -1, 1), pixel_size=(8, 8)))
    monkeypatch.setattr(ath, "parallel_max_threads", lambda: 4)
    session.diagnostic_max_workers = 2
    session.diagnostic_parallel_scratch_bytes = 32 * 1024 * 1024
    queue = []
    session.set_diagnostic_dispatcher(queue.append)
    session.diagnostic_required_domain = "Displayed viewport is required"
    session.start_verified_slice_scan()

    queue.pop(0)()
    assert started.wait(1.0)
    assert session.verified_slice_page_running
    assert session.investigation_primary_action() == {
        "action": "pause_native", "label": "Pause check", "disabled": False}
    session.pause_verified_slice_scan()
    assert session.investigation_primary_action() == {
        "action": "waiting_native", "label": "Pause requested…",
        "disabled": True}

    release.set()
    _dispatch_until(queue, lambda: not session.verified_slice_page_running)
    assert not session.verified_slice_running
    assert session.verified_slice_report["completed_page_indices"] == [0, 1]
    assert session._active_diagnostic_check().execution_state == "paused"
    session.resume_verified_slice_scan()
    _dispatch_until(queue, lambda: not session.verified_slice_running and
                    not session.verified_slice_page_running)
    assert session.verified_slice_report["completed_page_indices"] == [0, 1, 2, 3]
    assert session.verified_slice_report["peak_parallel_workers"] == 2
    session.close()


def test_failed_rerun_removes_previous_completion():
    class Query:
        page_count = 1
        fail = False

        def run_page(self, index):
            if self.fail:
                raise RuntimeError("rerun failed")
            return {
                "receipt": {"query_id": 19, "geometry_generation": 4,
                            "page_index": index,
                            "requested_work_complete": True,
                            "scope_classified": True,
                            "output_complete": True, "region_count": 0},
                "intervals": [], "regions": [], "unresolved": [],
                "context_findings": []}

        def close(self):
            pass

    class System:
        def __init__(self):
            self.query = Query()

        def slice_error_query(self, *args, **kwargs):
            return self.query

    system = System()
    with SliceErrorScan(system, (0, 0, 0), (0, 0, 1), (0, 1, 0),
                        (-1, 1, -1, 1), (-1, 1, -1, 1)) as scan:
        scan.run_page(0)
        assert scan.report()["certified_clean"]
        system.query.fail = True
        with pytest.raises(RuntimeError, match="rerun failed"):
            scan.run_page(0)
        report = scan.report()
        assert not report["finished"]
        assert not report["certified_clean"]
        assert report["failed_pages"] == {0: "rerun failed"}


def test_unresolved_regions_are_not_reported_as_confirmed_defects():
    class Query:
        page_count = 1

        def run_page(self, index):
            return {
                "receipt": {"query_id": 21, "geometry_generation": 4,
                            "page_index": index,
                            "requested_work_complete": True,
                            "scope_classified": False,
                            "output_complete": True, "region_count": 1},
                "intervals": [], "circles": [],
                "regions": [{"kind": "unresolved"}],
                "unresolved": [{"reason": "numerical_unresolved"}],
                "context_findings": []}

        def close(self):
            pass

    class System:
        def slice_error_query(self, *args, **kwargs):
            return Query()

    with SliceErrorScan(
            System(), (0, 0, 0), (0, 0, 1), (0, 1, 0),
            (-1, 1, -1, 1), (-1, 1, -1, 1),
            max_retained_records=0) as scan:
        scan.run_page(0)
        report = scan.report()
    assert report["defect_region_count"] == 0
    assert report["unresolved_region_count"] == 1
    assert not report["certified_clean"]
    assert report["omitted_display_records"] == 1


def test_page_batch_preserves_order_and_reports_bounded_parallel_work():
    def page(index):
        return {
            "receipt": {"query_id": 23, "geometry_generation": 5,
                        "boundary_analysis_policy_version": 4,
                        "close_crossing_relative_tolerance": 1e-6,
                        "symbolic_one_sided_intervals": index + 1,
                        "confirmation_attempt_count": index + 2,
                        "interior_probe_count": 9,
                        "confirmation_failure_count": int(index == 0),
                        "confirmed_gap_witness_count": int(index == 1),
                        "confirmed_overlap_witness_count": int(index == 3),
                        "confirmation_seconds": 0.01 * (index + 1),
                        "elapsed_seconds": 0.1 * (index + 1),
                        "page_index": index,
                        "requested_work_complete": True,
                        "scope_classified": True,
                        "output_complete": True, "region_count": 0},
            "intervals": [], "circles": [], "regions": [],
            "unresolved": [], "context_findings": [],
            "witnesses": ([{"kind": "gap", "uv": (0.0, 0.0)}]
                          if index == 1 else
                          [{"kind": "overlap", "uv": (0.0, 0.0)}]
                          if index == 3 else [])}

    class Query:
        page_count = 4

        def run_pages(self, indices, *, workers,
                      max_parallel_scratch_bytes):
            assert indices == [3, 1, 0]
            assert workers == 4
            assert max_parallel_scratch_bytes == 64 * 1024 * 1024
            return {
                "pages": [page(index) for index in indices],
                "stats": {
                    "page_count": 3, "completed_page_count": 3,
                    "requested_workers": 4, "actual_workers": 2,
                    "reserved_scratch_bytes_per_worker": 8 * 1024 * 1024,
                    "reserved_parallel_scratch_bytes": 16 * 1024 * 1024,
                }}

        def close(self):
            pass

    class System:
        def slice_error_query(self, *args, **kwargs):
            return Query()

    with SliceErrorScan(
            System(), (0, 0, 0), (0, 0, 1), (0, 1, 0),
            (-1, 1, -1, 1), (-1, 1, -1, 1), tile_columns=4,
            workers=4,
            max_parallel_scratch_bytes=64 * 1024 * 1024) as scan:
        batch = scan.run_pages([3, 1, 0])
        assert [item["receipt"]["page_index"]
                for item in batch["pages"]] == [3, 1, 0]
        report = scan.report()
    assert report["completed_page_indices"] == [0, 1, 3]
    assert report["parallel_batch_count"] == 1
    assert report["peak_parallel_workers"] == 2
    assert report["peak_parallel_scratch_bytes"] == 16 * 1024 * 1024
    assert report["last_batch_stats"] == batch["stats"]
    assert report["close_crossing_observations"] == 0
    assert report["symbolic_one_sided_intervals"] == 7
    assert report["boundary_analysis_policy_version"] == 4
    assert report["close_crossing_relative_tolerance"] == 1e-6
    assert report["numerical_unrepresentable_probe_intervals"] == 0
    assert report["confirmed_gap_witness_count"] == 1
    assert report["confirmed_overlap_witness_count"] == 1
    assert report["confirmation_attempt_count"] == 10
    assert report["interior_probe_count"] == 27
    assert report["confirmation_failure_count"] == 1
    assert report["confirmation_seconds"] == pytest.approx(0.07)
    assert report["page_elapsed_seconds"] == pytest.approx(0.7)


def test_page_batch_falls_back_to_serial_for_older_pyalea():
    class Query:
        page_count = 2

        def run_page(self, index):
            return {
                "receipt": {"query_id": 29, "geometry_generation": 6,
                            "page_index": index,
                            "requested_work_complete": True,
                            "scope_classified": True,
                            "output_complete": True, "region_count": 0},
                "intervals": [], "circles": [], "regions": [],
                "unresolved": [], "context_findings": []}

        def close(self):
            pass

    class System:
        def slice_error_query(self, *args, **kwargs):
            return Query()

    with SliceErrorScan(
            System(), (0, 0, 0), (0, 0, 1), (0, 1, 0),
            (-1, 1, -1, 1), (-1, 1, -1, 1), tile_columns=2) as scan:
        batch = scan.run_pages([0, 1])
        assert batch["stats"]["actual_workers"] == 1
        assert scan.report()["finished"]
        with pytest.raises(ValueError, match="unique"):
            scan.run_pages([0, 0])


@pytest.mark.parametrize("scratch_mib", [4, 32])
def test_viewer_parallel_scan_matches_serial_evidence(monkeypatch, scratch_mib):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = ath.Model("parallel scan evidence")
    model.add_cell(region=-ath.Sphere(-0.4, 0, 0, 0.8), material=1)
    model.add_cell(region=-ath.Sphere(0.4, 0, 0, 0.8), material=2)
    monkeypatch.setattr(ath, "parallel_max_threads", lambda: 4)

    def run(workers):
        session = SliceSession(SliceViewer(
            model, bounds=(-1, 1, -1, 1), pixel_size=(8, 8)))
        session.diagnostic_max_workers = workers
        session.diagnostic_parallel_scratch_bytes = scratch_mib * 1024 * 1024
        session.diagnostic_arrangement_tile_span = 0.5
        session.start_geometry_investigation()
        try:
            while session.verified_slice_running:
                session._run_verified_slice_page()
            return session.verified_slice_report
        finally:
            session.close()

    serial, parallel = run(1), run(0)
    assert parallel["finished"]
    assert parallel["parallel_batch_count"] > 0
    stats = parallel["last_batch_stats"]
    assert parallel["peak_parallel_workers"] <= min(
        4, scratch_mib * 1024 * 1024 // stats["reserved_scratch_bytes_per_worker"])
    assert parallel["peak_parallel_scratch_bytes"] <= scratch_mib * 1024 * 1024
    assert serial["confirmed_overlap_witness_count"] > 0

    def evidence(value):
        if isinstance(value, dict):
            return {key: evidence(item) for key, item in value.items()
                    if key != "query_id" and not key.endswith("seconds")}
        if isinstance(value, list):
            return [evidence(item) for item in value]
        return value

    assert evidence(serial["pages"]) == evidence(parallel["pages"])
    for key in ("certified_clean", "scope_classified", "completed_page_indices",
                "failed_pages", "omitted_display_records"):
        assert serial[key] == parallel[key]


@pytest.mark.parametrize("available,cap,batch_cap,expected_workers,expected_batch", [
    (16, 0, 0, 16, 16),
    (16, 3, 0, 3, 3),
    (2, 8, 0, 2, 2),
    (1, 0, 0, 1, 1),
    (16, 0, 2, 16, 2),
])
def test_viewer_scan_uses_available_threads_by_default(
        monkeypatch, available, cap, batch_cap, expected_workers, expected_batch):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    monkeypatch.setattr(ath, "parallel_max_threads", lambda: available)
    session = SliceSession(SliceViewer(
        _halfspace_model(), bounds=(-2, 2, -2, 2), pixel_size=(8, 8)))
    assert session.diagnostic_max_workers == 0
    assert session.diagnostic_max_critical_tiles == 0
    session.diagnostic_max_workers = cap
    session.diagnostic_max_critical_tiles = batch_cap
    session.diagnostic_arrangement_tile_span = 1
    try:
        session.start_geometry_investigation()
        scan = session._verified_slice_scan
        assert scan.workers == expected_workers
        assert session._next_verified_slice_pages(scan) == list(range(expected_batch))
    finally:
        session.close()
