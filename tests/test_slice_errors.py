"""Native slice pages retain their evidence and incomplete coverage."""

import json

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
    data = verified_slice_data(final)
    assert len(data["lines"]["xs"]) == 1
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
    assert slice_error_overlay(report)["unresolved"]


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
                for segment in collection.get_segments()]
    assert len(segments) == 1
    assert tuple(segments[0][0]) == tuple(
        slice_error_overlay(report)["lines"][0]["uv_start"])
    plt.close(figure)


def test_model_plot_draws_explicit_verified_report():
    model = _halfspace_model()
    with model.analysis.slice_error_scan(
            axis="z", value=0, required_bounds=(-1, 1, -1, 1)) as scan:
        scan.run_page(0)
        report = scan.report()
    ax = model.plot(axis="z", value=0, bounds=(-1, 1, -1, 1),
                    resolution=16, slice_error_report=report)
    assert any(hasattr(collection, "get_segments") and
               collection.get_segments() for collection in ax.collections)
    plt.close(ax.figure)


def test_panel_session_pages_pause_resume_and_invalidate(tmp_path):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    model = _halfspace_model()
    session = SliceSession(SliceViewer(
        model, bounds=(-1, 1, -1, 1), pixel_size=(8, 8)))
    queue = []
    session.set_diagnostic_dispatcher(queue.append)
    session.diagnostic_required_domain = "Displayed viewport is required"
    session.diagnostic_arrangement_tile_span = 1.0
    session.start_verified_slice_scan()
    assert session.verified_slice_running
    assert session.verified_slice_report["page_count"] == 4
    queue.pop(0)()
    assert len(session.verified_slice_report["completed_page_indices"]) == 1
    session.pause_verified_slice_scan()
    queue.pop(0)()
    assert len(session.verified_slice_report["completed_page_indices"]) == 1
    session.resume_verified_slice_scan()
    while queue:
        queue.pop(0)()
    assert session.verified_slice_report["finished"]
    destination = tmp_path / "verified.json"
    session.verified_slice_export_filename = str(destination)
    session.export_verified_slice_report()
    exported = json.loads(destination.read_text())
    assert exported["schema"] == "aleathor.verified-slice-errors.v1"
    assert exported["report"]["page_count"] == 4
    assert exported["report"]["pages"]
    model.add_cell(region=+ath.XPlane(0), material=0)
    assert session.verified_slice_report is None
    session.close()


def test_panel_continues_after_failed_page_and_retries_it(monkeypatch):
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.session import SliceSession

    class Query:
        page_count = 2
        failures = 0

        def run_page(self, index):
            if index == 0 and self.failures == 0:
                self.failures += 1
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
    queue = []
    session.set_diagnostic_dispatcher(queue.append)
    session.diagnostic_required_domain = "Displayed viewport is required"
    session.start_verified_slice_scan()
    while queue:
        queue.pop(0)()
    report = session.verified_slice_report
    assert report["completed_page_indices"] == [1]
    assert report["failed_pages"] == {0: "injected page failure"}
    session.resume_verified_slice_scan()
    while queue:
        queue.pop(0)()
    assert session.verified_slice_report["finished"]
    assert session.verified_slice_report["certified_clean"]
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
