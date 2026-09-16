# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Opt-in real-browser regressions: ALEATHOR_BROWSER_TESTS=1 pytest this file.

Requires Playwright and Chrome (or ALEATHOR_CHROME pointing to Chromium).
"""

import os
import shutil

import pytest


@pytest.mark.skipif(os.environ.get("ALEATHOR_BROWSER_TESTS") != "1",
                    reason="opt-in browser integration test")
@pytest.mark.parametrize("mode", ["Fill available width", "Fixed width"])
def test_fullscreen_scrolls_without_squeezing_or_overlapping(simple_model, tmp_path, mode):
    playwright = pytest.importorskip("playwright.sync_api")
    from bokeh.resources import INLINE
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.component import PanelSliceViewer
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    component = PanelSliceViewer(session)
    layout = component.__panel__()
    view = component._bokeh_view
    view.plot.set_display_width(mode, 600)
    view.plot.figure.name = "fullscreen-plot"
    view.plot.display_request.name = "fullscreen-resolution"
    filename = tmp_path / "fullscreen.html"
    layout.save(filename, resources=INLINE)
    chrome = os.environ.get("ALEATHOR_CHROME") or shutil.which("google-chrome")
    try:
        with playwright.sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chrome, headless=True,
                                        args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1400, "height": 800}, device_scale_factor=2)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(filename.as_uri())
            await_layout = """async () => {
                for (let i = 0; i < 12; i++)
                    await new Promise(resolve => requestAnimationFrame(resolve));
            }"""
            page.get_by_role("button", name="Fullscreen", exact=True).click()
            page.wait_for_function("() => document.fullscreenElement != null")
            page.evaluate(await_layout)
            page.wait_for_function("""() => Bokeh.documents[0]
                .get_model_by_name('fullscreen-resolution').data.width.length > 0""")
            metrics = page.evaluate("""() => {
                const root = document.fullscreenElement;
                const plot = Bokeh.documents[0].get_model_by_name('fullscreen-plot');
                return {scroll: root.scrollHeight, height: root.clientHeight,
                        width: plot.inner_width, plotHeight: plot.inner_height,
                        sizing: plot.sizing_mode,
                        bounds: [plot.x_range.start, plot.x_range.end,
                                 plot.y_range.start, plot.y_range.end],
                        resolution: Bokeh.documents[0].get_model_by_name('fullscreen-resolution').data};
            }""")
            assert metrics["scroll"] > metrics["height"]
            expected_sizing = "fixed" if mode == "Fixed width" else "scale_width"
            assert metrics["sizing"] == expected_sizing
            if mode == "Fixed width":
                assert metrics["width"] == 600
            assert metrics["bounds"] == pytest.approx(session.committed_config.bounds)
            assert metrics["resolution"]["width"] == [round(metrics["width"] * 2)]
            assert metrics["resolution"]["height"] == [round(metrics["plotHeight"] * 2)]
            assert metrics["width"] / metrics["plotHeight"] == pytest.approx(1, rel=0.08)
            # Fullscreen reparents Panel's stage in responsive mode; select
            # the only rendered Bokeh canvas rather than depending on an
            # ancestor class surviving that browser operation.
            canvas = page.locator("canvas").first
            canvas_box = canvas.bounding_box()
            start_x = canvas_box["x"] + canvas_box["width"] / 2
            start_y = canvas_box["y"] + canvas_box["height"] / 2
            page.mouse.move(start_x, start_y)
            page.mouse.down()
            page.mouse.move(start_x + 30, start_y + 22, steps=6)
            before_stale_completion = page.evaluate("""async () => {
                const plot = Bokeh.documents[0].get_model_by_name('fullscreen-plot');
                const callback = plot.js_property_callbacks['change:inner_width']
                    .find(c => c.code.includes('_aleathor_resize_state'));
                const layout = callback.args.display_layout;
                const center = () => [
                    (plot.x_range.start + plot.x_range.end) / 2,
                    (plot.y_range.start + plot.y_range.end) / 2,
                ];
                const before = center();
                // Simulate an explicit command which began before this drag
                // and reaches the browser while the mouse is still down.
                layout.data = {...layout.data,
                    revision: [layout.data.revision[0] + 1],
                    navigation_token: [''],
                    x0: [-10], x1: [10], y0: [-10], y1: [10]};
                for (let i = 0; i < 8; i++)
                    await new Promise(resolve => requestAnimationFrame(resolve));
                return {before, after: center()};
            }""")
            assert before_stale_completion["before"] != pytest.approx([0.0, 0.0])
            assert before_stale_completion["after"] == pytest.approx(
                before_stale_completion["before"], rel=0.02, abs=0.02)
            page.mouse.move(start_x + 60, start_y + 45, steps=6)
            page.mouse.up()
            page.evaluate(await_layout)
            panned = page.evaluate("""() => {
                const plot = Bokeh.documents[0].get_model_by_name('fullscreen-plot');
                return [(plot.x_range.start + plot.x_range.end) / 2,
                        (plot.y_range.start + plot.y_range.end) / 2];
            }""")
            assert panned != pytest.approx([0.0, 0.0])
            page.wait_for_timeout(300)
            settled = page.evaluate("""() => {
                const plot = Bokeh.documents[0].get_model_by_name('fullscreen-plot');
                return [(plot.x_range.start + plot.x_range.end) / 2,
                        (plot.y_range.start + plot.y_range.end) / 2];
            }""")
            assert settled == pytest.approx(panned)
            # Standalone HTML has no Python callbacks. Deliver the sizing
            # updates that set_display_width sends through a live notebook,
            # including a width edit after entering fullscreen.
            page.evaluate("""async () => {
                const plot = Bokeh.documents[0].get_model_by_name('fullscreen-plot');
                const callback = plot.js_property_callbacks['change:inner_width']
                    .find(c => c.code.includes('_aleathor_resize_state'));
                const layout = callback.args.display_layout;
                const pane = plot._aleathor_plot_pane;
                const mode = layout.data.mode[0];
                for (const width of [900, 760]) {
                    layout.data = {...layout.data, mode: ['fixed'],
                        width: [width], height: [width],
                        revision: [layout.data.revision[0] + 1]};
                    plot.sizing_mode = pane.sizing_mode = 'fixed';
                    plot.width = plot.height = pane.width = pane.height = null;
                    plot.frame_width = plot.frame_height = width;
                    await new Promise(r => setTimeout(r, 500));
                    // Bokeh rounds the frame and reserves axis/toolbar space.
                    if (Math.abs(plot.inner_width - width) > 2 ||
                        Math.abs(plot.inner_height - width) > width * 0.03)
                        throw new Error(`Expected ${width}, got ${plot.inner_width} x ${plot.inner_height}`);
                }
                // A completed Python render also republishes frame height.
                plot.aspect_ratio = 1;
                plot.frame_height = 760;
                await new Promise(r => setTimeout(r, 500));
                if (plot.inner_width < 500 || plot.inner_height < 500)
                    throw new Error('Render completion collapsed fullscreen');
                if (plot.sizing_mode !== 'fixed' || pane.sizing_mode !== 'fixed')
                    throw new Error('Fullscreen sizing contract was not restored');
                layout.data = {...layout.data, mode: [mode],
                    revision: [layout.data.revision[0] + 1]};
            }""")
            main = page.locator(".aleathor-panel-main").bounding_box()
            selection = page.locator(".aleathor-panel-selection").bounding_box()
            assert selection["y"] >= main["y"] + main["height"] - 2
            issues = page.locator(".aleathor-issues-workspace").bounding_box()
            assert issues["y"] >= selection["y"] + selection["height"] - 2
            assert page.evaluate("""() => {
                const root = document.fullscreenElement;
                root.scrollTop = root.scrollHeight;
                const scrolled = root.scrollTop > 0;
                root.scrollTop = 0;
                return scrolled;
            }""")
            page.get_by_role("button", name="Controls", exact=True).click()
            page.evaluate(await_layout)
            assert page.evaluate("""() => Bokeh.documents[0]
                .get_model_by_name('fullscreen-plot').sizing_mode""") == expected_sizing
            assert page.evaluate("""() => {
                const plot = Bokeh.documents[0].get_model_by_name('fullscreen-plot');
                return plot.inner_width / plot.inner_height;
            }""") == pytest.approx(1, rel=0.08)
            page.get_by_role("button", name="Exit fullscreen", exact=True).click()
            page.wait_for_function("() => document.fullscreenElement == null")
            page.evaluate(await_layout)
            assert page.evaluate("""() => Bokeh.documents[0]
                .get_model_by_name('fullscreen-plot').sizing_mode""") == (
                    "fixed" if mode == "Fixed width" else "scale_width")
            assert not errors
            browser.close()
    finally:
        view.close()


@pytest.mark.skipif(os.environ.get("ALEATHOR_BROWSER_TESTS") != "1",
                    reason="opt-in browser integration test")
@pytest.mark.parametrize("mode", ["Fill available width", "Fixed width"])
def test_picked_center_refits_interactively_frozen_ranges(simple_model, tmp_path, mode):
    playwright = pytest.importorskip("playwright.sync_api")
    from bokeh.resources import INLINE
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.apply(record_history=False)
    plot = BokehSlicePlot(session)
    pane = plot.show()
    plot.set_display_width(mode, 600)
    plot.figure.name = "recenter-plot"
    plot.source.name = "recenter-image"
    plot.display_layout.name = "recenter-layout"
    filename = tmp_path / "recenter.html"
    pane.save(filename, resources=INLINE)
    session.pick_view_center()
    session.capture_view_center(24.0, 7.0)
    session.apply()
    plot.apply_result(session.render_result)
    payload = {"layout": dict(plot.display_layout.data),
               "image": {key: list(plot.source.data[key]) for key in ("x", "y", "dw", "dh")}}
    chrome = os.environ.get("ALEATHOR_CHROME") or shutil.which("google-chrome")
    try:
        with playwright.sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chrome, headless=True,
                                        args=["--no-sandbox"])
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(filename.as_uri())
            page.wait_for_function("""() => window.Bokeh?.documents[0]
                ?.get_model_by_name('recenter-plot')?.inner_width > 0""")
            result = page.evaluate("""async (payload) => {
                const doc = Bokeh.documents[0];
                const plot = doc.get_model_by_name('recenter-plot');
                const settle = async () => {
                    for (let i = 0; i < 8; i++)
                        await new Promise(resolve => requestAnimationFrame(resolve));
                };
                await settle();
                plot.x_range.have_updated_interactively = true;
                plot.y_range.have_updated_interactively = true;
                plot.x_range.setv({start: -9, end: 11});
                plot.y_range.setv({start: -10, end: 10});
                await settle();
                // Deliver the same image placement and layout revision that
                // the successful Python render sends through the notebook.
                const image = doc.get_model_by_name('recenter-image');
                image.data = {...image.data, ...payload.image};
                doc.get_model_by_name('recenter-layout').data = payload.layout;
                await settle();
                return [plot.x_range.start, plot.x_range.end,
                        plot.y_range.start, plot.y_range.end,
                        plot.inner_width, plot.inner_height];
            }""", payload)
            assert (result[0] + result[1]) / 2 == pytest.approx(24.0)
            assert (result[2] + result[3]) / 2 == pytest.approx(7.0)
            # Axis labels can change the available frame by a few pixels;
            # responsive reconciliation preserves center and equal-unit scale.
            assert result[1] - result[0] == pytest.approx(20.0, rel=0.05)
            assert result[3] - result[2] == pytest.approx(20.0, rel=0.05)
            assert (result[1] - result[0]) / result[4] == pytest.approx(
                (result[3] - result[2]) / result[5])
            assert not errors
            browser.close()
    finally:
        plot.close()


@pytest.mark.skipif(os.environ.get("ALEATHOR_BROWSER_TESTS") != "1",
                    reason="opt-in browser integration test")
def test_viewer_profiler_records_browser_paint_on_one_clock(simple_model, tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    from bokeh.resources import INLINE
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    viewer = SliceViewer(simple_model, pixel_size=(8, 8))
    viewer.enable_performance_profiling()
    session = SliceSession(viewer)
    session.apply(record_history=False)
    plot = BokehSlicePlot(session)
    pane = plot.show()
    plot.figure.name = "profile-plot"
    plot.source.name = "profile-image"
    plot.navigation_state.name = "profile-navigation"
    plot.publication_state.name = "profile-publication"
    plot.browser_timing.name = "profile-browser"
    filename = tmp_path / "profile.html"
    pane.save(filename, resources=INLINE)
    chrome = os.environ.get("ALEATHOR_CHROME") or shutil.which("google-chrome")
    try:
        with playwright.sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chrome, headless=True,
                                        args=["--no-sandbox"])
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(filename.as_uri())
            page.wait_for_function("""() => window.Bokeh?.documents[0]
                ?.get_model_by_name('profile-plot')?.inner_width > 0""")
            page.evaluate("""() => {
                const doc = Bokeh.documents[0]
                const plot = doc.get_model_by_name('profile-plot')
                const navigation = doc.get_model_by_name('profile-navigation')
                const publication = doc.get_model_by_name('profile-publication')
                const image = doc.get_model_by_name('profile-image')
                const token = `${plot.id}:11`
                plot._aleathor_navigation_revision = 11
                plot._aleathor_navigation_started_ms = performance.now() - 25
                navigation.data = {token: [token]}
                publication.data = {
                    sequence: [1], request_id: [41], image_bytes: [256],
                    navigation_token: [token], operation: ['navigation'],
                }
                image.data = {...image.data}
            }""")
            page.wait_for_function("""() => Bokeh.documents[0]
                .get_model_by_name('profile-browser').data.request_id[0] === 41""")
            timing = page.evaluate("""() => Bokeh.documents[0]
                .get_model_by_name('profile-browser').data""")
            assert timing["paint_ms"][0] >= 0
            assert timing["interaction_ms"][0] >= 25
            assert timing["operation"] == ["navigation"]
            assert not errors
            browser.close()
    finally:
        plot.close()
        session.close()


@pytest.mark.skipif(os.environ.get("ALEATHOR_BROWSER_TESTS") != "1",
                    reason="opt-in browser integration test")
def test_arbitrary_axes_format_offsets_after_pan_and_zoom(simple_model, tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    from bokeh.resources import INLINE
    from aleathor.viewer import SliceViewer
    from aleathor.viewer.panel.plot import BokehSlicePlot
    from aleathor.viewer.panel.session import SliceSession

    session = SliceSession(SliceViewer(simple_model, pixel_size=(8, 8)))
    session.plane_mode = "Rotate about axis"
    session.rotation_angle = 35.0
    session.apply()
    plot = BokehSlicePlot(session)
    pane = plot.show()
    plot.figure.xaxis[0].formatter.name = "offset-formatter"
    plot.figure.xaxis[0].name = "offset-axis"
    plot.figure.name = "offset-plot"
    filename = tmp_path / "offsets.html"
    pane.save(filename, resources=INLINE)
    chrome = os.environ.get("ALEATHOR_CHROME") or shutil.which("google-chrome")
    try:
        with playwright.sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chrome, headless=True,
                                        args=["--no-sandbox"])
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(filename.as_uri())
            page.wait_for_function("""() => window.Bokeh?.documents[0]
                ?.get_model_by_name('offset-formatter') != null""")
            page.wait_for_function("""() => Bokeh.documents[0]
                .get_model_by_name('offset-axis').ticker.ticks.length > 0""")
            for center, span in ((169.7632564, 1000), (423.456789, 1000),
                                 (0.123456789, 0.6)):
                result = page.evaluate("""async ([center, span]) => {
                    const axis = Bokeh.documents[0].get_model_by_name('offset-axis');
                    const formatter = axis.formatter;
                    const range = formatter.args.plot_range;
                    // Match both spans so the shared physical spacing can zoom in.
                    const plot = Bokeh.documents[0].get_model_by_name('offset-plot');
                    // Like a pan/zoom tool, suppress automatic data-bound refits.
                    range.have_updated_interactively = true;
                    plot.y_range.have_updated_interactively = true;
                    range.setv({start: center - span/2, end: center + span/2});
                    plot.y_range.setv({start: center - span/2, end: center + span/2});
                    // Let Bokeh's equal-aspect range reconciliation and the
                    // subsequent tick update settle over their animation frames.
                    for (let frame = 0; frame < 8; frame++)
                        await new Promise(resolve => requestAnimationFrame(resolve));
                    return {ticks: axis.ticker.ticks, labels: formatter.doFormat(axis.ticker.ticks, {}),
                            interval: formatter.args.ticker.interval,
                            center: (range.start + range.end)/2};
                }""", [center, span])
                assert "0" in result["labels"]
                for tick, label in zip(result["ticks"], result["labels"]):
                    assert tick - result["center"] == pytest.approx(float(label), abs=1e-10)
                    assert len(label) < 8
                if span == 1000:
                    assert all("." not in label for label in result["labels"])
                else:
                    assert result["interval"] < 1
            assert not errors
            browser.close()
    finally:
        plot.close()


@pytest.mark.skipif(os.environ.get("ALEATHOR_BROWSER_TESTS") != "1",
                    reason="opt-in browser integration test")
@pytest.mark.parametrize("viewer_kind", ["probe", "3d", "js"])
def test_panel_inputs_contain_shortcuts_after_dom_attachment(tmp_path, simple_model, viewer_kind):
    playwright = pytest.importorskip("playwright.sync_api")
    import panel as pn
    from bokeh.resources import INLINE
    from aleathor.viewer.panel.context import BrowserCapabilityProbe

    pn.extension()
    def viewer(name):
        if viewer_kind == "js":
            import aleathor as ath

            component = ath.viewer_js(
                simple_model, bounds=(-2, 2, -2, 2),
                pixel_size=(8, 8), label_by="none").show()
            layout = component.__panel__()
            layout.css_classes = [*layout.css_classes, name]
            return layout
        if viewer_kind == "3d":
            from aleathor.viewer3d import Viewer3D
            from aleathor.viewer3d.panel import Panel3DViewer

            model_viewer = Viewer3D(
                simple_model, width=8, height=8,
                eye=(10, 0, 0), target=(0, 0, 0))
            component = Panel3DViewer(model_viewer, model_viewer.render())
            layout = component.__panel__()
            layout.css_classes = [*layout.css_classes, name]
            return layout
        return pn.Column(
            pn.widgets.IntInput(label=name, value=0),
            BrowserCapabilityProbe(root_selector=f".{name}"),
            css_classes=[name])

    # Test the actual ReactiveHTML lifecycle, including detached construction
    # and nested Panel shadow roots, rather than executing the script manually.
    cell = pn.Column(viewer("first-viewer"), viewer("second-viewer"),
                     css_classes=["widget-output"])
    filename = tmp_path / "keyboard.html"
    cell.save(filename, resources=INLINE)
    chrome = os.environ.get("ALEATHOR_CHROME") or shutil.which("google-chrome")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chrome, headless=True,
                                    args=["--no-sandbox"])
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(filename.as_uri())
        page.locator("input").first.wait_for()
        if viewer_kind == "3d":
            marker = page.locator(
                '.first-viewer svg[aria-label="World-axis orientation"]')
            assert marker.count() == 1
            image_box = page.locator(".first-viewer img").first.bounding_box()
            marker_box = marker.bounding_box()
            assert (image_box["x"] + image_box["width"] -
                    marker_box["x"] - marker_box["width"]) == pytest.approx(
                        8, abs=2)
            assert (image_box["y"] + image_box["height"] -
                    marker_box["y"] - marker_box["height"]) == pytest.approx(
                        8, abs=2)
        page.wait_for_function("""() => {
          const find = root => [...root.querySelectorAll('*')].flatMap(el =>
            [el, ...(el.shadowRoot ? find(el.shadowRoot) : [])]);
          const viewers = find(document).filter(el =>
            el.matches('.first-viewer, .second-viewer'));
          return viewers.length === 2 && viewers.every(el =>
            el.hasAttribute('data-lm-suppress-shortcuts'));
        }""")
        page.evaluate("""() => {
          // Jupyter's cell is an ordinary light-DOM parent of the widget
          // output, not a Panel component with another shadow root.
          const output = document.querySelector('.widget-output');
          const cell = document.createElement('div');
          cell.className = 'jp-Cell';
          output.before(cell);
          cell.append(output);
          window.shortcutCalls = 0;
          // Model a host that handles shortcuts during capture, before input
          // bubbling listeners. The target is retargeted across shadow roots.
          document.addEventListener('keydown', event => {
            if (/^[1-6my]$/.test(event.key) &&
                !event.target.closest('[data-lm-suppress-shortcuts]')) {
              window.shortcutCalls++;
              event.preventDefault();
            }
          }, true);
          const outside = document.createElement('input');
          outside.id = 'outside-viewer';
          document.body.append(outside);
        }""")
        for selector in (".first-viewer input", ".second-viewer input"):
            field = page.locator(selector).first
            field.fill("")
            field.press_sequentially("123456")
            assert field.input_value() == "123456"
            field.press("Enter")
            field.press("ArrowUp")
            expected = "123456.1" if viewer_kind == "js" else "123457"
            assert field.input_value() == expected
        if viewer_kind == "3d":
            field = page.locator('.first-viewer').get_by_placeholder("e.g. 1, 7, 12")
            field.fill("")
            field.press_sequentially("my123")
            assert field.input_value() == "my123"
        assert page.evaluate("window.shortcutCalls") == 0
        assert not page.locator(".jp-Cell").get_attribute("data-lm-suppress-shortcuts")
        page.locator("#outside-viewer").press("2")
        assert page.evaluate("window.shortcutCalls") == 1
        assert not errors
        browser.close()


@pytest.mark.skipif(os.environ.get("ALEATHOR_BROWSER_TESTS") != "1",
                    reason="opt-in browser integration test")
def test_javascript_slice_canvas_navigation_inspection_and_download(
        simple_model, tmp_path):
    from base64 import b64encode

    import numpy as np
    playwright = pytest.importorskip("playwright.sync_api")
    import panel as pn
    from bokeh.resources import INLINE
    import aleathor as ath

    viewer = ath.viewer_js(
        simple_model, bounds=(-4, 4, -4, 4), pixel_size=(160, 160),
        label_by="none")
    component = viewer.show()
    layout = component.__panel__()
    viewport = component._canvas_view.plot.viewport
    viewport.responsive = False
    viewport.max_width = 234
    finding = {
        "category": "transition", "subtype": "non_adjacent_transition",
        "complete": True, "universe_id": 0, "current_cell_id": 1,
        "after_cell_id": 2, "source_surface_id": 3,
        "primary_surface_id": 3, "uv": (-3.0, 3.0),
        "boundary_pieces": [{
            "surface_id": 3,
            "uv_points": ((-3.5, 3.0), (-2.5, 3.0)),
        }],
    }
    component._canvas_view.plot.apply_diagnostics(
        None, None, transition_report={"critical_findings": [finding]})
    frame = dict(viewport.frame)
    edges = np.linspace(0.0, 160.0, 17, dtype="<f4")
    segments = np.column_stack((
        edges[:-1], np.full(16, 80, dtype="<f4"),
        edges[1:], np.full(16, 80, dtype="<f4"))).astype("<f4")
    frame["contours"] = {
        "schema": "aleathor.canvas-contours/v1", "count": 16,
        "encoding": "float32-le/base64",
        "coordinate_space": "frame-pixels",
        "data": b64encode(segments.tobytes()).decode("ascii"),
    }
    viewport.frame = frame
    viewport_name = viewport.name
    filename = tmp_path / "javascript-slice.html"
    pn.Column(layout).save(filename, resources=INLINE)
    chrome = os.environ.get("ALEATHOR_CHROME") or shutil.which("google-chrome")

    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chrome, headless=True, args=["--no-sandbox"])
        page = browser.new_page(device_scale_factor=2)
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(filename.as_uri())
        canvas = page.locator(
            'canvas[aria-label="Aleathor JavaScript slice viewport"]')
        canvas.wait_for()
        page.wait_for_function("""canvas => {
          const pixel = canvas.getContext('2d').getImageData(
            canvas.width / 2, canvas.height / 2, 1, 1).data
          return pixel[3] !== 0
        }""", arg=canvas.element_handle())
        contour_pixels = canvas.evaluate("""canvas => {
          const context = canvas.getContext('2d')
          const rect = canvas.getBoundingClientRect()
          const sx = canvas.width / rect.width, sy = canvas.height / rect.height
          const left = Math.min(canvas.width * .22, 58 * sx)
          const right = Math.min(canvas.width * .1, 16 * sx)
          const top = Math.min(canvas.height * .1, 14 * sy)
          const bottom = Math.min(canvas.height * .22, 46 * sy)
          const width = canvas.width - left - right
          const y = Math.round(top + (canvas.height - top - bottom) / 2)
          return [.1,.2,.3,.4,.5,.6,.7,.8,.9].map(fraction =>
            [...context.getImageData(Math.round(left + fraction * width), y, 1, 1).data])
        }""")
        assert all(max(pixel[:3]) < 120 for pixel in contour_pixels), contour_pixels
        assert not errors
        model = "Bokeh.documents[0].get_model_by_name('{}')".format(
            viewport_name)
        box = canvas.bounding_box()
        center_x = box["x"] + box["width"] / 2
        center_y = box["y"] + box["height"] / 2
        tooltip = page.get_by_label("Canvas coordinates")
        diagnostic_position = canvas.evaluate("""canvas => {
          const rect=canvas.getBoundingClientRect(),sx=canvas.width/rect.width,sy=canvas.height/rect.height
          const horizontal=Math.min(Math.max(0,canvas.width-1),74*sx)
          const vertical=Math.min(Math.max(0,canvas.height-1),60*sy)
          const left=horizontal*58/74,top=vertical*14/60
          const width=Math.max(1,canvas.width-left-horizontal*16/74)
          const height=Math.max(1,canvas.height-top-vertical*46/60)
          return {x:(left+width/8)/sx,y:(top+height/8)/sy}
        }""")
        canvas.hover(position=diagnostic_position)
        assert "NULL" in tooltip.text_content()
        canvas.click(position=diagnostic_position)
        page.wait_for_function(
            "() => {}.diagnostic_selection_events === 1".format(model))
        assert page.evaluate("{}.diagnostic_selection.index".format(model)) == 0
        canvas.hover(position={"x": box["width"] / 2,
                               "y": box["height"] / 2})
        assert tooltip.is_visible()
        assert "X " in tooltip.text_content() and "Y " in tooltip.text_content()
        page.mouse.down()
        page.mouse.move(center_x + 24, center_y + 12, steps=4)
        page.mouse.up()
        page.wait_for_function(
            "() => {}.navigation_events === 1".format(model))
        bounds = page.evaluate("{}.navigation.bounds".format(model))
        assert bounds != pytest.approx([-4, 4, -4, 4])

        canvas.hover(position={"x": box["width"] / 2,
                               "y": box["height"] / 2})
        page.mouse.wheel(0, -250)
        page.wait_for_function(
            "() => {}.navigation_events === 2".format(model))
        zoomed = page.evaluate("{}.navigation.bounds".format(model))
        assert zoomed[1] - zoomed[0] < bounds[1] - bounds[0]

        page.evaluate("{}.interaction_mode = 'box_zoom'".format(model))
        # Deliberately select a 2:1 rectangle. Equal physical U/V scale must
        # expand the shorter world span instead of stretching the geometry.
        page.mouse.move(center_x - 40, center_y - 20)
        page.mouse.down()
        page.mouse.move(center_x + 40, center_y + 20, steps=4)
        page.mouse.up()
        page.wait_for_function(
            "() => {}.navigation_events === 3".format(model))
        boxed_navigation = page.evaluate("{}.navigation".format(model))
        boxed = boxed_navigation["bounds"]
        assert boxed[1] - boxed[0] < zoomed[1] - zoomed[0]
        assert (boxed[1] - boxed[0]) / (boxed[3] - boxed[2]) == \
            pytest.approx(
                boxed_navigation["width"] / boxed_navigation["height"],
                rel=0.02)
        assert page.evaluate("{}.navigation.operation".format(model)) == "box_zoom"

        page.evaluate("{}.command = {{action: 'back', sequence: 1}}".format(model))
        page.wait_for_function(
            "() => {}.navigation_events === 4".format(model))
        restored = page.evaluate("{}.navigation.bounds".format(model))
        assert restored == pytest.approx(zoomed)
        assert page.evaluate("{}.navigation.operation".format(model)) == "history_back"

        page.evaluate("""model => {
          model.max_width = null
          model.responsive = true
        }""", arg=page.evaluate_handle(model))
        page.wait_for_function(
            "() => {}.navigation_events >= 5".format(model))
        assert page.evaluate("{}.navigation.operation".format(model)) == "resize"
        responsive_size = page.evaluate(
            "[{}.navigation.width, {}.navigation.height]".format(model, model))
        assert responsive_size[0] >= 160
        settled_events = page.evaluate("{}.navigation_events".format(model))
        page.wait_for_timeout(750)
        assert page.evaluate(
            "{}.navigation_events".format(model)) == settled_events
        page.evaluate("{}.responsive = false".format(model))

        box = canvas.bounding_box()
        canvas.click(position={"x": box["width"] / 2,
                               "y": box["height"] / 2})
        page.wait_for_function(
            "() => {}.inspection_events === 1".format(model))
        # A notebook layout pass may occur while a pointer is held down.
        # It must not erase the active gesture before pointer-up arrives.
        canvas.hover(position={"x": box["width"] / 2,
                               "y": box["height"] / 2})
        page.mouse.down()
        page.evaluate("""name => {
          function find(view) {
            if(view.model.name === name || view.model.data?.name === name) return view
            for(const child of view.children?.() || []) {
              const found = find(child)
              if(found) return found
            }
          }
          for(const root of Object.values(Bokeh.index)) {
            const view = find(root)
            if(view) {view.run_script('after_layout'); return}
          }
          throw new Error('Canvas view not found')
        }""", arg=viewport_name)
        page.mouse.up()
        page.wait_for_function(
            "() => {}.inspection_events === 2".format(model))
        assert page.evaluate("{}.inspection.schema".format(model)) == \
            "aleathor.canvas-inspection/v1"
        with page.expect_download() as download:
            page.evaluate("{}.download_requests += 1".format(model))
        assert download.value.suggested_filename == "aleathor-slice.png"

        page.get_by_role("button", name="Fullscreen", exact=True).click()
        page.wait_for_function("() => document.fullscreenElement != null")
        page.evaluate("document.exitFullscreen()")
        assert not errors
        browser.close()
    viewer.close()
