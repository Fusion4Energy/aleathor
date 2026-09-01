# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Small Panel UI for native 3D frames.

This intentionally uses an image pane rather than a Bokeh plot. Camera input
is explicit for the first version; browser-side orbit controls can be added
later without changing :class:`Viewer3D`.
"""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO

import panel as pn
import param

from aleathor.viewer.panel.presentation import selection_text

from .legend import material_legend_html, visible_material_ids
from .state import ClipPlane


SIDEBAR_WIDTH = 270
CONTROL_WIDTH = 238
IMAGE_MARGIN = 12


def _png_buffer(rgb) -> BytesIO:
    from matplotlib.image import imsave

    output = BytesIO()
    imsave(output, rgb, format="png")
    output.seek(0)
    return output


def _png_data_uri(rgb) -> str:
    encoded = b64encode(_png_buffer(rgb).getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _extension_options(context) -> dict:
    """Select live notebook comms using the shared frontend detection."""
    comms = context.panel_notebook_comms if context is not None else None
    return {"comms": comms} if comms is not None else {}


def _vector_controls(label, value):
    """Build compact X/Y/Z controls and their labeled Panel row."""
    inputs = tuple(
        pn.widgets.FloatInput(
            label=axis.upper(), value=float(component), width=68)
        for axis, component in zip("xyz", value)
    )
    layout = pn.Column(
        pn.pane.Markdown(f"**{label}**", margin=(5, 0, 0, 0)),
        pn.Row(*inputs, margin=0),
        margin=0,
    )
    return inputs, layout


class InspectablePNG(pn.reactive.ReactiveHTML):
    """PNG display that publishes source-image coordinates on click."""

    image_data = param.String(default="")
    image_width = param.Integer(default=1, bounds=(1, None))
    image_height = param.Integer(default=1, bounds=(1, None))
    click_x = param.Integer(default=-1)
    click_y = param.Integer(default=-1)
    clicks = param.Integer(default=0)

    _template = """
    <img id="image" src="${image_data}" width="${image_width}"
         height="${image_height}" draggable="false"
         style="display:block;cursor:crosshair"
         onclick="${script('inspect')}"></img>
    """
    _scripts = {
        "inspect": """
            const rect = image.getBoundingClientRect()
            const x = Math.floor(
                (event.clientX - rect.left) * data.image_width / rect.width)
            const y = Math.floor(
                (event.clientY - rect.top) * data.image_height / rect.height)
            data.click_x = Math.max(0, Math.min(data.image_width - 1, x))
            data.click_y = Math.max(0, Math.min(data.image_height - 1, y))
            data.clicks += 1
        """,
    }


class Panel3DViewer(pn.viewable.Viewer):
    """Notebook-composable controls and image viewport for one 3D viewer."""

    def __init__(self, viewer, result=None, context=None, **params):
        super().__init__(**params)
        self.viewer = viewer
        self.context = context
        self._closed = False
        state = viewer.state

        self.width = pn.widgets.IntInput(
            label="Width", value=state.width, start=1, width=CONTROL_WIDTH)
        self.height = pn.widgets.IntInput(
            label="Height", value=state.height, start=1, width=CONTROL_WIDTH)
        (self.eye_x, self.eye_y, self.eye_z), self.eye_controls = \
            _vector_controls("Eye", state.eye)
        (self.target_x, self.target_y, self.target_z), self.target_controls = \
            _vector_controls("Target", state.target)
        (self.up_x, self.up_y, self.up_z), self.up_controls = \
            _vector_controls("Up", state.up)
        self.fov = pn.widgets.FloatInput(
            label="Field of view", value=state.fov,
            start=1, end=179, width=CONTROL_WIDTH)
        self.aa_samples = pn.widgets.IntInput(
            label="AA samples", value=state.aa_samples, start=1, end=8,
            width=CONTROL_WIDTH)
        clip = state.clip_planes[0] if state.clip_planes else ClipPlane(enabled=False)
        nx, ny, nz, _d = clip.coefficients
        self.clip_enabled = pn.widgets.Checkbox(
            label="Enable clip plane", value=bool(clip.enabled),
            width=CONTROL_WIDTH)
        self.clip_axis = pn.widgets.Select(
            label="Clip normal preset",
            options=["+X", "-X", "+Y", "-Y", "+Z", "-Z", "Custom"],
            value=_clip_axis_label((nx, ny, nz)), width=CONTROL_WIDTH)
        (self.clip_point_x, self.clip_point_y,
         self.clip_point_z), self.clip_point_controls = \
            _vector_controls("Clip point", clip.point)
        (self.clip_normal_x, self.clip_normal_y,
         self.clip_normal_z), self.clip_normal_controls = \
            _vector_controls("Retained-side normal", (nx, ny, nz))
        self.flip_clip_button = pn.widgets.Button(
            label="Flip retained side", width=CONTROL_WIDTH)
        self.render_button = pn.widgets.Button(label="Render", color="primary")
        self.fit_button = pn.widgets.Button(label="Fit model")
        self.rendering = pn.indicators.LoadingSpinner(
            value=False, size=22, width=22, height=22)
        self.status = pn.pane.Markdown("")
        self.image = InspectablePNG(
            image_data=_png_data_uri(result["rgb"]),
            image_width=state.width, image_height=state.height,
            width=state.width, height=state.height, margin=IMAGE_MARGIN)
        self.inspection = pn.pane.Markdown(
            "Click the image to inspect a rendered point.",
            sizing_mode="stretch_width")
        self.legend_title = pn.pane.Markdown("**Visible materials**")
        self.legend = pn.pane.HTML(sizing_mode="stretch_width", min_width=0)
        self._update_legend(result)
        self._image_watcher = self.image.param.watch(
            self._inspect_click, "clicks")

        self.render_button.on_click(self._render)
        self.fit_button.on_click(self._fit)
        self.flip_clip_button.on_click(self._flip_clip)
        self._clip_axis_watcher = self.clip_axis.param.watch(
            self._set_clip_axis, "value")
        clip_controls = pn.Column(
            "### Clipping", self.clip_enabled, self.clip_axis,
            self.clip_point_controls, self.clip_normal_controls,
            self.flip_clip_button, margin=0)
        self.sidebar = pn.WidgetBox(
            "### 3D viewer", self.width, self.height,
            self.eye_controls, self.target_controls, self.up_controls,
            self.fov, self.aa_samples,
            clip_controls,
            pn.Row(self.fit_button, self.render_button),
            self.rendering,
            self.status, width=SIDEBAR_WIDTH, min_width=SIDEBAR_WIDTH,
            max_width=SIDEBAR_WIDTH, sizing_mode="fixed")
        self.viewport = pn.Column(
            self.image, self.inspection, self.legend_title, self.legend,
            sizing_mode="stretch_width", min_width=0)
        self._layout = pn.Row(
            self.sidebar, self.viewport,
            sizing_mode="stretch_width")

    @classmethod
    def from_viewer(cls, viewer):
        # This must happen before the component is returned to a notebook.
        # Panel checks extension state before it asks ``__panel__`` for the
        # layout, so initializing there would be too late and would emit a
        # misleading warning on the first display.
        from aleathor.viewer.panel.context import FrontendContext

        context = FrontendContext()
        pn.extension(**_extension_options(context))
        if viewer.state.eye is None or viewer.state.target is None:
            viewer.fit(render=False)
        return cls(viewer, viewer.render(), context=context)

    def __panel__(self):
        return self._layout

    def _apply_widgets(self) -> None:
        state = self.viewer.state
        state.width, state.height = int(self.width.value), int(self.height.value)
        state.eye = self._vector_value("eye")
        state.target = self._vector_value("target")
        state.up = self._vector_value("up")
        state.fov = float(self.fov.value)
        state.aa_samples = int(self.aa_samples.value)
        retained = tuple(state.clip_planes[1:])
        state.clip_planes = (ClipPlane(
            point=self._vector_value("clip_point"),
            normal=self._vector_value("clip_normal"),
            enabled=bool(self.clip_enabled.value)),) + retained

    def _vector_value(self, name):
        return tuple(float(getattr(self, f"{name}_{axis}").value)
                     for axis in "xyz")

    def _set_vector(self, name, value) -> None:
        for axis, component in zip("xyz", value):
            getattr(self, f"{name}_{axis}").value = float(component)

    def _set_clip_axis(self, event) -> None:
        normal = {
            "+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0),
            "+Y": (0.0, 1.0, 0.0), "-Y": (0.0, -1.0, 0.0),
            "+Z": (0.0, 0.0, 1.0), "-Z": (0.0, 0.0, -1.0),
        }.get(event.new)
        if normal is not None:
            self._set_vector("clip_normal", normal)

    def _flip_clip(self, _event=None) -> None:
        normal = tuple(-component for component in self._vector_value("clip_normal"))
        self._set_vector("clip_normal", normal)
        self.clip_axis.value = _clip_axis_label(normal)

    def _render(self, event=None) -> None:
        if self._closed:
            return
        self._set_rendering(True)
        try:
            self._apply_widgets()
            self.set_result(self.viewer.render())
            self.status.object = ""
        except Exception as error:
            self.status.object = f"**Render failed:** {error}"
        finally:
            self._set_rendering(False)

    def _set_rendering(self, rendering: bool) -> None:
        """Keep the busy indicator and render actions in sync."""
        self.rendering.value = rendering
        self.rendering.label = "Rendering..." if rendering else ""
        self.render_button.disabled = rendering
        self.fit_button.disabled = rendering

    def _fit(self, event=None) -> None:
        if self._closed:
            return
        try:
            self.viewer.fit(render=False)
            self._set_vector("eye", self.viewer.state.eye)
            self._set_vector("target", self.viewer.state.target)
            self._set_vector("up", self.viewer.state.up)
            self._render()
        except Exception as error:
            self.status.object = f"**Fit failed:** {error}"

    def set_result(self, result) -> None:
        if self._closed:
            return
        height, width = result["rgb"].shape[:2]
        self.image.image_data = _png_data_uri(result["rgb"])
        self.image.image_width = self.image.width = int(width)
        self.image.image_height = self.image.height = int(height)
        self.inspection.object = "Click the image to inspect a rendered point."
        self._update_legend(result)

    def _inspect_click(self, _event=None) -> None:
        if self._closed:
            return
        try:
            hit = self.viewer.inspect_pixel(
                self.image.click_x, self.image.click_y)
        except Exception as error:
            self.inspection.object = f"**Inspection failed:** {error}"
            return
        if hit["cell_id"] < 0 or hit["point"] is None:
            self.inspection.object = (
                f"**Pixel:** `{hit['pixel']}` · **Background**")
            return
        material_name = ""
        try:
            name = self.viewer.model.get_material(hit["material_id"]).name
            if name:
                material_name = str(name)
        except (AttributeError, KeyError):
            pass
        normal = ("unavailable" if hit["normal"] is None else
                  "(" + ", ".join(
                      f"{value:.6g}" for value in hit["normal"]) + ")")
        if hit.get("cell") is None:
            point = ", ".join(f"{value:.8g}" for value in hit["point"])
            hierarchy = (
                f"**Point:** `({point})`  \n"
                f"**Cell:** `{hit['cell_id']}`  \n"
                f"**Material:** `{hit['material_id']}`")
        else:
            hierarchy = selection_text(hit, self.viewer.color_mapper)
        rows = [hierarchy]
        inspected = hit.get("cell")
        if inspected is not None and inspected["id"] != hit["cell_id"]:
            rows.append(f"**Rendered cell:** `{hit['cell_id']}`")
        if material_name:
            rows.append(f"**Material name:** `{material_name}`")
        rows.append(
            f"**Pixel:** `{hit['pixel']}` · **Depth:** `{hit['depth']:.8g}` · "
            f"**Normal:** `{normal}`")
        self.inspection.object = "  \n".join(rows)

    def _update_legend(self, result) -> None:
        material_ids = visible_material_ids(result)
        self.legend_title.object = (
            f"**Visible materials ({len(material_ids)})**")
        self.legend.object = material_legend_html(
            self.viewer.model, material_ids, self.viewer.color_mapper)

    def close(self) -> None:
        self._closed = True
        self.image.param.unwatch(self._image_watcher)
        self.clip_axis.param.unwatch(self._clip_axis_watcher)
        self.image.image_data = ""
        if self.context is not None:
            self.context.close()


def _clip_axis_label(normal) -> str:
    labels = {
        (1.0, 0.0, 0.0): "+X", (-1.0, 0.0, 0.0): "-X",
        (0.0, 1.0, 0.0): "+Y", (0.0, -1.0, 0.0): "-Y",
        (0.0, 0.0, 1.0): "+Z", (0.0, 0.0, -1.0): "-Z",
    }
    rounded = tuple(round(float(component), 12) for component in normal)
    return labels.get(rounded, "Custom")
