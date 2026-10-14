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
from math import hypot, sqrt
from uuid import uuid4

import panel as pn
import param

from aleathor.viewer.panel.presentation import selection_text
from aleathor.viewer.panel.context import FrontendContext

from .legend import material_legend_html, visible_material_ids
from .state import ClipPlane


SIDEBAR_WIDTH = 270
CONTROL_WIDTH = 238
IMAGE_MARGIN = 12
VIEWPORT_WIDTH = 640
VIEWPORT_HEIGHT = 480
ORIENTATION_GUTTER = 120
ORIENTATION_SIZE = 104

_FIELD_STYLES = """
    .bk-input { height: 26px; padding: 3px 6px; font-size: 12px; min-width: 0; }
"""
_NUMBER_STYLES = _FIELD_STYLES + """
    .bk-input { padding-right: 22px; }
    .bk-spin-wrapper { min-width: 0; }
"""
_SCALAR_NUMBER_STYLES = _NUMBER_STYLES + """
    .bk-spin-wrapper { width: 112px; max-width: 100%; }
"""


def _fit_image_size(width, height, frame_width, frame_height):
    """Fit a rendered frame into a fixed viewport without changing its aspect."""
    scale = min(frame_width / width, frame_height / height)
    return max(1, round(width * scale)), max(1, round(height * scale))

_AXIS_COLORS = {
    "x": "#d64545",
    "y": "#35a853",
    "z": "#377bd1",
}


def _camera_orientation(state):
    """Project the world axes into a compact 100x100 screen-space marker."""
    if state.eye is None or state.target is None:
        return {axis: (50.0, 50.0) for axis in "xyz"}

    def normalized(vector):
        length = sqrt(sum(component * component for component in vector))
        return tuple(component / length for component in vector)

    def cross(left, right):
        return (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        )

    forward = normalized(tuple(
        target - eye for eye, target in zip(state.eye, state.target)))
    right = cross(forward, state.up)
    if sqrt(sum(component * component for component in right)) < 1e-10:
        fallback_up = ((1.0, 0.0, 0.0)
                       if abs(forward[1]) > 0.9 else (0.0, 1.0, 0.0))
        right = cross(forward, fallback_up)
    right = normalized(right)
    true_up = normalized(cross(right, forward))
    result = {}
    for index, axis in enumerate("xyz"):
        screen_x = right[index]
        screen_y = -true_up[index]
        result[axis] = (50.0 + 35.0 * screen_x, 50.0 + 35.0 * screen_y)
    return result


def _orientation_parameters(orientation):
    return {
        f"axis_{axis}_{coordinate}": orientation[axis][index]
        for axis in "xyz"
        for index, coordinate in enumerate(("x", "y"))
    }


def _rendered_orientation(viewer):
    """Return the orientation belonging to the viewer's last rendered frame."""
    state = getattr(viewer, "_last_state", None) or viewer.state
    return _camera_orientation(state)


def _png_buffer(rgb, orientation=None) -> BytesIO:
    from matplotlib.image import imsave

    if orientation is not None:
        rgb = _draw_orientation_marker(rgb, orientation)
    output = BytesIO()
    imsave(output, rgb, format="png")
    output.seek(0)
    return output


def _draw_orientation_marker(rgb, orientation):
    """Append a right-side axis reference without painting over scene pixels."""
    from PIL import Image, ImageDraw, ImageFont

    scene = Image.fromarray(rgb).convert("RGBA")
    width, height = scene.size
    output_height = max(height, ORIENTATION_GUTTER)
    image = Image.new("RGBA", (width + ORIENTATION_GUTTER, output_height),
                      (248, 249, 250, 255))
    image.paste(scene, (0, (output_height - height) // 2))
    marker_size = ORIENTATION_SIZE
    left = width + (ORIENTATION_GUTTER - marker_size) / 2
    top = (output_height - marker_size) / 2
    scale = marker_size / 100.0
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    center = (left + 50 * scale, top + 50 * scale)
    radius = 42 * scale
    draw.ellipse(
        (center[0] - radius, center[1] - radius,
         center[0] + radius, center[1] + radius),
        fill=(248, 249, 250, 190), outline=(70, 70, 70, 150),
        width=max(1, round(scale)))
    try:
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf", max(9, round(12 * scale)))
    except OSError:
        font = ImageFont.load_default()
    line_width = max(2, round(3 * scale))
    point_radius = max(2, round(3 * scale))
    for axis in "xyz":
        end_x, end_y = orientation[axis]
        end = (left + end_x * scale, top + end_y * scale)
        color = _AXIS_COLORS[axis]
        draw.line((center, end), fill=color, width=line_width)
        draw.ellipse(
            (end[0] - point_radius, end[1] - point_radius,
             end[0] + point_radius, end[1] + point_radius), fill=color)
        dx, dy = end_x - 50.0, end_y - 50.0
        if hypot(dx, dy) < 5.0:
            dx, dy = {"x": (8, 4), "y": (-11, 4), "z": (4, -9)}[axis]
        label = (end[0] + (3 if dx >= 0 else -10) * scale,
                 end[1] + (-12 if dy <= 0 else 3) * scale)
        draw.text(label, axis.upper(), fill=color, font=font,
                  stroke_width=max(1, round(scale)), stroke_fill="white")
    image.alpha_composite(overlay)
    return image.convert("RGB")


def _png_data_uri(rgb) -> str:
    encoded = b64encode(_png_buffer(rgb).getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _extension_options(context) -> dict:
    """Select live notebook comms using the shared frontend detection."""
    comms = context.panel_notebook_comms if context is not None else None
    return {"comms": comms} if comms is not None else {}


def _vector_controls(label, value):
    """Build compact X/Y/Z fields that fit the accordion body."""
    inputs = tuple(
        pn.widgets.FloatInput(
            label=axis.upper(), value=float(component),
            sizing_mode="stretch_width", min_width=0, margin=(0, 2),
            stylesheets=[_NUMBER_STYLES])
        for axis, component in zip("xyz", value)
    )
    layout = pn.Column(
        pn.pane.Markdown(f"**{label}**", margin=(0, 0, 4, 0)),
        pn.Row(*inputs, sizing_mode="stretch_width", min_width=0, margin=0),
        sizing_mode="stretch_width", min_width=0, margin=(6, 0),
    )
    return inputs, layout


class InspectablePNG(pn.reactive.ReactiveHTML):
    """PNG display that publishes source-image coordinates on click."""

    image_data = param.String(default="")
    image_width = param.Integer(default=1, bounds=(1, None))
    image_height = param.Integer(default=1, bounds=(1, None))
    frame_width = param.Integer(default=640, bounds=(1, None))
    frame_height = param.Integer(default=480, bounds=(1, None))
    display_width = param.Integer(default=640, bounds=(1, None))
    display_height = param.Integer(default=480, bounds=(1, None))
    orientation_gutter = param.Integer(default=ORIENTATION_GUTTER, bounds=(1, None))
    orientation_size = param.Integer(default=ORIENTATION_SIZE, bounds=(1, None))
    click_x = param.Integer(default=-1)
    click_y = param.Integer(default=-1)
    clicks = param.Integer(default=0)
    axis_x_x = param.Number(default=50.0)
    axis_x_y = param.Number(default=50.0)
    axis_y_x = param.Number(default=50.0)
    axis_y_y = param.Number(default=50.0)
    axis_z_x = param.Number(default=50.0)
    axis_z_y = param.Number(default=50.0)

    _template = """
    <div id="frame" style="display:flex;align-items:center;line-height:0;height:${frame_height}px">
      <div id="image-frame" style="display:flex;align-items:center;justify-content:center;flex:none;width:${frame_width}px;height:${frame_height}px">
      <div id="image-holder" style="width:${display_width}px;height:${display_height}px">
        <img id="image" src="${image_data}" width="${display_width}"
             height="${display_height}" draggable="false"
             style="display:block;cursor:crosshair"
             onclick="${script('inspect')}"></img>
      </div>
      </div>
      <div id="orientation-holder" style="display:flex;align-items:center;justify-content:center;flex:none;width:${orientation_gutter}px;height:${frame_height}px;background:#f8f9fa">
      <svg id="orientation" viewBox="0 0 100 100"
           aria-label="World-axis orientation"
           style="width:${orientation_size}px;height:${orientation_size}px;pointer-events:none">
        <circle cx="50" cy="50" r="42" fill="#f8f9fac0" stroke="#46464696"/>
        <line id="axis-x-line" x1="50" y1="50" x2="${axis_x_x}" y2="${axis_x_y}" stroke="#d64545" stroke-width="3"/>
        <line id="axis-y-line" x1="50" y1="50" x2="${axis_y_x}" y2="${axis_y_y}" stroke="#35a853" stroke-width="3"/>
        <line id="axis-z-line" x1="50" y1="50" x2="${axis_z_x}" y2="${axis_z_y}" stroke="#377bd1" stroke-width="3"/>
        <circle id="axis-x-tip" cx="${axis_x_x}" cy="${axis_x_y}" r="3" fill="#d64545"/>
        <circle id="axis-y-tip" cx="${axis_y_x}" cy="${axis_y_y}" r="3" fill="#35a853"/>
        <circle id="axis-z-tip" cx="${axis_z_x}" cy="${axis_z_y}" r="3" fill="#377bd1"/>
        <text id="axis-x-label" x="${axis_x_x}" y="${axis_x_y}" dx="4" dy="-4" fill="#d64545" stroke="white" stroke-width="2" paint-order="stroke" font-size="13" font-weight="bold">X</text>
        <text id="axis-y-label" x="${axis_y_x}" y="${axis_y_y}" dx="4" dy="-4" fill="#35a853" stroke="white" stroke-width="2" paint-order="stroke" font-size="13" font-weight="bold">Y</text>
        <text id="axis-z-label" x="${axis_z_x}" y="${axis_z_y}" dx="4" dy="-4" fill="#377bd1" stroke="white" stroke-width="2" paint-order="stroke" font-size="13" font-weight="bold">Z</text>
      </svg>
      </div>
    </div>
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
        self.context = context if context is not None else FrontendContext()
        self._closed = False
        state = viewer.state

        self.width = pn.widgets.IntInput(
            label="Resolution width (px)", value=state.width, start=1,
            sizing_mode="stretch_width", min_width=0, margin=(4, 0),
            stylesheets=[_SCALAR_NUMBER_STYLES])
        self.height = pn.widgets.IntInput(
            label="Resolution height (px)", value=state.height, start=1,
            sizing_mode="stretch_width", min_width=0, margin=(4, 0),
            stylesheets=[_SCALAR_NUMBER_STYLES])
        (self.eye_x, self.eye_y, self.eye_z), self.eye_controls = \
            _vector_controls("Eye", state.eye)
        (self.target_x, self.target_y, self.target_z), self.target_controls = \
            _vector_controls("Target", state.target)
        (self.up_x, self.up_y, self.up_z), self.up_controls = \
            _vector_controls("Up", state.up)
        self.fov = pn.widgets.FloatInput(
            label="Field of view (°)", value=state.fov,
            start=1, end=179, sizing_mode="stretch_width",
            min_width=0, margin=(4, 0), stylesheets=[_SCALAR_NUMBER_STYLES])
        self.aa_samples = pn.widgets.IntInput(
            label="AA samples", value=state.aa_samples, start=1, end=8,
            sizing_mode="stretch_width", min_width=0, margin=(4, 0),
            stylesheets=[_SCALAR_NUMBER_STYLES])
        compact_field = dict(
            sizing_mode="stretch_width", min_width=0, margin=(4, 0),
            stylesheets=[_FIELD_STYLES])
        compact_button = dict(
            sizing_mode="stretch_width", min_width=0, height=26,
            margin=(4, 0))
        self.material_filter_mode = pn.widgets.Select(
            label="Materials", options={
                "Show all": "all", "Only selected": "include",
                "Hide selected": "exclude"},
            value=state.material_filter_mode, **compact_field)
        self.material_ids = pn.widgets.TextInput(
            label="Material IDs", value=", ".join(map(str, state.material_ids)),
            placeholder="e.g. 1, 7, 12", **compact_field)
        self.cell_filter_mode = pn.widgets.Select(
            label="Cells", options={
                "Show all": "all", "Only selected": "include",
                "Hide selected": "exclude"},
            value=state.cell_filter_mode, **compact_field)
        self.cell_ids = pn.widgets.TextInput(
            label="Cell IDs", value=", ".join(map(str, state.cell_ids)),
            placeholder="e.g. 10, 42", **compact_field)
        self.density_min = pn.widgets.FloatInput(
            label="Minimum", value=state.density_min, start=0,
            sizing_mode="stretch_width", min_width=0, margin=(4, 2),
            stylesheets=[_SCALAR_NUMBER_STYLES])
        self.density_max = pn.widgets.FloatInput(
            label="Maximum", value=state.density_max, start=0,
            sizing_mode="stretch_width", min_width=0, margin=(4, 2),
            stylesheets=[_SCALAR_NUMBER_STYLES])
        self.clear_filters_button = pn.widgets.Button(
            label="Clear filters", **compact_button)
        self._clip_planes = list(
            state.clip_planes or (ClipPlane(enabled=False),))
        self.clip_mode = pn.widgets.Select(
            label="Retained region", options={
                "Keep intersection (AND)": "and",
                "Keep union (OR)": "or"},
            value=state.clip_mode, **compact_field)
        self.clip_selector = pn.widgets.Select(
            label="Clip plane", options=self._clip_options(),
            value=0, **compact_field)
        clip = self._clip_planes[0]
        nx, ny, nz, _d = clip.coefficients
        self.clip_enabled = pn.widgets.Checkbox(
            label="Enable clip plane", value=bool(clip.enabled),
            sizing_mode="stretch_width", min_width=0, margin=(4, 0))
        self.clip_axis = pn.widgets.Select(
            label="Clip normal preset",
            options=["+X", "-X", "+Y", "-Y", "+Z", "-Z", "Custom"],
            value=_clip_axis_label((nx, ny, nz)), **compact_field)
        (self.clip_point_x, self.clip_point_y,
         self.clip_point_z), self.clip_point_controls = \
            _vector_controls("Clip point", clip.point)
        (self.clip_normal_x, self.clip_normal_y,
         self.clip_normal_z), self.clip_normal_controls = \
            _vector_controls("Retained-side normal", (nx, ny, nz))
        self.flip_clip_button = pn.widgets.Button(
            label="Flip retained side", **compact_button)
        self.add_clip_button = pn.widgets.Button(
            label="Add plane", **compact_button)
        self.add_clip_button.disabled = len(self._clip_planes) >= 16
        self.remove_clip_button = pn.widgets.Button(
            label="Remove plane", **compact_button)
        self.render_button = pn.widgets.Button(label="Render", color="primary")
        self.fit_button = pn.widgets.Button(label="Fit model")
        self.rendering = pn.indicators.LoadingSpinner(
            value=False, size=22, width=22, height=22)
        self.status = pn.pane.Markdown("")
        self._result = result
        self._orientation = _rendered_orientation(viewer)
        # The notebook viewport is independent of the rendered pixel grid.
        self._frame_width = VIEWPORT_WIDTH
        self._frame_height = VIEWPORT_HEIGHT
        display_width, display_height = _fit_image_size(
            result["rgb"].shape[1], result["rgb"].shape[0],
            self._frame_width, self._frame_height)
        self.image = InspectablePNG(
            image_data=_png_data_uri(result["rgb"]),
            image_width=result["rgb"].shape[1],
            image_height=result["rgb"].shape[0],
            frame_width=self._frame_width, frame_height=self._frame_height,
            display_width=display_width, display_height=display_height,
            width=self._frame_width + ORIENTATION_GUTTER,
            height=self._frame_height,
            margin=IMAGE_MARGIN,
            **_orientation_parameters(self._orientation))
        self.export_button = pn.widgets.FileDownload(
            callback=self._download_current_png,
            filename="aleathor-3d.png", label="Save PNG",
            color="primary", width=CONTROL_WIDTH)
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
        self.add_clip_button.on_click(self._add_clip)
        self.remove_clip_button.on_click(self._remove_clip)
        self.clear_filters_button.on_click(self._clear_filters)
        self._clip_selector_watcher = self.clip_selector.param.watch(
            self._select_clip, "value")
        self._clip_axis_watcher = self.clip_axis.param.watch(
            self._set_clip_axis, "value")
        camera_controls = pn.Column(
            self.eye_controls, self.target_controls, self.up_controls,
            self.fov, margin=0, sizing_mode="stretch_width", min_width=0)
        image_controls = pn.Column(
            self.width, self.height, self.aa_samples,
            margin=0, sizing_mode="stretch_width", min_width=0)
        clip_controls = pn.Column(
            self.clip_mode, self.clip_selector,
            pn.Row(self.add_clip_button, self.remove_clip_button,
                   sizing_mode="stretch_width", min_width=0, margin=0,
                   styles={"gap": "4px"}),
            self.clip_enabled, self.clip_axis,
            self.clip_point_controls, self.clip_normal_controls,
            self.flip_clip_button,
            pn.pane.Markdown(
                "AND keeps points inside every enabled plane; OR keeps points "
                "inside at least one.", margin=(4, 0)),
            margin=0, sizing_mode="stretch_width", min_width=0)
        filter_controls = pn.Column(
            self.material_filter_mode, self.material_ids,
            self.cell_filter_mode, self.cell_ids,
            pn.pane.Markdown("**Density magnitude**", margin=(5, 0, 0, 0)),
            pn.Row(self.density_min, self.density_max, margin=0,
                   sizing_mode="stretch_width", min_width=0),
            self.clear_filters_button,
            pn.pane.Markdown(
                "Lists use resolved IDs. Density bounds are inclusive and use "
                "each cell's configured unit. Hidden cells do not cast shadows.",
                margin=(4, 0)),
            margin=0, sizing_mode="stretch_width", min_width=0)
        self.controls = pn.Accordion(
            ("Camera", camera_controls),
            ("Image", image_controls),
            ("Visibility filters", filter_controls),
            ("Clipping", clip_controls),
            active=[0], toggle=True, width=CONTROL_WIDTH,
            css_classes=["aleathor-3d-controls"])
        self.sidebar = pn.WidgetBox(
            "### 3D viewer", self.controls,
            pn.Row(self.fit_button, self.render_button),
            self.export_button,
            self.rendering,
            self.status, width=SIDEBAR_WIDTH, min_width=SIDEBAR_WIDTH,
            max_width=SIDEBAR_WIDTH, sizing_mode="fixed")
        self.viewport = pn.Column(
            self.image, self.inspection, self.legend_title, self.legend,
            sizing_mode="stretch_width", min_width=0)
        self._root_class = f"aleathor-3d-{uuid4().hex}"
        self._capability_probe = self.context.attach(f".{self._root_class}")
        if self._capability_probe is not None:
            self.sidebar.append(self._capability_probe)
        self._layout = pn.Row(
            self.sidebar, self.viewport,
            sizing_mode="stretch_width", css_classes=[self._root_class])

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
        self._store_clip(int(self.clip_selector.value))
        state.clip_planes = tuple(self._clip_planes)
        state.clip_mode = str(self.clip_mode.value)
        state.material_filter_mode = str(self.material_filter_mode.value)
        state.material_ids = self._parse_ids(
            self.material_ids.value, "Material IDs")
        state.cell_filter_mode = str(self.cell_filter_mode.value)
        state.cell_ids = self._parse_ids(self.cell_ids.value, "Cell IDs")
        state.density_min = self.density_min.value
        state.density_max = self.density_max.value

    @staticmethod
    def _parse_ids(text, label):
        tokens = str(text).replace(",", " ").split()
        try:
            values = tuple(sorted({int(token) for token in tokens}))
        except ValueError as error:
            raise ValueError(f"{label} must be comma- or space-separated integers") from error
        return values

    def _clip_options(self):
        return {f"Plane {index + 1}": index
                for index in range(len(self._clip_planes))}

    def _store_clip(self, index):
        if not 0 <= index < len(self._clip_planes):
            return
        self._clip_planes[index] = ClipPlane(
            point=self._vector_value("clip_point"),
            normal=self._vector_value("clip_normal"),
            enabled=bool(self.clip_enabled.value))

    def _load_clip(self, index):
        clip = self._clip_planes[index]
        nx, ny, nz, _ = clip.coefficients
        self.clip_enabled.value = clip.enabled
        self._set_vector("clip_point", clip.point)
        self._set_vector("clip_normal", (nx, ny, nz))
        self.clip_axis.value = _clip_axis_label((nx, ny, nz))

    def _select_clip(self, event):
        if event.old is not None:
            self._store_clip(int(event.old))
        self._load_clip(int(event.new))

    def _add_clip(self, _event=None):
        if len(self._clip_planes) >= 16:
            self.status.object = "**Clipping:** at most 16 planes are supported."
            return
        self._store_clip(int(self.clip_selector.value))
        self._clip_planes.append(ClipPlane())
        self.add_clip_button.disabled = len(self._clip_planes) >= 16
        self.clip_selector.options = self._clip_options()
        self.clip_selector.value = len(self._clip_planes) - 1

    def _remove_clip(self, _event=None):
        index = int(self.clip_selector.value)
        if len(self._clip_planes) == 1:
            self._clip_planes[0] = ClipPlane(enabled=False)
            self._load_clip(0)
            return
        self._clip_planes.pop(index)
        self.add_clip_button.disabled = False
        self.clip_selector.options = self._clip_options()
        self.clip_selector.value = min(index, len(self._clip_planes) - 1)

    def _clear_filters(self, _event=None):
        self.material_filter_mode.value = "all"
        self.cell_filter_mode.value = "all"
        self.material_ids.value = ""
        self.cell_ids.value = ""
        self.density_min.value = None
        self.density_max.value = None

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
            self.status.object = ""
            self.set_result(self.viewer.render())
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
        self._result = result
        self.image.image_data = _png_data_uri(result["rgb"])
        display_width, display_height = _fit_image_size(
            width, height, self._frame_width, self._frame_height)
        self.image.param.update(
            image_width=int(width), image_height=int(height),
            display_width=display_width, display_height=display_height)
        self._orientation = _rendered_orientation(self.viewer)
        self.image.param.update(**_orientation_parameters(self._orientation))
        self.inspection.object = "Click the image to inspect a rendered point."
        self._update_legend(result)
        cell_ids = result.get("cell_ids")
        if cell_ids is not None and not (cell_ids >= 0).any():
            self.status.object = (
                "No visible geometry. Filters or clipping may hide the model.")

    def _download_current_png(self):
        """Build a browser download from the frame currently shown."""
        if self._result is None:
            raise RuntimeError("render the viewer before exporting a PNG")
        return _png_buffer(self._result["rgb"], self._orientation)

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
        self.clip_selector.param.unwatch(self._clip_selector_watcher)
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
