# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Convert render and inspection values into Bokeh-ready presentation data.

Functions here are pure transformations: RGBA image packing, glyph source
columns, labels, and human-readable status text.  They must not import Panel,
create widgets, mutate sessions, or call the model.  Put a reusable formatting
or source-shaping rule here so it can be tested without a browser document.
"""

from __future__ import annotations

from html import escape
from typing import Tuple

import numpy as np

from ..colors import CONTINUOUS_COLOR_STOPS, is_continuous_color_by, normalize_color_by
from ..plane import SlicePlane


LEGEND_PAGE_SIZE = 50


def color_legend_view(result, search: str = "", page: int = 0,
                      page_size: int = LEGEND_PAGE_SIZE):
    """Return bounded, browser-ready legend data for one rendered image.

    Search is deliberately exact-ID lookup. It operates solely on the sampled
    render legend, so inspecting a large cell-coloured slice cannot trigger a
    model query or another render.
    """
    color_by = normalize_color_by(getattr(result, "color_by", "material"))
    if is_continuous_color_by(color_by):
        return {
            "kind": "continuous", "title": color_by.title(),
            "html": _continuous_legend_html(result.legend, color_by),
            "total": 0, "page": 0, "pages": 0,
        }
    entries = list(result.legend)
    query = search.strip()
    if query:
        try:
            value = int(query)
        except ValueError:
            entries = []
        else:
            entries = [entry for entry in entries if int(entry.value) == value]
    total = len(entries)
    page_size = max(1, int(page_size))
    pages = max(1, (total + page_size - 1) // page_size)
    page = min(max(0, int(page)), pages - 1)
    shown = entries[page * page_size:(page + 1) * page_size]
    return {
        "kind": "categorical", "title": "{} colors".format(color_by.title()),
        "html": _categorical_legend_html(shown, color_by, query),
        "total": total, "page": page, "pages": pages,
    }


def _categorical_legend_html(entries, color_by: str, query: str) -> str:
    if not entries:
        message = "No matching ID is visible in this slice." if query else "No categories are visible in this slice."
        return '<div class="aleathor-panel-legend-empty">{}</div>'.format(escape(message))
    rows = []
    for entry in entries:
        red, green, blue, alpha = (int(value) for value in entry.color)
        label = _category_label(color_by, int(entry.value))
        rows.append(
            '<div class="aleathor-panel-legend-entry">'
            '<span class="aleathor-panel-legend-swatch" style="background:rgba({},{},{},{:.6g})"></span>'
            '<span>{}</span></div>'.format(red, green, blue, alpha / 255.0, escape(label)))
    return '<div class="aleathor-panel-legend-list">{}</div>'.format("".join(rows))


def _continuous_legend_html(entries, color_by: str) -> str:
    if not entries:
        return '<div class="aleathor-panel-legend-empty">No finite values in this slice.</div>'
    colors = ", ".join("rgb({},{},{})".format(*stop) for stop in CONTINUOUS_COLOR_STOPS)
    values = [entry.label for entry in entries]
    if len(values) == 1:
        endpoints = '<span>{}</span>'.format(escape(values[0]))
    else:
        endpoints = '<span>{}</span><span>{}</span>'.format(escape(values[0]), escape(values[-1]))
    return (
        '<div class="aleathor-panel-colorbar" aria-label="{} color scale">'
        '<div class="aleathor-panel-colorbar-gradient" style="background:linear-gradient(to right,{})"></div>'
        '<div class="aleathor-panel-colorbar-endpoints">{}</div></div>'
    ).format(escape(color_by.title()), colors, endpoints)


def _category_label(color_by: str, value: int) -> str:
    if value < 0:
        return "Void"
    prefix = {"material": "M", "cell": "C", "universe": "U"}[color_by]
    return "{}{}".format(prefix, value)


def image_data(result):
    x0, x1, y0, y1 = result.extent
    array = np.array(result.image_rgba, dtype=np.uint8, copy=True, order="C")
    image = array.view(dtype=np.uint32).reshape(array.shape[:2])
    return {"image": [image], "x": [x0], "y": [y0], "dw": [x1 - x0], "dh": [y1 - y0]}


def contour_data(result):
    segments = result.contour_segments or []
    return {
        "x0": [start[0] for start, _end in segments],
        "y0": [start[1] for start, _end in segments],
        "x1": [end[0] for _start, end in segments],
        "y1": [end[1] for _start, end in segments],
    }


def validation_data(result):
    rectangles = result.validation_intervals or []
    return {
        "left": [item[0] for item in rectangles], "right": [item[1] for item in rectangles],
        "bottom": [item[2] for item in rectangles], "top": [item[3] for item in rectangles],
    }


def label_data(result, kind=None):
    labels = result.labels or []
    if kind is None:
        labels = [item for item in labels if item.get("kind") != "surface"]
    else:
        labels = [item for item in labels if item.get("kind") == kind]
    return {"x": [item["x"] for item in labels], "y": [item["y"] for item in labels],
            "text": [item["text"] for item in labels]}


def axis_labels(plane: SlicePlane) -> Tuple[str, str]:
    labels = {"z": ("X", "Y"), "y": ("X", "Z"), "x": ("Y", "Z")}
    return labels.get(plane.axis, ("U", "V"))


def status_text(result) -> str:
    width, height = result.stats.resolution
    u0, u1, v0, v1 = result.extent
    return "Viewport U {} × V {} · render {} × {} · {:.3f} s".format(
        u1 - u0, v1 - v0, width, height, result.stats.elapsed_s)


def selection_text(info, color_mapper=None) -> str:
    cell = info.get("cell")
    if cell is None:
        return "**Point:** `{}`  \n**Result:** undefined".format(info["point"])
    path = " → ".join("C{}".format(entry["id"]) for entry in info.get("path", ()))
    density_unit = cell.get("density_unit", "g/cm3").replace("g/cm3", "g/cm³")
    rows = [
        "**Point:** `({:.3f}, {:.3f}, {:.3f})`".format(info["point"][0], info["point"][1], info["point"][2]),
        "**Cell:** {} `{}`".format(_selection_swatch(color_mapper, "cell", cell["id"]), cell["id"]),
        "**Material:** {} `{}`".format(
            _selection_swatch(color_mapper, "material", cell["material"]), cell["material"]),
        "**Density:** `{} {}`".format(cell["density"], density_unit),
        "**Universe:** {} `{}`".format(
            _selection_swatch(color_mapper, "universe", cell["universe"]), cell["universe"]),
    ]
    if cell.get("name"):
        rows.append("**Name:** `{}`".format(cell["name"]))
    overlaps = info.get("overlaps", ())
    if overlaps:
        rows.append("**Overlap:** " + "; ".join(
            "depth {}: cells {}".format(
                overlap["depth"], ", ".join(str(item["id"]) for item in overlap["cells"]))
            for overlap in overlaps))
    lattices = info.get("lattices", ())
    if lattices:
        rows.append("**Lattice:** " + " → ".join(_lattice_text(item) for item in lattices))
    if path:
        rows.append("**Path:** {}".format(path))
    return "  \n".join(rows)


def _selection_swatch(color_mapper, category: str, identifier: int) -> str:
    """Return a compact swatch that exactly matches the slice colour registry."""
    if color_mapper is None:
        return ""
    red, green, blue, alpha = (int(value) for value in color_mapper.color_for(category, int(identifier)))
    return (
        '<span style="display:inline-block;width:.8em;height:.8em;vertical-align:-.08em;'
        'margin-right:.2em;border:1px solid #64748b;background:rgba({},{},{},{:.6g});"></span>'
    ).format(red, green, blue, alpha / 255.0)


def _lattice_text(lattice) -> str:
    # The currently exposed volume-path element coordinates are not reliable
    # for every imported lattice (notably repeated E-lite placements). Keep
    # the verified container/fill relationship visible without implying that
    # the selected placement has been identified.
    return "C{} · {} · U{}".format(
        lattice["cell"], lattice["type"], lattice["fill_universe"])


def basis_text(plane: SlicePlane) -> str:
    """Format origin and unit U/V/N vector endpoints for the plane controls."""
    if plane.origin is None or plane.normal is None:
        raise ValueError("basis display requires an arbitrary plane")
    origin = tuple(float(value) for value in plane.origin)
    normal = np.asarray(plane.normal, dtype=float)
    normal_length = np.linalg.norm(normal)
    if normal_length <= 1e-15:
        raise ValueError("normal vector cannot have zero length")
    u_end = plane.to_world(1.0, 0.0)
    v_end = plane.to_world(0.0, 1.0)
    n_end = tuple(origin[index] + normal[index] / normal_length for index in range(3))
    return (
        "Origin = `{}`  \n"
        "U: `{}` → `{}`  \n"
        "V: `{}` → `{}`  \n"
        "N: `{}` → `{}`".format(
            _format_vector(origin), _format_vector(origin), _format_vector(u_end),
            _format_vector(origin), _format_vector(v_end),
            _format_vector(origin), _format_vector(n_end)))


def catalog_detail(kind: str, item, color_mapper) -> str:
    """Format one on-demand catalogue item using portable MCNP-style text."""
    if kind == "cell":
        color = _color_swatch(color_mapper._color_for("cell", int(item.id)))
        density_unit = item.density_unit.replace("g/cm3", "g/cm³")
        rows = [
            "### Cell {}".format(item.id), "**Color:** {}".format(color),
            "**Material:** `{}`".format(item.material),
            "**Density:** `{} {}`".format(item.density, density_unit),
            "**Universe:** `{}`".format(item.universe),
            "**Fill:** `{}`".format(item.fill if item.fill is not None else "none"),
            "**Bounding box:** `{}`".format(_format_bounds(item.bounds)),
        ]
        if item.name:
            rows.append("**Name:** `{}`".format(item.name))
        rows.append("**Definition (MCNP):**  \n```text\n{}\n```".format(_mcnp_cell_card(item)))
        return "  \n".join(rows)
    if kind == "material":
        color = _color_swatch(color_mapper._color_for("material", int(item.id)))
        rows = ["### Material {}".format(item.id), "**Color:** {}".format(color)]
        if item.name:
            rows.append("**Name:** `{}`".format(item.name))
        if item.density is not None:
            rows.append("**Density:** `{}`".format(item.density))
        fraction_kind = "Weight" if item.weight_fractions else "Atom"
        rows.extend(("**Composition ({} %):**".format(fraction_kind),
                     _material_composition_table(item)))
        return "  \n".join(rows)
    if kind == "surface":
        return "  \n".join((
            "### Surface {}".format(item.id),
            "**Definition (MCNP):**  \n```text\n{}\n```".format(_mcnp_surface_card(item)),
        ))
    raise ValueError("unknown catalogue kind: {}".format(kind))


def _format_vector(vector):
    return "(" + ", ".join("{:.3g}".format(float(value)) for value in vector) + ")"


def _color_swatch(rgba) -> str:
    red, green, blue, alpha = (int(value) for value in rgba)
    return (
        '<span style="display:inline-block;width:1em;height:1em;vertical-align:-0.15em;'
        'border:1px solid #64748b;background:rgba({},{},{},{});"></span> `{}`'
    ).format(red, green, blue, alpha / 255.0, "#{:02X}{:02X}{:02X}".format(red, green, blue))


def _mcnp_cell_card(cell) -> str:
    density = -abs(float(cell.density)) if cell.density_unit == "g/cm3" else abs(float(cell.density))
    fields = [str(cell.id), str(cell.material)]
    if cell.material:
        fields.append("{:.8g}".format(density))
    fields.append(cell.expr(style="mcnp"))
    if cell.universe:
        fields.append("u={}".format(cell.universe))
    if cell.fill is not None:
        fields.append("fill={}".format(cell.fill))
    if float(cell.importance) != 1.0:
        fields.append("imp:n={:.8g}".format(cell.importance))
    return " ".join(fields)


def _format_bounds(bounds) -> str:
    xmin, xmax, ymin, ymax, zmin, zmax = (float(value) for value in bounds)
    return "x=[{:.6g}, {:.6g}], y=[{:.6g}, {:.6g}], z=[{:.6g}, {:.6g}]".format(
        xmin, xmax, ymin, ymax, zmin, zmax)


def _mcnp_surface_card(surface) -> str:
    surface_type = surface._get_type()
    parameters = " ".join("{:.8g}".format(float(value)) for value in surface._get_params())
    return "{} {}{}".format(surface.id, surface_type, " " + parameters if parameters else "")


def _material_composition_table(material) -> str:
    entries = []
    for nuclide in material.nuclides:
        label = str(nuclide["zaid"]) + "." + (nuclide.get("library") or "")
        entries.append((label, float(nuclide["fraction"]) * 100.0))
    for element in material.elements:
        label = "Element Z={}{}".format(int(element["Z"]), element.get("library") or "")
        entries.append((label, float(element["fraction"]) * 100.0))
    if not entries:
        return "No nuclides defined."
    rows = ["| Nuclide | Percentage |", "| --- | ---: |"]
    rows.extend("| `{}` | `{:.5e}%` |".format(label, fraction) for label, fraction in entries)
    return "\n".join(rows)
