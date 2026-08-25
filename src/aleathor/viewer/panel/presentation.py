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


def diagnostic_data(report, grid, *, tile_size=(16, 16),
                    deep_report=None, deep_grid=None):
    data = _diagnostic_data_single(report, grid, tile_size=tile_size, scope="viewport")
    if deep_report is None or deep_grid is None:
        return data
    deep = _diagnostic_data_single(deep_report, deep_grid, tile_size=tile_size, scope="deep")
    for key in data["markers"]:
        data["markers"][key].extend(deep["markers"][key])
    for key in data["provisional"]:
        data["provisional"][key].extend(deep["provisional"][key])
    return data


def critical_finding_data(report):
    """Return selectable hollow-marker data for critical boundary findings."""
    data = {"x": [], "y": [], "color": [], "label": [],
            "finding_index": [], "support_count": []}
    if report is None:
        return data
    colors = {
        "overlap": "#ff3d3d",
        "gap": "#ff9800",
        "transition": "#29b6f6",
        "inconclusive": "#ffd54f",
    }
    findings = report.get("critical_findings", ())
    support = {}
    for finding in findings:
        identity = critical_finding_identity(finding)
        support[identity] = support.get(identity, 0) + 1
    for index, finding in enumerate(findings):
        uv = finding.get("uv")
        if uv is None or len(uv) != 2:
            continue
        category = str(finding.get("category", "inconclusive"))
        subtype = str(finding.get("subtype", finding.get("kind", "finding")))
        data["x"].append(float(uv[0]))
        data["y"].append(float(uv[1]))
        data["color"].append(colors.get(category, "#ffd54f"))
        count = support[critical_finding_identity(finding)]
        data["label"].append("{} · {} · U{} · C{} → C{} · S{}{}".format(
            category, subtype, finding.get("universe_id", "?"),
            finding.get("current_cell_id", "?"),
            finding.get("after_cell_id", "?"),
            finding.get("source_surface_id",
                        finding.get("primary_surface_id", "?")),
            " · {} exact witnesses".format(count) if count > 1 else ""))
        data["finding_index"].append(index)
        data["support_count"].append(count)
    return data


def critical_finding_identity(finding):
    """Return a non-geometric identity key safe for repeated-witness grouping."""
    return tuple(finding.get(name) for name in (
        "category", "subtype", "kind", "universe_id", "current_cell_id",
        "after_cell_id", "primary_surface_id", "source_surface_id",
        "connecting_surface_id", "source_occurrence_key",
        "source_universe_occurrence_key"))


def _diagnostic_data_single(report, grid, *, tile_size=(16, 16), scope="viewport"):
    """Return compact Bokeh sources for bounded diagnostic overlays.

    Components are represented by their independently-confirmed witness point.
    Provisional pixels are coalesced to tile rectangles so an incomplete budget
    is visible without creating a million-glyph overlay.
    """
    empty = {
        "markers": {"x": [], "y": [], "color": [], "label": [], "component_index": [], "scope": []},
        "provisional": {"left": [], "right": [], "bottom": [], "top": [], "scope": []},
    }
    if report is None or grid is None:
        return empty
    markers = {"x": [], "y": [], "color": [], "label": [], "component_index": [], "scope": []}
    colors = {
        ("overlap", "confirmed"): "#ff3d3d",
        ("gap", "confirmed"): "#ff9800",
    }
    for component_index, item in enumerate(report.get("components", ())):
        point = item.get("representative", {}).get("pixel")
        if point is None:
            continue
        px, py = point
        u0, u1, v0, v1, nu, nv = _grid_coordinates(grid)
        u = u0 + (float(px) + 0.5) * (u1 - u0) / nu
        v = v0 + (float(py) + 0.5) * (v1 - v0) / nv
        status = str(item.get("evidence_level", "inconclusive"))
        category = item.get("category", "gap")
        confirmed = status.startswith("confirmed")
        markers["x"].append(u)
        markers["y"].append(v)
        markers["color"].append(colors.get(
            (category, "confirmed" if confirmed else status), "#ffd54f"))
        markers["label"].append("{} · {} ({})".format(
            "confirmed" if confirmed else status, category, scope))
        markers["component_index"].append(component_index)
        markers["scope"].append(scope)

    provisional = {"left": [], "right": [], "bottom": [], "top": [], "scope": []}
    mask = np.asarray(grid.get("provisional_mask", ()), dtype=bool)
    if mask.size:
        u0, u1, v0, v1, nu, nv = _grid_coordinates(grid)
        mask = mask.reshape((nv, nu))
        tile_w, tile_h = (max(1, int(value)) for value in tile_size)
        for y0 in range(0, nv, tile_h):
            for x0 in range(0, nu, tile_w):
                y1, x1 = min(nv, y0 + tile_h), min(nu, x0 + tile_w)
                if not np.any(mask[y0:y1, x0:x1]):
                    continue
                provisional["left"].append(u0 + x0 * (u1 - u0) / nu)
                provisional["right"].append(u0 + x1 * (u1 - u0) / nu)
                provisional["bottom"].append(v0 + y0 * (v1 - v0) / nv)
                provisional["top"].append(v0 + y1 * (v1 - v0) / nv)
                provisional["scope"].append(scope)
    return {"markers": markers, "provisional": provisional}


def diagnostic_component_text(component) -> str:
    """Format one bounded component without exposing unbounded raw evidence."""
    if component is None:
        return "Click a coverage diamond or critical boundary cross to inspect its evidence."
    confirmation = component.get("confirmation", {})
    representative = component.get("representative", {})
    point = representative.get("point")
    point_text = ("({}, {}, {})".format(*( "{:.6g}".format(float(value))
                                           for value in point))
                  if point is not None else "unavailable")
    owners = component.get("owner_cell_ids", ())
    status = component.get("status", component.get("evidence_level", "inconclusive"))
    rows = [
        "**{} · {}**".format(str(status).replace("_", " "), component.get("category", "diagnostic")),
        "**Owners:** {}".format(", ".join("C{}".format(value) for value in owners) or "none"),
        "**Witness:** `{}`".format(point_text),
        "**Support:** {} pixel(s)".format(component.get("pixel_count", 0)),
    ]
    subtype = component.get("subtype")
    if subtype:
        rows.append("**Subtype:** `{}`".format(subtype))
    reason = confirmation.get("reason")
    if reason:
        rows.append("**Limit:** `{}`".format(reason.replace("_", " ")))
    scale = confirmation.get("minimum_confirmed_scale")
    if scale is not None:
        rows.append("**Proven extent scale:** `{:.6g}`".format(float(scale)))
    explanation = component.get("explanation") or {}
    cards = explanation.get("cells", ())
    if cards:
        card_text = []
        for card in cards[:4]:
            detail = "C{} · M{} · U{}".format(
                card.get("cell_id", "?"), card.get("material_id", "?"),
                card.get("universe_id", "?"))
            comment = card.get("inline_comment") or card.get("comments")
            if comment:
                detail += " · {}".format(str(comment).replace("\n", " "))
            occurrences = card.get("occurrences", ())
            if occurrences:
                labels = []
                for occurrence in occurrences[:2]:
                    key = occurrence.get("occurrence_key", 0)
                    parent = occurrence.get("parent_occurrence_key", 0)
                    label = "O{:x}".format(int(key))
                    if parent:
                        label += "/P{:x}".format(int(parent))
                    labels.append(label)
                suffix = " …" if card.get("occurrences_truncated") else ""
                detail += " · {}{}".format(", ".join(labels), suffix)
            card_text.append(detail)
        rows.append("**Source cells:** {}".format("; ".join(card_text)))
        expressions = []
        for card in cards[:2]:
            expression = card.get("csg_expression")
            if expression:
                suffix = " …" if card.get("csg_expression_truncated") else ""
                expressions.append("C{}: `{}`{}".format(
                    card.get("cell_id", "?"), expression, suffix))
        if expressions:
            rows.append("**CSG:** {}".format("; ".join(expressions)))
    shared_surfaces = explanation.get("shared_surface_ids", ())
    if shared_surfaces:
        rows.append("**Shared surfaces:** {}".format(
            ", ".join("S{}".format(surface_id) for surface_id in shared_surfaces[:12])))
    common_parents = explanation.get("common_parent_occurrence_keys", ())
    if common_parents:
        rows.append("**Shared placement parent:** {}".format(
            ", ".join("P{:x}".format(int(key)) for key in common_parents[:4])))
    return "  \n".join(rows)


def critical_finding_text(finding, *, confirmation=None) -> str:
    """Format one occurrence-aware critical boundary finding for inspection."""
    if finding is None:
        return "Click a critical boundary marker to inspect its transition evidence."
    category = str(finding.get("category", "inconclusive")).replace("_", " ")
    subtype = str(finding.get("subtype", finding.get("kind", "finding"))).replace("_", " ")
    source_surface = finding.get("source_surface_id", "?")
    primary_surface = finding.get("primary_surface_id", "?")
    rows = [
        "**{} · {}**".format(category, subtype),
        "**Universe:** U{}".format(finding.get("universe_id", "?")),
        "**Transition:** C{} → C{}".format(
            finding.get("current_cell_id", "?"),
            finding.get("after_cell_id", "unresolved")),
        "**Source / primary surface:** S{} / S{}".format(
            source_surface, primary_surface),
        "**Evidence:** `{}` · {}".format(
            finding.get("evidence_level", "inconclusive"),
            "complete" if finding.get("complete", False) else "incomplete"),
    ]
    connecting = finding.get("connecting_surface_id", -1)
    if connecting not in (-1, None):
        rows.append("**Connecting surface:** S{}".format(connecting))
    uv = finding.get("uv")
    world = finding.get("world_point")
    if uv is not None:
        rows.append("**Slice U/V:** `({:.9g}, {:.9g})`".format(
            float(uv[0]), float(uv[1])))
    if world is not None:
        rows.append("**World point:** `({:.9g}, {:.9g}, {:.9g})`".format(
            *(float(value) for value in world)))
    occurrence = finding.get("source_occurrence_key", 0)
    parent = finding.get("source_universe_occurrence_key", 0)
    if occurrence or parent:
        rows.append("**Occurrence:** O{:x} / UO{:x}".format(
            int(occurrence), int(parent)))
    owners = finding.get("owner_cell_ids", ())
    candidates = finding.get("candidate_cell_ids", ())
    if owners:
        rows.append("**After owners:** {}".format(
            ", ".join("C{}".format(value) for value in owners)))
    if candidates:
        rows.append("**Surface candidates:** {}{}".format(
            ", ".join("C{}".format(value) for value in candidates[:12]),
            " …" if len(candidates) > 12 else ""))
    matching = finding.get("matching_finding_indices", ())
    if len(matching) > 1:
        rows.append("**Repeated exact-identity witnesses:** {} (records {})".format(
            len(matching), ", ".join(str(index) for index in matching)))
    tile_sources = finding.get("tile_sources", ())
    if tile_sources:
        rows.append("**Critical tile sources:** {}".format(
            ", ".join("{} {}".format(
                str(source.get("kind", "source")).replace("_", " "),
                source.get("index", "?")) for source in tile_sources)))
    if confirmation is not None:
        same = all(confirmation.get(name) == finding.get(name) for name in (
            "kind", "universe_id", "current_cell_id", "primary_surface_id",
            "after_cell_id"))
        rows.extend([
            "---",
            "**Focused recheck:** `{}` · {} · {}".format(
                confirmation.get("kind", "inconclusive"),
                "stable" if confirmation.get("stable", False) else "unstable",
                "complete" if confirmation.get("complete", False) else "incomplete"),
            "**Matches retained classification:** {}".format("yes" if same else "no"),
            "**Recheck after owner:** C{}".format(
                confirmation.get("after_cell_id", "unresolved")),
            "**Recheck evidence:** `{}`".format(
                confirmation.get("evidence_level", "inconclusive")),
        ])
    return "  \n".join(rows)


def _grid_coordinates(grid):
    if "u_min" in grid:
        return (float(grid["u_min"]), float(grid["u_max"]),
                float(grid["v_min"]), float(grid["v_max"]),
                int(grid["nu"]), int(grid["nv"]))
    normal = tuple(grid["normal"])
    if normal == (0.0, 0.0, 1.0):
        return (float(grid["x_min"]), float(grid["x_max"]),
                float(grid["y_min"]), float(grid["y_max"]),
                int(grid["nx"]), int(grid["ny"]))
    if normal == (0.0, -1.0, 0.0):
        return (float(grid["x_min"]), float(grid["x_max"]),
                float(grid["z_min"]), float(grid["z_max"]),
                int(grid["nx"]), int(grid["nz"]))
    if normal == (1.0, 0.0, 0.0):
        return (float(grid["y_min"]), float(grid["y_max"]),
                float(grid["z_min"]), float(grid["z_max"]),
                int(grid["ny"]), int(grid["nz"]))
    raise ValueError("grid is missing slice-coordinate bounds")


def label_data(result, kind=None):
    labels = result.labels or []
    if kind is None:
        labels = [item for item in labels if item.get("kind") != "surface"]
    else:
        labels = [item for item in labels if item.get("kind") == kind]
    return {"x": [item["x"] for item in labels], "y": [item["y"] for item in labels],
            "anchor_x": [item.get("anchor_x", item["x"]) for item in labels],
            "anchor_y": [item.get("anchor_y", item["y"]) for item in labels],
            "leader": [item.get("leader", False) for item in labels],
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
    if cell.importance["neutron"] != 1.0:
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
