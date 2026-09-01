# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Visible-material legend data for native 3D frames."""

from __future__ import annotations

from html import escape

import numpy as np

from aleathor.colors import ColorMapper, DEFAULT_CATEGORICAL_PALETTE


def material_color(material_id: int,
                   color_mapper: ColorMapper = None) -> tuple[int, int, int]:
    """Return a material's base RGB color from the shared mapper."""
    if color_mapper is None:
        # Compatibility for callers of this former native-palette helper.
        # Viewer code always supplies its model's mapper.
        value = int(material_id) & 0xFFFFFFFF
        value = (((value >> 16) ^ value) * 0x45D9F3B) & 0xFFFFFFFF
        value = (((value >> 16) ^ value) * 0x45D9F3B) & 0xFFFFFFFF
        value = (value >> 16) ^ value
        return DEFAULT_CATEGORICAL_PALETTE[
            value % len(DEFAULT_CATEGORICAL_PALETTE)][:3]
    return color_mapper.color_for("material", material_id)[:3]


def visible_material_ids(result) -> list[int]:
    """Return sorted positive material IDs present in a render result."""
    values = result.get("material_ids") if result is not None else None
    if values is None:
        return []
    return [int(value) for value in np.unique(values) if value > 0]


def material_legend_html(model, material_ids, color_mapper=None) -> str:
    """Build a compact, scrollable legend for visible material IDs."""
    rows = []
    for material_id in material_ids:
        name = None
        try:
            name = model.get_material(material_id).name
        except (AttributeError, KeyError):
            pass
        label = f"M{material_id}"
        if name:
            label += f" · {name}"
        red, green, blue = material_color(material_id, color_mapper)
        rows.append(
            '<div style="display:flex;align-items:center;gap:6px;min-width:0">'
            f'<span style="width:14px;height:14px;flex:0 0 14px;border:1px solid '
            f'rgba(0,0,0,.25);background:rgb({red},{green},{blue})"></span>'
            f'<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" '
            f'title="{escape(label, quote=True)}">{escape(label)}</span></div>')
    if not rows:
        return '<span style="opacity:.7">No material is visible.</span>'
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fill,'
        'minmax(120px,1fr));gap:5px 14px;max-height:150px;overflow-y:auto;'
        'font-size:12px;padding:2px">' + "".join(rows) + "</div>")
