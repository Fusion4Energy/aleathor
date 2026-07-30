# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Pure presentation filtering for committed viewer results."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...config import FilterConfig


def apply_filter(result, configuration: FilterConfig, grid):
    """Mask a cached result without scheduling geometry sampling."""
    if not configuration.ids:
        return result
    key = {
        "Cell": "cell_ids",
        "Material": "material_ids",
        "Universe": "universe_ids",
    }[configuration.category]
    identifiers = np.asarray(grid[key]).reshape(result.image_rgba.shape[:2])
    keep = np.isin(identifiers, configuration.ids)
    if configuration.action == "Exclude":
        keep = ~keep
    image = result.image_rgba.copy()
    image[..., 3] = np.where(keep, image[..., 3], 0)
    return replace(result, image_rgba=image)
