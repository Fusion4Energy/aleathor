# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Apply Panel's presentation-only ID filter to an already rendered image.

The filter reads identifier arrays from the cached grid and changes only image
alpha.  It must not request another geometry sample, modify the grid, or alter
the committed render configuration.  Keeping this operation pure lets a
session change filters immediately and reuse the expensive render result.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..config import FilterConfig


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
