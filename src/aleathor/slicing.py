# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""DRY helpers for slice parameter extraction, label positioning, and overlap checking.

These functions extract a uniform (nu, nv, origin, normal, up, bounds) tuple
from grid result dicts returned by ``model.slice.grid()``. Three public
functions delegate here:

- find_label_positions
- find_surface_label_positions
- check_grid_overlaps

Model methods with the same names forward to this module via lazy imports.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Model


# =========================================================================
# Slice parameter extraction (DRY helper)
# =========================================================================

def _extract_slice_params(grid_result: Dict[str, Any]) -> Tuple:
    """Extract uniform slice parameters from a grid result dict.

    Returns:
        (nu, nv, origin, normal, up, u_min, u_max, v_min, v_max)

    The mapping depends on which keys are present:
        Z-slice (nx, ny)  -> nu=nx, nv=ny, normal=(0,0,1), up=(0,1,0)
        Y-slice (nx, nz)  -> nu=nx, nv=nz, normal=(0,1,0), up=(0,0,1)
        X-slice (ny, nz)  -> nu=ny, nv=nz, normal=(1,0,0), up=(0,0,1)
        Arbitrary (nu, nv) -> direct extraction
    """
    if 'nx' in grid_result and 'ny' in grid_result:
        # Z-slice
        nu = grid_result['nx']
        nv = grid_result['ny']
        u_min = grid_result['x_min']
        u_max = grid_result['x_max']
        v_min = grid_result['y_min']
        v_max = grid_result['y_max']
        origin = grid_result.get('origin', (0, 0, 0))
        normal = grid_result.get('normal', (0, 0, 1))
        up = grid_result.get('up', (0, 1, 0))
    elif 'nx' in grid_result and 'nz' in grid_result:
        # Y-slice
        nu = grid_result['nx']
        nv = grid_result['nz']
        u_min = grid_result['x_min']
        u_max = grid_result['x_max']
        v_min = grid_result['z_min']
        v_max = grid_result['z_max']
        origin = grid_result.get('origin', (0, 0, 0))
        normal = grid_result.get('normal', (0, -1, 0))
        up = grid_result.get('up', (0, 0, 1))
    elif 'ny' in grid_result and 'nz' in grid_result:
        # X-slice
        nu = grid_result['ny']
        nv = grid_result['nz']
        u_min = grid_result['y_min']
        u_max = grid_result['y_max']
        v_min = grid_result['z_min']
        v_max = grid_result['z_max']
        origin = grid_result.get('origin', (0, 0, 0))
        normal = grid_result.get('normal', (1, 0, 0))
        up = grid_result.get('up', (0, 0, 1))
    elif 'nu' in grid_result and 'nv' in grid_result:
        # Arbitrary plane
        nu = grid_result['nu']
        nv = grid_result['nv']
        u_min = grid_result['u_min']
        u_max = grid_result['u_max']
        v_min = grid_result['v_min']
        v_max = grid_result['v_max']
        origin = grid_result.get('origin', (0, 0, 0))
        normal = grid_result.get('normal', (0, 0, 1))
        up = grid_result.get('up', (0, 1, 0))
    else:
        raise ValueError(
            "Cannot determine slice type from grid result keys: "
            f"{sorted(grid_result.keys())}"
        )

    return (nu, nv, origin, normal, up, u_min, u_max, v_min, v_max)


# =========================================================================
# Label positioning
# =========================================================================

def find_label_positions(
    model: 'Model',
    grid_result: Dict[str, Any],
    min_pixels: int = 100,
    label_by: str = 'cell',
) -> List[Dict[str, Any]]:
    """Find optimal label positions for cell or material regions in a grid.

    Scans the grid to find connected regions of the same cell (or material),
    computes their centroids, and returns label positions for regions that
    are at least *min_pixels* large.

    Args:
        model: The Model (unused currently, reserved for future use).
        grid_result: Dict returned by ``model.slice.grid()``.
        min_pixels: Minimum pixel count for a region to get a label.
        label_by: Group labels by ``'cell'`` or ``'material'``.

    Returns:
        List of dicts, each with:
            'id': cell or material ID
            'px': horizontal pixel coordinate (column) of label center
            'py': vertical pixel coordinate (row) of label center
            'pixel_count': number of pixels in this region
    """
    nu, nv = _extract_slice_params(grid_result)[:2]
    label_by = str(label_by).strip().lower().replace('-', '_').replace(' ', '_')
    if label_by in ('cell', 'cells', 'cell_id', 'cell_ids'):
        key = 'cell_ids'
    elif label_by in ('material', 'materials', 'mat', 'material_id', 'material_ids'):
        key = 'material_ids'
    else:
        raise ValueError(f"label_by must be 'cell' or 'material', got {label_by!r}")
    ids = grid_result[key]
    model._ensure_sys()
    return model._sys.find_label_positions(ids, nu, nv, min_pixels)


def find_surface_label_positions(
    model: 'Model',
    grid_result: Dict[str, Any],
    margin: int = 20,
    boundary_by: Optional[str] = 'cell',
) -> List[Dict[str, Any]]:
    """Find label positions for surfaces visible in a grid slice.

    Labels are filtered against the rendered cell or material boundary grid,
    so analytical curves hidden by CSG do not receive labels. Pass
    ``boundary_by=None`` to inspect unfiltered analytical curves.

    Args:
        model: The Model (used to access the underlying system).
        grid_result: Dict returned by ``model.slice.grid()``.
        margin: Minimum distance (in pixels) from grid edge for labels.
        boundary_by: ``'cell'`` (default), ``'material'``, or ``None`` for
            unfiltered analytical-curve labels.

    Returns:
        List of dicts, each with:
            'id': surface ID
            'px': horizontal pixel coordinate
            'py': vertical pixel coordinate
    """
    nu, nv, origin, normal, up, u_min, u_max, v_min, v_max = \
        _extract_slice_params(grid_result)
    if boundary_by not in ('cell', 'material', None):
        raise ValueError("boundary_by must be 'cell', 'material', or None")
    model._ensure_sys()
    labels = model._sys.find_surface_label_positions(
        origin, normal, up, u_min, u_max, v_min, v_max,
        nu, nv, margin, boundary_ids=None,
        boundary_by=(boundary_by or 'cell'),
    )
    if boundary_by is None:
        return labels

    boundary_ids = grid_result[f'{boundary_by}_ids']
    return [label for label in labels
            if _label_touches_grid_boundary(
                boundary_ids, nu, nv, label['px'], label['py'])]


def _label_touches_grid_boundary(ids, width: int, height: int,
                                 px: int, py: int, radius: int = 2) -> bool:
    """Return whether a label candidate lies beside a rendered boundary.

    Surface-label candidates are analytical positions, while the slice grid is
    sampled at pixel centres.  Inspecting a small neighbourhood accounts for
    that half-pixel offset and excludes analytical curves that CSG hides.
    """
    values = set()
    for y in range(max(0, py - radius), min(height, py + radius + 1)):
        row = y * width
        for x in range(max(0, px - radius), min(width, px + radius + 1)):
            values.add(int(ids[row + x]))
            if len(values) > 1:
                return True
    return False


# =========================================================================
# Overlap checking
# =========================================================================

def check_grid_overlaps(
    model: 'Model',
    grid_result: Dict[str, Any],
    universe_depth: int = -1,
) -> List[int]:
    """Return per-pixel error flags from a grid result.

    If the grid was computed with ``error_mode="fast"``, the returned list
    contains the error flag for each pixel (0 = OK, 1 = overlap,
    2 = undefined).  If error data is not available, every pixel is reported
    as OK (0).

    Args:
        model: The Model (unused currently, reserved for future use).
        grid_result: Dict returned by ``model.slice.grid()`` with error_mode="fast".
        universe_depth: Passed through if re-querying is needed (not used
            currently — the errors are taken from the grid_result directly).

    Returns:
        Flat list of ints, one per pixel, same length as grid_result['cell_ids'].
    """
    if 'errors' in grid_result:
        return list(grid_result['errors'])

    # No error data — return all-OK
    n = len(grid_result['cell_ids'])
    return [0] * n
