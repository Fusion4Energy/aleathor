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
    method: str = 'curves',
) -> List[Dict[str, Any]]:
    """Find label positions for surfaces visible in a grid slice.

    Labels are filtered against the rendered cell or material boundary grid,
    using the grid's recorded universe-depth selection, so analytical curves
    hidden by CSG do not receive labels. Pass
    ``boundary_by=None`` to inspect unfiltered analytical curves.

    Args:
        model: The Model (used to access the underlying system).
        grid_result: Dict returned by ``model.slice.grid()``.
        margin: Minimum distance (in pixels) from grid edge for labels.
        boundary_by: ``'cell'`` (default), ``'material'``, or ``None`` for
            unfiltered analytical-curve labels.
        method: ``'curves'`` (default) intersects each surface with the slice
            plane analytically and keeps candidates that coincide with a
            rendered boundary — cheap, and the natural choice while panning a
            viewer for ordinary models. ``'sparse'`` samples a bounded number
            of rendered transition edges and attributes each with an exact
            bidirectional short trace. It does not materialize all analytical
            curves or a viewport-wide ray cache. ``'boundary'`` instead traces
            every rendered transition to
            the surface that produced it, which costs a pass comparable to the
            slice render but labels only genuine boundaries, handles surfaces
            that have no analytical curve representation, and labels each
            connected arc of a surface separately. ``'boundary'`` requires a
            ``boundary_by`` grid, and deliberately leaves transitions into
            undefined space unlabelled: those are coverage gaps rather than
            attributable boundaries, so a model whose outermost surface faces
            void gets no label there. An explicit ``universe_depth`` recorded
            on the grid also selects this depth-aware path, even when
            ``method='curves'`` was requested.

    Returns:
        List of dicts, each with:
            'id': surface ID
            'px': horizontal pixel coordinate
            'py': vertical pixel coordinate
        ``method='boundary'`` adds ``'edge_count'``, the number of grid edges
        in the labelled arc. ``method='sparse'`` reports its bounded sampled
        support estimate in the same field.
    """
    nu, nv, origin, normal, up, u_min, u_max, v_min, v_max = \
        _extract_slice_params(grid_result)
    if boundary_by not in ('cell', 'material', None):
        raise ValueError("boundary_by must be 'cell', 'material', or None")
    if method not in ('curves', 'sparse', 'boundary'):
        raise ValueError("method must be 'curves', 'sparse', or 'boundary'")
    model._ensure_sys()

    # A grid is immutable query evidence for this helper.  Keep compact native
    # label results on that grid so presentation-only toggles and font changes
    # do not repeat expensive provenance rays.  Copies keep callers from
    # mutating the cached dictionaries through the returned list.
    label_cache = grid_result.setdefault('_surface_label_cache', {})

    def cached(cache_key, compute):
        stored = label_cache.get(cache_key)
        if stored is not None:
            return [dict(label) for label in stored]
        labels = compute()
        label_cache[cache_key] = tuple(dict(label) for label in labels)
        return labels

    # Whole-plant decks can expose tens of thousands of analytical curves in
    # one viewport.  C-Model, for example, produces about 90k curves for its
    # standard z=60 view and needs hundreds of MiB of transient storage.  The
    # bounded changed-edge path is also appropriate when an exhaustive map was
    # explicitly selected on such a system: interactive UI actions must not be
    # able to exhaust the notebook kernel.  Unfiltered analytical inspection
    # remains explicitly analytical because it has no rendered boundary field.
    large_model_surface_limit = 50_000
    if (boundary_by is not None and
            (method == 'sparse' or
             model._sys.surface_count > large_model_surface_limit)):
        # Each sparse probe is an exact hierarchy-aware provenance query. On
        # The bounded sparse pass is a label-placement sampling budget, never
        # a geometry-cleanliness claim.  Keep enough probes to represent a
        # heterogeneous viewport; cold trace setup is the remaining C-Model
        # bottleneck, not the final probe count.
        sparse_max_queries = 128
        sparse_max_labels = 256
        cache_key = ('sparse', boundary_by, int(margin),
                     int(grid_result.get('universe_depth', -1)),
                     sparse_max_queries, sparse_max_labels)
        return cached(
            cache_key,
            lambda: model._sys.find_surface_labels_sparse_on_grid(
                origin, normal, up, u_min, u_max, v_min, v_max,
                nu, nv, grid_result[f'{boundary_by}_ids'],
                margin=margin, boundary_by=boundary_by,
                universe_depth=grid_result.get('universe_depth', -1),
                max_queries=sparse_max_queries, max_labels=sparse_max_labels,
            ),
        )

    if method == 'sparse':
        raise ValueError(
            "method='sparse' derives labels from rendered transitions "
            "and needs boundary_by='cell' or 'material'")

    # The fast analytical verifier currently receives leaf event identities.
    # For an explicitly projected hierarchy depth those are not the rendered
    # identities, so use the depth-aware provenance map rather than risk
    # attributing a label to an innermost-only crossing.
    if method == 'curves' and grid_result.get('universe_depth', -1) != -1:
        method = 'boundary'

    if method == 'boundary':
        if boundary_by is None:
            raise ValueError(
                "method='boundary' derives labels from rendered transitions "
                "and needs boundary_by='cell' or 'material'")
        cache_key = ('boundary', boundary_by, int(margin),
                     int(grid_result.get('universe_depth', -1)))
        return cached(
            cache_key,
            lambda: model._sys.find_surface_labels_on_boundary_map(
                origin, normal, up, u_min, u_max, v_min, v_max,
                nu, nv, grid_result[f'{boundary_by}_ids'],
                margin=margin, boundary_by=boundary_by,
                universe_depth=grid_result.get('universe_depth', -1),
            ),
        )

    # The rendered grid is handed to the native search rather than used to
    # filter its results afterwards: visibility then constrains which point on
    # a curve is chosen, instead of rejecting the single analytical candidate
    # the search would otherwise return.
    boundary_ids = None if boundary_by is None else grid_result[f'{boundary_by}_ids']
    cache_key = ('curves', boundary_by, int(margin),
                 int(grid_result.get('universe_depth', -1)))
    return cached(
        cache_key,
        lambda: model._sys.find_surface_label_positions(
            origin, normal, up, u_min, u_max, v_min, v_max,
            nu, nv, margin, boundary_ids=boundary_ids,
            boundary_by=(boundary_by or 'cell'),
        ),
    )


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
    2 = undefined).  A ``-1`` means that bounded refinement left the pixel
    inconclusive; it must not be interpreted as a geometry gap.  If error
    data is not available, every pixel is reported as OK (0).

    Args:
        model: The Model (unused currently, reserved for future use).
        grid_result: Dict returned by ``model.slice.grid()`` with error_mode="fast".
        universe_depth: Passed through if re-querying is needed (not used
            currently — the errors are taken from the grid_result directly).

    Returns:
        Flat list of ints, one per pixel, same length as grid_result['cell_ids'].
    """
    if 'errors' in grid_result:
        errors = list(grid_result['errors'])
        if 'provisional_mask' in grid_result:
            provisional = grid_result['provisional_mask']
            if len(provisional) != len(errors):
                raise ValueError("provisional_mask must match the error grid size")
            errors = [-1 if provisional[i] else error
                      for i, error in enumerate(errors)]
        return errors

    # No error data — return all-OK
    n = len(grid_result['cell_ids'])
    return [0] * n
