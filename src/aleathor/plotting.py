# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""
Matplotlib-based plotting for CSG geometry visualization.

Includes:
- Analytical curve plotting (plot_slice_curves, plot_curve)
- Grid-based filled plotting (plot_slice_filled)
- High-level plot/plot_views orchestration functions
- Cell/surface/material counting from analytical results

The ``plot`` and ``plot_views`` functions are also available as methods on
the Model class for convenience.
"""

from __future__ import annotations
from math import ceil
from typing import Optional, Tuple, Dict, Any, Set, Union, TYPE_CHECKING

from .colors import ColorMapper, model_color_mapper

if TYPE_CHECKING:
    from .model import Model

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None

try:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def _is_inline_backend() -> bool:
    """True when matplotlib is using a Jupyter inline-style backend.

    In that case the notebook auto-displays the returned Figure, so calling
    plt.show() additionally would cause a double-render.
    """
    if not HAS_MATPLOTLIB:
        return False
    backend = matplotlib.get_backend().lower()
    return 'inline' in backend or 'nbagg' in backend or 'ipympl' in backend


def _finish_own_figure(fig, own_fig: bool, save: Optional[str]) -> None:
    """Display/save a figure a plot function created itself.

    Only acts when ``own_fig`` is True (the caller did not pass their own Axes).
    On an inline backend the figure is closed so that the returned ``Figure``
    is rendered by the notebook exactly once, instead of being auto-displayed
    at cell end *and* again as the cell's return value (the "plotted twice" bug).
    """
    if save:
        fig.savefig(save, dpi=150, bbox_inches='tight')
    elif own_fig:
        if _is_inline_backend():
            plt.close(fig)
        else:
            plt.show()


def _save_slice_figure(fig, axes, save: str, resolution: Tuple[int, int]) -> None:
    """Save a slice figure without downsampling its sampled grid.

    Matplotlib rasterises ``imshow`` artists at the output DPI.  A fixed DPI
    therefore silently reduced a high-resolution slice to the size of its
    on-screen axes.  Choose an output DPI from the rendered axes dimensions so
    that every supplied grid pixel has at least one output pixel.
    """
    n_horiz, n_vert = resolution
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    figure_dpi = fig.dpi
    required_dpi = figure_dpi
    for ax in axes:
        bbox = ax.get_window_extent(renderer=renderer)
        width_inches = bbox.width / figure_dpi
        height_inches = bbox.height / figure_dpi
        if width_inches > 0:
            required_dpi = max(required_dpi, ceil(n_horiz / width_inches))
        if height_inches > 0:
            required_dpi = max(required_dpi, ceil(n_vert / height_inches))
    fig.savefig(save, dpi=required_dpi, bbox_inches='tight')


def _model_color_registry(model: 'Model') -> ColorMapper:
    """Backward-compatible name for the shared model color mapper."""
    return model_color_mapper(model)


_COLOR_BY_ALIASES = {
    'cell': 'cell',
    'cells': 'cell',
    'cell_id': 'cell',
    'cell_ids': 'cell',
    'material': 'material',
    'materials': 'material',
    'mat': 'material',
    'material_id': 'material',
    'material_ids': 'material',
    'density': 'density',
    'densities': 'density',
    'universe': 'universe',
    'universes': 'universe',
    'universe_id': 'universe',
    'universe_ids': 'universe',
    'fill': 'fill',
    'fill_universe': 'fill',
    'fill_universe_id': 'fill',
    'importance:neutron': 'importance:neutron',
    'importance:photon': 'importance:photon',
    'importance:electron': 'importance:electron',
}

_COLOR_BY_GRID_KEYS = {
    'cell': 'cell_ids',
    'material': 'material_ids',
    'density': 'densities',
    'universe': 'universe_ids',
    'fill': 'fill_universe_ids',
    'importance:neutron': 'importance_neutron',
    'importance:photon': 'importance_photon',
    'importance:electron': 'importance_electron',
}

_COLOR_BY_LABELS = {
    'cell': 'Cell ID',
    'material': 'Material ID',
    'density': 'Density',
    'universe': 'Universe ID',
    'fill': 'Fill Universe ID',
    'importance:neutron': 'Neutron Importance',
    'importance:photon': 'Photon Importance',
    'importance:electron': 'Electron Importance',
}

_CONTINUOUS_COLOR_FIELDS = {
    'density', 'importance:neutron', 'importance:photon',
    'importance:electron',
}
_CATEGORICAL_COLOR_FIELDS = {'cell', 'material', 'universe', 'fill'}


def _normalize_color_by(color_by: Optional[str]) -> str:
    """Normalize color/color-by selectors used by plotting APIs."""
    if color_by is None:
        return 'cell'

    key = str(color_by).strip().lower().replace('-', '_').replace(' ', '_')
    try:
        return _COLOR_BY_ALIASES[key]
    except KeyError as exc:
        allowed = ', '.join(sorted(set(_COLOR_BY_ALIASES.values())))
        raise ValueError(f"color_by must be one of: {allowed}; got {color_by!r}") from exc


def _color_grid_key(color_by: str) -> str:
    return _COLOR_BY_GRID_KEYS[color_by]


def _add_color_by_fields(model: 'Model', grid_result: Dict[str, Any]) -> None:
    """Add derived fields by looking up each distinct cell only once."""
    cell_ids = grid_result.get('cell_ids')
    if cell_ids is None:
        return
    ids = np.asarray(cell_ids)
    unique, inverse = np.unique(ids, return_inverse=True)
    densities = np.zeros(unique.size, dtype=float)
    universe_ids = np.full(unique.size, -1, dtype=np.intc)
    fill_universe_ids = np.zeros(unique.size, dtype=np.intc)
    importances = {
        particle: np.zeros(unique.size, dtype=float)
        for particle in ('neutron', 'photon', 'electron')
    }

    for index, cell_id in enumerate(unique):
        if cell_id < 0:
            continue
        try:
            cell = model.get_cell(int(cell_id))
        except KeyError:
            continue
        densities[index] = getattr(cell, 'density', 0.0)
        universe_ids[index] = getattr(cell, 'universe', -1)
        fill_universe_ids[index] = getattr(cell, 'fill', 0) or 0
        importance = cell.importance
        for particle, values in importances.items():
            values[index] = importance[particle]

    grid_result.setdefault('densities', densities[inverse])
    grid_result.setdefault('universe_ids', universe_ids[inverse])
    grid_result.setdefault('fill_universe_ids', fill_universe_ids[inverse])
    for particle, values in importances.items():
        grid_result.setdefault(f'importance_{particle}', values[inverse])


def _categorical_image_data(masked_data):
    """Map arbitrary category IDs to dense color indices for imshow."""
    mask = np.ma.getmaskarray(masked_data)
    raw = np.asarray(masked_data.data)
    unique = np.unique(masked_data.compressed())
    display_data = np.ma.array(np.searchsorted(unique, raw), mask=mask)
    return display_data, unique


def _categorical_legend_columns(n: int) -> int:
    """Choose a compact outside-axes legend column count."""
    if n <= 20:
        return 1
    if n <= 50:
        return 2
    if n <= 90:
        return 3
    return min(5, (n + 29) // 30)


def _add_categorical_legend(ax, category_values, colors, title: str,
                            ncol: Optional[int] = None) -> None:
    """Add an outside legend for categorical geometry colors."""
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=colors[i], edgecolor='black', linewidth=0.3,
              label=str(value))
        for i, value in enumerate(category_values)
    ]
    if not handles:
        return

    if ncol is None:
        ncol = _categorical_legend_columns(len(handles))
    else:
        ncol = max(1, int(ncol))

    ax.legend(
        handles=handles,
        title=title,
        loc='upper left',
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        ncol=ncol,
        fontsize=7,
        title_fontsize=8,
        frameon=True,
    )


def _retarget_segments_to_depth(model, segments, origin, direction, depth):
    """Re-map trace segments to cells at the requested universe depth.

    For each segment, look up the cell lineage at the segment midpoint and
    pick the cell at ``depth`` (or the deepest available if ``depth`` exceeds
    the lineage). Adjacent segments that resolve to the same cell are merged
    into a single segment, so a parent-level view of a ray crossing many
    sub-cells renders as one bar per parent.
    """
    ox, oy, oz = origin
    dx, dy, dz = direction

    def _resolve(t_mid):
        x = ox + t_mid * dx
        y = oy + t_mid * dy
        z = oz + t_mid * dz
        try:
            path = model.cell_path_at(x, y, z)
        except Exception:
            return None
        if not path:
            return None
        if depth < 0:
            return path[-1]
        return path[min(depth, len(path) - 1)]

    out: list = []
    for seg in segments:
        t_enter = seg['t_enter']
        t_exit = seg['t_exit']
        cell_id_raw = seg['cell_id']

        if cell_id_raw < 0:
            # Void — keep as-is, never merge with non-void.
            new_seg = dict(seg)
        else:
            t_mid = 0.5 * (t_enter + (t_exit if t_exit < 1e30 else t_enter + 1.0))
            cell = _resolve(t_mid)
            if cell is None:
                new_seg = dict(seg)
            else:
                new_seg = dict(seg)
                new_seg['cell_id'] = cell.id
                new_seg['material_id'] = cell.material
                new_seg['density'] = cell.density if cell.density is not None else 0.0

        # Merge with previous if it has the same display cell_id.
        if out and out[-1]['cell_id'] == new_seg['cell_id'] \
                and out[-1]['cell_id'] >= 0 \
                and abs(out[-1]['t_exit'] - new_seg['t_enter']) < 1e-9:
            prev = out[-1]
            prev['t_exit'] = new_seg['t_exit']
            prev['exit_surface_id'] = new_seg.get('exit_surface_id', -1)
        else:
            out.append(new_seg)

    return out


def plot_ray_path(trace,
                  ax: Optional['Axes'] = None,
                  color_by: Optional[str] = None,
                  label_by: str = 'cell',
                  show_labels: bool = True,
                  show_surfaces: bool = True,
                  show_legend: bool = True,
                  legend_ncol: Optional[int] = None,
                  t_max: float = None,
                  figsize: Optional[Tuple[float, float]] = None,
                  universe_depth: int = -1,
                  title: Optional[str] = 'Ray path through geometry') -> 'Axes':
    """Plot ray path through geometry as 1D bar chart.

    Args:
        trace: A TraceResult from model.trace(), or a list of segment dicts
            (with keys 't_enter', 't_exit', 'cell_id', 'material_id').
        ax: Matplotlib axes
        color_by: Field used for segment coloring: ``'material'``,
            ``'cell'``, or ``'density'``.
        label_by: Label bars by ``'cell'`` or ``'material'``.
        show_labels: Show cell/material labels inside ray segments.
        show_surfaces: Show boundary markers for enter/exit surface IDs.
        show_legend: Show a legend mapping colors to materials
        legend_ncol: Number of columns in the legend. ``None`` auto-fits
            entries to the figure width.
        t_max: Maximum t value to show (clips infinite segments)
        figsize: Figure size (width, height) in inches. Only used when ``ax``
            is None. Defaults to ``(10, 2)``.
        universe_depth: Universe hierarchy depth used to choose the cell
            shown for each segment. ``-1`` (default) keeps the original
            deepest-cell view returned by the trace; ``0`` selects the root
            cell; positive values select that depth, falling back to the
            deepest available cell when the requested depth is beyond the
            lineage. Adjacent segments that resolve to the same cell at this
            depth are merged into a single bar (so a parent-level view of a
            ray crossing many lattice elements shows one bar per parent cell).
            Requires a ``TraceResult`` whose ray geometry is known.
        title: Plot title. Use ``None`` for no title.

    Returns:
        The matplotlib Axes object
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")

    own_ax = ax is None
    if own_ax:
        fig, ax = plt.subplots(figsize=figsize if figsize is not None else (10, 2))

    fig_h = ax.get_figure().get_size_inches()[1]
    bar_fontsize = float(np.clip(fig_h * 4.0, 6.0, 11.0))
    aux_fontsize = float(np.clip(fig_h * 3.5, 6.0, 10.0))

    color_by = _normalize_trace_color_by(color_by)
    if show_labels:
        label_by = _normalize_trace_label_by(label_by)

    # Accept TraceResult or raw dicts
    from .collections import TraceResult
    is_trace_result = isinstance(trace, TraceResult)
    if is_trace_result:
        segments = trace._raw_segments
    else:
        segments = trace

    # Apply universe_depth re-mapping if requested (only meaningful when we
    # know the ray geometry, i.e. for TraceResult inputs).
    if universe_depth != -1:
        if not is_trace_result:
            raise ValueError(
                "universe_depth requires a TraceResult; raw segment dicts "
                "lack the ray geometry needed to resolve the cell lineage"
            )
        if trace._origin is None or trace._direction is None:
            raise ValueError(
                "universe_depth needs the ray origin/direction; this "
                "TraceResult was constructed without them"
            )
        segments = _retarget_segments_to_depth(
            trace._model, segments, trace._origin, trace._direction,
            universe_depth,
        )

    # Color map for selected segment field.
    color_values = sorted({
        _trace_color_value(s, color_by)
        for s in segments
        if s['cell_id'] >= 0
    })
    mapper = (model_color_mapper(trace._model)
              if is_trace_result else ColorMapper())
    if color_by == 'density':
        colors = mapper.continuous_colors(color_values)
    else:
        colors = mapper.matplotlib_colors(color_by, color_values)
    color_for_value = {value: colors[i] for i, value in enumerate(color_values)}

    # Build TraceSegment list once for name lookups
    trace_segments = None
    if is_trace_result:
        if universe_depth != -1:
            # Segments were remapped — rebuild TraceSegments from the new list
            # so cell names line up with the displayed bars.
            from .collections import TraceSegment
            model = trace._model
            trace_segments = []
            for s in segments:
                cid = s['cell_id']
                cell = model.cells.get(cid) if cid >= 0 else None
                trace_segments.append(TraceSegment(
                    cell=cell,
                    t_enter=s['t_enter'],
                    t_exit=s['t_exit'],
                    material=s['material_id'],
                    density=s.get('density', 0.0),
                    enter_surface_id=s.get('enter_surface_id', -1),
                    exit_surface_id=s.get('exit_surface_id', -1),
                ))
        else:
            trace_segments = trace._build_segments()

    # Track which legend entries we've added (material_id → label)
    legend_entries = {}
    surface_markers = {}

    for i, seg in enumerate(segments):
        t_enter = seg['t_enter']
        original_t_exit = seg['t_exit']
        t_exit = original_t_exit
        cell_id = seg['cell_id']
        mat_id = seg['material_id']
        color_value = _trace_color_value(seg, color_by)

        # Clip infinite segments
        clipped_by_tmax = False
        if t_max is not None and t_exit > t_max:
            t_exit = t_max
            clipped_by_tmax = True
        if t_exit > 1e30:
            continue  # Skip infinite undefined segment at end (no t_max provided)
        if t_max is not None and t_enter >= t_max:
            continue  # Segment starts past the requested window

        width = t_exit - t_enter

        if cell_id < 0:
            color = tuple(channel / 255.0
                          for channel in mapper.color_for('cell', -1))
            legend_label = 'undefined'
            legend_key = 'undefined'
        else:
            color = color_for_value[color_value]
            legend_label = _trace_color_label(color_by, color_value)
            legend_key = (color_by, color_value)

        # Only pass label for first occurrence (deduplicated legend)
        bar_label = legend_label if legend_key not in legend_entries else None
        legend_entries[legend_key] = legend_label

        ax.barh(0, width, left=t_enter, height=0.8, color=color,
                edgecolor='black', linewidth=0.5, label=bar_label)

        if show_surfaces:
            _collect_trace_surface_marker(surface_markers, t_enter, seg.get('enter_surface_id'))
            if not clipped_by_tmax:
                _collect_trace_surface_marker(surface_markers, t_exit, seg.get('exit_surface_id'))

        # Add text label inside bar
        if show_labels and width > 0.1:
            text = _ray_bar_text(
                cell_id, mat_id, label_by,
                trace_segments[i] if trace_segments else None,
            )
            if text:
                ax.text(t_enter + width/2, 0, text,
                        ha='center', va='center', fontsize=bar_fontsize)

    ax.set_ylim(-0.5, 0.9 if show_surfaces and surface_markers else 0.5)
    ax.set_yticks([])
    ax.set_xlabel('Distance along ray')
    if title is not None:
        ax.set_title(title)

    if own_ax:
        for side in ('top', 'left', 'right'):
            ax.spines[side].set_visible(False)

    fig_w = ax.get_figure().get_size_inches()[0]
    from matplotlib.ticker import MaxNLocator, AutoMinorLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=max(6, int(fig_w * 1.2)),
                                           steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(axis='x', which='major', labelsize=aux_fontsize)

    if show_surfaces:
        _draw_trace_surface_markers(ax, surface_markers, fontsize=aux_fontsize)

    if show_legend and legend_entries:
        handles, labels = ax.get_legend_handles_labels()
        legend_fontsize = float(np.clip(fig_w * 0.7, 7.0, 12.0))
        if legend_ncol is not None:
            ncol = max(1, min(int(legend_ncol), len(labels)))
        else:
            max_label_chars = max((len(lbl) for lbl in labels), default=1)
            approx_entry_in = max(0.6, 0.09 * legend_fontsize * (max_label_chars + 4) / 6.0)
            ncol = int(np.clip(fig_w / approx_entry_in, 1, len(labels)))
        handles, labels = _legend_items_for_row_major_display(handles, labels, ncol)
        ax.legend(
            handles=handles,
            labels=labels,
            loc='upper center',
            bbox_to_anchor=(0.5, -0.32),
            borderaxespad=0.0,
            fontsize=legend_fontsize,
            ncol=ncol,
            frameon=True,
        )

    return ax


def plot_ray_slice(model: 'Model', axis: str = 'z', value: float = 0,
                   bounds=(-10, 10, -10, 10), resolution=(200, 200),
                   color_by: str = 'cell', show_contours: bool = True,
                   contour_color: str = 'black', contour_width: float = 0.5,
                   error_mode: str = 'none', overlap_color: str = 'red',
                   error_contour_style: str = 'dashed',
                   show_undefined_fill: bool = False,
                   undefined_fill_color: str = 'magenta',
                   universe_depth: int = -1,
                   coverage_domain: Optional[Tuple[float, float]] = None,
                   plane: Optional['SlicePlane'] = None,
                   ax=None) -> 'Axes':
    """Plot a 2D slice reconstructed from native compact ray segments.

    One U-directed ray is traced for every output row. Its cell/material
    intervals are rasterized into that row without point-grid queries.

    Args:
        axis: Plane normal, one of ``'x'``, ``'y'``, or ``'z'``. Ignored
            when ``plane`` is supplied.
        value: Coordinate value of the axis-aligned slice plane.
        bounds: Display bounds in the plane, ``(u_min, u_max, v_min, v_max)``.
        resolution: Output raster resolution, ``(n_u, n_v)``.
        color_by: ``'cell'`` or ``'material'``.
        error_mode: ``'none'`` disables ray diagnostics. ``'bidirectional'``
            compares the native forward and reverse traces and outlines
            intervals with different resolved owners; that is a trace-consistency
            signal, not a geometry verdict, because both directions can agree on
            the same incomplete ownership. ``'coverage'`` runs the
            complete-coverage sweep, which is the check that reports gaps and
            overlaps. ``'both'`` runs each of them.
        coverage_domain: ``(u_min, u_max)`` range in which ownership is
            required for ``error_mode`` values that include coverage. Defaults
            to the plotted U bounds.
        overlap_color: Color for diagnostic interval contours.
        error_contour_style: Line style for diagnostic interval contours.
        plane: Optional arbitrary :class:`SlicePlane`. Its coordinate labels
            are ``U`` and ``V``.
        show_undefined_fill: Outline undefined-fill regions (segments whose
            cell is a fill/lattice container with no filling content there),
            mirroring ``plot(..., show_undefined_fill=True)``. Default off.
        undefined_fill_color: Color for undefined-fill boundary lines.
        universe_depth: Hierarchy depth to display. ``-1`` selects the leaf;
            ``0`` selects the root cell; positive values select that depth,
            falling back to the deepest available path entry.
    """
    if not HAS_MATPLOTLIB or not HAS_NUMPY:
        raise ImportError("matplotlib and numpy are required for plotting")
    if color_by not in ('material', 'cell'):
        raise ValueError("color_by must be 'material' or 'cell'")
    if error_mode not in ('none', 'bidirectional', 'coverage', 'both'):
        raise ValueError("error_mode must be 'none', 'bidirectional', 'coverage', or 'both'")
    if plane is None and axis not in ('x', 'y', 'z'):
        raise ValueError("axis must be 'x', 'y', or 'z'")
    nu, nv = (resolution, resolution) if isinstance(resolution, int) else resolution
    u_min, u_max, v_min, v_max = bounds
    if nu < 1 or nv < 1 or u_max <= u_min or v_max <= v_min:
        raise ValueError("resolution must be positive and bounds must increase")
    from .viewer.ray_slice import trace_ray_slice, trace_ray_slice_grid, validate_ray_slice
    from .viewer.plane import SlicePlane

    slice_plane = plane or SlicePlane.from_axis(axis, value)
    validation = None
    if error_mode != 'none':
        validation = validate_ray_slice(
            model, slice_plane, bounds, n_rays=nv,
            universe_depth=universe_depth,
            **_ray_slice_validation_kwargs(error_mode, coverage_domain, bounds))
        ray_slice = validation.render
    else:
        if hasattr(getattr(model, "_sys", None), "trace_ray_slice_grid"):
            grid = trace_ray_slice_grid(
                model, slice_plane, bounds, nu=nu, nv=nv,
                universe_depth=universe_depth)
        else:
            # Reference fallback for an older binary extension.
            from .viewer.render import ray_slice_grid
            grid = ray_slice_grid(trace_ray_slice(
                model, slice_plane, bounds, n_rays=nv,
                universe_depth=universe_depth), nu)
    labels = _ray_slice_axis_labels(slice_plane)
    if validation is None:
        values = np.asarray(grid[f"{color_by}_ids"]).reshape((nv, nu)).copy()
        cell_values = np.asarray(grid["cell_ids"]).reshape((nv, nu))
        if color_by == 'cell':
            values[cell_values < 0] = 0
        errors = (np.asarray(grid["errors"]).reshape((nv, nu))
                  if show_undefined_fill else None)
    else:
        values = np.zeros((nv, nu), dtype=int)
        cell_values = np.full((nv, nu), -1, dtype=int)
        errors = np.zeros((nv, nu), dtype=np.uint8)
        display_values = ray_slice.display_values(color_by)
        du = (u_max - u_min) / nu
        for row in range(ray_slice.row_count):
            for index in range(*ray_slice.row_slice(row).indices(ray_slice.segment_count)):
                if ray_slice.projected_cell_ids[index] < 0:
                    continue
                left, right = ray_slice.u_enter[index], ray_slice.u_exit[index]
                lo = max(0, int(np.ceil((left - u_min) / du - 0.5)))
                hi = min(nu, int(np.ceil((right - u_min) / du - 0.5)))
                if hi > lo:
                    cell_values[row, lo:hi] = ray_slice.projected_cell_ids[index]
                    if color_by != 'material' or ray_slice.projected_material_ids[index] != 0:
                        values[row, lo:hi] = display_values[index]
                    if ray_slice.resolution_flags[index] & 0x1:
                        errors[row, lo:hi] = GRID_ERROR_UNDEFINED_FILL
    if validation is not None:
        flag_mask = _ray_slice_error_flag_mask(error_mode)
        dv = (v_max - v_min) / nv
        for row, indices in _ray_slice_validation_rows(validation, nv, v_min, dv):
            for index in indices:
                flags = int(validation.flags[index])
                if not flags & flag_mask:
                    continue
                left, right = validation.u_enter[index], validation.u_exit[index]
                lo = max(0, int(np.ceil((left - u_min) / du - 0.5)))
                hi = min(nu, int(np.ceil((right - u_min) / du - 0.5)))
                if hi > lo:
                    # A gap is unowned space, which the shared grid contract
                    # reports as UNDEFINED rather than as an overlap.
                    errors[row, lo:hi] = (
                        GRID_ERROR_UNDEFINED
                        if flags & RAY_SLICE_DIAG_COVERAGE_GAP & flag_mask
                        else GRID_ERROR_OVERLAP)
    data = np.ma.masked_equal(values, 0)
    image, categories = _categorical_image_data(data)
    from matplotlib.colors import BoundaryNorm, ListedColormap
    n = max(len(categories), 1)
    category_colors = (_model_color_registry(model).matplotlib_colors(color_by, categories)
                       if len(categories) else ['white'])
    cmap = ListedColormap(category_colors).with_extremes(bad='white')
    if ax is None:
        _, ax = plt.subplots()
    ax.imshow(image, origin='lower', extent=bounds, aspect='equal', cmap=cmap,
              norm=BoundaryNorm(np.arange(-0.5, n + 0.5), n), interpolation='nearest')
    if show_contours:
        _draw_grid_contours(
            ax, cell_values, errors, nu, nv, u_min, u_max, v_min, v_max,
            contour_color, contour_width, 'solid',
            show_undefined_fill or validation is not None,
            overlap_color, 'orange', undefined_fill_color, error_contour_style,
        )
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_title(_ray_slice_title('Experimental ray slice', slice_plane))
    return ax


def plot_ray_slice_segments(model: 'Model', axis: str = 'z', value: float = 0,
                            bounds=(-10, 10, -10, 10), n_rays: int = 200,
                            color_by: str = 'cell', show_contours: bool = True,
                            contour_color: str = 'black',
                            contour_width: float = 0.2,
                            contour_by: Optional[str] = 'cell',
                            error_mode: str = 'none', overlap_color: str = 'red',
                            error_contour_style: str = 'dashed',
                            universe_depth: int = -1,
                            coverage_domain: Optional[Tuple[float, float]] = None,
                            show_legend: bool = False,
                            plane: Optional['SlicePlane'] = None,
                            ax=None) -> 'Axes':
    """Plot a 2D ray slice as traced segment rectangles.

    Unlike :func:`plot_ray_slice`, this function does not allocate an
    ``(n_rows, n_columns)`` image array.  It traces one ray per displayed row
    and draws each finite, non-void interval as a Matplotlib rectangle.  The
    number of samples is therefore controlled only by ``n_rays``; distances
    along each ray remain continuous until Matplotlib rasterizes the figure.

    Args:
        axis: Plane normal, one of ``'x'``, ``'y'``, or ``'z'``.
        value: Coordinate value of the slice plane.
        bounds: Display bounds in the plane, ``(u_min, u_max, v_min, v_max)``.
        n_rays: Number of in-plane rays, and therefore displayed rows.
        color_by: ``'cell'`` or ``'material'``.
        show_contours: Draw geometry contours from traced owner changes.
        contour_color: Geometry contour color when ``show_contours`` is true.
        contour_width: Geometry contour width when ``show_contours`` is true.
        contour_by: Which owner to use for contour boundaries: ``'cell'`` or
            ``'material'``. ``None`` preserves the default ``'cell'``.
        error_mode: ``'none'`` disables ray diagnostics. ``'bidirectional'``
            outlines intervals where native forward and reverse traces select
            different owners, which is a trace-consistency signal rather than a
            geometry verdict. ``'coverage'`` runs the complete-coverage sweep,
            which is the check that reports gaps and overlaps. ``'both'`` runs
            each of them.
        overlap_color: Color for diagnostic interval outlines.
        error_contour_style: Line style for diagnostic interval outlines.
        universe_depth: Hierarchy depth to display. ``-1`` selects the leaf;
            ``0`` selects the root cell; positive values select that depth,
            falling back to the deepest available path entry.
        coverage_domain: ``(u_min, u_max)`` range in which ownership is
            required for ``error_mode`` values that include coverage. Defaults
            to the plotted U bounds.
        show_legend: Show categorical cell/material legend.
        plane: Optional arbitrary :class:`SlicePlane`. When provided, it
            supersedes ``axis`` and ``value`` and uses ``U``/``V`` labels.
        ax: Existing Matplotlib axes. Created when omitted.
    """
    if not HAS_MATPLOTLIB or not HAS_NUMPY:
        raise ImportError("matplotlib and numpy are required for plotting")
    if color_by not in ('material', 'cell'):
        raise ValueError("color_by must be 'material' or 'cell'")
    if contour_by is None:
        contour_by = 'cell'
    if contour_by not in ('material', 'cell'):
        raise ValueError("contour_by must be 'material', 'cell', or None")
    if error_mode not in ('none', 'bidirectional', 'coverage', 'both'):
        raise ValueError("error_mode must be 'none', 'bidirectional', 'coverage', or 'both'")
    if plane is None and axis not in ('x', 'y', 'z'):
        raise ValueError("axis must be 'x', 'y', or 'z'")
    if n_rays < 1:
        raise ValueError("n_rays must be positive")
    u_min, u_max, v_min, v_max = bounds
    if u_max <= u_min or v_max <= v_min:
        raise ValueError("bounds must increase")

    from .viewer.ray_slice import trace_ray_slice, validate_ray_slice
    from .viewer.plane import SlicePlane

    slice_plane = plane or SlicePlane.from_axis(axis, value)
    validation = None
    if error_mode != 'none':
        validation = validate_ray_slice(
            model, slice_plane, bounds, n_rays=n_rays,
            universe_depth=universe_depth,
            **_ray_slice_validation_kwargs(error_mode, coverage_domain, bounds))
        ray_slice = validation.render
    else:
        ray_slice = trace_ray_slice(
            model, slice_plane, bounds, n_rays=n_rays,
            universe_depth=universe_depth)
    dv = ray_slice.row_height
    labels = _ray_slice_axis_labels(slice_plane)

    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    segment_lefts = []
    segment_rights = []
    segment_bottoms = []
    patch_values = []
    patch_values_for = ray_slice.display_values(color_by)
    contour_values = ray_slice.display_values(contour_by)
    contour_rows = []
    epsilon = max((u_max - u_min) * 1e-12, 1e-12)
    for row in range(ray_slice.row_count):
        bottom = v_min + row * dv
        contour_intervals = []
        for index in range(*ray_slice.row_slice(row).indices(ray_slice.segment_count)):
            left, right = ray_slice.u_enter[index], ray_slice.u_exit[index]
            if right - left <= epsilon:
                continue
            contour_intervals.append((left, right, int(contour_values[index])))
            if ray_slice.projected_cell_ids[index] < 0:
                continue
            if color_by == 'material' and ray_slice.projected_material_ids[index] == 0:
                continue
            segment_lefts.append(left)
            segment_rights.append(right)
            segment_bottoms.append(bottom)
            patch_values.append(int(patch_values_for[index]))
        contour_rows.append(contour_intervals)

    if ax is None:
        _, ax = plt.subplots()

    if patch_values:
        categories = []
        seen = set()
        for category in patch_values:
            if category not in seen:
                seen.add(category)
                categories.append(category)
        color_map = dict(zip(
            categories,
            _model_color_registry(model).matplotlib_colors(color_by, categories)
        ))
        facecolors = [color_map[value] for value in patch_values]
        lefts = np.asarray(segment_lefts, dtype=float)
        rights = np.asarray(segment_rights, dtype=float)
        bottoms = np.asarray(segment_bottoms, dtype=float)
        vertices = np.empty((len(patch_values), 4, 2), dtype=float)
        vertices[:, 0, 0] = lefts
        vertices[:, 0, 1] = bottoms
        vertices[:, 1, 0] = rights
        vertices[:, 1, 1] = bottoms
        vertices[:, 2, 0] = rights
        vertices[:, 2, 1] = bottoms + dv
        vertices[:, 3, 0] = lefts
        vertices[:, 3, 1] = bottoms + dv
        collection = PolyCollection(
            vertices, facecolors=facecolors, edgecolors='none', linewidths=0)
        ax.add_collection(collection)

        if show_legend:
            handles = [
                Patch(facecolor=color_map[value], edgecolor='black',
                      label=f"{_COLOR_BY_LABELS[color_by]} {value}")
                for value in categories
            ]
            ax.legend(handles=handles, loc='upper center',
                      bbox_to_anchor=(0.5, -0.12), ncol=min(4, len(handles)))

    if show_contours:
        _draw_ray_segment_contours(
            ax, contour_rows, v_min, dv, contour_color, contour_width, epsilon)
        if validation is not None:
            _draw_ray_slice_validation_outlines(
                ax, validation, v_min, dv, overlap_color, contour_width,
                error_contour_style, _ray_slice_error_flag_mask(error_mode))

    ax.set_xlim(u_min, u_max)
    ax.set_ylim(v_min, v_max)
    ax.set_aspect('equal')
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_title(_ray_slice_title('Ray segment slice', slice_plane))
    return ax


def _ray_slice_validation_row(validation, row: int) -> range:
    """Return interval indices for one published validation row."""
    return range(int(validation.row_offsets[row]), int(validation.row_offsets[row + 1]))


def _ray_slice_validation_rows(validation, n_rows: int, v_min: float, dv: float):
    """Yield ``(display_row, interval_indices)`` for every published row.

    Adaptive refinement publishes extra rows between the requested ones, so a
    published row index is not a display row index. Refined rows are placed by
    their transverse coordinate instead.
    """
    coordinates = (validation.row_transverse_coordinates
                   if getattr(validation, "is_adaptive", False) else None)
    for row in range(validation.row_count):
        if coordinates is None:
            display_row = row
        else:
            display_row = int((float(coordinates[row]) - v_min) / dv)
        if 0 <= display_row < n_rows:
            yield display_row, _ray_slice_validation_row(validation, row)


def _draw_ray_slice_validation_outlines(ax, validation, v_min: float, dv: float,
                                        color: str, width: float,
                                        linestyle: str,
                                        flag_mask: Optional[int] = None) -> None:
    """Outline validation intervals whose flags intersect ``flag_mask``."""
    if flag_mask is None:
        flag_mask = RAY_SLICE_DIAG_FAST_DIRECTION_MISMATCH
    lines = []
    for row, indices in _ray_slice_validation_rows(
            validation, validation.render.row_count, v_min, dv):
        bottom = v_min + row * dv
        top = bottom + dv
        for index in indices:
            if not validation.flags[index] & flag_mask:
                continue
            left, right = validation.u_enter[index], validation.u_exit[index]
            lines.extend((((left, bottom), (right, bottom)),
                          ((right, bottom), (right, top)),
                          ((right, top), (left, top)),
                          ((left, top), (left, bottom))))
    if lines:
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(
            lines, colors=color, linewidths=width, linestyles=linestyle))


def _ray_slice_validation_kwargs(error_mode: str, coverage_domain, bounds):
    """Translate a plotting ``error_mode`` into validate_ray_slice arguments."""
    if error_mode not in ('bidirectional', 'coverage', 'both'):
        raise ValueError("error_mode must be 'none', 'bidirectional', 'coverage', or 'both'")
    wants_coverage = error_mode in ('coverage', 'both')
    kwargs = {'bidirectional': error_mode in ('bidirectional', 'both'),
              'coverage': wants_coverage}
    if wants_coverage:
        # The viewport is an observation window, not a validation domain, so
        # the domain is stated explicitly. Defaulting it to the plotted U range
        # is this layer's choice: it is what "show me gaps in this view" means.
        u_min, u_max = bounds[0], bounds[1]
        kwargs['coverage_domain'] = (
            (float(u_min), float(u_max)) if coverage_domain is None
            else (float(coverage_domain[0]), float(coverage_domain[1])))
    return kwargs


def _ray_slice_error_flag_mask(error_mode: str) -> int:
    """Interval flags that a given ``error_mode`` should outline."""
    mask = 0
    if error_mode in ('bidirectional', 'both'):
        mask |= RAY_SLICE_DIAG_FAST_DIRECTION_MISMATCH
    if error_mode in ('coverage', 'both'):
        mask |= RAY_SLICE_DIAG_COVERAGE_FINDINGS
    return mask


def _ray_slice_axis_labels(plane: 'SlicePlane') -> Tuple[str, str]:
    return {'z': ('X', 'Y'), 'y': ('X', 'Z'), 'x': ('Y', 'Z')}.get(
        plane.axis, ('U', 'V'))


def _ray_slice_title(prefix: str, plane: 'SlicePlane') -> str:
    if plane.axis is None:
        return prefix + ': arbitrary plane'
    return '{}: {} = {}'.format(prefix, plane.axis.upper(), plane.value)


def _draw_ray_segment_contours(ax, contour_rows, v_min: float, dv: float,
                               contour_color: str, contour_width: float,
                               epsilon: float) -> None:
    """Draw owner-change contours for segment-based ray slices.

    ``contour_rows`` contains continuous intervals per traced ray:
    ``[(left, right, owner_id), ...]``.  Contours are drawn only where the
    selected owner changes, not around every traced segment rectangle.
    """
    lines = []

    for row, intervals in enumerate(contour_rows):
        bottom = v_min + row * dv
        top = bottom + dv
        for previous, current in zip(intervals, intervals[1:]):
            if previous[2] == current[2]:
                continue
            x = current[0]
            if previous[1] + epsilon < x:
                continue
            lines.append(((x, bottom), (x, top)))

    for row, (lower, upper) in enumerate(zip(contour_rows, contour_rows[1:])):
        y = v_min + (row + 1) * dv
        i = j = 0
        while i < len(lower) and j < len(upper):
            lower_right = lower[i][1]
            upper_right = upper[j][1]
            left = max(lower[i][0], upper[j][0])
            right = min(lower_right, upper_right)
            if right - left > epsilon and lower[i][2] != upper[j][2]:
                lines.append(((left, y), (right, y)))
            if lower_right <= upper_right + epsilon:
                i += 1
            if upper_right <= lower_right + epsilon:
                j += 1

    if not lines:
        return

    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(
        lines, colors=contour_color, linewidths=contour_width))


def _collect_trace_surface_marker(markers: Dict[float, set], t: float,
                                  surface_id: Optional[int]) -> None:
    """Collect a visible boundary marker for a trace surface crossing."""
    if surface_id is None or surface_id < 0:
        return
    key = round(float(t), 12)
    markers.setdefault(key, set()).add(int(surface_id))


def _draw_trace_surface_markers(ax, markers: Dict[float, set],
                                fontsize: float = 7.0) -> None:
    """Draw compact surface ID markers above a trace bar."""
    for t, surface_ids in sorted(markers.items()):
        labels = [_trace_surface_label(sid) for sid in sorted(surface_ids)]
        label = "/".join(labels)
        ax.axvline(t, ymin=0.08, ymax=0.66, color='black',
                   linewidth=0.6, alpha=0.35)
        ax.annotate(
            label,
            xy=(t, 0.46),
            xytext=(0, 3),
            textcoords='offset points',
            ha='center',
            va='bottom',
            rotation=90,
            fontsize=fontsize,
            color='#333333',
            clip_on=False,
        )


def _trace_surface_label(surface_id: int) -> str:
    if surface_id == 0:
        return 'synthetic'
    return str(surface_id)


def _legend_items_for_row_major_display(handles, labels, ncol: int):
    """Reorder legend inputs so matplotlib displays them left-to-right by row."""
    if ncol <= 1 or len(labels) <= ncol:
        return handles, labels

    n = len(labels)
    nrows = (n + ncol - 1) // ncol
    order = []
    for col in range(ncol):
        for row in range(nrows):
            index = row * ncol + col
            if index < n:
                order.append(index)

    return [handles[i] for i in order], [labels[i] for i in order]


def _normalize_trace_color_by(color_by: Optional[str]) -> str:
    if color_by is None:
        return 'material'
    key = str(color_by).strip().lower().replace('-', '_').replace(' ', '_')
    if key in ('cell', 'cells', 'cell_id', 'cell_ids'):
        return 'cell'
    if key in ('material', 'materials', 'mat', 'material_id', 'material_ids'):
        return 'material'
    if key in ('density', 'densities'):
        return 'density'
    raise ValueError(f"color_by must be 'material', 'cell', or 'density', got {color_by!r}")


def _trace_color_value(segment: Dict[str, Any], color_by: str):
    if color_by == 'cell':
        return segment['cell_id']
    if color_by == 'density':
        return segment.get('density', 0.0)
    return segment['material_id']


def _trace_color_label(color_by: str, value) -> str:
    if color_by == 'cell':
        return f'cell {value}'
    if color_by == 'density':
        return f'density {value:g}'
    return f'mat {value}'


def _normalize_trace_label_by(label_by: str) -> str:
    key = str(label_by).strip().lower().replace('-', '_').replace(' ', '_')
    if key in ('cell', 'cells', 'cell_id', 'cell_ids'):
        return 'cell'
    if key in ('material', 'materials', 'mat', 'material_id', 'material_ids'):
        return 'material'
    raise ValueError(f"label_by must be 'cell' or 'material', got {label_by!r}")


def _ray_bar_text(cell_id: int, mat_id: int, label_by: str,
                  trace_seg=None) -> Optional[str]:
    """Build the text label for a ray path bar segment."""
    if cell_id < 0:
        return None

    if label_by == 'material':
        return str(mat_id)

    # Prefer cell name when available
    if trace_seg is not None and trace_seg.cell is not None:
        name = trace_seg.cell.name
        if name:
            return name

    return str(cell_id)


def plot_curve(curve: Dict[str, Any], ax: 'Axes', **kwargs) -> None:
    """Plot a single curve from slice_curves result.

    Args:
        curve: Curve dict from get_slice_curves_*
        ax: Matplotlib axes
        **kwargs: Additional arguments passed to matplotlib (color, linewidth, etc.)
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")

    curve_type = curve.get('type', 'none')

    if curve_type == 'circle':
        center = curve['center']
        radius = curve['radius']
        circle = plt.Circle(center, radius, fill=False, **kwargs)
        ax.add_patch(circle)

    elif curve_type == 'arc':
        from matplotlib.patches import Arc
        center = curve['center']
        radius = curve['radius']
        theta1 = np.degrees(curve.get('theta_start', 0))
        theta2 = np.degrees(curve.get('theta_end', 2 * np.pi))
        arc = Arc(center, 2*radius, 2*radius, angle=0,
                  theta1=theta1, theta2=theta2, **kwargs)
        ax.add_patch(arc)

    elif curve_type == 'ellipse':
        from matplotlib.patches import Ellipse
        center = curve['center']
        width = 2 * curve['semi_a']
        height = 2 * curve['semi_b']
        angle = np.degrees(curve.get('angle', 0))
        ellipse = Ellipse(center, width, height, angle=angle, fill=False, **kwargs)
        ax.add_patch(ellipse)

    elif curve_type in ('line', 'line_segment'):
        point = curve['point']
        direction = curve['direction']
        # For infinite lines, clip to axes limits
        t_min = curve.get('t_min', -1000)
        t_max = curve.get('t_max', 1000)
        p1 = (point[0] + t_min * direction[0], point[1] + t_min * direction[1])
        p2 = (point[0] + t_max * direction[0], point[1] + t_max * direction[1])
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], **kwargs)

    elif curve_type == 'polygon':
        vertices = curve['vertices']
        if curve.get('closed', False):
            vertices = vertices + [vertices[0]]  # Close the polygon
        xs = [v[0] for v in vertices]
        ys = [v[1] for v in vertices]
        ax.plot(xs, ys, **kwargs)

    elif curve_type == 'parallel_lines':
        # Two parallel lines from point1 and point2 in the given direction
        point1 = curve['point1']
        point2 = curve['point2']
        direction = curve['direction']
        t_min = curve.get('t_min', -1000)
        t_max = curve.get('t_max', 1000)
        # Line 1
        p1_start = (point1[0] + t_min * direction[0], point1[1] + t_min * direction[1])
        p1_end = (point1[0] + t_max * direction[0], point1[1] + t_max * direction[1])
        ax.plot([p1_start[0], p1_end[0]], [p1_start[1], p1_end[1]], **kwargs)
        # Line 2
        p2_start = (point2[0] + t_min * direction[0], point2[1] + t_min * direction[1])
        p2_end = (point2[0] + t_max * direction[0], point2[1] + t_max * direction[1])
        ax.plot([p2_start[0], p2_end[0]], [p2_start[1], p2_end[1]], **kwargs)


def plot_slice_curves(curves_result: Dict[str, Any],
                      ax: Optional['Axes'] = None,
                      color: str = 'black',
                      linewidth: float = 0.5,
                      title: Optional[str] = None,
                      xlabel: Optional[str] = None,
                      ylabel: Optional[str] = None,
                      xlim: Optional[Tuple[float, float]] = None,
                      ylim: Optional[Tuple[float, float]] = None) -> 'Axes':
    """Plot slice curves (vector graphics).

    Args:
        curves_result: Result from sys.get_slice_curves_z/y/x
        ax: Matplotlib axes (creates new if None)
        color: Curve color
        linewidth: Line width
        title, xlabel, ylabel: Labels
        xlim, ylim: Optional axis limits (defaults to viewport from curves_result)

    Returns:
        Matplotlib Axes
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")
    if not HAS_NUMPY:
        raise ImportError("numpy is required for plotting")

    if ax is None:
        fig, ax = plt.subplots()

    for curve in curves_result.get('curves', []):
        plot_curve(curve, ax, color=color, linewidth=linewidth)

    # Set limits - use provided or from result
    # Determine which plane this is based on available keys:
    # Z slice: x_min/max, y_min/max
    # Y slice: x_min/max, z_min/max
    # X slice: y_min/max, z_min/max
    if xlim:
        ax.set_xlim(xlim)
    else:
        # Horizontal axis: x for Z/Y slices, y for X slice
        if 'x_min' in curves_result:
            ax.set_xlim(curves_result['x_min'], curves_result['x_max'])
        elif 'y_min' in curves_result:
            ax.set_xlim(curves_result['y_min'], curves_result['y_max'])
        else:
            ax.set_xlim(curves_result.get('u_min', -10), curves_result.get('u_max', 10))

    if ylim:
        ax.set_ylim(ylim)
    else:
        # Vertical axis: y for Z slice, z for Y/X slices
        if 'y_min' in curves_result and 'x_min' in curves_result:
            # Z slice (has both x and y)
            ax.set_ylim(curves_result['y_min'], curves_result['y_max'])
        elif 'z_min' in curves_result:
            # Y or X slice (has z)
            ax.set_ylim(curves_result['z_min'], curves_result['z_max'])
        else:
            ax.set_ylim(curves_result.get('v_min', -10), curves_result.get('v_max', 10))

    ax.set_aspect('equal')

    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    return ax


def plot_slice_filled(grid_result: Dict[str, Any],
                      ax: Optional['Axes'] = None,
                      cmap: str = 'tab20',
                      color_by: Optional[str] = None,
                      show_colorbar: bool = False,
                      colorbar_orientation: str = 'horizontal',
                      show_legend: bool = False,
                      legend_ncol: Optional[int] = None,
                      show_colors: bool = True,
                      show_contours: bool = True,
                      contour_color: str = 'black',
                      contour_width: float = 0.5,
                      contour_style: str = 'solid',
                      show_errors: bool = True,
                      show_error_pixels: bool = True,
                      show_error_lines: bool = True,
                      overlap_color: str = 'red',
                      undefined_color: str = 'orange',
                      show_undefined_fill: bool = False,
                      undefined_fill_color: str = 'magenta',
                      error_contour_style: str = 'dashed',
                      title: Optional[str] = None,
                      xlabel: Optional[str] = None,
                      ylabel: Optional[str] = None,
                      overlay: Optional[Any] = None,
                      overlay_extent: Optional[Tuple[float, float, float, float]] = None,
                      overlay_cmap: str = 'jet',
                      overlay_norm: Optional[str] = None,
                      overlay_alpha: float = 1.0,
                      overlay_vmin: Optional[float] = None,
                      overlay_vmax: Optional[float] = None,
                      overlay_label: Optional[str] = None,
                      contour_by: Optional[str] = 'cell',
                      color_mapper: Optional[ColorMapper] = None,
                      slice_error_report: Optional[Dict[str, Any]] = None) -> 'Axes':
    """Plot slice with grid-based contours (recommended approach).

    Contours are detected by finding boundaries between adjacent pixels with
    different cell IDs, similar to plotter.c. This is faster and more accurate
    than using analytical curves for contour display.

    Args:
        grid_result: Result from model.find_cells_grid() with an error mode for error display
        ax: Matplotlib axes
        cmap: Colormap name for geometry fill
        color_by: Field used for geometry coloring. Supported values are
            ``'cell'``, ``'material'``, ``'density'``, ``'universe'``,
            ``'fill'``, ``'importance:neutron'``, ``'importance:photon'``,
            and ``'importance:electron'``.
        show_colorbar: Show a scalar colorbar for continuous fields or overlay
            data. Not valid for categorical fields; use ``show_legend``.
        colorbar_orientation: ``'horizontal'`` or ``'vertical'``.
        show_legend: Show an outside legend for categorical fields.
        legend_ncol: Number of columns in the categorical legend. ``None``
            auto-selects based on entry count.
        show_colors: If True, show colored regions; if False, show only contours
        show_contours: If True, draw boundary contours between cells
        contour_color: Color for normal contour lines
        contour_width: Width of contour lines
        contour_style: Line style for normal contours: ``'solid'``,
            ``'dashed'``, ``'dashdot'``, ``'dotted'``, or any valid matplotlib
            linestyle string/tuple.
        show_errors: If True and grid_result has 'errors', highlight geometry errors
        overlap_color: Color for overlap boundary lines (error code 1)
        undefined_color: Color for undefined boundary lines (error code 2)
        show_undefined_fill: If True, outline undefined-fill regions (error
            code 3: a container whose filling universe has no content there).
            Off by default — many models legitimately declare fills larger
            than their windows.
        undefined_fill_color: Color for undefined-fill boundary lines
        error_contour_style: Line style for error boundaries ('dashed' or 'solid')
        title, xlabel, ylabel: Labels
        overlay: 2D numpy array of scalar data to plot instead of geometry fill.
            When provided, this replaces the cell/material coloring. Geometry
            contours are still drawn on top. Useful for plotting MCNP mesh tally
            results (flux, dose, heating) on the geometry.
        overlay_extent: (h_min, h_max, v_min, v_max) extent of the overlay data.
            If None, uses the same extent as the geometry grid.
        overlay_cmap: Colormap for overlay data (default 'jet')
        overlay_norm: Normalization for overlay: 'log' for LogNorm, None for linear
        overlay_alpha: Opacity of overlay layer (0-1, default 1.0)
        overlay_vmin: Minimum value for overlay colormap scaling
        overlay_vmax: Maximum value for overlay colormap scaling
        overlay_label: Colorbar label for overlay data
        contour_by: Which ID to use for contour boundary detection:
            'cell' (the default) for cell boundaries or 'material' for
            material boundaries. ``None`` also selects cell boundaries.
        color_mapper: Optional shared :class:`ColorMapper`. High-level model
            plotting supplies the model-scoped mapper automatically.

    Returns:
        Matplotlib Axes
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")
    if not HAS_NUMPY:
        raise ImportError("numpy is required for plotting")

    if ax is None:
        fig, ax = plt.subplots()

    color_by = _normalize_color_by(color_by)
    if colorbar_orientation not in ('horizontal', 'vertical'):
        raise ValueError(
            "colorbar_orientation must be 'horizontal' or 'vertical', "
            f"got {colorbar_orientation!r}"
        )
    if overlay is None and color_by in _CATEGORICAL_COLOR_FIELDS and show_colorbar:
        raise ValueError(
            f"show_colorbar is only valid for continuous fields; "
            f"use show_legend=True with color_by={color_by!r}"
        )
    if overlay is None and color_by in _CONTINUOUS_COLOR_FIELDS and show_legend:
        raise ValueError(
            f"show_legend is only valid for categorical fields; "
            f"use show_colorbar=True with color_by={color_by!r}"
        )

    # Determine grid dimensions and extent based on which axes are present
    if 'nu' in grid_result and 'nv' in grid_result:
        n_horiz = grid_result['nu']
        n_vert = grid_result['nv']
        h_min = grid_result['u_min']
        h_max = grid_result['u_max']
        v_min = grid_result['v_min']
        v_max = grid_result['v_max']
    elif 'nx' in grid_result and 'ny' in grid_result:
        n_horiz = grid_result['nx']
        n_vert = grid_result['ny']
        h_min = grid_result['x_min']
        h_max = grid_result['x_max']
        v_min = grid_result['y_min']
        v_max = grid_result['y_max']
    elif 'nx' in grid_result and 'nz' in grid_result:
        n_horiz = grid_result['nx']
        n_vert = grid_result['nz']
        h_min = grid_result['x_min']
        h_max = grid_result['x_max']
        v_min = grid_result['z_min']
        v_max = grid_result['z_max']
    elif 'ny' in grid_result and 'nz' in grid_result:
        n_horiz = grid_result['ny']
        n_vert = grid_result['nz']
        h_min = grid_result['y_min']
        h_max = grid_result['y_max']
        v_min = grid_result['z_min']
        v_max = grid_result['z_max']
    else:
        raise ValueError("Cannot determine grid dimensions from result")

    # Reshape ID arrays
    cell_ids = np.asarray(grid_result['cell_ids']).reshape(n_vert, n_horiz)
    material_ids = np.asarray(grid_result['material_ids']).reshape(n_vert, n_horiz)

    # Preserve ``None`` as a backward-compatible spelling of the default.
    if contour_by is None:
        contour_by = 'cell'
    if contour_by not in ('cell', 'material'):
        raise ValueError(f"contour_by must be 'cell', 'material', or None, got {contour_by!r}")
    contour_ids = material_ids if contour_by == 'material' else cell_ids

    # Get color data
    color_key = _color_grid_key(color_by)
    if color_key not in grid_result:
        raise ValueError(
            f"grid_result does not contain {color_key!r}; use model.plot(..., "
            f"color_by={color_by!r}) or add that field to the grid result"
        )
    color_data = np.asarray(grid_result[color_key]).reshape(n_vert, n_horiz)

    extent = [h_min, h_max, v_min, v_max]

    # Set white background for void regions
    ax.set_facecolor('white')

    # Plot overlay data or geometry fill
    if overlay is not None:
        # Overlay mode: show scalar data (e.g. mesh tally) instead of geometry fill
        overlay_data = np.asarray(overlay, dtype=float)
        ov_extent = overlay_extent if overlay_extent is not None else extent

        # Build normalization
        norm = None
        if overlay_norm == 'log':
            from matplotlib.colors import LogNorm
            norm = LogNorm(vmin=overlay_vmin, vmax=overlay_vmax)
        elif overlay_vmin is not None or overlay_vmax is not None:
            from matplotlib.colors import Normalize
            norm = Normalize(vmin=overlay_vmin, vmax=overlay_vmax)

        ov_cmap = plt.colormaps.get_cmap(overlay_cmap).copy()
        im = ax.imshow(overlay_data, origin='lower', extent=ov_extent,
                       aspect='equal', cmap=ov_cmap, interpolation='nearest',
                       alpha=overlay_alpha, norm=norm)

        if show_colorbar:
            plt.colorbar(im, ax=ax, label=overlay_label or '',
                         orientation=colorbar_orientation)

    elif show_colors:
        # Normal geometry fill
        # Mask void regions: cell_id < 0 OR material-like value == 0.
        if color_by in ('material', 'fill'):
            masked_data = np.ma.masked_where(
                (cell_ids < 0) | (color_data == 0), color_data)
        else:
            masked_data = np.ma.masked_where(cell_ids < 0, color_data)

        if color_by in _CATEGORICAL_COLOR_FIELDS:
            from matplotlib.colors import BoundaryNorm, ListedColormap

            plot_data, category_values = _categorical_image_data(masked_data)
            mapper = color_mapper or ColorMapper()
            category_colors = mapper.matplotlib_colors(
                color_by, category_values)
            # An all-void slice has no unmasked categories.  Keep a single
            # placeholder color and region so Matplotlib can render the
            # entirely masked image (and therefore its white ``bad`` color).
            n_categories = max(len(category_values), 1)
            cmap_obj = ListedColormap(
                category_colors or ['white']).with_extremes(bad='white')
            norm = BoundaryNorm(np.arange(-0.5, n_categories + 0.5),
                                n_categories)
            im = ax.imshow(plot_data, origin='lower', extent=extent,
                           aspect='equal', cmap=cmap_obj, norm=norm,
                           interpolation='nearest')

            if show_legend:
                _add_categorical_legend(
                    ax, category_values, category_colors,
                    _COLOR_BY_LABELS[color_by],
                    ncol=legend_ncol,
                )
        else:
            # Continuous fields use the selected colormap as a scalar map.
            if cmap in ('tab20', 'viridis'):
                cmap_obj = (color_mapper or ColorMapper()).matplotlib_colormap()
            else:
                cmap_obj = plt.colormaps.get_cmap(cmap)
            cmap_obj = cmap_obj.with_extremes(bad='white')
            im = ax.imshow(masked_data, origin='lower', extent=extent,
                           aspect='equal', cmap=cmap_obj,
                           interpolation='nearest')

            if show_colorbar:
                plt.colorbar(im, ax=ax, label=_COLOR_BY_LABELS[color_by],
                             orientation=colorbar_orientation)

    # Get errors if present
    errors = None
    if 'errors' in grid_result:
        errors = np.asarray(grid_result['errors']).reshape(n_vert, n_horiz)
        if 'provisional_mask' in grid_result:
            # A bounded refinement deliberately leaves these pixels
            # inconclusive.  In particular, do not draw a gap/overlap contour
            # from the fast-grid value: an unexamined candidate may own it.
            provisional = np.asarray(grid_result['provisional_mask'],
                                     dtype=bool).reshape(n_vert, n_horiz)
            errors = np.where(provisional, GRID_ERROR_OK, errors)
        if not show_undefined_fill:
            # Undefined-fill pixels keep their container color; without the
            # overlay they are treated as ordinary resolved pixels.
            errors = np.where(errors == GRID_ERROR_UNDEFINED_FILL,
                              GRID_ERROR_OK, errors)

    # Draw contours by detecting boundaries between adjacent regions
    if show_contours:
        _draw_grid_contours(ax, contour_ids, errors, n_horiz, n_vert,
                           h_min, h_max, v_min, v_max,
                           contour_color, contour_width, contour_style,
                           show_errors and show_error_pixels and
                           slice_error_report is None,
                           overlap_color, undefined_color,
                           undefined_fill_color,
                           error_contour_style)

    if (show_errors and show_error_lines and slice_error_report is None and
            'error_lines' in grid_result):
        _draw_error_lines(ax, grid_result['error_lines'],
                          overlap_color, undefined_color,
                          contour_width, error_contour_style)
    if show_error_lines and slice_error_report is not None:
        plot_slice_error_report(ax, slice_error_report)

    ax.set_xlim(h_min, h_max)
    ax.set_ylim(v_min, v_max)
    ax.set_aspect('equal')

    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    return ax


def plot_slice_error_report(ax, report, *, maximum_lines=20000,
                            show_regions=False, show_unresolved=False,
                            show_witnesses=False, show_status=True):
    """Draw a verified report with a quiet, boundary-first default.

    Confirmed boundaries use the MCNP-style red dotted line. Region shading,
    point witnesses, and unresolved page boxes are available for detailed
    evidence review but stay out of the normal geometry plot.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon, Rectangle
    from .slice_errors import slice_error_overlay

    overlay = slice_error_overlay(report, maximum_lines=maximum_lines)
    if show_regions:
        for region in overlay["regions"]:
            if region["kind"] not in ("gap", "overlap"):
                continue
            ax.add_patch(Polygon(
                region["polygon_uv"], closed=True,
                facecolor="#d32f2f" if region["kind"] == "gap" else "#8e24aa",
                edgecolor="none", alpha=0.14, zorder=5))
    if show_unresolved:
        for item in overlay["unresolved"]:
            lo, hi = item["uv_min"], item["uv_max"]
            ax.add_patch(Rectangle(
                lo, hi[0] - lo[0], hi[1] - lo[1],
                facecolor="#f9a825", edgecolor="#f9a825",
                hatch="//", alpha=0.16, zorder=6))
        for item in overlay["unclassified"]:
            lo, hi = item["uv_min"], item["uv_max"]
            ax.add_patch(Rectangle(
                lo, hi[0] - lo[0], hi[1] - lo[1],
                facecolor="none", edgecolor="#f9a825",
                linestyle="dotted", linewidth=1.4, zorder=6))
        for item in overlay["pending"]:
            lo, hi = item["uv_min"], item["uv_max"]
            ax.add_patch(Rectangle(
                lo, hi[0] - lo[0], hi[1] - lo[1],
                facecolor="none", edgecolor="#78909c",
                linestyle="dashed", linewidth=1.0, zorder=6))
    lines = [(item["uv_start"], item["uv_end"])
             for item in overlay["lines"]]
    if lines:
        ax.add_collection(LineCollection(
            lines, colors="#d32f2f", linewidths=2.2,
            linestyles="dotted", zorder=7))
    if show_witnesses:
        for kind, marker, color in (
                ("gap", "x", "#d32f2f"),
                ("overlap", "D", "#8e24aa")):
            points = [item["uv"] for item in overlay["witnesses"]
                      if item["kind"] == kind]
            if points:
                style = ({"color": color} if marker == "x" else
                         {"facecolors": "none", "edgecolors": color})
                ax.scatter([point[0] for point in points],
                           [point[1] for point in points], marker=marker,
                           s=54, linewidths=1.8, zorder=8, **style)
    if show_status:
        problem_count = sum(int(report.get(name, 0)) for name in (
            "defect_interval_count", "defect_circle_count",
            "defect_region_count", "confirmed_gap_witness_count",
            "confirmed_overlap_witness_count"))
        notes = []
        if problem_count and not lines:
            notes.append("Geometry errors found; no boundary line is available.")
        if (not report.get("finished", False) or
                not report.get("scope_classified", False) or
                report.get("unresolved_page_count", 0) or
                report.get("failed_pages")):
            notes.append("Geometry check incomplete in part of this view.")
        if (overlay["omitted_lines"] or
                overlay.get("omitted_display_records", 0)):
            notes.append("Some error boundaries were omitted from the plot.")
        if notes:
            ax.text(
                0.01, 0.99, "\n".join(notes), transform=ax.transAxes,
                ha="left", va="top", color="#8b1a1a", fontsize=9,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white",
                      "edgecolor": "#d32f2f", "alpha": 0.92},
                zorder=9)
    return ax


def _draw_grid_contours(ax, ids: np.ndarray, errors: Optional[np.ndarray],
                        n_horiz: int, n_vert: int,
                        h_min: float, h_max: float, v_min: float, v_max: float,
                        contour_color: str, contour_width: float,
                        contour_style: str,
                        show_errors: bool, overlap_color: str, undefined_color: str,
                        undefined_fill_color: str,
                        error_contour_style: str) -> None:
    """Draw contours by detecting boundaries in grid (like plotter.c draw_contours_ex).

    This detects horizontal and vertical boundaries between adjacent pixels
    with different IDs (cell or material) and draws line segments.
    """
    # Pixel size in world coordinates
    dx = (h_max - h_min) / n_horiz
    dy = (v_max - v_min) / n_vert

    def _boundary_types(id_first, id_second, error_first=None, error_second=None):
        """Return a boundary mask and its normal/overlap/undefined type."""
        id_diff = id_first != id_second
        types = np.zeros(id_first.shape, dtype=np.uint8)
        if error_first is not None:
            overlap = ((error_first == GRID_ERROR_OVERLAP) |
                       (error_second == GRID_ERROR_OVERLAP))
            undefined = (~overlap &
                         ((error_first == GRID_ERROR_UNDEFINED) |
                          (error_second == GRID_ERROR_UNDEFINED)))
            undefined_fill = (~overlap & ~undefined &
                              ((error_first == GRID_ERROR_UNDEFINED_FILL) |
                               (error_second == GRID_ERROR_UNDEFINED_FILL)))
            types[overlap] = GRID_ERROR_OVERLAP
            types[undefined] = GRID_ERROR_UNDEFINED
            types[undefined_fill] = GRID_ERROR_UNDEFINED_FILL
            # An error transition is a contour even when the IDs match.
            return id_diff | ((types != GRID_ERROR_OK) & (error_first != error_second)), types
        return id_diff, types

    def _horizontal_segments(mask):
        y, x = np.nonzero(mask)
        segments = np.empty((len(x), 2, 2), dtype=float)
        segments[:, 0, 0] = h_min + x * dx
        segments[:, 1, 0] = h_min + (x + 1) * dx
        segments[:, :, 1] = (v_min + (y + 1) * dy)[:, None]
        return segments

    def _vertical_segments(mask):
        y, x = np.nonzero(mask)
        segments = np.empty((len(x), 2, 2), dtype=float)
        segments[:, :, 0] = (h_min + (x + 1) * dx)[:, None]
        segments[:, 0, 1] = v_min + y * dy
        segments[:, 1, 1] = v_min + (y + 1) * dy
        return segments

    horizontal_mask, horizontal_types = _boundary_types(
        ids[:-1, :], ids[1:, :],
        errors[:-1, :] if show_errors and errors is not None else None,
        errors[1:, :] if show_errors and errors is not None else None,
    )
    vertical_mask, vertical_types = _boundary_types(
        ids[:, :-1], ids[:, 1:],
        errors[:, :-1] if show_errors and errors is not None else None,
        errors[:, 1:] if show_errors and errors is not None else None,
    )

    def _segments_for(error_type):
        horizontal = _horizontal_segments(
            horizontal_mask & (horizontal_types == error_type))
        vertical = _vertical_segments(
            vertical_mask & (vertical_types == error_type))
        return np.concatenate((horizontal, vertical))

    # Draw segments using LineCollection for efficiency
    from matplotlib.collections import LineCollection

    # Normal boundaries
    all_normal = _segments_for(GRID_ERROR_OK)
    if len(all_normal):
        lc = LineCollection(all_normal, colors=contour_color, linewidths=contour_width,
                           linestyles=contour_style)
        ax.add_collection(lc)

    # Error boundaries
    linestyle = '--' if error_contour_style == 'dashed' else '-'

    all_overlap = _segments_for(GRID_ERROR_OVERLAP)
    if len(all_overlap):
        lc = LineCollection(all_overlap, colors=overlap_color, linewidths=contour_width,
                           linestyles=linestyle)
        ax.add_collection(lc)

    all_undefined = _segments_for(GRID_ERROR_UNDEFINED)
    if len(all_undefined):
        lc = LineCollection(all_undefined, colors=undefined_color, linewidths=contour_width,
                           linestyles=linestyle)
        ax.add_collection(lc)

    all_undefined_fill = _segments_for(GRID_ERROR_UNDEFINED_FILL)
    if len(all_undefined_fill):
        lc = LineCollection(all_undefined_fill, colors=undefined_fill_color,
                            linewidths=contour_width, linestyles=linestyle)
        ax.add_collection(lc)


def _draw_error_lines(ax, error_lines, overlap_color: str, undefined_color: str,
                      contour_width: float, error_contour_style: str) -> None:
    """Render error-line evidence, keeping unresolved samples separate."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Arc

    linestyle = {'dashed': '--', 'dotted': ':', 'solid': '-'}.get(
        error_contour_style, error_contour_style)
    lw = max(contour_width * 1.4, 1.2)

    overlap_segs = []
    undefined_segs = []
    unresolved_segs = []
    arcs = []

    for seg in error_lines:
        kind = seg.get('type')
        if kind not in ('overlap', 'gap', 'unresolved'):
            continue
        color = (overlap_color if kind == 'overlap' else
                 '#f9a825' if kind == 'unresolved' else undefined_color)
        target = (overlap_segs if kind == 'overlap' else
                  unresolved_segs if kind == 'unresolved' else undefined_segs)
        ctype = seg.get('curve_type', 'none')
        t0 = float(seg.get('t_start', 0.0))
        t1 = float(seg.get('t_end', 0.0))

        if ctype in ('line', 'line_segment'):
            px, py = seg['point']
            dx, dy = seg['direction']
            p0 = (px + dx * t0, py + dy * t0)
            p1 = (px + dx * t1, py + dy * t1)
            target.append((p0, p1))
        elif ctype in ('circle', 'arc'):
            cx, cy = seg['center']
            r = float(seg['radius'])
            arcs.append(Arc((cx, cy), 2 * r, 2 * r,
                            theta1=np.degrees(t0), theta2=np.degrees(t1),
                            edgecolor=color, linewidth=lw,
                            linestyle=linestyle, fill=False))
        elif ctype in ('ellipse', 'ellipse_arc'):
            cx, cy = seg['center']
            a = float(seg['semi_a'])
            b = float(seg['semi_b'])
            angle_deg = np.degrees(float(seg.get('angle', 0.0)))
            arcs.append(Arc((cx, cy), 2 * a, 2 * b, angle=angle_deg,
                            theta1=np.degrees(t0), theta2=np.degrees(t1),
                            edgecolor=color, linewidth=lw,
                            linestyle=linestyle, fill=False))
        elif ctype == 'parallel_lines':
            dx, dy = seg['direction']
            for key in ('point1', 'point2'):
                px, py = seg[key]
                p0 = (px + dx * t0, py + dy * t0)
                p1 = (px + dx * t1, py + dy * t1)
                target.append((p0, p1))
        elif ctype == 'polygon':
            verts = seg.get('vertices', [])
            closed = seg.get('closed', False)
            n = len(verts)
            if n < 2:
                continue
            edge_count = n if closed else n - 1
            for k in range(max(int(np.floor(t0)), 0),
                           min(int(np.ceil(t1)), edge_count)):
                v0 = verts[k]
                v1 = verts[(k + 1) % n]
                target.append((v0, v1))

    if overlap_segs:
        ax.add_collection(LineCollection(overlap_segs, colors=overlap_color,
                                         linewidths=lw, linestyles=linestyle))
    if undefined_segs:
        ax.add_collection(LineCollection(undefined_segs, colors=undefined_color,
                                         linewidths=lw, linestyles=linestyle))
    if unresolved_segs:
        ax.add_collection(LineCollection(unresolved_segs, colors='#f9a825',
                                         linewidths=lw, linestyles=linestyle))
    for arc in arcs:
        ax.add_patch(arc)


# =============================================================================
# Validator-result overlay
# =============================================================================

# Per-error-type marker styling for validator overlays. Gaps are red, overlaps
# orange, non-adjacent transitions a distinct magenta, and ambiguous boundaries
# a low-emphasis warning style (not a definite error).
_VALIDATION_STYLES = {
    "undefined_after_crossing": dict(marker="x", color="red", label="undefined"),
    "overlap_after_crossing":   dict(marker="o", color="darkorange",
                                     facecolors="none", label="overlap"),
    "non_adjacent_transition":  dict(marker="^", color="magenta", label="non-adjacent"),
    "missing_neighbor":         dict(marker="+", color="crimson", label="missing neighbor"),
    "ambiguous_boundary":       dict(marker="s", color="gray", alpha=0.5,
                                     facecolors="none", label="ambiguous"),
}


def _validation_plane_basis(axis, value, origin, normal, up):
    """Return (origin, u_axis, v_axis) for projecting 3D error points to 2D.

    Mirrors the C slice-plane convention (alea_slice_plane_init / _init_axis):
    v_axis is `up` orthogonalized to the normal and u_axis = v_axis x normal.
    """
    if axis is not None:
        axis = str(axis).lower()
        # (origin, u_axis, v_axis) matching alea_slice_plane_init_axis.
        if axis == "z":
            return np.array([0.0, 0.0, value]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        if axis == "y":
            return np.array([0.0, value, 0.0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        return np.array([value, 0.0, 0.0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])

    if origin is None or normal is None:
        raise ValueError("Specify axis+value or origin+normal for the overlay")
    if up is None:
        up = (0.0, 0.0, 1.0)
    o = np.asarray(origin, dtype=float)
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    upv = np.asarray(up, dtype=float)
    v_axis = upv - np.dot(upv, n) * n
    v_axis = v_axis / np.linalg.norm(v_axis)
    u_axis = np.cross(v_axis, n)
    u_axis = u_axis / np.linalg.norm(u_axis)
    return o, u_axis, v_axis


def plot_validation_overlay(ax, result, *, axis=None, value=None, origin=None,
                            normal=None, up=None, point="sample",
                            types=None, size=40, legend=False):
    """Overlay geometry-validator errors as markers on an existing slice axes.

    Projects each error point onto the slice plane and draws one marker per
    error, styled by error type (gaps red, overlaps orange, non-adjacent
    transitions magenta, ambiguous boundaries a low-emphasis warning style).
    The plane must match the slice drawn on ``ax``.

    Args:
        ax: Matplotlib axes already showing the slice.
        result: A :class:`ValidationResult` or the raw validator dict.
        axis, value: Axis-aligned slice plane (alternative to origin+normal).
        origin, normal, up: Arbitrary slice plane.
        point: Which error point to plot: ``"sample"`` (post-crossing,
            default) or ``"crossing"``.
        types: Optional iterable of error-type names to restrict the overlay.
        size: Marker size.
        legend: If True, add a legend for the error types drawn.

    Returns:
        The axes.
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")

    errors = result.errors if hasattr(result, "errors") else result.get("errors", [])
    if point not in ("sample", "crossing"):
        raise ValueError("point must be 'sample' or 'crossing'")
    key = "sample_point" if point == "sample" else "crossing_point"

    o, u_axis, v_axis = _validation_plane_basis(axis, value, origin, normal, up)

    allowed = set(types) if types is not None else None
    grouped: Dict[str, list] = {}
    for err in errors:
        etype = err.get("type", "unknown")
        if allowed is not None and etype not in allowed:
            continue
        p = np.asarray(err.get(key), dtype=float) - o
        grouped.setdefault(etype, []).append((float(np.dot(p, u_axis)),
                                              float(np.dot(p, v_axis))))

    drawn = False
    for etype, pts in grouped.items():
        if not pts:
            continue
        style = dict(_VALIDATION_STYLES.get(
            etype, dict(marker=".", color="black", label=etype)))
        label = style.pop("label", etype)
        us = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        ax.scatter(us, vs, s=size, label=label, zorder=5, **style)
        drawn = True

    if legend and drawn:
        ax.legend(loc="upper right", fontsize=8)
    return ax


def plot_validation_components(ax, result, *, axis=None, value=None, origin=None,
                               normal=None, up=None, max_components=None,
                               include_inconclusive=True, size=55, legend=False):
    """Overlay one marker per causal validation component.

    Unlike :func:`plot_validation_overlay`, this draws compact component
    representatives rather than every raw boundary sample. ``max_components``
    applies only to what is rendered; use ``result.component_report()`` to
    inspect the corresponding omitted-component count.
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")
    if not hasattr(result, "components"):
        raise TypeError("result must be a ValidationResult")
    o, u_axis, v_axis = _validation_plane_basis(axis, value, origin, normal, up)
    grouped: Dict[str, list] = {}
    for component in result.components(max_components=max_components):
        if component.get("category") == "inconclusive" and not include_inconclusive:
            continue
        representative = component.get("representative", {})
        point = representative.get("sample_point") or representative.get("crossing_point")
        if point is None:
            continue
        p = np.asarray(point, dtype=float) - o
        category = component.get("category", "inconclusive")
        grouped.setdefault(category, []).append((float(np.dot(p, u_axis)),
                                                 float(np.dot(p, v_axis))))
    styles = {
        "overlap": dict(marker="o", color="darkorange", facecolors="none", label="overlap"),
        "gap": dict(marker="x", color="crimson", label="gap"),
        "inconclusive": dict(marker="s", color="gray", alpha=0.5,
                              facecolors="none", label="inconclusive"),
    }
    drawn = False
    for category, points in grouped.items():
        style = dict(styles.get(category, dict(marker=".", color="black", label=category)))
        label = style.pop("label", category)
        ax.scatter([point[0] for point in points], [point[1] for point in points],
                   s=size, label=label, zorder=6, **style)
        drawn = True
    if legend and drawn:
        ax.legend(loc="upper right", fontsize=8)
    return ax


# Only ownership findings can support gap/overlap overlays.  In particular,
# incomplete samples and unexpected future event types must never turn into
# apparent gaps.  Transition failures and ambiguous crossings are separate
# diagnostics, not evidence that the adjacent region is unowned.
_VALIDATION_LINE_KIND = {
    "overlap_after_crossing": "overlap",
    "undefined_after_crossing": "gap",
}


def _median_nearest_neighbor(arr) -> Optional[float]:
    """Median nearest-neighbor distance of an (N, 2) point array."""
    n = len(arr)
    if n < 2:
        return None
    nn = np.empty(n)
    for i in range(n):
        d = np.hypot(arr[:, 0] - arr[i, 0], arr[:, 1] - arr[i, 1])
        d[i] = np.inf
        nn[i] = d.min()
    finite = nn[np.isfinite(nn)]
    return float(np.median(finite)) if finite.size else None


def _chain_points_to_polylines(points, threshold):
    """Greedily order unordered boundary points into polylines.

    Points sampled along a boundary curve come back unordered from the
    validator. This grows a chain from each unused point to its nearest
    unused neighbor (in both directions), starting a new polyline whenever the
    nearest neighbor is farther than ``threshold``. Curve-type agnostic, so it
    works for circles, arcs, ellipses, and polygons alike.
    """
    arr = np.asarray(points, dtype=float)
    n = len(arr)
    used = np.zeros(n, dtype=bool)
    polylines = []

    def nearest_unused(idx):
        d = np.hypot(arr[:, 0] - arr[idx, 0], arr[:, 1] - arr[idx, 1])
        d[used] = np.inf
        j = int(np.argmin(d))
        return (j, float(d[j])) if d[j] <= threshold else (-1, None)

    for start in range(n):
        if used[start]:
            continue
        used[start] = True
        chain = [start]
        # Grow forward.
        cur = start
        while True:
            j, _ = nearest_unused(cur)
            if j < 0:
                break
            used[j] = True
            chain.append(j)
            cur = j
        # Grow backward from the seed.
        cur = start
        while True:
            j, _ = nearest_unused(cur)
            if j < 0:
                break
            used[j] = True
            chain.insert(0, j)
            cur = j
        polylines.append([(float(arr[k, 0]), float(arr[k, 1])) for k in chain])
    return polylines


def _split_runs_by_t_gap(ts, pts, threshold, threshold_factor):
    """Split parameter-sorted points into runs, breaking on large ``t`` gaps.

    ``ts`` must be sorted ascending. A break is inserted whenever the gap to the
    next parameter exceeds ``threshold`` (or, if ``threshold`` is None,
    ``threshold_factor`` times the median consecutive gap — i.e. the sampling
    step). Returns a list of vertex lists.
    """
    n = len(ts)
    if n < 2:
        return [pts] if pts else []
    diffs = np.diff(ts)
    thr = threshold
    if thr is None:
        positive = diffs[diffs > 0]
        med = float(np.median(positive)) if positive.size else 0.0
        thr = med * threshold_factor
    if not (thr > 0):
        return [pts]
    runs = []
    cur = [pts[0]]
    for i in range(1, n):
        if diffs[i - 1] > thr:
            runs.append(cur)
            cur = [pts[i]]
        else:
            cur.append(pts[i])
    runs.append(cur)
    return runs


def validation_error_lines(result, *, axis=None, value=None, origin=None,
                           normal=None, up=None, point="crossing",
                           threshold=None, threshold_factor=3.0,
                           include_ambiguous=False):
    """Reconstruct slice ``error_lines`` from geometry-validator events.

    Connects retained validator witnesses for display. The resulting polylines
    have ``evidence_scope='sampled'``: their intermediate points and endpoints
    have not been verified as the full extent of a geometry error.

    Slice events carry curve provenance (``curve_index``, the curve parameter
    ``t``, and the slice-plane coordinate ``uv``). When present, events are
    grouped by curve, ordered along the curve by ``t``, and split at other
    event kinds and parameter gaps. This cannot detect an unexamined clean
    section between retained witnesses. For
    results lacking that provenance (e.g. an older build), the function falls
    back to projecting ``crossing_point`` and chaining nearest neighbours.

    Args:
        result: A :class:`ValidationResult` or raw validator dict, typically
            from ``model.analysis.validate_slice(...)``.
        axis, value / origin, normal, up: The slice plane. Only needed for the
            fallback projection path; ignored when events carry ``uv``.
        point: Which event point to use in the fallback path, ``"crossing"``
            (default) or ``"sample"``.
        threshold: Max parameter (or distance, in the fallback) gap joined into
            one polyline. If ``None``, estimated from the sampling spacing.
        threshold_factor: Multiplier applied to the estimated spacing.
        include_ambiguous: Include ``ambiguous_boundary`` events as unresolved
            lines (off by default). They are not gap findings.

    Returns:
        A list of error-line dicts compatible with the slice ``error_lines``
        format (``curve_type='polygon'``, open polylines). Each dict is also
        tagged with ``surface_id``, ``primitive_id``, and ``curve_index`` for
        traceability (``curve_index`` is ``None`` on the fallback path).
    """
    errors = result.errors if hasattr(result, "errors") else result.get("errors", [])

    def kind_of(err):
        event_type = err.get("type")
        if event_type == "ambiguous_boundary":
            return "unresolved" if include_ambiguous else None
        return _VALIDATION_LINE_KIND.get(event_type)

    if not any(kind_of(event) is not None for event in errors):
        return []

    # An event without curve ordering cannot be placed within a witness run.
    # Suppress reconstructed lines on its surface (or all lines if even the
    # surface is unknown) rather than silently bridging unknown evidence.
    unordered_blockers = [
        event for event in errors
        if kind_of(event) is None and
        (event.get("curve_index") is None or event.get("uv") is None)]
    if any(event.get("surface_id") is None for event in unordered_blockers):
        return []
    blocked_surfaces = {event["surface_id"] for event in unordered_blockers}

    # Prefer the curve-provenance path when slice events carry curve_index/uv.
    has_provenance = any(
        kind_of(e) is not None and e.get("curve_index") is not None and
        e.get("uv") is not None for e in errors)

    error_lines = []
    if has_provenance:
        # Retain every event on each curve. Incomplete, clean, or otherwise
        # unclassified evidence interrupts a sampled error run.
        groups: Dict[Tuple[int, int], list] = {}
        meta: Dict[int, Tuple[Any, Any]] = {}
        for err in errors:
            kind = kind_of(err)
            if err.get("curve_index") is None or err.get("uv") is None:
                continue
            ci = err["curve_index"]
            key = (ci, err.get("component_index", 0))
            uv = err["uv"]
            groups.setdefault(key, []).append((err.get("t", 0.0),
                                               (float(uv[0]), float(uv[1])), kind))
            meta.setdefault(ci, (err.get("surface_id"), err.get("primitive_id")))
        for (ci, _comp), items in groups.items():
            items.sort(key=lambda it: it[0])
            surface_id, primitive_id = meta.get(ci, (None, None))
            if surface_id in blocked_surfaces:
                continue
            runs = []
            current_kind = None
            current = []
            for t, uv, kind in items:
                if kind != current_kind or kind is None:
                    if current:
                        runs.append((current_kind, current))
                    current = []
                    current_kind = kind
                if kind is not None:
                    current.append((t, uv))
            if current:
                runs.append((current_kind, current))
            for kind, samples in runs:
                ts = [sample[0] for sample in samples]
                pts = [sample[1] for sample in samples]
                for run in _split_runs_by_t_gap(ts, pts, threshold, threshold_factor):
                    if len(run) < 2:
                        continue
                    error_lines.append({
                        "type": kind,
                        "evidence_scope": "sampled",
                        "curve_type": "polygon",
                        "vertices": run,
                        "closed": False,
                        "t_start": 0.0,
                        "t_end": float(len(run) - 1),
                        "surface_id": surface_id,
                        "primitive_id": primitive_id,
                        "curve_index": ci,
                    })
        return error_lines

    # Fallback: project crossing/sample points and chain nearest neighbours.
    # No curve provenance here, so group and tag by surface_id only.
    key = "crossing_point" if point == "crossing" else "sample_point"
    o, u_axis, v_axis = _validation_plane_basis(axis, value, origin, normal, up)
    groups2: Dict[Tuple[int, str], list] = {}
    prim2: Dict[int, Any] = {}
    for err in errors:
        kind = kind_of(err)
        if kind is None:
            continue
        sid = err.get("surface_id", -1)
        p = np.asarray(err.get(key), dtype=float) - o
        uv = (float(np.dot(p, u_axis)), float(np.dot(p, v_axis)))
        groups2.setdefault((sid, kind), []).append(uv)
        prim2.setdefault(sid, err.get("primitive_id"))
    for (surface_id, kind), pts in groups2.items():
        if surface_id in blocked_surfaces:
            continue
        if len(pts) < 2:
            continue
        thr = threshold
        if thr is None:
            spacing = _median_nearest_neighbor(np.asarray(pts))
            thr = (spacing or 0.0) * threshold_factor
        if not (thr > 0):
            continue
        for poly in _chain_points_to_polylines(pts, thr):
            if len(poly) < 2:
                continue
            error_lines.append({
                "type": kind,
                "evidence_scope": "sampled",
                "curve_type": "polygon",
                "vertices": poly,
                "closed": False,
                "t_start": 0.0,
                "t_end": float(len(poly) - 1),
                "surface_id": surface_id,
                "primitive_id": prim2.get(surface_id),
                "curve_index": None,
            })
    return error_lines


def plot_validation_error_lines(ax, result, *, axis=None, value=None,
                                origin=None, normal=None, up=None,
                                overlap_color="red", undefined_color="orange",
                                contour_width=0.5, error_contour_style="dotted",
                                **kwargs):
    """Draw validator-derived slice error lines on existing axes.

    Convenience wrapper that runs :func:`validation_error_lines` and renders
    the sampled result as dotted lines. Their extents are inferred from witness
    spacing, not verified intervals. Extra keyword arguments are forwarded to
    :func:`validation_error_lines`.
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")
    lines = validation_error_lines(result, axis=axis, value=value, origin=origin,
                                   normal=normal, up=up, **kwargs)
    _draw_error_lines(ax, lines, overlap_color, undefined_color,
                      contour_width, error_contour_style)
    return ax


def plot_transition_critical_findings(
        ax, result, *, transition_color="red", inconclusive_color="orange",
        marker="x", marker_size=48.0, line_width=1.0,
        show_probe_extent=True, label=True):
    """Draw compact critical-slice findings as boundary markers.

    ``result`` is returned by
    :meth:`Model.analysis.screen_slice_transitions`. Findings are markers (and
    optionally short probe extents), never filled regions: a critical probe is
    evidence at a boundary point, not an inferred error area.
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")
    findings = result.get("critical_findings", ())
    labelled = set()
    for finding in findings:
        uv = finding.get("uv")
        if uv is None or len(uv) != 2:
            continue
        category = finding.get("category")
        is_inconclusive = category == "inconclusive" or not finding.get(
            "complete", False)
        color = inconclusive_color if is_inconclusive else transition_color
        legend_label = None
        if label:
            legend_label = "Inconclusive critical probe" if is_inconclusive \
                else "Critical transition defect"
            if legend_label in labelled:
                legend_label = None
            else:
                labelled.add(legend_label)
        ax.scatter([uv[0]], [uv[1]], marker=marker, s=marker_size,
                   color=color, linewidths=line_width, zorder=8,
                   label=legend_label)
        if show_probe_extent:
            radius = float(finding.get("probe_radius", 0.0))
            if radius > 0.0:
                # The native receipt currently publishes a world direction,
                # while UV axes need not be world X/Y. A small isotropic ring
                # communicates probe scale without inventing an orientation.
                from matplotlib.patches import Circle
                ax.add_patch(Circle(
                    (uv[0], uv[1]), radius=radius, fill=False,
                    edgecolor=color, linewidth=line_width, alpha=0.7,
                    zorder=7))
    return ax


# =============================================================================
# Error constants
# =============================================================================

# Special cell IDs for geometry errors (used in curve filtering)
CELL_VOID = -1
CELL_UNDEFINED = -2
CELL_OVERLAP = -3

# Grid error codes (from find_cells_grid with error_mode != "none")
GRID_ERROR_OK = 0              # No error - valid cell
GRID_ERROR_OVERLAP = 1         # Multiple cells claim this point
GRID_ERROR_UNDEFINED = 2       # No cell claims this point
GRID_ERROR_UNDEFINED_FILL = 3  # Deepest cell is a container with no fill
                               # content here (MCNP undefined region); the
                               # pixel shows the container cell

# Compact ray-slice validation flags returned by the native Python binding.
# Mirrors aleathor.viewer.ray_slice, which owns the authoritative definitions.
RAY_SLICE_DIAG_FAST_DIRECTION_MISMATCH = 1 << 0
RAY_SLICE_DIAG_COVERAGE_GAP = 1 << 1
RAY_SLICE_DIAG_COVERAGE_OVERLAP = 1 << 2
RAY_SLICE_DIAG_COVERAGE_UNDEFINED_FILL = 1 << 3
RAY_SLICE_DIAG_COVERAGE_FINDINGS = (RAY_SLICE_DIAG_COVERAGE_GAP |
                                    RAY_SLICE_DIAG_COVERAGE_OVERLAP |
                                    RAY_SLICE_DIAG_COVERAGE_UNDEFINED_FILL)

# =============================================================================
# Curve filtering - only show true cell boundaries
# =============================================================================


def _get_curve_sample_point(curve: Dict[str, Any]) -> Tuple[float, float]:
    """Get a representative point on the curve for sampling."""
    curve_type = curve.get('type', 'none')

    if curve_type == 'circle':
        # Point on right side of circle
        center = curve['center']
        radius = curve['radius']
        return (center[0] + radius, center[1])

    elif curve_type == 'arc':
        center = curve['center']
        radius = curve['radius']
        theta_start = curve.get('theta_start', 0)
        theta_end = curve.get('theta_end', 2 * np.pi)
        theta_mid = (theta_start + theta_end) / 2
        return (center[0] + radius * np.cos(theta_mid),
                center[1] + radius * np.sin(theta_mid))

    elif curve_type == 'ellipse':
        center = curve['center']
        semi_a = curve['semi_a']
        return (center[0] + semi_a, center[1])

    elif curve_type in ('line', 'line_segment'):
        point = curve['point']
        direction = curve['direction']
        t_mid = (curve.get('t_min', -100) + curve.get('t_max', 100)) / 2
        return (point[0] + t_mid * direction[0],
                point[1] + t_mid * direction[1])

    elif curve_type == 'polygon':
        vertices = curve['vertices']
        if len(vertices) >= 2:
            # Midpoint of first edge
            v0, v1 = vertices[0], vertices[1]
            return ((v0[0] + v1[0]) / 2, (v0[1] + v1[1]) / 2)
        elif vertices:
            return tuple(vertices[0])
        return (0.0, 0.0)

    elif curve_type == 'parallel_lines':
        # Midpoint between the two lines
        p1 = curve['point1']
        p2 = curve['point2']
        direction = curve['direction']
        t_mid = (curve.get('t_min', -100) + curve.get('t_max', 100)) / 2
        mid = ((p1[0] + p2[0]) / 2 + t_mid * direction[0],
               (p1[1] + p2[1]) / 2 + t_mid * direction[1])
        return mid

    return (0.0, 0.0)


def _get_curve_normal(curve: Dict[str, Any],
                      sample_pt: Tuple[float, float]) -> Tuple[float, float]:
    """Get outward normal to the curve at the sample point."""
    curve_type = curve.get('type', 'none')

    if curve_type in ('circle', 'arc'):
        center = curve['center']
        # Normal points outward from center
        dx = sample_pt[0] - center[0]
        dy = sample_pt[1] - center[1]
        length = np.sqrt(dx*dx + dy*dy)
        if length > 1e-10:
            return (dx / length, dy / length)
        return (1.0, 0.0)

    elif curve_type == 'ellipse':
        # For ellipse, normal is more complex, approximate
        center = curve['center']
        dx = sample_pt[0] - center[0]
        dy = sample_pt[1] - center[1]
        length = np.sqrt(dx*dx + dy*dy)
        if length > 1e-10:
            return (dx / length, dy / length)
        return (1.0, 0.0)

    elif curve_type in ('line', 'line_segment'):
        direction = curve['direction']
        # Normal is perpendicular to direction
        return (-direction[1], direction[0])

    elif curve_type == 'polygon':
        vertices = curve['vertices']
        if len(vertices) >= 2:
            v0, v1 = vertices[0], vertices[1]
            dx = v1[0] - v0[0]
            dy = v1[1] - v0[1]
            length = np.sqrt(dx*dx + dy*dy)
            if length > 1e-10:
                return (-dy / length, dx / length)
        return (1.0, 0.0)

    elif curve_type == 'parallel_lines':
        direction = curve['direction']
        return (-direction[1], direction[0])

    return (1.0, 0.0)


def filter_boundary_curves(curves_result: Dict[str, Any],
                           find_cell_func,
                           slice_coord: float,
                           slice_axis: str = 'z',
                           epsilon: float = 0.001) -> Dict[str, Any]:
    """Filter curves to only include true cell boundaries.

    A curve is a boundary if cells on either side are different.

    Args:
        curves_result: Result from get_slice_curves_*
        find_cell_func: Callable(x, y, z) -> cell_id (int or None)
        slice_coord: The coordinate value of the slice (z, y, or x value)
        slice_axis: Which axis is constant ('z', 'y', or 'x')
        epsilon: Small offset for sampling on each side of curve

    Returns:
        Filtered curves_result with only boundary curves.
        Each curve will have 'cell_left' and 'cell_right' attributes.
    """
    if not HAS_NUMPY:
        raise ImportError("numpy is required for curve filtering")

    filtered_curves = []

    for curve in curves_result.get('curves', []):
        # Get sample point on curve (in 2D slice coordinates)
        pt_2d = _get_curve_sample_point(curve)
        normal_2d = _get_curve_normal(curve, pt_2d)

        # Offset points on each side
        left_2d = (pt_2d[0] - normal_2d[0] * epsilon,
                   pt_2d[1] - normal_2d[1] * epsilon)
        right_2d = (pt_2d[0] + normal_2d[0] * epsilon,
                    pt_2d[1] + normal_2d[1] * epsilon)

        # Convert to 3D based on slice axis
        if slice_axis == 'z':
            # XY plane at z=slice_coord
            left_3d = (left_2d[0], left_2d[1], slice_coord)
            right_3d = (right_2d[0], right_2d[1], slice_coord)
        elif slice_axis == 'y':
            # XZ plane at y=slice_coord
            left_3d = (left_2d[0], slice_coord, left_2d[1])
            right_3d = (right_2d[0], slice_coord, right_2d[1])
        elif slice_axis == 'x':
            # YZ plane at x=slice_coord
            left_3d = (slice_coord, left_2d[0], left_2d[1])
            right_3d = (slice_coord, right_2d[0], right_2d[1])
        else:
            # For arbitrary planes, caller must handle 3D conversion
            # Default to treating as XY
            left_3d = (left_2d[0], left_2d[1], slice_coord)
            right_3d = (right_2d[0], right_2d[1], slice_coord)

        # Query cells on each side
        cell_left = find_cell_func(*left_3d)
        cell_right = find_cell_func(*right_3d)

        # Convert None to CELL_UNDEFINED
        if cell_left is None:
            cell_left = CELL_UNDEFINED
        if cell_right is None:
            cell_right = CELL_UNDEFINED

        # Only include if cells differ (it's a true boundary)
        if cell_left != cell_right:
            curve_copy = dict(curve)
            curve_copy['cell_left'] = cell_left
            curve_copy['cell_right'] = cell_right
            filtered_curves.append(curve_copy)

    # Build result with filtered curves
    result = dict(curves_result)
    result['curves'] = filtered_curves
    return result


def filter_boundary_curves_arbitrary(curves_result: Dict[str, Any],
                                     find_cell_func,
                                     origin: Tuple[float, float, float],
                                     u_axis: Tuple[float, float, float],
                                     v_axis: Tuple[float, float, float],
                                     epsilon: float = 0.001) -> Dict[str, Any]:
    """Filter curves for arbitrary plane slices.

    Args:
        curves_result: Result from get_slice_curves
        find_cell_func: Callable(x, y, z) -> cell_id
        origin: Origin point of the slice plane
        u_axis: Unit vector for U (horizontal) direction in 3D
        v_axis: Unit vector for V (vertical) direction in 3D
        epsilon: Sampling offset

    Returns:
        Filtered curves_result with only boundary curves.
    """
    if not HAS_NUMPY:
        raise ImportError("numpy is required for curve filtering")

    origin = np.array(origin)
    u_axis = np.array(u_axis)
    v_axis = np.array(v_axis)
    # Normal to plane
    normal = np.cross(u_axis, v_axis)
    normal = normal / np.linalg.norm(normal)

    filtered_curves = []

    for curve in curves_result.get('curves', []):
        pt_2d = _get_curve_sample_point(curve)
        normal_2d = _get_curve_normal(curve, pt_2d)

        # Offset in 2D
        left_2d = (pt_2d[0] - normal_2d[0] * epsilon,
                   pt_2d[1] - normal_2d[1] * epsilon)
        right_2d = (pt_2d[0] + normal_2d[0] * epsilon,
                    pt_2d[1] + normal_2d[1] * epsilon)

        # Convert to 3D: point = origin + u*u_axis + v*v_axis
        left_3d = origin + left_2d[0] * u_axis + left_2d[1] * v_axis
        right_3d = origin + right_2d[0] * u_axis + right_2d[1] * v_axis

        cell_left = find_cell_func(*left_3d)
        cell_right = find_cell_func(*right_3d)

        if cell_left is None:
            cell_left = CELL_UNDEFINED
        if cell_right is None:
            cell_right = CELL_UNDEFINED

        if cell_left != cell_right:
            curve_copy = dict(curve)
            curve_copy['cell_left'] = cell_left
            curve_copy['cell_right'] = cell_right
            filtered_curves.append(curve_copy)

    result = dict(curves_result)
    result['curves'] = filtered_curves
    return result


# =============================================================================
# Counting functions - extract cell/surface/material counts from slice results
# =============================================================================

def count_surfaces(curves_result: Dict[str, Any]) -> int:
    """Count unique surfaces in a slice from analytical curves.

    Args:
        curves_result: Result from get_slice_curves_*

    Returns:
        Number of unique surfaces in the slice
    """
    surface_ids: Set[int] = set()
    for curve in curves_result.get('curves', []):
        surface_id = curve.get('surface_id')
        if surface_id is not None:
            surface_ids.add(surface_id)
    return len(surface_ids)


def count_cells(grid_result: Dict[str, Any]) -> int:
    """Count unique cells in a slice from grid sampling.

    Args:
        grid_result: Result from find_cells_grid()

    Returns:
        Number of unique cells in the slice (excluding void)
    """
    cell_ids = grid_result.get('cell_ids', [])
    unique = set(cell_ids)
    unique.discard(-1)  # Remove void
    return len(unique)


def count_materials(grid_result: Dict[str, Any]) -> int:
    """Count unique materials in a slice from grid sampling.

    Args:
        grid_result: Result from find_cells_grid()

    Returns:
        Number of unique materials in the slice (excluding void)
    """
    material_ids = grid_result.get('material_ids', [])
    unique = set(material_ids)
    unique.discard(-1)  # Remove void (cell not found)
    unique.discard(0)   # Remove void (material 0)
    return len(unique)


def get_slice_stats(curves_result: Dict[str, Any],
                    grid_result: Dict[str, Any]) -> Dict[str, int]:
    """Get cell, surface, and material counts from slice results.

    Args:
        curves_result: Result from get_slice_curves_*
        grid_result: Result from find_cells_grid()

    Returns:
        Dict with 'cells', 'surfaces', 'materials' counts
    """
    return {
        'cells': count_cells(grid_result),
        'surfaces': count_surfaces(curves_result),
        'materials': count_materials(grid_result),
    }


# =============================================================================
# High-level plot orchestration
# =============================================================================

def _scan_plot_errors(model, *, axis, value, origin, normal, up, bounds):
    """Run the verified native check over exactly the displayed slice bounds."""
    plane = ({"axis": axis, "value": value} if axis is not None else
             {"origin": origin, "normal": normal, "up": up})
    page_span = 10.0
    columns = max(1, ceil((bounds[1] - bounds[0]) / page_span))
    rows = max(1, ceil((bounds[3] - bounds[2]) / page_span))
    with model.analysis.slice_error_scan(
            **plane, required_bounds=bounds, view_bounds=bounds,
            tile_columns=columns, tile_rows=rows) as scan:
        scan.run_pages(range(scan.page_count), workers=1)
        return scan.report()


def plot(model: 'Model',
         axis: Optional[str] = None,
         value: Optional[float] = None,
         origin: Optional[Tuple[float, float, float]] = None,
         normal: Optional[Tuple[float, float, float]] = None,
         up: Optional[Tuple[float, float, float]] = None,
         bounds: Optional[Tuple[float, float, float, float]] = None,
         show_colors: bool = True,
         color_by: Optional[str] = None,
         show_colorbar: bool = False,
         colorbar_orientation: str = 'horizontal',
         show_legend: bool = False,
         legend_ncol: Optional[int] = None,
         resolution: Union[int, Tuple[int, int]] = 1000,
         show_contours: bool = True,
         contour_color: str = 'black',
         contour_width: float = 0.5,
         contour_style: str = 'solid',
         universe_depth: int = -1,
         title: Optional[str] = None,
         save: Optional[str] = None,
         ax=None,
         overlay=None,
         overlay_extent: Optional[Tuple[float, float, float, float]] = None,
         overlay_cmap: str = 'jet',
         overlay_norm: Optional[str] = None,
         overlay_alpha: float = 1.0,
         overlay_vmin: Optional[float] = None,
         overlay_vmax: Optional[float] = None,
         overlay_label: Optional[str] = None,
         contour_by: Optional[str] = 'cell',
         show_cell_labels: bool = False,
         show_material_labels: bool = False,
         show_surface_labels: bool = False,
         surface_label_method: str = 'curves',
         label_min_pixels: int = 100,
         label_margin: int = 20,
         errors: bool = False,
         **kwargs):
    """Plot geometry slice using grid-based rendering.

    Specify the slice plane using ONE of:
    - axis+value: axis-aligned slice, e.g. axis='z', value=0
    - origin+normal: arbitrary plane

    If no plane is specified, defaults to axis='z', value=0.
    If bounds are not specified, auto-detects from geometry.

    Args:
        model: The geometry model.
        axis: Axis for an axis-aligned slice: ``'x'``, ``'y'``, or ``'z'``.
        value: Coordinate value for the axis-aligned slice.
        origin: Point on arbitrary slice plane (x, y, z)
        normal: Normal vector for arbitrary plane
        up: Up vector for arbitrary plane orientation
        bounds: (min1, max1, min2, max2) slice bounds. Auto-detected if None.
        show_colors: If True, draw colored regions. If False, draw contours only.
        color_by: Field used for geometry coloring. Supported values are
            ``'cell'``, ``'material'``, ``'density'``, ``'universe'``,
            ``'fill'``, ``'importance:neutron'``, ``'importance:photon'``,
            and ``'importance:electron'``. Defaults to ``'cell'``. These
            values are for the sampled cell selected by ``universe_depth``.
        show_colorbar: Show a scalar colorbar for continuous fields or overlay
            data. Not valid for categorical fields; use ``show_legend``.
        colorbar_orientation: ``'horizontal'`` or ``'vertical'``.
        show_legend: Show an outside legend for categorical fields.
        legend_ncol: Number of columns in the categorical legend. ``None``
            auto-selects based on entry count.
        resolution: Grid resolution. An ``int`` applies to both axes (e.g.
            ``resolution=200`` is equivalent to ``(200, 200)``); a tuple is
            passed through as ``(h, v)``.
        show_contours: If True, draw boundary contours between cells
        errors: Check the displayed bounds for gaps and overlaps and draw
            confirmed error boundaries as red dotted lines. Uncovered space
            inside the plot bounds is treated as a gap.
        contour_color: Color for normal contour lines (default ``'black'``).
        contour_width: Width of contour lines (default ``0.5``).
        contour_style: Line style for normal contours (``'solid'``,
            ``'dashed'``, ``'dashdot'``, ``'dotted'``, or any matplotlib
            linestyle).
        universe_depth: Universe hierarchy depth. ``-1`` selects the
            innermost/deepest cell at each pixel; ``0`` selects the root cell;
            positive values select that depth, falling back to the deepest
            available cell not deeper than the requested depth.
        title: Plot title. ``None`` uses an automatic slice title; use an
            empty string to suppress the title.
        save: Save to file instead of displaying
        ax: Matplotlib axes (creates new if None)
        overlay: 2D numpy array of scalar data to plot on the geometry.
        overlay_extent: (h_min, h_max, v_min, v_max) of the overlay data.
        overlay_cmap: Colormap for overlay (default 'jet')
        overlay_norm: 'log' for log scale, None for linear
        overlay_alpha: Overlay opacity (0-1, default 1.0)
        overlay_vmin: Min value for overlay color scaling
        overlay_vmax: Max value for overlay color scaling
        overlay_label: Colorbar label for overlay
        contour_by: Which ID to use for contour boundaries: 'cell' (the
            default) or 'material'.
        **kwargs: Additional low-level rendering options (e.g. ``cmap``).

    Returns:
        Matplotlib axes
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting. Install with: pip install matplotlib")

    model._ensure_sys()

    diagnostic_options = {
        'detect_errors', 'error_mode', 'error_layers', 'error_source',
        'show_errors', 'slice_error_report',
        'show_error_pixels', 'show_error_lines',
        'overlap_color', 'undefined_color', 'show_undefined_fill',
        'undefined_fill_color', 'error_contour_style',
    }
    supplied_diagnostic_options = diagnostic_options.intersection(kwargs)
    if supplied_diagnostic_options:
        names = ", ".join(sorted(supplied_diagnostic_options))
        raise TypeError(
            f"plot() no longer accepts geometry diagnostic option(s): {names}. "
            "Use errors=True for the standard plot, or model.analysis and "
            "the diagnostic overlay helpers for detailed evidence."
        )

    color_by = _normalize_color_by(color_by)

    # Default to z=0 if no plane specified
    has_axis = axis is not None or value is not None
    has_plane = origin is not None or normal is not None
    if not has_axis and not has_plane:
        axis = 'z'
        value = 0.0
    if has_axis and has_plane:
        raise ValueError("Specify either axis+value or origin+normal, not both")
    if axis is not None:
        axis = str(axis).lower()
        if axis not in ('x', 'y', 'z'):
            raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
        if value is None:
            raise ValueError("value is required when axis is specified")
    elif value is not None:
        raise ValueError("axis is required when value is specified")

    # Auto-detect bounds if not specified
    if bounds is None:
        bounds = (-10.0, 10.0, -10.0, 10.0)

    # Create figure if needed
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 8))
    else:
        fig = ax.get_figure()

    # Normalize resolution: accept a single int (applied to both axes) or
    # an explicit (h, v) tuple.
    if isinstance(resolution, int):
        resolution = (resolution, resolution)
    else:
        resolution = tuple(resolution)
        if len(resolution) != 2:
            raise ValueError(
                f"resolution must be an int or (h, v) tuple, got {resolution!r}"
            )

    # Get grid data for the slice.
    if axis == 'z':
        grid = model.slice.grid(axis="z", value=value, bounds=bounds,
                                resolution=resolution,
                                universe_depth=universe_depth)
        xlabel, ylabel = 'X', 'Y'
        auto_title = f'Z = {value}'
    elif axis == 'y':
        grid = model.slice.grid(axis="y", value=value, bounds=bounds,
                                resolution=resolution,
                                universe_depth=universe_depth)
        xlabel, ylabel = 'X', 'Z'
        auto_title = f'Y = {value}'
    elif axis == 'x':
        grid = model.slice.grid(axis="x", value=value, bounds=bounds,
                                resolution=resolution,
                                universe_depth=universe_depth)
        xlabel, ylabel = 'Y', 'Z'
        auto_title = f'X = {value}'
    elif origin is not None and normal is not None:
        if up is None:
            up = (0, 0, 1)
        grid = model.slice.grid(origin=origin, normal=normal, up=up,
                                bounds=bounds, resolution=resolution,
                                universe_depth=universe_depth)
        xlabel, ylabel = 'U', 'V'
        auto_title = f'Plane at {origin}'
    else:
        raise ValueError("Must specify axis+value or origin+normal")

    if color_by not in ('cell', 'material'):
        _add_color_by_fields(model, grid)

    if color_by in _CONTINUOUS_COLOR_FIELDS and 'cmap' not in kwargs:
        kwargs['cmap'] = 'viridis'

    # Plot using grid-based rendering
    ax = plot_slice_filled(
        grid,
        ax=ax,
        color_by=color_by,
        show_colorbar=show_colorbar,
        colorbar_orientation=colorbar_orientation,
        show_legend=show_legend,
        legend_ncol=legend_ncol,
        show_colors=show_colors,
        show_contours=show_contours,
        contour_color=contour_color,
        contour_width=contour_width,
        contour_style=contour_style,
        show_errors=False,
        title=auto_title if title is None else title,
        xlabel=xlabel,
        ylabel=ylabel,
        overlay=overlay,
        overlay_extent=overlay_extent,
        overlay_cmap=overlay_cmap,
        overlay_norm=overlay_norm,
        overlay_alpha=overlay_alpha,
        overlay_vmin=overlay_vmin,
        overlay_vmax=overlay_vmax,
        overlay_label=overlay_label,
        contour_by=contour_by,
        color_mapper=model_color_mapper(model),
        **kwargs
    )

    if show_cell_labels or show_material_labels or show_surface_labels:
        if 'nx' in grid and 'ny' in grid:
            n_h, n_v = grid['nx'], grid['ny']
            h_min, h_max = grid['x_min'], grid['x_max']
            v_min, v_max = grid['y_min'], grid['y_max']
        elif 'nx' in grid and 'nz' in grid:
            n_h, n_v = grid['nx'], grid['nz']
            h_min, h_max = grid['x_min'], grid['x_max']
            v_min, v_max = grid['z_min'], grid['z_max']
        elif 'ny' in grid and 'nz' in grid:
            n_h, n_v = grid['ny'], grid['nz']
            h_min, h_max = grid['y_min'], grid['y_max']
            v_min, v_max = grid['z_min'], grid['z_max']
        else:
            n_h, n_v = grid['nu'], grid['nv']
            h_min, h_max = grid['u_min'], grid['u_max']
            v_min, v_max = grid['v_min'], grid['v_max']

        surface_boxes = []

        def _cluster_surface_labels(labels):
            clusters = {}
            for label in labels:
                # Do not infer coincident causal provenance from a shared
                # raster pixel.  Only the native explicit group marker may
                # produce a stacked surface label.
                group_key = label.get('coincident_group')
                key = ('group', group_key) if group_key is not None else (
                    'label', int(label['id']), int(label['px']),
                    int(label['py']))
                clusters.setdefault(key, []).append(label)
            clustered = []
            for group in clusters.values():
                group = sorted(group, key=lambda item: item['id'])
                if len(group) == 1:
                    clustered.append(group[0])
                    continue
                label = dict(group[0])
                label['text'] = '\n'.join(f"S{item['id']}" for item in group)
                clustered.append(label)
            return clustered

        def _draw(labels, prefix, color, id_key='id'):
            for lbl in labels:
                px, py = float(lbl['px']), float(lbl['py'])
                text = lbl.get('text', f"{prefix}{lbl[id_key]}")
                display_px, display_py = px, py
                if prefix == 'S':
                    half_w = max(18.0, 4.0 * max(map(len, text.splitlines())) + 6.0)
                    half_h = 9.0 * len(text.splitlines())
                    placed = False
                    for ox, oy in ((0, 0), (0, 18), (0, -18), (18, 0), (-18, 0),
                                   (0, 36), (0, -36)):
                        tx, ty = px + ox, py + oy
                        if all(abs(tx - bx) >= half_w + bw or abs(ty - by) >= half_h + bh
                               for bx, by, bw, bh in surface_boxes):
                            display_px, display_py = tx, ty
                            surface_boxes.append((tx, ty, half_w, half_h))
                            placed = True
                            break
                    if not placed:
                        continue
                anchor_x = h_min + (px + 0.5) / n_h * (h_max - h_min)
                anchor_y = v_min + (py + 0.5) / n_v * (v_max - v_min)
                wx = h_min + (display_px + 0.5) / n_h * (h_max - h_min)
                wy = v_min + (display_py + 0.5) / n_v * (v_max - v_min)
                if prefix == 'S' and (display_px != px or display_py != py):
                    ax.plot((anchor_x, wx), (anchor_y, wy), color=color,
                            linewidth=1.0, alpha=0.9, zorder=4)
                ax.text(wx, wy, text,
                        ha='center', va='center', fontsize=8,
                        color='white', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2',
                                  facecolor=color, alpha=0.6))

        if show_cell_labels:
            _draw(model.slice.labels(grid, min_pixels=label_min_pixels,
                                     label_by='cell'), 'C', 'black')
        if show_material_labels:
            _draw(model.slice.labels(grid, min_pixels=label_min_pixels,
                                     label_by='material'), 'M', 'black')
        if show_surface_labels:
            _draw(_cluster_surface_labels(model.slice.surface_labels(
                      grid, margin=label_margin,
                      boundary_by='cell' if contour_by is None else contour_by,
                      method=surface_label_method)),
                  'S', 'darkred')

    if errors:
        error_report = _scan_plot_errors(
            model, axis=axis, value=value, origin=origin,
            normal=normal, up=up, bounds=bounds)
        plot_slice_error_report(ax, error_report)

    if save:
        _save_slice_figure(fig, (ax,), save, resolution)
    elif own_fig and not _is_inline_backend():
        plt.show()

    return ax


def plot_views(model: 'Model',
               bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
               save: Optional[str] = None,
               **kwargs):
    """Plot three orthogonal views (XY, XZ, YZ).

    Args:
        model: The geometry model.
        bounds: (xmin, xmax, ymin, ymax, zmin, zmax). Auto-detected if None.
        save: Save to file instead of displaying.
        **kwargs: Additional plotting options.

    Returns:
        Figure with three subplots.
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")

    model._ensure_sys()

    if bounds is None:
        bounds = (-10, 10, -10, 10, -10, 10)

    xmin, xmax, ymin, ymax, zmin, zmax = bounds

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # XY at z=0
    plot(model, axis='z', value=0, bounds=(xmin, xmax, ymin, ymax), ax=axes[0], **kwargs)
    axes[0].set_title('XY (z=0)')

    # XZ at y=0
    plot(model, axis='y', value=0, bounds=(xmin, xmax, zmin, zmax), ax=axes[1], **kwargs)
    axes[1].set_title('XZ (y=0)')

    # YZ at x=0
    plot(model, axis='x', value=0, bounds=(ymin, ymax, zmin, zmax), ax=axes[2], **kwargs)
    axes[2].set_title('YZ (x=0)')

    plt.tight_layout()

    if save:
        resolution = kwargs.get('resolution', 1000)
        if isinstance(resolution, int):
            resolution = (resolution, resolution)
        else:
            resolution = tuple(resolution)
        if len(resolution) != 2:
            raise ValueError(
                f"resolution must be an int or (h, v) tuple, got {resolution!r}"
            )
        _save_slice_figure(fig, axes, save, resolution)
    elif not _is_inline_backend():
        plt.show()

    return fig


# =============================================================================
# Nuclide cross-section plotting
# =============================================================================

# Common ENDF MT numbers -> human-readable labels (for integer reactions).
_MT_LABELS = {
    1: "total", 2: "elastic", 16: "(n,2n)", 17: "(n,3n)", 18: "fission",
    27: "absorption", 101: "disappearance", 102: "(n,γ)", 103: "(n,p)",
    107: "(n,α)",
}

# Named reactions -> either a Nuclide method name or an MT number.
# All entries are true cross sections (barns) so they share one y-axis.
_NAMED_REACTIONS = {
    "total":      ("xs_total", None),
    "elastic":    ("xs_elastic", None),
    "absorption": ("xs_absorption", None),
    "fission":    (None, 18),
    "capture":    (None, 102),
}


def _eval_nuclide_reaction(nuclide, reaction, grid):
    """Return ``(label, [xs...])`` for one reaction over an energy grid.

    ``reaction`` is a named reaction (see ``_NAMED_REACTIONS``) or an int
    ENDF MT number (evaluated via ``nuclide.xs_reaction``).
    """
    if isinstance(reaction, bool):
        raise TypeError("reaction must be a name or MT integer, not bool")
    if isinstance(reaction, int):
        label = _MT_LABELS.get(reaction, f"MT={reaction}")
        if hasattr(nuclide, "xs_values"):
            return label, nuclide.xs_values(reaction, grid)
        return label, [nuclide.xs_reaction(reaction, e) for e in grid]

    key = str(reaction).lower()
    if key not in _NAMED_REACTIONS:
        allowed = ", ".join(sorted(_NAMED_REACTIONS))
        raise ValueError(
            f"unknown reaction {reaction!r}; use an MT integer or one of: {allowed}"
        )
    method_name, mt = _NAMED_REACTIONS[key]
    if mt is not None:
        if hasattr(nuclide, "xs_values"):
            return key, nuclide.xs_values(mt, grid)
        return key, [nuclide.xs_reaction(mt, e) for e in grid]
    if hasattr(nuclide, "xs_values"):
        return key, nuclide.xs_values(key, grid)
    method = getattr(nuclide, method_name)
    return key, [method(e) for e in grid]


def plot_nuclide_xs(nuclide,
                    reactions=None,
                    *,
                    ax: Optional['Axes'] = None,
                    energy_range: Optional[Tuple[float, float]] = None,
                    loglog: bool = True,
                    save: Optional[str] = None,
                    title: Optional[str] = None,
                    **kwargs):
    """Plot a nuclide's microscopic cross sections (barns) vs energy (MeV).

    Args:
        nuclide: A ``Nuclide`` (anything exposing ``energy_grid()`` and the
            ``xs_*`` query methods).
        reactions: Reaction name(s) or ENDF MT number(s) to plot. Names:
            ``"total"``, ``"elastic"``, ``"absorption"``, ``"fission"``,
            ``"capture"``. Integers are treated as MT numbers. A single
            value or a list is accepted. Defaults to total/elastic/absorption
            (plus fission when the nuclide is fissile).
        ax: Existing Axes to draw on; a new figure is created if omitted.
        energy_range: Optional ``(emin, emax)`` in MeV restricting the grid.
        loglog: Use log-log axes (default True).
        save: Save the figure to this path instead of showing it.
        title: Plot title (defaults to the nuclide's ZAID).
        **kwargs: Forwarded to ``Axes.plot`` for every reaction line.

    Returns:
        The matplotlib ``Figure``.
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")

    if reactions is None:
        reactions = ["total", "elastic", "absorption"]
        if getattr(nuclide, "is_fissile", False):
            reactions.append("fission")
    elif isinstance(reactions, (str, int)):
        reactions = [reactions]

    grid = nuclide.energy_grid()
    if energy_range is not None:
        emin, emax = energy_range
        grid = [e for e in grid if emin <= e <= emax]
    if not grid:
        raise ValueError("no energy grid points in the requested range")

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    for reaction in reactions:
        label, ys = _eval_nuclide_reaction(nuclide, reaction, grid)
        ax.plot(grid, ys, label=label, **kwargs)

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("Energy (MeV)")
    ax.set_ylabel("Cross section (barns)")
    zaid = getattr(nuclide, "zaid", "nuclide")
    ax.set_title(title if title is not None else f"{zaid} cross sections")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    _finish_own_figure(fig, own_fig, save)
    return fig


def plot_material_xs(material,
                     xsdir,
                     reactions=None,
                     *,
                     density: Optional[float] = None,
                     density_unit: Optional[str] = None,
                     default_library: Optional[str] = None,
                     ax: Optional['Axes'] = None,
                     energy_range: Optional[Tuple[float, float]] = None,
                     loglog: bool = True,
                     save: Optional[str] = None,
                     title: Optional[str] = None,
                     **kwargs):
    """Plot a material's macroscopic cross sections (cm⁻¹) vs energy (MeV).

    The material's composition and density are converted to per-nuclide number
    densities (atoms/barn-cm), and each macroscopic cross section is summed as
    Σᵢ Nᵢ·σᵢ(E) over the union of the nuclides' energy grids.

    Args:
        material: A geometry ``Material``.
        xsdir: An ``XsDir`` (or a path string) providing the ACE data.
        reactions: Reaction name(s) or ENDF MT number(s) — same vocabulary as
            :func:`plot_nuclide_xs`. Defaults to total/elastic/absorption
            (plus fission when any constituent nuclide is fissile).
        density: Density magnitude; defaults to the material's stored density.
        density_unit: ``"g/cm3"`` or ``"atoms/b-cm"`` (see
            :func:`aleathor.nucdata.material_number_densities`).
        default_library: Library suffix for entries that lack one.
        ax: Existing Axes to draw on; a new figure is created if omitted.
        energy_range: Optional ``(emin, emax)`` in MeV restricting the grid.
        loglog: Use log-log axes (default True).
        save: Save the figure to this path instead of showing it.
        title: Plot title (defaults to the material's name/id).
        **kwargs: Forwarded to ``Axes.plot`` for every reaction line.

    Returns:
        The matplotlib ``Figure``.
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting")

    from .nucdata import material_number_densities
    components = material_number_densities(
        material, xsdir, density=density, density_unit=density_unit,
        default_library=default_library,
    )

    if reactions is None:
        reactions = ["total", "elastic", "absorption"]
        if any(getattr(nuc, "is_fissile", False) for nuc, _ in components):
            reactions.append("fission")
    elif isinstance(reactions, (str, int)):
        reactions = [reactions]

    grid = sorted(set().union(*(nuc.energy_grid() for nuc, _ in components)))
    if energy_range is not None:
        emin, emax = energy_range
        grid = [e for e in grid if emin <= e <= emax]
    if not grid:
        raise ValueError("no energy grid points in the requested range")

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    for reaction in reactions:
        macro = [0.0] * len(grid)
        label = None
        for nuc, number_density in components:
            label, micro = _eval_nuclide_reaction(nuc, reaction, grid)
            for k, sigma in enumerate(micro):
                macro[k] += number_density * sigma
        ax.plot(grid, macro, label=label, **kwargs)

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("Energy (MeV)")
    ax.set_ylabel("Macroscopic cross section (cm$^{-1}$)")
    name = getattr(material, "name", None) or f"material {getattr(material, 'id', '')}"
    ax.set_title(title if title is not None else f"{name} macroscopic cross sections")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    _finish_own_figure(fig, own_fig, save)
    return fig
