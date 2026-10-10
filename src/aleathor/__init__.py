# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""
aleathor: Constructive Solid Geometry for Nuclear Simulations

A Python package for building, manipulating, and exporting CSG geometries
compatible with MCNP and OpenMC.

Example:
    import aleathor as ath

    # Create geometry
    fuel = ath.Sphere(0, 0, 0, radius=5.0).interior()
    clad = ath.ZCylinder(0, 0, radius=5.5).interior() - fuel
    water = ath.RPP(-10, 10, -10, 10, -10, 10).interior() - fuel - clad

    # Create model
    model = ath.Model()
    model.add_cell(fuel, material=1, density=10.5, name="fuel")
    model.add_cell(clad, material=2, density=6.5, name="clad")
    model.add_cell(water, material=3, density=1.0, name="water")

    # Export
    model.export_mcnp("geometry.inp")
    model.export_openmc("geometry.xml")
    model.export_serpent("geometry.serp")
"""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _distribution_version

try:
    __version__ = _distribution_version("aleathor")
except _PackageNotFoundError:
    # A source checkout may be imported before package metadata is generated.
    __version__ = "unknown"

from .geometry import (
    Region,
    Halfspace,
    Intersection,
    Union,
    Complement,
)

from .surfaces import (
    Surface,
    Plane,
    XPlane,
    YPlane,
    ZPlane,
    Sphere,
    XCylinder,
    YCylinder,
    ZCylinder,
    XCone,
    YCone,
    ZCone,
    XTorus,
    YTorus,
    ZTorus,
    RPP,
    RCC,
    TRC,
    ELL,
    REC,
    WED,
    RHP,
    Box,
    Quadric,
)

from .model import (
    Model,
    Material,
    Transform,
    Universe,
    ValidationResult,
    RayCoverageResult,
)

from .diagnostics import (
    CERTIFICATION_SCHEMA,
    slice_diagnostic_certification,
)

from .io import (
    read_mcnp,
    read_mcnp_string,
    read_openmc,
    read_openmc_string,
    read_alea,
    read_alea_string,
    write_mcnp,
    write_openmc,
    write_serpent,
    write_alea,
)

from .lost_particles import (
    MCNP_LOST_PARTICLE_SCHEMA,
    MCNP_LOST_PARTICLE_ANALYSIS_SCHEMA,
    read_mcnp_lost_particles,
)

from .collections import (
    Cell,
    CellSimplificationResult,
    ModelSimplificationResult,
    CellVolumeEstimate,
    CellCollection,
    TraceResult,
    TraceSegment,
    TracePathEntry,
    VoidResult,
)

from .nucdata import (
    XsDir,
    Nuclide,
    ThermalScattering,
    NucMaterial,
    NuclearDataAudit,
    MacroscopicResponse,
    Multigroup,
    MacroscopicPhotonProductionMatrix,
    MacroscopicPhotonProductionCurve,
    PhotonSourceSpectrum,
    PhotonSourceAttribution,
    parse_zaid,
    reaction_classify,
)

from .colors import ColorMapper

from .viewer import (
    RaySliceResult,
    RaySliceValidationResult,
    SlicePlane,
    Viewport2D,
    SliceViewer,
    trace_ray_slice,
    validate_ray_slice,
    viewer,
    lost_particle_report_view,
)
from .viewer3d import ClipPlane, Viewer3D, Viewer3DState, viewer3d

def load(filename, *, format=None, populate_regions: bool = True) -> Model:
    """Load a geometry file, auto-detecting format.

    Supported formats:
    - MCNP input files (.inp, .i, .mcnp, or no extension)
    - OpenMC XML files (.xml)
    - native ALEA XML files (.alea.xml)

    Args:
        filename: Path to geometry file.
        format: Explicit ``"mcnp"``, ``"openmc"``, or ``"alea"`` override.
        populate_regions: Build lightweight Python region wrappers for every
            imported cell. Disable this for large, analysis-only models that
            use the native system directly.

    Returns:
        Model with loaded geometry

    Example:
        model = ath.load("input.inp")     # MCNP
        model = ath.load("geometry.xml")       # OpenMC
        model = ath.load("geometry.alea.xml")  # ALEA XML
    """
    from pathlib import Path
    path = Path(filename)
    ext = path.suffix.lower()

    supported = {"mcnp", "openmc", "alea"}
    if format is not None:
        if not isinstance(format, str):
            raise TypeError("format must be a string or None")
        format = format.lower()
        if format not in supported:
            expected = ", ".join(sorted(supported))
            raise ValueError(
                f"unknown input format {format!r}; expected one of: {expected}"
            )
    elif path.name.lower().endswith('.alea.xml'):
        format = "alea"
    elif ext == '.xml':
        format = "openmc"
    else:
        format = "mcnp"

    if format == 'alea':
        return read_alea(filename, populate_regions=populate_regions)
    if format == 'openmc':
        return read_openmc(filename, populate_regions=populate_regions)
    return read_mcnp(filename, populate_regions=populate_regions)

# Logging integration (routes C library logs to Python logging module)
try:
    import pyalea._alea as _alea
    # Log level constants
    LOG_NONE = _alea.LOG_NONE
    LOG_ERROR = _alea.LOG_ERROR
    LOG_WARN = _alea.LOG_WARN
    LOG_INFO = _alea.LOG_INFO
    LOG_DEBUG = _alea.LOG_DEBUG
    LOG_TRACE = _alea.LOG_TRACE
    PARALLEL_BACKEND = _alea.PARALLEL_BACKEND
    # Functions
    set_log_level = _alea.set_log_level
    get_log_level = _alea.get_log_level
    parallel_max_threads = _alea.parallel_max_threads
    set_parallel_threads = _alea.set_parallel_threads

    def enable_logging():
        """Enable logging at INFO level."""
        _alea.set_log_level(_alea.LOG_INFO)

    def disable_logging():
        """Disable logging."""
        _alea.set_log_level(_alea.LOG_NONE)

    HAS_NATIVE = True
except ImportError:
    HAS_NATIVE = False
    PARALLEL_BACKEND = "serial"
    LOG_NONE = LOG_ERROR = LOG_WARN = LOG_INFO = LOG_DEBUG = LOG_TRACE = 0
    def set_log_level(level): pass
    def get_log_level(): return 0
    def enable_logging(): pass
    def disable_logging(): pass
    def parallel_max_threads(): return 1
    def set_parallel_threads(threads):
        if not isinstance(threads, int) or isinstance(threads, bool) or threads < 0:
            raise ValueError("threads must be a non-negative integer")
        return 1

# Plotting helpers
try:
    from .plotting import (
        HAS_MATPLOTLIB as HAS_PLOTTING,
        plot_slice_curves,
        plot_slice_filled,
        plot_curve,
        plot_ray_path,
        plot_ray_slice,
        plot_ray_slice_segments,
        plot_validation_overlay,
        plot_validation_components,
        plot_validation_error_lines,
        plot_slice_error_report,
        plot_transition_critical_findings,
        validation_error_lines,
        count_surfaces,
        count_cells,
        count_materials,
        get_slice_stats,
        filter_boundary_curves,
        filter_boundary_curves_arbitrary,
        CELL_VOID,
        CELL_UNDEFINED,
        CELL_OVERLAP,
        GRID_ERROR_OK,
        GRID_ERROR_OVERLAP,
        GRID_ERROR_UNDEFINED,
    )
except ImportError:
    HAS_PLOTTING = False

__all__ = [
    # Geometry
    'Region',
    'Halfspace',
    'Intersection',
    'Union',
    'Complement',
    # Surfaces
    'Surface',
    'Plane',
    'XPlane',
    'YPlane',
    'ZPlane',
    'Sphere',
    'XCylinder',
    'YCylinder',
    'ZCylinder',
    'XCone',
    'YCone',
    'ZCone',
    'XTorus',
    'YTorus',
    'ZTorus',
    'RPP',
    'RCC',
    'TRC',
    'ELL',
    'REC',
    'WED',
    'RHP',
    'Box',
    'Quadric',
    # Model
    'Model',
    'Cell',
    'CellSimplificationResult',
    'ModelSimplificationResult',
    'CellVolumeEstimate',
    'Material',
    'Transform',
    'Universe',
    'ValidationResult',
    'RayCoverageResult',
    'RaySliceValidationResult',
    'CERTIFICATION_SCHEMA',
    'slice_diagnostic_certification',
    # I/O
    'load',
    'read_mcnp',
    'read_mcnp_string',
    'read_openmc',
    'read_openmc_string',
    'read_alea',
    'read_alea_string',
    'write_mcnp',
    'write_openmc',
    'write_serpent',
    'write_alea',
    'read_mcnp_lost_particles',
    'MCNP_LOST_PARTICLE_SCHEMA',
    'MCNP_LOST_PARTICLE_ANALYSIS_SCHEMA',
    # Collections
    'CellCollection',
    'TraceResult',
    'TraceSegment',
    'TracePathEntry',
    'VoidResult',
    # Logging
    'LOG_NONE',
    'LOG_ERROR',
    'LOG_WARN',
    'LOG_INFO',
    'LOG_DEBUG',
    'LOG_TRACE',
    'set_log_level',
    'get_log_level',
    'enable_logging',
    'disable_logging',
    # Parallel runtime
    'PARALLEL_BACKEND',
    'parallel_max_threads',
    'set_parallel_threads',
    # Plotting (optional, analytical)
    'plot_slice_curves',
    'plot_slice_filled',
    'plot_curve',
    'plot_ray_path',
    'plot_ray_slice',
    'plot_ray_slice_segments',
    'plot_validation_overlay',
    'plot_validation_components',
    'plot_validation_error_lines',
    'plot_slice_error_report',
    'plot_transition_critical_findings',
    'validation_error_lines',
    # Counting functions
    'count_surfaces',
    'count_cells',
    'count_materials',
    'get_slice_stats',
    # Curve filtering
    'filter_boundary_curves',
    'filter_boundary_curves_arbitrary',
    'CELL_VOID',
    'CELL_UNDEFINED',
    'CELL_OVERLAP',
    # Grid error constants
    'GRID_ERROR_OK',
    'GRID_ERROR_OVERLAP',
    'GRID_ERROR_UNDEFINED',
    # Nuclear data
    'XsDir',
    'Nuclide',
    'ThermalScattering',
    'NucMaterial',
    'NuclearDataAudit',
    'MacroscopicResponse',
    'Multigroup',
    'MacroscopicPhotonProductionMatrix',
    'MacroscopicPhotonProductionCurve',
    'PhotonSourceSpectrum',
    'PhotonSourceAttribution',
    'parse_zaid',
    'reaction_classify',
    # Viewer
    'RaySliceResult',
    'ColorMapper',
    'SlicePlane',
    'Viewport2D',
    'ClipPlane',
    'SliceViewer',
    'Viewer3DState',
    'Viewer3D',
    'trace_ray_slice',
    'validate_ray_slice',
    'viewer',
    'viewer3d',
    'lost_particle_report_view',
]

# Optional plotting names are only public when their dependency is present.
# Keeping ``__all__`` truthful also makes ``from aleathor import *`` usable in
# a core-only installation.
__all__ = [
    name for name in __all__
    if name in globals() and (HAS_PLOTTING or not name.startswith('plot_'))
]
