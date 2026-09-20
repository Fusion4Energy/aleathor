# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""
Surface definitions for CSG geometry.

Surfaces divide space into two halfspaces (positive and negative).
Use surface.positive() / surface.negative() or +surface / -surface
to get regions.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple, Optional
from functools import wraps
import math
import pyalea as _pyalea


def _native_evaluate(primitive: str, parameters: Tuple[float, ...],
                     point: Tuple[float, float, float]) -> float:
    """Evaluate a built-in surface through libalea's checked public API."""
    evaluator = getattr(_pyalea, 'primitive_evaluate', None)
    if evaluator is None:
        raise RuntimeError(
            "pyalea does not provide primitive_evaluate; rebuild aleathor "
            "against its bundled libalea sources")
    return evaluator(getattr(_pyalea, f"PRIMITIVE_{primitive}"),
                     parameters, point)


class Surface(ABC):
    """Abstract base class for surfaces.

    A surface divides 3D space into two regions (halfspaces).
    The sign convention is:
        - Positive halfspace: f(x,y,z) > 0
        - Negative halfspace: f(x,y,z) < 0

    For closed surfaces (sphere, cylinder, cone):
        - Negative = inside
        - Positive = outside

    Surfaces are immutable after construction. To change parameters,
    create a new surface instead.

    Attributes:
        id: Surface ID (assigned when added to model).
        name: Optional human-readable name.
        boundary: Boundary condition ('transmissive', 'reflective', 'vacuum').
    """

    _next_id = 1  # Auto-increment ID counter
    _frozen = False

    def __init__(self, name: Optional[str] = None,
                 boundary: str = 'transmissive',
                 surface_id: Optional[int] = None):
        """
        Args:
            name: Optional name for the surface.
            boundary: Boundary condition type.
            surface_id: Optional explicit surface ID.
        """
        if boundary not in {'transmissive', 'reflective', 'vacuum'}:
            raise ValueError(
                "boundary must be 'transmissive', 'reflective', or 'vacuum'")
        self.name = name
        self.boundary = boundary

        if surface_id is not None:
            if isinstance(surface_id, bool) or not isinstance(surface_id, int):
                raise TypeError("surface_id must be a positive integer")
            if surface_id <= 0:
                raise ValueError("surface_id must be a positive integer")
            self.id = surface_id
            Surface._next_id = max(Surface._next_id, surface_id + 1)
        else:
            self.id = Surface._next_id
            Surface._next_id += 1

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        original_init = cls.__init__

        @wraps(original_init)
        def frozen_init(self, *args, **kw):
            object.__setattr__(self, '_init_depth', getattr(self, '_init_depth', 0) + 1)
            try:
                original_init(self, *args, **kw)
            finally:
                depth = self._init_depth - 1
                object.__setattr__(self, '_init_depth', depth)
                if depth == 0:
                    object.__setattr__(self, '_frozen', True)

        cls.__init__ = frozen_init

    def __setattr__(self, name, value):
        if self._frozen:
            raise AttributeError(
                f"Cannot modify '{name}' on a frozen {self.__class__.__name__}. "
                f"Surfaces are immutable — create a new one instead."
            )
        object.__setattr__(self, name, value)

    @abstractmethod
    def evaluate(self, point: Tuple[float, float, float]) -> float:
        """Evaluate the signed implicit function at a point.

        Returns positive value if point is on positive side,
        negative if on negative side, zero if on surface.
        The magnitude is not generally a Euclidean distance.
        """
        pass

    @abstractmethod
    def _get_type(self) -> str:
        """Get surface type string for export."""
        pass

    @abstractmethod
    def _get_params(self) -> Tuple:
        """Get surface parameters for export."""
        pass

    def positive(self) -> 'Halfspace':
        """Get positive halfspace (f(x,y,z) > 0)."""
        from .geometry import Halfspace
        return Halfspace(self, positive=True)

    def negative(self) -> 'Halfspace':
        """Get negative halfspace (f(x,y,z) < 0)."""
        from .geometry import Halfspace
        return Halfspace(self, positive=False)

    def interior(self) -> 'Halfspace':
        """Get interior (negative halfspace). Alias for negative()."""
        return self.negative()

    def exterior(self) -> 'Halfspace':
        """Get exterior (positive halfspace). Alias for positive()."""
        return self.positive()

    def __pos__(self) -> 'Halfspace':
        """Positive halfspace: +surface"""
        return self.positive()

    def __neg__(self) -> 'Halfspace':
        """Negative halfspace: -surface"""
        return self.negative()

    def __repr__(self) -> str:
        fields = [f"id={self.id}"]
        for name, value in self.__dict__.items():
            if name.startswith('_') or name in {'id', 'name', 'boundary'}:
                continue
            fields.append(f"{name}={value!r}")

        if self.boundary != 'transmissive':
            fields.append(f"boundary={self.boundary!r}")
        if self.name:
            fields.append(f"name={self.name!r}")

        return f"{self.__class__.__name__}({', '.join(fields)})"


class Plane(Surface):
    """General plane: ax + by + cz = d

    The sign convention is: f(x,y,z) = ax + by + cz - d
        - Positive halfspace: ax + by + cz > d (in direction of normal)
        - Negative halfspace: ax + by + cz < d (opposite to normal)
    """

    def __init__(self, a: float, b: float, c: float, d: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            a, b, c: Normal vector components.
            d: Distance from origin (ax + by + cz = d).
            name: Optional surface name.
        """
        super().__init__(name=name, **kwargs)
        # Normalize
        norm = math.sqrt(a*a + b*b + c*c)
        if norm < 1e-10:
            raise ValueError("Plane normal vector cannot be zero")
        self.a = a / norm
        self.b = b / norm
        self.c = c / norm
        self.d = d / norm

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'PLANE', (self.a, self.b, self.c, -self.d), point)

    def _get_type(self) -> str:
        return 'P'

    def _get_params(self) -> Tuple:
        return (self.a, self.b, self.c, self.d)


class XPlane(Plane):
    """Plane perpendicular to X axis: x = x0"""

    def __init__(self, x0: float, name: Optional[str] = None, **kwargs):
        """
        Args:
            x0: X coordinate of plane.
        """
        super().__init__(1, 0, 0, x0, name=name, **kwargs)
        self.x0 = x0

    def _get_type(self) -> str:
        return 'PX'

    def _get_params(self) -> Tuple:
        return (self.x0,)


class YPlane(Plane):
    """Plane perpendicular to Y axis: y = y0"""

    def __init__(self, y0: float, name: Optional[str] = None, **kwargs):
        """
        Args:
            y0: Y coordinate of plane.
        """
        super().__init__(0, 1, 0, y0, name=name, **kwargs)
        self.y0 = y0

    def _get_type(self) -> str:
        return 'PY'

    def _get_params(self) -> Tuple:
        return (self.y0,)


class ZPlane(Plane):
    """Plane perpendicular to Z axis: z = z0"""

    def __init__(self, z0: float, name: Optional[str] = None, **kwargs):
        """
        Args:
            z0: Z coordinate of plane.
        """
        super().__init__(0, 0, 1, z0, name=name, **kwargs)
        self.z0 = z0

    def _get_type(self) -> str:
        return 'PZ'

    def _get_params(self) -> Tuple:
        return (self.z0,)


class Sphere(Surface):
    """Sphere: (x-x0)² + (y-y0)² + (z-z0)² = R²

    Sign convention:
        - Negative: inside sphere (r < R)
        - Positive: outside sphere (r > R)
    """

    def __init__(self, x0: float, y0: float, z0: float, radius: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            x0, y0, z0: Center coordinates.
            radius: Sphere radius.
        """
        super().__init__(name=name, **kwargs)
        if radius <= 0:
            raise ValueError("Sphere radius must be positive")
        self.x0 = x0
        self.y0 = y0
        self.z0 = z0
        self.radius = radius

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'SPHERE', (self.x0, self.y0, self.z0, self.radius), point)

    def _get_type(self) -> str:
        if abs(self.x0) < 1e-10 and abs(self.y0) < 1e-10 and abs(self.z0) < 1e-10:
            return 'SO'  # Sphere centered at origin
        return 'S'

    def _get_params(self) -> Tuple:
        if self._get_type() == 'SO':
            return (self.radius,)
        return (self.x0, self.y0, self.z0, self.radius)


class XCylinder(Surface):
    """Infinite cylinder along X axis: (y-y0)² + (z-z0)² = R²"""

    def __init__(self, y0: float, z0: float, radius: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            y0, z0: Center in YZ plane.
            radius: Cylinder radius.
        """
        super().__init__(name=name, **kwargs)
        if radius <= 0:
            raise ValueError("Cylinder radius must be positive")
        self.y0 = y0
        self.z0 = z0
        self.radius = radius

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'CYLINDER_X', (self.y0, self.z0, self.radius), point)

    def _get_type(self) -> str:
        if abs(self.y0) < 1e-10 and abs(self.z0) < 1e-10:
            return 'CX'
        return 'C/X'

    def _get_params(self) -> Tuple:
        if self._get_type() == 'CX':
            return (self.radius,)
        return (self.y0, self.z0, self.radius)


class YCylinder(Surface):
    """Infinite cylinder along Y axis: (x-x0)² + (z-z0)² = R²"""

    def __init__(self, x0: float, z0: float, radius: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            x0, z0: Center in XZ plane.
            radius: Cylinder radius.
        """
        super().__init__(name=name, **kwargs)
        if radius <= 0:
            raise ValueError("Cylinder radius must be positive")
        self.x0 = x0
        self.z0 = z0
        self.radius = radius

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'CYLINDER_Y', (self.x0, self.z0, self.radius), point)

    def _get_type(self) -> str:
        if abs(self.x0) < 1e-10 and abs(self.z0) < 1e-10:
            return 'CY'
        return 'C/Y'

    def _get_params(self) -> Tuple:
        if self._get_type() == 'CY':
            return (self.radius,)
        return (self.x0, self.z0, self.radius)


class ZCylinder(Surface):
    """Infinite cylinder along Z axis: (x-x0)² + (y-y0)² = R²"""

    def __init__(self, x0: float, y0: float, radius: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            x0, y0: Center in XY plane.
            radius: Cylinder radius.
        """
        super().__init__(name=name, **kwargs)
        if radius <= 0:
            raise ValueError("Cylinder radius must be positive")
        self.x0 = x0
        self.y0 = y0
        self.radius = radius

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'CYLINDER_Z', (self.x0, self.y0, self.radius), point)

    def _get_type(self) -> str:
        if abs(self.x0) < 1e-10 and abs(self.y0) < 1e-10:
            return 'CZ'
        return 'C/Z'

    def _get_params(self) -> Tuple:
        if self._get_type() == 'CZ':
            return (self.radius,)
        return (self.x0, self.y0, self.radius)


class XCone(Surface):
    """Cone along X axis: (y-y0)²/t² + (z-z0)²/t² = (x-x0)²"""

    def __init__(self, x0: float, y0: float, z0: float, t_sq: float,
                 sheet: int = 0, name: Optional[str] = None, **kwargs):
        """
        Args:
            x0, y0, z0: Apex coordinates.
            t_sq: tan²(half-angle).
            sheet: Sheet selection (+1, -1, or 0 for both).
        """
        super().__init__(name=name, **kwargs)
        if t_sq < 0:
            raise ValueError("cone t_sq must be non-negative")
        if sheet not in (-1, 0, 1):
            raise ValueError("cone sheet must be -1, 0, or 1")
        self.x0, self.y0, self.z0 = x0, y0, z0
        self.t_sq = t_sq
        self.sheet = sheet

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'CONE_X', (self.x0, self.y0, self.z0, self.t_sq, self.sheet), point)

    def _get_type(self) -> str:
        return 'KX'

    def _get_params(self) -> Tuple:
        return (self.x0, self.t_sq, self.sheet)


class YCone(Surface):
    """Cone along Y axis."""

    def __init__(self, x0: float, y0: float, z0: float, t_sq: float,
        sheet: int = 0, name: Optional[str] = None, **kwargs):
        super().__init__(name=name, **kwargs)
        if t_sq < 0:
            raise ValueError("cone t_sq must be non-negative")
        if sheet not in (-1, 0, 1):
            raise ValueError("cone sheet must be -1, 0, or 1")
        self.x0, self.y0, self.z0 = x0, y0, z0
        self.t_sq = t_sq
        self.sheet = sheet

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'CONE_Y', (self.x0, self.y0, self.z0, self.t_sq, self.sheet), point)

    def _get_type(self) -> str:
        return 'KY'

    def _get_params(self) -> Tuple:
        return (self.y0, self.t_sq, self.sheet)


class ZCone(Surface):
    """Cone along Z axis."""

    def __init__(self, x0: float, y0: float, z0: float, t_sq: float,
        sheet: int = 0, name: Optional[str] = None, **kwargs):
        super().__init__(name=name, **kwargs)
        if t_sq < 0:
            raise ValueError("cone t_sq must be non-negative")
        if sheet not in (-1, 0, 1):
            raise ValueError("cone sheet must be -1, 0, or 1")
        self.x0, self.y0, self.z0 = x0, y0, z0
        self.t_sq = t_sq
        self.sheet = sheet

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'CONE_Z', (self.x0, self.y0, self.z0, self.t_sq, self.sheet), point)

    def _get_type(self) -> str:
        return 'KZ'

    def _get_params(self) -> Tuple:
        return (self.z0, self.t_sq, self.sheet)


class RPP(Surface):
    """Axis-aligned rectangular parallelepiped (RPP macrobody).

    Defined by its extent in each dimension. Unlike other surfaces,
    RPP is a closed region. Use rpp.interior() to get the inside region.
    """

    def __init__(self, xmin: float, xmax: float,
                 ymin: float, ymax: float,
                 zmin: float, zmax: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            xmin, xmax: X extent.
            ymin, ymax: Y extent.
            zmin, zmax: Z extent.
        """
        super().__init__(name=name, **kwargs)
        if xmin >= xmax or ymin >= ymax or zmin >= zmax:
            raise ValueError("RPP min values must be less than max values")
        self.xmin, self.xmax = xmin, xmax
        self.ymin, self.ymax = ymin, ymax
        self.zmin, self.zmax = zmin, zmax

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'RPP', (self.xmin, self.xmax, self.ymin, self.ymax,
                    self.zmin, self.zmax), point)

    def _get_type(self) -> str:
        return 'RPP'

    def _get_params(self) -> Tuple:
        return (self.xmin, self.xmax, self.ymin, self.ymax, self.zmin, self.zmax)

    @property
    def center(self) -> Tuple[float, float, float]:
        """Get box center."""
        return (
            (self.xmin + self.xmax) / 2,
            (self.ymin + self.ymax) / 2,
            (self.zmin + self.zmax) / 2
        )

    @property
    def dimensions(self) -> Tuple[float, float, float]:
        """Get box dimensions (dx, dy, dz)."""
        return (
            self.xmax - self.xmin,
            self.ymax - self.ymin,
            self.zmax - self.zmin
        )


class RCC(Surface):
    """Right Circular Cylinder macrobody.

    Defined by base point, height vector, and radius.
    """

    def __init__(self, base_x: float, base_y: float, base_z: float,
                 height_x: float, height_y: float, height_z: float,
                 radius: float, name: Optional[str] = None, **kwargs):
        """
        Args:
            base_x, base_y, base_z: Base center point.
            height_x, height_y, height_z: Height vector (direction * length).
            radius: Cylinder radius.
        """
        super().__init__(name=name, **kwargs)
        if radius <= 0:
            raise ValueError("RCC radius must be positive")
        self.base_x, self.base_y, self.base_z = base_x, base_y, base_z
        self.height_x, self.height_y, self.height_z = height_x, height_y, height_z
        self.radius = radius

        # Pre-compute normalized axis
        h = math.sqrt(height_x**2 + height_y**2 + height_z**2)
        if h < 1e-10:
            raise ValueError("RCC height vector cannot be zero")
        self._axis = (height_x/h, height_y/h, height_z/h)
        self._height = h

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'RCC', (self.base_x, self.base_y, self.base_z,
                    self.height_x, self.height_y, self.height_z,
                    self.radius), point)

    def _get_type(self) -> str:
        return 'RCC'

    def _get_params(self) -> Tuple:
        return (self.base_x, self.base_y, self.base_z,
                self.height_x, self.height_y, self.height_z,
                self.radius)


class ZTorus(Surface):
    """Torus with axis along Z: ((√(x²+y²) - R)² + z²) = r²

    A torus (donut shape) centered at a point with major radius R
    and minor radius r.
    """

    def __init__(self, x0: float, y0: float, z0: float,
                 major_radius: float, minor_radius: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            x0, y0, z0: Center of torus.
            major_radius: Distance from center to tube center (R).
            minor_radius: Radius of the tube (r).
        """
        super().__init__(name=name, **kwargs)
        if major_radius <= 0 or minor_radius <= 0:
            raise ValueError("Torus radii must be positive")
        self.x0, self.y0, self.z0 = x0, y0, z0
        self.major_radius = major_radius
        self.minor_radius = minor_radius

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'TORUS_Z', (self.x0, self.y0, self.z0,
                        self.major_radius, self.minor_radius), point)

    def _get_type(self) -> str:
        return 'TZ'

    def _get_params(self) -> Tuple:
        return (self.x0, self.y0, self.z0, self.major_radius, self.minor_radius)


class XTorus(Surface):
    """Torus with axis along X."""

    def __init__(self, x0: float, y0: float, z0: float,
                 major_radius: float, minor_radius: float,
                 name: Optional[str] = None, **kwargs):
        super().__init__(name=name, **kwargs)
        if major_radius <= 0 or minor_radius <= 0:
            raise ValueError("Torus radii must be positive")
        self.x0, self.y0, self.z0 = x0, y0, z0
        self.major_radius = major_radius
        self.minor_radius = minor_radius

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'TORUS_X', (self.x0, self.y0, self.z0,
                        self.major_radius, self.minor_radius), point)

    def _get_type(self) -> str:
        return 'TX'

    def _get_params(self) -> Tuple:
        return (self.x0, self.y0, self.z0, self.major_radius, self.minor_radius)


class YTorus(Surface):
    """Torus with axis along Y."""

    def __init__(self, x0: float, y0: float, z0: float,
                 major_radius: float, minor_radius: float,
                 name: Optional[str] = None, **kwargs):
        super().__init__(name=name, **kwargs)
        if major_radius <= 0 or minor_radius <= 0:
            raise ValueError("Torus radii must be positive")
        self.x0, self.y0, self.z0 = x0, y0, z0
        self.major_radius = major_radius
        self.minor_radius = minor_radius

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'TORUS_Y', (self.x0, self.y0, self.z0,
                        self.major_radius, self.minor_radius), point)

    def _get_type(self) -> str:
        return 'TY'

    def _get_params(self) -> Tuple:
        return (self.x0, self.y0, self.z0, self.major_radius, self.minor_radius)


class Quadric(Surface):
    """General quadric surface (GQ).

    Ax² + By² + Cz² + Dxy + Eyz + Fzx + Gx + Hy + Jz + K = 0

    This is the most general second-degree surface and can represent
    any conic section: ellipsoid, hyperboloid, paraboloid, cone, cylinder, etc.
    """

    def __init__(self, A: float, B: float, C: float,
                 D: float, E: float, F: float,
                 G: float, H: float, J: float, K: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            A, B, C: Coefficients of x², y², z²
            D, E, F: Coefficients of xy, yz, zx
            G, H, J: Coefficients of x, y, z
            K: Constant term
        """
        super().__init__(name=name, **kwargs)
        self.A, self.B, self.C = A, B, C
        self.D, self.E, self.F = D, E, F
        self.G, self.H, self.J = G, H, J
        self.K = K

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'QUADRIC', (self.A, self.B, self.C, self.D, self.E, self.F,
                        self.G, self.H, self.J, self.K), point)

    def _get_type(self) -> str:
        return 'GQ'

    def _get_params(self) -> Tuple:
        return (self.A, self.B, self.C, self.D, self.E, self.F,
                self.G, self.H, self.J, self.K)


class TRC(Surface):
    """Truncated Right Cone macrobody.

    A cone frustum defined by base center, height vector, and two radii.
    """

    def __init__(self, base_x: float, base_y: float, base_z: float,
                 height_x: float, height_y: float, height_z: float,
                 base_radius: float, top_radius: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            base_x, base_y, base_z: Base center point.
            height_x, height_y, height_z: Height vector to top center.
            base_radius: Radius at base.
            top_radius: Radius at top.
        """
        super().__init__(name=name, **kwargs)
        if base_radius <= 0 or top_radius < 0:
            raise ValueError("TRC radii must be non-negative (base > 0)")
        self.base_x, self.base_y, self.base_z = base_x, base_y, base_z
        self.height_x, self.height_y, self.height_z = height_x, height_y, height_z
        self.base_radius = base_radius
        self.top_radius = top_radius

        h = math.sqrt(height_x**2 + height_y**2 + height_z**2)
        if h < 1e-10:
            raise ValueError("TRC height vector cannot be zero")
        self._height = h
        self._axis = (height_x/h, height_y/h, height_z/h)

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'TRC', (self.base_x, self.base_y, self.base_z,
                    self.height_x, self.height_y, self.height_z,
                    self.base_radius, self.top_radius), point)

    def _get_type(self) -> str:
        return 'TRC'

    def _get_params(self) -> Tuple:
        return (self.base_x, self.base_y, self.base_z,
                self.height_x, self.height_y, self.height_z,
                self.base_radius, self.top_radius)


class ELL(Surface):
    """Ellipsoid macrobody.

    Defined by two focus points and the major axis length.
    """

    def __init__(self, v1_x: float, v1_y: float, v1_z: float,
                 v2_x: float, v2_y: float, v2_z: float,
                 major_axis_len: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            v1_x, v1_y, v1_z: First focus point.
            v2_x, v2_y, v2_z: Second focus point.
            major_axis_len: Length of major axis (2a).
        """
        super().__init__(name=name, **kwargs)
        self.v1_x, self.v1_y, self.v1_z = v1_x, v1_y, v1_z
        self.v2_x, self.v2_y, self.v2_z = v2_x, v2_y, v2_z
        self.major_axis_len = major_axis_len

        # Distance between foci
        dx = v2_x - v1_x
        dy = v2_y - v1_y
        dz = v2_z - v1_z
        self._focal_dist = math.sqrt(dx*dx + dy*dy + dz*dz)

        if major_axis_len <= self._focal_dist:
            raise ValueError("Major axis must be longer than distance between foci")

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'ELL', (self.v1_x, self.v1_y, self.v1_z,
                    self.v2_x, self.v2_y, self.v2_z,
                    self.major_axis_len), point)

    def _get_type(self) -> str:
        return 'ELL'

    def _get_params(self) -> Tuple:
        return (self.v1_x, self.v1_y, self.v1_z,
                self.v2_x, self.v2_y, self.v2_z,
                self.major_axis_len)


class REC(Surface):
    """Right Elliptical Cylinder macrobody.

    A cylinder with elliptical cross-section.
    """

    def __init__(self, base_x: float, base_y: float, base_z: float,
                 height_x: float, height_y: float, height_z: float,
                 axis1_x: float, axis1_y: float, axis1_z: float,
                 axis2_x: float, axis2_y: float, axis2_z: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            base_x, base_y, base_z: Base center point.
            height_x, height_y, height_z: Height vector.
            axis1_x, axis1_y, axis1_z: First ellipse semi-axis vector.
            axis2_x, axis2_y, axis2_z: Second ellipse semi-axis vector.
        """
        super().__init__(name=name, **kwargs)
        self.base_x, self.base_y, self.base_z = base_x, base_y, base_z
        self.height_x, self.height_y, self.height_z = height_x, height_y, height_z
        self.axis1_x, self.axis1_y, self.axis1_z = axis1_x, axis1_y, axis1_z
        self.axis2_x, self.axis2_y, self.axis2_z = axis2_x, axis2_y, axis2_z

        self._height = math.sqrt(height_x**2 + height_y**2 + height_z**2)
        self._a = math.sqrt(axis1_x**2 + axis1_y**2 + axis1_z**2)
        self._b = math.sqrt(axis2_x**2 + axis2_y**2 + axis2_z**2)
        if min(self._height, self._a, self._b) < 1e-10:
            raise ValueError("REC height and ellipse axes must be non-zero")
        h = (height_x, height_y, height_z)
        a = (axis1_x, axis1_y, axis1_z)
        b = (axis2_x, axis2_y, axis2_z)
        scale = self._height * max(self._a, self._b)
        if (abs(sum(x*y for x, y in zip(h, a))) > 1e-9 * scale
                or abs(sum(x*y for x, y in zip(h, b))) > 1e-9 * scale
                or abs(sum(x*y for x, y in zip(a, b))) > 1e-9*self._a*self._b):
            raise ValueError("REC height and ellipse axes must be perpendicular")

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'REC', (self.base_x, self.base_y, self.base_z,
                    self.height_x, self.height_y, self.height_z,
                    self.axis1_x, self.axis1_y, self.axis1_z,
                    self.axis2_x, self.axis2_y, self.axis2_z), point)

    def _get_type(self) -> str:
        return 'REC'

    def _get_params(self) -> Tuple:
        return (self.base_x, self.base_y, self.base_z,
                self.height_x, self.height_y, self.height_z,
                self.axis1_x, self.axis1_y, self.axis1_z,
                self.axis2_x, self.axis2_y, self.axis2_z)


class WED(Surface):
    """Wedge macrobody.

    A triangular prism (wedge) defined by a vertex and three edge vectors.
    """

    def __init__(self, vertex_x: float, vertex_y: float, vertex_z: float,
                 v1_x: float, v1_y: float, v1_z: float,
                 v2_x: float, v2_y: float, v2_z: float,
                 v3_x: float, v3_y: float, v3_z: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            vertex_x, vertex_y, vertex_z: Base vertex of wedge.
            v1_x, v1_y, v1_z: First edge vector (forms base triangle).
            v2_x, v2_y, v2_z: Second edge vector (forms base triangle).
            v3_x, v3_y, v3_z: Height vector (prism extrusion direction).
        """
        super().__init__(name=name, **kwargs)
        self.vertex_x, self.vertex_y, self.vertex_z = vertex_x, vertex_y, vertex_z
        self.v1_x, self.v1_y, self.v1_z = v1_x, v1_y, v1_z
        self.v2_x, self.v2_y, self.v2_z = v2_x, v2_y, v2_z
        self.v3_x, self.v3_y, self.v3_z = v3_x, v3_y, v3_z
        vectors = [(v1_x, v1_y, v1_z), (v2_x, v2_y, v2_z),
                   (v3_x, v3_y, v3_z)]
        self._lengths = tuple(math.sqrt(sum(x*x for x in v)) for v in vectors)
        if min(self._lengths) < 1e-10:
            raise ValueError("WED edge vectors must be non-zero")
        for i, j in ((0, 1), (0, 2), (1, 2)):
            dot = sum(a*b for a, b in zip(vectors[i], vectors[j]))
            if abs(dot) > 1e-9*self._lengths[i]*self._lengths[j]:
                raise ValueError("WED edge vectors must be perpendicular")

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'WED', (self.vertex_x, self.vertex_y, self.vertex_z,
                    self.v1_x, self.v1_y, self.v1_z,
                    self.v2_x, self.v2_y, self.v2_z,
                    self.v3_x, self.v3_y, self.v3_z), point)

    def _get_type(self) -> str:
        return 'WED'

    def _get_params(self) -> Tuple:
        return (self.vertex_x, self.vertex_y, self.vertex_z,
                self.v1_x, self.v1_y, self.v1_z,
                self.v2_x, self.v2_y, self.v2_z,
                self.v3_x, self.v3_y, self.v3_z)


class RHP(Surface):
    """Right Hexagonal Prism macrobody.

    A hexagonal prism defined by base center, height vector, and
    up to three vectors from its axis to opposite facet pairs.
    """

    def __init__(self, base_x: float, base_y: float, base_z: float,
                 height_x: float, height_y: float, height_z: float,
                 r1_x: float, r1_y: float, r1_z: float,
                 r2_x: float, r2_y: float, r2_z: float,
                 r3_x: float, r3_y: float, r3_z: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            base_x, base_y, base_z: Base center point.
            height_x, height_y, height_z: Height vector.
            r1, r2, r3: Axis-to-facet-center vectors. For a regular hexagon,
                r2 and r3 may be zero and are derived from r1.
        """
        super().__init__(name=name, **kwargs)
        self.base_x, self.base_y, self.base_z = base_x, base_y, base_z
        self.height_x, self.height_y, self.height_z = height_x, height_y, height_z
        self.r1_x, self.r1_y, self.r1_z = r1_x, r1_y, r1_z
        self.r2_x, self.r2_y, self.r2_z = r2_x, r2_y, r2_z
        self.r3_x, self.r3_y, self.r3_z = r3_x, r3_y, r3_z
        if math.sqrt(height_x**2 + height_y**2 + height_z**2) < 1e-10:
            raise ValueError("RHP height vector must be non-zero")
        if math.sqrt(r1_x**2 + r1_y**2 + r1_z**2) < 1e-10:
            raise ValueError("RHP first radial vector must be non-zero")

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'RHP', (self.base_x, self.base_y, self.base_z,
                    self.height_x, self.height_y, self.height_z,
                    self.r1_x, self.r1_y, self.r1_z,
                    self.r2_x, self.r2_y, self.r2_z,
                    self.r3_x, self.r3_y, self.r3_z), point)

    def _get_type(self) -> str:
        return 'RHP'

    def _get_params(self) -> Tuple:
        return (self.base_x, self.base_y, self.base_z,
                self.height_x, self.height_y, self.height_z,
                self.r1_x, self.r1_y, self.r1_z,
                self.r2_x, self.r2_y, self.r2_z,
                self.r3_x, self.r3_y, self.r3_z)


class Box(Surface):
    """General box macrobody (arbitrarily oriented).

    A parallelepiped defined by a corner and three edge vectors.
    Unlike RPP, this can be arbitrarily oriented.
    """

    def __init__(self, corner_x: float, corner_y: float, corner_z: float,
                 v1_x: float, v1_y: float, v1_z: float,
                 v2_x: float, v2_y: float, v2_z: float,
                 v3_x: float, v3_y: float, v3_z: float,
                 name: Optional[str] = None, **kwargs):
        """
        Args:
            corner_x, corner_y, corner_z: Corner point.
            v1, v2, v3: Three edge vectors from corner.
        """
        super().__init__(name=name, **kwargs)
        self.corner_x, self.corner_y, self.corner_z = corner_x, corner_y, corner_z
        self.v1_x, self.v1_y, self.v1_z = v1_x, v1_y, v1_z
        self.v2_x, self.v2_y, self.v2_z = v2_x, v2_y, v2_z
        self.v3_x, self.v3_y, self.v3_z = v3_x, v3_y, v3_z
        vectors = [(v1_x, v1_y, v1_z), (v2_x, v2_y, v2_z),
                   (v3_x, v3_y, v3_z)]
        self._lengths = tuple(math.sqrt(sum(x*x for x in v)) for v in vectors)
        if min(self._lengths) < 1e-10:
            raise ValueError("BOX edge vectors must be non-zero")
        for i, j in ((0, 1), (0, 2), (1, 2)):
            dot = sum(a*b for a, b in zip(vectors[i], vectors[j]))
            if abs(dot) > 1e-9*self._lengths[i]*self._lengths[j]:
                raise ValueError("BOX edge vectors must be perpendicular")

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        return _native_evaluate(
            'BOX', (self.corner_x, self.corner_y, self.corner_z,
                    self.v1_x, self.v1_y, self.v1_z,
                    self.v2_x, self.v2_y, self.v2_z,
                    self.v3_x, self.v3_y, self.v3_z), point)

    def _get_type(self) -> str:
        return 'BOX'

    def _get_params(self) -> Tuple:
        return (self.corner_x, self.corner_y, self.corner_z,
                self.v1_x, self.v1_y, self.v1_z,
                self.v2_x, self.v2_y, self.v2_z,
                self.v3_x, self.v3_y, self.v3_z)


# Import Halfspace for type annotations
from .geometry import Halfspace
