# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Pytest fixtures for aleathor tests."""

import os
os.environ.setdefault("MPLBACKEND", "Agg")

try:
    import matplotlib
    matplotlib.use("Agg", force=True)
except ImportError:
    pass

import pytest
import math


@pytest.fixture
def simple_model():
    """Create a simple model with a sphere in a box."""
    import aleathor as ath

    model = ath.Model("Test Model")

    # Inner sphere (fuel)
    sphere = ath.Sphere(0, 0, 0, radius=5.0)

    # Outer box (moderator)
    box = ath.RPP(-10, 10, -10, 10, -10, 10)

    # Add cells
    model.add_cell(
        region=-sphere,
        material=1,
        density=10.0,
        name="fuel"
    )
    model.add_cell(
        region=-box & +sphere,
        material=2,
        density=1.0,
        name="moderator"
    )

    return model


@pytest.fixture
def multi_cell_model():
    """Create a model with multiple concentric spheres."""
    import aleathor as ath

    model = ath.Model("Multi-cell Model")

    # Concentric spheres
    s1 = ath.Sphere(0, 0, 0, radius=2.0)
    s2 = ath.Sphere(0, 0, 0, radius=4.0)
    s3 = ath.Sphere(0, 0, 0, radius=6.0)
    box = ath.RPP(-10, 10, -10, 10, -10, 10)

    model.add_cell(region=-s1, material=1, density=10.0, name="core")
    model.add_cell(region=-s2 & +s1, material=2, density=8.0, name="inner_shell")
    model.add_cell(region=-s3 & +s2, material=3, density=6.0, name="outer_shell")
    model.add_cell(region=-box & +s3, material=4, density=1.0, name="exterior")

    return model


@pytest.fixture
def elite_like_nonadjacent_model():
    """Tiny hierarchical reproduction of the E-Lite selected-card defect.

    The two local planes are geometrically identical but retain distinct MCNP
    surface-card IDs. Cell 139259 leaves through card 140476, while the unique
    after-side owner 140583 references only card 140591. The child geometry is
    placed in universe 167 behind a root fill so the complete slice path also
    exercises occurrence-aware local-universe traversal.
    """
    import aleathor as ath

    model = ath.Model("E-Lite non-adjacent transition regression")
    selected = ath.Plane(
        1.0, 0.0, 0.0, 0.0, surface_id=140476)
    tied = ath.Plane(
        1.0, 0.0, 0.0, 0.0, surface_id=140591)
    model.add_cell(
        region=-selected, cell_id=139259, universe=167,
        name="E-Lite current cell")
    model.add_cell(
        region=+tied, cell_id=140583, universe=167,
        name="E-Lite unique non-adjacent owner")

    container = ath.RPP(-5.0, 5.0, -5.0, 5.0, -5.0, 5.0)
    model.add_cell(
        region=-container, cell_id=1, fill=167,
        name="identity placement of universe 167")
    return model


@pytest.fixture
def cylinder_model():
    """Create a model with a cylinder for testing non-spherical surfaces."""
    import aleathor as ath

    model = ath.Model("Cylinder Model")

    cyl = ath.ZCylinder(0, 0, radius=3.0)
    box = ath.RPP(-10, 10, -10, 10, -5, 5)

    model.add_cell(region=-cyl & -box, material=1, density=5.0, name="cylinder")
    model.add_cell(region=-box & +cyl, material=2, density=1.0, name="exterior")

    return model


@pytest.fixture
def bounds_xy():
    """Standard XY bounds for testing."""
    return (-10.0, 10.0, -10.0, 10.0)


@pytest.fixture
def bounds_3d():
    """Standard 3D bounds for testing."""
    return (-10.0, 10.0, -10.0, 10.0, -10.0, 10.0)
