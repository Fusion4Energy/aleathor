# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2
"""Run manually: PYTHONPATH=src mpiexec -n 2 python tests/cluster_mpi_smoke.py"""

from pathlib import Path

from aleathor import cluster
import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"

assert cluster.is_available()
cluster.initialize()
try:
    with cluster.ClusterSession() as session:
        try:
            session.read_mcnp(DATA_DIR / "does-not-exist.inp"
                              if session.is_root else None)
        except RuntimeError:
            pass
        else:
            raise AssertionError("missing input did not fail on every rank")

        model = session.read_mcnp(DATA_DIR / "sphere_simple.inp"
                                  if session.is_root else None)
        try:
            session.estimate_volumes(model, max_rays=100,
                                     radius=None if session.is_root else 10)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("missing enclosure did not fail collectively")
        try:
            session.estimate_volumes(model, max_rays=0 if session.is_root else 100, radius=10)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("rank-local invalid option did not fail on every rank")
        volumes = session.estimate_volumes(model, max_rays=1000, radius=10)
        assert volumes["rays_completed"] == 1000
        assert volumes["rank_count"] == session.size
        assert len(volumes["paths"]) == len(volumes["volumes"])

        explicit = session.estimate_volumes(
            model, max_rays=1000, center=(1, 2, 3), radius=12)
        assert explicit["rays_completed"] == 1000
        assert explicit["rank_count"] == session.size

        try:
            session.estimate_volumes(
                model, max_rays=100, radius=0 if session.is_root else 10)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("rank-local invalid sphere did not fail on every rank")

        try:
            session.render_3d(model, width=16, height=12,
                              eye=(0, 0) if session.is_root else None)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("rank-local invalid camera did not fail on every rank")

        frame = session.render_3d(model, width=32, height=24)
        validation = session.validate_geometry(
            model, ray_count=32, max_breakpoints=64)
        if session.is_root:
            assert frame["rgb"].shape == (24, 32, 3)
            assert validation is not None
            assert isinstance(validation.errors, list)
            serial_volumes = model.analysis.estimate_volumes(n_rays=1000, radius=10)
            assert np.allclose(volumes["volumes"], serial_volumes["volumes"], rtol=1e-6)
            serial_frame = model.render_3d(width=32, height=24)
            assert np.array_equal(frame["rgb"], serial_frame["rgb"])
            serial_validation = model.analysis.validate_geometry(
                ray_count=32, max_breakpoints=64)
            assert validation.summary == serial_validation.summary
        else:
            assert frame is None
            assert validation is None
    with cluster.ClusterSession() as reopened:
        assert reopened.size >= 1
finally:
    cluster.finalize()
