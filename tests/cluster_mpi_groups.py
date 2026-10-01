# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2
"""Run manually: PYTHONPATH=src mpiexec -n 4 python tests/cluster_mpi_groups.py"""
from pathlib import Path

from mpi4py import MPI
from aleathor import cluster

DATA_DIR = Path(__file__).resolve().parent / "data"

world = MPI.COMM_WORLD
color = world.rank % 2
comm = world.Split(color, world.rank)
cluster.initialize()
try:
    with cluster.ClusterSession(comm) as session:
        assert session.size == 2
        model = session.read_mcnp(DATA_DIR / "sphere_simple.inp"
                                  if session.is_root else None)
        if color == 0:
            result = session.estimate_volumes(model, max_rays=600, radius=10)
            assert result["rank_count"] == 2
        else:
            result = session.render_3d(model, width=16, height=12)
            assert result is None or result["rgb"].shape == (12, 16, 3)
finally:
    comm.Free()
    cluster.finalize()
    assert not MPI.Is_finalized()
