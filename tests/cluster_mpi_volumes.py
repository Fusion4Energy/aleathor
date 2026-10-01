# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2
"""Run with an MPI build: mpiexec -n 2 python tests/cluster_mpi_volumes.py."""
import math

import numpy as np
import aleathor as ath
from aleathor import cluster


cluster.initialize()
try:
    with cluster.ClusterSession() as session:
        # Same geometry on every rank: a locally unbounded shell clipped by
        # its finite parent. Translation also exercises the explicit center.
        model = ath.Model()
        center = (30, -10, 50)
        core = ath.Sphere(*center, radius=1)
        outer = ath.Sphere(*center, radius=10)
        parent = model.add_cell(-outer, material=0)
        inner = model.add_cell(-core, material=0, universe=1)
        shell = model.add_cell(+core, material=0, universe=1)
        parent.fill = 1

        try:
            session.estimate_volumes(model, max_rays=100, center=center,
                                     radius=None if session.is_root else 11)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("missing enclosure did not fail collectively")

        result = session.estimate_volumes(
            model, max_rays=200003, batch_size=10007, seed=42,
            workers=1, center=center, radius=11)
        assert result["rays_completed"] == 200003
        assert result["rank_count"] == session.size
        by_cell = {p["cell_id"]: v for p, v in zip(result["paths"], result["volumes"])}
        assert abs(by_cell[inner.id] / (4 * math.pi / 3) - 1) < 0.1
        assert abs(by_cell[shell.id] / (4 * math.pi * 999 / 3) - 1) < 0.02
        if session.is_root:
            serial = model.analysis.estimate_volumes(
                n_rays=200003, batch_size=10007, seed=42,
                workers=1, center=center, radius=11)
            assert np.allclose(result["volumes"], serial["volumes"], rtol=1e-12)
            assert np.allclose(result["rel_errors"], serial["rel_errors"], rtol=1e-10)
            print(f"PASS: {session.size} ranks; volumes={result['volumes']}; "
                  f"relative errors={result['rel_errors']}")
finally:
    cluster.finalize()
