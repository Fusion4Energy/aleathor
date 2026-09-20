# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Benchmark the native grid stage used by AleaTHOR's 2-D viewer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np


def _backend_receipt(native) -> tuple[str, int]:
    if hasattr(native, "PARALLEL_BACKEND"):
        return native.PARALLEL_BACKEND, int(native.PARALLEL_MAX_THREADS)
    if hasattr(native, "PARALLEL_MAX_THREADS"):
        return "tinypar", int(native.PARALLEL_MAX_THREADS)
    if getattr(native, "OPENMP_ENABLED", 0):
        return "openmp", int(native.OPENMP_MAX_THREADS)
    return "serial", 1


def _checksum(grid: dict) -> str:
    digest = hashlib.sha256()
    for key in ("cell_ids", "material_ids"):
        values = np.ascontiguousarray(grid[key])
        digest.update(key.encode("ascii"))
        digest.update(values.dtype.str.encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="MCNP/OpenMC model to load")
    parser.add_argument("--axis", choices=("x", "y", "z"), default="z")
    parser.add_argument("--value", type=float, default=0.0)
    parser.add_argument(
        "--bounds", type=float, nargs=4, required=True,
        metavar=("UMIN", "UMAX", "VMIN", "VMAX"))
    parser.add_argument(
        "--resolution", type=int, nargs=2, default=(2000, 2000),
        metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if min(*args.resolution, args.repeat) < 1 or args.warmup < 0:
        parser.error("resolution and repeat must be positive; warmup must be non-negative")

    import pyalea._alea as _alea
    import aleathor as ath

    model = ath.load(args.model, populate_regions=False)
    kwargs = {
        "axis": args.axis,
        "value": args.value,
        "bounds": tuple(args.bounds),
        "resolution": tuple(args.resolution),
    }
    for _ in range(args.warmup):
        model.slice.grid(**kwargs)

    walls: list[float] = []
    cpus: list[float] = []
    checksum = None
    for _ in range(args.repeat):
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        grid = model.slice.grid(**kwargs)
        cpus.append(time.process_time() - cpu_start)
        walls.append(time.perf_counter() - wall_start)
        current_checksum = _checksum(grid)
        if checksum is not None and checksum != current_checksum:
            raise RuntimeError("grid output changed between repetitions")
        checksum = current_checksum

    backend, max_threads = _backend_receipt(_alea)
    receipt = {
        "backend": backend,
        "max_threads": max_threads,
        "python": str(Path(__import__("sys").executable).resolve()),
        "extension": str(Path(_alea.__file__).resolve()),
        "model": str(args.model.resolve()),
        "axis": args.axis,
        "value": args.value,
        "bounds": list(args.bounds),
        "resolution": list(args.resolution),
        "pixels": args.resolution[0] * args.resolution[1],
        "repeat": args.repeat,
        "wall_seconds": walls,
        "cpu_seconds": cpus,
        "median_wall_seconds": statistics.median(walls),
        "median_cpu_seconds": statistics.median(cpus),
        "effective_cpu_threads": statistics.median(cpus) / statistics.median(walls),
        "checksum": checksum,
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
