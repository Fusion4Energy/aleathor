#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Estimate cell-instance volumes on MPI ranks, like libalea's C example.

From the repository root, after an MPI-enabled source build:

    mpiexec -n 4 python examples/cluster_volumes.py \
        --rays 10000 --radius 10 tests/data/sphere_simple.inp

Every rank runs this script. Rank zero reads the input and writes the report.
``mpi4py`` is not needed when using MPI_COMM_WORLD.
"""

import argparse
from contextlib import nullcontext
import csv
import math
import sys

from aleathor import cluster


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def nonnegative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be finite")
    return value


def positive_float(text):
    value = finite_float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def relative_error(text):
    value = finite_float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def instance_name(path, cell_ids):
    parts = ["root"]
    for index, universe in zip(path["ancestor_cell_indices"],
                               path["ancestor_universe_ids"]):
        parts.append(f"u{universe}:c{cell_ids[index]}")
    for step in path["lattice_steps"]:
        i, j, k = step["ijk"]
        parts.append(
            f"lat-c{cell_ids[step['lattice_cell_index']]}[{i}:{j}:{k}]"
            f"=>u{step['fill_universe']}")
    parts.append(f"u{path['universe_id']}:c{path['cell_id']}")
    return "/".join(parts)


def write_report(stream, model, result, args):
    cell_ids = [cell.id for cell in model.cells]
    entries = list(zip(result["paths"], result["volumes"],
                       result["rel_errors"]))
    if args.csv:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow((
            "path_id", "cell_id", "material_id", "universe_id", "depth",
            "instance", "world_to_local_tx", "world_to_local_ty",
            "world_to_local_tz", "volume", "relative_error"))
        for path, volume, error in entries:
            transform = path["world_to_local"]
            writer.writerow((
                path["path_id"], path["cell_id"], path["material_id"],
                path["universe_id"], path["depth"],
                instance_name(path, cell_ids),
                *(f"{transform[index]:.17g}" for index in (3, 7, 11)),
                f"{volume:.17g}", f"{error:.17g}" if error >= 0 else ""))
        return

    x, y, z = args.center
    converged = " converged" if result["converged"] else ""
    print(f"# backend=mpi ranks={result['rank_count']} "
          f"rays={result['rays_completed']} paths={len(entries)} "
          f"seed={result['seed']} sphere=({x:g},{y:g},{z:g}; {args.radius:g})"
          f"{converged}", file=stream)
    print(f"{'Path':>6} {'Cell':>8} {'Material':>8} {'Universe':>8} "
          f"{'Depth':>5} {'Volume':>16} {'Rel.err':>10}  Instance", file=stream)
    for path, volume, error in entries:
        error_text = f"{error:.4g}" if error >= 0 else "-"
        print(f"{path['path_id']:6d} {path['cell_id']:8d} "
              f"{path['material_id']:8d} {path['universe_id']:8d} "
              f"{path['depth']:5d} {volume:16.8e} {error_text:>10}  "
              f"{instance_name(path, cell_ids)}", file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="MCNP input or OpenMC geometry XML")
    parser.add_argument("--format", choices=("auto", "mcnp", "openmc"),
                        default="auto", help="input format (default: extension)")
    parser.add_argument("--rays", type=positive_int, required=True,
                        help="maximum global rays")
    parser.add_argument("--radius", type=positive_float, required=True,
                        help="sampling sphere radius")
    parser.add_argument("--center", nargs=3, type=finite_float,
                        metavar=("X", "Y", "Z"), default=(0.0, 0.0, 0.0),
                        help="sampling sphere center (default: 0 0 0)")
    parser.add_argument("--batch", type=positive_int, default=10000,
                        help="global rays per reduction (default: 10000)")
    parser.add_argument("--workers", type=nonnegative_int, default=0,
                        help="workers per rank (default: automatic)")
    parser.add_argument("--seed", type=nonnegative_int, default=42)
    parser.add_argument("--target-rel-error", type=relative_error, default=0.0,
                        help="stop at target error (default: off)")
    parser.add_argument("--csv", action="store_true", help="write CSV report")
    parser.add_argument("-o", "--output", help="rank-zero output file")
    args = parser.parse_args()
    file_format = args.format
    if file_format == "auto":
        file_format = "openmc" if args.input.endswith(".xml") else "mcnp"

    cluster.initialize()
    try:
        with cluster.ClusterSession() as session:
            path = args.input if session.is_root else None
            model = (session.read_openmc(path) if file_format == "openmc"
                     else session.read_mcnp(path))
            result = session.estimate_volumes(
                model, max_rays=args.rays, center=args.center,
                radius=args.radius, batch_size=min(args.batch, args.rays),
                workers=args.workers, seed=args.seed,
                target_rel_error=args.target_rel_error)
            if session.is_root:
                stream = (open(args.output, "w", newline="", encoding="utf-8")
                          if args.output else nullcontext(sys.stdout))
                with stream as output:
                    write_report(output, model, result, args)
    finally:
        cluster.finalize()


if __name__ == "__main__":
    main()
