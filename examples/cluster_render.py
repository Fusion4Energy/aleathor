#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Render an MCNP or OpenMC model on MPI ranks; save one PNG on rank zero.

From the repository root, after an MPI-enabled source build:

    mpiexec -n 4 python examples/cluster_render.py \
        tests/data/sphere_simple.inp sphere.png 640 480

Every rank runs this script and calls render_3d in the same order. Only rank
zero reads the input file and receives the completed image.
"""

import argparse
import math

from aleathor import cluster


def positive_int(text):
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def finite_float(text):
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be finite")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="MCNP input or OpenMC geometry XML")
    parser.add_argument("output", help="PNG file written by rank zero")
    parser.add_argument("width", nargs="?", type=positive_int, default=640)
    parser.add_argument("height", nargs="?", type=positive_int, default=480)
    parser.add_argument("--format", choices=("auto", "mcnp", "openmc"),
                        default="auto", help="input format (default: extension)")
    parser.add_argument("--eye", nargs=3, type=finite_float,
                        metavar=("X", "Y", "Z"), help="camera position")
    parser.add_argument("--target", nargs=3, type=finite_float,
                        metavar=("X", "Y", "Z"), help="camera target")
    parser.add_argument("--up", nargs=3, type=finite_float,
                        metavar=("X", "Y", "Z"), help="camera up vector")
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
            frame = session.render_3d(
                model, width=args.width, height=args.height,
                eye=args.eye, target=args.target, up=args.up)
            if session.is_root:
                from matplotlib.image import imsave

                imsave(args.output, frame["rgb"], format="png")
                print(f"Saved {args.width}x{args.height} render to {args.output}")
    finally:
        cluster.finalize()


if __name__ == "__main__":
    main()
