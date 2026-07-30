# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Serve an interactive Panel/Bokeh viewer for one model input file.

Usage:
    python examples/serve_model_viewer.py path/to/input
"""

from __future__ import annotations

import argparse
from pathlib import Path

import panel as pn

import aleathor as ath


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="path to an MCNP or OpenMC input file")
    parser.add_argument("--port", type=int, default=5006, help="Panel server port")
    return parser.parse_args()


def make_app(input_path: Path):
    """Create one independent viewer component for a browser session."""
    model = ath.load(str(input_path))
    return ath.viewer(model).show()


def main() -> None:
    arguments = parse_arguments()
    if not arguments.input.is_file():
        raise SystemExit("model input file not found: {}".format(arguments.input))
    pn.extension()
    pn.serve(lambda: make_app(arguments.input), port=arguments.port, show=True)


if __name__ == "__main__":
    main()
