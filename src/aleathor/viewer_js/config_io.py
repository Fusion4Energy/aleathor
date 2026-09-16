# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Read and write the versioned saved-view JSON document.

This is deliberately thin: ``ViewConfig`` owns the schema and validation,
while this module owns only JSON and filesystem I/O.  Saved views are user
data, so evolve the schema through ``ViewConfig`` rather than changing these
helpers ad hoc.  Session code uses these functions for save/load actions; do
not let them mutate a live viewer as a side effect of reading a file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Union

from ..viewer.config import ViewConfig


PathLike = Union[str, Path]


def encode_view_config(config: ViewConfig) -> Dict[str, Any]:
    return config.to_dict()


def decode_view_config(data: Any, *, defaults: ViewConfig) -> ViewConfig:
    return ViewConfig.from_dict(data, defaults=defaults)


def read_json(path: PathLike) -> Any:
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def write_json(path: PathLike, data: Dict[str, Any]) -> None:
    """Atomically replace a JSON document after flushing complete contents."""
    destination = Path(path)
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            prefix=".{}.".format(destination.name), suffix=".tmp",
            dir=str(destination.parent))
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(data, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        temporary = None
        try:
            directory = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            directory = None
        if directory is not None:
            try:
                try:
                    os.fsync(directory)
                except OSError:
                    # Some filesystems/platforms cannot fsync directories; the
                    # file content was still flushed before the atomic replace.
                    pass
            finally:
                os.close(directory)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def save_view_config(path: PathLike, config: ViewConfig) -> None:
    write_json(path, encode_view_config(config))


def load_view_config(path: PathLike, *, defaults: ViewConfig) -> ViewConfig:
    return decode_view_config(read_json(path), defaults=defaults)
