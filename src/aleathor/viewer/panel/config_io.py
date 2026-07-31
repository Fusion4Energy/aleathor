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
from pathlib import Path
from typing import Any, Dict, Union

from ..config import ViewConfig


PathLike = Union[str, Path]


def encode_view_config(config: ViewConfig) -> Dict[str, Any]:
    return config.to_dict()


def decode_view_config(data: Any, *, defaults: ViewConfig) -> ViewConfig:
    return ViewConfig.from_dict(data, defaults=defaults)


def read_json(path: PathLike) -> Any:
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def write_json(path: PathLike, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as output:
        json.dump(data, output, indent=2, sort_keys=True)
        output.write("\n")


def save_view_config(path: PathLike, config: ViewConfig) -> None:
    write_json(path, encode_view_config(config))


def load_view_config(path: PathLike, *, defaults: ViewConfig) -> ViewConfig:
    return decode_view_config(read_json(path), defaults=defaults)
