# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Versioned view-configuration serialization and filesystem access."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

from ...config import ViewConfig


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
