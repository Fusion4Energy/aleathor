# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Small in-memory cache for viewer grids."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Optional
from uuid import uuid4


class GridCache:
    """Bounded cache for raw slice grids kept server-side."""

    def __init__(self, max_entries: int = 4):
        self.max_entries = max(1, int(max_entries))
        self._items: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def put(self, grid: Dict[str, Any]) -> str:
        ref = uuid4().hex
        self._items[ref] = grid
        self._items.move_to_end(ref)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)
        return ref

    def get(self, ref: str) -> Optional[Dict[str, Any]]:
        grid = self._items.get(ref)
        if grid is not None:
            self._items.move_to_end(ref)
        return grid

    def clear(self) -> None:
        self._items.clear()
