# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Backend protocol for viewer frontends."""

from __future__ import annotations

from typing import Protocol


class ViewerBackend(Protocol):
    def show(self, viewer):
        ...

    def update_image(self, result):
        ...

    def update_legend(self, legend):
        ...

    def set_busy(self, busy: bool) -> None:
        ...
