# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Build the geometry-issues workspace outside the narrow control rail.

The component deliberately reuses ``SliceControls`` while the diagnostic
widgets are migrated: this keeps one set of bindings and one watcher lifecycle
without duplicating any diagnostic state in the presentation layer.
"""

from .controls import SliceControls


def build_geometry_issues(view):
    """Return the one full-width diagnostic workspace for ``view``."""
    return SliceControls(view)._diagnostic_controls()
