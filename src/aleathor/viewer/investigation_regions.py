# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Group retained findings using paths through classified slice geometry.

A path may join samples only when it stays in classified pages and crosses no
retained error boundary. Missing geometry leaves separate findings. Circles
are used analytically (as whole circles, conservatively), not as drawing
polylines. No model queries or approximate raster classifications are used.
"""

from dataclasses import replace
from math import acos, asin, cos, pi, sin

import numpy as np


def _arc_point(circle, bounds):
    """Choose a point on the retained arc inside this page's core."""
    u, v = circle['center_uv']
    radius = circle['radius']
    start = circle.get('start_angle', 0.0)
    end = circle.get('end_angle', 2 * pi)
    events = [start, end]
    angles = []
    for edge in bounds[:2]:
        offset = (edge - u) / radius
        if -1 < offset < 1:
            angle = acos(offset)
            angles.extend((angle, -angle))
    for edge in bounds[2:]:
        offset = (edge - v) / radius
        if -1 < offset < 1:
            angle = asin(offset)
            angles.extend((angle, pi - angle))
    for angle in angles:
        angle %= 2 * pi
        if angle < start:
            angle += 2 * pi
        if start < angle < end:
            events.append(angle)
    events.sort()
    for a, b in zip(events, events[1:]):
        angle = (a + b) / 2
        point = (u + radius * cos(angle), v + radius * sin(angle))
        if bounds[0] < point[0] < bounds[1] and bounds[2] < point[1] < bounds[3]:
            return point
    return None


def group_native_regions(report, evidence):
    """Attach stable region keys where retained geometry supports connectivity.

    Work is bounded for large receipts. Unjoined evidence keeps its original
    identity; proximity or matching cell IDs alone never establish a region.
    """
    if not report.get('presentation_complete', True) or len(evidence) > 2048:
        return evidence
    pages = {}
    segments, circles, boundary_points = [], [], {}
    query = report.get('query_id')
    for page in report.get('pages', ()):
        receipt = page['receipt']
        if not (receipt.get('scope_classified') and receipt.get('output_complete')):
            continue
        lo, hi = receipt.get('core_uv_min'), receipt.get('core_uv_max')
        if lo is None or hi is None:
            continue
        index = receipt['page_index']
        bounds = (lo[0], hi[0], lo[1], hi[1])
        pages[index] = bounds
        prefix = f'native:{query}:{index}'
        for i, interval in enumerate(page.get('intervals', ())):
            if interval.get('evidence_scope') != 'verified_interval':
                continue
            a, b = interval['uv_start'], interval['uv_end']
            segments.append((*a, *b))
            for kind in ('gap', 'overlap'):
                boundary_points[f'{prefix}:interval:{i}:{kind}'] = (
                    (a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        for i, circle in enumerate(page.get('circles', ())):
            if circle.get('evidence_scope') != 'verified_circle':
                continue
            circles.append((*circle['center_uv'], circle['radius']))
            point = _arc_point(circle, bounds)
            if point is not None:
                for kind in ('gap', 'overlap'):
                    boundary_points[f'{prefix}:circle:{i}:{kind}'] = point
    if not pages:
        return evidence
    boxes = np.asarray(tuple(pages.values()), dtype=float)
    lines = np.asarray(segments, dtype=float).reshape(-1, 4)
    arcs = np.asarray(circles, dtype=float).reshape(-1, 3)
    tolerance = 64 * np.finfo(float).eps

    def visible(a, b, *, boundary=False):
        a, b = np.asarray(a), np.asarray(b)
        direction = b - a
        length2 = float(direction @ direction)
        if not length2:
            return True
        # Clip the joining segment against the union of classified page cores.
        low, high = np.zeros(len(boxes)), np.ones(len(boxes))
        for axis, column in ((0, 0), (1, 2)):
            if direction[axis] == 0:
                outside = (a[axis] < boxes[:, column]) | (a[axis] > boxes[:, column + 1])
                high[outside] = -1
            else:
                t0 = (boxes[:, column] - a[axis]) / direction[axis]
                t1 = (boxes[:, column + 1] - a[axis]) / direction[axis]
                low = np.maximum(low, np.minimum(t0, t1))
                high = np.minimum(high, np.maximum(t0, t1))
        covered = 0.0
        for left, right in sorted(zip(low, high)):
            if right < left:
                continue
            if left > covered + tolerance:
                return False
            covered = max(covered, right)
        if covered < 1 - tolerance:
            return False
        # Boundary destinations may touch their own boundary, but paths may
        # not run along it or touch an intervening junction.
        upper = 1 - tolerance if boundary else 1 + tolerance
        if len(lines):
            edge = lines[:, 2:] - lines[:, :2]
            offset = lines[:, :2] - a
            cross = direction[0] * edge[:, 1] - direction[1] * edge[:, 0]
            parallel = cross == 0
            collinear = parallel & (offset[:, 0] * direction[1] == offset[:, 1] * direction[0])
            if np.any(collinear):
                first = (offset[collinear] @ direction) / length2
                last = ((lines[collinear, 2:] - a) @ direction) / length2
                if np.any((np.maximum(first, last) > tolerance) &
                          (np.minimum(first, last) < upper)):
                    return False
            valid = ~parallel
            t = (offset[valid, 0] * edge[valid, 1] - offset[valid, 1] * edge[valid, 0]) / cross[valid]
            u = (offset[valid, 0] * direction[1] - offset[valid, 1] * direction[0]) / cross[valid]
            if np.any((t > tolerance) & (t < upper) & (u >= -tolerance) & (u <= 1 + tolerance)):
                return False
        if len(arcs):
            offset = a - arcs[:, :2]
            projection = offset @ direction
            constant = np.sum(offset * offset, axis=1) - arcs[:, 2] ** 2
            discriminant = projection ** 2 - length2 * constant
            valid = discriminant >= 0
            root = np.sqrt(discriminant[valid])
            for t in ((-projection[valid] - root) / length2,
                      (-projection[valid] + root) / length2):
                if np.any((t > tolerance) & (t < upper)):
                    return False
        return True

    anchors, boundaries = {}, []
    for i, item in enumerate(evidence):
        if item.page_index not in pages or item.strength != 'confirmed':
            continue
        if item.scope == 'point' and item.uv is not None:
            anchors[i] = item.uv
        elif item.scope == 'area' and item.bounds:
            polygon = item.polygon_uv
            anchors[i] = (tuple(np.mean(polygon, axis=0)) if polygon else
                          ((item.bounds[0] + item.bounds[1]) / 2,
                           (item.bounds[2] + item.bounds[3]) / 2))
        elif item.evidence_id in boundary_points:
            boundaries.append(i)
    parent = list(range(len(evidence)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    buckets = {}
    for i in anchors:
        item = evidence[i]
        buckets.setdefault((item.kind, item.owner_cell_ids), []).append(i)
    for indices in buckets.values():
        points = np.asarray([anchors[i] for i in indices])
        for position, i in enumerate(indices):
            distances = np.sum((points - points[position]) ** 2, axis=1)
            for neighbor in np.argsort(distances, kind='stable')[1:33]:
                j = indices[neighbor]
                if root(i) != root(j) and visible(anchors[i], anchors[j]):
                    parent[root(j)] = root(i)
    for i in boundaries:
        item = evidence[i]
        point = boundary_points[item.evidence_id]
        candidates = buckets.get((item.kind, item.owner_cell_ids), ())
        candidates = sorted(candidates, key=lambda j:
                            (anchors[j][0] - point[0]) ** 2 +
                            (anchors[j][1] - point[1]) ** 2)
        for j in candidates[:32]:
            if visible(anchors[j], point, boundary=True):
                parent[i] = root(j)
                break
    members = {}
    for i in (*anchors, *boundaries):
        members.setdefault(root(i), []).append(i)
    keys = {i: min(evidence[j].evidence_id for j in group)
            for group in members.values() if len(group) > 1 for i in group}
    return tuple(replace(item, region_id=keys[i]) if i in keys else item
                 for i, item in enumerate(evidence))
