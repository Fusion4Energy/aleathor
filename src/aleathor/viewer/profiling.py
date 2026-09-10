# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Opt-in timing records for the interactive 2D viewer pipeline."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from statistics import median
from threading import Lock
from time import perf_counter
from typing import Any, Dict, Iterator, Optional


@dataclass(frozen=True)
class ViewerPerformanceEvent:
    """One duration measured by a single monotonic clock."""

    phase: str
    duration_s: float
    timestamp_s: float
    request_id: int = 0
    operation: str = ""
    details: Optional[Dict[str, Any]] = None


class ViewerPerformanceProfiler:
    """Thread-safe bounded event recorder with a fast disabled path."""

    schema = "aleathor.viewer-performance/v1"

    def __init__(self, *, enabled: bool = False, max_events: int = 2048):
        self._enabled = bool(enabled)
        self._max_events = self._positive_max_events(max_events)
        self._events = deque(maxlen=self._max_events)
        self._lock = Lock()

    @staticmethod
    def _positive_max_events(value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("max_events must be an integer")
        if value < 1:
            raise ValueError("max_events must be positive")
        return value

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self, *, max_events: Optional[int] = None, clear: bool = True) -> None:
        """Start recording, optionally replacing the bounded history size."""
        with self._lock:
            if max_events is not None:
                self._max_events = self._positive_max_events(max_events)
                retained = list(self._events)[-self._max_events:]
                self._events = deque(retained, maxlen=self._max_events)
            if clear:
                self._events.clear()
            self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def record(self, phase: str, duration_s: float, *, request_id: int = 0,
               operation: str = "", details: Optional[Dict[str, Any]] = None,
               timestamp_s: Optional[float] = None) -> None:
        """Append one event if profiling is enabled."""
        if not self._enabled:
            return
        event = ViewerPerformanceEvent(
            phase=str(phase), duration_s=max(0.0, float(duration_s)),
            timestamp_s=(perf_counter() if timestamp_s is None
                         else float(timestamp_s)),
            request_id=int(request_id), operation=str(operation),
            details=dict(details) if details else None)
        with self._lock:
            self._events.append(event)

    @contextmanager
    def measure(self, phase: str, *, request_id: int = 0,
                operation: str = "",
                details: Optional[Dict[str, Any]] = None) -> Iterator[None]:
        """Measure one Python phase using the process monotonic clock."""
        if not self._enabled:
            yield
            return
        started = perf_counter()
        try:
            yield
        finally:
            self.record(
                phase, perf_counter() - started, request_id=request_id,
                operation=operation, details=details, timestamp_s=started)

    def report(self, *, clear: bool = False) -> Dict[str, Any]:
        """Return raw events and per-phase statistics as JSON-safe values."""
        with self._lock:
            events = list(self._events)
            if clear:
                self._events.clear()
        grouped: Dict[str, list[float]] = {}
        grouped_operations: Dict[str, Dict[str, list[float]]] = {}
        for event in events:
            grouped.setdefault(event.phase, []).append(event.duration_s)
            operation_groups = grouped_operations.setdefault(
                event.operation or "unspecified", {})
            operation_groups.setdefault(event.phase, []).append(
                event.duration_s)

        def summarize(groups):
            return {
                phase: {
                    "count": len(values),
                    "median_s": median(values),
                    "min_s": min(values),
                    "max_s": max(values),
                }
                for phase, values in sorted(groups.items())
            }

        summary = summarize(grouped)
        return {
            "schema": self.schema,
            "enabled": self._enabled,
            "timestamp_clock": "python_perf_counter",
            "duration_clocks": {
                "default": "python_perf_counter",
                "browser_paint": "browser_performance.now",
                "browser_interaction": "browser_performance.now",
            },
            "events": [asdict(event) for event in events],
            "summary": summary,
            "operations": {
                operation: summarize(groups)
                for operation, groups in sorted(grouped_operations.items())
            },
        }
