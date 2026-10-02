# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Session-owned records for persistent 2D geometry investigations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Tuple


Bounds = Tuple[float, float, float, float]


@dataclass(frozen=True)
class DiagnosticFollowUpRecord:
    """One append-only assessment of a retained finding."""

    followup_id: str
    created_at: str
    kind: str
    finding_key: str
    geometry_revision: int
    summary: str
    result: Any

    @classmethod
    def create(cls, followup_id: str, kind: str, finding_key: str,
               geometry_revision: int, summary: str,
               result: Any) -> "DiagnosticFollowUpRecord":
        return cls(
            followup_id=followup_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            kind=str(kind),
            finding_key=str(finding_key),
            geometry_revision=int(geometry_revision),
            summary=str(summary),
            result=result,
        )


@dataclass
class DiagnosticCheckRecord:
    """One retained diagnostic result and the view that produced it."""

    check_id: str
    sequence: int
    created_at: str
    config: Any
    geometry_revision: int
    quality: str
    required_domain: Any
    model_identity: Any = None
    parent_check_id: Optional[str] = None
    parent_finding_key: Optional[str] = None
    child_check_ids: Tuple[str, ...] = ()
    review_annotations: Any = field(default_factory=dict)
    followups: Tuple[DiagnosticFollowUpRecord, ...] = ()
    resolved_policy: Any = None
    arrangement_batches: int = 0
    arrangement_tile_span: float = 0.0
    arrangement_subdivision_depth: int = 0
    continuation_settings_captured: bool = True
    execution_state: str = "ready"
    execution_stop_reason: Optional[str] = None
    diagnostic_grid: Any = None
    diagnostic_report: Any = None
    transition_report: Any = None
    critical_confirmation: Any = None
    deep_grid: Any = None
    deep_report: Any = None
    selected_component_index: int = -1
    selected_critical_index: int = -1
    selected_native_kind: str = ""  # Stable evidence ID; legacy saves used a category.
    selected_bounds: Optional[Bounds] = None
    detail_text: str = ""
    evidence_text: str = ""
    cards_text: str = ""
    summary_text: str = ""
    investigation_snapshot: Any = None
    native_slice_report: Any = None
    native_slice_status: str = ""
    inspection_bounds: Optional[Bounds] = None
    stale: bool = False
    heavy_data_evicted: bool = False

    @classmethod
    def create(cls, check_id: str, sequence: int, config: Any,
               geometry_revision: int, quality: str,
               required_domain: Any, *, resolved_policy: Any = None,
               arrangement_batches: int = 0,
               arrangement_tile_span: float = 0.0,
               arrangement_subdivision_depth: int = 0,
               continuation_settings_captured: bool = True,
               execution_state: str = "ready",
               execution_stop_reason: Optional[str] = None,
               model_identity: Any = None,
               parent_check_id: Optional[str] = None,
               parent_finding_key: Optional[str] = None) -> "DiagnosticCheckRecord":
        return cls(
            check_id=check_id,
            sequence=sequence,
            created_at=datetime.now(timezone.utc).isoformat(),
            config=config,
            geometry_revision=int(geometry_revision),
            quality=str(quality),
            required_domain=required_domain,
            model_identity=model_identity,
            parent_check_id=parent_check_id,
            parent_finding_key=parent_finding_key,
            resolved_policy=resolved_policy,
            arrangement_batches=int(arrangement_batches),
            arrangement_tile_span=float(arrangement_tile_span),
            arrangement_subdivision_depth=int(
                arrangement_subdivision_depth),
            continuation_settings_captured=bool(
                continuation_settings_captured),
            execution_state=str(execution_state),
            execution_stop_reason=execution_stop_reason,
        )


def same_diagnostic_plane(first: Any, second: Any) -> bool:
    """Return whether two view configurations share diagnostic coordinates."""
    return (
        first.plane == second.plane and
        int(first.universe_depth) == int(second.universe_depth)
    )
