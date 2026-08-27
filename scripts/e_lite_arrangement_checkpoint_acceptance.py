#!/usr/bin/env python3
"""Create or resume an E-lite arrangement checkpoint in separate processes."""

from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path
from time import monotonic

import aleathor as ath

from aleathor.viewer import SliceViewer
from aleathor.viewer.panel.session import SliceSession
from e_lite_arrangement_scaling import coarse_options
from e_lite_bounded_acceptance import (
    MODEL,
    local_point_to_world,
    project_receipt_to_plane,
)


def emit(stage: str, **values: object) -> None:
    print(json.dumps({
        "stage": stage,
        "peak_rss_mib": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        **values,
    }, default=str), flush=True)


def summary(report: dict) -> dict:
    return {
        key: report.get(key) for key in (
            "arrangement_complete", "verification_stop_reason",
            "verification_tile_count", "verification_tiles_processed",
            "verification_tiles_queued", "verified_arrangement_page_count",
            "subdivided_verification_page_count",
            "incomplete_verification_page_count",
            "verification_peak_parallel_workers",
            "verification_peak_parallel_scratch_bytes",
            "omitted_critical_finding_count", "critical_finding_count")
    }


def load_session(span: float) -> tuple[SliceSession, float]:
    phase = monotonic()
    model = ath.load(MODEL, populate_regions=False)
    emit("model_loaded", seconds=monotonic() - phase,
         cells=model._sys.cell_count, surfaces=model._sys.surface_count)
    phase = monotonic()
    model._sys.prepare_query_acceleration()
    emit("queries_prepared", seconds=monotonic() - phase)

    local_point, _projection = project_receipt_to_plane(model._sys)
    x, y, z = local_point_to_world(model._sys, local_point)
    half = 0.5 * span
    bounds = (x - half, x + half, y - half, y + half)
    viewer = SliceViewer(
        model, axis="z", value=z, bounds=bounds, pixel_size=(2, 2),
        max_pixels=4)
    session = SliceSession(viewer)
    phase = monotonic()
    session.apply(record_history=False)
    if session._raw_result is None:
        raise RuntimeError(session.status_text)
    emit("slice_rendered", seconds=monotonic() - phase, bounds=bounds)
    return session, z


def configure(session: SliceSession, args) -> None:
    # Thorough is the viewer profile that permits the requested four workers;
    # the explicit one-batch limit keeps each process bounded.
    session.diagnostic_quality = "Thorough"
    session.diagnostic_arrangement_tile_span = args.page_span
    session.diagnostic_max_critical_tiles = args.batch_size
    session.diagnostic_arrangement_batches = 1
    session.diagnostic_max_workers = args.workers
    session.diagnostic_parallel_scratch_bytes = \
        args.parallel_scratch_mib * 1024 * 1024


def save_stage(session: SliceSession, z: float, args) -> dict:
    config = session.committed_config
    phase = monotonic()
    coarse = session.viewer.model.analysis.screen_slice_transitions(
        axis="z", value=z, bounds=config.bounds, **coarse_options())
    emit("screen_completed", seconds=monotonic() - phase,
         findings=coarse["finding_count"], components=coarse["component_count"])
    session.transition_diagnostic_report = coarse
    session.diagnostic_report = {
        "components": [], "incomplete": False,
        "published_component_count": 0, "provisional_pixels": 0,
    }
    phase = monotonic()
    session.run_slice_arrangement_verification()
    report = session.transition_diagnostic_report
    if report is coarse:
        raise RuntimeError(session.status_text)
    session.export_arrangement_checkpoint()
    if "checkpoint saved" not in session.status_text.lower():
        raise RuntimeError(session.status_text)
    emit("checkpoint_created", seconds=monotonic() - phase,
         checkpoint=str(args.checkpoint), receipt=summary(report))
    return report


def resume_stage(session: SliceSession, args) -> tuple[dict, dict]:
    phase = monotonic()
    session.load_arrangement_checkpoint()
    before = session.transition_diagnostic_report
    if before is None:
        raise RuntimeError(session.status_text)
    emit("checkpoint_loaded", seconds=monotonic() - phase,
         checkpoint=str(args.checkpoint), receipt=summary(before))
    before_plan = before["verification_plan"]
    before_processed = int(before["verification_tiles_processed"])

    phase = monotonic()
    session.run_slice_arrangement_verification()
    after = session.transition_diagnostic_report
    if after is before:
        raise RuntimeError(session.status_text)
    after_processed = int(after["verification_tiles_processed"])
    if after["verification_plan"] != before_plan:
        raise RuntimeError("resume changed the immutable verification plan")
    if after_processed <= before_processed:
        raise RuntimeError("resume did not advance the verification cursor")
    stored = json.loads(args.checkpoint.read_text())["transition_report"]
    if int(stored["verification_tiles_processed"]) != after_processed:
        raise RuntimeError("bounded action completion was not autosaved")
    emit("checkpoint_resumed", seconds=monotonic() - phase,
         pages_advanced=after_processed - before_processed,
         receipt=summary(after))
    return before, after


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("save", "resume"))
    parser.add_argument("--span", type=float, default=300.0)
    parser.add_argument("--page-span", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parallel-scratch-mib", type=int, default=80)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path("/tmp/e_lite_arrangement_checkpoint.json"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("/tmp/e_lite_arrangement_checkpoint_acceptance.json"))
    args = parser.parse_args()
    if (args.span <= 0.0 or args.page_span <= 0.0 or
            args.batch_size < 1 or args.workers < 1 or
            args.parallel_scratch_mib < 1):
        parser.error("spans, batch size, workers, and scratch must be positive")

    started = monotonic()
    session, z = load_session(args.span)
    configure(session, args)
    session.diagnostic_checkpoint_filename = str(args.checkpoint)
    if args.stage == "save":
        report = save_stage(session, z, args)
        result = {"stage": "save", "after": summary(report)}
        expected = args.batch_size
        ok = report.get("verification_tiles_processed") == expected
    else:
        before, report = resume_stage(session, args)
        result = {
            "stage": "resume", "before": summary(before),
            "after": summary(report),
        }
        ok = (report.get("verification_tiles_processed") ==
              before.get("verification_tiles_processed") + args.batch_size)
    result.update(
        model=MODEL, checkpoint=str(args.checkpoint),
        total_seconds=monotonic() - started,
        peak_rss_mib=(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    emit("stage_completed", result=result, output=str(args.output))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
