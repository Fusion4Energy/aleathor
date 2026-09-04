# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""MCNP ``outp`` lost-particle parser and focused-analysis regressions."""

from __future__ import annotations

import math

import aleathor as ath
import pytest


def _event_log_tail(*, history: int, surface: int,
                    world_point=(0.0, 0.0, 0.0),
                    world_direction=(1.0, 0.0, 0.0),
                    local_point=(0.0, 0.0, 0.0),
                    local_direction=(1.0, 0.0, 0.0),
                    include_local=True) -> str:
    return """1 event log for lost particle no. 1 nps = {history} ijk = 1
    sur***** {wx:.3E} {wy:.3E} {wz:.3E} {wu:.3E} {wv:.3E} {ww:.3E} 1.400E+01 1.000E+00 surf={surface} 5
{local_line}
""".format(
        history=history, surface=surface,
        wx=world_point[0], wy=world_point[1], wz=world_point[2],
        wu=world_direction[0], wv=world_direction[1], ww=world_direction[2],
        local_line=(
            "       ***** {0:.3E} {1:.3E} {2:.3E} {3:.3E} {4:.3E} "
            "{5:.3E}".format(*(local_point + local_direction))
            if include_local else ""))


def _newcel_block(*, number: int, history: int, cell: int, surface: int,
                  point=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0),
                  last_event_distance=5.33130e-05, candidates=()) -> str:
    return """1   lost particle no. {number:3d}     no cell found in subroutine newcel     history no. {history}

 the neutron  currently being tracked has reached surface {surface:9d}  ; there
 appears to be no cell on the other side of the surface from cell {cell}

 the neutron  is in cell {cell}.

 x,y,z coordinates:          {x:.5E}    {y:.5E}   {z:.5E}
 u,v,w direction cosines:    {u:.5E}   {v:.5E}   {w:.5E}
 energy = 1.40000E+01    weight = 1.00000E+00    time = 4.23568E+01
 the distance to surface {surface:9d} from the last event is {last_event_distance:.5E}
 the distance to collision from the last event is 1.00000E+36
 the number of neutron  collisions so far in this history is 0
{candidate_block}
""".format(number=number, history=history, cell=cell, surface=surface,
           x=point[0], y=point[1], z=point[2],
           u=direction[0], v=direction[1], w=direction[2],
           last_event_distance=last_event_distance,
           candidate_block=(
               "\n the cells so far found on the other side of surface "
               "{0} of cell {1}\n"
               " (and the surface with respect to which the point x,y,z had "
               "the wrong sense) are:\n"
               " (see chapter 5 of the user manual.)\n\n {2}\n".format(
                   surface, cell, "   ".join(str(value) for value in candidates))
               if candidates else ""))


def test_read_mcnp_lost_particles_streams_complete_and_incomplete_blocks(tmp_path):
    outp = tmp_path / "outp"
    outp.write_text(
        "MCNP output comments mentioning lost particles must be ignored\n" +
        _event_log_tail(
            history=801990, surface=140476,
            world_point=(-209.2, 742.4, -319.9),
            world_direction=(-0.8471, -0.2643, -0.4611),
            local_point=(769.2, 57.32, -319.9),
            local_direction=(0.04133, -0.8864, -0.4611)) +
        _newcel_block(number=1, history=801990, cell=139259, surface=140476,
                      point=(769.201, 57.3249, -319.938),
                      direction=(0.0413341, -0.886371, -0.461127),
                      candidates=(140583, 140584, 140585)) +
        "1   lost particle no.   2     no cell found in subroutine newcel     history no. 802000\n",
        encoding="utf-8")

    report = ath.read_mcnp_lost_particles(outp)

    assert report["schema"] == ath.MCNP_LOST_PARTICLE_SCHEMA
    assert report["record_count"] == 1
    assert report["skipped_record_count"] == 1
    record = report["records"][0]
    assert record["history_number"] == 801990
    assert record["current_cell_id"] == 139259
    assert record["surface_id"] == 140476
    assert record["point"] == (769.201, 57.3249, -319.938)
    assert record["direction"] == (0.0413341, -0.886371, -0.461127)
    assert record["last_event_surface_distance"] == 5.33130e-05
    assert record["mcnp_candidate_surface_id"] == 140476
    assert record["mcnp_candidate_source_cell_id"] == 139259
    assert record["mcnp_candidate_cell_ids"] == [140583, 140584, 140585]
    assert record["event_log"]["surface_id"] == 140476
    assert record["event_log"]["world_point"] == (-209.2, 742.4, -319.9)
    assert record["event_log"]["local_point"] == (769.2, 57.32, -319.9)
    assert "subroutine" not in record
    assert "particle_type" not in record
    assert "energy" not in record
    assert "weight" not in record
    assert "time" not in record
    assert "collision_count" not in record
    assert "direction_precision" not in record
    assert report["skipped_records"][0]["missing_fields"] == [
        "surface_id", "current_cell_id", "point", "direction"]


def test_read_mcnp_lost_particles_keeps_final_world_only_event(tmp_path):
    outp = tmp_path / "outp"
    outp.write_text(
        _event_log_tail(
            history=13, surface=71, world_point=(1.0, 2.0, 3.0),
            include_local=False) +
        _newcel_block(
            number=1, history=13, cell=1, surface=71,
            point=(1.0, 2.0, 3.0)), encoding="utf-8")

    event = ath.read_mcnp_lost_particles(outp)["records"][0]["event_log"]

    assert event["surface_id"] == 71
    assert event["world_point"] == (1.0, 2.0, 3.0)
    assert "local_point" not in event


def test_read_mcnp_lost_particles_does_not_overwrite_summary_vectors(tmp_path):
    outp = tmp_path / "outp"
    outp.write_text(
        _newcel_block(
            number=1, history=13, cell=7, surface=71,
            point=(1.0, 2.0, 3.0), direction=(0.0, 1.0, 0.0)) +
        " x,y,z coordinates:  91.0 92.0 93.0\n"
        " u,v,w direction cosines:  1.0 0.0 0.0\n",
        encoding="utf-8")

    record = ath.read_mcnp_lost_particles(outp)["records"][0]

    assert record["point"] == (1.0, 2.0, 3.0)
    assert record["direction"] == (0.0, 1.0, 0.0)


def test_lost_particle_analysis_reuses_local_transition_diagnostic(
        elite_like_nonadjacent_model, tmp_path):
    outp = tmp_path / "outp"
    outp.write_text(
        _newcel_block(number=1, history=801990, cell=139259, surface=140476,
                      candidates=(140583, 999999)) +
        _newcel_block(number=1, history=801991, cell=139259, surface=140476),
        encoding="utf-8")

    report = elite_like_nonadjacent_model.analysis.analyze_mcnp_lost_particles(outp)

    assert report["schema"] == ath.MCNP_LOST_PARTICLE_ANALYSIS_SCHEMA
    assert report["summary"]["record_count"] == 2
    assert report["summary"]["analysis_status_counts"] == {"analyzed": 2}
    assert report["summary"]["transition_kind_counts"] == {
        "non_adjacent_transition": 2}
    assert report["summary"]["diagnosis_kind_counts"] == {
        "confirmed_geometry_error": 2}
    assert report["summary"]["confirmed_geometry_error_count"] == 2
    assert report["summary"]["candidate_relationship_counts"] == {
        "mcnp_candidates_only": 1,
        "not_reported": 1,
    }
    assert len(report["groups"]) == 1
    group = report["groups"][0]
    assert group["record_count"] == 2
    assert group["universe_id"] == 167
    assert group["current_cell_id"] == 139259
    assert group["surface_id"] == 140476
    assert group["after_cell_id"] == 140583
    assert group["diagnosis_kind"] == "confirmed_geometry_error"
    assert group["diagnosis_subtype"] == "non_adjacent_transition"
    assert group["geometry_error"] is True
    assert group["candidate_relationship_counts"] == {
        "mcnp_candidates_only": 1,
        "not_reported": 1,
    }
    record = report["records"][0]
    assert record["coordinate_frame"] == "universe_local"
    assert "point_precision" not in record
    assert record["surface_projection"]["status"] == "projected"
    assert record["surface_projection"]["accepted"] is True
    assert record["transition_probe"] == {
        "source": "local_boundary_consensus",
        "probe_distance": 1e-6,
        "max_probe_distance": 8e-6,
        "bounded_by_previous_event": False,
        "previous_event_distance_upper_bound": 5.3313e-5,
    }
    assert record["transition"]["evidence_level"] == "adjacency_plus_coverage"
    assert record["diagnosis"] == {
        "kind": "confirmed_geometry_error",
        "subtype": "non_adjacent_transition",
        "geometry_error": True,
    }
    assert record["candidate_comparison"] == {
        "relationship": "mcnp_candidates_only",
        "mcnp_cell_ids": [140583, 999999],
        "model_exact_surface_cell_ids": [],
        "shared_cell_ids": [],
        "mcnp_only_cell_ids": [140583, 999999],
        "model_only_cell_ids": [],
    }
    assert record["surface_context"] == {
        "surface_id": 140476,
        "active_universe_id": 167,
        "same_universe_references": [{
            "cell_id": 139259, "universe_id": 167, "sense": -1,
        }],
        "other_universe_references": [],
    }


def test_lost_particle_analysis_does_not_use_travel_distance_as_probe(
        elite_like_nonadjacent_model, tmp_path):
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=801990, cell=139259, surface=140476,
        last_event_distance=0.478657), encoding="utf-8")

    record = elite_like_nonadjacent_model.analysis \
        .analyze_mcnp_lost_particles(outp)["records"][0]

    assert record["transition_probe"]["probe_distance"] == 1e-6
    assert record["transition_probe"]["max_probe_distance"] == 8e-6
    assert record["transition_probe"]["previous_event_distance_upper_bound"] \
        == 0.478657
    assert record["transition"]["kind"] == "non_adjacent_transition"


def test_lost_particle_analysis_bounds_probe_by_nearby_previous_event(
        elite_like_nonadjacent_model, tmp_path):
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=801990, cell=139259, surface=140476,
        last_event_distance=4e-7), encoding="utf-8")

    record = elite_like_nonadjacent_model.analysis \
        .analyze_mcnp_lost_particles(outp)["records"][0]

    assert record["transition_probe"]["probe_distance"] == 5e-8
    assert record["transition_probe"]["max_probe_distance"] == 4e-7
    assert record["transition_probe"]["bounded_by_previous_event"] is True


def test_lost_particle_plane_projection_uses_printed_precision(tmp_path):
    model = ath.Model()
    source = ath.Plane(1.0, 0.0, 0.0, 1.234567, surface_id=41)
    distinct_card = ath.Plane(1.0, 0.0, 0.0, 1.234567, surface_id=42)
    model.add_cell(region=-source, cell_id=1)
    model.add_cell(region=+distinct_card, cell_id=2)
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=7, cell=1, surface=41,
        point=(1.23457, 0.0, 0.0)), encoding="utf-8")

    report = model.analysis.analyze_mcnp_lost_particles(outp)
    record = report["records"][0]
    projection = record["surface_projection"]

    assert projection["accepted"] is True
    assert projection["correction"] < projection["tolerance"]
    assert math.isclose(projection["point"][0], 1.234567)
    assert record["transition"]["kind"] == "non_adjacent_transition"


def test_lost_particle_analysis_reports_consistent_transition(tmp_path):
    model = ath.Model()
    boundary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=43)
    model.add_cell(region=-boundary, cell_id=1)
    model.add_cell(region=+boundary, cell_id=2)
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=9, cell=1, surface=43, candidates=(2,)),
        encoding="utf-8")

    record = model.analysis.analyze_mcnp_lost_particles(outp)["records"][0]

    assert record["transition"]["kind"] == "valid"
    assert record["diagnosis"] == {
        "kind": "consistent_transition",
        "subtype": "valid",
        "geometry_error": False,
    }
    assert record["candidate_comparison"]["relationship"] == \
        "shared_exact_surface_candidates"
    assert record["candidate_comparison"]["shared_cell_ids"] == [2]
    assert record["surface_context"]["same_universe_references"] == [
        {"cell_id": 1, "universe_id": 0, "sense": -1},
        {"cell_id": 2, "universe_id": 0, "sense": 1},
    ]


def test_lost_particle_analysis_resolves_consistent_world_occurrence(tmp_path):
    model = ath.Model()
    boundary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=45)
    model.add_cell(region=-boundary, cell_id=1)
    model.add_cell(region=+boundary, cell_id=2)
    outp = tmp_path / "outp"
    outp.write_text(
        _event_log_tail(history=12, surface=45) +
        _newcel_block(number=1, history=12, cell=1, surface=45),
        encoding="utf-8")

    report = model.analysis.analyze_mcnp_lost_particles(outp)
    record = report["records"][0]
    occurrence = record["occurrence_reconstruction"]

    assert occurrence["status"] == "resolved_consistent"
    assert occurrence["matching_occurrence_count"] == 1
    assert occurrence["depth"] == 0
    assert occurrence["ancestor_cell_ids"] == []
    assert occurrence["point_matches"] is True
    assert occurrence["direction_matches"] is True
    assert len(model._sys.volume_path_resolve_at_point(-1e-4, 0.0, 0.0)[
        "world_to_local"]) == 12
    assert report["summary"]["occurrence_status_counts"] == {
        "resolved_consistent": 1}
    assert report["groups"][0]["occurrence_status_counts"] == {
        "resolved_consistent": 1}
    assert not any(key.startswith("_") for key in record["event_log"])


def test_targeted_occurrence_resolver_reports_ancestor_and_overlap():
    model = ath.Model()
    outer = ath.Sphere(0.0, 0.0, 0.0, radius=4.0, surface_id=51)
    child_boundary = ath.Sphere(
        0.0, 0.0, 0.0, radius=1.0, surface_id=52)
    model.add_cell(region=-outer, cell_id=10, fill=7)
    model.add_cell(region=-outer, cell_id=11, fill=7)
    model.add_cell(
        region=-child_boundary, cell_id=20, universe=7)

    ancestor = model._sys.volume_path_resolve_cell_at_point(
        0.0, 0.0, 0.0, 10, 0)
    assert ancestor["status"] == "unique"
    assert ancestor["path"]["cell_id"] == 10
    assert ancestor["path"]["depth"] == 0

    child = model._sys.volume_path_resolve_cell_at_point(
        0.0, 0.0, 0.0, 20, 7)
    assert child == {"status": "multiple", "path": None}

    batch = model._sys.volume_path_resolve_cell_point_sets([
        ([(0.0, 0.0, 0.0)], 10, 0),
        ([(0.0, 0.0, 0.0)], 20, 7),
        ([(20.0, 0.0, 0.0)], 20, 7),
    ], requested_workers=1)
    assert batch["results"][0]["status"] == "unique"
    assert batch["results"][0]["path"]["cell_id"] == 10
    assert batch["results"][1] == {
        "status": "multiple",
        "tested_point_count": 1,
        "matching_occurrence_count": 2,
        "path": None,
    }
    assert batch["results"][2] == {
        "status": "none",
        "tested_point_count": 1,
        "matching_occurrence_count": 0,
        "path": None,
    }
    assert batch["stats"]["point_set_count"] == 3
    assert batch["stats"]["completed_point_set_count"] == 3
    assert batch["stats"]["actual_workers"] == 1


def test_lost_particle_analysis_validates_occurrence_batch_resources(tmp_path):
    model = ath.Model()
    boundary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=45)
    model.add_cell(region=-boundary, cell_id=1)
    model.add_cell(region=+boundary, cell_id=2)
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=12, cell=1, surface=45), encoding="utf-8")

    with pytest.raises(TypeError, match="workers must be an integer"):
        model.analysis.analyze_mcnp_lost_particles(outp, workers=True)
    with pytest.raises(ValueError, match="workers must be non-negative"):
        model.analysis.analyze_mcnp_lost_particles(outp, workers=-1)
    with pytest.raises(TypeError, match="max_parallel_scratch_bytes"):
        model.analysis.analyze_mcnp_lost_particles(
            outp, max_parallel_scratch_bytes=1.5)
    with pytest.raises(ValueError, match="max_parallel_scratch_bytes"):
        model.analysis.analyze_mcnp_lost_particles(
            outp, max_parallel_scratch_bytes=-1)


def test_transform_evidence_resolves_occurrence_without_cell_containment(
        tmp_path):
    model = ath.Model()
    outer = ath.Sphere(0.0, 0.0, 0.0, radius=4.0, surface_id=71)
    child_boundary = ath.Sphere(
        0.0, 0.0, 0.0, radius=1.0, surface_id=72)
    model.add_cell(region=-outer, cell_id=10, fill=7)
    model.add_cell(region=-child_boundary, cell_id=20, universe=7)
    precision = (1e-3, 1e-3, 1e-3)

    native = model._sys.volume_path_resolve_cell_from_transform_evidence(
        20, 7,
        (2.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (2.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        precision, precision, precision, precision)

    assert model._sys.volume_path_resolve_cell_at_point(
        2.0, 0.0, 0.0, 20, 7)["status"] == "none"
    assert native["status"] == "unique"
    assert native["path"]["ancestor_cell_indices"] == [0]
    assert native["path"]["world_to_local"] == pytest.approx(
        (1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0))

    outp = tmp_path / "outp"
    outp.write_text(
        _event_log_tail(
            history=17, surface=72,
            world_point=(2.0, 0.0, 0.0), local_point=(2.0, 0.0, 0.0)) +
        _newcel_block(
            number=1, history=17, cell=20, surface=72,
            point=(2.0, 0.0, 0.0)),
        encoding="utf-8")

    occurrence = model.analysis.analyze_mcnp_lost_particles(outp)[
        "records"][0]["occurrence_reconstruction"]

    assert occurrence["status"] == "resolved_consistent"
    assert occurrence["resolution_evidence"] == "transform_evidence"
    assert occurrence["ancestor_cell_ids"] == [10]


def test_lost_particle_analysis_does_not_confirm_imprecise_receipt(tmp_path):
    model = ath.Model()
    boundary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=44)
    model.add_cell(region=-boundary, cell_id=1)
    model.add_cell(region=+boundary, cell_id=2)
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=9, cell=1, surface=44,
        point=(1.0, 0.0, 0.0)), encoding="utf-8")

    record = model.analysis.analyze_mcnp_lost_particles(outp)["records"][0]

    assert record["surface_projection"]["status"] == \
        "outside_print_precision"
    assert record["diagnosis"] == {
        "kind": "insufficient_print_precision",
        "subtype": "outside_print_precision",
        "geometry_error": None,
    }


@pytest.mark.parametrize(("region_factory", "expected_subtype"), [
    (lambda primary, inactive: -primary & -inactive,
     "reported_cell_contains_neither_side"),
    (lambda primary, inactive: -primary | +inactive,
     "reported_surface_not_active_at_witness"),
    (lambda primary, inactive: +primary,
     "direction_enters_reported_cell"),
])
def test_lost_particle_analysis_labels_reported_state_mismatch(
        region_factory, expected_subtype, tmp_path):
    model = ath.Model()
    primary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=61)
    inactive = ath.Plane(1.0, 0.0, 0.0, -10.0, surface_id=62)
    model.add_cell(region=region_factory(primary, inactive), cell_id=1)
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=10, cell=1, surface=61), encoding="utf-8")

    record = model.analysis.analyze_mcnp_lost_particles(outp)["records"][0]

    assert record["transition"]["kind"] == "ambiguous_boundary"
    assert record["diagnosis"] == {
        "kind": "reported_state_mismatch",
        "subtype": expected_subtype,
        "geometry_error": None,
    }
    assert record["rounding_recovery"]["status"] == "no_candidate"


def test_lost_particle_analysis_recovers_witness_inside_rounding_envelope(
        tmp_path):
    model = ath.Model()
    primary = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=63)
    tangent = ath.Plane(0.0, 1.0, 0.0, 2e-6, surface_id=64)
    model.add_cell(region=-primary & +tangent, cell_id=1)
    model.add_cell(region=+primary & +tangent, cell_id=2)
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=11, cell=1, surface=63), encoding="utf-8")

    record = model.analysis.analyze_mcnp_lost_particles(outp)["records"][0]

    assert record["transition"]["kind"] == "ambiguous_boundary"
    assert record["rounding_recovery"]["status"] == "candidate_found"
    assert record["rounding_recovery"]["exit_candidate_count"] > 0
    assert record["rounding_recovery"]["transition_kind"] == "valid"
    assert record["diagnosis"] == {
        "kind": "receipt_rounding_sensitive",
        "subtype": "valid",
        "geometry_error": None,
    }


@pytest.mark.parametrize(("surface_factory", "point"), [
    (lambda surface_id: ath.Sphere(0.0, 0.0, 0.0, 1.0,
                                   surface_id=surface_id),
     (1.00001, 0.0, 0.0)),
    (lambda surface_id: ath.ZCylinder(0.0, 0.0, 1.0,
                                      surface_id=surface_id),
     (1.00001, 0.0, 0.0)),
    (lambda surface_id: ath.ZCone(0.0, 0.0, 0.0, 1.0,
                                  surface_id=surface_id),
     (1.00001, 0.0, 1.0)),
    (lambda surface_id: ath.Quadric(
        1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0,
        surface_id=surface_id),
     (1.00001, 0.0, 0.0)),
    (lambda surface_id: ath.ZTorus(0.0, 0.0, 0.0, 2.0, 1.0,
                                   surface_id=surface_id),
     (3.00001, 0.0, 0.0)),
])
def test_lost_particle_projection_supports_curved_analytical_surfaces(
        surface_factory, point, tmp_path):
    model = ath.Model()
    source = surface_factory(51)
    distinct_card = surface_factory(52)
    model.add_cell(region=-source, cell_id=1)
    model.add_cell(region=+distinct_card, cell_id=2)
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=8, cell=1, surface=51, point=point),
        encoding="utf-8")

    record = model.analysis.analyze_mcnp_lost_particles(outp)["records"][0]

    assert record["surface_projection"]["status"] == "projected"
    assert record["surface_projection"]["accepted"] is True
    assert record["transition"]["kind"] == "non_adjacent_transition"


def test_lost_particle_analysis_reports_model_mismatch_without_aborting(tmp_path):
    model = ath.Model()
    plane = ath.Plane(1.0, 0.0, 0.0, 0.0, surface_id=1)
    model.add_cell(region=-plane, cell_id=1)
    outp = tmp_path / "outp"
    outp.write_text(_newcel_block(
        number=1, history=7, cell=999, surface=1), encoding="utf-8")

    report = model.analysis.analyze_mcnp_lost_particles(outp)

    assert report["summary"]["analysis_status_counts"] == {
        "model_mismatch_missing_current_cell": 1}
    assert report["records"][0]["transition"] is None
    assert report["records"][0]["diagnosis"] == {
        "kind": "model_mismatch",
        "subtype": "model_mismatch_missing_current_cell",
        "geometry_error": None,
    }
