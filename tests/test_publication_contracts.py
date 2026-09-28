# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Regressions for the public API stabilization release."""

import inspect

import pytest

import aleathor as ath


def _three_cells():
    model = ath.Model()
    for cell_id, x in ((1, -6.0), (2, 0.0), (3, 6.0)):
        model.add_cell(-ath.Sphere(x, 0, 0, 2, surface_id=cell_id),
                       cell_id=cell_id, material=cell_id)
    return model


def test_cell_handle_survives_index_compaction_and_observes_other_writes():
    model = _three_cells()
    retained = model[2]
    second = model[2]
    model.remove_cell(1)
    retained.density = 4.5
    assert second.density == pytest.approx(4.5)
    assert model[3].density == 0.0


def test_removed_cell_handle_is_not_revived_by_reused_id():
    model = _three_cells()
    removed = model[2]
    model.remove_cell(2)
    model.add_cell(-ath.Sphere(0, 0, 0, 1, surface_id=20), cell_id=2)
    with pytest.raises(ReferenceError):
        _ = removed.material


def test_fixed_selection_tracks_identities_not_indices():
    model = _three_cells()
    selected = model.cells.filter(material=2)
    model.remove_cell(1)
    assert selected.ids() == [2]
    model.ids.renumber_cells(10)
    assert selected.ids() == [10]


def test_cell_hash_is_stable_across_renumbering():
    model = _three_cells()
    cell = model[2]
    members = {cell}
    model.ids.offset_cells(100)
    assert cell.id == 102
    assert cell in members


def test_material_handle_and_registry_follow_offset():
    model = ath.Model()
    material = model.add_material(1)
    members = {material}
    model.ids.offset_materials(10)
    assert material.id == 11
    assert material in members
    assert model.get_material(11) is material
    new = model.add_material(1)
    assert new.id == 1


def test_material_offset_keeps_mixture_components_coherent():
    model = ath.Model()
    model.add_material(1)
    model.add_material(2)
    mixture_id = model.add_mixture([1, 2], [0.25, 0.75], new_id=3,
                                   name="blend")
    model.add_cell(-ath.Sphere(0, 0, 0, 1), material=mixture_id)
    model.ids.offset_materials(10)
    assert model[1].material == 13
    assert model._sys.find_mixture_by_id(13) is not None
    assert model._mixture_names == {13: "blend"}


def test_conflicting_surface_id_is_rejected_before_cell_creation():
    model = ath.Model()
    model.add_cell(-ath.Sphere(0, 0, 0, 1, surface_id=7), cell_id=1)
    before = model._sys.cell_count
    with pytest.raises(ValueError, match="surface ID 7"):
        model.add_cell(-ath.Sphere(0, 0, 0, 2, surface_id=7), cell_id=2)
    assert model._sys.cell_count == before


def test_imported_region_cannot_be_reused_in_another_model():
    source = ath.read_mcnp_string("title\n1 0 -1\n\n1 so 2\n")
    target = ath.Model()
    with pytest.raises(ValueError, match="different model"):
        target.add_cell(source[1].region, cell_id=1)


def test_mcnp_loaded_model_metadata_remains_editable_and_exportable():
    model = ath.read_mcnp_string("original\n1 0 -1\n\n1 so 2\n")
    model.title = "edited title"
    model.document_name = "edited-model"
    model.comments = "edited comments"
    model[1].name = "core"

    assert model.title == "edited title"
    assert model[1].name == "core"
    assert model.to_mcnp_string().splitlines()[0] == "edited title"

    reloaded = ath.read_alea_string(model.to_alea_string())
    assert reloaded.title == "edited title"
    assert reloaded.document_name == "edited-model"
    assert reloaded.comments == "edited comments"
    assert reloaded[1].name == "core"


@pytest.mark.parametrize("surface,inside,outside", [
    (ath.Plane(0, 0, 1, 0), (0, 0, -1), (0, 0, 1)),
    (ath.XPlane(1), (0, 0, 0), (2, 0, 0)),
    (ath.YPlane(1), (0, 0, 0), (0, 2, 0)),
    (ath.ZPlane(1), (0, 0, 0), (0, 0, 2)),
    (ath.Sphere(0, 0, 0, 2), (0, 0, 0), (3, 0, 0)),
    (ath.XCylinder(0, 0, 2), (0, 0, 0), (0, 3, 0)),
    (ath.YCylinder(0, 0, 2), (0, 0, 0), (3, 0, 0)),
    (ath.ZCylinder(0, 0, 2), (0, 0, 0), (3, 0, 0)),
    (ath.XCone(0, 0, 0, 1), (1, 0, 0), (1, 2, 0)),
    (ath.YCone(0, 0, 0, 1), (0, 1, 0), (2, 1, 0)),
    (ath.ZCone(0, 0, 0, 1), (0, 0, 1), (2, 0, 1)),
    (ath.RPP(-1, 1, -2, 2, -3, 3), (0, 0, 0), (2, 0, 0)),
    (ath.RCC(0, 0, 0, 0, 0, 4, 2), (0, 0, 2), (3, 0, 2)),
    (ath.XTorus(0, 0, 0, 3, 1), (0, 3, 0), (0, 0, 0)),
    (ath.YTorus(0, 0, 0, 3, 1), (3, 0, 0), (0, 0, 0)),
    (ath.ZTorus(0, 0, 0, 3, 1), (3, 0, 0), (0, 0, 0)),
    (ath.Quadric(1, 1, 1, 0, 0, 0, 0, 0, 0, -4),
     (0, 0, 0), (3, 0, 0)),
    (ath.TRC(0, 0, 0, 0, 0, 4, 2, 1), (0, 0, 2), (3, 0, 2)),
    (ath.ELL(-1, 0, 0, 1, 0, 0, 4), (0, 0, 0), (3, 0, 0)),
    (ath.Box(0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4),
     (1, 1, 1), (3, 1, 1)),
    (ath.WED(0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 3),
     (0.5, 0.5, 1), (1.5, 1.5, 1)),
    (ath.REC(0, 0, 0, 0, 0, 4, 3, 0, 0, 0, 1, 0),
     (2, 0.5, 2), (0, 2, 2)),
    (ath.RHP(0, 0, 0, 0, 0, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0),
     (0, 0, 2), (3, 0, 2)),
])
def test_surface_evaluation_and_native_membership(surface, inside, outside):
    assert surface.evaluate(inside) < 0
    assert surface.evaluate(outside) > 0
    model = ath.Model()
    cell = model.add_cell(-surface)
    assert cell.contains_local(*inside)
    assert not cell.contains_local(*outside)


def test_cone_sheet_is_used_by_standalone_and_model_evaluation():
    surface = ath.XCone(0, 0, 0, 1, sheet=1)
    assert surface.evaluate((1, 0, 0)) < 0
    assert surface.evaluate((-1, 0, 0)) > 0
    cell = ath.Model().add_cell(-surface)
    assert cell.contains_local(1, 0, 0)
    assert not cell.contains_local(-1, 0, 0)


def test_surface_evaluation_reports_stale_native_binding(monkeypatch):
    import aleathor.surfaces as surfaces
    monkeypatch.setattr(surfaces._pyalea, "primitive_evaluate", None)
    with pytest.raises(RuntimeError, match="rebuild aleathor"):
        ath.Sphere(0, 0, 0, 1).evaluate((0, 0, 0))


def test_boundary_metadata_reaches_exports():
    model = ath.Model()
    model.add_cell(-ath.Sphere(0, 0, 0, 2, surface_id=1,
                               boundary="reflective"))
    assert "*1" in model.to_mcnp_string()
    assert model.surfaces[1].boundary == "reflective"
    with pytest.raises(ValueError, match="cannot faithfully represent"):
        model.to_serpent_string()


def test_validate_structure_uses_native_material_registry_not_wrapper_cache():
    model = ath.Model()
    model.add_cell(-ath.Sphere(0, 0, 0, 1), material=7)
    assert not any(
        "undefined material 7" in issue
        for issue in model.validate_structure()
    )


def test_surfaces_hydrate_ids_missing_from_nonempty_python_cache():
    model = ath.read_mcnp_string("title\n1 0 -1\n\n1 so 2\n")
    model.add_cell(-ath.Sphere(5, 0, 0, 1, surface_id=500), cell_id=2)
    assert set(model.surfaces) == {1, 500}


def test_y_axis_signed_distance_matches_its_basis_normal():
    plane = ath.SlicePlane.from_axis("y", 2)
    assert plane.basis() == (
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
    )
    assert plane.from_world((3, 5, 7)) == (3.0, 7.0, 3.0)


def test_surface_constructor_signature_is_preserved():
    assert "radius" in inspect.signature(ath.Sphere).parameters


def test_top_level_exports_are_unique_and_include_view_types():
    assert len(ath.__all__) == len(set(ath.__all__))
    assert "ClipPlane" in ath.__all__
    assert "Viewport2D" in ath.__all__
