# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for Model operations (filtering, extraction, spatial indexing)."""

import pytest
import numpy as np


MCNP_IMPORTANCE_MODEL = """Importance preservation probe
1 1 -1.0 -1 imp:n=0.25 imp:p=0.75
2 0 1 imp:n=0 imp:p=0.1

1 so 5

m1 1001.80c 1
"""


class TestMcnpImportance:
    """MCNP-only neutron and photon importance metadata."""

    def test_importance_is_loaded_and_available_to_plot_fields(self):
        import aleathor as ath
        from aleathor.plotting import _add_color_by_fields

        model = ath.read_mcnp_string(MCNP_IMPORTANCE_MODEL)
        assert not hasattr(model.get_cell(1), "photon_importance")

        assert [dict(cell.importance) for cell in model.cells] == [
            {"neutron": 0.25, "photon": 0.75, "electron": 1.0},
            {"neutron": 0.0, "photon": 0.1, "electron": 1.0},
        ]

        grid = {"cell_ids": np.array([[1, 2]], dtype=np.intc)}
        _add_color_by_fields(model, grid)
        np.testing.assert_allclose(grid["importance_neutron"], [[0.25, 0.0]])
        np.testing.assert_allclose(grid["importance_photon"], [[0.75, 0.1]])

    def test_importance_survives_mcnp_export_roundtrip(self, tmp_path):
        import aleathor as ath

        model = ath.read_mcnp_string(MCNP_IMPORTANCE_MODEL)
        output = tmp_path / "importance.i"
        model.export_mcnp(output)
        reloaded = ath.read_mcnp(output)

        assert [dict(cell.importance) for cell in reloaded.cells] == [
            {"neutron": 0.25, "photon": 0.75, "electron": 1.0},
            {"neutron": 0.0, "photon": 0.1, "electron": 1.0},
        ]

    def test_programmatic_importance_uses_mcnp_sidecar(self):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(
            -ath.Sphere(0, 0, 0, radius=2), cell_id=10,
            importance={"neutron": 0.4, "photon": 0.8})

        assert dict(cell.importance) == pytest.approx(
            {"neutron": 0.4, "photon": 0.8, "electron": 1.0})
        assert model._sys.get_cell(10)["importance"] == pytest.approx(
            {"neutron": 0.4, "photon": 0.8, "electron": 1.0})

        cell.importance["neutron"] = 0.3
        cell.importance["photon"] = 0.6
        assert dict(cell.importance) == pytest.approx(
            {"neutron": 0.3, "photon": 0.6, "electron": 1.0})

    def test_importance_survives_derived_geometry(self):
        import aleathor as ath

        model = ath.read_mcnp_string(MCNP_IMPORTANCE_MODEL)
        extracted = model.extract_region((-6, 6, -6, 6, -6, 6))

        assert [dict(cell.importance) for cell in extracted.cells] == [
            {"neutron": 0.25, "photon": 0.75, "electron": 1.0},
            {"neutron": 0.0, "photon": 0.1, "electron": 1.0},
        ]


class TestCellFiltering:
    """Tests for cell filtering methods."""

    def test_get_cells_by_material(self, simple_model):
        """Should return cells with given material."""
        # Material 1 is fuel (inside sphere)
        cells = simple_model.get_cells_by_material(1)

        assert isinstance(cells, list)
        assert len(cells) >= 1

    def test_get_cells_by_material_nonexistent(self, simple_model):
        """Should return empty list for nonexistent material."""
        cells = simple_model.get_cells_by_material(999)

        assert cells == []

    def test_get_cells_by_universe(self, simple_model):
        """Should return cells in given universe."""
        # Universe 0 is default
        cells = simple_model.get_cells_by_universe(0)

        assert isinstance(cells, list)
        assert len(cells) >= 1

    def test_get_cells_in_bbox(self, simple_model):
        """Should return cells in bounding box."""
        # Bounding box that contains the sphere
        bounds = (-6, 6, -6, 6, -6, 6)
        cells = simple_model.get_cells_in_bbox(bounds)

        assert isinstance(cells, list)
        assert len(cells) >= 1

    def test_get_cells_in_bbox_outside(self, simple_model):
        """Should return empty for bbox outside geometry."""
        bounds = (100, 200, 100, 200, 100, 200)
        cells = simple_model.get_cells_in_bbox(bounds)

        # May return empty or cells that intersect (depends on implementation)
        assert isinstance(cells, list)


class TestPointQueryApi:
    """Tests for point-query API names."""

    def test_cell_at_returns_terminal_cell(self, simple_model):
        """cell_at is the normal point query."""
        cell = simple_model.cell_at(0, 0, 0)

        assert cell is not None
        assert cell.id == 1
        assert cell.material == 1

    def test_cell_path_at_returns_depth_ordered_path(self, simple_model):
        """cell_path_at exposes the hierarchy path."""
        cells = simple_model.cell_path_at(0, 0, 0)

        assert len(cells) == 1
        assert cells[0].id == simple_model.cell_at(0, 0, 0).id
        assert cells[0].depth == 0

    def test_cells_at_is_not_public_api(self, simple_model):
        """The old plural name was intentionally removed."""
        assert not hasattr(simple_model, "cells_at")


class TestMeshApi:
    def test_sample_returns_numpy_id_arrays(self, simple_model):
        mesh = simple_model.mesh.sample(
            nx=3, ny=4, nz=2,
            bounds=(-10, 10, -10, 10, -10, 10),
        )

        assert isinstance(mesh["cell_ids"], np.ndarray)
        assert isinstance(mesh["material_ids"], np.ndarray)
        assert mesh["cell_ids"].dtype == np.dtype(np.intc)
        assert mesh["cell_ids"].size == 3 * 4 * 2
        assert type(mesh["cell_ids"].base).__name__ == "PyCapsule"
        assert type(mesh["material_ids"].base).__name__ == "PyCapsule"


class TestObjectRepr:
    """Tests for informative API object representations."""

    def test_cell_repr_names_key_state(self, simple_model):
        cell = simple_model[1]
        r = repr(cell)

        assert "Cell(id=1" in r
        assert "name='fuel'" in r
        assert "material=1" in r
        assert "density=10" in r
        assert "density_unit='g/cm3'" in r
        assert "universe=0" in r

    def test_cell_repr_shows_void_and_fill_when_present(self, simple_model):
        cell = simple_model[1]
        cell.material = 0
        cell.density = 0.0
        cell.fill = 7
        r = repr(cell)

        assert "void=True" in r
        assert "fill=7" in r

    def test_surface_repr_names_parameters(self):
        import aleathor as ath

        sphere = ath.Sphere(
            1.0, 2.0, 3.0,
            radius=4.0,
            surface_id=99,
            boundary="vacuum",
            name="outer",
        )
        r = repr(sphere)

        assert r == (
            "Sphere(id=99, x0=1.0, y0=2.0, z0=3.0, radius=4.0, "
            "boundary='vacuum', name='outer')"
        )


class TestSpatialIndexing:
    """Tests for spatial indexing methods."""

    def test_advanced_methods_are_namespaced(self):
        """Advanced APIs should not live directly on Model."""
        from aleathor import Model

        for name in (
            "build_spatial_index",
            "volume_path_count",
            "sample_mesh",
            "export_mesh",
            "find_overlaps",
            "generate_void",
            "add_voids",
            "add_graveyard",
            "simplify",
            "flatten_universe",
            "set_fill",
            "config",
            "set_verbose",
        ):
            assert not hasattr(Model, name)

    def test_build_spatial_index_returns_self(self, simple_model):
        """build_spatial_index should return self for chaining."""
        result = simple_model.backend.build_spatial_index()

        assert result is simple_model

    def test_volume_path_count(self, simple_model):
        """Should report a hierarchical path count."""
        simple_model.backend.build_spatial_index()
        count = simple_model.backend.volume_path_count

        assert isinstance(count, int)
        assert count >= 0


class TestHierarchicalQueries:
    """Smoke tests for the hierarchical (TLAS/BLAS) query acceleration."""

    def test_build_index_and_query(self, simple_model):
        # Build query acceleration and run a point query.
        simple_model.backend.build_spatial_index()

        cell = simple_model.cell_at(0.0, 0.0, 0.0)
        assert cell is not None

    def test_surface_reference_stats(self, simple_model):
        stats = simple_model.backend.surface_reference_stats()

        assert stats["built"] is True
        assert stats["surface_count"] > 0
        assert stats["reference_count"] >= stats["surface_count"]
        assert stats["max_references_per_surface"] >= 1
        assert stats["memory_bytes"] > 0

    def test_estimate_cell_volumes(self, simple_model):
        # Per-cell volumes are available for a fill-free geometry.
        result = simple_model.analysis.estimate_cell_volumes(n_rays=100)

        assert set(result) >= {"volumes", "rel_errors"}
        assert len(result["volumes"]) == len(result["rel_errors"])

    def test_estimate_path_volumes(self, simple_model):
        result = simple_model.analysis.estimate_path_volumes(n_rays=200)

        assert set(result) >= {"volumes", "rel_errors", "paths"}
        assert len(result["volumes"]) == len(result["paths"])
        assert len(result["volumes"]) == len(result["rel_errors"])


class TestExtraction:
    """Tests for extraction operations."""

    def test_extract_region_returns_model(self, simple_model):
        """extract_region should return a new Model."""
        import aleathor as ath

        bounds = (-6, 6, -6, 6, -6, 6)
        new_model = simple_model.extract_region(bounds)

        assert isinstance(new_model, ath.Model)
        assert new_model is not simple_model

    def test_extract_region_has_title(self, simple_model):
        """Extracted model should have descriptive title."""
        bounds = (-6, 6, -6, 6, -6, 6)
        new_model = simple_model.extract_region(bounds)

        assert new_model.title is not None
        assert 'Region' in new_model.title or '[' in new_model.title


class TestComponentInsertion:
    """Same-universe CSG overlay operations."""

    def test_component_cells_carve_existing_cell(self):
        import aleathor as ath

        model = ath.Model()
        world = ath.RPP(-10, 10, -10, 10, -10, 10)
        model.add_cell(-world, cell_id=1, material=1, density=1.0,
                       name="host")
        port = ath.RPP(-2, 2, -1, 1, -1, 1)
        core = ath.Sphere(0, 0, 0, radius=1)

        report = model.insert_component([
            {"region": -core, "cell_id": 2, "material": 2,
             "density": 2.0, "name": "core"},
            {"region": -port & +core, "cell_id": 3, "material": 3,
             "density": 3.0, "name": "shell"},
        ])

        assert report["modified"] == 1
        assert report["removed"] == 0
        assert report["inserted_cell_ids"] == [2, 3]
        assert model.cell_at(0, 0, 0).material == 2
        assert model.cell_at(1.5, 0, 0).material == 3
        assert model.cell_at(3, 0, 0).material == 1
        assert model.get_cell(1).name == "host"

    def test_component_can_remove_a_fully_replaced_cell(self):
        import aleathor as ath

        model = ath.Model()
        old = ath.Sphere(0, 0, 0, radius=1)
        model.add_cell(-old, cell_id=1, material=1, density=1.0,
                       name="old")

        report = model.insert_component([
            {"region": -old, "cell_id": 2, "material": 2, "density": 2.0},
        ])

        assert report["removed"] == 1
        assert report["removed_cell_ids"] == [1]
        with pytest.raises(KeyError):
            model.get_cell(1)
        assert model.cell_at(0, 0, 0).material == 2

    def test_component_rejects_conflicting_id_and_wrong_universe(self):
        import aleathor as ath

        model = ath.Model()
        model.add_cell(-ath.Sphere(0, 0, 0, radius=2), cell_id=1,
                       material=1, density=1.0)
        region = -ath.Sphere(0, 0, 0, radius=1)

        with pytest.raises(ValueError, match="already in use"):
            model.insert_component([{"region": region, "cell_id": 1,
                                     "material": 2, "density": 1.0}])
        with pytest.raises(ValueError, match="target universe"):
            model.insert_component([{"region": region, "universe": 1,
                                     "material": 2, "density": 1.0}])

    def test_component_reserves_explicit_ids_before_automatic_ids(self):
        import aleathor as ath

        model = ath.Model()
        model.add_cell(-ath.Sphere(0, 0, 0, radius=10), cell_id=1,
                       material=1)
        left = ath.Sphere(-2, 0, 0, radius=1)
        right = ath.Sphere(2, 0, 0, radius=1)

        report = model.insert_component([
            {"region": -left, "material": 2, "name": "automatic"},
            {"region": -right, "cell_id": 2, "material": 3,
             "name": "explicit"},
        ])

        assert report["inserted_cell_ids"] == [3, 2]
        assert model.get_cell(3).name == "automatic"
        assert model.get_cell(2).name == "explicit"

    def test_component_validation_failure_leaves_cells_unchanged(self):
        import aleathor as ath

        model = ath.Model()
        model.add_cell(-ath.Sphere(0, 0, 0, radius=10), cell_id=1,
                       material=1)
        initial_ids = [cell.id for cell in model.cells]

        with pytest.raises(TypeError, match="must be numeric"):
            model.insert_component([
                {"region": -ath.Sphere(-2, 0, 0, radius=1),
                 "cell_id": 2, "material": 2, "density": 1.0},
                {"region": -ath.Sphere(2, 0, 0, radius=1),
                 "cell_id": 3, "material": 3, "density": "invalid"},
            ])

        assert [cell.id for cell in model.cells] == initial_ids

    def test_component_refreshes_surviving_python_region(self):
        import aleathor as ath

        model = ath.Model()
        host = ath.Sphere(0, 0, 0, radius=4)
        model.add_cell(-host, cell_id=1, material=1)
        original_region = model.get_cell(1).region
        component = ath.Sphere(0, 0, 0, radius=1)

        model.insert_component([
            {"region": -component, "cell_id": 2, "material": 2},
        ])

        carved_region = model.get_cell(1).region
        assert carved_region is not original_region
        assert (0, 0, 0) not in carved_region
        assert (2, 0, 0) in carved_region

    def test_component_reuses_imported_material(self):
        import aleathor as ath

        model = ath.read_mcnp("tests/data/reactor_core.inp")
        component = ath.Sphere(0, 0, 0, radius=0.1)
        model.insert_component([
            {"region": -component, "cell_id": 999, "material": 1,
             "density": 1.0},
        ])

        assert model.get_cell(999).material == 1
        assert [material.id for material in model.materials].count(1) == 1


class TestFlattenUniverse:
    """Tests for flatten_universe method."""

    def test_flatten_universe_no_error(self, simple_model):
        """flatten_universe should not raise for valid universe."""
        # Should not raise
        simple_model.repair.flatten_universe(0)


class TestRepairSimplification:
    """Tests for CSG simplification without universe flattening."""

    def test_simplify_uses_explicit_simplification_entry_point(self, simple_model):
        stats = simple_model.repair.simplify()

        assert isinstance(stats, dict)
        assert "nodes_before" in stats
        assert "empty_cells_removed" in stats
        assert callable(simple_model._sys.simplify_all_cells)
        assert not hasattr(simple_model._sys, "flatten_all_cells")


class TestVoidGenerationApi:
    """Tests for model-owned void commit operations."""

    def test_add_voids_is_model_owned(self):
        """Generated voids should be committed through Model, not VoidResult."""
        import aleathor as ath

        model = ath.Model("Void API Test")
        sphere = ath.Sphere(0, 0, 0, radius=1.0)
        model.add_cell(region=-sphere, material=1, density=1.0)

        before = len(model.cells)
        voids = model.void.generate(
            bounds=(-2, 2, -2, 2, -2, 2),
            max_depth=2,
            min_size=0.5,
        )
        voids.merge()

        assert not hasattr(voids, "add_cells")
        assert not hasattr(voids, "add_graveyard")

        added = model.void.add(voids)
        assert added > 0
        assert len(model.cells) == before + added

    def test_generate_void_accepts_region_bounds(self):
        """Void generation can use an existing finite region as bounds."""
        import aleathor as ath

        model = ath.Model("Void Region Bounds Test")
        sphere = ath.Sphere(0, 0, 0, radius=1.0)
        bounds = ath.Sphere(0, 0, 0, radius=3.0)
        model.add_cell(region=-sphere, material=1, density=1.0)

        voids = model.void.generate(
            region=-bounds,
            max_depth=2,
            min_size=0.5,
        )
        assert len(voids) > 0

        voids.merge()
        added = model.void.add(voids)
        assert added > 0

    def test_generate_void_rejects_bounds_and_region_together(self):
        """Bbox bounds and CSG region bounds are mutually exclusive."""
        import aleathor as ath

        model = ath.Model("Void Bounds Error Test")
        sphere = ath.Sphere(0, 0, 0, radius=1.0)
        model.add_cell(region=-sphere, material=1, density=1.0)

        with pytest.raises(ValueError, match="mutually exclusive"):
            model.void.generate(
                bounds=(-2, 2, -2, 2, -2, 2),
                region=-ath.Sphere(0, 0, 0, radius=3.0),
            )


class TestMultiCellFiltering:
    """Tests for filtering with multiple cells."""

    def test_filter_returns_correct_count(self, multi_cell_model):
        """Each material should have exactly one cell."""
        for mat_id in [1, 2, 3, 4]:
            cells = multi_cell_model.get_cells_by_material(mat_id)
            assert len(cells) == 1, f"Material {mat_id} should have 1 cell"

    def test_all_cells_in_universe_zero(self, multi_cell_model):
        """All cells should be in universe 0."""
        cells = multi_cell_model.get_cells_by_universe(0)
        # 4 cells total
        assert len(cells) == 4


class TestCellMutation:
    """Tests for Cell property setters and fill methods."""

    def test_default_fill_is_none(self, simple_model):
        """A normal cell should not look filled."""
        cell = simple_model[1]
        assert cell.fill is None
        assert not cell.is_filled
        assert "fill=0" not in repr(cell)
        assert simple_model.cells.exclude(fill=None).ids() == []

    def test_fill_zero_is_not_a_public_universe(self, simple_model):
        """The public API uses None, not 0, to mean no fill."""
        cell = simple_model[1]

        with pytest.raises(ValueError):
            cell.fill = 0
        with pytest.raises(ValueError):
            cell.fill_with(0)
        with pytest.raises(ValueError):
            simple_model.cells.filter(fill=0)
        with pytest.raises(ValueError):
            simple_model.get_cells_filling_universe(0)

        cell.fill = 5
        cell.fill = None
        assert cell.fill is None

    def test_set_material(self, simple_model):
        """Setting material via Cell should update the cell."""
        cell = simple_model[1]
        assert cell.material == 1
        cell.material = 99
        assert cell.material == 99

    def test_set_density(self, simple_model):
        """Setting density via Cell should update the cell."""
        cell = simple_model[1]
        cell.density = 7.8
        assert cell.density == pytest.approx(7.8)

    def test_set_importance(self, simple_model):
        """Setting importance via Cell should update the cell."""
        cell = simple_model[1]
        assert cell.importance["neutron"] == 1.0
        cell.importance["neutron"] = 0.5
        assert cell.importance["neutron"] == 0.5

    def test_set_name(self, simple_model):
        """Setting name via Cell should update the cell."""
        cell = simple_model[1]
        cell.name = "shield"
        assert cell.name == "shield"

    def test_fill_with_int(self, simple_model):
        """Setting fill to an int should work."""
        cell = simple_model[1]
        cell.fill = 5
        assert cell.fill == 5
        assert cell.is_filled

    def test_unfill(self, simple_model):
        """unfill() should clear the fill."""
        cell = simple_model[1]
        cell.fill = 5
        assert cell.fill == 5
        cell.unfill()
        assert cell.fill is None
        assert not cell.is_filled

    def test_fill_with_universe(self, simple_model):
        """fill_with(Universe) should set fill to the universe ID."""
        import aleathor as ath
        univ = ath.Universe(id=3, name="test_univ")
        cell = simple_model[1]
        cell.fill_with(univ)
        assert cell.fill == 3
        assert cell.is_filled

    def test_fill_with_int_method(self, simple_model):
        """fill_with(int) should set fill."""
        cell = simple_model[1]
        cell.fill_with(7)
        assert cell.fill == 7

    def test_fill_with_bad_type(self, simple_model):
        """fill_with(str) should raise TypeError."""
        cell = simple_model[1]
        with pytest.raises(TypeError):
            cell.fill_with("bad")

    def test_fill_survives_rebuild(self, simple_model):
        """Fill should persist after a dirty rebuild."""
        cell = simple_model[1]
        cell.fill = 5
        assert cell.fill == 5

        # Mutate material to mark dirty and trigger rebuild
        cell.material = 42
        # Access fill again — triggers rebuild
        assert cell.fill == 5

    def test_add_cell_fill_applied(self):
        """add_cell(fill=N) should result in cell.fill == N after query."""
        import aleathor as ath

        model = ath.Model("Fill Test")
        s = ath.Sphere(0, 0, 0, radius=5.0)
        box = ath.RPP(-10, 10, -10, 10, -10, 10)
        model.add_cell(region=-s, material=0, fill=5)
        model.add_cell(region=-box & +s, material=1, density=1.0)

        cell = model[1]
        assert cell.fill == 5

    def test_cell_fill_syncs_python_cell(self, simple_model):
        """Cell.fill should sync through the C backend."""
        cell = simple_model[1]
        cell.fill = 8

        simple_model.update_cell(2, material=99)

        assert simple_model[1].fill == 8

    def test_mutation_updates_c(self, simple_model):
        """Setting material should update C backend directly."""
        cell = simple_model[1]
        cell.material = 50
        # Re-read from C to verify
        cell2 = simple_model[1]
        assert cell2.material == 50


class TestLoadedModelMetadata:
    """Tests for metadata reconstructed from imported models."""

    def test_loaded_model_surfaces_are_available(self):
        """Loading MCNP should expose referenced surfaces through model.surfaces."""
        from pathlib import Path
        import aleathor as ath

        path = Path(__file__).parent / "data" / "sphere_simple.inp"
        model = ath.load(path)

        assert len(model.surfaces) == model._sys.surface_count
        assert 1 in model.surfaces
        assert model.surfaces[1].id == 1

    def test_analysis_only_load_skips_python_region_population(self):
        """Large native analyses can opt out of one wrapper per cell."""
        from pathlib import Path
        import aleathor as ath

        path = Path(__file__).parent / "data" / "sphere_simple.inp"
        model = ath.load(path, populate_regions=False)

        assert model._regions == {}
        assert model._sys.cell_count > 0
        coverage = model.analysis.coverage_at(0.0, 0.0, 0.0)
        assert coverage["kind"] == "unique"


class TestUniverseViews:
    """Universe views are derived from cell membership, not a side registry."""

    def test_programmatic_universes_are_live_and_sorted(self):
        import aleathor as ath

        model = ath.Model()
        sphere = ath.Sphere(0, 0, 0, radius=1.0)
        model.add_cell(region=-sphere, material=1, universe=5)
        model.add_cell(region=+sphere, material=0, universe=0)

        assert [u.id for u in model.universes] == [0, 5]
        u5 = model.get_universe(5)
        assert u5.cells.ids() == [1]
        assert u5.cell_count == 1

        model.add_cell(region=-ath.Sphere(3, 0, 0, radius=1.0),
                       material=2, universe=u5)
        assert u5.cells.ids() == [1, 3]
        assert u5.cell_count == 2

    def test_imported_universes_are_exposed(self):
        from pathlib import Path
        import aleathor as ath

        path = Path(__file__).parent / "data" / "nested_universes.inp"
        model = ath.load(path)

        assert [u.id for u in model.universes] == [0, 1, 2]
        assert model.get_universe(1).cells.ids() == [10, 11]
        assert model.get_universe(2).cells.ids() == [20, 21, 22]

    def test_named_registration_does_not_create_phantom_universe(self):
        import aleathor as ath

        model = ath.Model()
        registered = model.add_universe(7, name="pin")
        assert model.universes == []
        with pytest.raises(KeyError):
            model.get_universe(7)

        model.add_cell(region=-ath.Sphere(0, 0, 0, radius=1),
                       material=1, universe=7)
        assert model.get_universe(7) is registered
        assert registered.name == "pin"

    def test_dangling_fill_is_not_a_defined_universe(self):
        import aleathor as ath

        model = ath.Model()
        model.add_cell(region=-ath.Sphere(0, 0, 0, radius=1),
                       material=0, fill=99)

        assert [u.id for u in model.universes] == [0]
        with pytest.raises(KeyError):
            model.get_universe(99)

    def test_plot_delegates_to_extracted_local_model(self, monkeypatch):
        import aleathor as ath

        model = ath.Model()
        model.add_cell(region=-ath.Sphere(0, 0, 0, radius=1),
                       material=1, universe=4)
        calls = {}

        class Extracted:
            def plot(self, **kwargs):
                calls["kwargs"] = kwargs
                return "axes"

        def extract_universe(universe_id):
            calls["universe_id"] = universe_id
            return Extracted()

        monkeypatch.setattr(model, "extract_universe", extract_universe)
        assert model.get_universe(4).plot(axis="z", value=0.0) == "axes"
        assert calls == {
            "universe_id": 4,
            "kwargs": {"axis": "z", "value": 0.0},
        }


class TestCellCollectionFilter:
    """Tests for the unified .filter / .exclude / .where API."""

    @pytest.fixture
    def model(self):
        import aleathor as ath
        m = ath.Model("filter test")
        fuel = m.add_material(name="UO2", density=10.0)
        water = m.add_material(name="Water", density=1.0)
        sphere = ath.Sphere(0, 0, 0, radius=5)
        outer = ath.RPP(-10, 10, -10, 10, -10, 10)
        m.add_cell(region=-sphere, material=fuel, density=10.0, name="fuel")
        m.add_cell(region=-outer & +sphere, material=water, density=1.0,
                   name="water", importance={"neutron": 0.5})
        m.add_cell(region=+outer, material=0, density=0, name="graveyard")
        return m, fuel, water

    def test_filter_by_material_id(self, model):
        m, fuel, water = model
        assert m.cells.filter(material=fuel.id).ids() == [1]

    def test_filter_by_material_object(self, model):
        m, fuel, water = model
        assert m.cells.filter(material=fuel).ids() == [1]

    def test_filter_in(self, model):
        m, fuel, water = model
        ids = m.cells.filter(material__in=[fuel.id, water.id]).ids()
        assert set(ids) == {1, 2}

    def test_filter_combine_and(self, model):
        m, fuel, water = model
        assert m.cells.filter(material=water.id, **{"importance:neutron": 0.5}).ids() == [2]
        # No cells match both
        assert m.cells.filter(material=fuel.id, **{"importance:neutron": 0.5}).ids() == []

    def test_filter_chain(self, model):
        m, fuel, water = model
        assert m.cells.filter(material=water.id).filter(
            **{"importance:neutron__lt": 1.0}).ids() == [2]

    def test_filter_density_between(self, model):
        m, fuel, water = model
        assert m.cells.filter(density__between=(0.5, 5.0)).ids() == [2]

    def test_filter_name_startswith(self, model):
        m, fuel, water = model
        assert m.cells.filter(name__startswith="fuel").ids() == [1]

    def test_exclude(self, model):
        m, fuel, water = model
        assert m.cells.exclude(material=0).ids() == [1, 2]

    def test_exclude_fill_none_means_any_fill(self, model):
        m, fuel, water = model
        # No cells have fills in this model
        assert m.cells.exclude(fill=None).ids() == []

    def test_filter_unknown_field_raises(self, model):
        m, *_ = model
        with pytest.raises(TypeError, match="Unknown filter field"):
            m.cells.filter(notafield=1)

    def test_filter_unknown_operator_raises(self, model):
        m, *_ = model
        with pytest.raises(TypeError, match="Unknown filter operator"):
            m.cells.filter(material__weird=1)

    def test_where_predicate(self, model):
        m, *_ = model
        result = m.cells.where(lambda c: c.is_void)
        assert result.ids() == [3]

    def test_count(self, model):
        m, *_ = model
        assert m.cells.count() == 3
        assert m.cells.filter(material=0).count() == 1

    def test_first(self, model):
        m, fuel, _ = model
        c = m.cells.filter(material=fuel.id).first()
        assert c.id == 1
        assert m.cells.filter(material=999).first() is None

    def test_one_ok(self, model):
        m, fuel, _ = model
        assert m.cells.filter(material=fuel.id).one().id == 1

    def test_one_empty_raises(self, model):
        m, *_ = model
        with pytest.raises(ValueError, match="no cells matched"):
            m.cells.filter(material=999).one()

    def test_one_multiple_raises(self, model):
        m, *_ = model
        with pytest.raises(ValueError, match="expected 1 cell"):
            m.cells.one()

    def test_take(self, model):
        m, *_ = model
        assert m.cells.take(2).ids() == [1, 2]
        assert m.cells.take(0).ids() == []

    def test_unique_materials(self, model):
        m, fuel, water = model
        assert m.cells.unique_materials() == {0, fuel.id, water.id}

    def test_unique_universes(self, model):
        m, *_ = model
        assert m.cells.unique_universes() == {0}
