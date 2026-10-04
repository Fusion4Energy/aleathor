# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests for Model operations (filtering, extraction, spatial indexing)."""

import math
import pytest
import numpy as np


MCNP_IMPORTANCE_MODEL = """Importance preservation probe
1 1 -1.0 -1 imp:n=0.25 imp:p=0.75
2 0 1 imp:n=0 imp:p=0.1

1 so 5

m1 1001.80c 1
"""


@pytest.mark.parametrize("second", ["1 px 1", "1 px 0", "1 96 px 0"])
@pytest.mark.parametrize("from_file", [False, True])
def test_duplicate_mcnp_surface_ids_abort_loading(tmp_path, second, from_file):
    import aleathor as ath

    text = ("Duplicate surfaces\n1 0 -1 imp:n=1\n\n"
            "c First definition\n1 px 0\n" + second +
            "\n\ntr96 0 0 0\n")
    with pytest.raises((ValueError, OSError)) as caught:
        if from_file:
            path = tmp_path / "duplicate.i"
            path.write_text(text)
            ath.load(str(path))
        else:
            ath.read_mcnp_string(text)
    message = str(caught.value)
    assert "Duplicate surface id=1" in message
    assert "line 5" in message
    assert "line 6" in message
    assert "Surface IDs must be unique" in message
    if "96" in second:
        assert "transform=96" in message


def test_distinct_mcnp_surface_ids_allow_identical_geometry():
    import aleathor as ath

    model = ath.read_mcnp_string(
        "Distinct surfaces\n1 0 -1 -2 imp:n=1\n\n"
        "1 px 0\n2 px 0\n\n")
    assert model.get_cell(1) is not None


def test_duplicate_surface_error_preserves_both_locations_for_long_cards():
    import aleathor as ath

    text = ("Long duplicate\n1 0 -420001 imp:n=1\n\n"
            "420001 TZ 1945.740306887072400 -280.752571694456720\n"
            "     -411.870000001534380 1.885000000000000\n"
            "     0.200000000000000 0.200000000000000\n"
            "420001 96 PX 841.1\n\ntr96 0 0 0\n")
    with pytest.raises(ValueError) as caught:
        ath.read_mcnp_string(text)
    message = str(caught.value)
    assert "Surface IDs must be unique." in message
    assert "line 4 [TZ transform=0" in message
    assert "line 7 [PX transform=96 841.1]." in message
    assert "..." in message
    assert "\n" not in message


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

    def test_cell_contains_local_evaluates_an_unplaced_definition(self):
        import aleathor as ath

        model = ath.Model()
        model.add_cell(
            -ath.Sphere(10.0, 0.0, 0.0, radius=1.0),
            cell_id=1, universe=0)
        cell = model.add_cell(
            -ath.Sphere(0.0, 0.0, 0.0, radius=2.0),
            cell_id=81, universe=8)

        assert cell.contains_local(0.0, 0.0, 0.0)
        assert not cell.contains_local(3.0, 0.0, 0.0)
        assert not cell.contains(0.0, 0.0, 0.0)

    def test_cell_contains_retains_every_overlapping_world_claimant(self):
        import aleathor as ath

        model = ath.Model()
        big = model.add_cell(
            -ath.Sphere(0.0, 0.0, 0.0, radius=8.0), cell_id=1)
        small = model.add_cell(
            -ath.Sphere(0.0, 0.0, 0.0, radius=3.0), cell_id=2)

        assert big.contains(0.0, 0.0, 0.0)
        assert small.contains(0.0, 0.0, 0.0)

    def test_cell_contains_includes_parent_and_terminal_occurrences(self):
        import aleathor as ath

        model = ath.Model()
        sphere = ath.Sphere(0.0, 0.0, 0.0, radius=2.0)
        parent = model.add_cell(-sphere, cell_id=1, fill=8)
        child = model.add_cell(-sphere, cell_id=2, universe=8)

        assert parent.contains(0.0, 0.0, 0.0)
        assert child.contains(0.0, 0.0, 0.0)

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

    def test_sample_exposes_composition_diagnostics_and_ties(self):
        import aleathor as ath

        model = ath.Model("split voxel")
        plane = ath.Plane(1.0, 0.0, 0.0, 0.0)
        model.add_cell(region=-plane, material=2, cell_id=20)
        model.add_cell(region=+plane, material=1, cell_id=10)

        mesh = model.mesh.sample(
            nx=1, ny=1, nz=1,
            bounds=(-1, 1, -1, 1, -1, 1),
            sampling_mode="subcell",
            subsamples_per_axis=2,
        )

        assert mesh["material_ids"].tolist() == [1]
        assert mesh["cell_ids"].tolist() == [10]
        assert mesh["mixed_flags"].tolist() == [1]
        assert mesh["dominant_fractions"].tolist() == pytest.approx([0.5])
        assert mesh["sample_counts"].tolist() == [8]
        assert mesh["tie_flags"].tolist() == [1]
        assert mesh["fraction_offsets"].tolist() == [0, 2]
        fractions = dict(zip(mesh["fraction_material_ids"].tolist(),
                             mesh["fraction_values"].tolist()))
        assert fractions == pytest.approx({1: 0.5, 2: 0.5})
        assert mesh["cell_fraction_offsets"].tolist() == [0, 2]
        cell_fractions = dict(zip(mesh["cell_fraction_cell_ids"].tolist(),
                                  mesh["cell_fraction_values"].tolist()))
        assert cell_fractions == pytest.approx({10: 0.5, 20: 0.5})
        assert set(mesh["cell_fraction_material_ids"].tolist()) == {1, 2}

    def test_sample_supports_selected_fields_and_custom_nodes(self, simple_model):
        mesh = simple_model.mesh.sample(
            x_nodes=(-10.0, -2.0, 10.0),
            y_nodes=(-10.0, 10.0),
            z_nodes=(-10.0, 0.0, 10.0),
            sampling_mode="stratified",
            workers=0,
            fields=("material_ids", "sample_counts"),
        )

        assert (mesh["nx"], mesh["ny"], mesh["nz"]) == (2, 1, 2)
        assert mesh["bounds_source"] == "custom_nodes"
        assert mesh["sampling_mode"] == "stratified"
        assert mesh["material_ids"].size == 4
        assert mesh["sample_counts"].size == 4
        assert "cell_ids" not in mesh
        assert "fraction_offsets" not in mesh

    def test_ray_mesh_uses_structured_face_grid(self):
        import aleathor as ath

        model = ath.Model("ray split voxel")
        plane = ath.Plane(1.0, 0.0, 0.0, 0.0)
        model.add_cell(region=-plane, material=2, cell_id=20)
        model.add_cell(region=+plane, material=1, cell_id=10)

        mesh = model.mesh.sample(
            nx=1, ny=1, nz=1,
            bounds=(-1, 1, -1, 1, -1, 1),
            sampling_mode="ray",
            ray_grid=(2, 2),
            ray_directions=("x", "y", "z"),
        )

        assert mesh["sampling_mode"] == "ray"
        assert mesh["sample_counts"].tolist() == [12]
        materials = dict(zip(mesh["fraction_material_ids"].tolist(),
                             mesh["fraction_values"].tolist()))
        assert materials == pytest.approx({1: 0.5, 2: 0.5})
        cells = dict(zip(mesh["cell_fraction_cell_ids"].tolist(),
                         mesh["cell_fraction_values"].tolist()))
        assert cells == pytest.approx({10: 0.5, 20: 0.5})

    def test_ray_mesh_supports_sobol_and_custom_face_points(self):
        import aleathor as ath

        model = ath.Model("ray origin modes")
        plane = ath.Plane(1.0, 0.0, 0.0, 0.0)
        model.add_cell(region=-plane, material=2, cell_id=20)
        model.add_cell(region=+plane, material=1, cell_id=10)

        sobol = model.mesh.sample(
            nx=1, ny=1, nz=1,
            bounds=(-1, 1, -1, 1, -1, 1),
            sampling_mode="ray", ray_sampling="sobol", ray_samples=7,
            ray_directions=("x", "y", "z"), sampling_seed=12345,
        )
        assert sobol["sample_counts"].tolist() == [21]
        assert sum(sobol["fraction_values"]) == pytest.approx(1.0)

        custom = model.mesh.sample(
            nx=1, ny=1, nz=1,
            bounds=(-1, 1, -1, 1, -1, 1),
            sampling_mode="ray", ray_sampling="custom",
            ray_points=((0.25, 0.25), (0.75, 0.75)),
            ray_directions=("z",),
        )
        assert custom["sample_counts"].tolist() == [2]
        materials = dict(zip(custom["fraction_material_ids"].tolist(),
                             custom["fraction_values"].tolist()))
        assert materials == pytest.approx({1: 0.5, 2: 0.5})

    def test_ray_mesh_validates_custom_face_points(self, simple_model):
        with pytest.raises(ValueError, match="ray_points are required"):
            simple_model.mesh.sample(sampling_mode="ray", ray_sampling="custom")
        with pytest.raises(ValueError, match="strictly inside"):
            simple_model.mesh.sample(
                sampling_mode="ray", ray_sampling="custom",
                ray_points=((0.0, 0.5),),
            )

    def test_adaptive_sample_exposes_octree_arrays(self):
        import aleathor as ath

        model = ath.Model("adaptive split")
        plane = ath.Plane(1.0, 0.0, 0.0, 0.0)
        model.add_cell(region=-plane, material=2)
        model.add_cell(region=+plane, material=1)

        grid = model.mesh.sample_adaptive(
            bounds=(-1, 1, -1, 1, -1, 1),
            max_grid_depth=1,
            max_cells=100,
        )

        assert grid["cell_count"] == 9
        assert grid["root_count"] == 1
        assert grid["leaf_count"] == 8
        assert grid["child_ids"].shape == (9, 8)
        assert grid["bounds"].shape == (9, 6)
        assert grid["parent_ids"][0] == 0
        assert np.count_nonzero(grid["is_leaf"]) == 8
        assert grid["child_ids"][0].tolist() == list(range(2, 10))
        assert grid["fraction_offsets"].size == grid["cell_count"] + 1
        assert grid["cell_fraction_offsets"].size == grid["cell_count"] + 1
        for i in range(grid["cell_count"]):
            begin, end = grid["fraction_offsets"][i:i + 2]
            assert sum(grid["fraction_values"][begin:end]) == pytest.approx(1.0)

    def test_structured_and_adaptive_export(self, simple_model, tmp_path):
        structured = tmp_path / "mesh.vtk"
        adaptive = tmp_path / "adaptive.msh"

        simple_model.mesh.export(
            structured, nx=2, ny=2, nz=2,
            bounds=(-10, 10, -10, 10, -10, 10),
            format="vtk",
            export_fields=("mixed_flags", "material_fractions"),
        )
        simple_model.mesh.export_adaptive(
            adaptive,
            bounds=(-10, 10, -10, 10, -10, 10),
            max_grid_depth=1,
            max_cells=100,
        )

        assert "mixed_flag" in structured.read_text()
        assert adaptive.read_text().startswith("$MeshFormat")

    def test_unknown_mesh_field_is_rejected(self, simple_model):
        with pytest.raises(ValueError, match="unknown mesh result field"):
            simple_model.mesh.sample(fields=("not_a_field",))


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

    def test_removed_overlap_finder_is_not_exposed(self, simple_model):
        """The deprecated sampled pair finder was removed with libalea's API."""
        assert not hasattr(simple_model.analysis, "find_overlaps")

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


class TestFillTransforms:
    """High-level handles for native universe-fill transforms."""

    @staticmethod
    def _filled_model():
        import aleathor as ath

        model = ath.Model()
        model.add_cell(
            -ath.Sphere(0, 0, 0, radius=1.5),
            cell_id=10,
            material=7,
            density=1.0,
            universe=1,
        )
        container = model.add_cell(
            -ath.RPP(-50, 50, -50, 50, -50, 50), cell_id=1)
        return model, container

    def test_automatic_transform_positions_fill(self):
        import aleathor as ath

        model, container = self._filled_model()
        transform = model.add_transform((10.0, 0.0, 0.0))

        assert isinstance(transform, ath.Transform)
        assert transform.id > 0
        container.fill_with(model.get_universe(1), transform=transform)
        assert container.fill_transform == transform
        assert model.cell_at(10.0, 0.0, 0.0).material == 7

    def test_explicit_transform_id_is_preserved(self):
        model, container = self._filled_model()
        transform = model.add_transform(
            (10.0, 0.0, 0.0), transform_id=41)

        assert transform.id == 41
        container.fill_with(1, transform=transform)
        assert model.cell_at(10.0, 0.0, 0.0).material == 7

    def test_transform_must_belong_to_cell_model(self):
        import aleathor as ath

        model, container = self._filled_model()
        other_transform = ath.Model().add_transform((1.0, 0.0, 0.0))

        with pytest.raises(ValueError, match="different model"):
            container.fill_with(1, transform=other_transform)

    @pytest.mark.parametrize("transform", [-1, True, "1"])
    def test_fill_rejects_invalid_transform_id(self, transform):
        _, container = self._filled_model()

        with pytest.raises((TypeError, ValueError)):
            container.fill_with(1, transform=transform)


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

    def test_openmc_lattice_outer_universe_metadata(self):
        import aleathor as ath

        model = ath.read_openmc_string(
            """<?xml version='1.0'?>
<geometry>
  <surface id='1' type='z-plane' coeffs='-5'/>
  <surface id='2' type='z-plane' coeffs='5'/>
  <cell id='100' fill='10' region='1 -2'/>
  <cell id='1' material='1' universe='1'/>
  <cell id='2' material='2' universe='2'/>
  <lattice id='10'>
    <pitch>1 1</pitch><dimension>1 1</dimension>
    <lower_left>-0.5 -0.5</lower_left>
    <outer>2</outer><universes>1</universes>
  </lattice>
</geometry>
"""
        )

        lattice = next(cell for cell in model.cells if cell.is_lattice)
        assert lattice.lattice_outer_universe == 2

    def test_estimate_volumes(self, simple_model):
        result = simple_model.analysis.estimate_volumes(n_rays=200, radius=20)

        assert set(result) >= {
            "volumes", "rel_errors", "paths", "rays_completed", "seed",
            "actual_workers", "converged", "cancelled", "rng_algorithm",
            "rng_address_version",
        }
        assert len(result["volumes"]) == len(result["paths"])
        assert len(result["volumes"]) == len(result["rel_errors"])
        assert all("cell_id" in path for path in result["paths"])
        assert result["rays_completed"] == 200
        assert result["seed"] == 42
        assert result["rng_algorithm"] == "philox4x32-10"
        assert result["rng_address_version"] == 1

    def test_estimate_volumes_options_are_reproducible_and_cancellable(
        self, simple_model
    ):
        receipts = []

        def progress(completed, maximum, maximum_error):
            receipts.append((completed, maximum, maximum_error))
            return completed >= 100

        kwargs = dict(
            n_rays=300,
            radius=20,
            seed=1234,
            workers=1,
            batch_size=50,
            progress=progress,
        )
        first = simple_model.analysis.estimate_volumes(**kwargs)
        receipts.clear()
        second = simple_model.analysis.estimate_volumes(**kwargs)

        assert first["cancelled"] is True
        assert first["rays_completed"] == 100
        assert first["volumes"] == second["volumes"]
        assert first["rel_errors"] == second["rel_errors"]
        assert receipts[-1][0:2] == (100, 300)

        legacy = simple_model.analysis.estimate_volumes(
            n_rays=100, seed=1234, rng="legacy-lcg32", workers=1, radius=20
        )
        assert legacy["rng_algorithm"] == "legacy-lcg32"
        assert legacy["volumes"] != first["volumes"]

        with pytest.raises(ValueError, match="unknown RNG"):
            simple_model.analysis.estimate_volumes(n_rays=10, rng="mt19937", radius=20)

    @pytest.mark.parametrize("kwargs", [
        {}, {"radius": 0}, {"radius": -1}, {"radius": float("nan")},
        {"radius": float("inf")}, {"radius": 20, "center": (0, float("nan"), 0)},
    ])
    def test_volume_estimation_requires_explicit_enclosure(self, simple_model, kwargs):
        with pytest.raises(ValueError, match="enclosing sphere"):
            simple_model.analysis.estimate_volumes(n_rays=10, **kwargs)

    @pytest.mark.parametrize("filled", [False, True])
    @pytest.mark.parametrize("workers", [1, 2])
    def test_core_shell_physical_volumes(self, filled, workers):
        import aleathor as ath

        model = ath.Model()
        center = (30, -10, 50)
        core = ath.Sphere(*center, radius=1)
        outer = ath.Sphere(*center, radius=10)
        if filled:
            parent = model.add_cell(-outer, material=0)
            inner = model.add_cell(-core, material=0, universe=1)
            shell = model.add_cell(+core, material=0, universe=1)
            parent.fill = 1
        else:
            inner = model.add_cell(-core, material=0)
            shell = model.add_cell(-outer & +core, material=0)

        result = model.analysis.estimate_volumes(
            n_rays=200_000, seed=42, workers=workers, center=center, radius=11)
        volumes = {p["cell_id"]: v for p, v in zip(result["paths"], result["volumes"])}
        assert volumes[inner.id] == pytest.approx(4 * math.pi / 3, rel=0.1)
        assert volumes[shell.id] == pytest.approx(4 * math.pi * 999 / 3, rel=0.02)

    def test_volume_estimation_has_one_public_entry_point(self, simple_model):
        assert not hasattr(simple_model.analysis, "estimate_cell_volumes")
        assert not hasattr(simple_model.analysis, "estimate_path_volumes")
        assert not hasattr(simple_model.analysis, "remove_cells_by_volume")
        assert hasattr(simple_model.analysis, "estimate_volumes")


class TestCellVolumeEstimation:
    def test_exact_box_uses_universe_local_cell_definition(self):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(
            ath.RPP(-1, 1, -2, 2, -3, 3).interior(),
            material=0,
            universe=7,
        )
        result = cell.estimate_volume()

        assert isinstance(result, ath.CellVolumeEstimate)
        assert result.cell_id == cell.id
        assert result.universe_id == 7
        assert result.method == "octree"
        assert result.volume == pytest.approx(48.0)
        assert result.lower_bound == pytest.approx(48.0)
        assert result.upper_bound == pytest.approx(48.0)
        assert result.bounds == pytest.approx((-1, 1, -2, 2, -3, 3))
        assert result.bounds_source == "stored"
        assert result.complete_cell_domain
        assert result.converged

    def test_custom_bounds_clip_an_unbounded_cell(self):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.XPlane(0), material=0)

        with pytest.raises(RuntimeError, match="unbounded"):
            cell.estimate_volume()

        result = cell.estimate_volume(bounds=(-2, 2, -1, 1, -1, 1))
        assert result.volume == pytest.approx(8.0)
        assert result.bounds_source == "explicit"
        assert not result.complete_cell_domain
        assert result.converged

    def test_curved_result_is_bounded_and_parallel_deterministic(self):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.Sphere(0, 0, 0, radius=2), material=0)
        serial = cell.estimate_volume(max_depth=6, workers=1)
        parallel = cell.estimate_volume(max_depth=6, workers=2)
        exact = 4.0 / 3.0 * math.pi * 8.0

        assert serial.volume == parallel.volume
        assert serial.lower_bound == parallel.lower_bound
        assert serial.upper_bound == parallel.upper_bound
        assert serial.lower_bound <= exact <= serial.upper_bound
        assert serial.stats['total_nodes'] > 1

    @pytest.mark.parametrize("kwargs, error", [
        ({"method": "rays"}, ValueError),
        ({"bounds": (0, 0, -1, 1, -1, 1)}, ValueError),
        ({"max_depth": True}, TypeError),
        ({"samples_per_axis": 0}, ValueError),
        ({"relative_tolerance": float("inf")}, ValueError),
    ])
    def test_option_validation(self, kwargs, error):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.Sphere(0, 0, 0, radius=1), material=0)
        with pytest.raises(error):
            cell.estimate_volume(**kwargs)


    @pytest.mark.parametrize("strategy", ["octree", "longest_axis", "adaptive"])
    def test_partial_work_budgets_preserve_partition_and_worker_determinism(self, strategy):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.Sphere(0, 0, 0, radius=1), material=0)
        exact = 4 * math.pi / 3
        previous = None
        for budget in (1, 200, 2000, 20000):
            serial = cell.estimate_volume(split_strategy=strategy, max_depth=14,
                relative_tolerance=0, max_evaluations=budget, workers=1)
            parallel = cell.estimate_volume(split_strategy=strategy, max_depth=14,
                relative_tolerance=0, max_evaluations=budget, workers=4)
            assert serial.lower_bound <= exact <= serial.upper_bound
            assert serial.lower_bound <= serial.volume <= serial.upper_bound
            assert serial.unresolved_volume == pytest.approx(serial.upper_bound - serial.lower_bound)
            assert serial.stats['interval_evaluations'] <= budget
            assert serial.stats['total_nodes'] <= serial.stats['interval_evaluations']
            assert serial.evaluation_limit_reached
            assert serial.resource_limit_reached
            assert (serial.volume, serial.lower_bound, serial.upper_bound) == (
                parallel.volume, parallel.lower_bound, parallel.upper_bound)
            assert serial.stats['axis_splits'] == parallel.stats['axis_splits']
            if previous:
                assert serial.lower_bound >= previous.lower_bound
                assert serial.upper_bound <= previous.upper_bound
            previous = serial

    @pytest.mark.parametrize("memory", [1024, 4096, 65536])
    def test_memory_exhaustion_retains_all_pending_volume(self, memory):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.Sphere(0, 0, 0, radius=1), material=0)
        result = cell.estimate_volume(max_memory_bytes=memory, relative_tolerance=0)
        assert result.lower_bound <= 4 * math.pi / 3 <= result.upper_bound
        assert result.memory_limit_reached
        assert result.resource_limit_reached
        assert not result.converged
        assert result.stats['peak_memory_bytes'] <= memory
        assert result.unresolved_volume == pytest.approx(result.upper_bound - result.lower_bound)

    def test_adaptive_cylinder_resolves_cross_section_without_axial_splits(self):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.ZCylinder(0, 0, 1) & +ath.ZPlane(0) & -ath.ZPlane(200), material=0)
        result = cell.estimate_volume(max_depth=14, max_evaluations=300000, workers=2)
        assert result.lower_bound <= 200 * math.pi <= result.upper_bound
        assert result.converged
        assert result.relative_uncertainty <= 1e-3
        assert result.stats['axis_splits'][2] == 0
        assert result.stats['max_axis_depth'][2] == 0
        assert not result.resource_limit_reached
        shallow = cell.estimate_volume(max_depth=4, relative_tolerance=0)
        assert shallow.stats['max_depth_reached'] > 0
        assert shallow.stats['axis_splits'][2] == 0
        assert not shallow.resource_limit_reached

    def test_min_size_allows_remaining_eligible_axes(self):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.ZCylinder(0, 0, 1) & +ath.ZPlane(0) & -ath.ZPlane(.001), material=0)
        adaptive = cell.estimate_volume(min_size=.01, max_depth=14, relative_tolerance=0)
        octree = cell.estimate_volume(split_strategy="octree", min_size=.01, relative_tolerance=0)
        assert adaptive.unresolved_volume < octree.unresolved_volume
        assert adaptive.stats['min_size_reached'] > 0
        assert adaptive.lower_bound <= .001 * math.pi <= adaptive.upper_bound
        assert octree.stats['total_nodes'] == 1

    @pytest.mark.parametrize("strategy", ["octree", "longest_axis", "adaptive"])
    def test_clipped_and_disconnected_cells_remain_enclosed(self, strategy):
        import aleathor as ath

        model = ath.Model()
        region = -ath.Sphere(-2, 0, 0, radius=1) | -ath.Sphere(2, 0, 0, radius=1)
        cell = model.add_cell(region, material=0)
        result = cell.estimate_volume(split_strategy=strategy, max_evaluations=30000,
                                     bounds=(-5, 5, -3, 3, -2, 2))
        assert result.lower_bound <= 8 * math.pi / 3 <= result.upper_bound
        clipped = cell.estimate_volume(split_strategy=strategy, max_evaluations=30000,
                                      bounds=(-2, 2, -1, 1, -1, 1))
        assert clipped.lower_bound <= 4 * math.pi / 3 <= clipped.upper_bound
        assert not clipped.complete_cell_domain

    @pytest.mark.parametrize("scale,offset", [(0.001, 0), (1, 1000), (1000, -10000)])
    def test_translated_scaled_sphere_enclosure(self, scale, offset):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.Sphere(offset, offset, offset, radius=scale), material=0)
        result = cell.estimate_volume(max_evaluations=30000)
        assert result.lower_bound <= 4 * math.pi / 3 * scale**3 <= result.upper_bound

    @pytest.mark.parametrize("region,exact", [
        ("rcc", math.pi * math.sqrt(29)),
        ("trc", math.pi * math.sqrt(29) * (1 + .5 + .25) / 3),
        ("rec", math.pi * 2 * .5 * 3),
        ("rhp", 2 * math.sqrt(3) * 3),
    ])
    def test_macrobodies_enclose_actual_solid_volume(self, region, exact):
        import aleathor as ath

        shapes = {
            "rcc": ath.RCC(0, 0, 0, 2, 3, 4, 1),
            "trc": ath.TRC(0, 0, 0, 2, 3, 4, 1, .5),
            "rec": ath.REC(0, 0, 0, 0, 0, 3, 2, 0, 0, 0, .5, 0),
            "rhp": ath.RHP(0, 0, 0, 0, 0, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0),
        }
        model = ath.Model()
        cell = model.add_cell(-shapes[region], material=0)
        result = cell.estimate_volume(max_evaluations=50000)
        assert result.lower_bound <= exact <= result.upper_bound

    @pytest.mark.parametrize("kwargs,error", [
        ({"split_strategy": "random"}, ValueError),
        ({"max_evaluations": 0}, ValueError),
        ({"max_evaluations": True}, TypeError),
        ({"max_evaluations": 2**64}, ValueError),
        ({"max_memory_bytes": 1000}, ValueError),
        ({"max_memory_bytes": 1.5}, TypeError),
        ({"max_depth": 2**31}, ValueError),
    ])
    def test_refinement_option_validation(self, kwargs, error):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.Sphere(0, 0, 0, radius=1), material=0)
        with pytest.raises(error):
            cell.estimate_volume(**kwargs)


class TestCellProofSimplification:
    def test_dry_run_is_read_only_and_apply_updates_the_cell_view(self):
        import aleathor as ath

        model = ath.Model()
        small = ath.Sphere(0, 0, 0, radius=2)
        big = ath.Sphere(0, 0, 0, radius=5)
        cell = model.add_cell(-small & -big, cell_id=71)
        expression_before = cell.expr()

        dry = cell.simplify(max_depth=5)
        assert isinstance(dry, ath.CellSimplificationResult)
        assert dry.changed and not dry.applied and dry.complete
        assert dry.cell_id == 71 and dry.universe_id == 0
        assert dry.bounds_source == "stored" and dry.bounds_verified
        assert dry.stats["nodes_before"] == 3
        assert dry.stats["nodes_after"] == 1
        assert cell.expr() == expression_before

        applied = cell.simplify(apply=True, max_depth=5)
        assert applied.changed and applied.applied
        assert cell.expr() != expression_before
        assert cell.contains(1, 0, 0)
        assert not cell.contains(3, 0, 0)
        assert cell.region is not None

    def test_non_equivalent_candidate_has_deterministic_witness(self):
        import aleathor as ath

        model = ath.Model()
        left = ath.Sphere(-1.5, 0, 0, radius=2)
        right = ath.Sphere(1.5, 0, 0, radius=2)
        cell = model.add_cell(-left & -right, cell_id=72)
        first = cell.simplify(workers=1)
        second = cell.simplify(workers=2)

        assert not first.changed and first.complete
        assert first.stats["candidates_disproven"] == 2
        assert first.witness is not None
        assert first.witness == second.witness
        assert first.stats["proof_nodes"] == second.stats["proof_nodes"]

    def test_union_branch_can_be_proven_covered_by_multiple_subtrees(self):
        import aleathor as ath

        model = ath.Model()
        small = ath.Sphere(0, 0, 0, radius=2)
        large = ath.Sphere(0, 0, 0, radius=5)
        left_overlap = -large & -ath.XPlane(1)
        right_overlap = -large & +ath.XPlane(-1)
        cell = model.add_cell((-small) | left_overlap | right_overlap, cell_id=75)

        result = cell.simplify(max_depth=8)
        assert result.changed and result.complete
        assert result.stats["candidates_proven"] == 1
        assert result.stats["nodes_after"] < result.stats["nodes_before"]

    def test_explicit_bounds_are_reported_as_unverified_assertion(self):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.XPlane(0) & -ath.XPlane(10), cell_id=73)
        result = cell.simplify(bounds=(-1, 1, -1, 1, -1, 1))

        assert result.changed and not result.applied
        assert result.bounds_source == "explicit"
        assert not result.bounds_verified
        assert result.bounds_assumption == "caller_asserted_complete_domain"

    def test_certified_empty_is_reported_but_not_deleted(self):
        import aleathor as ath

        model = ath.Model()
        left = ath.Sphere(-4, 0, 0, radius=1)
        right = ath.Sphere(4, 0, 0, radius=1)
        cell = model.add_cell(-left & -right, cell_id=76)
        expression = cell.expr()

        result = cell.simplify(apply=True)
        assert result.proven_empty
        assert not result.changed and not result.applied
        assert model.get_cell(76).expr() == expression

    @pytest.mark.parametrize("kwargs, error", [
        ({"method": "octree"}, ValueError),
        ({"apply": 1}, TypeError),
        ({"bounds": (0, 0, -1, 1, -1, 1)}, ValueError),
        ({"max_depth": True}, TypeError),
        ({"max_nodes": 0}, ValueError),
        ({"max_candidates": 0}, ValueError),
    ])
    def test_option_validation(self, kwargs, error):
        import aleathor as ath

        model = ath.Model()
        cell = model.add_cell(-ath.Sphere(0, 0, 0, radius=1), cell_id=74)
        with pytest.raises(error):
            cell.simplify(**kwargs)


class TestModelProofSimplification:
    @staticmethod
    def _model():
        import aleathor as ath

        model = ath.Model()
        small_a = ath.Sphere(0, 0, 0, radius=2)
        big_a = ath.Sphere(0, 0, 0, radius=5)
        small_b = ath.Sphere(20, 0, 0, radius=1)
        big_b = ath.Sphere(20, 0, 0, radius=4)
        model.add_cell(-small_a & -big_a, cell_id=81, universe=7)
        model.add_cell(-small_b & -big_b, cell_id=82, universe=9)
        return model

    def test_batch_dry_run_is_ordered_and_read_only(self):
        import aleathor as ath

        model = self._model()
        expressions = {cell.id: cell.expr() for cell in model.cells}
        revision = model.geometry_revision
        result = model.repair.simplify(
            "octree_proof", cells=[82, 81], workers=2, max_depth=5)

        assert isinstance(result, ath.ModelSimplificationResult)
        assert [receipt.cell_id for receipt in result.cells] == [82, 81]
        assert result.selected_cells == result.changed_cells == 2
        assert result.complete and not result.applied
        assert model.geometry_revision == revision
        assert {cell.id: cell.expr() for cell in model.cells} == expressions

    def test_universe_filter_and_per_cell_bounds(self):
        model = self._model()
        result = model.repair.simplify(
            "octree_proof",
            universe=7,
            bounds={81: (-3, 3, -3, 3, -3, 3)},
            max_depth=5,
        )

        assert result.selected_cells == 1
        assert result.cells[0].cell_id == 81
        assert result.cells[0].bounds_source == "explicit"
        assert result.cells[0].bounds_assumption == "caller_asserted_complete_domain"
        with pytest.raises(ValueError, match="unselected"):
            model.repair.simplify(
                "octree_proof", universe=7,
                bounds={82: (15, 25, -5, 5, -5, 5)})

    def test_apply_updates_all_regions_and_revision_once(self):
        model = self._model()
        expressions = {cell.id: cell.expr() for cell in model.cells}
        revision = model.geometry_revision
        result = model.repair.simplify(
            "octree_proof", apply=True, workers=2, max_depth=5)

        assert result.applied and result.applied_cells == 2
        assert model.geometry_revision == revision + 1
        assert model.get_cell(81).region is not None
        assert model.get_cell(82).region is not None
        assert model.get_cell(81).expr() != expressions[81]
        assert model.get_cell(82).expr() != expressions[82]
        assert all(cell.stats["nodes_after"] == 1 for cell in result.cells)

    def test_serial_and_parallel_receipts_are_semantically_stable(self):
        serial_model = self._model()
        parallel_model = self._model()
        serial = serial_model.repair.simplify(
            "octree_proof", workers=1, max_depth=5)
        parallel = parallel_model.repair.simplify(
            "octree_proof", workers=2, max_depth=5)

        assert [(cell.cell_id, cell.changed, cell.complete,
                 cell.stats["proof_nodes"]) for cell in serial.cells] == [
            (cell.cell_id, cell.changed, cell.complete,
             cell.stats["proof_nodes"]) for cell in parallel.cells]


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
        from pathlib import Path
        import aleathor as ath

        model = ath.read_mcnp(Path(__file__).parent / "data" / "reactor_core.inp")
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

    def test_parallel_void_generation_matches_serial_and_reports_workers(self):
        """Parallel classification preserves stable box ordering exactly."""
        import gc
        import aleathor as ath

        model = ath.Model("Parallel Void API Test")
        sphere = ath.Sphere(0, 0, 0, radius=1.0)
        model.add_cell(region=-sphere, material=1, density=1.0)
        kwargs = dict(
            bounds=(-3, 3, -3, 3, -3, 3),
            max_depth=4,
            min_size=0.5,
        )

        serial = model.void.generate(
            **kwargs, workers=1, max_parallel_scratch_bytes=64 * 1024)
        expected = serial.get_boxes()
        assert serial.execution_stats["actual_workers"] == 1
        del serial
        gc.collect()

        parallel = model.void.generate(
            **kwargs, workers=4, max_parallel_scratch_bytes=64 * 1024)
        assert parallel.get_boxes() == expected
        assert parallel.execution_stats["requested_workers"] == 4
        assert 1 <= parallel.execution_stats["actual_workers"] <= 4
        assert parallel.execution_stats["frontier_task_count"] > 1
        del parallel
        gc.collect()

        budget_serial = model.void.generate(
            **kwargs, workers=4, max_parallel_scratch_bytes=0)
        assert budget_serial.get_boxes() == expected
        assert budget_serial.execution_stats["actual_workers"] == 1
        assert budget_serial.execution_stats["parallel_batch_count"] == 0

    def test_parallel_void_commit_is_export_deterministic(self):
        """Worker scheduling does not change generated IDs or MCNP output."""
        import aleathor as ath

        def generate_and_export(workers):
            model = ath.Model("Deterministic Void Export")
            sphere = ath.Sphere(0, 0, 0, radius=1.0, surface_id=10)
            model.add_cell(
                region=-sphere, cell_id=1, material=1, density=1.0,
                name="solid",
            )
            voids = model.void.generate(
                bounds=(-3, 3, -3, 3, -3, 3),
                max_depth=3,
                min_size=0.5,
                workers=workers,
            )
            model.void.add(voids)
            return model.to_mcnp_string()

        assert generate_and_export(4) == generate_and_export(1)

    @pytest.mark.parametrize("workers", [True, 1.5, "4"])
    def test_generate_void_rejects_non_integer_workers(self, workers):
        import aleathor as ath

        model = ath.Model("Void Worker Validation")
        model.add_cell(region=-ath.Sphere(0, 0, 0, radius=1), material=1)
        with pytest.raises(TypeError, match="workers"):
            model.void.generate(bounds=(-2, 2, -2, 2, -2, 2), workers=workers)

    @pytest.mark.parametrize("budget", [True, 1.5, "1024"])
    def test_generate_void_rejects_non_integer_parallel_budget(self, budget):
        import aleathor as ath

        model = ath.Model("Void Budget Validation")
        model.add_cell(region=-ath.Sphere(0, 0, 0, radius=1), material=1)
        with pytest.raises(TypeError, match="max_parallel_scratch_bytes"):
            model.void.generate(
                bounds=(-2, 2, -2, 2, -2, 2),
                max_parallel_scratch_bytes=budget,
            )

    @pytest.mark.parametrize(
        ("name", "value"),
        [("workers", -1), ("max_parallel_scratch_bytes", -1)],
    )
    def test_generate_void_rejects_negative_parallel_limits(self, name, value):
        import aleathor as ath

        model = ath.Model("Void Limit Validation")
        model.add_cell(region=-ath.Sphere(0, 0, 0, radius=1), material=1)
        with pytest.raises(ValueError, match=name):
            model.void.generate(
                bounds=(-2, 2, -2, 2, -2, 2), **{name: value})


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

    def test_update_cell_rejects_invalid_request_without_partial_change(
            self, simple_model):
        before = simple_model[1]
        original = (before.material, before.density, before.density_unit)

        with pytest.raises(ValueError, match="density_unit"):
            simple_model.update_cell(1, material=99, density_unit="invalid")

        after = simple_model[1]
        assert (after.material, after.density, after.density_unit) == original
        assert simple_model._sys.find_material_by_id(99) is None

    @pytest.mark.parametrize("density", [float("nan"), float("inf"), -1.0])
    def test_update_cell_rejects_invalid_density(self, simple_model, density):
        original = simple_model[1].density

        with pytest.raises(ValueError, match="density"):
            simple_model.update_cell(1, density=density)

        assert simple_model[1].density == original

    def test_update_cell_can_assign_material_mixture(self, simple_model):
        mixture_id = simple_model.add_mixture([1, 2], [0.25, 0.75])

        cell = simple_model.update_cell(1, material=mixture_id)

        assert cell.material == mixture_id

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

    def test_load_initializes_the_shared_color_mapper(self):
        """Loading seeds categorical colors before any viewport is rendered."""
        from pathlib import Path
        import aleathor as ath

        path = Path(__file__).parent / "data" / "sphere_simple.inp"
        model = ath.load(path, populate_regions=False)

        assert isinstance(model._color_mapper, ath.ColorMapper)
        assert set(model._color_mapper._registry) == {
            "cell", "material", "universe", "fill"}

    def test_native_alea_file_load_can_skip_region_population(self, simple_model,
                                                               tmp_path):
        import aleathor as ath

        path = tmp_path / "native.alea.xml"
        simple_model.export_alea(path)

        model = ath.read_alea(path, populate_regions=False)

        assert model._source_format == "alea"
        assert model._regions == {}
        assert model._sys.cell_count == simple_model._sys.cell_count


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

    def test_extracted_universe_is_queryable_in_its_local_frame(self):
        import aleathor as ath

        model = ath.Model()
        model.add_cell(region=-ath.Sphere(3, 0, 0, radius=1),
                       material=7, universe=4)

        local_model = model.extract_universe(4)
        cell = local_model.cell_at(3, 0, 0)

        assert cell is not None
        assert cell.id == 1
        assert cell.material == 7
        assert cell.universe == 0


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
        result = m.cells.where(lambda c: c.is_material_void)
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
