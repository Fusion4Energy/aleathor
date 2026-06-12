// SPDX-FileCopyrightText: 2026 Giovanni MARIANO
//
// SPDX-License-Identifier: MPL-2.0

/* This file is part of aleathor_binding.c — do NOT compile separately.
 * It is #included from aleathor_binding.c to keep a single translation unit.
 *
 * Contents: Raycast, cell-aware raycast, find overlaps,
 *           volume estimation, bounding sphere.
 */

/* ============================================================================
 * AleaTHORSystem Methods - Raycast
 * ============================================================================ */

static PyObject* AleaTHORSystem_raycast(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double ox, oy, oz, dx, dy, dz;
    double t_max = 0.0;
    static char* kwlist[] = {"ox", "oy", "oz", "dx", "dy", "dz", "t_max", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "dddddd|d", kwlist,
                                     &ox, &oy, &oz, &dx, &dy, &dz, &t_max)) {
        return NULL;
    }
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (ensure_query_acceleration(self) < 0) return NULL;

    alea_raycast_result_t* result = alea_raycast_result_create();
    if (!result) {
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate raycast result");
        return NULL;
    }

    int raycast_result;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    raycast_result = alea_raycast(self->sys, ox, oy, oz, dx, dy, dz, t_max, result);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) {
        alea_raycast_result_free(result);
        return NULL;
    }

    if (raycast_result < 0) {
        alea_raycast_result_free(result);
        PyErr_SetString(PyExc_RuntimeError, "Raycast failed");
        return NULL;
    }

    size_t count = alea_raycast_segment_count(result);
    PyObject* segments = PyList_New(count);
    for (size_t i = 0; i < count; i++) {
        double t_enter, t_exit, density;
        int cell_id, material_id, enter_surface_id, exit_surface_id;
        alea_raycast_segment_get(
            result, i, &t_enter, &t_exit, &cell_id, &material_id, &density,
            &enter_surface_id, &exit_surface_id);
        PyObject* item = Py_BuildValue("{s:d,s:d,s:i,s:i,s:d,s:i,s:i}",
            "t_enter", t_enter, "t_exit", t_exit,
            "cell_id", cell_id, "material_id", material_id,
            "density", density,
            "enter_surface_id", enter_surface_id,
            "exit_surface_id", exit_surface_id);
        PyList_SET_ITEM(segments, i, item);
    }
    alea_raycast_result_free(result);
    return segments;
}

static PyObject* AleaTHORSystem_ray_first_cell(AleaTHORSystemObject* self, PyObject* args) {
    double ox, oy, oz, dx, dy, dz, t_max = 0.0;
    if (!PyArg_ParseTuple(args, "dddddd|d", &ox, &oy, &oz, &dx, &dy, &dz, &t_max)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (ensure_query_acceleration(self) < 0) return NULL;

    double t;
    int cell_id = alea_ray_first_cell(self->sys, ox, oy, oz, dx, dy, dz, t_max, &t);
    if (cell_id < 0) Py_RETURN_NONE;
    return Py_BuildValue("(id)", cell_id, t);
}

static PyObject* AleaTHORSystem_find_overlaps(AleaTHORSystemObject* self, PyObject* args) {
    size_t max_pairs = 100;

    if (!PyArg_ParseTuple(args, "|n", &max_pairs)) {
        return NULL;
    }

    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }

    int* pairs = malloc(max_pairs * 2 * sizeof(int));
    if (!pairs) {
        PyErr_NoMemory();
        return NULL;
    }

    int n;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    n = alea_find_overlaps(self->sys, pairs, max_pairs);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) {
        free(pairs);
        return NULL;
    }

    PyObject* list = PyList_New(n);
    if (!list) {
        free(pairs);
        return NULL;
    }

    for (int i = 0; i < n; i++) {
        PyObject* pair = Py_BuildValue("(ii)", pairs[i*2], pairs[i*2+1]);
        if (!pair) {
            free(pairs);
            Py_DECREF(list);
            return NULL;
        }
        PyList_SET_ITEM(list, i, pair);
    }

    free(pairs);
    return list;
}

/* ============================================================================
 * AleaTHORSystem Methods - Volume Estimation
 * ============================================================================ */

static PyObject* AleaTHORSystem_compute_bounding_sphere(AleaTHORSystemObject* self, PyObject* args) {
    double tol = 1.0;
    if (!PyArg_ParseTuple(args, "|d", &tol)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }

    double cx, cy, cz, radius;
    int result;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    result = alea_compute_bounding_sphere(self->sys, tol, &cx, &cy, &cz, &radius);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) return NULL;

    if (result < 0) {
        PyErr_SetString(PyExc_RuntimeError, "No bounded cells found");
        return NULL;
    }
    return Py_BuildValue("(dddd)", cx, cy, cz, radius);
}

static PyObject* AleaTHORSystem_estimate_cell_volumes(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double ox, oy, oz, radius;
    int n_rays;
    static char* kwlist[] = {"ox", "oy", "oz", "radius", "n_rays", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "ddddi", kwlist,
                                     &ox, &oy, &oz, &radius, &n_rays)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }

    /* Per-cell-definition volume is only meaningful when every cell appears
     * once (a geometry without fills/lattices, or one that has been flattened).
     * When a cell definition is placed at many locations the per-definition
     * total has no single physical meaning; use estimate_path_volumes for
     * per-placement volumes instead. */
    size_t count = alea_cell_count(self->sys);
    double* volumes = calloc(count, sizeof(double));
    double* rel_errors = calloc(count, sizeof(double));
    if (!volumes || !rel_errors) {
        free(volumes); free(rel_errors);
        return PyErr_NoMemory();
    }

    int result;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    result = alea_estimate_cell_volumes(self->sys, ox, oy, oz, radius, n_rays,
                                            volumes, rel_errors);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) {
        free(volumes); free(rel_errors);
        return NULL;
    }

    if (result < 0) {
        free(volumes); free(rel_errors);
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    PyObject* vol_list = PyList_New(count);
    PyObject* err_list = PyList_New(count);
    for (size_t i = 0; i < count; i++) {
        PyList_SET_ITEM(vol_list, i, PyFloat_FromDouble(volumes[i]));
        PyList_SET_ITEM(err_list, i, PyFloat_FromDouble(rel_errors[i]));
    }
    free(volumes);
    free(rel_errors);

    return Py_BuildValue("{s:N, s:N}", "volumes", vol_list, "rel_errors", err_list);
}

/* Convert a concrete hierarchical volume path to a Python dict describing its
 * identity and placement. */
static PyObject* volume_path_to_dict(const alea_volume_path_t* p) {
    PyObject* ancestor_cells = PyList_New(p->ancestor_count);
    PyObject* ancestor_universes = PyList_New(p->ancestor_count);
    if (!ancestor_cells || !ancestor_universes) {
        Py_XDECREF(ancestor_cells); Py_XDECREF(ancestor_universes);
        return NULL;
    }
    for (int i = 0; i < p->ancestor_count; i++) {
        PyList_SET_ITEM(ancestor_cells, i, PyLong_FromLong(p->ancestor_cell_indices[i]));
        PyList_SET_ITEM(ancestor_universes, i, PyLong_FromLong(p->ancestor_universe_ids[i]));
    }

    PyObject* lattice_steps = PyList_New(p->lattice_step_count);
    if (!lattice_steps) {
        Py_DECREF(ancestor_cells); Py_DECREF(ancestor_universes);
        return NULL;
    }
    for (int i = 0; i < p->lattice_step_count; i++) {
        const alea_volume_lattice_step_t* s = &p->lattice_steps[i];
        PyObject* step = Py_BuildValue("{s:i,s:i,s:(iii),s:i}",
            "lattice_cell_index", s->lattice_cell_index,
            "fill_universe", s->fill_universe,
            "ijk", s->i, s->j, s->k,
            "linear_index", s->linear_index);
        if (!step) {
            Py_DECREF(ancestor_cells); Py_DECREF(ancestor_universes); Py_DECREF(lattice_steps);
            return NULL;
        }
        PyList_SET_ITEM(lattice_steps, i, step);
    }

    return Py_BuildValue(
        "{s:K,s:i,s:i,s:i,s:i,s:i,s:O,s:N,s:N,s:N}",
        "path_id", (unsigned long long)p->path_id,
        "cell_index", p->terminal_cell_index,
        "cell_id", p->terminal_cell_id,
        "material_id", p->material_id,
        "universe_id", p->universe_id,
        "depth", p->depth,
        "truncated", p->truncated ? Py_True : Py_False,
        "ancestor_cell_indices", ancestor_cells,
        "ancestor_universe_ids", ancestor_universes,
        "lattice_steps", lattice_steps);
}

static PyObject* AleaTHORSystem_estimate_path_volumes(AleaTHORSystemObject* self, PyObject* args) {
    int n_rays;
    if (!PyArg_ParseTuple(args, "i", &n_rays)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (ensure_query_acceleration(self) < 0) return NULL;

    size_t count = alea_volume_path_count(self->sys);
    if (count == 0) {
        PyErr_SetString(PyExc_RuntimeError, "No hierarchical volume paths available");
        return NULL;
    }

    double* volumes = calloc(count, sizeof(double));
    double* rel_errors = calloc(count, sizeof(double));
    alea_volume_path_t* paths = calloc(count, sizeof(alea_volume_path_t));
    if (!volumes || !rel_errors || !paths) {
        free(volumes); free(rel_errors); free(paths);
        return PyErr_NoMemory();
    }

    int result;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    result = alea_estimate_path_volumes(self->sys, n_rays, volumes, rel_errors);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) {
        free(volumes); free(rel_errors); free(paths);
        return NULL;
    }

    if (result < 0) {
        free(volumes); free(rel_errors); free(paths);
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    /* Enumerate the matching path identities so callers can map each volume to a
     * concrete placement. The count is stable until geometry/config mutation. */
    size_t got = alea_volume_paths_get(self->sys, paths, count);
    if (got > count) got = count;

    PyObject* vol_list = PyList_New(count);
    PyObject* err_list = PyList_New(count);
    PyObject* path_list = PyList_New(count);
    if (!vol_list || !err_list || !path_list) {
        Py_XDECREF(vol_list); Py_XDECREF(err_list); Py_XDECREF(path_list);
        free(volumes); free(rel_errors); free(paths);
        return NULL;
    }
    for (size_t i = 0; i < count; i++) {
        PyList_SET_ITEM(vol_list, i, PyFloat_FromDouble(volumes[i]));
        PyList_SET_ITEM(err_list, i, PyFloat_FromDouble(rel_errors[i]));
        PyObject* pd = (i < got) ? volume_path_to_dict(&paths[i]) : (Py_INCREF(Py_None), Py_None);
        if (!pd) {
            Py_DECREF(vol_list); Py_DECREF(err_list); Py_DECREF(path_list);
            free(volumes); free(rel_errors); free(paths);
            return NULL;
        }
        PyList_SET_ITEM(path_list, i, pd);
    }
    free(volumes);
    free(rel_errors);
    free(paths);

    return Py_BuildValue("{s:N, s:N, s:N}",
                         "volumes", vol_list, "rel_errors", err_list, "paths", path_list);
}

static PyObject* AleaTHORSystem_volume_path_at_point(AleaTHORSystemObject* self, PyObject* args) {
    double x, y, z;
    if (!PyArg_ParseTuple(args, "ddd", &x, &y, &z)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (ensure_query_acceleration(self) < 0) return NULL;

    alea_volume_path_t path;
    int rc = alea_volume_path_at_point(self->sys, x, y, z, &path);
    if (rc < 0) Py_RETURN_NONE;
    return volume_path_to_dict(&path);
}

static PyObject* AleaTHORSystem_remove_cells_by_volume(AleaTHORSystemObject* self, PyObject* args) {
    PyObject* vol_list;
    double threshold;
    if (!PyArg_ParseTuple(args, "O!d", &PyList_Type, &vol_list, &threshold)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }

    Py_ssize_t count = PyList_Size(vol_list);
    double* volumes = malloc(count * sizeof(double));
    if (!volumes) return PyErr_NoMemory();

    for (Py_ssize_t i = 0; i < count; i++) {
        volumes[i] = PyFloat_AsDouble(PyList_GetItem(vol_list, i));
    }
    if (PyErr_Occurred()) { free(volumes); return NULL; }

    int result = alea_remove_cells_by_volume(self->sys, volumes, threshold);
    free(volumes);

    if (result < 0) {
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }
    return PyLong_FromLong(result);
}

/* ============================================================================
 * AleaTHORSystem Methods - Cell-Aware Raycast
 * ============================================================================ */

static PyObject* AleaTHORSystem_raycast_cell_aware(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double ox, oy, oz, dx, dy, dz;
    double t_max = 0.0;
    static char* kwlist[] = {"ox", "oy", "oz", "dx", "dy", "dz", "t_max", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "dddddd|d", kwlist,
                                     &ox, &oy, &oz, &dx, &dy, &dz, &t_max)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (ensure_query_acceleration(self) < 0) return NULL;

    alea_raycast_result_t* result = alea_raycast_result_create();
    if (!result) { PyErr_SetString(PyExc_MemoryError, "Failed to allocate raycast result"); return NULL; }

    int rc;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    rc = alea_raycast_cell_aware(self->sys, ox, oy, oz, dx, dy, dz, t_max, result);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) { alea_raycast_result_free(result); return NULL; }

    if (rc < 0) {
        alea_raycast_result_free(result);
        PyErr_SetString(PyExc_RuntimeError, "Cell-aware raycast failed");
        return NULL;
    }

    size_t count = alea_raycast_segment_count(result);
    PyObject* segments = PyList_New(count);
    for (size_t i = 0; i < count; i++) {
        double t_enter, t_exit, density;
        int cell_id, material_id, enter_surface_id, exit_surface_id;
        alea_raycast_segment_get(
            result, i, &t_enter, &t_exit, &cell_id, &material_id, &density,
            &enter_surface_id, &exit_surface_id);
        PyObject* item = Py_BuildValue("{s:d,s:d,s:i,s:i,s:d,s:i,s:i}",
            "t_enter", t_enter, "t_exit", t_exit,
            "cell_id", cell_id, "material_id", material_id,
            "density", density,
            "enter_surface_id", enter_surface_id,
            "exit_surface_id", exit_surface_id);
        PyList_SET_ITEM(segments, i, item);
    }
    alea_raycast_result_free(result);
    return segments;
}

/* Fast hierarchical segment tracer. Walks the hierarchical spatial index and
 * tests only the surfaces of cells actually along the ray, instead of the
 * global surface BVH used by alea_raycast(). This is dramatically faster on
 * large models (hundreds of thousands of surfaces). It produces segments
 * (with boundary surface IDs where available) but not a full global hit list,
 * which the Python layer does not expose anyway. */
static PyObject* AleaTHORSystem_raycast_hier_fast(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double ox, oy, oz, dx, dy, dz;
    double t_max = 0.0;
    static char* kwlist[] = {"ox", "oy", "oz", "dx", "dy", "dz", "t_max", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "dddddd|d", kwlist,
                                     &ox, &oy, &oz, &dx, &dy, &dz, &t_max)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (ensure_query_acceleration(self) < 0) return NULL;

    alea_raycast_result_t* result = alea_raycast_result_create();
    if (!result) { PyErr_SetString(PyExc_MemoryError, "Failed to allocate raycast result"); return NULL; }

    int rc;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    rc = alea_raycast_hier_fast_segments(self->sys, ox, oy, oz, dx, dy, dz, t_max, result);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) { alea_raycast_result_free(result); return NULL; }

    if (rc < 0) {
        alea_raycast_result_free(result);
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    size_t count = alea_raycast_segment_count(result);
    PyObject* segments = PyList_New(count);
    for (size_t i = 0; i < count; i++) {
        double t_enter, t_exit, density;
        int cell_id, material_id, enter_surface_id, exit_surface_id;
        alea_raycast_segment_get(
            result, i, &t_enter, &t_exit, &cell_id, &material_id, &density,
            &enter_surface_id, &exit_surface_id);
        PyObject* item = Py_BuildValue("{s:d,s:d,s:i,s:i,s:d,s:i,s:i}",
            "t_enter", t_enter, "t_exit", t_exit,
            "cell_id", cell_id, "material_id", material_id,
            "density", density,
            "enter_surface_id", enter_surface_id,
            "exit_surface_id", exit_surface_id);
        PyList_SET_ITEM(segments, i, item);
    }
    alea_raycast_result_free(result);
    return segments;
}
