// SPDX-FileCopyrightText: 2026 F4E
//
// SPDX-License-Identifier: EUPL-1.2

/* This file is part of aleathor_binding.c — do NOT compile separately.
 * It is #included from aleathor_binding.c to keep a single translation unit.
 *
 * Contents: Slice curves (Z/Y/X/arbitrary), grid cell queries,
 *           label positions, grid overlap check, surface label positions.
 */

/* Inline curve geometry into an error-segment dict so Python can render
 * analytical error lines without re-fetching the curve list. */
static void inline_curve_into_dict(PyObject* dict, const alea_curve_t* c) {
    PyDict_SetItemString(dict, "curve_type",
                         PyUnicode_FromString(curve_type_to_string(c->type)));
    switch (c->type) {
        case ALEA_CURVE_LINE:
        case ALEA_CURVE_LINE_SEGMENT:
            PyDict_SetItemString(dict, "point",
                Py_BuildValue("(dd)", c->data.line.point[0], c->data.line.point[1]));
            PyDict_SetItemString(dict, "direction",
                Py_BuildValue("(dd)", c->data.line.direction[0], c->data.line.direction[1]));
            break;
        case ALEA_CURVE_CIRCLE:
        case ALEA_CURVE_ARC:
            PyDict_SetItemString(dict, "center",
                Py_BuildValue("(dd)", c->data.circle.center[0], c->data.circle.center[1]));
            PyDict_SetItemString(dict, "radius",
                PyFloat_FromDouble(c->data.circle.radius));
            break;
        case ALEA_CURVE_ELLIPSE:
        case ALEA_CURVE_ELLIPSE_ARC:
            PyDict_SetItemString(dict, "center",
                Py_BuildValue("(dd)", c->data.ellipse.center[0], c->data.ellipse.center[1]));
            PyDict_SetItemString(dict, "semi_a", PyFloat_FromDouble(c->data.ellipse.semi_a));
            PyDict_SetItemString(dict, "semi_b", PyFloat_FromDouble(c->data.ellipse.semi_b));
            PyDict_SetItemString(dict, "angle", PyFloat_FromDouble(c->data.ellipse.angle));
            break;
        case ALEA_CURVE_PARALLEL_LINES:
            PyDict_SetItemString(dict, "point1",
                Py_BuildValue("(dd)", c->data.parallel_lines.point1[0],
                              c->data.parallel_lines.point1[1]));
            PyDict_SetItemString(dict, "point2",
                Py_BuildValue("(dd)", c->data.parallel_lines.point2[0],
                              c->data.parallel_lines.point2[1]));
            PyDict_SetItemString(dict, "direction",
                Py_BuildValue("(dd)", c->data.parallel_lines.direction[0],
                              c->data.parallel_lines.direction[1]));
            break;
        case ALEA_CURVE_POLYGON: {
            PyObject* verts = PyList_New(c->data.polygon.count);
            for (int j = 0; j < c->data.polygon.count; j++) {
                PyList_SET_ITEM(verts, j, Py_BuildValue("(dd)",
                    c->data.polygon.vertices[j][0],
                    c->data.polygon.vertices[j][1]));
            }
            PyDict_SetItemString(dict, "vertices", verts);
            PyDict_SetItemString(dict, "closed",
                PyBool_FromLong(c->data.polygon.closed));
            break;
        }
        default:
            break;
    }
}

static PyObject* build_error_components(const int* cell_ids,
                                        const int* secondary_cell_ids,
                                        const uint8_t* coverage,
                                        int nu, int nv) {
    alea_plot_error_component_result_t* comps =
        alea_classify_plot_error_components(cell_ids, secondary_cell_ids,
                                            coverage, nu, nv);
    if (!comps) return NULL;

    PyObject* list = PyList_New(comps->component_count);
    if (!list) {
        alea_plot_error_components_free(comps);
        return NULL;
    }

    for (size_t i = 0; i < comps->component_count; i++) {
        const alea_plot_error_component_t* c = &comps->components[i];
        PyObject* d = PyDict_New();
        const char* kind = "undefined";
        if (c->kind == ALEA_PLOT_ERR_PARTIAL_OVERLAP) kind = "partial_overlap";
        else if (c->kind == ALEA_PLOT_ERR_TOTAL_OVERLAP) kind = "total_overlap";
        PyDict_SetItemString(d, "kind", PyUnicode_FromString(kind));
        PyDict_SetItemString(d, "primary_cell_id", PyLong_FromLong(c->primary_cell_id));
        PyDict_SetItemString(d, "secondary_cell_id", PyLong_FromLong(c->secondary_cell_id));
        PyDict_SetItemString(d, "pixel_count", PyLong_FromLong(c->pixel_count));
        PyDict_SetItemString(d, "bounds",
            Py_BuildValue("(iiii)", c->min_i, c->min_j, c->max_i, c->max_j));
        PyList_SET_ITEM(list, i, d);
    }

    alea_plot_error_components_free(comps);
    return list;
}

static int parse_grid_error_mode(const char* error_mode,
                                 int* detect_errors,
                                 int* full_errors) {
    if (!error_mode || strcmp(error_mode, "none") == 0) {
        *detect_errors = 0;
        *full_errors = 0;
        return 0;
    }
    if (strcmp(error_mode, "fast") == 0) {
        *detect_errors = 1;
        *full_errors = 0;
        return 0;
    }
    if (strcmp(error_mode, "full") == 0) {
        *detect_errors = 1;
        *full_errors = 1;
        return 0;
    }
    PyErr_SetString(PyExc_ValueError,
                    "error_mode must be 'none', 'fast', or 'full'");
    return -1;
}

/* Transfer a malloc-owned result buffer into a one-dimensional NumPy array.
 * The array's base capsule frees the C allocation when the last Python view
 * dies, so no intermediate bytes object or full-grid copy is needed. */
static void free_grid_array_data(PyObject* capsule) {
    free(PyCapsule_GetPointer(capsule, "aleathor.grid_array"));
}

static PyObject* grid_array_from_owned_data(void* values, Py_ssize_t count,
                                            int typenum) {
    if (count < 0) {
        free(values);
        PyErr_SetString(PyExc_OverflowError, "grid is too large");
        return NULL;
    }
    npy_intp dims[1] = {count};
    PyObject* array = PyArray_SimpleNewFromData(1, dims, typenum, values);
    if (!array) {
        free(values);
        return NULL;
    }
    PyObject* capsule = PyCapsule_New(values, "aleathor.grid_array",
                                      free_grid_array_data);
    if (!capsule) {
        Py_DECREF(array);
        free(values);
        return NULL;
    }
    if (PyArray_SetBaseObject((PyArrayObject*)array, capsule) < 0) {
        Py_DECREF(capsule);
        Py_DECREF(array);
        free(values);
        return NULL;
    }
    return array;
}

static int copy_int_values(PyObject* source, int* target, Py_ssize_t count,
                           const char* name) {
    if (PyList_Check(source)) {
        if (PyList_Size(source) != count) goto bad_size;
        for (Py_ssize_t i = 0; i < count; i++) {
            target[i] = (int)PyLong_AsLong(PyList_GET_ITEM(source, i));
            if (PyErr_Occurred()) return -1;
        }
        return 0;
    }
    Py_buffer view;
    if (PyObject_GetBuffer(source, &view, PyBUF_CONTIG_RO) != 0) {
        PyErr_Clear();
        PyErr_Format(PyExc_TypeError, "%s must be a list or contiguous int buffer", name);
        return -1;
    }
    if (view.len != count * (Py_ssize_t)sizeof(*target)) {
        PyBuffer_Release(&view);
        goto bad_size;
    }
    memcpy(target, view.buf, (size_t)view.len);
    PyBuffer_Release(&view);
    return 0;

bad_size:
    PyErr_Format(PyExc_ValueError, "%s size must equal grid dimensions", name);
    return -1;
}

static int copy_u8_values(PyObject* source, uint8_t* target, Py_ssize_t count,
                          const char* name) {
    if (PyList_Check(source)) {
        if (PyList_Size(source) != count) goto bad_size;
        for (Py_ssize_t i = 0; i < count; i++) {
            target[i] = (uint8_t)PyLong_AsLong(PyList_GET_ITEM(source, i));
            if (PyErr_Occurred()) return -1;
        }
        return 0;
    }
    Py_buffer view;
    if (PyObject_GetBuffer(source, &view, PyBUF_CONTIG_RO) != 0) {
        PyErr_Clear();
        PyErr_Format(PyExc_TypeError, "%s must be a list or contiguous uint8 buffer", name);
        return -1;
    }
    if (view.len != count * (Py_ssize_t)sizeof(*target)) {
        PyBuffer_Release(&view);
        goto bad_size;
    }
    memcpy(target, view.buf, (size_t)view.len);
    PyBuffer_Release(&view);
    return 0;

bad_size:
    PyErr_Format(PyExc_ValueError, "%s size must equal grid dimensions", name);
    return -1;
}

/* After find_cells_grid_coverage has produced cell_ids + coverage + errors,
 * build coverage-driven analytical error segments for plotting.
 *
 * Cost is dominated by alea_get_slice_curves; gate this behind an opt-in
 * flag from the caller. Silently no-ops on curve-computation failure.
 */
static PyObject* compute_error_lines(alea_system_t* sys,
                                     const alea_slice_view_t* view,
                                     int nu, int nv,
                                     int universe_depth,
                                     const int* cell_ids,
                                     int* secondary_cell_ids,
                                     uint8_t* coverage,
                                     uint8_t* errors) {
    alea_slice_curves_t* curves = alea_get_slice_curves(sys, view);
    if (!curves) return NULL;

    if (coverage) {
        alea_check_grid_overlaps_curves(sys, view, curves, nu, nv,
                                        universe_depth, cell_ids, errors);
        for (int i = 0; i < nu * nv; i++) {
            if (errors[i] == ALEA_GRID_OVERLAP) {
                coverage[i] = ALEA_COVERAGE_MULTI;
            } else if (errors[i] == ALEA_GRID_UNDEFINED || cell_ids[i] < 0) {
                coverage[i] = ALEA_COVERAGE_NONE;
            }
        }
    }

    /* These grid-coverage slice-error checkers are deprecated in libalea in
     * favour of alea_validate_geometry_slice. We retain them here because they
     * emit analytical curve segments (smooth arcs/ellipses) for the
     * error_mode="full" / error_source="grid" overlay; the validator-based
     * replacement is available via error_source="validator". Suppress the
     * deprecation notice for this intentional legacy use. */
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    alea_slice_error_result_t* res = coverage
        ? alea_check_slice_errors_grid_ex(view, curves, cell_ids, coverage,
                                          errors, nu, nv)
        : alea_check_slice_errors_grid(sys, view, curves, cell_ids,
                                       errors, nu, nv);
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

    PyObject* py_list = PyList_New(0);
    if (!py_list) {
        if (res) alea_slice_errors_free(res);
        alea_slice_curves_free(curves);
        return NULL;
    }

    if (res) {
        for (size_t i = 0; i < res->error_count; i++) {
            const alea_slice_error_t* e = &res->errors[i];
            alea_curve_t c;
            if (alea_slice_curves_get(curves, e->curve_index, &c) < 0) continue;

            PyObject* d = PyDict_New();
            const char* etype = (e->type == ALEA_SLICE_ERR_OVERLAP)
                                ? "overlap" : "gap";
            PyDict_SetItemString(d, "type", PyUnicode_FromString(etype));
            PyDict_SetItemString(d, "surface_id", PyLong_FromLong(e->surface_id));
            PyDict_SetItemString(d, "t_start", PyFloat_FromDouble(e->t_start));
            PyDict_SetItemString(d, "t_end", PyFloat_FromDouble(e->t_end));
            inline_curve_into_dict(d, &c);
            PyList_Append(py_list, d);
            Py_DECREF(d);
        }
        alea_slice_errors_free(res);
    }

    alea_slice_curves_free(curves);
    return py_list;
}

static PyObject* AleaTHORSystem_get_slice_curves_z(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double z, x_min, x_max, y_min, y_max;

    static char* kwlist[] = {"z", "x_min", "x_max", "y_min", "y_max", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "ddddd", kwlist,
            &z, &x_min, &x_max, &y_min, &y_max)) return NULL;

    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }

    alea_slice_view_t view;
    alea_slice_view_axis(&view, 2, z, x_min, x_max, y_min, y_max);
    alea_slice_curves_t* curves = alea_get_slice_curves(self->sys, &view);
    if (!curves) {
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    size_t count = alea_slice_curves_count(curves);
    PyObject* list = PyList_New(count);
    if (!list) {
        alea_slice_curves_free(curves);
        return NULL;
    }

    for (size_t i = 0; i < count; i++) {
        alea_curve_t c;
        alea_slice_curves_get(curves, i, &c);

        PyObject* dict = PyDict_New();
        PyDict_SetItemString(dict, "type", PyUnicode_FromString(curve_type_to_string(c.type)));
        PyDict_SetItemString(dict, "surface_id", PyLong_FromLong(c.surface_id));

        switch (c.type) {
            case ALEA_CURVE_LINE:
            case ALEA_CURVE_LINE_SEGMENT:
                PyDict_SetItemString(dict, "point", Py_BuildValue("(dd)", c.data.line.point[0], c.data.line.point[1]));
                PyDict_SetItemString(dict, "direction", Py_BuildValue("(dd)", c.data.line.direction[0], c.data.line.direction[1]));
                if (c.type == ALEA_CURVE_LINE_SEGMENT) {
                    PyDict_SetItemString(dict, "t_min", PyFloat_FromDouble(c.t_min));
                    PyDict_SetItemString(dict, "t_max", PyFloat_FromDouble(c.t_max));
                }
                break;

            case ALEA_CURVE_CIRCLE:
            case ALEA_CURVE_ARC:
                PyDict_SetItemString(dict, "center", Py_BuildValue("(dd)", c.data.circle.center[0], c.data.circle.center[1]));
                PyDict_SetItemString(dict, "radius", PyFloat_FromDouble(c.data.circle.radius));
                if (c.type == ALEA_CURVE_ARC) {
                    PyDict_SetItemString(dict, "theta_start", PyFloat_FromDouble(c.t_min));
                    PyDict_SetItemString(dict, "theta_end", PyFloat_FromDouble(c.t_max));
                }
                break;

            case ALEA_CURVE_ELLIPSE:
            case ALEA_CURVE_ELLIPSE_ARC:
                PyDict_SetItemString(dict, "center", Py_BuildValue("(dd)", c.data.ellipse.center[0], c.data.ellipse.center[1]));
                PyDict_SetItemString(dict, "semi_a", PyFloat_FromDouble(c.data.ellipse.semi_a));
                PyDict_SetItemString(dict, "semi_b", PyFloat_FromDouble(c.data.ellipse.semi_b));
                PyDict_SetItemString(dict, "angle", PyFloat_FromDouble(c.data.ellipse.angle));
                if (c.type == ALEA_CURVE_ELLIPSE_ARC) {
                    PyDict_SetItemString(dict, "theta_start", PyFloat_FromDouble(c.t_min));
                    PyDict_SetItemString(dict, "theta_end", PyFloat_FromDouble(c.t_max));
                }
                break;

            case ALEA_CURVE_POLYGON: {
                PyObject* verts = PyList_New(c.data.polygon.count);
                for (int j = 0; j < c.data.polygon.count; j++) {
                    PyList_SET_ITEM(verts, j, Py_BuildValue("(dd)",
                        c.data.polygon.vertices[j][0], c.data.polygon.vertices[j][1]));
                }
                PyDict_SetItemString(dict, "vertices", verts);
                PyDict_SetItemString(dict, "closed", PyBool_FromLong(c.data.polygon.closed));
                break;
            }

            case ALEA_CURVE_PARALLEL_LINES:
                PyDict_SetItemString(dict, "point1", Py_BuildValue("(dd)", c.data.parallel_lines.point1[0], c.data.parallel_lines.point1[1]));
                PyDict_SetItemString(dict, "point2", Py_BuildValue("(dd)", c.data.parallel_lines.point2[0], c.data.parallel_lines.point2[1]));
                PyDict_SetItemString(dict, "direction", Py_BuildValue("(dd)", c.data.parallel_lines.direction[0], c.data.parallel_lines.direction[1]));
                break;

            default:
                break;
        }

        PyList_SET_ITEM(list, i, dict);
    }

    /* Build result with curves and bounds */
    double u_min, u_max, v_min, v_max;
    alea_slice_curves_bounds(curves, &u_min, &u_max, &v_min, &v_max);

    PyObject* result = PyDict_New();
    PyDict_SetItemString(result, "curves", list);
    PyDict_SetItemString(result, "u_min", PyFloat_FromDouble(u_min));
    PyDict_SetItemString(result, "u_max", PyFloat_FromDouble(u_max));
    PyDict_SetItemString(result, "v_min", PyFloat_FromDouble(v_min));
    PyDict_SetItemString(result, "v_max", PyFloat_FromDouble(v_max));
    PyDict_SetItemString(result, "x_min", PyFloat_FromDouble(x_min));
    PyDict_SetItemString(result, "x_max", PyFloat_FromDouble(x_max));
    PyDict_SetItemString(result, "y_min", PyFloat_FromDouble(y_min));
    PyDict_SetItemString(result, "y_max", PyFloat_FromDouble(y_max));

    alea_slice_curves_free(curves);
    return result;
}

static PyObject* AleaTHORSystem_get_slice_curves_y(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double y, x_min, x_max, z_min, z_max;

    static char* kwlist[] = {"y", "x_min", "x_max", "z_min", "z_max", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "ddddd", kwlist,
            &y, &x_min, &x_max, &z_min, &z_max)) return NULL;

    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }

    alea_slice_view_t view;
    alea_slice_view_axis(&view, 1, y, x_min, x_max, z_min, z_max);
    alea_slice_curves_t* curves = alea_get_slice_curves(self->sys, &view);
    if (!curves) {
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    /* Same processing as Z slice */
    size_t count = alea_slice_curves_count(curves);
    PyObject* list = PyList_New(count);
    if (!list) { alea_slice_curves_free(curves); return NULL; }

    for (size_t i = 0; i < count; i++) {
        alea_curve_t c;
        alea_slice_curves_get(curves, i, &c);

        PyObject* dict = PyDict_New();
        PyDict_SetItemString(dict, "type", PyUnicode_FromString(curve_type_to_string(c.type)));
        PyDict_SetItemString(dict, "surface_id", PyLong_FromLong(c.surface_id));

        switch (c.type) {
            case ALEA_CURVE_LINE:
            case ALEA_CURVE_LINE_SEGMENT:
                PyDict_SetItemString(dict, "point", Py_BuildValue("(dd)", c.data.line.point[0], c.data.line.point[1]));
                PyDict_SetItemString(dict, "direction", Py_BuildValue("(dd)", c.data.line.direction[0], c.data.line.direction[1]));
                break;
            case ALEA_CURVE_CIRCLE:
            case ALEA_CURVE_ARC:
                PyDict_SetItemString(dict, "center", Py_BuildValue("(dd)", c.data.circle.center[0], c.data.circle.center[1]));
                PyDict_SetItemString(dict, "radius", PyFloat_FromDouble(c.data.circle.radius));
                break;
            case ALEA_CURVE_ELLIPSE:
            case ALEA_CURVE_ELLIPSE_ARC:
                PyDict_SetItemString(dict, "center", Py_BuildValue("(dd)", c.data.ellipse.center[0], c.data.ellipse.center[1]));
                PyDict_SetItemString(dict, "semi_a", PyFloat_FromDouble(c.data.ellipse.semi_a));
                PyDict_SetItemString(dict, "semi_b", PyFloat_FromDouble(c.data.ellipse.semi_b));
                PyDict_SetItemString(dict, "angle", PyFloat_FromDouble(c.data.ellipse.angle));
                break;
            case ALEA_CURVE_POLYGON: {
                PyObject* verts = PyList_New(c.data.polygon.count);
                for (int j = 0; j < c.data.polygon.count; j++) {
                    PyList_SET_ITEM(verts, j, Py_BuildValue("(dd)",
                        c.data.polygon.vertices[j][0], c.data.polygon.vertices[j][1]));
                }
                PyDict_SetItemString(dict, "vertices", verts);
                PyDict_SetItemString(dict, "closed", PyBool_FromLong(c.data.polygon.closed));
                break;
            }
            case ALEA_CURVE_PARALLEL_LINES:
                PyDict_SetItemString(dict, "point1", Py_BuildValue("(dd)", c.data.parallel_lines.point1[0], c.data.parallel_lines.point1[1]));
                PyDict_SetItemString(dict, "point2", Py_BuildValue("(dd)", c.data.parallel_lines.point2[0], c.data.parallel_lines.point2[1]));
                PyDict_SetItemString(dict, "direction", Py_BuildValue("(dd)", c.data.parallel_lines.direction[0], c.data.parallel_lines.direction[1]));
                break;
            default:
                break;
        }
        PyList_SET_ITEM(list, i, dict);
    }

    double u_min, u_max, v_min, v_max;
    alea_slice_curves_bounds(curves, &u_min, &u_max, &v_min, &v_max);

    PyObject* result = PyDict_New();
    PyDict_SetItemString(result, "curves", list);
    PyDict_SetItemString(result, "u_min", PyFloat_FromDouble(u_min));
    PyDict_SetItemString(result, "u_max", PyFloat_FromDouble(u_max));
    PyDict_SetItemString(result, "v_min", PyFloat_FromDouble(v_min));
    PyDict_SetItemString(result, "v_max", PyFloat_FromDouble(v_max));
    /* Viewport bounds for XZ plane (Y slice) */
    PyDict_SetItemString(result, "x_min", PyFloat_FromDouble(x_min));
    PyDict_SetItemString(result, "x_max", PyFloat_FromDouble(x_max));
    PyDict_SetItemString(result, "z_min", PyFloat_FromDouble(z_min));
    PyDict_SetItemString(result, "z_max", PyFloat_FromDouble(z_max));

    alea_slice_curves_free(curves);
    return result;
}

static PyObject* AleaTHORSystem_get_slice_curves_x(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double x, y_min, y_max, z_min, z_max;

    static char* kwlist[] = {"x", "y_min", "y_max", "z_min", "z_max", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "ddddd", kwlist,
            &x, &y_min, &y_max, &z_min, &z_max)) return NULL;

    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }

    alea_slice_view_t view;
    alea_slice_view_axis(&view, 0, x, y_min, y_max, z_min, z_max);
    alea_slice_curves_t* curves = alea_get_slice_curves(self->sys, &view);
    if (!curves) {
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    size_t count = alea_slice_curves_count(curves);
    PyObject* list = PyList_New(count);
    if (!list) { alea_slice_curves_free(curves); return NULL; }

    for (size_t i = 0; i < count; i++) {
        alea_curve_t c;
        alea_slice_curves_get(curves, i, &c);

        PyObject* dict = PyDict_New();
        PyDict_SetItemString(dict, "type", PyUnicode_FromString(curve_type_to_string(c.type)));
        PyDict_SetItemString(dict, "surface_id", PyLong_FromLong(c.surface_id));

        switch (c.type) {
            case ALEA_CURVE_LINE:
            case ALEA_CURVE_LINE_SEGMENT:
                PyDict_SetItemString(dict, "point", Py_BuildValue("(dd)", c.data.line.point[0], c.data.line.point[1]));
                PyDict_SetItemString(dict, "direction", Py_BuildValue("(dd)", c.data.line.direction[0], c.data.line.direction[1]));
                break;
            case ALEA_CURVE_CIRCLE:
            case ALEA_CURVE_ARC:
                PyDict_SetItemString(dict, "center", Py_BuildValue("(dd)", c.data.circle.center[0], c.data.circle.center[1]));
                PyDict_SetItemString(dict, "radius", PyFloat_FromDouble(c.data.circle.radius));
                break;
            case ALEA_CURVE_ELLIPSE:
            case ALEA_CURVE_ELLIPSE_ARC:
                PyDict_SetItemString(dict, "center", Py_BuildValue("(dd)", c.data.ellipse.center[0], c.data.ellipse.center[1]));
                PyDict_SetItemString(dict, "semi_a", PyFloat_FromDouble(c.data.ellipse.semi_a));
                PyDict_SetItemString(dict, "semi_b", PyFloat_FromDouble(c.data.ellipse.semi_b));
                PyDict_SetItemString(dict, "angle", PyFloat_FromDouble(c.data.ellipse.angle));
                break;
            case ALEA_CURVE_POLYGON: {
                PyObject* verts = PyList_New(c.data.polygon.count);
                for (int j = 0; j < c.data.polygon.count; j++) {
                    PyList_SET_ITEM(verts, j, Py_BuildValue("(dd)",
                        c.data.polygon.vertices[j][0], c.data.polygon.vertices[j][1]));
                }
                PyDict_SetItemString(dict, "vertices", verts);
                PyDict_SetItemString(dict, "closed", PyBool_FromLong(c.data.polygon.closed));
                break;
            }
            case ALEA_CURVE_PARALLEL_LINES:
                PyDict_SetItemString(dict, "point1", Py_BuildValue("(dd)", c.data.parallel_lines.point1[0], c.data.parallel_lines.point1[1]));
                PyDict_SetItemString(dict, "point2", Py_BuildValue("(dd)", c.data.parallel_lines.point2[0], c.data.parallel_lines.point2[1]));
                PyDict_SetItemString(dict, "direction", Py_BuildValue("(dd)", c.data.parallel_lines.direction[0], c.data.parallel_lines.direction[1]));
                break;
            default:
                break;
        }
        PyList_SET_ITEM(list, i, dict);
    }

    double u_min, u_max, v_min, v_max;
    alea_slice_curves_bounds(curves, &u_min, &u_max, &v_min, &v_max);

    PyObject* result = PyDict_New();
    PyDict_SetItemString(result, "curves", list);
    PyDict_SetItemString(result, "u_min", PyFloat_FromDouble(u_min));
    PyDict_SetItemString(result, "u_max", PyFloat_FromDouble(u_max));
    PyDict_SetItemString(result, "v_min", PyFloat_FromDouble(v_min));
    PyDict_SetItemString(result, "v_max", PyFloat_FromDouble(v_max));
    /* Viewport bounds for YZ plane (X slice) */
    PyDict_SetItemString(result, "y_min", PyFloat_FromDouble(y_min));
    PyDict_SetItemString(result, "y_max", PyFloat_FromDouble(y_max));
    PyDict_SetItemString(result, "z_min", PyFloat_FromDouble(z_min));
    PyDict_SetItemString(result, "z_max", PyFloat_FromDouble(z_max));

    alea_slice_curves_free(curves);
    return result;
}

/* Arbitrary plane slice curves */

static PyObject* AleaTHORSystem_get_slice_curves(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    PyObject* origin_obj;
    PyObject* normal_obj;
    PyObject* up_obj;
    double u_min, u_max, v_min, v_max;

    static char* kwlist[] = {"origin", "normal", "up", "u_min", "u_max", "v_min", "v_max", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOdddd", kwlist,
            &origin_obj, &normal_obj, &up_obj, &u_min, &u_max, &v_min, &v_max)) return NULL;

    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }

    /* Parse tuples */
    double ox, oy, oz, nx, ny, nz, ux, uy, uz;
    if (!PyArg_ParseTuple(origin_obj, "ddd", &ox, &oy, &oz)) {
        PyErr_SetString(PyExc_TypeError, "origin must be (x, y, z) tuple");
        return NULL;
    }
    if (!PyArg_ParseTuple(normal_obj, "ddd", &nx, &ny, &nz)) {
        PyErr_SetString(PyExc_TypeError, "normal must be (nx, ny, nz) tuple");
        return NULL;
    }
    if (!PyArg_ParseTuple(up_obj, "ddd", &ux, &uy, &uz)) {
        PyErr_SetString(PyExc_TypeError, "up must be (ux, uy, uz) tuple");
        return NULL;
    }

    /* Initialize view */
    alea_slice_view_t view;
    alea_slice_view_init(&view, ox, oy, oz, nx, ny, nz, ux, uy, uz,
                              u_min, u_max, v_min, v_max);

    /* Get curves */
    alea_slice_curves_t* curves = alea_get_slice_curves(self->sys, &view);
    if (!curves) {
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    /* Build result (same as axis-aligned versions) */
    size_t count = alea_slice_curves_count(curves);
    PyObject* list = PyList_New(count);
    if (!list) { alea_slice_curves_free(curves); return NULL; }

    for (size_t i = 0; i < count; i++) {
        alea_curve_t c;
        alea_slice_curves_get(curves, i, &c);

        PyObject* dict = PyDict_New();
        PyDict_SetItemString(dict, "type", PyUnicode_FromString(curve_type_to_string(c.type)));
        PyDict_SetItemString(dict, "surface_id", PyLong_FromLong(c.surface_id));

        switch (c.type) {
            case ALEA_CURVE_LINE:
            case ALEA_CURVE_LINE_SEGMENT:
                PyDict_SetItemString(dict, "point", Py_BuildValue("(dd)", c.data.line.point[0], c.data.line.point[1]));
                PyDict_SetItemString(dict, "direction", Py_BuildValue("(dd)", c.data.line.direction[0], c.data.line.direction[1]));
                break;
            case ALEA_CURVE_CIRCLE:
            case ALEA_CURVE_ARC:
                PyDict_SetItemString(dict, "center", Py_BuildValue("(dd)", c.data.circle.center[0], c.data.circle.center[1]));
                PyDict_SetItemString(dict, "radius", PyFloat_FromDouble(c.data.circle.radius));
                if (c.type == ALEA_CURVE_ARC) {
                    PyDict_SetItemString(dict, "theta_start", PyFloat_FromDouble(c.t_min));
                    PyDict_SetItemString(dict, "theta_end", PyFloat_FromDouble(c.t_max));
                }
                break;
            case ALEA_CURVE_ELLIPSE:
            case ALEA_CURVE_ELLIPSE_ARC:
                PyDict_SetItemString(dict, "center", Py_BuildValue("(dd)", c.data.ellipse.center[0], c.data.ellipse.center[1]));
                PyDict_SetItemString(dict, "semi_a", PyFloat_FromDouble(c.data.ellipse.semi_a));
                PyDict_SetItemString(dict, "semi_b", PyFloat_FromDouble(c.data.ellipse.semi_b));
                PyDict_SetItemString(dict, "angle", PyFloat_FromDouble(c.data.ellipse.angle));
                if (c.type == ALEA_CURVE_ELLIPSE_ARC) {
                    PyDict_SetItemString(dict, "theta_start", PyFloat_FromDouble(c.t_min));
                    PyDict_SetItemString(dict, "theta_end", PyFloat_FromDouble(c.t_max));
                }
                break;
            case ALEA_CURVE_POLYGON: {
                PyObject* verts = PyList_New(c.data.polygon.count);
                for (int j = 0; j < c.data.polygon.count; j++) {
                    PyList_SET_ITEM(verts, j, Py_BuildValue("(dd)",
                        c.data.polygon.vertices[j][0], c.data.polygon.vertices[j][1]));
                }
                PyDict_SetItemString(dict, "vertices", verts);
                PyDict_SetItemString(dict, "closed", PyBool_FromLong(c.data.polygon.closed));
                break;
            }
            case ALEA_CURVE_PARALLEL_LINES:
                PyDict_SetItemString(dict, "point1", Py_BuildValue("(dd)", c.data.parallel_lines.point1[0], c.data.parallel_lines.point1[1]));
                PyDict_SetItemString(dict, "point2", Py_BuildValue("(dd)", c.data.parallel_lines.point2[0], c.data.parallel_lines.point2[1]));
                PyDict_SetItemString(dict, "direction", Py_BuildValue("(dd)", c.data.parallel_lines.direction[0], c.data.parallel_lines.direction[1]));
                break;
            default:
                break;
        }
        PyList_SET_ITEM(list, i, dict);
    }

    double cu_min, cu_max, cv_min, cv_max;
    alea_slice_curves_bounds(curves, &cu_min, &cu_max, &cv_min, &cv_max);

    PyObject* result = PyDict_New();
    PyDict_SetItemString(result, "curves", list);
    PyDict_SetItemString(result, "u_min", PyFloat_FromDouble(cu_min));
    PyDict_SetItemString(result, "u_max", PyFloat_FromDouble(cu_max));
    PyDict_SetItemString(result, "v_min", PyFloat_FromDouble(cv_min));
    PyDict_SetItemString(result, "v_max", PyFloat_FromDouble(cv_max));
    /* Viewport bounds */
    PyDict_SetItemString(result, "view_u_min", PyFloat_FromDouble(u_min));
    PyDict_SetItemString(result, "view_u_max", PyFloat_FromDouble(u_max));
    PyDict_SetItemString(result, "view_v_min", PyFloat_FromDouble(v_min));
    PyDict_SetItemString(result, "view_v_max", PyFloat_FromDouble(v_max));

    alea_slice_curves_free(curves);
    return result;
}

/* Arbitrary plane grid query */

static PyObject* AleaTHORSystem_find_cells_grid(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    PyObject* origin_obj;
    PyObject* normal_obj;
    PyObject* up_obj;
    double u_min, u_max, v_min, v_max;
    int nu, nv;
    int universe_depth = -1;  /* Default: innermost cell */
    const char* error_mode = "none";
    int as_buffers = 0;
    int detect_errors = 0;
    int full_errors = 0;

    static char* kwlist[] = {"origin", "normal", "up", "u_min", "u_max", "v_min", "v_max", "nu", "nv",
                             "universe_depth", "error_mode", "_as_buffers", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOddddii|izp", kwlist,
            &origin_obj, &normal_obj, &up_obj,
            &u_min, &u_max, &v_min, &v_max, &nu, &nv,
            &universe_depth, &error_mode, &as_buffers)) return NULL;
    if (parse_grid_error_mode(error_mode, &detect_errors, &full_errors) < 0)
        return NULL;

    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }

    /* Parse tuples */
    double ox, oy, oz, nx, ny, nz, ux, uy, uz;
    if (!PyArg_ParseTuple(origin_obj, "ddd", &ox, &oy, &oz)) {
        PyErr_SetString(PyExc_TypeError, "origin must be (x, y, z) tuple");
        return NULL;
    }
    if (!PyArg_ParseTuple(normal_obj, "ddd", &nx, &ny, &nz)) {
        PyErr_SetString(PyExc_TypeError, "normal must be (nx, ny, nz) tuple");
        return NULL;
    }
    if (!PyArg_ParseTuple(up_obj, "ddd", &ux, &uy, &uz)) {
        PyErr_SetString(PyExc_TypeError, "up must be (ux, uy, uz) tuple");
        return NULL;
    }

    if (nu <= 0 || nv <= 0) {
        PyErr_SetString(PyExc_ValueError, "Grid dimensions must be positive");
        return NULL;
    }

    /* Initialize view */
    alea_slice_view_t view;
    alea_slice_view_init(&view, ox, oy, oz, nx, ny, nz, ux, uy, uz,
                              u_min, u_max, v_min, v_max);

    /* Allocate arrays */
    int* cell_ids = malloc(nu * nv * sizeof(int));
    int* mat_ids = malloc(nu * nv * sizeof(int));
    uint8_t* errors = detect_errors ? malloc(nu * nv * sizeof(uint8_t)) : NULL;
    uint8_t* coverage = detect_errors ? malloc(nu * nv * sizeof(uint8_t)) : NULL;
    int* secondary_ids = detect_errors ? malloc(nu * nv * sizeof(int)) : NULL;
    if (!cell_ids || !mat_ids || (detect_errors && (!errors || !coverage || !secondary_ids))) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        return PyErr_NoMemory();
    }

    int grid_rc;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    grid_rc = detect_errors
        ? alea_find_cells_grid_coverage(self->sys, &view, nu, nv,
                                        universe_depth,
                                        full_errors
                                            ? (ALEA_GRID_COVERAGE_EXACT | ALEA_GRID_SECONDARY_CELL_IDS)
                                            : ALEA_GRID_COVERAGE_FAST,
                                        cell_ids, mat_ids, secondary_ids,
                                        coverage, errors)
        : alea_find_cells_grid(self->sys, &view, nu, nv,
                               universe_depth, cell_ids, mat_ids, errors);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        return NULL;
    }
    if (grid_rc < 0) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        PyErr_SetString(PyExc_RuntimeError, "Grid query failed");
        return NULL;
    }

    PyObject* error_lines_list = NULL;
    if (detect_errors && full_errors && coverage) {
        old_sigint = install_sigint();
        Py_BEGIN_ALLOW_THREADS
        alea_filter_grid_boundary_ambiguities(
            self->sys, &view, nu, nv, universe_depth,
            cell_ids, secondary_ids, coverage, errors, NULL);
        Py_END_ALLOW_THREADS
        if (restore_sigint(old_sigint)) {
            free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
            return NULL;
        }
    }
    if (detect_errors && full_errors && errors) {
        error_lines_list = compute_error_lines(self->sys, &view, nu, nv,
                                               universe_depth, cell_ids,
                                               secondary_ids, coverage,
                                               errors);
    }

    /* Build result lists */
    PyObject* cell_list = as_buffers
        ? grid_array_from_owned_data(cell_ids, nu * nv, NPY_INT)
        : PyList_New(nu * nv);
    PyObject* mat_list = as_buffers
        ? grid_array_from_owned_data(mat_ids, nu * nv, NPY_INT)
        : PyList_New(nu * nv);
    if (!as_buffers) {
        for (int i = 0; i < nu * nv; i++) {
            PyList_SET_ITEM(cell_list, i, PyLong_FromLong(cell_ids[i]));
            PyList_SET_ITEM(mat_list, i, PyLong_FromLong(mat_ids[i]));
        }
    }

    PyObject* error_list = NULL;
    if (detect_errors && errors) {
        error_list = as_buffers
            ? grid_array_from_owned_data(errors, nu * nv, NPY_UBYTE)
            : PyList_New(nu * nv);
        if (!as_buffers) {
            for (int i = 0; i < nu * nv; i++) {
                PyList_SET_ITEM(error_list, i, PyLong_FromLong(errors[i]));
            }
        }
    }
    PyObject* coverage_list = NULL;
    PyObject* secondary_list = NULL;
    PyObject* component_list = NULL;
    if (detect_errors && coverage) {
        coverage_list = as_buffers
            ? grid_array_from_owned_data(coverage, nu * nv, NPY_UBYTE)
            : PyList_New(nu * nv);
        secondary_list = as_buffers
            ? grid_array_from_owned_data(secondary_ids, nu * nv, NPY_INT)
            : PyList_New(nu * nv);
        if (!as_buffers) {
            for (int i = 0; i < nu * nv; i++) {
                PyList_SET_ITEM(coverage_list, i, PyLong_FromLong(coverage[i]));
                PyList_SET_ITEM(secondary_list, i, PyLong_FromLong(secondary_ids[i]));
            }
        }
        component_list = build_error_components(cell_ids, secondary_ids,
                                                coverage, nu, nv);
    }

    if (!as_buffers) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
    }

    PyObject* result = PyDict_New();
    PyDict_SetItemString(result, "cell_ids", cell_list);
    PyDict_SetItemString(result, "material_ids", mat_list);
    if (error_list) {
        PyDict_SetItemString(result, "errors", error_list);
    }
    if (coverage_list) {
        PyDict_SetItemString(result, "coverage", coverage_list);
    }
    if (secondary_list) {
        PyDict_SetItemString(result, "secondary_cell_ids", secondary_list);
    }
    if (component_list) {
        PyDict_SetItemString(result, "error_components", component_list);
    }
    if (error_lines_list) {
        PyDict_SetItemString(result, "error_lines", error_lines_list);
        Py_DECREF(error_lines_list);
    }
    PyDict_SetItemString(result, "nu", PyLong_FromLong(nu));
    PyDict_SetItemString(result, "nv", PyLong_FromLong(nv));
    PyDict_SetItemString(result, "u_min", PyFloat_FromDouble(u_min));
    PyDict_SetItemString(result, "u_max", PyFloat_FromDouble(u_max));
    PyDict_SetItemString(result, "v_min", PyFloat_FromDouble(v_min));
    PyDict_SetItemString(result, "v_max", PyFloat_FromDouble(v_max));

    return result;
}

/* Grid cell queries for fills */

static PyObject* AleaTHORSystem_find_cells_grid_z(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double z, x_min, x_max, y_min, y_max;
    int nx, ny;
    int universe_depth = -1;  /* Default: innermost cell */
    const char* error_mode = "none";
    int as_buffers = 0;
    int detect_errors = 0;
    int full_errors = 0;

    static char* kwlist[] = {"z", "x_min", "x_max", "y_min", "y_max", "nx", "ny",
                             "universe_depth", "error_mode", "_as_buffers", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "dddddii|izp", kwlist,
            &z, &x_min, &x_max, &y_min, &y_max, &nx, &ny,
            &universe_depth, &error_mode, &as_buffers)) return NULL;
    if (parse_grid_error_mode(error_mode, &detect_errors, &full_errors) < 0)
        return NULL;

    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }

    if (nx <= 0 || ny <= 0) {
        PyErr_SetString(PyExc_ValueError, "Grid dimensions must be positive");
        return NULL;
    }

    int* cell_ids = malloc(nx * ny * sizeof(int));
    int* mat_ids = malloc(nx * ny * sizeof(int));
    uint8_t* errors = detect_errors ? malloc(nx * ny * sizeof(uint8_t)) : NULL;
    uint8_t* coverage = detect_errors ? malloc(nx * ny * sizeof(uint8_t)) : NULL;
    int* secondary_ids = detect_errors ? malloc(nx * ny * sizeof(int)) : NULL;
    if (!cell_ids || !mat_ids || (detect_errors && (!errors || !coverage || !secondary_ids))) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        return PyErr_NoMemory();
    }

    alea_slice_view_t view;
    alea_slice_view_axis(&view, 2, z, x_min, x_max, y_min, y_max);
    int grid_rc;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    grid_rc = detect_errors
        ? alea_find_cells_grid_coverage(self->sys, &view, nx, ny,
                                        universe_depth,
                                        full_errors
                                            ? (ALEA_GRID_COVERAGE_EXACT | ALEA_GRID_SECONDARY_CELL_IDS)
                                            : ALEA_GRID_COVERAGE_FAST,
                                        cell_ids, mat_ids, secondary_ids,
                                        coverage, errors)
        : alea_find_cells_grid(self->sys, &view, nx, ny,
                               universe_depth, cell_ids, mat_ids, errors);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        return NULL;
    }
    if (grid_rc < 0) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        PyErr_SetString(PyExc_RuntimeError, "Grid query failed");
        return NULL;
    }

    PyObject* error_lines_list = NULL;
    if (detect_errors && full_errors && coverage) {
        old_sigint = install_sigint();
        Py_BEGIN_ALLOW_THREADS
        alea_filter_grid_boundary_ambiguities(
            self->sys, &view, nx, ny, universe_depth,
            cell_ids, secondary_ids, coverage, errors, NULL);
        Py_END_ALLOW_THREADS
        if (restore_sigint(old_sigint)) {
            free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
            return NULL;
        }
    }
    if (detect_errors && full_errors && errors) {
        error_lines_list = compute_error_lines(self->sys, &view, nx, ny,
                                               universe_depth, cell_ids,
                                               secondary_ids, coverage,
                                               errors);
    }

    /* Create lists for results */
    PyObject* cell_list = as_buffers
        ? grid_array_from_owned_data(cell_ids, nx * ny, NPY_INT)
        : PyList_New(nx * ny);
    PyObject* mat_list = as_buffers
        ? grid_array_from_owned_data(mat_ids, nx * ny, NPY_INT)
        : PyList_New(nx * ny);
    if (!as_buffers) {
        for (int i = 0; i < nx * ny; i++) {
            PyList_SET_ITEM(cell_list, i, PyLong_FromLong(cell_ids[i]));
            PyList_SET_ITEM(mat_list, i, PyLong_FromLong(mat_ids[i]));
        }
    }

    PyObject* error_list = NULL;
    if (detect_errors && errors) {
        error_list = as_buffers
            ? grid_array_from_owned_data(errors, nx * ny, NPY_UBYTE)
            : PyList_New(nx * ny);
        if (!as_buffers) {
            for (int i = 0; i < nx * ny; i++) {
                PyList_SET_ITEM(error_list, i, PyLong_FromLong(errors[i]));
            }
        }
    }
    PyObject* coverage_list = NULL;
    PyObject* secondary_list = NULL;
    PyObject* component_list = NULL;
    if (detect_errors && coverage) {
        coverage_list = as_buffers
            ? grid_array_from_owned_data(coverage, nx * ny, NPY_UBYTE)
            : PyList_New(nx * ny);
        secondary_list = as_buffers
            ? grid_array_from_owned_data(secondary_ids, nx * ny, NPY_INT)
            : PyList_New(nx * ny);
        if (!as_buffers) {
            for (int i = 0; i < nx * ny; i++) {
                PyList_SET_ITEM(coverage_list, i, PyLong_FromLong(coverage[i]));
                PyList_SET_ITEM(secondary_list, i, PyLong_FromLong(secondary_ids[i]));
            }
        }
        component_list = build_error_components(cell_ids, secondary_ids,
                                                coverage, nx, ny);
    }

    if (!as_buffers) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
    }

    PyObject* result = PyDict_New();
    PyDict_SetItemString(result, "cell_ids", cell_list);
    PyDict_SetItemString(result, "material_ids", mat_list);
    if (error_list) {
        PyDict_SetItemString(result, "errors", error_list);
    }
    if (coverage_list) {
        PyDict_SetItemString(result, "coverage", coverage_list);
    }
    if (secondary_list) {
        PyDict_SetItemString(result, "secondary_cell_ids", secondary_list);
    }
    if (component_list) {
        PyDict_SetItemString(result, "error_components", component_list);
    }
    if (error_lines_list) {
        PyDict_SetItemString(result, "error_lines", error_lines_list);
        Py_DECREF(error_lines_list);
    }
    PyDict_SetItemString(result, "nx", PyLong_FromLong(nx));
    PyDict_SetItemString(result, "ny", PyLong_FromLong(ny));
    PyDict_SetItemString(result, "x_min", PyFloat_FromDouble(x_min));
    PyDict_SetItemString(result, "x_max", PyFloat_FromDouble(x_max));
    PyDict_SetItemString(result, "y_min", PyFloat_FromDouble(y_min));
    PyDict_SetItemString(result, "y_max", PyFloat_FromDouble(y_max));

    return result;
}

static PyObject* AleaTHORSystem_find_cells_grid_y(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double y, x_min, x_max, z_min, z_max;
    int nx, nz;
    int universe_depth = -1;  /* Default: innermost cell */
    const char* error_mode = "none";
    int as_buffers = 0;
    int detect_errors = 0;
    int full_errors = 0;

    static char* kwlist[] = {"y", "x_min", "x_max", "z_min", "z_max", "nx", "nz",
                             "universe_depth", "error_mode", "_as_buffers", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "dddddii|izp", kwlist,
            &y, &x_min, &x_max, &z_min, &z_max, &nx, &nz,
            &universe_depth, &error_mode, &as_buffers)) return NULL;
    if (parse_grid_error_mode(error_mode, &detect_errors, &full_errors) < 0)
        return NULL;

    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }

    if (nx <= 0 || nz <= 0) {
        PyErr_SetString(PyExc_ValueError, "Grid dimensions must be positive");
        return NULL;
    }

    int* cell_ids = malloc(nx * nz * sizeof(int));
    int* mat_ids = malloc(nx * nz * sizeof(int));
    uint8_t* errors = detect_errors ? malloc(nx * nz * sizeof(uint8_t)) : NULL;
    uint8_t* coverage = detect_errors ? malloc(nx * nz * sizeof(uint8_t)) : NULL;
    int* secondary_ids = detect_errors ? malloc(nx * nz * sizeof(int)) : NULL;
    if (!cell_ids || !mat_ids || (detect_errors && (!errors || !coverage || !secondary_ids))) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        return PyErr_NoMemory();
    }

    alea_slice_view_t view;
    alea_slice_view_axis(&view, 1, y, x_min, x_max, z_min, z_max);
    int grid_rc;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    grid_rc = detect_errors
        ? alea_find_cells_grid_coverage(self->sys, &view, nx, nz,
                                        universe_depth,
                                        full_errors
                                            ? (ALEA_GRID_COVERAGE_EXACT | ALEA_GRID_SECONDARY_CELL_IDS)
                                            : ALEA_GRID_COVERAGE_FAST,
                                        cell_ids, mat_ids, secondary_ids,
                                        coverage, errors)
        : alea_find_cells_grid(self->sys, &view, nx, nz,
                               universe_depth, cell_ids, mat_ids, errors);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        return NULL;
    }
    if (grid_rc < 0) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        PyErr_SetString(PyExc_RuntimeError, "Grid query failed");
        return NULL;
    }

    PyObject* error_lines_list = NULL;
    if (detect_errors && full_errors && coverage) {
        old_sigint = install_sigint();
        Py_BEGIN_ALLOW_THREADS
        alea_filter_grid_boundary_ambiguities(
            self->sys, &view, nx, nz, universe_depth,
            cell_ids, secondary_ids, coverage, errors, NULL);
        Py_END_ALLOW_THREADS
        if (restore_sigint(old_sigint)) {
            free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
            return NULL;
        }
    }
    if (detect_errors && full_errors && errors) {
        error_lines_list = compute_error_lines(self->sys, &view, nx, nz,
                                               universe_depth, cell_ids,
                                               secondary_ids, coverage,
                                               errors);
    }

    PyObject* cell_list = as_buffers ? grid_array_from_owned_data(cell_ids, nx * nz, NPY_INT) : PyList_New(nx * nz);
    PyObject* mat_list = as_buffers ? grid_array_from_owned_data(mat_ids, nx * nz, NPY_INT) : PyList_New(nx * nz);
    if (!as_buffers) for (int i = 0; i < nx * nz; i++) {
        PyList_SET_ITEM(cell_list, i, PyLong_FromLong(cell_ids[i]));
        PyList_SET_ITEM(mat_list, i, PyLong_FromLong(mat_ids[i]));
    }

    PyObject* error_list = NULL;
    if (detect_errors && errors) {
        error_list = as_buffers ? grid_array_from_owned_data(errors, nx * nz, NPY_UBYTE) : PyList_New(nx * nz);
        if (!as_buffers) for (int i = 0; i < nx * nz; i++) {
            PyList_SET_ITEM(error_list, i, PyLong_FromLong(errors[i]));
        }
    }
    PyObject* coverage_list = NULL;
    PyObject* secondary_list = NULL;
    PyObject* component_list = NULL;
    if (detect_errors && coverage) {
        coverage_list = as_buffers ? grid_array_from_owned_data(coverage, nx * nz, NPY_UBYTE) : PyList_New(nx * nz);
        secondary_list = as_buffers ? grid_array_from_owned_data(secondary_ids, nx * nz, NPY_INT) : PyList_New(nx * nz);
        if (!as_buffers) for (int i = 0; i < nx * nz; i++) {
            PyList_SET_ITEM(coverage_list, i, PyLong_FromLong(coverage[i]));
            PyList_SET_ITEM(secondary_list, i, PyLong_FromLong(secondary_ids[i]));
        }
        component_list = build_error_components(cell_ids, secondary_ids,
                                                coverage, nx, nz);
    }

    if (!as_buffers) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
    }

    PyObject* result = PyDict_New();
    PyDict_SetItemString(result, "cell_ids", cell_list);
    PyDict_SetItemString(result, "material_ids", mat_list);
    if (error_list) {
        PyDict_SetItemString(result, "errors", error_list);
    }
    if (coverage_list) {
        PyDict_SetItemString(result, "coverage", coverage_list);
    }
    if (secondary_list) {
        PyDict_SetItemString(result, "secondary_cell_ids", secondary_list);
    }
    if (component_list) {
        PyDict_SetItemString(result, "error_components", component_list);
    }
    if (error_lines_list) {
        PyDict_SetItemString(result, "error_lines", error_lines_list);
        Py_DECREF(error_lines_list);
    }
    PyDict_SetItemString(result, "nx", PyLong_FromLong(nx));
    PyDict_SetItemString(result, "nz", PyLong_FromLong(nz));
    PyDict_SetItemString(result, "x_min", PyFloat_FromDouble(x_min));
    PyDict_SetItemString(result, "x_max", PyFloat_FromDouble(x_max));
    PyDict_SetItemString(result, "z_min", PyFloat_FromDouble(z_min));
    PyDict_SetItemString(result, "z_max", PyFloat_FromDouble(z_max));

    return result;
}

static PyObject* AleaTHORSystem_find_cells_grid_x(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double x, y_min, y_max, z_min, z_max;
    int ny, nz;
    int universe_depth = -1;  /* Default: innermost cell */
    const char* error_mode = "none";
    int as_buffers = 0;
    int detect_errors = 0;
    int full_errors = 0;

    static char* kwlist[] = {"x", "y_min", "y_max", "z_min", "z_max", "ny", "nz",
                             "universe_depth", "error_mode", "_as_buffers", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "dddddii|izp", kwlist,
            &x, &y_min, &y_max, &z_min, &z_max, &ny, &nz,
            &universe_depth, &error_mode, &as_buffers)) return NULL;
    if (parse_grid_error_mode(error_mode, &detect_errors, &full_errors) < 0)
        return NULL;

    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }

    if (ny <= 0 || nz <= 0) {
        PyErr_SetString(PyExc_ValueError, "Grid dimensions must be positive");
        return NULL;
    }

    int* cell_ids = malloc(ny * nz * sizeof(int));
    int* mat_ids = malloc(ny * nz * sizeof(int));
    uint8_t* errors = detect_errors ? malloc(ny * nz * sizeof(uint8_t)) : NULL;
    uint8_t* coverage = detect_errors ? malloc(ny * nz * sizeof(uint8_t)) : NULL;
    int* secondary_ids = detect_errors ? malloc(ny * nz * sizeof(int)) : NULL;
    if (!cell_ids || !mat_ids || (detect_errors && (!errors || !coverage || !secondary_ids))) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        return PyErr_NoMemory();
    }

    alea_slice_view_t view;
    alea_slice_view_axis(&view, 0, x, y_min, y_max, z_min, z_max);
    int grid_rc;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    grid_rc = detect_errors
        ? alea_find_cells_grid_coverage(self->sys, &view, ny, nz,
                                        universe_depth,
                                        full_errors
                                            ? (ALEA_GRID_COVERAGE_EXACT | ALEA_GRID_SECONDARY_CELL_IDS)
                                            : ALEA_GRID_COVERAGE_FAST,
                                        cell_ids, mat_ids, secondary_ids,
                                        coverage, errors)
        : alea_find_cells_grid(self->sys, &view, ny, nz,
                               universe_depth, cell_ids, mat_ids, errors);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        return NULL;
    }
    if (grid_rc < 0) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
        PyErr_SetString(PyExc_RuntimeError, "Grid query failed");
        return NULL;
    }

    PyObject* error_lines_list = NULL;
    if (detect_errors && full_errors && coverage) {
        old_sigint = install_sigint();
        Py_BEGIN_ALLOW_THREADS
        alea_filter_grid_boundary_ambiguities(
            self->sys, &view, ny, nz, universe_depth,
            cell_ids, secondary_ids, coverage, errors, NULL);
        Py_END_ALLOW_THREADS
        if (restore_sigint(old_sigint)) {
            free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
            return NULL;
        }
    }
    if (detect_errors && full_errors && errors) {
        error_lines_list = compute_error_lines(self->sys, &view, ny, nz,
                                               universe_depth, cell_ids,
                                               secondary_ids, coverage,
                                               errors);
    }

    PyObject* cell_list = as_buffers ? grid_array_from_owned_data(cell_ids, ny * nz, NPY_INT) : PyList_New(ny * nz);
    PyObject* mat_list = as_buffers ? grid_array_from_owned_data(mat_ids, ny * nz, NPY_INT) : PyList_New(ny * nz);
    if (!as_buffers) for (int i = 0; i < ny * nz; i++) {
        PyList_SET_ITEM(cell_list, i, PyLong_FromLong(cell_ids[i]));
        PyList_SET_ITEM(mat_list, i, PyLong_FromLong(mat_ids[i]));
    }

    PyObject* error_list = NULL;
    if (detect_errors && errors) {
        error_list = as_buffers ? grid_array_from_owned_data(errors, ny * nz, NPY_UBYTE) : PyList_New(ny * nz);
        if (!as_buffers) for (int i = 0; i < ny * nz; i++) {
            PyList_SET_ITEM(error_list, i, PyLong_FromLong(errors[i]));
        }
    }
    PyObject* coverage_list = NULL;
    PyObject* secondary_list = NULL;
    PyObject* component_list = NULL;
    if (detect_errors && coverage) {
        coverage_list = as_buffers ? grid_array_from_owned_data(coverage, ny * nz, NPY_UBYTE) : PyList_New(ny * nz);
        secondary_list = as_buffers ? grid_array_from_owned_data(secondary_ids, ny * nz, NPY_INT) : PyList_New(ny * nz);
        if (!as_buffers) for (int i = 0; i < ny * nz; i++) {
            PyList_SET_ITEM(coverage_list, i, PyLong_FromLong(coverage[i]));
            PyList_SET_ITEM(secondary_list, i, PyLong_FromLong(secondary_ids[i]));
        }
        component_list = build_error_components(cell_ids, secondary_ids,
                                                coverage, ny, nz);
    }

    if (!as_buffers) {
        free(cell_ids); free(mat_ids); free(errors); free(coverage); free(secondary_ids);
    }

    PyObject* result = PyDict_New();
    PyDict_SetItemString(result, "cell_ids", cell_list);
    PyDict_SetItemString(result, "material_ids", mat_list);
    if (error_list) {
        PyDict_SetItemString(result, "errors", error_list);
    }
    if (coverage_list) {
        PyDict_SetItemString(result, "coverage", coverage_list);
    }
    if (secondary_list) {
        PyDict_SetItemString(result, "secondary_cell_ids", secondary_list);
    }
    if (component_list) {
        PyDict_SetItemString(result, "error_components", component_list);
    }
    if (error_lines_list) {
        PyDict_SetItemString(result, "error_lines", error_lines_list);
        Py_DECREF(error_lines_list);
    }
    PyDict_SetItemString(result, "ny", PyLong_FromLong(ny));
    PyDict_SetItemString(result, "nz", PyLong_FromLong(nz));
    PyDict_SetItemString(result, "y_min", PyFloat_FromDouble(y_min));
    PyDict_SetItemString(result, "y_max", PyFloat_FromDouble(y_max));
    PyDict_SetItemString(result, "z_min", PyFloat_FromDouble(z_min));
    PyDict_SetItemString(result, "z_max", PyFloat_FromDouble(z_max));

    return result;
}

/* Label positioning functions */

static PyObject* AleaTHORSystem_find_label_positions(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    PyObject* ids_obj;
    int width, height;
    int min_pixels = 100;

    static char* kwlist[] = {"ids", "width", "height", "min_pixels", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "Oii|i", kwlist,
            &ids_obj, &width, &height, &min_pixels)) return NULL;

    if (width <= 0 || height <= 0) {
        PyErr_SetString(PyExc_ValueError, "Width and height must be positive");
        return NULL;
    }

    int* ids = malloc(width * height * sizeof(int));
    if (!ids) return PyErr_NoMemory();
    if (copy_int_values(ids_obj, ids, (Py_ssize_t)width * height, "ids") < 0) {
        free(ids);
        return NULL;
    }

    /* Call C function */
    alea_label_position_t* labels = NULL;
    int count = 0;

    int rc = alea_find_label_positions(ids, width, height, min_pixels, &labels, &count);
    free(ids);

    if (rc != 0) {
        PyErr_SetString(PyExc_RuntimeError, "Label position computation failed");
        return NULL;
    }

    /* Build result list */
    PyObject* result = PyList_New(count);
    for (int i = 0; i < count; i++) {
        PyObject* label_dict = PyDict_New();
        PyDict_SetItemString(label_dict, "id", PyLong_FromLong(labels[i].id));
        PyDict_SetItemString(label_dict, "px", PyLong_FromLong(labels[i].px));
        PyDict_SetItemString(label_dict, "py", PyLong_FromLong(labels[i].py));
        PyDict_SetItemString(label_dict, "pixel_count", PyLong_FromLong(labels[i].pixel_count));
        PyList_SET_ITEM(result, i, label_dict);
    }

    free(labels);
    return result;
}

/* ============================================================================
 * AleaTHORSystem Methods - Grid Overlap Check
 * ============================================================================ */

static PyObject* AleaTHORSystem_check_grid_overlaps(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    PyObject* origin_obj, *normal_obj, *up_obj;
    double u_min, u_max, v_min, v_max;
    int nu, nv;
    int universe_depth = -1;
    PyObject* cell_ids_obj;
    PyObject* errors_obj;

    static char* kwlist[] = {"origin", "normal", "up", "u_min", "u_max", "v_min", "v_max",
                             "nu", "nv", "cell_ids", "errors", "universe_depth", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOddddiiOO|i", kwlist,
            &origin_obj, &normal_obj, &up_obj, &u_min, &u_max, &v_min, &v_max,
            &nu, &nv, &cell_ids_obj, &errors_obj, &universe_depth)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }

    double ox, oy, oz, nx, ny, nz, ux, uy, uz;
    if (!PyArg_ParseTuple(origin_obj, "ddd", &ox, &oy, &oz)) return NULL;
    if (!PyArg_ParseTuple(normal_obj, "ddd", &nx, &ny, &nz)) return NULL;
    if (!PyArg_ParseTuple(up_obj, "ddd", &ux, &uy, &uz)) return NULL;

    Py_ssize_t size = nu * nv;
    int* cell_ids = malloc(size * sizeof(int));
    uint8_t* errors = malloc(size * sizeof(uint8_t));
    if (!cell_ids || !errors) { free(cell_ids); free(errors); return PyErr_NoMemory(); }

    if (copy_int_values(cell_ids_obj, cell_ids, size, "cell_ids") < 0 ||
        copy_u8_values(errors_obj, errors, size, "errors") < 0) {
        free(cell_ids);
        free(errors);
        return NULL;
    }

    alea_slice_view_t view;
    alea_slice_view_init(&view, ox, oy, oz, nx, ny, nz, ux, uy, uz,
                              u_min, u_max, v_min, v_max);

    int rc = alea_check_grid_overlaps(self->sys, &view, nu, nv,
                                           universe_depth, cell_ids, errors);
    free(cell_ids);

    if (rc < 0) {
        free(errors);
        PyErr_SetString(PyExc_RuntimeError, "Overlap check failed");
        return NULL;
    }

    /* Return updated errors list */
    PyObject* result = PyList_New(size);
    for (Py_ssize_t i = 0; i < size; i++) {
        PyList_SET_ITEM(result, i, PyLong_FromLong(errors[i]));
    }
    free(errors);
    return result;
}

/* ============================================================================
 * AleaTHORSystem Methods - Surface Label Positions
 * ============================================================================ */

static PyObject* AleaTHORSystem_find_surface_label_positions(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    PyObject* origin_obj, *normal_obj, *up_obj;
    PyObject* boundary_ids_obj = Py_None;
    const char* boundary_by = "cell";
    double u_min, u_max, v_min, v_max;
    int width, height, margin = 20;

    static char* kwlist[] = {"origin", "normal", "up", "u_min", "u_max", "v_min", "v_max",
                             "width", "height", "margin", "boundary_ids", "boundary_by", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOddddii|iOs", kwlist,
            &origin_obj, &normal_obj, &up_obj, &u_min, &u_max, &v_min, &v_max,
            &width, &height, &margin, &boundary_ids_obj, &boundary_by)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (width <= 0 || height <= 0) {
        PyErr_SetString(PyExc_ValueError, "width and height must be positive");
        return NULL;
    }

    alea_slice_classify_point_fn classify;
    if (strcmp(boundary_by, "material") == 0) {
        classify = alea_slice_classify_material;
    } else if (strcmp(boundary_by, "cell") == 0) {
        classify = alea_slice_classify_cell;
    } else {
        PyErr_SetString(PyExc_ValueError, "boundary_by must be 'cell' or 'material'");
        return NULL;
    }

    double ox, oy, oz, nx, ny, nz, ux, uy, uz;
    if (!PyArg_ParseTuple(origin_obj, "ddd", &ox, &oy, &oz)) return NULL;
    if (!PyArg_ParseTuple(normal_obj, "ddd", &nx, &ny, &nz)) return NULL;
    if (!PyArg_ParseTuple(up_obj, "ddd", &ux, &uy, &uz)) return NULL;

    alea_slice_view_t view;
    alea_slice_view_init(&view, ox, oy, oz, nx, ny, nz, ux, uy, uz,
                              u_min, u_max, v_min, v_max);

    alea_label_position_t* labels = NULL;
    int count = 0;
    int rc;

    if (boundary_ids_obj == Py_None) {
        /* Unfiltered analytical-curve labels: no boundary grid to build a
         * provenance map from, so fall back to the curve-based API. */
        alea_slice_curves_t* curves = alea_get_slice_curves(self->sys, &view);
        if (!curves) {
            PyErr_SetString(PyExc_RuntimeError, alea_error());
            return NULL;
        }
        rc = alea_find_surface_label_positions_on_boundaries(
            curves, NULL, u_min, u_max, v_min, v_max,
            width, height, margin, &labels, &count);
        alea_slice_curves_free(curves);
    } else {
        /* Filtered labels: build a surface-boundary provenance map from the
         * caller's grid, using the classifier matching how that grid was
         * created, then place one label per attributed physical surface.
         * This is the fixed positioning path (mirrors mc_plotter.c). */
        Py_ssize_t size = (Py_ssize_t)width * height;
        int* boundary_ids = malloc((size_t)size * sizeof(int));
        if (!boundary_ids) return PyErr_NoMemory();
        if (copy_int_values(boundary_ids_obj, boundary_ids, size,
                            "boundary_ids") < 0) {
            free(boundary_ids);
            return NULL;
        }

        alea_slice_surface_boundary_map_t* boundary_map = NULL;
        rc = alea_slice_surface_boundary_map_create(
            self->sys, &view, width, height, boundary_ids,
            classify, NULL, &boundary_map);
        free(boundary_ids);
        if (rc == 0 && boundary_map) {
            rc = alea_find_surface_labels_on_boundary_map(
                boundary_map, margin, &labels, &count);
        } else if (rc == 0) {
            rc = -1;
        }
        alea_slice_surface_boundary_map_free(boundary_map);
    }

    if (rc < 0) {
        PyErr_SetString(PyExc_RuntimeError, "Surface label position computation failed");
        return NULL;
    }

    PyObject* result = PyList_New(count);
    for (int i = 0; i < count; i++) {
        PyObject* d = PyDict_New();
        PyDict_SetItemString(d, "id", PyLong_FromLong(labels[i].id));
        PyDict_SetItemString(d, "px", PyLong_FromLong(labels[i].px));
        PyDict_SetItemString(d, "py", PyLong_FromLong(labels[i].py));
        PyList_SET_ITEM(result, i, d);
    }
    free(labels);
    return result;
}
