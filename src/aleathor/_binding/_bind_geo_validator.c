// SPDX-FileCopyrightText: 2026 Giovanni MARIANO
//
// SPDX-License-Identifier: MPL-2.0

/* This file is part of aleathor_binding.c — do NOT compile separately.
 * It is #included from aleathor_binding.c to keep a single translation unit.
 *
 * Contents: Transport-style geometry validator bindings.
 *           Mirrors csrc/libalea/src/lua_bind/lua_geo_validator.c and exposes
 *           validate_geometry / validate_geometry_ray / validate_geometry_slice
 *           returning plain dicts (no Matplotlib / JSON-serializable).
 */

#include "alea_geo_validator.h"

/* ============================================================================
 * Option parsing
 * ============================================================================ */

/* Read a long-valued dict entry into *out. Returns -1 on conversion error. */
static int geom_opt_long(PyObject* opts, const char* key, long* out) {
    PyObject* item = PyDict_GetItemString(opts, key); /* borrowed */
    if (!item || item == Py_None) return 0;
    long v = PyLong_AsLong(item);
    if (v == -1 && PyErr_Occurred()) {
        PyErr_Format(PyExc_TypeError, "validator option '%s' must be an int", key);
        return -1;
    }
    *out = v;
    return 0;
}

static int geom_opt_double(PyObject* opts, const char* key, double* out) {
    PyObject* item = PyDict_GetItemString(opts, key); /* borrowed */
    if (!item || item == Py_None) return 0;
    double v = PyFloat_AsDouble(item);
    if (v == -1.0 && PyErr_Occurred()) {
        PyErr_Format(PyExc_TypeError, "validator option '%s' must be a number", key);
        return -1;
    }
    *out = v;
    return 0;
}

/* Set/clear a flag bit from a boolean dict entry. */
static void geom_opt_flag(PyObject* opts, const char* key, unsigned* flags, unsigned bit) {
    PyObject* item = PyDict_GetItemString(opts, key); /* borrowed */
    if (!item || item == Py_None) return;
    if (PyObject_IsTrue(item)) *flags |= bit;
    else                       *flags &= ~bit;
}

/* Fill options from a Python dict (may be NULL/None for defaults).
 * Returns 0 on success, -1 with a Python exception set on failure. */
static int parse_validator_options(PyObject* opts, alea_geom_validator_options_t* o) {
    alea_geom_validator_options_init(o);
    if (!opts || opts == Py_None) return 0;
    if (!PyDict_Check(opts)) {
        PyErr_SetString(PyExc_TypeError, "options must be a dict or None");
        return -1;
    }

    long lv;
    lv = o->ray_count;       if (geom_opt_long(opts, "ray_count", &lv) < 0) return -1; o->ray_count = (int)lv;
    lv = o->universe_depth;  if (geom_opt_long(opts, "universe_depth", &lv) < 0) return -1; o->universe_depth = (int)lv;
    lv = (long)o->seed;          if (geom_opt_long(opts, "seed", &lv) < 0) return -1; o->seed = (uint64_t)lv;
    lv = (long)o->max_errors;    if (geom_opt_long(opts, "max_errors", &lv) < 0) return -1; o->max_errors = (size_t)lv;
    lv = (long)o->max_crossings; if (geom_opt_long(opts, "max_crossings", &lv) < 0) return -1; o->max_crossings = (size_t)lv;

    if (geom_opt_double(opts, "sample_offset", &o->sample_offset) < 0) return -1;
    if (geom_opt_double(opts, "t_max", &o->t_max) < 0) return -1;

    geom_opt_flag(opts, "strict", &o->flags, ALEA_GEOM_VALIDATE_STRICT_ADJACENCY);
    geom_opt_flag(opts, "allow_exterior_void", &o->flags, ALEA_GEOM_VALIDATE_ALLOW_EXTERIOR_VOID);
    geom_opt_flag(opts, "hierarchical", &o->flags, ALEA_GEOM_VALIDATE_HIERARCHICAL);
    return 0;
}

/* ============================================================================
 * Result marshalling
 * ============================================================================ */

static PyObject* geom_vec3(const double v[3]) {
    return Py_BuildValue("(ddd)", v[0], v[1], v[2]);
}

/* Decode the event-flags bitfield into a list of set flag names. */
static PyObject* geom_flag_names(uint32_t flags) {
    static const struct { unsigned bit; const char* name; } table[] = {
        {ALEA_GEOM_EVENT_INITIAL_POINT,           "initial_point"},
        {ALEA_GEOM_EVENT_PREVIOUS_NO_SURFACE,     "previous_no_surface"},
        {ALEA_GEOM_EVENT_MISSING_ADJACENCY,       "missing_adjacency"},
        {ALEA_GEOM_EVENT_EXTERIOR_ALLOWED,        "exterior_allowed"},
        {ALEA_GEOM_EVENT_COINCIDENT_SURFACES,     "coincident_surfaces"},
        {ALEA_GEOM_EVENT_TRUNCATED_COVERAGE,      "truncated_coverage"},
        {ALEA_GEOM_EVENT_FOUND_WITHOUT_ADJACENCY, "found_without_adjacency"},
    };
    PyObject* names = PyList_New(0);
    if (!names) return NULL;
    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
        if (flags & table[i].bit) {
            PyObject* s = PyUnicode_FromString(table[i].name);
            if (!s || PyList_Append(names, s) < 0) { Py_XDECREF(s); Py_DECREF(names); return NULL; }
            Py_DECREF(s);
        }
    }
    return names;
}

static const char* geom_source_name(alea_geom_event_source_t source) {
    switch (source) {
        case ALEA_GEOM_EVENT_SOURCE_RAY:           return "ray";
        case ALEA_GEOM_EVENT_SOURCE_SLICE_CURVE:   return "slice_curve";
        case ALEA_GEOM_EVENT_SOURCE_INITIAL_POINT: return "initial_point";
        default:                                   return "unknown";
    }
}

/* Set a dict item to a new reference, decrementing the value afterwards.
 * Returns 0 on success, -1 on failure (caller should DECREF the dict). */
static int dict_set_new(PyObject* d, const char* key, PyObject* value) {
    if (!value) return -1;
    int rc = PyDict_SetItemString(d, key, value);
    Py_DECREF(value);
    return rc;
}

static PyObject* build_error_dict(const alea_geom_error_t* e) {
    PyObject* flag_names = geom_flag_names(e->flags);
    if (!flag_names) return NULL;
    PyObject* d = Py_BuildValue(
        "{s:s,s:i,s:s,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:N,s:N,s:N,s:d,s:d,s:I,s:N,s:k,s:N}",
        "type", alea_geom_error_type_name(e->type),
        "type_id", (int)e->type,
        "source", geom_source_name(e->source),
        "source_id", (int)e->source,
        "previous_cell_id", e->previous_cell_id,
        "found_cell_id", e->found_cell_id,
        "expected_neighbor_cell_id", e->expected_neighbor_cell_id,
        "secondary_cell_id", e->secondary_cell_id,
        "found_cell_count", e->found_cell_count,
        "surface_id", e->surface_id,
        "universe_id", e->universe_id,
        "universe_depth", e->universe_depth,
        "crossing_point", geom_vec3(e->crossing_point),
        "sample_point", geom_vec3(e->sample_point),
        "direction", geom_vec3(e->direction),
        "t", e->t,
        "offset", e->offset,
        "component_index", (unsigned)e->component_index,
        "uv", Py_BuildValue("(dd)", e->uv[0], e->uv[1]),
        "flags", (unsigned long)e->flags,
        "flag_names", flag_names);
    if (!d) return NULL;

    /* Sentinel fields surface as None rather than huge magic numbers. */
    PyObject* curve_index = (e->curve_index == (size_t)SIZE_MAX)
        ? (Py_INCREF(Py_None), Py_None)
        : PyLong_FromSize_t(e->curve_index);
    if (dict_set_new(d, "curve_index", curve_index) < 0) { Py_DECREF(d); return NULL; }

    PyObject* primitive_id = (e->primitive_id == ALEA_PRIMITIVE_ID_INVALID)
        ? (Py_INCREF(Py_None), Py_None)
        : PyLong_FromUnsignedLong(e->primitive_id);
    if (dict_set_new(d, "primitive_id", primitive_id) < 0) { Py_DECREF(d); return NULL; }

    return d;
}

/* Convert a populated C result into the documented dict, then free nothing
 * (caller owns the C result). Returns a new reference or NULL on error. */
static PyObject* build_result_dict(const alea_geom_validator_result_t* r) {
    size_t n = alea_geom_validator_error_count(r);
    PyObject* errors = PyList_New(n);
    if (!errors) return NULL;
    for (size_t i = 0; i < n; i++) {
        alea_geom_error_t e;
        if (alea_geom_validator_error_get(r, i, &e) != 0) {
            Py_DECREF(errors);
            PyErr_SetString(PyExc_RuntimeError, "failed to read validator error");
            return NULL;
        }
        PyObject* item = build_error_dict(&e);
        if (!item) { Py_DECREF(errors); return NULL; }
        PyList_SET_ITEM(errors, i, item); /* steals ref */
    }
    return Py_BuildValue(
        "{s:N,s:k,s:k,s:k,s:k,s:O}",
        "errors", errors,
        "crossings_checked", (unsigned long)r->crossings_checked,
        "adjacency_hits", (unsigned long)r->adjacency_hits,
        "exact_queries", (unsigned long)r->exact_queries,
        "ambiguous_crossings", (unsigned long)r->ambiguous_crossings,
        "truncated", r->truncated ? Py_True : Py_False);
}

/* ============================================================================
 * AleaTHORSystem Methods - Geometry Validator
 * ============================================================================ */

static PyObject* AleaTHORSystem_validate_geometry(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    PyObject* opts = NULL;
    static char* kwlist[] = {"options", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|O", kwlist, &opts)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (ensure_query_acceleration(self) < 0) return NULL;

    alea_geom_validator_options_t options;
    if (parse_validator_options(opts, &options) < 0) return NULL;

    alea_geom_validator_result_t result;
    alea_geom_validator_result_init(&result);

    int rc;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    rc = alea_validate_geometry(self->sys, &options, &result);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) { alea_geom_validator_result_free(&result); return NULL; }

    if (rc != 0) {
        alea_geom_validator_result_free(&result);
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    PyObject* out = build_result_dict(&result);
    alea_geom_validator_result_free(&result);
    return out;
}

static PyObject* AleaTHORSystem_validate_geometry_ray(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    double ox, oy, oz, dx, dy, dz, t_max = 0.0;
    PyObject* opts = NULL;
    static char* kwlist[] = {"ox", "oy", "oz", "dx", "dy", "dz", "t_max", "options", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "dddddd|dO", kwlist,
                                     &ox, &oy, &oz, &dx, &dy, &dz, &t_max, &opts)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (ensure_query_acceleration(self) < 0) return NULL;

    alea_geom_validator_options_t options;
    if (parse_validator_options(opts, &options) < 0) return NULL;

    alea_geom_validator_result_t result;
    alea_geom_validator_result_init(&result);

    int rc;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    rc = alea_validate_geometry_ray(self->sys, &options, ox, oy, oz, dx, dy, dz, t_max, &result);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) { alea_geom_validator_result_free(&result); return NULL; }

    if (rc != 0) {
        alea_geom_validator_result_free(&result);
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    PyObject* out = build_result_dict(&result);
    alea_geom_validator_result_free(&result);
    return out;
}

static PyObject* AleaTHORSystem_validate_geometry_slice(AleaTHORSystemObject* self, PyObject* args, PyObject* kwds) {
    PyObject *origin_obj, *normal_obj, *up_obj;
    double u_min, u_max, v_min, v_max;
    PyObject* opts = NULL;
    static char* kwlist[] = {"origin", "normal", "up", "u_min", "u_max", "v_min", "v_max", "options", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOdddd|O", kwlist,
            &origin_obj, &normal_obj, &up_obj, &u_min, &u_max, &v_min, &v_max, &opts)) return NULL;
    if (!self->sys) { PyErr_SetString(PyExc_RuntimeError, "System not initialized"); return NULL; }
    if (ensure_query_acceleration(self) < 0) return NULL;

    double ox, oy, oz, nx, ny, nz, ux, uy, uz;
    if (!PyArg_ParseTuple(origin_obj, "ddd", &ox, &oy, &oz)) {
        PyErr_SetString(PyExc_TypeError, "origin must be (x, y, z) tuple"); return NULL;
    }
    if (!PyArg_ParseTuple(normal_obj, "ddd", &nx, &ny, &nz)) {
        PyErr_SetString(PyExc_TypeError, "normal must be (nx, ny, nz) tuple"); return NULL;
    }
    if (!PyArg_ParseTuple(up_obj, "ddd", &ux, &uy, &uz)) {
        PyErr_SetString(PyExc_TypeError, "up must be (ux, uy, uz) tuple"); return NULL;
    }

    alea_slice_view_t view;
    alea_slice_view_init(&view, ox, oy, oz, nx, ny, nz, ux, uy, uz, u_min, u_max, v_min, v_max);

    alea_geom_validator_options_t options;
    if (parse_validator_options(opts, &options) < 0) return NULL;

    /* The validator now consumes caller-provided slice curves so it can carry
     * curve_index/t/uv provenance back in each event. */
    alea_slice_curves_t* curves = alea_get_slice_curves(self->sys, &view);

    alea_geom_validator_result_t result;
    alea_geom_validator_result_init(&result);

    int rc = 0;
    if (curves) {
        sighandler_func old_sigint = install_sigint();
        Py_BEGIN_ALLOW_THREADS
        rc = alea_validate_geometry_slice(self->sys, &view, curves, &options, &result);
        Py_END_ALLOW_THREADS
        if (restore_sigint(old_sigint)) {
            alea_slice_curves_free(curves);
            alea_geom_validator_result_free(&result);
            return NULL;
        }
        alea_slice_curves_free(curves);
    }
    /* No curves: no boundaries on this plane, nothing to validate (empty result). */

    if (rc != 0) {
        alea_geom_validator_result_free(&result);
        PyErr_SetString(PyExc_RuntimeError, alea_error());
        return NULL;
    }

    PyObject* out = build_result_dict(&result);
    alea_geom_validator_result_free(&result);
    return out;
}
