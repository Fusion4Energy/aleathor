// SPDX-FileCopyrightText: 2026 F4E
//
// SPDX-License-Identifier: EUPL-1.2

/* This file is included from aleathor_binding.c.  It deliberately wraps the
 * native tile renderer as one C call: invoking scalar Python ray queries for
 * every image pixel would make call-boundary overhead dominate rendering. */

static int render_parse_vec3(PyObject* object, const char* name, double out[3]) {
    if (!object || object == Py_None) return 0;
    PyObject* sequence = PySequence_Fast(object, name);
    if (!sequence) return -1;
    if (PySequence_Fast_GET_SIZE(sequence) != 3) {
        Py_DECREF(sequence);
        PyErr_Format(PyExc_ValueError, "%s must contain exactly three values", name);
        return -1;
    }
    for (Py_ssize_t i = 0; i < 3; ++i) {
        out[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(sequence, i));
        if (PyErr_Occurred()) {
            Py_DECREF(sequence);
            return -1;
        }
    }
    Py_DECREF(sequence);
    return 1;
}

static int render_dict_add_array_copy(PyObject* dictionary, const char* key,
                                      const void* values, int ndim,
                                      const npy_intp* dimensions, int typenum) {
    PyArrayObject* array = (PyArrayObject*)PyArray_SimpleNew(ndim, dimensions, typenum);
    if (!array) return -1;
    if (values) memcpy(PyArray_DATA(array), values, PyArray_NBYTES(array));
    int rc = PyDict_SetItemString(dictionary, key, (PyObject*)array);
    Py_DECREF(array);
    return rc;
}

static int render_color_mode(const char* value, render_color_mode_t* out) {
    if (strcmp(value, "material") == 0) *out = RENDER_COLOR_MATERIAL;
    else if (strcmp(value, "cell") == 0) *out = RENDER_COLOR_CELL;
    else if (strcmp(value, "universe") == 0) *out = RENDER_COLOR_UNIVERSE;
    else if (strcmp(value, "density") == 0) *out = RENDER_COLOR_DENSITY;
    else {
        PyErr_SetString(PyExc_ValueError,
                        "color_by must be 'material', 'cell', 'universe', or 'density'");
        return -1;
    }
    return 0;
}

static int render_mode(const char* value, render_mode_t* out) {
    if (strcmp(value, "solid") == 0) *out = RENDER_MODE_SOLID;
    else if (strcmp(value, "xray") == 0) *out = RENDER_MODE_XRAY;
    else if (strcmp(value, "depth") == 0) *out = RENDER_MODE_DEPTH;
    else if (strcmp(value, "cell_id") == 0) *out = RENDER_MODE_CELLID;
    else if (strcmp(value, "material_id") == 0) *out = RENDER_MODE_MATID;
    else {
        PyErr_SetString(PyExc_ValueError,
                        "mode must be 'solid', 'xray', 'depth', 'cell_id', or 'material_id'");
        return -1;
    }
    return 0;
}

static PyObject* AleaTHORSystem_render_3d(AleaTHORSystemObject* self,
                                           PyObject* args, PyObject* kwds) {
    int width = 800, height = 600, shadows = 1, edges = 0, aa_samples = 1;
    int universe_depth = -1, auxiliary = 0;
    double fov = RENDER_DEFAULT_FOV, ortho_height = 0.0;
    const char* color_by = "material";
    const char* mode = "solid";
    PyObject *eye = NULL, *target = NULL, *up = NULL, *background = NULL;
    static char* kwlist[] = {
        "width", "height", "eye", "target", "up", "fov", "ortho_height",
        "color_by", "mode", "background", "shadows", "edges", "aa_samples",
        "universe_depth", "auxiliary", NULL
    };
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|iiOOOddssOppiip", kwlist,
                                     &width, &height, &eye, &target, &up, &fov,
                                     &ortho_height, &color_by, &mode, &background,
                                     &shadows, &edges, &aa_samples, &universe_depth,
                                     &auxiliary))
        return NULL;
    if (!self->sys) {
        PyErr_SetString(PyExc_RuntimeError, "System not initialized");
        return NULL;
    }
    if (width < 1 || height < 1 || aa_samples < 1 || aa_samples > RENDER_MAX_AA) {
        PyErr_Format(PyExc_ValueError, "width and height must be positive; aa_samples must be in [1, %d]",
                     RENDER_MAX_AA);
        return NULL;
    }
    if (ensure_query_acceleration(self) < 0) return NULL;

    render_config_t config;
    render_config_init(&config);
    config.width = width;
    config.height = height;
    config.fov = fov;
    config.ortho_height = ortho_height;
    config.shadows = shadows;
    config.edges = edges;
    config.aa_samples = aa_samples;
    config.universe_depth = universe_depth;
    config.aux_output = auxiliary;
    if (render_color_mode(color_by, &config.color_mode) != 0 ||
        render_mode(mode, &config.render_mode) != 0)
        goto failed_config;

    int present = render_parse_vec3(eye, "eye", config.eye);
    if (present < 0) goto failed_config;
    config.eye_set = present;
    present = render_parse_vec3(target, "target", config.target);
    if (present < 0) goto failed_config;
    config.target_set = present;
    /* Background is stored as float by libalea; parse it through a temporary
     * double triple to avoid writing doubles into the float buffer. */
    if (render_parse_vec3(up, "up", config.up) < 0) goto failed_config;
    if (background && background != Py_None) {
        double rgb[3];
        if (render_parse_vec3(background, "background", rgb) < 0) goto failed_config;
        for (int i = 0; i < 3; ++i) config.background[i] = (float)rgb[i];
    }

    render_camera_t camera;
    render_framebuffer_t* framebuffer = render_framebuffer_create(width, height, auxiliary);
    if (!framebuffer) {
        PyErr_SetString(PyExc_MemoryError, "failed to allocate 3D render framebuffer");
        goto failed_config;
    }
    int rc;
    sighandler_func old_sigint = install_sigint();
    Py_BEGIN_ALLOW_THREADS
    rc = render_camera_setup(&camera, &config, self->sys);
    if (rc == 0) rc = render_scene(self->sys, &config, &camera, framebuffer);
    Py_END_ALLOW_THREADS
    if (restore_sigint(old_sigint)) goto failed;
    if (rc != 0) {
        const char* detail = alea_error();
        PyErr_Format(PyExc_RuntimeError, "3D render failed: %s",
                     detail ? detail : "unknown libalea error");
        goto failed;
    }

    npy_intp image_dims[3] = {height, width, 3};
    npy_intp plane_dims[2] = {height, width};
    size_t pixels = (size_t)width * (size_t)height;
    uint8_t* rgb = malloc(pixels * 3);
    if (!rgb) { PyErr_NoMemory(); goto failed; }
    render_tonemap(framebuffer, rgb);
    PyObject* out = PyDict_New();
    if (!out) { free(rgb); goto failed; }
    if (render_dict_add_array_copy(out, "rgb", rgb, 3, image_dims, NPY_UINT8) != 0) {
        free(rgb); Py_DECREF(out); goto failed;
    }
    free(rgb);
    if (auxiliary &&
        (render_dict_add_array_copy(out, "depth", framebuffer->depth, 2, plane_dims, NPY_FLOAT) != 0 ||
         render_dict_add_array_copy(out, "cell_ids", framebuffer->cell_id, 2, plane_dims, NPY_INT) != 0 ||
         render_dict_add_array_copy(out, "material_ids", framebuffer->material_id, 2, plane_dims, NPY_INT) != 0 ||
         render_dict_add_array_copy(out, "normals", framebuffer->normal, 3, image_dims, NPY_FLOAT) != 0)) {
        Py_DECREF(out);
        goto failed;
    }
    render_framebuffer_free(framebuffer);
    render_config_free(&config);
    return out;

failed:
    render_framebuffer_free(framebuffer);
failed_config:
    render_config_free(&config);
    return NULL;
}
