# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2
"""Optional MPI cluster operations. Run the same script on all participating ranks."""

from __future__ import annotations

from pathlib import Path
import math
import operator
from typing import Optional

import pyalea._alea as _alea

from .io import read_mcnp_string, read_openmc_string
from .model import Model, ValidationResult


def is_available() -> bool:
    """Whether this installation was compiled with USE_MPI=1."""
    return hasattr(_alea, "cluster_initialize")


def _require_mpi() -> None:
    if not is_available():
        raise RuntimeError("aleathor was built without MPI; rebuild with USE_MPI=1")


def initialize() -> None:
    """Initialize or attach to MPI on the calling thread."""
    _require_mpi()
    _alea.cluster_initialize()


def finalize() -> None:
    """Finalize a runtime owned by libalea after closing the session."""
    _require_mpi()
    _alea.cluster_finalize()


class ClusterSession:
    """A collective group context; every group member enters and closes it."""

    def __init__(self, comm=None):
        _require_mpi()
        if comm is None:
            handle = None
        else:
            from mpi4py import MPI
            if not isinstance(comm, MPI.Comm) or comm == MPI.COMM_NULL:
                raise ValueError("comm must be a live mpi4py intracommunicator")
            handle = comm.py2f()
        self._native = _alea.cluster_create(handle)

    @property
    def rank(self) -> int:
        return self._native.rank

    @property
    def size(self) -> int:
        return self._native.size

    @property
    def is_root(self) -> bool:
        return self.rank == 0

    def close(self) -> None:
        """Close collectively on all members of the communicator."""
        self._native.close()

    def __enter__(self) -> "ClusterSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _agree_preparation(self, error: Optional[Exception]) -> None:
        status = self._native.agree(error is not None)
        if status:
            if error is not None:
                raise error
            raise RuntimeError("a cluster rank could not prepare the operation")

    def _load(self, path, mcnp: bool) -> Model:
        error = None
        resolved = None
        try:
            if self.is_root:
                resolved = str(Path(path).resolve())
        except Exception as caught:
            error = caught
        self._agree_preparation(error)
        data = self._native.read(int(mcnp), resolved)
        model = None
        error = None
        try:
            text = data.decode("utf-8")
            model = read_mcnp_string(text) if mcnp else read_openmc_string(text)
        except Exception as caught:
            error = caught
        self._agree_preparation(error)
        return model

    def read_mcnp(self, path) -> Model:
        """Read on group root, distribute the expanded input, parse on every rank."""
        return self._load(path, True)

    def read_openmc(self, path) -> Model:
        """Read geometry XML on group root and parse on every rank."""
        return self._load(path, False)

    def estimate_volumes(self, model: Model, *, max_rays: int = 100000,
                         seed: int = 42, workers: int = 0,
                         batch_size: int = 10000,
                         target_rel_error: float = 0.0,
                         center=None, radius=None) -> dict:
        """Estimate path volumes collectively; results are available on every rank.

        ``radius`` selects an explicit sampling sphere around ``center``.
        Without a radius, libalea derives the sampling sphere from the model.
        The explicit sphere must contain every finite instance being estimated.
        """
        error = None
        try:
            if not isinstance(model, Model):
                raise TypeError("model must be a Model")
            max_rays = operator.index(max_rays)
            seed = operator.index(seed)
            workers = operator.index(workers)
            batch_size = operator.index(batch_size)
            target_rel_error = float(target_rel_error)
            if max_rays <= 0 or seed < 0 or workers < 0 or batch_size < 0:
                raise ValueError("max_rays must be positive; other integer options cannot be negative")
            if any(value >= 2**64 for value in (max_rays, seed, workers, batch_size)):
                raise OverflowError("cluster integer option exceeds 64-bit range")
            if not math.isfinite(target_rel_error) or not (0 <= target_rel_error <= 1):
                raise ValueError("target_rel_error must be in [0, 1]")
            if radius is None:
                if center is not None:
                    raise ValueError("center requires radius")
                center = (0.0, 0.0, 0.0)
                radius = 0.0
            else:
                radius = float(radius)
                if not math.isfinite(radius) or radius <= 0:
                    raise ValueError("radius must be finite and positive")
                center = (0.0, 0.0, 0.0) if center is None else tuple(center)
                if len(center) != 3:
                    raise ValueError("center must have three coordinates")
                center = tuple(float(value) for value in center)
                if not all(math.isfinite(value) for value in center):
                    raise ValueError("center coordinates must be finite")
            model._ensure_query_caches()
        except Exception as caught:
            error = caught
        self._agree_preparation(error)
        return self._native.estimate_volumes(
            model._sys, max_rays, seed, workers, batch_size, target_rel_error,
            *center, radius)

    def render_3d(self, model: Model, *, width: int = 800,
                  height: int = 600, eye=None, target=None, up=None,
                  custom_colors=None):
        """Render collectively; return an RGB image dict on root and None elsewhere."""
        error = None
        try:
            if not isinstance(model, Model):
                raise TypeError("model must be a Model")
            width = operator.index(width)
            height = operator.index(height)
            if width <= 0 or height <= 0:
                raise ValueError("width and height must be positive")
            if width >= 2**31 or height >= 2**31:
                raise OverflowError("render dimensions exceed C int range")
            model._ensure_query_caches()
            if custom_colors is None:
                from .colors import model_color_mapper
                identifiers = sorted(material.id for material in model.materials
                                     if material.id > 0)
                if identifiers:
                    custom_colors = model_color_mapper(model).native_colors(
                        "material", identifiers)
        except Exception as caught:
            error = caught
        self._agree_preparation(error)
        return self._native.render_3d(
            model._sys, width, height, eye, target, up, custom_colors)

    def validate_geometry(self, model: Model, *, ray_count: int = 10000,
                          seed: int = 0, universe_depth: int = -1,
                          strict: bool = True, allow_exterior_void: bool = False,
                          max_errors: int = 10000,
                          max_samples_per_signature: int = 4,
                          max_crossings: int = 0, sample_offset: float = 0.0,
                          t_max: float = 0.0, domain_bounds=None):
        """Validate collectively; return ValidationResult on root and None elsewhere."""
        error = None
        options = None
        try:
            if not isinstance(model, Model):
                raise TypeError("model must be a Model")
            model._ensure_query_caches()
            options = model.analysis._validator_options(
                ray_count=ray_count, seed=seed, universe_depth=universe_depth,
                strict=strict, allow_exterior_void=allow_exterior_void,
                max_errors=max_errors,
                max_samples_per_signature=max_samples_per_signature,
                max_crossings=max_crossings, sample_offset=sample_offset,
                t_max=t_max, domain_bounds=domain_bounds)
        except Exception as caught:
            error = caught
        self._agree_preparation(error)
        raw = self._native.validate_geometry(model._sys, options)
        return ValidationResult(raw) if self.is_root else None
