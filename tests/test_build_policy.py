# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Exercise source-build command propagation without compiling the engine."""
import json
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

import pytest

setuptools = pytest.importorskip("setuptools")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("portable", ["0", "1"])
@pytest.mark.parametrize("mpi", ["0", "1"])
def test_native_build_options(monkeypatch, portable, mpi):
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("PORTABLE", portable)
    monkeypatch.setenv("USE_MPI", mpi)
    monkeypatch.setenv("CC", "clang")
    monkeypatch.setenv("MPICC", "cluster-mpicc")
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: None)
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    config = runpy.run_path(str(ROOT / "setup.py"))
    calls.clear()  # get_extension probes MPI flags while configuring setup.
    command = config["BuildExtWithLibrary"](setuptools.Distribution())
    command._build_c_library()
    assert [args[-1] for args, _ in calls] == (
        ["clean", "full", "cluster"] if mpi == "1" else ["clean", "full"])
    for args, kwargs in calls:
        assert f"PORTABLE={portable}" in args
        assert "CC=clang" in args
        assert kwargs["env"]["CC"] == "clang"
    if mpi == "1":
        assert "USE_MPI=1" in calls[-1][0]
        assert "MPICC=cluster-mpicc" in calls[-1][0]
        extension = config["get_extension"]()
        assert "-DPYALEA_USE_MPI=1" in extension.extra_compile_args
        assert any(arg.endswith("libalea_cluster.a") for arg in extension.extra_link_args)


def test_sdist_provenance_does_not_need_git(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_MPI", "0")
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: None)
    config = runpy.run_path(str(ROOT / "setup.py"))
    info = {"libalea_commit": "a" * 40}
    (tmp_path / "_native_source.json").write_text(json.dumps(info))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Git invoked in sdist"))
    assert config["native_source_info"](tmp_path) == info


def test_compilation_failure_stops_installation(monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("USE_MPI", "0")
    monkeypatch.setenv("PORTABLE", "0")
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: None)
    config = runpy.run_path(str(ROOT / "setup.py"))
    calls = []

    def run(args, **kwargs):
        calls.append(args[-1])
        return SimpleNamespace(returncode=int(args[-1] == "full"),
                               stdout="", stderr="compiler failed")

    monkeypatch.setattr(subprocess, "run", run)
    command = config["BuildExtWithLibrary"](setuptools.Distribution())
    with pytest.raises(RuntimeError, match="compiler failed"):
        command._build_c_library()
    assert calls == ["clean", "full"]
