# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Keep the maintained notebook manifest and runnable sources in sync."""

import importlib.util
import json
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts/check_notebook_examples.py").is_file():
    pytest.skip("Notebook checks require the repository checkout", allow_module_level=True)
spec = importlib.util.spec_from_file_location(
    "check_notebook_examples", ROOT / "scripts/check_notebook_examples.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


@pytest.mark.parametrize("invalid_source", [False, True])
def test_skip_nuclear_execution_keeps_static_checks(monkeypatch, capsys, invalid_source):
    import sys

    paths = [ROOT / "examples" / name for name in (
        "01_getting_started.ipynb", *sorted(checker.NUCLEAR_NOTEBOOKS))]
    checked = []
    executed = []
    def static_errors(path):
        checked.append(path)
        return ["invalid notebook source"] if invalid_source and path == paths[-1] else []
    monkeypatch.setattr(checker, "notebooks", lambda: paths)
    monkeypatch.setattr(checker, "static_errors", static_errors)
    monkeypatch.setattr(checker, "execute", lambda path, *_: executed.append(path) or [])
    monkeypatch.setattr(sys, "argv", ["checker", "--execute", "--skip-nuclear-execution"])
    assert checker.main() == invalid_source
    assert checked == paths
    assert executed == paths[:1]
    assert "SKIP execution" in capsys.readouterr().out


@pytest.mark.parametrize("source", [[], [" \n"], ["print('example')\n"]])
@pytest.mark.parametrize("executed", [False, True])
def test_static_checks_allow_optional_outputs_and_blank_cells(tmp_path, source, executed):
    path = tmp_path / "executed.ipynb"
    cell = {
        "cell_type": "code", "source": source,
        "execution_count": 3 if executed else None,
        "outputs": ([{"output_type": "stream", "name": "stdout", "text": "example\n"}]
                    if executed else []),
        "metadata": {},
    }
    notebook = {"nbformat": 4, "cells": [cell]}
    path.write_text(json.dumps(notebook), encoding="utf-8")
    saved = path.read_bytes()
    assert checker.static_errors(path) == []
    assert path.read_bytes() == saved

    cell["source"] = ["print(\n"]
    path.write_text(json.dumps(notebook), encoding="utf-8")
    errors = checker.static_errors(path)
    assert len(errors) == 1
    assert "cell 0" in errors[0]
    assert "line 1" in errors[0]


def test_clean_notebook_preserves_lesson_and_is_idempotent(tmp_path):
    path = tmp_path / "example.ipynb"
    lesson = {"cell_type": "markdown", "source": ["# Keep this lesson"],
              "metadata": {"tags": ["intro"]}}
    source = ["print('example')\n"]
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3"}, "widgets": {"state": {}}},
        "cells": [lesson, {
            "cell_type": "code", "source": source, "execution_count": 3,
            "outputs": [{"output_type": "stream", "text": "example"}],
            "metadata": {"tags": ["example"], "execution": {"started": "yesterday"}},
        }, {"cell_type": "code", "source": [" \n"], "metadata": {},
            "execution_count": None, "outputs": []}],
    }
    path.write_text(json.dumps(notebook), encoding="utf-8")
    assert checker.clean_notebook(path)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["cells"][0] == lesson
    assert len(result["cells"]) == 2
    assert result["cells"][1]["source"] == source
    assert result["cells"][1]["metadata"] == {"tags": ["example"]}
    assert result["metadata"] == {"kernelspec": {"name": "python3"}}
    assert checker.static_errors(path) == []
    cleaned = path.read_bytes()
    assert not checker.clean_notebook(path)
    assert path.read_bytes() == cleaned


@pytest.mark.parametrize("name", checker.MAINTAINED_NOTEBOOKS)
def test_maintained_notebook_contract(name):
    path = ROOT / "examples" / name
    assert path.is_file(), f"Missing maintained notebook: {name}"
    assert checker.static_errors(path) == []
    readme = (ROOT / "examples/README.md").read_text(encoding="utf-8")
    assert f"`{name}`" in readme


@pytest.mark.parametrize("name", checker.MAINTAINED_NOTEBOOKS)
def test_notebook_relative_links_resolve(name):
    path = ROOT / "examples" / name
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        for target in re.findall(r"\]\(([^)]+)\)", "".join(cell["source"])):
            if "://" in target or target.startswith("#"):
                continue
            assert (path.parent / target.split("#", 1)[0]).exists(), target


@pytest.mark.parametrize("name", [
    "13_nuclear_data.ipynb", "14_material_responses_and_photon_production.ipynb",
    "16_advanced_nuclear_data.ipynb",
])
def test_nuclear_notebooks_prepare_data(name, tmp_path, monkeypatch):
    import runpy

    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "data" / "ace"
    directory.mkdir(parents=True)
    zaids = ["8016.32c", "26056.32c", "74184.32c", "92235.32c", "92238.32c",
             "HH2O.71t", "Graph.71t"]
    calls = []
    def prepare():
        calls.append(True)
        path = directory / "xsdir"
        path.write_text("directory\n" + "".join(
            f"{zaid} 1.0 table 0 1 1 4 0 0 2.53E-08\n" for zaid in zaids))
        return path
    def load_helper(path):
        assert Path(path) == Path("data/ace/prepare.py")
        return {"prepare_data": prepare}
    monkeypatch.setattr(runpy, "run_path", load_helper)
    _, _, setup = next(checker.code_cells(ROOT / "examples" / name))
    namespace = {"__name__": "__main__"}
    exec(compile(setup, f"{name}:setup", "exec"), namespace)
    assert calls == [True]
    assert namespace["xsdir_path"].resolve() == directory / "xsdir"
    assert namespace["xsdir"].count == 7
    for zaid in zaids:
        assert namespace["xsdir"].find(zaid) is not None


def test_3d_viewer_notebook_filters_and_png_export(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    monkeypatch.setattr(plt, "show", lambda: None)
    name = "08_render_3d.ipynb"
    namespace = {"__name__": "__main__"}
    try:
        for index, _, source in checker.code_cells(ROOT / "examples" / name):
            exec(compile(source, f"{name}:cell{index}", "exec"), namespace)
        core_id = namespace["core_cell"].id
        shell_id = namespace["shell_cell"].id
        for result in namespace["filter_results"]:
            assert np.any(result["cell_ids"] == core_id)
            assert not np.any(result["cell_ids"] == shell_id)
        cutaway = namespace["cutaway"]
        assert cutaway.state.clip_planes[0].keep == "negative"
        assert np.any(cutaway.last_result["cell_ids"] == core_id)
        assert np.any(cutaway.last_result["cell_ids"] == shell_id)
        assert namespace["exported_shape"][:2] == (360, 480)
        assert not namespace["png_path"].exists()
        assert len(namespace["model"].cells) == 3
    finally:
        for key in ("view", "cutaway", "filtered"):
            viewer = namespace.get(key)
            if viewer is not None:
                viewer.close()
        plt.close("all")
