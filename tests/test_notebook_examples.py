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
    "06_nuclear_data.ipynb",
    "15_material_responses_and_photon_production.ipynb",
])
def test_optional_nuclear_examples_run_without_data(name, monkeypatch, tmp_path):
    monkeypatch.setenv("ALEATHOR_XSDIR", str(tmp_path / "missing-xsdir"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    namespace = {"__name__": "__main__"}
    try:
        for index, _, source in checker.code_cells(ROOT / "examples" / name):
            exec(compile(source, f"{name}:cell{index}", "exec"), namespace)
        assert namespace["xsdir"] is None
        if name.startswith("15_"):
            assert namespace["enabled"] is False
            assert namespace["photon_enabled"] is False
        else:
            assert namespace["nuclides"] == {}
    finally:
        plt.close("all")


@pytest.mark.parametrize("name", [
    "06_nuclear_data.ipynb",
    "15_material_responses_and_photon_production.ipynb",
])
@pytest.mark.parametrize("working_directory", [ROOT, ROOT / "examples"])
def test_nuclear_notebooks_find_included_data(name, working_directory, monkeypatch):
    monkeypatch.delenv("ALEATHOR_XSDIR", raising=False)
    monkeypatch.chdir(working_directory)
    _, _, setup = next(checker.code_cells(ROOT / "examples" / name))
    namespace = {"__name__": "__main__"}
    exec(compile(setup, f"{name}:setup", "exec"), namespace)
    assert namespace["xsdir_path"] == ROOT / "examples" / "data" / "ace" / "xsdir"
    assert namespace["xsdir"].count == 5
    for zaid in ["8016.32c", "26056.32c", "74184.32c", "92235.32c", "92238.32c"]:
        assert namespace["xsdir"].find(zaid) is not None


def test_3d_viewer_notebook_filters_and_png_export(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    monkeypatch.setattr(plt, "show", lambda: None)
    name = "10_render_3d.ipynb"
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
