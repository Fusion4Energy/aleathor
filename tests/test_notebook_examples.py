"""Static contract for maintained notebook examples."""

from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKER_PATH = ROOT / "scripts" / "check_notebook_examples.py"


def _checker_module():
    spec = importlib.util.spec_from_file_location("check_notebooks", CHECKER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_example_notebooks_are_clean_and_compile():
    checker = _checker_module()
    paths = checker.notebooks()

    assert paths
    errors = [error for path in paths for error in checker.static_errors(path)]
    assert not errors, "\n".join(errors)
