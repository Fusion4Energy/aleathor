# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Check lossless ACE extraction and recovery without loading large tables."""

import gzip
import hashlib
import json
from pathlib import Path
from runpy import run_path

import pytest


PREPARE = Path(__file__).resolve().parents[1] / "examples/data/ace/prepare.py"
if not PREPARE.is_file():
    pytest.skip("ACE example checks require the repository checkout", allow_module_level=True)
prepare_data = run_path(str(PREPARE))["prepare_data"]


@pytest.fixture
def ace_directory(tmp_path):
    payload = b"Example ACE table\n"
    (tmp_path / "table.gz").write_bytes(gzip.compress(payload))
    (tmp_path / "xsdir").write_text("directory\n")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "tables": [{
            "file": "table", "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }],
    }))
    return tmp_path, payload


def test_extract_reuse_and_repair(ace_directory):
    directory, payload = ace_directory
    assert prepare_data(directory) == directory / "xsdir"
    target = directory / "table"
    assert target.read_bytes() == payload
    timestamp = target.stat().st_mtime_ns
    prepare_data(directory)
    assert target.stat().st_mtime_ns == timestamp

    # A same-size corruption must also be detected and repaired.
    target.write_bytes(b"x" * len(payload))
    prepare_data(directory)
    assert target.read_bytes() == payload


def test_invalid_archive_preserves_existing_file(ace_directory):
    directory, payload = ace_directory
    target = directory / "table"
    target.write_bytes(b"previous data")
    (directory / "table.gz").write_bytes(gzip.compress(b"x" * len(payload)))
    before = set(directory.iterdir())
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare_data(directory)
    assert target.read_bytes() == b"previous data"
    assert set(directory.iterdir()) == before
