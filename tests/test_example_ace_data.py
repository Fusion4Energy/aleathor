# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Exercise downloads and recovery without network access or large tables."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import sys
import zipfile

import pytest


PREPARE = Path(__file__).resolve().parents[1] / "examples/data/ace/prepare.py"
if not PREPARE.is_file():
    pytest.skip("ACE example checks require the repository checkout", allow_module_level=True)
spec = importlib.util.spec_from_file_location("ace_prepare", PREPARE)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


@pytest.fixture
def ace_directory(tmp_path, monkeypatch):
    payload = ("1001.32c 1.0 2.53E-08 01/01/26\nExample table\n" + "0 0\n" * 4
               + "4 0 0 0 0 0 0 0\n" + "0 0 0 0 0 0 0 0\n" * 5).encode()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"tables": [{
        "zaid": "1001.32c", "file": "table", "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(), "source": "https://example.org/table",
    }]}))
    monkeypatch.setattr(helper, "MANIFEST", manifest)
    requests = []
    def download(url, timeout):
        requests.append(url)
        return io.BytesIO(payload)
    monkeypatch.setattr(helper, "urlopen", download)
    return tmp_path, payload, requests


def test_download_reuse_repair_and_rebuild_index(ace_directory):
    directory, payload, requests = ace_directory
    assert helper.prepare_data(directory) == directory / "xsdir"
    target = directory / "table"
    assert target.read_bytes() == payload
    assert (directory / "xsdir").read_text() == 'directory\n1001.32c 1.0 table 0 1 1 4 0 0 2.53E-08\n'
    timestamp = target.stat().st_mtime_ns
    (directory / "xsdir").unlink()
    helper.prepare_data(directory)
    assert target.stat().st_mtime_ns == timestamp
    assert len(requests) == 1
    target.write_bytes(b"x" * len(payload))
    helper.prepare_data(directory)
    assert target.read_bytes() == payload
    assert len(requests) == 2


def test_invalid_download_preserves_existing_file(ace_directory, monkeypatch):
    directory, payload, _ = ace_directory
    target = directory / "table"
    target.write_bytes(b"previous data")
    (directory / "xsdir").write_text("previous index")
    monkeypatch.setattr(helper, "urlopen", lambda *a, **k: io.BytesIO(b"x" * len(payload)))
    before = set(directory.iterdir())
    with pytest.raises(ValueError, match="checksum mismatch"):
        helper.prepare_data(directory)
    assert target.read_bytes() == b"previous data"
    assert (directory / "xsdir").read_text() == "previous index"
    assert set(directory.iterdir()) == before


def test_network_failure_cleans_partial_download(ace_directory, monkeypatch):
    directory, _, _ = ace_directory
    def fail(*args, **kwargs):
        raise OSError("offline")
    monkeypatch.setattr(helper, "urlopen", fail)
    before = set(directory.iterdir())
    with pytest.raises(RuntimeError, match="Check your connection"):
        helper.prepare_data(directory)
    assert set(directory.iterdir()) == before


@pytest.mark.parametrize("bad_checksum", [False, True])
def test_thermal_archive_is_verified_and_downloaded_once(ace_directory, monkeypatch, bad_checksum):
    directory, payload, _ = ace_directory
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name in ['library/table', 'library/second', '../unwanted']:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    archive_data = stream.getvalue()
    manifest = json.loads(helper.MANIFEST.read_text())
    entry = manifest['tables'][0]
    entry['archive_sha256'] = '0' * 64 if bad_checksum else hashlib.sha256(archive_data).hexdigest()
    manifest['tables'].append({**entry, 'file': 'second'})
    helper.MANIFEST.write_text(json.dumps(manifest))
    requests = []
    def download(*args, **kwargs):
        requests.append(args[0])
        return io.BytesIO(archive_data)
    monkeypatch.setattr(helper, 'urlopen', download)
    if bad_checksum:
        with pytest.raises(ValueError, match="archive checksum mismatch"):
            helper.prepare_data(directory)
        assert not (directory / 'table').exists()
    else:
        helper.prepare_data(directory)
        assert (directory / 'table').read_bytes() == payload
        assert (directory / 'second').read_bytes() == payload
    assert len(requests) == 1
    assert not (directory / 'unwanted').exists()
    assert not (directory.parent / 'unwanted').exists()


@pytest.mark.parametrize("status, reason", [(404, "Not Found"), (403, "Forbidden")])
def test_http_errors_identify_the_upstream_failure(ace_directory, monkeypatch, status, reason):
    from urllib.error import HTTPError

    directory, _, _ = ace_directory
    def fail(url, **kwargs):
        raise HTTPError(url, status, reason, {}, None)
    monkeypatch.setattr(helper, "urlopen", fail)
    with pytest.raises(RuntimeError, match=f"HTTP {status}.*upstream server") as error:
        helper.prepare_data(directory)

    assert error.value.args[0].splitlines()[-1] == "https://example.org/table"


@pytest.fixture
def ci_helper(ace_directory, monkeypatch):
    # The executable CI script imports the adjacent user script to share
    # verification and index generation. Bind it to our isolated fixture.
    monkeypatch.setitem(sys.modules, "prepare", helper)
    spec = importlib.util.spec_from_file_location(
        "ace_prepare_ci", PREPARE.with_name("prepare_ci.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    directory, payload, _ = ace_directory
    _set_bundle(directory, _zip_data([
        ("ace/table", payload), ("ace/second", payload), ("../unwanted", b"unused")]))
    def forbid_network(*args, **kwargs):
        raise AssertionError("CI data preparation must not use the network")
    monkeypatch.setattr(helper, "urlopen", forbid_network)
    return module


def _zip_data(members):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, data in members:
            archive.writestr(name, data)
    return stream.getvalue()


def _set_bundle(directory, data):
    path = directory / "bundle.zip"
    path.write_bytes(data)
    manifest = json.loads(helper.MANIFEST.read_text())
    manifest["ci_bundle"] = {
        "file": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    helper.MANIFEST.write_text(json.dumps(manifest))
    return path


def test_ci_prepares_offline_and_notebooks_reuse_verified_tables(
        ace_directory, ci_helper, monkeypatch):
    directory, payload, _ = ace_directory
    manifest = json.loads(helper.MANIFEST.read_text())
    manifest["tables"].append({**manifest["tables"][0], "file": "second"})
    helper.MANIFEST.write_text(json.dumps(manifest))
    index = ci_helper.prepare_data(directory)
    assert (directory / "table").read_bytes() == payload
    assert (directory / "second").read_bytes() == payload
    contents = index.read_text()
    assert "table 0 1 1 4" in contents
    assert "second 0 1 1 4" in contents
    assert not (directory.parent / "unwanted").exists()
    assert not (directory / "unwanted").exists()
    assert list(directory.glob("*.zip")) == [directory / "bundle.zip"]
    timestamp = (directory / "table").stat().st_mtime_ns
    index.unlink()
    ci_helper.prepare_data(directory)
    # Notebook/user setup must reuse everything prepared by CI.
    helper.prepare_data(directory)
    assert index.read_text() == contents
    assert (directory / "table").stat().st_mtime_ns == timestamp


@pytest.mark.parametrize("failure", [
    "checksum", "missing", "duplicate", "invalid_zip", "missing_bundle", "bundle_checksum"])
def test_ci_bundle_failure_preserves_existing_data_and_index(
        ace_directory, ci_helper, monkeypatch, failure):
    directory, payload, _ = ace_directory
    (directory / "table").write_bytes(b"previous data")
    (directory / "xsdir").write_text("previous index")
    members = [("ace/table", payload)]
    if failure == "checksum":
        members = [("ace/table", b"x" * len(payload))]
    elif failure == "missing":
        members = [("ace/other", payload)]
    elif failure == "duplicate":
        members.append(("other/table", payload))
    archive_data = b"not a ZIP" if failure == "invalid_zip" else _zip_data(members)

    bundle = _set_bundle(directory, archive_data)
    if failure == "missing_bundle":
        bundle.unlink()
    elif failure == "bundle_checksum":
        bundle.write_bytes(b"x" * len(archive_data))
    before = set(directory.iterdir())
    with pytest.raises((ValueError, zipfile.BadZipFile, FileNotFoundError)):
        ci_helper.prepare_data(directory)
    assert (directory / "table").read_bytes() == b"previous data"
    assert (directory / "xsdir").read_text() == "previous index"
    assert set(directory.iterdir()) == before


def test_ci_thermal_tables_also_come_from_repository_bundle(ace_directory, ci_helper):
    directory, payload, _ = ace_directory
    manifest = json.loads(helper.MANIFEST.read_text())
    manifest["tables"].append({
        **manifest["tables"][0], "file": "thermal",
        "source": "https://example.org/thermal.tar.gz",
        "archive_sha256": "0" * 64,
    })
    helper.MANIFEST.write_text(json.dumps(manifest))
    _set_bundle(directory, _zip_data([("ace/table", payload), ("ace/thermal", payload)]))
    ci_helper.prepare_data(directory)
    assert (directory / "thermal").read_bytes() == payload
    helper.prepare_data(directory)


@pytest.fixture
def bundle_helper(ci_helper):
    spec = importlib.util.spec_from_file_location("ace_bundle", PREPARE.with_name("bundle.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundle_build_is_reproducible_and_preserves_sources(
        ace_directory, bundle_helper, ci_helper):
    directory, payload, _ = ace_directory
    (directory / "table").write_bytes(payload)
    output = directory / "generated.zip"
    first = bundle_helper.build_bundle(directory, output)
    assert first["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert first["bytes"] == output.stat().st_size
    # Local filesystem timestamps must not change the generated ZIP.
    import os
    os.utime(directory / "table", (1, 1))
    assert bundle_helper.build_bundle(directory, output) == first
    with zipfile.ZipFile(output) as archive:
        assert sorted(archive.namelist()) == ["EUPL-1.2.txt", "README.md", "manifest.json", "table"]
        assert archive.read("table") == payload
        assert "IAEA" in archive.read("README.md").decode()
        assert "EUPL-1.2" in archive.read("README.md").decode()
        assert "EUROPEAN UNION PUBLIC LICENCE" in archive.read("EUPL-1.2.txt").decode()
        provenance = json.loads(archive.read("manifest.json"))
        assert provenance["tables"][0]["source"] == "https://example.org/table"
        assert "ci_bundle" not in provenance
    manifest = json.loads(helper.MANIFEST.read_text())
    manifest["ci_bundle"] = first
    helper.MANIFEST.write_text(json.dumps(manifest))
    destination = directory / "offline"
    assert ci_helper.prepare_data(destination) == destination / "xsdir"
    assert (destination / "table").read_bytes() == payload


def test_bundle_build_refuses_corrupt_tables_without_replacing_previous_bundle(
        ace_directory, bundle_helper):
    directory, _, _ = ace_directory
    (directory / "table").write_bytes(b"corrupt data")
    output = directory / "generated.zip"
    output.write_bytes(b"previous bundle")
    with pytest.raises(ValueError, match="Missing or corrupt"):
        bundle_helper.build_bundle(directory, output)
    assert output.read_bytes() == b"previous bundle"
