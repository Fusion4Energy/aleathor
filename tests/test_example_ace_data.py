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


@pytest.mark.parametrize("local_archive", [False, True])
@pytest.mark.parametrize("corrupt", [False, True])
def test_fendl_zip_verifies_tables_and_reuses_archive(ace_directory, monkeypatch, local_archive, corrupt):
    import zipfile

    directory, payload, _ = ace_directory
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("neutron/ace/table", b"bad data" if corrupt else payload)
        archive.writestr("neutron/ace/second", payload)
        archive.writestr("../unwanted", b"do not extract")
    archive_data = stream.getvalue()
    manifest = json.loads(helper.MANIFEST.read_text())
    entry = manifest["tables"][0]
    entry.update(source="https://example.org/fendl.zip", archive_format="zip")
    manifest["tables"].append({**entry, "file": "second"})
    helper.MANIFEST.write_text(json.dumps(manifest))
    requests = []
    def download(*args, **kwargs):
        requests.append(args[0])
        return io.BytesIO(archive_data)
    monkeypatch.setattr(helper, "urlopen", download)
    if local_archive:
        (directory / "fendl.zip").write_bytes(archive_data)
    (directory / "table").write_bytes(b"previous data")
    if corrupt:
        with pytest.raises(ValueError, match="data checksum mismatch"):
            helper.prepare_data(directory)
        assert (directory / "table").read_bytes() == b"previous data"
    else:
        helper.prepare_data(directory)
        assert (directory / "table").read_bytes() == payload
        assert (directory / "second").read_bytes() == payload
        helper.prepare_data(directory)
    assert len(requests) == (0 if local_archive else 1)
    assert not (directory / "unwanted").exists()
    assert not (directory.parent / "unwanted").exists()


@pytest.mark.parametrize("status, reason", [(404, "Not Found"), (403, "Forbidden")])
def test_http_errors_identify_the_upstream_failure(ace_directory, monkeypatch, status, reason):
    from urllib.error import HTTPError

    directory, _, _ = ace_directory
    def fail(url, **kwargs):
        raise HTTPError(url, status, reason, {}, None)
    monkeypatch.setattr(helper, "urlopen", fail)
    with pytest.raises(RuntimeError, match=f"HTTP {status}.*upstream server"):
        helper.prepare_data(directory)
