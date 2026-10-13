# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Download and verify example ACE data using only the standard library."""

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import urlopen
import zipfile


MANIFEST = Path(__file__).with_name("manifest.json")


def _valid(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]


def _download(url, destination):
    print(f"Downloading {url}", flush=True)
    try:
        with urlopen(url, timeout=120) as source, destination.open("wb") as output:
            shutil.copyfileobj(source, output)
    except HTTPError as error:
        raise RuntimeError(
            f"Could not download {url}: HTTP {error.code} ({error.reason}). "
            "The upstream server rejected the download. See examples/data/ace/README.md "
            "for manual archive preparation."
        ) from error
    except OSError as error:
        raise RuntimeError(f"Could not download {url}: {error}. Check your connection and rerun prepare.py.") from error


def _xsdir_entry(path, table):
    # These pinned tables use the original ASCII ACE header: two title lines,
    # four isotope lines, 16 NXS integers, and 32 JXS integers.
    with path.open(encoding="ascii") as stream:
        header = [next(stream) for _ in range(12)]
    zaid, awr, temperature = header[0].split()[:3]
    if zaid != table["zaid"]:
        raise ValueError(f"Unexpected ACE table identifier: {path.name}")
    nxs = [int(value) for line in header[6:8] for value in line.split()]
    jxs = [int(value) for line in header[8:12] for value in line.split()]
    probability_tables = " ptable" if zaid.endswith("c") and jxs[22] else ""
    return f"{zaid} {awr} {path.name} 0 1 1 {nxs[0]} 0 0 {temperature}{probability_tables}\n"


def prepare_data(directory=None):
    """Return xsdir, downloading missing/corrupt tables and reusing valid ones."""
    directory = Path(directory) if directory is not None else MANIFEST.parent
    directory.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        archives = {}
        for table in manifest["tables"]:
            target = directory / table["file"]
            if _valid(target, table):
                continue
            candidate = staging / table["file"]
            if "archive_format" in table or "archive_sha256" in table:
                url = table["source"]
                if url not in archives:
                    archive_path = directory / Path(urlsplit(url).path).name
                    if not archive_path.is_file():
                        archive_path = staging / f"archive-{len(archives)}"
                        _download(url, archive_path)
                    if "archive_sha256" in table:
                        with archive_path.open("rb") as stream:
                            digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        if digest != table["archive_sha256"]:
                            raise ValueError("ACE archive checksum mismatch")
                    archives[url] = archive_path
                if table.get("archive_format") == "zip":
                    with zipfile.ZipFile(archives[url]) as archive:
                        matches = [member for member in archive.infolist()
                                   if not member.is_dir() and Path(member.filename).name == table["file"]]
                        if len(matches) != 1:
                            raise ValueError(f"Expected one archive member for {table['file']}")
                        with archive.open(matches[0]) as source, candidate.open("wb") as output:
                            shutil.copyfileobj(source, output)
                else:
                    with tarfile.open(archives[url], "r:gz") as archive:
                        matches = [member for member in archive.getmembers()
                                   if member.isfile() and Path(member.name).name == table["file"]]
                        if len(matches) != 1:
                            raise ValueError(f"Expected one archive member for {table['file']}")
                        # Copy only the requested member; never extract archive paths.
                        with archive.extractfile(matches[0]) as source, candidate.open("wb") as output:
                            shutil.copyfileobj(source, output)
            else:
                _download(table["source"], candidate)
            if not _valid(candidate, table):
                raise ValueError(f"ACE data checksum mismatch: {target.name}")
            candidate.replace(target)

        contents = "directory\n" + "".join(
            _xsdir_entry(directory / table["file"], table) for table in manifest["tables"])
        xsdir = directory / "xsdir"
        if not xsdir.is_file() or xsdir.read_text(encoding="ascii") != contents:
            candidate = staging / "xsdir"
            candidate.write_text(contents, encoding="ascii")
            candidate.replace(xsdir)
    return xsdir


if __name__ == "__main__":
    print(prepare_data())
