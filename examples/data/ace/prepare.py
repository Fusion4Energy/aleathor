# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Unpack and verify the bundled ACE tables using only the standard library."""

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def prepare_data(directory=None):
    """Return the local xsdir after restoring any missing or changed tables."""
    directory = Path(directory) if directory is not None else Path(__file__).parent
    manifest = json.loads((directory / "manifest.json").read_text())
    for table in manifest["tables"]:
        target = directory / table["file"]
        if target.is_file() and target.stat().st_size == table["bytes"]:
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == table["sha256"]:
                    continue

        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
                temporary = Path(output.name)
                with gzip.open(target.with_name(target.name + ".gz"), "rb") as source:
                    shutil.copyfileobj(source, output)
            with temporary.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if temporary.stat().st_size != table["bytes"] or checksum != table["sha256"]:
                raise ValueError(f"ACE data checksum mismatch: {target.name}")
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return directory / "xsdir"


if __name__ == "__main__":
    print(prepare_data())
