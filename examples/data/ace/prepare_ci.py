# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Prepare CI ACE tables from the checksum-pinned bundle in this repository."""

import argparse
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import prepare as user_data


def prepare_data(directory=None, *, archive=None):
    """Verify and unpack bundled neutron and thermal tables without network access."""
    manifest = json.loads(user_data.MANIFEST.read_text(encoding="utf-8"))
    bundle = manifest["ci_bundle"]
    archive_path = Path(archive) if archive is not None else user_data.MANIFEST.parent / bundle["file"]

    def download_table(table, candidate, archives, staging):
        if archive_path not in archives:
            if not archive_path.is_file():
                raise FileNotFoundError(f"Bundled ACE data are missing: {archive_path}")
            if not user_data._valid(archive_path, bundle):
                raise ValueError("ACE bundle checksum mismatch")
            archives[archive_path] = archive_path
        with ZipFile(archive_path) as archive:
            matches = [member for member in archive.infolist()
                       if not member.is_dir() and
                       Path(member.filename).name == table["file"]]
            if len(matches) != 1:
                raise ValueError(f"Expected one ACE bundle member for {table['file']}")
            # Discard archive paths; only write the manifest-selected filename.
            with archive.open(matches[0]) as source, candidate.open("wb") as output:
                shutil.copyfileobj(source, output)

    return user_data._prepare_data(directory, download_table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="destination for verified tables and xsdir")
    parser.add_argument("--archive", type=Path, help="bundle ZIP (default: repository bundle)")
    args = parser.parse_args()
    print(prepare_data(args.directory, archive=args.archive))
