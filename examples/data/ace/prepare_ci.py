# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Prepare CI ACE tables from the complete FENDL-3.2c neutron ZIP."""

import argparse
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import prepare as user_data


def prepare_data(directory=None):
    """Fetch the bulk neutron archive once, verifying the required ACE tables.

    Valid local files are reused. Thermal data use the same verified NNDC
    archive as the user downloader. No individual neutron URLs are requested.
    """
    manifest = json.loads(user_data.MANIFEST.read_text(encoding="utf-8"))
    neutron = manifest["ci_neutron_archive"]

    def download_table(table, candidate, archives, staging):
        if table["file"] not in neutron["files"]:
            user_data._download_table(table, candidate, archives, staging)
            return
        url = neutron["source"]
        if url not in archives:
            archive_path = staging / "fendl32c-neutron-ace.zip"
            user_data._download(url, archive_path)
            archives[url] = archive_path
        with ZipFile(archives[url]) as archive:
            matches = [member for member in archive.infolist()
                       if not member.is_dir() and
                       Path(member.filename).name == table["file"]]
            if len(matches) != 1:
                raise ValueError(f"Expected one FENDL ZIP member for {table['file']}")
            # Discard archive paths; only write the manifest-selected filename.
            with archive.open(matches[0]) as source, candidate.open("wb") as output:
                shutil.copyfileobj(source, output)

    return user_data._prepare_data(directory, download_table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="destination for verified tables and xsdir")
    print(prepare_data(parser.parse_args().directory))
