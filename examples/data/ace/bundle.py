# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Build the repository's compressed, checksum-verified example ACE bundle."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import prepare as user_data


DEFAULT_FILENAME = "example-ace-v1.zip"
EUPL_LICENSE = Path(__file__).resolve().parents[3] / "LICENSES" / "EUPL-1.2.txt"
PROVENANCE = """# AleaTHOR example nuclear data

This bundle contains the unmodified example subset of FENDL-3.2c neutron ACE
tables from IAEA NDS and ENDF/B-VII.1 thermal-scattering ACE tables from NNDC.
manifest.json records the original source URLs, sizes, and SHA-256 checksums.
F4E's bundle packaging and provenance are licensed under EUPL-1.2; see
EUPL-1.2.txt. The scientific data retain their original providers' terms and
attribution. EUPL-1.2 does not replace those data-provider terms.

Sources and terms:
https://www-nds.iaea.org/fendl/
https://www.iaea.org/about/terms-of-use
https://www.nndc.bnl.gov/endf-b7.1/

To reproduce this bundle, prepare the pinned tables with prepare.py, then run
python examples/data/ace/bundle.py --update-manifest from the repository root.
"""


def _member(name):
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def build_bundle(directory=None, output=None):
    """Package verified local tables without network access; return bundle pins."""
    directory = Path(directory) if directory is not None else user_data.MANIFEST.parent
    output = Path(output) if output is not None else user_data.MANIFEST.with_name(DEFAULT_FILENAME)
    manifest = json.loads(user_data.MANIFEST.read_text(encoding="utf-8"))
    for table in manifest["tables"]:
        path = directory / table["file"]
        if not user_data._valid(path, table):
            raise ValueError(f"Missing or corrupt ACE table: {path}")
        user_data._xsdir_entry(path, table)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        candidate = Path(temporary) / output.name
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED) as archive:
            for table in sorted(manifest["tables"], key=lambda entry: entry["file"]):
                with (directory / table["file"]).open("rb") as source:
                    with archive.open(_member(table["file"]), "w") as destination:
                        shutil.copyfileobj(source, destination)
            provenance = {key: manifest[key] for key in ("tables", "libraries") if key in manifest}
            archive.writestr(_member("manifest.json"), json.dumps(provenance, indent=2) + "\n")
            archive.writestr(_member("README.md"), PROVENANCE)
            archive.writestr(_member("EUPL-1.2.txt"), EUPL_LICENSE.read_text(encoding="utf-8"))
        if candidate.stat().st_size >= 100 * 1024 * 1024:
            raise ValueError("ACE bundle exceeds GitHub's 100 MiB per-file limit")
        with candidate.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        pins = {"file": output.name, "bytes": candidate.stat().st_size, "sha256": checksum}
        candidate.replace(output)
    return pins


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="directory containing verified ACE tables")
    parser.add_argument("--output", type=Path, help="output ZIP (default: example-ace-v1.zip beside manifest)")
    parser.add_argument("--update-manifest", action="store_true", help="record the bundle size and SHA-256")
    args = parser.parse_args()
    pins = build_bundle(args.directory, args.output)
    if args.update_manifest:
        manifest = json.loads(user_data.MANIFEST.read_text(encoding="utf-8"))
        manifest.pop("ci_neutron_archive", None)
        manifest["ci_bundle"] = pins
        user_data.MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pins, indent=2))
