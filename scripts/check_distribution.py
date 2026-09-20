# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Check the complete aleathor wheel and its originating source archive."""
import argparse
import json
import tarfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdist")
    parser.add_argument("wheel")
    parser.add_argument("--portable", choices=["0", "1"], required=True)
    parser.add_argument("--mpi", choices=["0", "1"], default="0")
    args = parser.parse_args()
    with tarfile.open(args.sdist) as archive:
        members = archive.getnames()
        assert not any(name.endswith((".so", ".pyd", ".pyc")) for name in members)
        source_name = next(name for name in members if name.endswith("/_native_source.json"))
        source = json.load(archive.extractfile(source_name))
        for suffix in (
            "/csrc/libalea/bindings/python/src/pyalea_binding.c",
            "/csrc/libalea/vendor/tinypar/src/tinypar.c",
            "/csrc/libalea/Makefile",
        ):
            assert any(name.endswith(suffix) for name in members), suffix
    with zipfile.ZipFile(args.wheel) as wheel:
        names = wheel.namelist()
        for name in ("pyalea/__init__.py", "pyalea/__init__.pyi", "pyalea/py.typed",
                     "pyalea/_build_info.json", "aleathor/viewer/panel/styles.css"):
            assert name in names, name
        assert any(name.startswith("pyalea/_alea.") and name.endswith((".so", ".pyd"))
                   for name in names)
        assert not any(name.startswith(("_alea.", "aleathor/_binding/")) for name in names)
        for license_name in ("EUPL-1.2.txt", "MPL-2.0.txt"):
            assert any(".dist-info/licenses/" in name and name.endswith(license_name)
                       for name in names)
        info = json.loads(wheel.read("pyalea/_build_info.json"))
        assert info["libalea_commit"] == source["libalea_commit"]
        assert not source.get("libalea_dirty", False)
        assert not info.get("libalea_dirty", False)
        assert len(info["libalea_commit"]) == 40
        assert info["libalea_version"]
        assert info["build_origin"] == "source"
        assert info["portable"] == (args.portable == "1")
        assert info["mpi"] == (args.mpi == "1")
        assert info["extension_compiler"]
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
