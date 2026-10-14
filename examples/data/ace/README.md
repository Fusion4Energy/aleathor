# Notebook ACE data

Notebooks 15, 16, 18, and 19 call `prepare_data()` during setup. It downloads
missing tables, verifies their SHA-256 checksums, and creates a local `xsdir`.
Valid local tables are reused without network access. Corrupt tables are replaced
only after their downloads pass verification. Run the notebooks from `examples/`.

To prepare the data separately, run from the repository root:

```bash
python examples/data/ace/prepare.py
```

The first run needs internet access and stores about 312 MiB of ACE tables.
Downloads come directly from the
[IAEA FENDL-3.2c neutron library](https://www-nds.iaea.org/fendl/data/neutron/index.html)
and the [NNDC ENDF/B-VII.1 thermal ACE archive](https://www.nndc.bnl.gov/endf-b7.1/aceFiles/ENDF-B-VII.1-tsl.tar.gz).
The thermal archive is downloaded once per preparation run that needs it.
Only the two required thermal tables are copied from it.

CI uses a separate script:

```bash
python examples/data/ace/prepare_ci.py
```

It unpacks [example-ace-v1.zip](example-ace-v1.zip), a 65 MiB bundle committed
to this repository containing all seven required neutron and thermal tables.
CI preparation requires no network access and therefore does not depend on the
upstream download servers. The entire ZIP must match its pinned size and SHA-256
checksum before extraction; each copied table must also match the original
per-table pins. Both scripts reuse valid local files and generate the same
`xsdir`; notebook setup therefore needs no further downloads in CI.
Use `--directory PATH` to choose a destination, or `--archive PATH` to supply
another copy of the same pinned bundle. Missing or corrupt data fail CI rather
than skipping nuclear checks.

To rebuild the bundle after an intentional data update:

```bash
python examples/data/ace/prepare.py
python examples/data/ace/bundle.py --update-manifest
```

The builder verifies every source table, retains its original contents, and
includes provenance in the ZIP's `manifest.json` and `README.md`. ZIP timestamps
and permissions are fixed so identical data produce the same bundle. Commit
the bundle and updated manifest together. Individual extracted tables and the
generated index remain ignored by Git.

| File | Table |
| --- | --- |
| `08O_016` | `8016.32c` |
| `26Fe056` | `26056.32c` |
| `74W_184` | `74184.32c` |
| `92U_235` | `92235.32c` |
| `92U_238` | `92238.32c` |
| `hh2o.acer` | `HH2O.71t` |
| `graphite.acer` | `Graph.71t` |

[manifest.json](manifest.json) records the source URLs, original sizes, and
checksums, plus the repository bundle's filename, size, and checksum. Both scripts
derive `xsdir` entries from the verified ACE headers,
including relative filenames and probability-table flags. The data and index
are ignored by Git; the repository distributes the compressed example subset.
F4E's bundle packaging and provenance use `EUPL-1.2`, whose text is included in
the ZIP. Bundled and downloaded data retain their providers' terms, recorded
in [the data notice](../../../LICENSES/LicenseRef-Nuclear-Data-Providers.txt),
and are not relicensed under the AleaTHOR software license.

The neutron subset has one temperature per isotope. To use another library,
change `xsdir_path` and the table selections in the notebook. Select an external
library with additional temperatures to explore neutron-table interpolation.
