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

It downloads the complete
[FENDL-3.2c neutron ACE ZIP](https://www-nds.iaea.org/fendl/data/neutron/fendl-FENDL-3.2c-neutron-ace.zip)
when any required neutron table is missing or corrupt, then copies only the
five required neutron tables. This avoids the individual neutron-file endpoints
that returned HTTP 403 on GitHub runners. The ZIP is kept in temporary staging
and removed after preparation. Each copied table must match the same pinned
size and SHA-256 checksum used by the user script. Thermal data still come from
the verified NNDC archive. Both scripts reuse valid local files and generate the
same `xsdir`; notebook setup therefore needs no further downloads in CI.
Use `--directory PATH` with the CI script to choose a different destination.
Download or verification failures fail CI rather than skipping nuclear checks.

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
checksums, plus the CI neutron ZIP URL and required filenames. Both scripts
derive `xsdir` entries from the verified ACE headers,
including relative filenames and probability-table flags. The data and index
are ignored by Git; the repository distributes only the helper and manifest.
Downloaded data remain subject to their providers' terms.

The neutron subset has one temperature per isotope. To use another library,
change `xsdir_path` and the table selections in the notebook. Select an external
library with additional temperatures to explore neutron-table interpolation.
