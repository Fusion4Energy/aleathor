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
It also needs temporary disk space for the full neutron-library ZIP archive.
Downloads come directly from the
[IAEA FENDL-3.2c neutron ACE archive](https://www-nds.iaea.org/fendl/data/neutron/fendl-FENDL-3.2c-neutron-ace.zip)
and the [NNDC ENDF/B-VII.1 thermal ACE archive](https://www.nndc.bnl.gov/endf-b7.1/aceFiles/ENDF-B-VII.1-tsl.tar.gz).
Each archive is downloaded once per preparation run that needs it. Only the
five required neutron tables and two thermal tables are copied from them;
each table must match the checksum in the manifest before it is installed.

If the server blocks automated downloads, open the archive link in a browser
and save it in `examples/data/ace/` with its original filename
(`fendl-FENDL-3.2c-neutron-ace.zip` or `ENDF-B-VII.1-tsl.tar.gz`). Rerun the
helper; it will use the local archive and perform the same checksum checks.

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
checksums. The helper derives `xsdir` entries from the verified ACE headers,
including relative filenames and probability-table flags. The data and index
are ignored by Git; the repository distributes only the helper and manifest.
Downloaded data remain subject to their providers' terms.

The neutron subset has one temperature per isotope. To use another library,
change `xsdir_path` and the table selections in the notebook. Select an external
library with additional temperatures to explore neutron-table interpolation.
