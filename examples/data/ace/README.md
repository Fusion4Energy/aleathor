# Notebook ACE data

This directory contains gzip-compressed copies of five FENDL-3.2c neutron
ACE tables and two ENDF/B-VII.1 thermal-scattering tables. Notebooks 15 and 16
unpack and verify them automatically on first use, then reuse the local files.
Run both notebooks from `examples/`. To use another library, edit `xsdir_path`
and the table selections directly in the notebook.

| File | Table | Used by |
| --- | --- | --- |
| `08O_016.gz` | `8016.32c` | 15: UO2 material |
| `26Fe056.gz` | `26056.32c` | Available for alternative model materials |
| `74W_184.gz` | `74184.32c` | 16: tungsten wall cross sections, photon production, and attribution |
| `92U_235.gz` | `92235.32c` | 15: cross sections and fission yields |
| `92U_238.gz` | `92238.32c` | 15: UO2 material and temperature selection |
| `hh2o.acer.gz` | `HH2O.71t` | 15: hydrogen in light-water thermal scattering |
| `graphite.acer.gz` | `Graph.71t` | 15: graphite thermal scattering |

The neutron ACE files are unchanged copies from the local
`fendl-FENDL-3.2c-neutron-ace/neutron/ace` distribution. The thermal files are unchanged copies from the
[NNDC ENDF/B-VII.1 thermal ACE archive](https://www.nndc.bnl.gov/endf-b7.1/aceFiles/ENDF-B-VII.1-tsl.tar.gz),
verified against SHA-256 `601db93498b51aa5a44800ee7ae7d439ac2bfb3ad36d7d1eb7e4a7be28968bc7`.
`xsdir` retains only
their original entries and uses relative filenames. [manifest.json](manifest.json)
records the original file sizes and SHA-256 checksums. The archives total about
62 MiB; the unpacked files total 312 MiB and are ignored by Git. Extraction uses Python's standard
library; no additional tools or downloads are needed. To unpack manually from
the repository root, run:

```bash
python examples/data/ace/prepare.py
```

The neutron subset has one temperature per isotope. Notebook 15 shows that
no U-238 temperature bracket is available for 600 K. Select an external xsdir
with additional evaluated temperatures to explore neutron-table interpolation.
