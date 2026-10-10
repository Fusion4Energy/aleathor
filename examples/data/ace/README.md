# Notebook ACE data

This directory contains gzip-compressed copies of the five FENDL-3.2c neutron
ACE tables used by notebooks 06 and 15. Both notebooks unpack and verify the
tables automatically on first use, then reuse the local files. Run notebook 15
from `examples/`; notebook 06 also works from the repository root.
To use another library, edit `xsdir_path`
in notebook 15 or set `ALEATHOR_XSDIR` for notebook 06.

| File | Table | Used by |
| --- | --- | --- |
| `08O_016.gz` | `8016.32c` | 06: UO2 material |
| `26Fe056.gz` | `26056.32c` | Available for alternative model materials |
| `74W_184.gz` | `74184.32c` | 15: tungsten wall cross sections, photon production, and attribution |
| `92U_235.gz` | `92235.32c` | 06: cross sections and fission yields |
| `92U_238.gz` | `92238.32c` | 06: UO2 material and temperature selection |

The ACE files are unchanged copies from the local
`fendl-FENDL-3.2c-neutron-ace/neutron/ace` distribution. `xsdir` retains only
their original entries and uses relative filenames. [manifest.json](manifest.json)
records the original file sizes and SHA-256 checksums. The archives total about
60 MiB; the unpacked files total 308 MiB and are ignored by Git. Extraction uses Python's standard
library; no additional tools or downloads are needed. To unpack manually from
the repository root, run:

```bash
python examples/data/ace/prepare.py
```

This subset has one temperature per isotope and no thermal-scattering tables.
Notebook 06 skips the optional thermal section and reports that no U-238
temperature bracket is available. To exercise those examples, select an
external xsdir containing additional temperatures and set `ALEATHOR_THERMAL_ZAID`
to an exact thermal-table name.
