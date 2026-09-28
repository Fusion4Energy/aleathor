<!--
SPDX-FileCopyrightText: 2026 F4E

SPDX-License-Identifier: EUPL-1.2
-->

# Installation

aleathor builds a Python extension against the bundled `libalea` C library.
Source installs therefore need Python packaging tools and a C toolchain.
Native worker threads are always enabled through libalea's bundled tinypar
backend; no separate parallel runtime is required.

## Prebuilt Release Wheels

GitHub Releases provide wheels for Python 3.12, 3.13, and 3.14 on Windows x64,
Linux x86_64 and aarch64, and macOS Intel and Apple silicon. These wheels do
not include MPI. Choose the wheel matching your Python version and platform,
then install it directly. For example, on Windows:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .\aleathor-<version>-cp313-cp313-win_amd64.whl
```

Verify the installed wheel:

```powershell
python -c "import aleathor, pyalea; print(aleathor.__version__); print(pyalea._alea.__file__); print(pyalea.PARALLEL_MAX_THREADS)"
```

## Source Builds

### Get the Source

Clone with submodules so `csrc/libalea` is present:

```bash
git clone --recurse-submodules https://github.com/giovanni-mariano/aleathor.git
cd aleathor
python -m pip install -e .
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

Alternatively, download and unpack the `.tar.gz` source distribution attached
to the GitHub Release, then install from that directory:

```bash
python -m pip install --no-cache-dir .
```

The core installation requires NumPy only. Add `aleathor[plotting]` for
Matplotlib helpers or `aleathor[notebook]` for the Panel/Bokeh notebook viewer.
For a source checkout, use `python -m pip install -e ".[notebook]"`.

### Build Options

aleathor wheels bundle the native engine and Python binding. Every source
installation compiles both locally from the included, pinned libalea sources;
the build never downloads a precompiled pyalea component. Users do not need
to install pyalea separately. Source archives contain the native sources and
vendored dependencies; Python build and runtime dependencies must still be
available in the environment or through pip.

For a locally optimized HPC build from a checkout or unpacked source archive:

```bash
PORTABLE=0 python -m pip install .
PORTABLE=0 USE_MPI=1 MPICC=mpicc CC=gcc python -m pip install .
```

Build on a compute node representative of the target CPUs. To rebuild an
already installed release from an index, use `--force-reinstall --no-cache-dir
--no-binary=aleathor` so pip does not reuse an earlier wheel.

Build provenance is bundled with the binding and can be inspected with:

```bash
python -c "from importlib.resources import files; print(files('pyalea').joinpath('_build_info.json').read_text())"
```

This records the libalea revision, native build commands, extension compiler,
Python and NumPy build versions, portability setting, and MPI status. On
Windows, the portability setting is recorded but GNU `-march=native` does not
apply. Public release wheels continue to be built from source with `PORTABLE=1`.

These environment variables are read by `setup.py`:

| Variable | Default | Effect |
|----------|---------|--------|
| `PORTABLE` | `1` | Uses portable release flags. Set `PORTABLE=0` to allow `-march=native` on GNU-style builds. Do not distribute wheels built with `PORTABLE=0`. |
| `USE_MPI` | `0` | Set to `1` for an MPI-enabled source build on Unix. Release wheels use `0`. |
| `MPICC` | `mpicc` | MPI compiler wrapper used when `USE_MPI=1`. |
| `CC` | toolchain default | Unix C compiler command, passed to both the engine and Python extension builds. |
| `WINDOWS_CLANG_CL` | unset | Windows only. Set to `1` to use `clang-cl` instead of Visual Studio compiler discovery. |

### Linux

Install Python, pip, a C compiler, and make. On Debian/Ubuntu:

```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv build-essential
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip "setuptools>=77" wheel
python -m pip install -e .
```

#### Linux with Conda

Conda is optional. Use it when you cannot install system compiler packages:

```bash
conda env create -f conda-linux-environment.yml
conda activate aleathor-build
python -m pip install -e .
```

### macOS

Install Xcode command-line tools and Python:

```bash
xcode-select --install
brew install python
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip "setuptools>=77" wheel
python -m pip install -e .
```

#### macOS with Conda

Conda is optional and can provide a managed compiler and Python environment:

```bash
conda env create -f conda-macos-environment.yml
conda activate aleathor-build
python -m pip install -e .
```

### Windows with MSVC

Install Python 3.12 or newer, Visual Studio 2019 or newer (or Build Tools for
Visual Studio), the C++ x64 toolset, and the Windows SDK. Then run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip "setuptools>=77" wheel
python -m pip install -e .
```

`setup.py` runs `csrc\libalea\build-msvc.ps1`, which locates Visual Studio,
enters the x64 developer environment, builds `libalea_full.lib`, and then lets
setuptools build and bundle the `pyalea._alea` extension.

### Windows with clang-cl

`WINDOWS_CLANG_CL=1` selects the MSVC-compatible LLVM compiler and linker.
For a source build, install:

- Python 3.12, 3.13, or 3.14.
- Conda or Miniforge if using the supplied environment file.
- Visual Studio 2019 or newer, or Visual Studio Build Tools, with the C++ x64
  toolset and a Windows SDK. `clang-cl` needs their MSVC/CRT and SDK headers
  and libraries even though it does not use `cl.exe` to compile.
- `clang-cl`, `lld-link`, and `llvm-lib`, plus `jom` or `nmake`. The supplied
  conda environment installs the LLVM tools and `jom`; a separate LLVM
  installation can supply the LLVM tools when `nmake` is available.

Open an **x64 Native Tools Command Prompt for VS** before building. It sets
`INCLUDE`, `LIB`, and the other paths needed to find the SDK and MSVC files.
From that prompt, the conda route is:

```bat
conda env create -f conda-windows-environment.yml
conda activate aleathor-build
where clang-cl
where lld-link
where llvm-lib
where jom
set WINDOWS_CLANG_CL=1
python -m pip install --no-build-isolation --no-deps --force-reinstall .
```

Each `where` command should find the named tool. If the build reports missing
`vcruntime.h` or `windows.h`, check that the C++ toolset and Windows SDK are
installed and that the x64 developer prompt was opened before activating
conda. The switch works with an LLVM installation outside conda too: put its
tools on `PATH`, use the x64 developer prompt, and set `WINDOWS_CLANG_CL=1`.
tinypar uses Win32 threads and adds no external runtime dependency.

### VS Code notebooks and the Panel viewer

The default installation includes `jupyter_bokeh`, which enables the
Panel/Bokeh viewer's interactive output in VS Code, and `ipykernel`, which
makes the environment available as a notebook kernel. Select that environment
as the VS Code Jupyter kernel. The VS Code Python and Jupyter extensions must
also be enabled.

### Verify the Install

From the activated environment:

```bash
python -c "import aleathor, pyalea; print(aleathor.__version__); print(pyalea.PARALLEL_MAX_THREADS)"
python -m pip install -e ".[test]"
python -m pytest tests -x
```

## Conda-Forge Packaging

The `conda-*-environment.yml` files are optional developer environments, not
runtime requirements. A future conda-forge package should use a feedstock
recipe with conda-forge compiler macros such as `{{ compiler('c') }}` and
`{{ stdlib('c') }}`.
