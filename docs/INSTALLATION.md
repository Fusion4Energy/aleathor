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
python -c "import aleathor, _alea; print(aleathor.__version__); print(_alea.__file__); print(_alea.PARALLEL_MAX_THREADS)"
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

For a source build from PyPI:

```bash
python -m pip install --no-binary aleathor aleathor
```

### Build Options

These environment variables are read by `setup.py`:

| Variable | Default | Effect |
|----------|---------|--------|
| `PORTABLE` | `1` | Uses portable release flags. Set `PORTABLE=0` to allow `-march=native` on GNU-style builds. Do not distribute wheels built with `PORTABLE=0`. |
| `USE_MPI` | `0` | Set to `1` for an MPI-enabled source build on Unix. Release wheels use `0`. |
| `MPICC` | `mpicc` | MPI compiler wrapper used when `USE_MPI=1`. |
| `CONDA_CLANG` | unset | Windows only. Set to `1` to use an activated conda `clang-cl` toolchain instead of Visual Studio discovery. |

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

Install Python 3.10 or newer, Visual Studio 2019 or newer (or Build Tools for
Visual Studio), the C++ x64 toolset, and the Windows SDK. Then run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip "setuptools>=77" wheel
python -m pip install -e .
```

`setup.py` runs `csrc\libalea\build-msvc.ps1`, which locates Visual Studio,
enters the x64 developer environment, builds `libalea_full.lib`, and then lets
setuptools build the `_alea` extension.

### Windows with Conda

Conda is not required at runtime. This optional path provides an
MSVC-compatible clang toolchain for users without a separately installed
Visual Studio toolchain:

```bat
conda env create -f conda-windows-environment.yml
conda activate aleathor-build
set CONDA_CLANG=1
python -m pip install --no-build-isolation --no-deps --force-reinstall .
```

The environment provides `clang-cl`, `llvm-lib`, `lld-link`, `jom`, and the
Windows SDK headers and libraries. tinypar uses Win32 threads and adds no
external runtime dependency.

### VS Code notebooks and the Panel viewer

The default installation includes `jupyter_bokeh`, which enables the
Panel/Bokeh viewer's interactive output in VS Code, and `ipykernel`, which
makes the environment available as a notebook kernel. Select that environment
as the VS Code Jupyter kernel. The VS Code Python and Jupyter extensions must
also be enabled.

### Verify the Install

From the activated environment:

```bash
python -c "import aleathor, _alea; print(aleathor.__version__); print(_alea.PARALLEL_MAX_THREADS)"
python -m pip install -e ".[test]"
python -m pytest tests -x
```

## Conda-Forge Packaging

The `conda-*-environment.yml` files are optional developer environments, not
runtime requirements. A future conda-forge package should use a feedstock
recipe with conda-forge compiler macros such as `{{ compiler('c') }}` and
`{{ stdlib('c') }}`.
