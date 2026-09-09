<!--
SPDX-FileCopyrightText: 2026 F4E

SPDX-License-Identifier: EUPL-1.2
-->

# Installation

aleathor builds a Python extension against the bundled `libalea` C library.
Source installs therefore need both Python packaging tools and a C toolchain.
On Windows, GitHub Releases also provide prebuilt wheels for the supported
release Python versions.

## Prebuilt Windows Release Wheels

GitHub Releases provide Windows x64 wheels for Python 3.12, 3.13, and 3.14.
Choose the asset matching the Python version in the target environment.

There are two Windows release variants:

| Asset | Toolchain | OpenMP | Install style |
|-------|-----------|--------|---------------|
| `aleathor-...-cp312-...-win_amd64.whl`, `cp313`, `cp314` | Visual Studio/MSVC | disabled | install the `.whl` directly with pip |
| `aleathor-windows-py3.12-conda-openmp.zip`, `py3.13`, `py3.14` | conda-forge `clang-cl` targeting the MSVC ABI | enabled | extract the zip, create the bundled conda runtime environment, then install the wheel inside |

For a normal Windows install without OpenMP, use the direct MSVC wheel:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .\aleathor-<version>-cp313-cp313-win_amd64.whl
```

For the conda OpenMP release zip:

```powershell
Expand-Archive .\aleathor-windows-py3.13-conda-openmp.zip -DestinationPath .\aleathor-windows-py3.13-conda-openmp
cd .\aleathor-windows-py3.13-conda-openmp
conda env create -f conda-runtime-environment.yml
conda activate aleathor-runtime
python -m pip install .\aleathor-<version>-1condaopenmp-cp313-cp313-win_amd64.whl
```

Verify the installed wheel and OpenMP flags:

```powershell
python -c "import aleathor, _alea; print(aleathor.__version__); print(_alea.__file__); print(_alea.OPENMP_ENABLED); print(_alea.BINDING_OPENMP_ENABLED)"
```

The direct MSVC wheels report `0` for both OpenMP flags. The conda OpenMP
wheels report `1` for both flags and require the conda runtime environment from
the zip.

## Source Builds

### Get the Source

Clone with submodules so `csrc/libalea` is present:

```bash
git clone --recurse-submodules https://github.com/giovanni-mariano/aleathor.git
cd aleathor
```

If the repository was already cloned without submodules:

```bash
git submodule update --init --recursive
```

The default editable install is:

```bash
python -m pip install -e .
```

### VS Code notebooks and the Panel viewer

The default installation includes `jupyter_bokeh`, which enables the
Panel/Bokeh viewer's interactive output in VS Code, and `ipykernel`, which
makes the environment available as a notebook kernel. Select that environment
as the VS Code Jupyter kernel. The VS Code Python and Jupyter extensions
(including Jupyter Notebook Renderers) must also be enabled.

The viewer detects browser capabilities after it is displayed. In JupyterLab,
Jupyter Notebook, and a Panel server it offers element fullscreen when the
browser supports it. When fullscreen is unavailable, including in VS Code,
the normal **Controls** toggle is the supported way to collapse the control
rail; the viewer does not attempt to control the VS Code window.

For a source build from PyPI:

```bash
python -m pip install --no-binary aleathor aleathor
```

### Build Options

These environment variables are read by `setup.py`:

| Variable | Default | Effect |
|----------|---------|--------|
| `PORTABLE` | `1` | Uses portable release flags. Set `PORTABLE=0` to allow `-march=native` on GNU-style builds. Do not distribute wheels built with `PORTABLE=0`. |
| `USE_OPENMP` | unset | Set to `1` to compile `libalea` and the Python extension with OpenMP. |
| `LIBOMP_PREFIX` | unset | Prefix containing `include/` and `lib/` for clang/libomp OpenMP builds. If unset, aleathor uses `CONDA_PREFIX` when available. |
| `CONDA_CLANG` | unset | Windows only. Set to `1` to use an activated conda `clang-cl` toolchain instead of Visual Studio discovery. |

### Linux

Install Python, pip, a C compiler, and make. On Debian/Ubuntu:

```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv build-essential
```

Create an environment and install:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip "setuptools>=77" wheel
python -m pip install -e .
```

OpenMP with gcc:

```bash
USE_OPENMP=1 python -m pip install -e .
```

OpenMP with clang needs a `libomp` runtime. If it is installed in a non-standard
prefix, pass it explicitly:

```bash
CC=clang USE_OPENMP=1 LIBOMP_PREFIX=/opt/libomp python -m pip install -e .
```

#### Linux with Conda

Use this path when you cannot install system compiler packages. The conda
environment provides Python, aleathor's runtime dependencies, pytest, `make`,
OpenMP support, and a conda-forge C compiler activation package.

```bash
conda env create -f conda-linux-environment.yml
conda activate aleathor-build
python -m pip install -e .
```

OpenMP:

```bash
USE_OPENMP=1 python -m pip install -e .
```

### macOS

Install Xcode command-line tools and Python:

```bash
xcode-select --install
```

With Homebrew Python:

```bash
brew install python
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip "setuptools>=77" wheel
python -m pip install -e .
```

OpenMP with Apple Clang requires `libomp`:

```bash
brew install libomp
USE_OPENMP=1 python -m pip install -e .
```

If Homebrew is not on the default path, pass the prefix:

```bash
USE_OPENMP=1 LIBOMP_PREFIX="$(brew --prefix libomp)" python -m pip install -e .
```

#### macOS with Conda

Use this path when you want a conda-managed compiler, Python environment, and
OpenMP runtime. macOS builds may still require Apple SDK headers to be visible
to the compiler.

```bash
conda env create -f conda-macos-environment.yml
conda activate aleathor-build
python -m pip install -e .
```

OpenMP uses `llvm-openmp` from the active conda environment:

```bash
USE_OPENMP=1 python -m pip install -e .
```

### Windows with MSVC

Use this path when you want to build from source with Visual Studio Build Tools
or an existing Visual Studio installation. It is the standard non-conda Windows
build route and may require administrator privileges to install the toolchain.
The release workflow uses this path for the direct Windows wheels with OpenMP
disabled.

Install:

- Python 3.10 or newer
- Visual Studio 2019 or newer, or Build Tools for Visual Studio
- the C++ x64 toolset
- the Windows SDK
- for OpenMP, the Visual Studio LLVM/OpenMP runtime component

Then from PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip "setuptools>=77" wheel
python -m pip install -e .
```

OpenMP:

```powershell
$env:USE_OPENMP = "1"
python -m pip install -e .
```

On this path, `setup.py` runs `csrc\libalea\build-msvc.ps1`. That wrapper
locates Visual Studio, enters the x64 developer environment, builds
`libalea_full.lib`, and then lets setuptools build the `_alea` extension.

### Windows with Conda

Use this path when you do not have administrator privileges for Visual Studio
Build Tools, or when you want a conda-managed OpenMP runtime. The conda
environment must provide an MSVC-compatible clang toolchain: `clang-cl`,
`llvm-lib`, `lld-link`, `jom`, Windows SDK headers and libraries, and the OpenMP
runtime when `USE_OPENMP=1`. The release workflow uses this path for the conda
OpenMP Windows zip assets.

Create and activate the provided environment:

```bat
conda env create -f conda-windows-environment.yml
conda activate aleathor-build
```

The environment file installs Python, aleathor's runtime dependencies, pytest,
the conda-forge Windows clang toolchain, LLVM OpenMP, and `jom`.

If you prefer to create the environment manually, install the conda compiler
packages available for your channel. With conda-forge, this is typically:

```bat
conda create -n aleathor-build -c conda-forge python=3.12 pip "setuptools>=77" wheel numpy matplotlib pytest clang_win-64 llvm-openmp jom
conda activate aleathor-build
```

Check that the required tools are visible:

```bat
where clang-cl
where llvm-lib
where lld-link
where jom
```

Build with the conda toolchain:

```bat
set CONDA_CLANG=1
python -m pip install --no-build-isolation --no-deps --force-reinstall .
```

Build with OpenMP:

```bat
set CONDA_CLANG=1
set USE_OPENMP=1
python -m pip install --no-build-isolation --no-deps --force-reinstall .
```

`CONDA_CLANG=1` makes aleathor skip Visual Studio discovery and use the already
activated conda environment. `LIBOMP_PREFIX` defaults to `CONDA_PREFIX`, so the
OpenMP headers and libraries from the environment are used automatically when
the package layout follows the usual `include/` and `lib/` convention.

### Verify the Install

From the activated environment:

```bash
python -c "import aleathor; print(aleathor.__version__)"
python -m pytest tests -x
```

The test command needs the optional test dependencies:

```bash
python -m pip install -e ".[test]"
```

## Conda-Forge Packaging

The `conda-*-environment.yml` files are for user source builds. A future
conda-forge package should use a feedstock recipe with conda-forge compiler
macros such as `{{ compiler('c') }}` and `{{ stdlib('c') }}` instead of these
environment files.
