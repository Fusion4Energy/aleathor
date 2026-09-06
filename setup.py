# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

from pathlib import Path
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import subprocess
import os
import shutil
import sys
import numpy


IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
USE_OPENMP = os.environ.get("USE_OPENMP", "").strip() == "1"
CONDA_CLANG = os.environ.get("CONDA_CLANG", "").strip() == "1"
CONDA_PREFIX = os.environ.get("CONDA_PREFIX", "").strip()
LIBOMP_PREFIX = os.environ.get("LIBOMP_PREFIX", "").strip() or CONDA_PREFIX


def _uses_clang():
    """Return true when the requested C compiler is a clang frontend."""
    cc = os.environ.get("CC", "").strip()
    return CONDA_CLANG or "clang" in Path(cc).name.lower()

if IS_WINDOWS and CONDA_CLANG:
    # Tell setuptools/distutils to use the already-activated conda compiler
    # environment instead of probing for an installed Visual Studio.
    os.environ.setdefault("DISTUTILS_USE_SDK", "1")
    os.environ.setdefault("MSSdk", "1")

# Combined full library (core + all format modules). Same base name across
# toolchains: libalea_full.a from the GNU Makefile, libalea_full.lib from
# Makefile.msvc.
LIB_NAME = "libalea_full.lib" if IS_WINDOWS else "libalea_full.a"


class BuildExtWithLibrary(build_ext):
    """Custom build_ext that compiles the C library first."""

    def get_source_files(self):
        """Report real sources without treating the generated archive as one."""
        return [
            path for path in super().get_source_files()
            if Path(path).name != LIB_NAME
        ]

    def run(self):
        # Build the C library using its Makefile (GNU make) or Makefile.msvc.
        self._build_c_library()
        # Then build the Python extension (MSVC on Windows, the default
        # CPython toolchain elsewhere).
        super().run()

    def build_extensions(self):
        if IS_WINDOWS and CONDA_CLANG and self.compiler.compiler_type == "msvc":
            # conda's compiler activation exports CC=clang.exe and AR=llvm-ar.exe.
            # For CPython's MSVC ABI extension build we need the MSVC-compatible
            # LLVM frontends instead.  Initialize first: MSVCCompiler.initialize
            # assigns cl.exe/link.exe and would otherwise overwrite these values
            # when compile() is called.
            if not getattr(self.compiler, "initialized", True):
                self.compiler.initialize()
            self.compiler.cc = shutil.which("clang-cl.exe") or shutil.which("clang-cl") or "clang-cl"
            self.compiler.linker = shutil.which("lld-link.exe") or shutil.which("lld-link") or "lld-link"
            self.compiler.lib = shutil.which("llvm-lib.exe") or shutil.which("llvm-lib") or "llvm-lib"
            print(f"Python extension compiler: {self.compiler.cc}")
            print(f"Python extension linker: {self.compiler.linker}")
            print(f"Python extension librarian: {self.compiler.lib}")
        super().build_extensions()

    def _build_c_library(self):
        """Build libalea (core + modules + combined full library)."""
        print("Building libalea C library...")

        # Get absolute path to vendor directory.
        root = Path(__file__).parent.resolve()
        vendor = root / "csrc/libalea"

        if IS_WINDOWS:
            if CONDA_CLANG:
                # No-admin Windows path: a conda environment with clang-cl,
                # llvm-lib, jom, and the Windows SDK activation already on PATH.
                # Makefile.msvc skips the Visual Studio guard here.
                make_tool = os.environ.get("NMAKE", "").strip()
                if make_tool:
                    args = [make_tool]
                    if Path(make_tool).name.lower().startswith("jom"):
                        args.extend(["/J", "1"])
                elif shutil.which("jom"):
                    args = ["jom", "/J", "1"]
                else:
                    args = ["nmake", "/nologo"]
                args.extend([
                    "/f", "Makefile.msvc",
                    "CONDA_CLANG=1",
                    "RELEASE=1",
                ])
            else:
                # build-msvc.ps1 locates Visual Studio (vswhere), enters the x64
                # dev environment (vcvarsall), and runs `nmake /f Makefile.msvc`.
                # It self-bootstraps vcvars so it works outside a VS dev prompt.
                args = [
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(vendor / "build-msvc.ps1"),
                    "RELEASE=1",
                ]
            if USE_OPENMP:
                args.append("USE_OPENMP=1")
                if CONDA_CLANG:
                    # clang-cl's supported OpenMP spelling; -fopenmp (bare or
                    # via /clang:) is dropped in CL mode and loops stay serial.
                    args.append("OMP_FLAGS=/openmp")
                print("OpenMP support enabled")
            args.append("full")
        else:
            # Build command: always RELEASE=1, optionally USE_OPENMP=1.
            args = ["make", "RELEASE=1"]
            # Default to portable builds (safe for pip installs); users who
            # want -march=native can set PORTABLE=0.
            if os.environ.get("PORTABLE", "1").strip() != "0":
                args.append("PORTABLE=1")
            if USE_OPENMP:
                args.append("USE_OPENMP=1")
                if LIBOMP_PREFIX and "LIBOMP_PREFIX" not in os.environ:
                    args.append(f"LIBOMP_PREFIX={LIBOMP_PREFIX}")
                print("OpenMP support enabled")
            args.append("full")

        build_env = os.environ.copy()
        if not USE_OPENMP:
            build_env.pop("USE_OPENMP", None)

        print("libalea build command:", " ".join(args))
        clean_args = args[:-1] + ["clean"]
        clean_result = subprocess.run(
            clean_args,
            cwd=str(vendor),
            env=build_env,
            capture_output=True,
            text=True,
        )
        if clean_result.returncode != 0:
            print("STDOUT:", clean_result.stdout)
            print("STDERR:", clean_result.stderr)
            raise RuntimeError(f"Failed to clean C library: {clean_result.stderr}")

        result = subprocess.run(
            args,
            cwd=str(vendor),
            env=build_env,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            raise RuntimeError(f"Failed to build C library: {result.stderr}")

        if USE_OPENMP and IS_WINDOWS:
            output = f"{result.stdout}\n{result.stderr}"
            expected_flag = "/openmp" if CONDA_CLANG else "/openmp:llvm"
            if expected_flag not in output:
                print("STDOUT:", result.stdout)
                print("STDERR:", result.stderr)
                raise RuntimeError(
                    f"OpenMP requested, but libalea build output did not contain {expected_flag}"
                )

        print("C library built successfully")


def get_extension():
    """Create extension with paths resolved at setup time."""
    root = Path(__file__).parent.resolve()
    lib_path = str(root / "csrc" / "libalea" / "bin" / LIB_NAME)
    # The extension is an external libalea consumer: compile it exclusively
    # against installed/public headers.  The static archive remains a build
    # input, but headers below libalea/src are not part of this contract.
    include_dirs = ["csrc/libalea/include", numpy.get_include()]
    library_dirs = ["csrc/libalea/bin"]
    binding_dependencies = sorted(
        str(path.relative_to(root))
        for path in (root / "src/aleathor/_binding").glob("_bind_*.c")
    )
    binding_dependencies.extend(sorted(
        str(path.relative_to(root))
        for path in (root / "csrc/libalea/include").glob("*.h")
    ))
    binding_dependencies.append(str(Path(lib_path).relative_to(root)))

    # The full archive must be pulled in WHOLE so the linker overrides weak
    # stubs with the strong module implementations.
    if IS_WINDOWS:
        # MSVC: /std:c11 + /O2, and /WHOLEARCHIVE to force-include every object.
        compile_args = ["/std:c11", "/O2"]
        link_args = [f"/WHOLEARCHIVE:{lib_path}"]
        libraries = []  # math is in the MSVC CRT; no -lm
        if USE_OPENMP:
            # clang-cl silently drops -fopenmp (bare or via /clang:); /openmp
            # is its supported alias and lowers pragmas into __kmpc_* calls.
            compile_args.append("/openmp" if CONDA_CLANG else "/openmp:llvm")
            if LIBOMP_PREFIX:
                omp_prefix = Path(LIBOMP_PREFIX)
                omp_import_lib = None
                omp_includes = [
                    omp_prefix / "Library" / "include",
                    omp_prefix / "include",
                ]
                omp_libs = [
                    omp_prefix / "Library" / "lib",
                    omp_prefix / "lib",
                ]
                for omp_include in omp_includes:
                    if omp_include.exists():
                        include_dirs.append(str(omp_include))
                        break
                for omp_lib in omp_libs:
                    if omp_lib.exists():
                        library_dirs.append(str(omp_lib))
                        break
                if library_dirs[-1] != "csrc/libalea/bin":
                    import_libs = [
                        Path(library_dirs[-1]) / "libomp.lib",
                        Path(library_dirs[-1]) / "libomp140.x86_64.lib",
                        Path(library_dirs[-1]) / "omp.lib",
                    ]
                    for import_lib in import_libs:
                        if import_lib.exists():
                            link_args.append(str(import_lib))
                            omp_import_lib = import_lib
                            break
                    else:
                        if CONDA_CLANG:
                            raise RuntimeError(
                                f"OpenMP requested, but no libomp import library was found in {library_dirs[-1]}"
                            )
                        libraries.append("libomp")
                else:
                    if CONDA_CLANG:
                        raise RuntimeError(
                            f"OpenMP requested, but no OpenMP library directory was found under {omp_prefix}"
                        )
                    libraries.append("libomp")
                if omp_import_lib:
                    print(f"Windows OpenMP import library: {omp_import_lib}")
    elif IS_MACOS:
        # Apple ld64 does not support --whole-archive; use -force_load.
        compile_args = ["-std=c11", "-O2"]
        link_args = [f"-Wl,-force_load,{lib_path}"]
        libraries = ["m"]
        if USE_OPENMP:
            compile_args.extend(["-Xpreprocessor", "-fopenmp"])
            if LIBOMP_PREFIX:
                compile_args.append(f"-I{LIBOMP_PREFIX}/include")
                link_args.append(f"-L{LIBOMP_PREFIX}/lib")
            libraries.append("omp")
    else:
        compile_args = ["-std=c11", "-O2"]
        link_args = [
            "-Wl,--whole-archive",
            lib_path,
            "-Wl,--no-whole-archive",
        ]
        libraries = ["m"]
        if USE_OPENMP:
            compile_args.append("-fopenmp")
            link_args.append("-fopenmp")
            if LIBOMP_PREFIX:
                compile_args.append(f"-I{LIBOMP_PREFIX}/include")
                link_args.append(f"-L{LIBOMP_PREFIX}/lib")
            if _uses_clang():
                libraries.append("omp")

    return Extension(
        name="_alea",
        sources=["src/aleathor/_binding/aleathor_binding.c"],
        depends=binding_dependencies,
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )


setup(
    ext_modules=[get_extension()],
    cmdclass={"build_ext": BuildExtWithLibrary},
)
