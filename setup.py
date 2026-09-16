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
import shlex
import numpy


IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
CONDA_CLANG = os.environ.get("CONDA_CLANG", "").strip() == "1"
USE_MPI = os.environ.get("USE_MPI", "0").strip() == "1"
MPICC = os.environ.get("MPICC", "mpicc")
if USE_MPI and IS_WINDOWS:
    raise RuntimeError("USE_MPI=1 is not supported by the Windows build yet")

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
            if Path(path).name not in (LIB_NAME, "libalea_cluster.a")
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
            args.append("TINYPAR_BACKEND=native")
            args.append("full")
        else:
            # AleaTHOR always enables libalea's native tinypar backend.
            args = ["make", "RELEASE=1", "TINYPAR_BACKEND=native"]
            # Default to portable builds (safe for pip installs); users who
            # want -march=native can set PORTABLE=0.
            if os.environ.get("PORTABLE", "1").strip() != "0":
                args.append("PORTABLE=1")
            args.append("full")

        build_env = os.environ.copy()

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

        if USE_MPI:
            cluster_args = ["make", "RELEASE=1", "TINYPAR_BACKEND=native",
                            "USE_MPI=1", f"MPICC={MPICC}", "cluster"]
            result = subprocess.run(cluster_args, cwd=str(vendor), env=build_env,
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"MPI cluster build failed: {result.stdout}\n{result.stderr}")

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
    elif IS_MACOS:
        # Apple ld64 does not support --whole-archive; use -force_load.
        compile_args = ["-std=c11", "-O2"]
        link_args = [f"-Wl,-force_load,{lib_path}"]
        libraries = ["m"]
        compile_args.append("-pthread")
        link_args.append("-pthread")
    else:
        compile_args = ["-std=c11", "-O2"]
        link_args = [
            "-Wl,--whole-archive",
            lib_path,
            "-Wl,--no-whole-archive",
        ]
        libraries = ["m"]
        compile_args.append("-pthread")
        link_args.append("-pthread")

    if USE_MPI:
        compile_args.append("-DALEATHOR_USE_MPI=1")
        cluster_path = str(root / "csrc/libalea/bin/libalea_cluster.a")
        # The cluster archive refers to core symbols in libalea_full.a.
        link_args.extend([cluster_path, lib_path])
        compile_probe = subprocess.run([MPICC, "--showme:compile"],
                                       capture_output=True, text=True)
        link_probe = subprocess.run([MPICC, "--showme:link"],
                                    capture_output=True, text=True)
        if compile_probe.returncode == 0 and link_probe.returncode == 0:
            compile_args.extend(shlex.split(compile_probe.stdout))
            link_args.extend(shlex.split(link_probe.stdout))
        else:
            # MPICH wrappers commonly expose the underlying command via -show.
            probe = subprocess.run([MPICC, "-show"], capture_output=True, text=True)
            if probe.returncode != 0:
                raise RuntimeError(f"MPI wrapper {MPICC} cannot report compiler flags: {probe.stderr}")
            flags = shlex.split(probe.stdout)[1:]
            compile_args.extend(flag for flag in flags
                                if flag.startswith(("-I", "-D", "-U", "-f", "-pthread")))
            link_args.extend(flag for flag in flags
                             if flag.startswith(("-L", "-l", "-Wl,", "-f", "-pthread")))
        binding_dependencies.append(str(Path(cluster_path).relative_to(root)))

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
