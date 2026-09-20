# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

from pathlib import Path
from setuptools import setup, Extension, find_packages
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist
import json
import platform
import re
import subprocess
import os
import shutil
import sys
import shlex
import numpy


IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
WINDOWS_CLANG_CL = os.environ.get("WINDOWS_CLANG_CL", "").strip() == "1"
USE_MPI = os.environ.get("USE_MPI", "0").strip() == "1"
MPICC = os.environ.get("MPICC", "mpicc")
PORTABLE = os.environ.get("PORTABLE", "1").strip() != "0"
if USE_MPI and IS_WINDOWS:
    raise RuntimeError("USE_MPI=1 is not supported by the Windows build yet")

if IS_WINDOWS and WINDOWS_CLANG_CL:
    # Use the active Windows compiler environment instead of probing for an
    # installed Visual Studio toolchain.
    os.environ.setdefault("DISTUTILS_USE_SDK", "1")
    os.environ.setdefault("MSSdk", "1")

# Combined full library (core + all format modules). Same base name across
# toolchains: libalea_full.a from the GNU Makefile, libalea_full.lib from
# Makefile.msvc.
LIB_NAME = "libalea_full.lib" if IS_WINDOWS else "libalea_full.a"


def native_source_info(root, *, require_clean=False):
    """Preserve the native revision when a source archive loses Git metadata."""
    saved = root / "_native_source.json"
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    vendor = root / "csrc/libalea"
    if not (vendor / ".git").exists():
        raise RuntimeError("Missing libalea provenance; use a recursive checkout or aleathor sdist")
    dirty = subprocess.run(
        ["git", "-C", str(vendor), "diff", "--quiet", "HEAD", "--"],
        check=False,
    ).returncode
    if dirty and require_clean:
        raise RuntimeError(
            "libalea has uncommitted tracked changes; land them upstream and "
            "update the aleathor submodule pin before building an sdist")
    commit = subprocess.run(
        ["git", "-C", str(vendor), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"libalea_commit": commit, "libalea_dirty": bool(dirty)}


class SourceDistribution(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        info = native_source_info(
            Path(__file__).parent.resolve(), require_clean=True)
        (Path(base_dir) / "_native_source.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8")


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
        self.force = True  # Source installs rebuild the binding as well as the engine.
        super().run()
        info = native_source_info(Path(__file__).parent.resolve())
        info.update({
            "libalea_version": ".".join(
                re.search(r"^#define ALEA_VERSION_" + part + r"\s+(\d+)",
                          (Path(__file__).parent / "csrc/libalea/include/alea.h").read_text(),
                          re.MULTILINE).group(1)
                for part in ("MAJOR", "MINOR", "PATCH")
            ),
            "build_origin": "source",
            "portable": PORTABLE,
            "portable_applies": not IS_WINDOWS,
            "mpi": USE_MPI,
            "mpicc": MPICC if USE_MPI else None,
            "native_build_commands": self.native_build_commands,
            "extension_compiler": getattr(self.compiler, "compiler_so", None)
                or getattr(self.compiler, "cc", None),
            "python_version": platform.python_version(),
            "numpy_build_version": numpy.__version__,
            "platform": sys.platform,
        })
        target = Path(self.get_ext_fullpath("pyalea._alea")).parent
        (target / "_build_info.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8")

    def build_extensions(self):
        if IS_WINDOWS and WINDOWS_CLANG_CL and self.compiler.compiler_type == "msvc":
            # The active environment may export CC=clang.exe and AR=llvm-ar.exe.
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
            if WINDOWS_CLANG_CL:
                # Use clang-cl and llvm-lib from the active environment, plus
                # jom or nmake and Windows SDK/MSVC headers and libraries.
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
                    "WINDOWS_CLANG_CL=1",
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
            # aleathor always enables libalea's native tinypar backend.
            args = ["make", "RELEASE=1", "TINYPAR_BACKEND=native"]
            # Default to portable builds (safe for pip installs); users who
            # want -march=native can set PORTABLE=0.
            args.append(f"PORTABLE={int(PORTABLE)}")
            args.append("CC=" + os.environ.get("CC", "gcc"))
            args.append("full")

        build_env = os.environ.copy()
        self.native_build_commands = [args.copy()]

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
            cluster_args = args[:-1] + ["USE_MPI=1", f"MPICC={MPICC}", "cluster"]
            self.native_build_commands.append(cluster_args.copy())
            result = subprocess.run(cluster_args, cwd=str(vendor), env=build_env,
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"MPI cluster build failed: {result.stdout}\n{result.stderr}")

        print("C library built successfully")


class BuildPyWithBundledPyAlea(build_py):
    """Include libalea's public Python facade in aleathor distributions."""

    def run(self):
        super().run()
        source = Path("csrc/libalea/bindings/python/package/pyalea")
        target = Path(self.build_lib) / "pyalea"
        self.mkpath(str(target))
        for name in ("__init__.py", "__init__.pyi", "py.typed"):
            self.copy_file(str(source / name), str(target / name))


def get_extension():
    """Create extension with paths resolved at setup time."""
    root = Path(__file__).parent.resolve()
    lib_path = str(root / "csrc" / "libalea" / "bin" / LIB_NAME)
    # The extension is an external libalea consumer: compile it exclusively
    # against installed/public headers.  The static archive remains a build
    # input, but headers below libalea/src are not part of this contract.
    include_dirs = ["csrc/libalea/include", numpy.get_include()]
    library_dirs = ["csrc/libalea/bin"]
    binding_root = root / "csrc/libalea/bindings/python"
    binding_dependencies = sorted(
        str(path.relative_to(root))
        for path in (binding_root / "src").glob("_bind_*.c")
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
        compile_args.append("-DPYALEA_USE_MPI=1")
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
        name="pyalea._alea",
        sources=["csrc/libalea/bindings/python/src/pyalea_binding.c"],
        depends=binding_dependencies,
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )


setup(
    packages=find_packages(where="src") + ["pyalea"],
    package_dir={
        "": "src",
        "pyalea": "csrc/libalea/bindings/python/package/pyalea",
    },
    package_data={
        "aleathor.viewer.panel": ["styles.css"],
        "pyalea": ["*.pyi", "py.typed"],
    },
    ext_modules=[get_extension()],
    cmdclass={
        "build_ext": BuildExtWithLibrary,
        "build_py": BuildPyWithBundledPyAlea,
        "sdist": SourceDistribution,
    },
)
