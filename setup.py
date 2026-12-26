import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import warnings
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CCompilerError, ExecError, PlatformError

_BUILD_ERRORS = (CCompilerError, ExecError, PlatformError, OSError)
_RUST_EXTENSION = "openqml.sim._rust_kernels"


def _env_disabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


def _probe_compile_and_link(
    compiler, code: str, compile_args: list[str], link_args: list[str]
) -> bool:
    """Return True if a minimal C snippet compiles and links with the given flags."""
    if compiler is None or not callable(getattr(compiler, "compile", None)):
        return False
    if link_args and not callable(getattr(compiler, "link_shared_object", None)):
        return False
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "probe.c")
            with open(src_path, "w", encoding="utf-8") as handle:
                handle.write(code)
            objs = compiler.compile([src_path], output_dir=tmpdir, extra_postargs=compile_args)
            if link_args:
                out_bin = os.path.join(tmpdir, "probe.so")
                compiler.link_shared_object(objs, out_bin, extra_postargs=link_args)
        return True
    except (*_BUILD_ERRORS, AttributeError, TypeError):
        return False


def _detect_simd_flags(compiler, compiler_type: str) -> list[str]:
    if _env_disabled("OPENQML_NO_SIMD"):
        return []
    machine = platform.machine().lower()
    if machine not in {"x86_64", "amd64"}:
        return []
    # Portable distribution builds must NOT emit global AVX2 instructions (prevents SIGILL on
    # non-AVX2 CPUs); GCC/Clang use runtime CPUID dispatch via target("avx2,fma") in _cpu_kernels.c.
    if os.environ.get("OPENQML_NATIVE_ARCH", "").strip().lower() not in {"1", "true", "yes"}:
        return []
    if compiler_type == "msvc":
        candidates = [["/arch:AVX2"]]
    else:
        candidates = [["-march=native", "-mfma"], ["-mavx2", "-mfma"], ["-mavx2"]]
    avx2_probe = (
        "#include <immintrin.h>\n"
        "double probe_fn(double x) {\n"
        "  __m256d v = _mm256_set1_pd(x);\n"
        "  double out[4];\n"
        "  _mm256_storeu_pd(out, v);\n"
        "  return out[0];\n"
        "}\n"
    )
    for flags in candidates:
        base = ["-std=c99"] if compiler_type != "msvc" else []
        if _probe_compile_and_link(compiler, avx2_probe, base + flags, []):
            return flags
    return []


def _detect_openmp_flags(compiler, compiler_type: str) -> tuple[list[str], list[str]]:
    if _env_disabled("OPENQML_NO_OPENMP"):
        return [], []
    # Match the unsigned loop indices and atomic writes in the native kernels.
    # A compiler that rejects these forms can still build the serial extension.
    omp_probe = (
        "#include <omp.h>\n"
        "#include <stddef.h>\n"
        "int omp_probe_fn(int *result) {\n"
        "  int n = 0;\n"
        "  #pragma omp parallel for reduction(+:n)\n"
        "  for (size_t i = 0; i < 8; ++i) { n += (int)i; }\n"
        "  #pragma omp atomic write\n"
        "  *result = n;\n"
        "  return omp_get_max_threads();\n"
        "}\n"
    )
    if compiler_type == "msvc":
        for msvc_flag in ("/openmp:llvm", "/openmp"):
            if _probe_compile_and_link(compiler, omp_probe, [msvc_flag], []):
                return [msvc_flag], []
        return [], []

    candidates: list[tuple[list[str], list[str]]] = [
        (["-std=c99", "-fopenmp"], ["-fopenmp"]),
    ]
    if sys.platform == "darwin":
        omp_prefix = os.environ.get("OMP_PREFIX", "").strip()
        if not omp_prefix:
            try:
                omp_prefix = subprocess.check_output(
                    ["brew", "--prefix", "libomp"], stderr=subprocess.DEVNULL, text=True
                ).strip()
            except (OSError, subprocess.SubprocessError):
                omp_prefix = ""
        if omp_prefix:
            candidates.append(
                (
                    ["-std=c99", "-Xpreprocessor", "-fopenmp", f"-I{omp_prefix}/include"],
                    [f"-L{omp_prefix}/lib", "-lomp"],
                )
            )
        candidates.append((["-std=c99", "-Xpreprocessor", "-fopenmp"], ["-lomp"]))

    for c_flags, l_flags in candidates:
        if _probe_compile_and_link(compiler, omp_probe, c_flags, l_flags):
            return [f for f in c_flags if f != "-std=c99"], l_flags
    return [], []


class _OptionalBuildExt(build_ext):
    """Build the optional C99 and Rust libraries."""

    def run(self):
        try:
            super().run()
        except _BUILD_ERRORS as exc:
            if self.extensions and all(getattr(ext, "optional", False) for ext in self.extensions):
                warnings.warn(
                    f"Skipping optional native extensions ({exc}); "
                    "installing pure-Python fallback.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            raise

    def build_extensions(self):
        compiler_type = getattr(self.compiler, "compiler_type", "")
        simd_flags = _detect_simd_flags(self.compiler, compiler_type)
        omp_cflags, omp_lflags = _detect_openmp_flags(self.compiler, compiler_type)

        for ext in self.extensions:
            if ext.name == _RUST_EXTENSION:
                continue
            c_args = list(getattr(ext, "extra_compile_args", None) or ())
            l_args = list(getattr(ext, "extra_link_args", None) or ())
            if compiler_type != "msvc":
                if not any(arg.startswith("-std=") for arg in c_args):
                    c_args.append("-std=c99")
                if not any(arg.startswith("-O") for arg in c_args):
                    c_args.append("-O3")
            else:
                if not any(arg.startswith("/O") for arg in c_args):
                    c_args.append("/O2")
            for flag in simd_flags + omp_cflags:
                if flag not in c_args:
                    c_args.append(flag)
            for flag in omp_lflags:
                if flag not in l_args:
                    l_args.append(flag)
            ext.extra_compile_args = c_args
            ext.extra_link_args = l_args
        super().build_extensions()

    def build_extension(self, ext):
        try:
            if ext.name == _RUST_EXTENSION:
                self._build_rust(ext)
            else:
                super().build_extension(ext)
        except (*_BUILD_ERRORS, subprocess.CalledProcessError) as exc:
            if getattr(ext, "optional", False):
                warnings.warn(
                    f"Optional extension {ext.name!r} failed to build ({exc}); "
                    "continuing with pure-Python fallback.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            raise

    def _build_rust(self, ext):
        cargo = shutil.which("cargo")
        if cargo is None:
            raise PlatformError("Install the Rust toolchain to build OpenQML's Rust kernels.")
        directory = Path(self.build_temp) / "openqml-rust"
        name = {"win32": "openqml_kernels.dll", "darwin": "libopenqml_kernels.dylib"}.get(
            sys.platform, "libopenqml_kernels.so"
        )
        subprocess.run(
            [
                cargo,
                "build",
                "--manifest-path",
                ext.sources[0],
                "--target-dir",
                str(directory),
                "--release",
                "--locked",
                "--offline",
            ],
            check=True,
        )
        destination = Path(self.get_ext_fullpath(ext.name))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directory / "release" / name, destination)


require_native = _env_disabled("OPENQML_REQUIRE_NATIVE")
require_rust = _env_disabled("OPENQML_REQUIRE_RUST")
build_native = sys.implementation.name == "cpython" and not _env_disabled("OPENQML_PURE_PYTHON")
if require_native and not build_native:
    raise RuntimeError("OPENQML_REQUIRE_NATIVE requires CPython and a native-enabled build.")
if require_native and _env_disabled("OPENQML_NATIVE_ARCH"):
    raise RuntimeError("Distribution wheels must not use machine-specific compiler flags.")
if require_rust and not build_native:
    raise RuntimeError("OPENQML_REQUIRE_RUST requires a native-enabled CPython build.")
stable_abi = sys.version_info >= (3, 11) and not sysconfig.get_config_var("Py_GIL_DISABLED")
extensions = (
    [
        Extension(
            "openqml.sim._cpu_kernels",
            ["src/openqml/sim/_cpu_kernels.c"],
            depends=["src/openqml/sim/_state_transfer.h"],
            define_macros=[("Py_LIMITED_API", "0x030B0000")] if stable_abi else [],
            py_limited_api=stable_abi,
            optional=not require_native,
        )
    ]
    if build_native
    else []
)
if build_native and (require_rust or shutil.which("cargo")):
    extensions.append(
        Extension(
            _RUST_EXTENSION,
            ["rust/Cargo.toml"],
            py_limited_api=stable_abi,
            optional=not require_rust,
        )
    )

setup(
    ext_modules=extensions,
    cmdclass={"build_ext": _OptionalBuildExt},
    options={"bdist_wheel": {"py_limited_api": "cp311"}} if build_native and stable_abi else {},
)
