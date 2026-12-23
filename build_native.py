"""Build in-place CPython extensions with Zig or the system C++ compiler."""
from pathlib import Path
import subprocess
import sys
import sysconfig

import pybind11


def compile_cpp(source, name):
    out = Path(str(name) + sysconfig.get_config_var("EXT_SUFFIX"))
    flags = ["-std=c++17", "-O2", "-DNDEBUG", "-shared",
             "-I" + sysconfig.get_path("include"), "-I" + pybind11.get_include()]
    if sys.platform == "win32":
        compiler = [sys.executable, "-m", "ziglang", "c++"]
        lib = f"python{sys.version_info.major}{sys.version_info.minor}.lib"
        flags.append(str(Path(sys.base_prefix) / "libs" / lib))
    else:
        compiler = ["c++"]
        flags += ["-fPIC", "-fvisibility=hidden"]
        if sys.platform == "darwin":
            flags += ["-undefined", "dynamic_lookup"]
    subprocess.run([*compiler, *flags, str(source), "-o", str(out)], check=True)


if __name__ == "__main__":
    compile_cpp("native/features.cpp", "_wb_features")
