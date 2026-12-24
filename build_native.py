"""Build the standalone C++ simulator and optional PyTorch feature bridge."""
from pathlib import Path
import argparse
import subprocess
import sys
import sysconfig


def compile_cpp(source, name):
    import pybind11
    out = Path(str(name) + sysconfig.get_config_var("EXT_SUFFIX"))
    flags = ["-std=c++17", "-O2", "-DNDEBUG", "-Werror=int-to-pointer-cast", "-shared",
             "-I" + sysconfig.get_path("include"), "-I" + pybind11.get_include()]
    if sys.platform == "win32":
        if sys.maxsize > 2**32:
            flags.append("-DMS_WIN64")
        compiler = [sys.executable, "-m", "ziglang", "c++"]
        lib = f"python{sys.version_info.major}{sys.version_info.minor}.lib"
        flags.append(str(Path(sys.base_prefix) / "libs" / lib))
    else:
        compiler = ["c++"]
        flags += ["-fPIC", "-fvisibility=hidden"]
        if sys.platform == "darwin":
            flags += ["-undefined", "dynamic_lookup"]
    subprocess.run([*compiler, *flags, str(source), "-o", str(out)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    import os
    os.chdir(Path(__file__).resolve().parent)
    out = Path("build")
    out.mkdir(exist_ok=True)
    if not args.features_only:
        # Old Cython extensions take precedence over Python reference files.
        legacy = ["battle", "mechanics", "card_modes", "amulets", "catalog", "rl_api", "_wb_combat"]
        legacy += [str(p.with_suffix("")) for p in Path("engine").glob("*.py") if p.stem != "__init__"]
        for name in legacy:
            Path(name + suffix).unlink(missing_ok=True)
        if args.clean:
            for name in ("wb_sim.dll", "libwb_sim.so", "libwb_sim.dylib", "wb_sim", "wb_sim.exe"):
                (out / name).unlink(missing_ok=True)
        elif sys.platform == "win32":
            import ziglang
            zig = Path(ziglang.__file__).parent / "zig.exe"
            subprocess.run(["powershell.exe", "-NoProfile", "-File", "native/scripts/build.ps1",
                            "-Zig", str(zig)], check=True)
        else:
            subprocess.run(["cmake", "-S", "native", "-B", "build/cmake",
                            f"-DWB_OUTPUT={out.resolve()}", "-DCMAKE_BUILD_TYPE=Release"],
                           check=True)
            subprocess.run(["cmake", "--build", "build/cmake", "--parallel", str(args.jobs)], check=True)
    if args.clean:
        Path("_wb_features" + suffix).unlink(missing_ok=True)
    else:
        compile_cpp("native/features/features.cpp", out / "_wb_features")
        (out / ("_wb_features" + suffix)).replace("_wb_features" + suffix)


if __name__ == "__main__":
    main()
