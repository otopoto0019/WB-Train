"""Build in-place CPython extensions with Zig or the system C++ compiler."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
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


def simulator_sources():
    root = ["battle", "mechanics", "card_modes", "amulets", "catalog", "rl_api"]
    return [Path(m + ".py") for m in root] + sorted(
        p for p in Path("engine").glob("*.py") if p.stem != "__init__")


def build_module(source):
    name = Path("build/native") / source.stem
    cpp = name.with_suffix(".cpp")
    print("Compiling", source, flush=True)
    subprocess.run([sys.executable, "-m", "cython", "--cplus", "-3",
                    "-X", "annotation_typing=False", "-o", str(cpp), str(source)], check=True)
    compile_cpp(cpp, name)
    return name, source.with_suffix("")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--clean", action="store_true", help="Remove installed extensions for this ABI")
    args = parser.parse_args()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    sources = [] if args.features_only else simulator_sources()
    extra = ["_wb_features"] if args.features_only else ["_wb_features", "_wb_combat"]
    if args.clean:
        for name in extra + [str(p.with_suffix("")) for p in sources]:
            Path(name + suffix).unlink(missing_ok=True)
        return
    stage = Path("build/native")
    stage.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        modules = list(pool.map(build_module, sources))
    for name in extra:
        compile_cpp(Path("native") / (name[4:] + ".cpp"), stage / name)
        modules.append((stage / name, Path(name)))
    for compiled, target in modules:
        Path(str(compiled) + suffix).replace(str(target) + suffix)


if __name__ == "__main__":
    main()
