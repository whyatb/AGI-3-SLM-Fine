"""Shared interpreter check, usable before any application packages are installed."""

import argparse
import json
import platform
import struct
import sys
import sysconfig


def runtime_info():
    return {
        "executable": sys.executable,
        "version": platform.python_version(),
        "major": sys.version_info.major,
        "minor": sys.version_info.minor,
        "bits": struct.calcsize("P") * 8,
        "machine": platform.machine(),
        "implementation": platform.python_implementation(),
        "free_threaded": bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
    }


def validate_runtime(info):
    if (info["major"], info["minor"]) < (3, 12):
        raise RuntimeError("ChatEMT requires Python 3.12 or newer.")
    if info["bits"] != 64 or info["machine"].lower() not in ("amd64", "x86_64"):
        raise RuntimeError("Use the 64-bit x64 Python installer for this Windows/NVIDIA package.")
    if info["implementation"] != "CPython" or info["free_threaded"]:
        raise RuntimeError("Use standard CPython, not a free-threaded or alternative interpreter build, for the pinned CUDA packages.")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    info = validate_runtime(runtime_info())
    print(json.dumps(info) if args.json else f"Python {info['version']} x64: {info['executable']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"PYTHON CHECK FAILED: {error}", file=sys.stderr)
        sys.exit(1)
