"""Build or verify a source-only Windows/NVIDIA package, using no external libraries."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = "ChatEMT"
# An explicit list prevents local data or newly added private files from leaking.
SOURCE_FILES = (
    ".gitignore", ".github/workflows/checks.yml", "VERSION", "README.md", "QUICKSTART.md",
    "THIRD_PARTY_NOTICES.md", "Setup ChatEMT.cmd", "Start ChatEMT.cmd", "setup.ps1", "start.ps1",
    "config.example.json", "requirements.txt", "requirements-lock.txt", "requirements-dev.txt",
    "requirements-api-tests.txt", "app/__init__.py", "app/main.py", "app/settings.py",
    "app/schemas.py", "app/prompts.py", "app/model_harness.py", "app/chat_store.py", "app/scope.py",
    "app/static/index.html", "app/static/styles.css", "app/static/app.js", "app/static/history.js",
    "app/static/formatting.js", "app/static/palettes.html", "app/static/palettes.css",
    "scripts/download_model.py", "scripts/check_install.py", "scripts/build_package.py",
    "scripts/python_runtime.py", "scripts/python_detection.ps1",
    "scripts/model_smoke_test.py", "scripts/scope_smoke_test.py", "scripts/offline_verification_server.py",
    "scripts/run_benchmark.py", "scripts/compare_benchmarks.py",
    "benchmark/__init__.py", "benchmark/scoring.py", "benchmark/cases.json", "benchmark/README.md", "tests/test_benchmark.py",
    "docs/CODE_WALKTHROUGH.md", "docs/GITHUB_SETUP.md",
    "tests/__init__.py", "tests/test_api.py", "tests/test_chat_history.py",
    "tests/test_package.py", "tests/test_python_runtime.py", "tests/test_scope.py", "tests/scope_cases.json", "tests/history_context.test.mjs",
)


def literal_setting(path, name):
    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing {name} in {path.name}")


def build_package(project_root, output_directory):
    project_root = Path(project_root).resolve()
    version = (project_root / "VERSION").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("VERSION must contain a major.minor.patch number.")
    contents = {}
    for name in SOURCE_FILES:
        source = project_root / name
        if source.is_symlink() or not source.resolve().is_relative_to(project_root):
            raise ValueError(f"Package source must stay inside the project: {name}")
        contents[name] = source.read_bytes()  # Missing required files fail before creating a ZIP.
    manifest = {
        "version": version,
        "target": "Windows x64 / Python 3.12+ with compatible dependency wheels / NVIDIA CUDA 12.8 / native bfloat16",
        "model": "Qwen/Qwen3.5-2B",
        "default_model_revision": literal_setting(project_root / "scripts/download_model.py", "BASELINE_REVISION"),
        "system_prompt_version": literal_setting(project_root / "app/prompts.py", "SYSTEM_PROMPT_VERSION"),
        "scope_prompt_version": literal_setting(project_root / "app/scope.py", "SCOPE_PROMPT_VERSION"),
        "scope_other_threshold": literal_setting(project_root / "app/scope.py", "SCOPE_OTHER_THRESHOLD"),
        "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in contents.items()},
    }
    contents["PACKAGE_MANIFEST.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    archive = output_directory / f"ChatEMT-{version}-windows-nvidia.zip"
    temporary = archive.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as package:
            for name, data in sorted(contents.items()):
                entry = zipfile.ZipInfo(f"{ARCHIVE_ROOT}/{name}", date_time=(2026, 11, 14, 0, 0, 0))
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.external_attr = 0o100644 << 16
                package.writestr(entry, data)
        verify_package(temporary)
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{checksum}  {archive.name}\n", encoding="utf-8")
    return archive


def verify_package(archive):
    with zipfile.ZipFile(archive) as package:
        names = package.namelist()
        manifest_name = f"{ARCHIVE_ROOT}/PACKAGE_MANIFEST.json"
        manifest = json.loads(package.read(manifest_name))
        expected = {f"{ARCHIVE_ROOT}/{name}" for name in manifest["files"]} | {manifest_name}
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError("Package has missing, unexpected, or duplicate files.")
        for name, metadata in manifest["files"].items():
            if name.startswith(("/", "\\")) or "\\" in name or ":" in name or ".." in name.split("/"):
                raise ValueError("Unsafe path in package manifest.")
            data = package.read(f"{ARCHIVE_ROOT}/{name}")
            if len(data) != metadata["bytes"] or hashlib.sha256(data).hexdigest() != metadata["sha256"]:
                raise ValueError(f"Package integrity check failed: {name}")
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=PROJECT_ROOT / "dist")
    parser.add_argument("--verify", type=Path, help="Verify an existing package instead of building one.")
    args = parser.parse_args()
    if args.verify:
        manifest = verify_package(args.verify)
        print(f"Verified ChatEMT {manifest['version']}: {len(manifest['files'])} source files.")
    else:
        archive = build_package(PROJECT_ROOT, args.output_directory)
        print(f"Built: {archive}")
        print(f"Bytes: {archive.stat().st_size}; checksum: {archive.with_suffix('.zip.sha256')}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"PACKAGE FAILED: {error}", file=sys.stderr)
        sys.exit(1)
