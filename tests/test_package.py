"""Verify transfer boundaries: private data stays out; damaged archives fail."""

from pathlib import Path
import shutil
import zipfile
from uuid import uuid4

import pytest

from scripts.build_package import SOURCE_FILES, build_package, verify_package


@pytest.fixture
def source_copy(tmp_path):
    root = tmp_path / "source"
    original = Path(__file__).resolve().parents[1]
    for name in SOURCE_FILES:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / name, target)
    return root


def test_package_excludes_local_data_and_unlisted_source_files(source_copy, tmp_path):
    private_marker = f"private-{uuid4()}"
    for name in ("config.local.json", ".runtime/chats/private.json", ".venv/private.txt", "models/private.txt", "app/private_notes.py", ".env"):
        private = source_copy / name
        private.parent.mkdir(parents=True, exist_ok=True)
        private.write_text(private_marker, encoding="utf-8")
    archive = build_package(source_copy, tmp_path / "output")
    manifest = verify_package(archive)
    with zipfile.ZipFile(archive) as package:
        assert all(private_marker.encode() not in package.read(name) for name in package.namelist())
    assert manifest["default_model_revision"] == "15852e8c16360a2fea060d615a32b45270f8a8fc"
    assert archive.with_suffix(".zip.sha256").is_file()


def test_changed_file_fails_package_integrity(source_copy, tmp_path):
    archive = build_package(source_copy, tmp_path / "output")
    altered = tmp_path / "altered.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(altered, "w") as target:
        for name in source.namelist():
            target.writestr(name, b"changed" if name.endswith("app/prompts.py") else source.read(name))
    with pytest.raises(ValueError, match="integrity"):
        verify_package(altered)


def test_missing_required_source_prevents_build(source_copy, tmp_path):
    (source_copy / "app/static/app.js").unlink()
    with pytest.raises(FileNotFoundError):
        build_package(source_copy, tmp_path / "output")
    assert not list((tmp_path / "output").glob("*.zip"))
