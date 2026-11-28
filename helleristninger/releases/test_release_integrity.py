"""Verify frozen releases against their original byte-level manifests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
MANIFESTS = sorted(ROOT.glob("v*/RELEASE_MANIFEST.json"))


def test_release_manifest_exists() -> None:
    assert MANIFESTS, "No frozen releases found"


@pytest.mark.parametrize("manifest_path", MANIFESTS, ids=lambda path: path.parent.name)
def test_release_bytes(manifest_path: Path) -> None:
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["release"] == root.name
    entries = manifest["files"]
    names = [entry["path"] for entry in entries]
    assert len(names) == len(set(names)) == manifest["file_count"]
    assert sum(entry["bytes"] for entry in entries) == manifest["total_bytes"]
    for entry in entries:
        name = entry["path"]
        path = root / name
        assert path.resolve().is_relative_to(root.resolve()), name
        assert path.is_file(), name
        assert path.stat().st_size == entry["bytes"], name
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"], name
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    assert actual == set(names)
