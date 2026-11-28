"""Round-trip snapshot checks on small private-data fixtures."""
from __future__ import annotations

import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts import transfer


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/file", r"a\b", "a//b", "./file"])
def test_unsafe_manifest_paths_rejected(name):
    with pytest.raises(ValueError, match="Unsafe snapshot path"):
        transfer.checked_relative(name)


def test_archive_roundtrip_preserves_bytes_and_checks_inventory(tmp_path):
    source = tmp_path / "source"
    corpus = source / "helleristninger/jigsaw_corpus/processed"
    corpus.mkdir(parents=True)
    (corpus / "catalog.json").write_bytes(b"[]\r\n")
    (corpus / "mask.bin").write_bytes(bytes(range(256)) * 10000)
    (corpus / "partial.tmp").touch()
    archive = tmp_path / "private.zip"
    rows = transfer.pack(source, archive, [transfer.CANONICAL_CORPUS])
    assert len(rows) == 2
    assert transfer.verify_archive(archive) == rows
    with ZipFile(archive) as z:
        assert set(z.namelist()) == {transfer.MANIFEST, *(r["path"] for r in rows)}
        z.extractall(tmp_path / "restored")  # locally generated, verified fixture
    assert transfer.verify(tmp_path / "restored") == rows
    assert (tmp_path / "restored" / transfer.CANONICAL_CORPUS / "catalog.json").read_bytes() == b"[]\r\n"
    with pytest.raises(FileExistsError):
        transfer.pack(source, archive, [transfer.CANONICAL_CORPUS])
    (tmp_path / "restored" / transfer.CANONICAL_CORPUS / "catalog.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum or size"):
        transfer.verify(tmp_path / "restored")
    with ZipFile(archive, "a") as z:
        z.writestr("extra.txt", "not in manifest")
    with pytest.raises(ValueError, match="inventory"):
        transfer.verify_archive(archive)


def test_legacy_snapshot_paths_still_verify(tmp_path):
    rel = transfer.LEGACY_CORPUS + "/catalog.json"
    target = tmp_path / rel
    target.parent.mkdir(parents=True)
    target.write_bytes(b"[]")
    row = {"path": rel, "bytes": 2, "sha256": hashlib.sha256(b"[]").hexdigest()}
    (tmp_path / transfer.MANIFEST).write_text(json.dumps([row]))
    assert transfer.verify(tmp_path) == [row]
    with pytest.raises(ValueError, match="Duplicate"):
        transfer.verify_manifest([row, {**row, "path": rel.upper()}])
