"""Non-destructive repository operations and portable catalog paths."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from heller_jigsaw.data import corpus
from helleristninger import consolidate


def test_existing_canonical_directory_is_never_overwritten(tmp_path):
    legacy, canonical = tmp_path / "legacy", tmp_path / "canonical"
    for folder, contents in ((legacy, "old"), (canonical, "new")):
        folder.mkdir()
        (folder / "figure.svg").write_text(contents)
    info = consolidate.copy_missing_tree(legacy, canonical, migrate_legacy=True)
    assert info["mode"] == "canonical_existing"
    assert (canonical / "figure.svg").read_text() == "new"
    assert (legacy / "figure.svg").read_text() == "old"


def test_legacy_migration_requires_opt_in_and_preserves_source(tmp_path):
    src, dst = tmp_path / "legacy", tmp_path / "new" / "canonical"
    src.mkdir()
    (src / "catalog.json").write_bytes(b"[]")
    with pytest.raises(FileNotFoundError, match="migrate-legacy"):
        consolidate.copy_missing_tree(src, dst)
    assert not dst.exists()
    info = consolidate.copy_missing_tree(src, dst, migrate_legacy=True)
    assert info["mode"] == "copied_missing_canonical"
    assert (dst / "catalog.json").read_bytes() == (src / "catalog.json").read_bytes()
    assert src.exists()


def _release(tmp_path):
    root = tmp_path / "vTEST"
    root.mkdir()
    data = b"original\r\n"
    (root / "figure.svg").write_bytes(data)
    manifest = {
        "release": root.name, "file_count": 1, "total_bytes": len(data),
        "files": [{"path": "figure.svg", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}],
    }
    path = root / "RELEASE_MANIFEST.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return root, manifest, path


def test_existing_release_is_verified_not_rebuilt(tmp_path):
    root, manifest, path = _release(tmp_path)
    before = path.read_bytes()
    assert consolidate.build_release_manifest(root) == manifest
    assert path.read_bytes() == before
    (root / "figure.svg").write_bytes(b"modified\r\n")
    with pytest.raises(ValueError, match="SHA-256"):
        consolidate.build_release_manifest(root)
    assert path.read_bytes() == before


def test_release_verifier_rejects_unexpected_and_unsafe_paths(tmp_path):
    root, manifest, path = _release(tmp_path)
    extra = root / "extra.svg"
    extra.touch()
    with pytest.raises(ValueError, match="inventory mismatch"):
        consolidate.verify_release(root)
    extra.unlink()
    manifest["files"][0]["path"] = "../figure.svg"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsafe manifest path"):
        consolidate.verify_release(root)


def test_portable_catalogs_prefer_canonical_and_keep_original_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "__file__", str(tmp_path / "heller_jigsaw/data/corpus.py"))
    path = tmp_path / "helleristninger/jigsaw_corpus/processed/catalog.json"
    path.parent.mkdir(parents=True)
    original = b'[{"asset_id":"old"}]\n'
    path.write_bytes(original)
    old = tmp_path / "hellerisninger/processed/catalog.json"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"[]")
    monkeypatch.chdir(tmp_path)
    variants = [
        old, "hellerisninger/processed/catalog.json",
        r"C:\old\jigsaw.iverfinne.no\hellerisninger\processed\catalog.json",
        "/old/jigsaw.iverfinne.no/hellerisninger/processed/catalog.json",
        "helleristninger/jigsaw_corpus/processed/catalog.json",
    ]
    for variant in variants:
        assert corpus.load_corpus_catalog(variant)[0] == [{"asset_id": "old"}]
    assert path.read_bytes() == original
    assert old.read_bytes() == b"[]"


def test_catalog_validation_and_local_asset_resolution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mask.png").write_bytes(b"unrelated")
    local = tmp_path / "experiment"
    local.mkdir()
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[30:100, 40:200] = 255
    Image.fromarray(mask).save(local / "mask.png")
    np.savez(local / "sdf.npz", sdf=np.full((256, 256), np.nan))
    record = {"asset_id": "sample", "mask_path": "mask.png", "sdf_path": "sdf.npz"}
    asset = corpus.load_motif_asset(record, local)
    assert np.array_equal(asset.mask, mask / 255)
    assert np.isfinite(asset.sdf).all()
    assert asset.sdf[50, 50] < 0
    catalog = local / "catalog.json"
    catalog.write_text('{"items":[]}')
    assert corpus.load_corpus_catalog(catalog)[0] == []
    catalog.write_text('{"metadata":{}}')
    with pytest.raises(ValueError, match="catalog record list"):
        corpus.load_corpus_catalog(catalog)
    catalog.write_text('{"items":[1]}')
    with pytest.raises(ValueError, match="list of objects"):
        corpus.load_corpus_catalog(catalog)
