"""Pack and verify private research snapshots without rewriting source bytes."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

MANIFEST = "TRANSFER_MANIFEST.json"
CHUNK_SIZE = 1024 * 1024
CANONICAL_CORPUS = "helleristninger/jigsaw_corpus/processed"
LEGACY_CORPUS = "hellerisninger/processed"
ROOTS = [
    CANONICAL_CORPUS,
    "runs/phylopic-nordic-data",
    "runs/animal-cc0-only",
    "runs/scale32_targets",
    "runs/animal-cc0-shapes-v7",
    "runs/animal-shapes-latent-v3",
    "runs/recognizer-animals-v2",
    "runs/recognizer-nordic-v2",
    "runs/production-candidates-v9",
    "runs/reference_v9_locked",
    "runs/reference_v9_thin",
    "runs/scale32_animal_cc0_v7_thin_s42",
    "runs/scale32_aphex_thinmargin_s42",
    "runs/scale32_helleristning_thinmargin_s42",
    "runs/v10-campaign",
]


def checked_relative(name: str) -> PurePosixPath:
    """Reject absolute, traversal, ambiguous Windows and noncanonical paths."""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or "\x00" in name:
        raise ValueError(f"Unsafe snapshot path: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != name or name == ".":
        raise ValueError(f"Unsafe snapshot path: {name!r}")
    return path


def verify_manifest(manifest: list[dict]) -> list[dict]:
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Expected a nonempty snapshot manifest list")
    names = set()
    for row in manifest:
        if not isinstance(row, dict):
            raise ValueError("Invalid snapshot manifest row")
        name = checked_relative(row["path"]).as_posix()
        if name.casefold() == MANIFEST.casefold() or name.casefold() in names:
            raise ValueError(f"Duplicate or reserved manifest path: {name}")
        names.add(name.casefold())
        if type(row["bytes"]) is not int or row["bytes"] < 0:
            raise ValueError(f"Invalid file size: {name}")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", row["sha256"]):
            raise ValueError(f"Invalid SHA-256: {name}")
    return manifest


def stream_digest(source, target=None) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    for data in iter(lambda: source.read(CHUNK_SIZE), b""):
        size += len(data)
        digest.update(data)
        if target is not None:
            target.write(data)
    return size, digest.hexdigest()


def assert_digest(source, row: dict) -> None:
    size, digest = stream_digest(source)
    if size != row["bytes"] or digest != row["sha256"].lower():
        raise ValueError(f"Snapshot checksum or size mismatch: {row['path']}")


def source_paths(source: Path, includes: list[str] | None = None) -> list[Path]:
    roots = ROOTS if includes is None else includes
    paths = set()
    for rel in roots:
        root = source / checked_relative(rel)
        if includes is None and rel == CANONICAL_CORPUS and not root.is_dir():
            root = source / LEGACY_CORPUS
        if not root.is_dir():
            raise FileNotFoundError(root)
        paths.update(p for p in root.rglob("*") if p.is_file())
    if includes is None:
        paths.update((source / "runs").glob("*.py"))
        paths.update((source / "runs").glob("*corpus*.json"))
    files = sorted(p for p in paths if p.suffix != ".tmp" and "__pycache__" not in p.parts)
    for path in files:
        if not path.resolve().is_relative_to(source) or path.is_symlink():
            raise ValueError(f"Snapshot path escapes source or is a symlink: {path}")
    if not files:
        raise ValueError("No files selected for private snapshot")
    return files


def verify_archive(path: Path) -> list[dict]:
    """Verify every ZIP member, including manifest inventory; never extract."""
    with ZipFile(path) as archive:
        manifest = verify_manifest(json.loads(archive.read(MANIFEST)))
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != {MANIFEST, *(r["path"] for r in manifest)}:
            raise ValueError("ZIP inventory differs from manifest")
        for row in manifest:
            if archive.getinfo(row["path"]).file_size != row["bytes"]:
                raise ValueError(f"ZIP size mismatch: {row['path']}")
            with archive.open(row["path"]) as stream:
                assert_digest(stream, row)
    return manifest


def pack(source: Path, output: Path, includes: list[str] | None = None) -> list[dict]:
    source = source.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    files = source_paths(source, includes)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stream checkpoint and raster data; keep the archive private and avoid
    # overwriting pre-existing outputs. Temporary archive lives on same volume.
    manifest = []
    with tempfile.TemporaryDirectory(prefix=".transfer-", dir=output.parent) as tempdir:
        temp = Path(tempdir) / "snapshot.zip"
        with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
            for path in files:
                name = path.relative_to(source).as_posix()
                checked_relative(name)
                with path.open("rb") as stream, archive.open(name, "w", force_zip64=True) as member:
                    size, digest = stream_digest(stream, member)
                manifest.append({"path": name, "bytes": size, "sha256": digest})
            verify_manifest(manifest)
            archive.writestr(MANIFEST, json.dumps(manifest, indent=2))
        verify_archive(temp)
        if output.exists():
            raise FileExistsError(output)
        temp.rename(output)
    print(f"Verified private archive: {output} | {len(manifest)} files | {output.stat().st_size} bytes")
    return manifest


def verify(root: Path) -> list[dict]:
    """Verify an extracted snapshot in place, preserving historical path names."""
    root = root.resolve()
    manifest = verify_manifest(json.loads((root / MANIFEST).read_text(encoding="utf-8-sig")))
    for row in manifest:
        path = root / checked_relative(row["path"])
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or unsafe extracted path: {row['path']}")
        with path.open("rb") as stream:
            assert_digest(stream, row)
    print(f"Verified {len(manifest)} extracted files")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--include", action="append", help="Optional repository-relative directory; repeat for a smaller snapshot")
    v = sub.add_parser("verify")
    v.add_argument("--root", type=Path, default=Path("."))
    z = sub.add_parser("verify-archive")
    z.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.source, args.output, args.include)
    elif args.command == "verify":
        verify(args.root)
    else:
        rows = verify_archive(args.archive)
        print(f"Verified {len(rows)} ZIP members without extraction")
