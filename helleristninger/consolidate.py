"""Verify frozen releases and inventory canonical Helleristninger directories.

Legacy directories are never deleted or merged over existing canonical data.
Use --migrate-legacy to copy a missing canonical directory, or --assemble-draft
with a new prepared release directory to assemble a new snapshot.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
HELLER_DIR = ROOT / "helleristninger"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def directory_stats(path: Path) -> Dict[str, int]:
    files = [p for p in path.rglob("*") if p.is_file()]
    return {"file_count": len(files), "total_bytes": sum(p.stat().st_size for p in files)}


def copy_missing_tree(src: Path, dst: Path, *, migrate_legacy: bool = False) -> dict:
    """Never overwrite the canonical tree, and never delete a legacy tree."""
    if dst.is_dir():
        return {"mode": "canonical_existing", "legacy_present": src.is_dir(),
                **directory_stats(dst)}
    if dst.exists():
        raise FileExistsError(f"Canonical path is not a directory: {dst}")
    if not src.is_dir():
        raise FileNotFoundError(f"Neither legacy {src} nor canonical {dst} exists")
    if not migrate_legacy:
        raise FileNotFoundError(f"Missing canonical {dst}; use --migrate-legacy to copy {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Copy into a temporary sibling so an interrupted copy is not mistaken for
    # a completed canonical directory. The source remains intact.
    with tempfile.TemporaryDirectory(prefix=f".{dst.name}-", dir=dst.parent) as tmp:
        staged = Path(tmp) / "tree"
        shutil.copytree(src, staged)
        if dst.exists():
            raise FileExistsError(f"Canonical directory appeared during migration: {dst}")
        staged.rename(dst)
    return {"mode": "copied_missing_canonical", "legacy_present": True, **directory_stats(dst)}


def consolidate(*, migrate_legacy: bool = False, inventory_out: Path | None = None) -> Dict[str, object]:
    mappings = [
        ("puzzle_750", ROOT / "runs" / "helleristning-750", HELLER_DIR / "puzzle_750"),
        ("commercial_pack", ROOT / "runs" / "helleristning-750-commercial", HELLER_DIR / "commercial_pack"),
        ("docs", ROOT / "docs" / "helleristning-750", HELLER_DIR / "docs"),
        ("jigsaw_corpus", ROOT / "hellerisninger", HELLER_DIR / "jigsaw_corpus"),
    ]
    # Preflight the entire migration before copying anything.
    for _, src, dst in mappings:
        if dst.exists() and not dst.is_dir():
            raise FileExistsError(f"Canonical path is not a directory: {dst}")
        if not dst.is_dir() and (not migrate_legacy or not src.is_dir()):
            raise FileNotFoundError(f"Canonical directory missing: {dst}")
    inventory = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "consolidated_root": "helleristninger",
        "scope": "local_worktree_including_ignored_data",
        "folders": {},
    }
    for name, src, dst in mappings:
        inventory["folders"][name] = {
            "legacy_repo_path": src.relative_to(ROOT).as_posix(),
            "consolidated_path": dst.relative_to(ROOT).as_posix(),
            **copy_missing_tree(src, dst, migrate_legacy=migrate_legacy),
        }
    for name in ("sources", "metadata", "scientific_record", "qa", "pipeline_science",
                 "science", "dataset", "explorer", "atlas", "figma_assets", "figma_sync", "releases"):
        path = HELLER_DIR / name
        if path.is_dir():
            inventory["folders"][name] = {
                "consolidated_path": path.relative_to(ROOT).as_posix(),
                **directory_stats(path),
            }
    if inventory_out is not None:
        # Keep the original consolidation manifest as a historical snapshot.
        if inventory_out.resolve() == (HELLER_DIR / "CONSOLIDATION_MANIFEST.json").resolve():
            raise ValueError("The original consolidation manifest is historical; choose a different output")
        inventory_out.parent.mkdir(parents=True, exist_ok=True)
        inventory_out.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    return inventory


def verify_release(release_dir: Path) -> dict:
    """Verify exact bytes, file inventory and safe relative manifest paths."""
    release_dir = release_dir.resolve()
    manifest_path = release_dir / "RELEASE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["release"] != release_dir.name:
        raise ValueError("Release manifest name does not match its directory")
    entries = manifest["files"]
    names = [entry["path"] for entry in entries]
    if len(names) != len(set(names)) or len(names) != manifest["file_count"]:
        raise ValueError("Duplicate paths or inconsistent release file count")
    if sum(entry["bytes"] for entry in entries) != manifest["total_bytes"]:
        raise ValueError("Inconsistent release byte total")
    for entry in entries:
        name = entry["path"]
        rel = PurePosixPath(name)
        path = release_dir / rel
        if (rel.is_absolute() or ".." in rel.parts or "\\" in name
                or ":" in name or not path.resolve().is_relative_to(release_dir)
                or name == "RELEASE_MANIFEST.json" or rel.as_posix() != name):
            raise ValueError(f"Unsafe manifest path: {name}")
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Missing or wrong-sized release file: {name}")
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
    actual = {p.relative_to(release_dir).as_posix() for p in release_dir.rglob("*")
              if p.is_file() and p != manifest_path}
    if actual != set(names):
        raise ValueError(f"Release inventory mismatch: extra={sorted(actual - set(names))}, "
                         f"missing={sorted(set(names) - actual)}")
    return manifest


def build_release_manifest(release_dir: Path) -> Dict[str, object]:
    """Verify an existing frozen release, or assemble an explicitly selected draft."""
    manifest_path = release_dir / "RELEASE_MANIFEST.json"
    if manifest_path.exists():
        return verify_release(release_dir)
    required_metadata = ("README.md", "CHANGELOG.md", "CITATION.cff", "datapackage.json")
    missing_metadata = [name for name in required_metadata if not (release_dir / name).is_file()]
    if missing_metadata:
        raise FileNotFoundError(f"Draft release needs prepared metadata: {missing_metadata}")
    findings_md_name = f"findings_{release_dir.name}.md"
    findings_md_src = HELLER_DIR / "science" / findings_md_name
    if not findings_md_src.is_file():
        findings_md_name = "findings_v2026.W48.md"
        findings_md_src = HELLER_DIR / "science" / findings_md_name
    snapshot_pairs = [
        (HELLER_DIR / "scientific_record" / "figures.jsonl", release_dir / "data" / "figures.jsonl"),
        (HELLER_DIR / "scientific_record" / "figures.csv", release_dir / "data" / "figures.csv"),
        (HELLER_DIR / "scientific_record" / "schema.json", release_dir / "data" / "schema.json"),
        (HELLER_DIR / "metadata" / "site_gazetteer.json", release_dir / "data" / "site_gazetteer.json"),
        (HELLER_DIR / "metadata" / "literature.json", release_dir / "data" / "literature.json"),
        (HELLER_DIR / "taxonomy.json", release_dir / "data" / "taxonomy.json"),
        (HELLER_DIR / "qa" / "dual_trace_report.json", release_dir / "data" / "dual_trace_report.json"),
        (HELLER_DIR / "qa" / "dual_trace_disagreements.jsonl", release_dir / "data" / "dual_trace_disagreements.jsonl"),
        (HELLER_DIR / "science" / "findings_metrics.json", release_dir / "data" / "findings_metrics.json"),
        (findings_md_src, release_dir / "data" / findings_md_name),
        (HELLER_DIR / "docs" / "selected-750-catalog.json", release_dir / "data" / "selected-750-catalog.json"),
        (HELLER_DIR / "docs" / "rights-inventory.csv", release_dir / "data" / "rights-inventory.csv"),
        (HELLER_DIR / "puzzle_750" / "production-audit.json", release_dir / "data" / "puzzle_750_production_audit.json"),
        (HELLER_DIR / "puzzle_750" / "fidelity-audit.json", release_dir / "data" / "puzzle_750_fidelity_audit.json"),
        (HELLER_DIR / "puzzle_750" / "provenance.json", release_dir / "data" / "puzzle_750_provenance.json"),
    ]
    missing_sources = [str(src) for src, _ in snapshot_pairs if not src.is_file()]
    if missing_sources:
        raise FileNotFoundError(f"Missing snapshot sources: {missing_sources}")
    data_dir = release_dir / "data"
    if data_dir.exists() or (release_dir / "figures").exists():
        raise FileExistsError("Use an empty prepared draft; refusing to overwrite snapshot data")
    data_dir.mkdir(parents=True)
    for src, dst in snapshot_pairs:
        if src.stat().st_size > 80 * 1024 * 1024:
            if dst.exists():
                dst.unlink()
            gz_dst = dst.with_name(dst.name + ".gz")
            with open(src, "rb") as f_in, open(gz_dst, "wb") as f_raw:
                with gzip.GzipFile(filename=dst.name, mode="wb", fileobj=f_raw, mtime=0) as f_gz:
                    shutil.copyfileobj(f_in, f_gz)
        else:
            gz_dst = dst.with_name(dst.name + ".gz")
            if gz_dst.exists():
                gz_dst.unlink()
            if dst.exists():
                try:
                    dst.chmod(0o666)
                    dst.unlink()
                except OSError:
                    pass
            shutil.copy2(src, dst)

    fig_src = HELLER_DIR / "science" / "figures"
    if fig_src.exists():
        fig_dst = release_dir / "figures"
        shutil.copytree(fig_src, fig_dst, dirs_exist_ok=True)

    manifest_file = release_dir / "RELEASE_MANIFEST.json"
    entries: List[Dict[str, object]] = []
    for fpath in sorted(p for p in release_dir.rglob("*") if p.is_file()):
        if fpath == manifest_file:
            continue
        rel = str(fpath.relative_to(release_dir)).replace("\\", "/")
        entries.append({
            "path": rel,
            "bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        })

    manifest = {
        "release": release_dir.name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(entries),
        "total_bytes": sum(int(e["bytes"]) for e in entries),
        "files": entries,
    }
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["verify", "consolidate", "release", "all"], default="verify")
    parser.add_argument("--migrate-legacy", action="store_true", help="Copy only missing canonical directories")
    parser.add_argument("--inventory-out", type=Path, help="Optional new local inventory JSON")
    parser.add_argument("--release-dir", type=Path, default=HELLER_DIR / "releases" / "v2026.W48")
    parser.add_argument("--assemble-draft", action="store_true",
                        help="Assemble a new prepared draft; never overwrite a frozen manifest")
    args = parser.parse_args()
    if args.migrate_legacy and args.stage not in ("consolidate", "all"):
        parser.error("--migrate-legacy requires --stage consolidate or all")
    if args.inventory_out and args.stage not in ("consolidate", "all"):
        parser.error("--inventory-out requires --stage consolidate or all")
    if args.assemble_draft and args.stage != "release":
        parser.error("--assemble-draft requires --stage release")

    if args.stage in ("consolidate", "all"):
        inv = consolidate(migrate_legacy=args.migrate_legacy, inventory_out=args.inventory_out)
        print(f"Inventoried {len(inv['folders'])} canonical folders without overwriting existing data")
    if args.stage in ("verify", "release", "all"):
        man = (build_release_manifest(args.release_dir) if args.assemble_draft
               else verify_release(args.release_dir))
        print(f"Verified release {man['release']}: {man['file_count']} files, {man['total_bytes']} bytes")


if __name__ == "__main__":
    main()
