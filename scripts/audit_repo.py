#!/usr/bin/env python3
"""Read-only inventory of tracked files, local Markdown links and duplicate Git blobs."""
from __future__ import annotations

import argparse
import collections
import json
import posixpath
import re
import subprocess
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]\n]+\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"(?ms)^ {0,3}(\x60{3,}|~{3,}).*?\n.*?^ {0,3}\1[ \t]*$")


def git(root: Path, *args, data: bytes | None = None) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args], input=data)


def broken_links(root: Path, tracked: set[str]) -> list[dict]:
    """Check links against Git paths, not machine-specific ignored files."""
    directories = {str(parent) for path in tracked for parent in PurePosixPath(path).parents}
    broken = []
    for path in sorted(tracked):
        if not path.endswith(".md") or "/upstream/" in path or "/releases/" in path:
            continue
        file = root / path
        if not file.is_file():
            continue
        content = FENCE.sub("", file.read_text(encoding="utf-8-sig"))
        for match in LINK.finditer(content):
            target = unquote(match.group(1).split("#", 1)[0].split("?", 1)[0])
            if not target or target.startswith("/") or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target):
                continue
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
            if resolved not in tracked and resolved not in directories:
                broken.append({"document": path, "target": target, "resolved": resolved})
    return broken


def audit(root: Path) -> dict:
    entries, conflicts = [], []
    for line in git(root, "ls-files", "--stage", "-z").decode("utf-8").split("\0"):
        if not line:
            continue
        header, path = line.split("\t", 1)
        mode, oid, stage = header.split()
        if stage != "0":
            conflicts.append(path)
        else:
            entries.append((mode, oid, path))
    tracked = {path for _, _, path in entries}
    blobs = collections.defaultdict(list)
    for mode, oid, path in entries:
        if mode in ("100644", "100755"):
            blobs[oid].append(path)
    sizes = {}
    if blobs:
        query = ("\n".join(blobs) + "\n").encode()
        for line in git(root, "cat-file", "--batch-check=%(objectname) %(objectsize)", data=query).decode().splitlines():
            oid, size = line.split()
            sizes[oid] = int(size)
    directory_counts = collections.Counter()
    directory_sizes = collections.Counter()
    for oid, paths in blobs.items():
        for path in paths:
            folder = path.split("/", 1)[0]
            directory_counts[folder] += 1
            directory_sizes[folder] += sizes[oid]
    duplicates = [
        {"bytes_each": sizes[oid], "copies": len(paths), "paths": sorted(paths)}
        for oid, paths in blobs.items() if len(paths) > 1 and sizes[oid] >= 1024
    ]
    duplicates.sort(key=lambda group: group["bytes_each"] * (group["copies"] - 1), reverse=True)
    largest = sorted(
        ({"path": path, "bytes": sizes[oid]} for oid, paths in blobs.items() for path in paths),
        key=lambda item: (-item["bytes"], item["path"]),
    )[:20]
    # Existing intentional exceptions are reported, not deleted or treated as failures.
    ignored_tracked = sorted(set(filter(None, git(root, "ls-files", "-ci", "--exclude-standard", "-z").decode("utf-8").split("\0"))))
    missing = sorted(path for path in tracked if not (root / path).exists())
    return {
        "tracked_paths": len(tracked),
        "tracked_blob_bytes": sum(sizes[oid] * len(paths) for oid, paths in blobs.items()),
        "directories": [
            {"name": name, "files": count, "bytes": directory_sizes[name]}
            for name, count in directory_counts.most_common()
        ],
        "broken_markdown_links": broken_links(root, tracked),
        "missing_tracked_paths": missing,
        "unmerged_paths": sorted(set(conflicts)),
        "tracked_ignore_exceptions": ignored_tracked,
        "largest_tracked_blobs": largest,
        "identical_blob_groups_over_1k": len(duplicates),
        "duplicate_blob_examples": duplicates[:10],
        "note": "Identical blobs are already deduplicated by Git. Some are intentional release or research snapshots; do not delete them automatically.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check", action="store_true", help="Exit nonzero for broken links, missing files or unmerged paths")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = audit(args.root.resolve())
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Tracked paths: {result['tracked_paths']:,}; logical blob bytes: {result['tracked_blob_bytes']:,}")
        for key in ("broken_markdown_links", "missing_tracked_paths", "unmerged_paths", "tracked_ignore_exceptions"):
            print(f"{key}: {len(result[key])}")
            for item in result[key][:15]:
                print("  ", item)
        print(f"Identical blob groups >= 1 KiB: {result['identical_blob_groups_over_1k']}")
        print(result["note"])
    return int(args.check and any(result[key] for key in ("broken_markdown_links", "missing_tracked_paths", "unmerged_paths")))


if __name__ == "__main__":
    raise SystemExit(main())
