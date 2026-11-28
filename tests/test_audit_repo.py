"""Verify that repository checks use tracked paths, not private generated outputs."""
from pathlib import Path
import subprocess

from scripts import audit_repo


def test_markdown_links_distinguish_tracked_and_local_files(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/private.json").write_text("{}")
    (tmp_path / "docs/guide.md").write_text(
        "[Valid](../README.md#title)\n"
        "[Private](../runs/private.json)\n"
        "[Missing](missing.md)\n"
        "[External](https://example.com)\n"
        "```md\n[Example](not-a-real-file.md)\n```\n",
        encoding="utf-8",
    )
    tracked = {"README.md", "docs/guide.md"}
    broken = audit_repo.broken_links(tmp_path, tracked)
    assert {row["resolved"] for row in broken} == {"runs/private.json", "docs/missing.md"}


def test_read_only_git_audit_identifies_duplicates(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    data = b"abc" * 1000
    (tmp_path / "a.bin").write_bytes(data)
    (tmp_path / "b.bin").write_bytes(data)
    (tmp_path / "README.md").write_text("[File](a.bin)\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    report = audit_repo.audit(tmp_path)
    assert report["tracked_paths"] == 3
    assert report["identical_blob_groups_over_1k"] == 1
    assert report["broken_markdown_links"] == []
    assert report["missing_tracked_paths"] == []
    assert (tmp_path / "b.bin").read_bytes() == data
