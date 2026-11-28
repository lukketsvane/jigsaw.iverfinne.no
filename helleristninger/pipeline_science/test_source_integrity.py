from pathlib import Path
import hashlib
import json

from .run_science import load_verified_source_records


def test_manifest_hashes_fail_closed(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(b"archival source")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    records = [
        {"source_id": "mismatch", "sha256": "0" * 64},
        {"source_id": "missing"},
        {"source_id": "malformed", "sha256": "invalid"},
        {"source_id": "valid", "sha256": digest},
        {"source_id": "duplicate", "sha256": digest},
        {"source_id": "quarantined", "sha256": digest, "quarantined": True},
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(
        json.dumps({"media_type": "bw_tracing", "raw_path": source.name, **record}) + "\n"
        for record in records
    ), encoding="utf-8")
    accepted, report = load_verified_source_records([manifest], tmp_path)
    assert [row["source_id"] for row in accepted] == ["valid"]
    assert report["manifest_issues_count"] == 3
    assert {issue["error"] for issue in report["manifest_issues_sample"]} == {
        "sha256_mismatch", "missing_sha256", "invalid_sha256",
    }
    assert report["duplicate_sha256_skipped"] == 1
    assert report["excluded_by_reason"] == {"quarantined_record": 1}
