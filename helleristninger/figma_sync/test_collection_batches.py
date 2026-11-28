"""Offline checks for generated Figma collection payloads (no Figma access needed)."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

SYNC = Path(__file__).resolve().parent
BATCHES = SYNC / "collection_batches"
ASSETS = SYNC.parent / "figma_assets"
MANIFESTS = {"a": "batch_manifest.json", "b": "batch_manifest_wave_b.json"}


def load_wave(wave: str) -> dict:
    return json.loads((BATCHES / MANIFESTS[wave]).read_text(encoding="utf-8"))


def read_items(script: str) -> list[dict]:
    match = re.search(r"^const ITEMS = (\[.*\]);$", script, re.MULTILINE)
    assert match, "Missing generated ITEMS array"
    return json.loads(match.group(1))


@pytest.mark.parametrize("wave", MANIFESTS)
def test_batch_manifest_matches_curated_assets(wave: str) -> None:
    manifest = load_wave(wave)
    curated = json.loads((ASSETS / f"curated_wave_{wave}.json").read_text(encoding="utf-8"))
    counts = Counter()
    seen = set()
    for entry in manifest["batches"]:
        filename = entry["file"]
        assert Path(filename).name == filename
        script = (BATCHES / filename).read_text(encoding="utf-8")
        assert len(script) == entry["chars"], filename
        assert len(script) <= 43500, filename
        assert f'const SET_ID = "{entry["set_id"]}";' in script, filename
        items = read_items(script)
        assert len(items) == entry["count"], filename
        for item in items:
            assert item["figure_id"] not in seen, filename
            seen.add(item["figure_id"])
        counts[entry["category"]] += len(items)
    assert dict(counts) == curated["summary"]["accepted_by_category"]
    assert len(seen) == curated["summary"]["accepted_total"]


def test_batch_inventory_and_cross_wave_uniqueness() -> None:
    entries = [entry for wave in MANIFESTS for entry in load_wave(wave)["batches"]]
    filenames = [entry["file"] for entry in entries]
    assert len(filenames) == len(set(filenames))
    assert set(filenames) == {path.name for path in BATCHES.glob("batch_*.js")}
    ids = [
        item["figure_id"]
        for filename in filenames
        for item in read_items((BATCHES / filename).read_text(encoding="utf-8"))
    ]
    assert len(ids) == len(set(ids)), "Duplicate figure IDs across collection waves"
