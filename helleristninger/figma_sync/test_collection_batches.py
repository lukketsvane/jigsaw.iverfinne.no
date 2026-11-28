"""Offline checks for generated Figma collection payloads (no Figma access needed)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from helleristninger.figma_sync.build_collection_batches import MAX_SCRIPT_CHARS, normalize_item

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
    by_id = {asset["figure_id"]: normalize_item(asset) for asset in curated["assets"]}
    assert len(by_id) == len(curated["assets"])
    assert manifest["file_key"] == curated["target_file_key"]
    counts = Counter()
    seen = set()
    for entry in manifest["batches"]:
        filename = entry["file"]
        assert Path(filename).name == filename
        script = (BATCHES / filename).read_text(encoding="utf-8")
        assert len(script) == entry["chars"], filename
        assert len(script) <= MAX_SCRIPT_CHARS, filename
        assert entry["set_id"] == curated["target_sets"][entry["category"]]
        assert f'const SET_ID = "{entry["set_id"]}";' in script, filename
        assert f'const SECTION_ID = "{curated["target_section_id"]}";' in script
        items = read_items(script)
        assert len(items) == entry["count"], filename
        for item in items:
            fid = item["figure_id"]
            assert fid not in seen, filename
            assert fid in by_id, filename
            expected = by_id[fid]
            assert expected["category"] == entry["category"], fid
            assert item == {key: expected[key] for key in ("figure_id", "variant_name", "description", "d")}, fid
            seen.add(fid)
        counts[entry["category"]] += len(items)
    assert seen == set(by_id)
    assert dict(counts) == curated["summary"]["accepted_by_category"]
    assert len(seen) == curated["summary"]["accepted_total"]


def test_batch_inventory_and_cross_wave_uniqueness() -> None:
    entries = [entry for wave in MANIFESTS for entry in load_wave(wave)["batches"]]
    filenames = [entry["file"] for entry in entries]
    assert len(filenames) == len(set(filenames))
    assert set(filenames) == {path.name for path in BATCHES.glob("batch_*.js")}
    ids, variants = [], []
    for entry in entries:
        items = read_items((BATCHES / entry["file"]).read_text(encoding="utf-8"))
        ids.extend(item["figure_id"] for item in items)
        variants.extend((entry["set_id"], item["variant_name"]) for item in items)
    assert len(ids) == len(set(ids)), "Duplicate figure IDs across collection waves"
    assert len(variants) == len(set(variants)), "Duplicate variant names in a component set"


@pytest.mark.parametrize("wave", MANIFESTS)
def test_reflow_manifest(wave: str) -> None:
    reflow = load_wave(wave)["reflow_script"]
    script = (BATCHES / reflow["file"]).read_text(encoding="utf-8")
    assert len(script) == reflow["chars"]
    assert len(script.encode("utf-8")) == reflow["bytes_utf8"]


def test_generated_scripts_parse_as_async_javascript() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is optional for offline syntax validation")
    # Compiles function bodies without executing them or contacting Figma.
    program = """
const fs = require('fs');
const path = require('path');
const dir = process.argv[1];
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
for (const name of fs.readdirSync(dir).filter(n => n.endsWith('.js'))) {
  new AsyncFunction(fs.readFileSync(path.join(dir, name), 'utf8'));
}
"""
    result = subprocess.run(
        [node, "-e", program, str(BATCHES)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr
