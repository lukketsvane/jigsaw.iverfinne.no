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

def test_committed_import_ledger_covers_every_manifest_variant() -> None:
    progress = json.loads((SYNC / "collection_sync_progress.json").read_text(encoding="utf-8"))
    ledger = json.loads((SYNC / progress["verification_ledger"]).read_text(encoding="utf-8"))
    expected = {}
    batch_counts = {}
    for wave in MANIFESTS:
        for entry in load_wave(wave)["batches"]:
            items = read_items((BATCHES / entry["file"]).read_text(encoding="utf-8"))
            batch_counts[entry["file"]] = (wave, entry["category"], entry["count"])
            for item in items:
                expected[item["figure_id"]] = (wave, entry["category"], entry["file"], entry["set_id"], item["variant_name"])
    assert progress["status"] == "complete"
    assert ledger["fileKey"] == progress["fileKey"]
    assert ledger["pageId"] == progress["pageId"]
    assert ledger["sectionId"] == progress["sectionId"]
    assert len(ledger["batches"]) == progress["completed_batches"] == len(batch_counts)
    for batch in ledger["batches"]:
        assert (batch["wave"], batch["category"], batch["count"]) == batch_counts.pop(batch["file"])
        assert batch["status"] == "complete"
        assert batch["verified"] == batch["count"]
    assert not batch_counts
    node_ids = set()
    counts = Counter()
    for record in ledger["records"]:
        key = record["figure_id"]
        assert (record["wave"], record["category"], record["batch"], record["setId"], record["name"]) == expected.pop(key)
        assert re.fullmatch(r"\d+:\d+", record["nodeId"])
        assert record["nodeId"] not in node_ids
        node_ids.add(record["nodeId"])
        counts[record["category"], record["wave"]] += 1
    assert not expected
    assert len(node_ids) == progress["total_curated_verified"] == ledger["total_curated_verified"]
    assert progress["missing_curated"] == progress["invalid_curated_vectors"] == 0
    assert ledger["duplicate_variant_names_in_primary_sets"] == 0
    assert ledger["invalid_component_dimensions_in_primary_sets"] == 0
    assert ledger["out_of_bounds_components_in_primary_sets"] == 0
    total = 0
    for cat in {c for c, wave in counts}:
        state = progress["sets"][cat]
        assert state["baseline"] + counts[cat, "a"] == state["target_wave_a"]
        assert state["target_wave_a"] + counts[cat, "b"] == state["current"] == state["target_wave_b"]
        assert state["verified_wave_a"] == counts[cat, "a"]
        assert state["verified_wave_b"] == counts[cat, "b"]
        total += state["current"]
    assert total == progress["live_primary_set_components"] == ledger["live_primary_set_components"]


def test_collection_palette_and_generated_style_binding() -> None:
    palette = json.loads((SYNC / "collection_palette.json").read_text(encoding="utf-8"))
    assert palette["fileKey"] == load_wave("a")["file_key"]
    assert palette["pageId"] == load_wave("a")["page_id"]
    styles = {s["name"]: s for s in palette["styles"]}
    assert set(styles) == {"Ink", "Slate", "Muted", "Line", "Paper"}
    assert len({s["id"] for s in styles.values()}) == 5
    assert len({s["hex"] for s in styles.values()}) == 5
    assert all(re.fullmatch(r"#[0-9A-F]{6}", s["hex"]) for s in styles.values())
    assert sum(s["usage"] for s in styles.values()) == palette["audit"]["linkedPaintSlots"]
    assert palette["audit"]["unlinkedPaintSlots"] == 0
    for path in BATCHES.glob("batch_*.js"):
        script = path.read_text(encoding="utf-8")
        assert 's.name === "Ink"' in script, path.name
        assert "await vec.setFillStyleIdAsync(inkStyle.id)" in script, path.name
        assert "compSet.parent.id !== section.id" in script, path.name
        assert "vec.fills = " not in script, path.name


def _sample_item(fid="hr_test_001", category="symbols", d="M 0 0 L 10 0 L 10 10 Z"):
    return {"figure_id": fid, "category": category, "variant_name": fid, "d": d}


def test_planner_validates_duplicate_ids_unsupported_categories_and_size():
    from helleristninger.figma_sync.build_collection_batches import plan_batches, SET_IDS
    manifest, scripts = plan_batches([_sample_item(), _sample_item("hr_test_002", "animals")], {}, 1)
    assert [b["file"] for b in manifest["batches"]] == ["batch_001_symbols_canary.js", "batch_002_animals.js"]
    assert len(scripts) == 2
    manifest, _ = plan_batches([_sample_item()], {SET_IDS["symbols"]: {"Property 1=hr_test_001"}}, 101)
    assert not manifest["batches"]
    with pytest.raises(ValueError, match="Repeated curated figure ID"):
        plan_batches([_sample_item(), _sample_item(category="animals")], {})
    with pytest.raises(ValueError, match="Unsupported primary collection category"):
        plan_batches([_sample_item(category="tier_a_norway")], {})
    with pytest.raises(ValueError, match="figure_id"):
        plan_batches([_sample_item(fid="")], {})
    with pytest.raises(ValueError, match="Payload exceeds batch limit"):
        plan_batches([_sample_item(d="M 0 0 " + "L 1 1 " * 12000 + "Z")], {})
    with pytest.raises(ValueError, match="positive"):
        plan_batches([_sample_item()], {}, 0)


def test_output_collision_preflight_and_safe_refresh(tmp_path):
    from helleristninger.figma_sync.build_collection_batches import (
        plan_batches, write_outputs, refresh_manifests, REFLOW_JS,
    )
    manifest, scripts = plan_batches([_sample_item()], {}, 1)
    name = "batch_manifest.json"
    outputs = {**scripts, name: json.dumps(manifest, indent=2)}
    write_outputs(tmp_path, outputs)
    original = (tmp_path / name).read_bytes()
    write_outputs(tmp_path, {"00_reflow_collection.js": REFLOW_JS})
    assert (tmp_path / name).read_bytes() == original
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_outputs(tmp_path, {"new.js": "new", name: "{}"})
    assert not (tmp_path / "new.js").exists()
    assert (tmp_path / name).read_bytes() == original
    with pytest.raises(ValueError, match="Unsafe output filename"):
        write_outputs(tmp_path, {"../escape.js": "bad"})
    refresh_manifests(tmp_path, [name])
    assert (tmp_path / name).read_bytes() == original
    for filename, code in scripts.items():
        assert (tmp_path / filename).read_text(encoding="utf-8") == code


def test_isolated_wave_c_output_dir_preserves_waves_a_and_b(tmp_path, monkeypatch):
    import sys
    from helleristninger.figma_sync import build_collection_batches as mod

    wave_a = json.loads((ASSETS / "curated_wave_a.json").read_text(encoding="utf-8"))
    dup_from_a = wave_a["assets"][0]
    net_new = _sample_item("hr_wave_c_test_001", "symbols", "M0 0 L40 0 L40 40 L0 40Z")
    curated_c_path = tmp_path / "curated_wave_c_mock.json"
    curated_c_path.write_text(json.dumps({"assets": [dup_from_a, net_new]}), encoding="utf-8")

    out_dir = tmp_path / "collection_batches_wave_c"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_collection_batches.py",
            "--curated", str(curated_c_path),
            "--dedup-against", str(ASSETS / "curated_wave_a.json"), str(ASSETS / "curated_wave_b.json"),
            "--start-batch", "101",
            "--manifest-name", "batch_manifest_wave_c.json",
            "--output-dir", str(out_dir),
        ],
    )
    mod.main()

    manifest = json.loads((out_dir / "batch_manifest_wave_c.json").read_text(encoding="utf-8"))
    assert [b["file"] for b in manifest["batches"]] == ["batch_101_symbols.js"]
    assert manifest["batches"][0]["count"] == 1
    script = (out_dir / "batch_101_symbols.js").read_text(encoding="utf-8")
    assert 's.name === "Ink"' in script
    assert "await vec.setFillStyleIdAsync(inkStyle.id)" in script
    assert "M 0 0 L 40 0 L 40 40 L 0 40 Z" in script
    items = read_items(script)
    assert [i["figure_id"] for i in items] == ["hr_wave_c_test_001"]

    node = shutil.which("node")
    if node is not None:
        res = subprocess.run(
            [
                node, "-e",
                "const fs=require('fs'),AsyncFn=Object.getPrototypeOf(async function(){}).constructor;"
                "new AsyncFn(fs.readFileSync(process.argv[1],'utf8'));",
                str(out_dir / "batch_101_symbols.js"),
            ],
            capture_output=True, text=True, timeout=15, check=False,
        )
        assert res.returncode == 0, res.stderr


def test_wave_c_batches_if_generated():
    wave_c_dir = SYNC / "collection_batches_wave_c"
    manifest_path = wave_c_dir / "batch_manifest_wave_c.json"
    curated_path = ASSETS / "curated_wave_c.json"
    if not manifest_path.exists() or not curated_path.exists():
        pytest.skip("Wave C batches not generated yet")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    curated = json.loads(curated_path.read_text(encoding="utf-8"))
    by_id = {asset["figure_id"]: normalize_item(asset) for asset in curated["assets"]}

    # Verify zero overlap with Waves A & B
    prior_ids = set()
    prior_variants = set()
    for wave in MANIFESTS:
        for entry in load_wave(wave)["batches"]:
            for item in read_items((BATCHES / entry["file"]).read_text(encoding="utf-8")):
                prior_ids.add(item["figure_id"])
                prior_variants.add((entry["set_id"], item["variant_name"]))

    seen = set()
    counts = Counter()
    for entry in manifest["batches"]:
        filename = entry["file"]
        assert re.match(r"^batch_(\d{3})_", filename)
        assert int(re.match(r"^batch_(\d{3})_", filename).group(1)) >= 101
        script = (wave_c_dir / filename).read_text(encoding="utf-8")
        assert len(script) == entry["chars"] <= MAX_SCRIPT_CHARS
        assert 's.name === "Ink"' in script
        assert "await vec.setFillStyleIdAsync(inkStyle.id)" in script
        assert "vec.fills = " not in script
        items = read_items(script)
        assert len(items) == entry["count"]
        for item in items:
            fid = item["figure_id"]
            assert fid not in seen and fid not in prior_ids
            assert (entry["set_id"], item["variant_name"]) not in prior_variants
            assert item == {k: by_id[fid][k] for k in ("figure_id", "variant_name", "description", "d")}
            seen.add(fid)
        counts[entry["category"]] += len(items)
    assert seen == set(by_id)
    assert dict(counts) == curated["summary"]["accepted_by_category"]
