#!/usr/bin/env python3
"""Generate 00_reflow_collection.js and bounded (<45k characters) component batch scripts for Figma section 42:17.

Usage:
  1) Generate reflow script only (while Track A curates):
     .venv\\Scripts\\python.exe helleristninger\\figma_sync\\build_collection_batches.py --reflow-only
  2) Generate reflow + curated component batches (once @verifier approves curated_wave_a.json):
     .venv\\Scripts\\python.exe helleristninger\\figma_sync\\build_collection_batches.py --curated helleristninger/figma_assets/curated_wave_a.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYNC_DIR = Path(__file__).resolve().parent
BATCH_DIR = SYNC_DIR / "collection_batches"
LEDGER_PATH = SYNC_DIR / "collection_state_ledger.json"

MAX_SCRIPT_CHARS = 45000
MAX_ITEMS_PER_BATCH = 55
CAT_ORDER = ("symbols", "human", "vessels", "animals", "unclassified")

SET_IDS = {
    "vessels": "28:9582",
    "animals": "28:9945",
    "human": "28:10388",
    "symbols": "28:10537",
    "unclassified": "28:10554",
    "tier_a_norway": "28:12628",
    "animals_tier_a": "28:12479",
}

REFLOW_JS = r"""// Reflow Figma section 42:17 (collection) into 6 clean 10-column lanes (w=7927)
// and shift Wave 1/2 editorial sections to x=8000, 9560, 11120, 12680 (y=-546).
// STRICTLY leaves 42:18 (helleristninger-tierB-thickened) untouched.

const page = await figma.getNodeByIdAsync("27:338");
if (!page || page.type !== "PAGE") throw new Error("Page 27:338 not found");
await figma.setCurrentPageAsync(page);

const section42_17 = await figma.getNodeByIdAsync("42:17");
if (!section42_17 || section42_17.type !== "SECTION") throw new Error("Section 42:17 not found");

const LANE_LAYOUT = [
  { key: "vessels",        id: "28:9582",  x: 100,  y: 100 },
  { key: "animals",        id: "28:9945",  x: 1409, y: 100 },
  { key: "human",          id: "28:10388", x: 2718, y: 100 },
  { key: "symbols",        id: "28:10537", x: 4027, y: 100 },
  { key: "unclassified",   id: "28:10554", x: 5336, y: 100 },
  { key: "tier_a_norway",  id: "28:12628", x: 6645, y: 100 },
  { key: "animals_tier_a", id: "28:12479", x: 6645, y: 722 }
];

const fetchedSets = await Promise.all(LANE_LAYOUT.map(l => figma.getNodeByIdAsync(l.id)));
const mutatedNodeIds = [];
const setsReport = [];
let maxLaneBottom = 0;

for (let i = 0; i < LANE_LAYOUT.length; i++) {
  const spec = LANE_LAYOUT[i];
  const node = fetchedSets[i];
  if (!node || node.type !== "COMPONENT_SET") {
    throw new Error(`Expected COMPONENT_SET for ${spec.key} (${spec.id}), got ${node?.type}`);
  }
  let targetY = spec.y;
  if (spec.key === "animals_tier_a") {
    const tierA = fetchedSets[i - 1];
    targetY = Math.max(722, Math.ceil(tierA.y + tierA.height + 100));
  }
  node.x = spec.x;
  node.y = targetY;
  mutatedNodeIds.push(node.id);
  maxLaneBottom = Math.max(maxLaneBottom, node.y + node.height);

  const sampleChild = node.children.length > 0 ? node.children[0] : null;
  const secondChild = node.children.length > 1 ? node.children[1] : null;
  let vectorSample = null;
  if (sampleChild && "children" in sampleChild && sampleChild.children.length > 0) {
    const v0 = sampleChild.children[0];
    vectorSample = { id: v0.id, name: v0.name, type: v0.type, x: v0.x, y: v0.y, w: v0.width, h: v0.height };
  }
  setsReport.push({
    key: spec.key,
    id: node.id,
    name: node.name,
    x: node.x,
    y: node.y,
    w: node.width,
    h: node.height,
    childCount: node.children.length,
    sampleChild: sampleChild ? {
      name: sampleChild.name,
      x: sampleChild.x,
      y: sampleChild.y,
      w: sampleChild.width,
      h: sampleChild.height,
      dx: secondChild ? Math.round((secondChild.x - sampleChild.x) * 10) / 10 : null,
      vectorSample
    } : null
  });
}

// Inspect any non-set direct children inside 42:17 (labels/headers) for awareness
const otherChildren = section42_17.children
  .filter(c => !LANE_LAYOUT.some(l => l.id === c.id))
  .map(c => ({ id: c.id, name: c.name, type: c.type, x: c.x, y: c.y, w: c.width, h: c.height }));

const newH = Math.max(13182, Math.ceil(maxLaneBottom + 200));
section42_17.resizeWithoutConstraints(7927, newH);
mutatedNodeIds.push(section42_17.id);

// Move any existing editorial sections cleanly to x >= 8000
const EDITORIAL_TARGETS = [
  { id: "124:2",   name: "Scientific Record — v2026.W48 Overview", x: 8000,  y: -546 },
  { id: "124:128", name: "True-Scale Multi-Layer Specimens (mm)",  x: 9560,  y: -546 },
  { id: "124:154", name: "Helleristning 750 — Production & Consolidation", x: 11120, y: -546 },
  { id: null,      name: "Chronology (9000 BCE–500 CE), Atlas & Open Dataset", x: 12680, y: -546 }
];

const movedEditorial = [];
for (const ed of EDITORIAL_TARGETS) {
  let n = ed.id ? await figma.getNodeByIdAsync(ed.id) : null;
  if (!n) {
    n = page.children.find(c => c.type === "SECTION" && c.name === ed.name && c.id !== "42:18" && c.id !== "42:17");
  }
  if (n && n.id !== "42:18" && n.id !== "42:17") {
    n.x = ed.x;
    n.y = ed.y;
    mutatedNodeIds.push(n.id);
    movedEditorial.push({ id: n.id, name: n.name, x: n.x, y: n.y, w: n.width, h: n.height });
  }
}

return {
  success: true,
  section42_17: {
    id: section42_17.id,
    x: section42_17.x,
    y: section42_17.y,
    w: section42_17.width,
    h: section42_17.height,
    right: section42_17.x + section42_17.width
  },
  setsReport,
  otherChildren,
  movedEditorial,
  mutatedCount: mutatedNodeIds.length
};
"""


BATCH_TEMPLATE_JS = r"""// Idempotent component-set batch append for 42:17 (collection)
// Category: __CAT__ | Set ID: __SET_ID__ | Batch: __BATCH_NAME__

const SET_ID = "__SET_ID__";
const SECTION_ID = "42:17";
const ITEMS = __ITEMS_JSON__;

const page = await figma.getNodeByIdAsync("27:338");
if (!page || page.type !== "PAGE") throw new Error("Page 27:338 not found");
await figma.setCurrentPageAsync(page);

const [section, compSet] = await Promise.all([
  figma.getNodeByIdAsync(SECTION_ID),
  figma.getNodeByIdAsync(SET_ID)
]);
if (!section || section.type !== "SECTION") throw new Error("Section 42:17 not found");
if (!compSet || compSet.type !== "COMPONENT_SET" || compSet.parent.id !== section.id) throw new Error("Unexpected destination: " + SET_ID);
const inkStyles = (await figma.getLocalPaintStylesAsync()).filter(s => s.name === "Ink");
if (inkStyles.length !== 1) throw new Error("Expected one local Ink paint style; no components created");
const inkStyle = inkStyles[0];

// Detect existing count & deduplicate by variant name
const existingCount = compSet.children.length;
const existingNames = new Set(compSet.children.map(c => c.name));
const cols = 10;

const createdNodeIds = [];
const skippedNames = [];
let idx = existingCount;

for (const item of ITEMS) {
  if (existingNames.has(item.variant_name)) {
    skippedNames.push(item.variant_name);
    continue;
  }

  const vec = figma.createVector();
  vec.name = "path_" + item.figure_id;
  vec.vectorPaths = [{
    windingRule: "EVENODD",
    data: item.d
  }];
  await vec.setFillStyleIdAsync(inkStyle.id);
  vec.strokes = [];

  // Normalize to max 80px box preserving aspect ratio
  const maxDim = Math.max(vec.width, vec.height, 1);
  if (maxDim > 80.5 || maxDim < 79.5) {
    const sc = 80.0 / maxDim;
    vec.resize(Math.max(1, vec.width * sc), Math.max(1, vec.height * sc));
  }
  const vw = Math.max(1, Math.round(vec.width * 100) / 100);
  const vh = Math.max(1, Math.round(vec.height * 100) / 100);

  const comp = figma.createComponent();
  comp.name = item.variant_name;
  if (item.description) comp.description = item.description;
  comp.resize(vw, vh);
  comp.fills = [];
  comp.clipsContent = false;
  comp.appendChild(vec);
  vec.x = 0;
  vec.y = 0;

  const col = idx % cols;
  const row = Math.floor(idx / cols);
  compSet.appendChild(comp);
  comp.x = Math.round((20 + col * 118 + (80 - vw) / 2) * 100) / 100;
  comp.y = Math.round((20 + row * 134 + (80 - vh) / 2) * 100) / 100;

  existingNames.add(item.variant_name);
  createdNodeIds.push(comp.id);
  idx++;
}

// Resize COMPONENT_SET using exact verified grid formula
const totalChildren = compSet.children.length;
const rows = Math.max(1, Math.ceil(totalChildren / cols));
const setW = totalChildren < cols ? Math.max(compSet.width, 20 + Math.max(0, totalChildren - 1) * 118 + 80 + 20) : 1182;
const setH = 120 + Math.max(0, rows - 1) * 134;
compSet.resizeWithoutConstraints(setW, setH);

// Ensure 42:17 height accommodates expanded set without clipping
const neededSectionH = Math.ceil(compSet.y + compSet.height + 200);
if (neededSectionH > section.height || section.width < 7927) {
  section.resizeWithoutConstraints(Math.max(7927, section.width), Math.max(section.height, neededSectionH));
}

return {
  success: true,
  batch: "__BATCH_NAME__",
  category: "__CAT__",
  setId: compSet.id,
  addedCount: createdNodeIds.length,
  skippedCount: skippedNames.length,
  totalInSet: compSet.children.length,
  setBounds: { x: compSet.x, y: compSet.y, w: compSet.width, h: compSet.height },
  sectionBounds: { w: section.width, h: section.height },
  createdNodeIds
};
"""


def load_curated_items(curated_path: Path) -> list[dict]:
    data = json.loads(curated_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if "items" in data:
            return data["items"]
        if "assets" in data:
            return data["assets"]
        # Possibly grouped by category dict
        out = []
        for cat, lst in data.items():
            if isinstance(lst, list):
                for it in lst:
                    if "category" not in it:
                        it["category"] = cat
                    out.append(it)
        return out
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported curated JSON structure in {curated_path}")


def normalize_svg_path_for_figma(d: str) -> str:
    """Ensure space after every SVG command letter and remove commas for Figma vectorPaths."""
    d = d.replace(",", " ")
    d = re.sub(r"([MLCQHSTAZmlcqhstaz])(?=[0-9\-\.])", r"\1 ", d)
    d = re.sub(r"([0-9])(?=[MLCQHSTAZmlcqhstaz])", r"\1 ", d)
    return re.sub(r"\s+", " ", d).strip()


def normalize_item(raw: dict) -> dict:
    cat = raw.get("category") or raw.get("target_set") or "unclassified"
    fid = raw.get("figure_id") or raw.get("id")
    if not isinstance(fid, str) or not fid.strip():
        raise ValueError("Missing or invalid figure_id on curated item")
    if cat not in CAT_ORDER:
        raise ValueError(f"Unsupported primary collection category {cat!r} for {fid}")
    d = raw.get("d") or raw.get("path_d") or raw.get("svg_path_d")
    if not isinstance(d, str) or not d.strip():
        raise ValueError(f"Missing vector path 'd' on curated item {fid}")
    vname = raw.get("variant_name") or raw.get("name")
    if not isinstance(vname, str) or not vname.strip():
        raise ValueError(f"Missing variant_name on curated item {fid}")
    if not vname.startswith("Property 1="):
        vname = "Property 1=" + vname
    return {
        "category": cat,
        "figure_id": fid,
        "variant_name": vname,
        "description": (raw.get("description") or "")[:300],
        "d": normalize_svg_path_for_figma(d),
    }


def render_batch_js(cat: str, set_id: str, batch_name: str, items: list[dict]) -> str:
    compact = [
        {
            "figure_id": it["figure_id"],
            "variant_name": it["variant_name"],
            "description": it["description"],
            "d": it["d"],
        }
        for it in items
    ]
    return (
        BATCH_TEMPLATE_JS
        .replace("__CAT__", cat)
        .replace("__SET_ID__", set_id)
        .replace("__BATCH_NAME__", batch_name)
        .replace("__ITEMS_JSON__", json.dumps(compact, ensure_ascii=True))
    )


def read_batch_items(script: str) -> list[dict]:
    """Read the exact embedded JSON payload without executing JavaScript."""
    match = re.search(r"^const ITEMS = (\[.*\]);$", script, re.MULTILINE)
    if not match:
        raise ValueError("Missing generated ITEMS array")
    return json.loads(match.group(1))


def checked_filename(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"Unsafe output filename: {name!r}")
    return name


def manifest_template() -> dict:
    return {
        "file_key": "w0sThYnGJQo1cPrYx7GQR8",
        "page_id": "27:338",
        "reflow_script": {
            "file": "00_reflow_collection.js",
            "chars": len(REFLOW_JS),
            "bytes_utf8": len(REFLOW_JS.encode("utf-8")),
        },
        "batches": [],
    }


def plan_batches(raw_items, existing_by_set, start_batch=1, existing_figure_ids=()):
    """Plan a complete import before writing anything; preserve input order."""
    if start_batch < 1:
        raise ValueError("start_batch must be positive")
    by_cat = defaultdict(list)
    existing = {k: set(v) for k, v in existing_by_set.items()}
    figures = set()
    variants = set()
    previous_ids = set(existing_figure_ids)
    for raw in raw_items:
        item = normalize_item(raw)
        cat, fid = item["category"], item["figure_id"]
        if fid in figures:
            raise ValueError(f"Repeated curated figure ID: {fid}")
        figures.add(fid)
        variant = (SET_IDS[cat], item["variant_name"])
        if variant in variants:
            raise ValueError(f"Repeated curated variant name: {variant}")
        variants.add(variant)
        names = existing.setdefault(SET_IDS[cat], set())
        if fid not in previous_ids and item["variant_name"] not in names:
            names.add(item["variant_name"])
            by_cat[cat].append(item)

    manifest, scripts = manifest_template(), {}
    batch_num = start_batch

    def emit(cat, items, canary=False):
        nonlocal batch_num
        name = f"batch_{batch_num:03d}_{cat}" + ("_canary" if canary else "")
        filename = name + ".js"
        script = render_batch_js(cat, SET_IDS[cat], name, items)
        if len(script) > MAX_SCRIPT_CHARS or len(items) > MAX_ITEMS_PER_BATCH:
            raise ValueError(f"Payload exceeds batch limit: {name} ({len(script)} characters)")
        scripts[filename] = script
        entry = dict(file=filename, category=cat, set_id=SET_IDS[cat],
                     count=len(items), chars=len(script))
        if canary:
            entry["canary"] = True
        manifest["batches"].append(entry)
        batch_num += 1

    for cat in CAT_ORDER:
        items = by_cat[cat]
        if cat == "symbols" and batch_num == 1 and items:
            # Fit the canary within the same hard limit as every other batch.
            size = min(10, len(items))
            while size > 1 and len(render_batch_js(cat, SET_IDS[cat],
                    "batch_001_symbols_canary", items[:size])) > MAX_SCRIPT_CHARS:
                size -= 1
            emit(cat, items[:size], canary=True)
            items = items[size:]
        chunk = []
        for item in items:
            candidate = chunk + [item]
            name = f"batch_{batch_num:03d}_{cat}"
            too_large = (len(candidate) > MAX_ITEMS_PER_BATCH or
                         len(render_batch_js(cat, SET_IDS[cat], name, candidate)) > MAX_SCRIPT_CHARS)
            if chunk and too_large:
                emit(cat, chunk)
                chunk = [item]
            else:
                chunk = candidate
        if chunk:
            emit(cat, chunk)
    return manifest, scripts


def write_outputs(directory: Path, outputs: dict[str, str], *, refresh=False):
    """Preflight collisions before touching any existing batch or manifest."""
    for name, content in outputs.items():
        path = directory / checked_filename(name)
        if path.exists() and path.read_text(encoding="utf-8") != content and not refresh:
            raise FileExistsError(f"Refusing to overwrite {path}; use a fresh output directory")
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        path = directory / name
        if path.exists() and path.read_text(encoding="utf-8") == content:
            continue
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(path)


def refresh_manifests(directory: Path, names: list[str]):
    """Re-render committed scripts with their exact existing payloads and names."""
    outputs = {}
    seen = set()
    for name in names:
        manifest = json.loads((directory / checked_filename(name)).read_text(encoding="utf-8"))
        if manifest.get("file_key") != manifest_template()["file_key"]:
            raise ValueError(f"Unexpected destination in {name}")
        for entry in manifest["batches"]:
            filename = checked_filename(entry["file"])
            if filename in seen:
                raise ValueError(f"Batch occurs in more than one manifest: {filename}")
            seen.add(filename)
            items = read_batch_items((directory / filename).read_text(encoding="utf-8"))
            if len(items) != entry["count"]:
                raise ValueError(f"Count mismatch in {filename}")
            if SET_IDS.get(entry["category"]) != entry["set_id"]:
                raise ValueError(f"Destination mismatch in {filename}")
            script = render_batch_js(entry["category"], entry["set_id"], Path(filename).stem, items)
            if len(script) > MAX_SCRIPT_CHARS:
                raise ValueError(f"Refreshed script exceeds limit: {filename}")
            outputs[filename] = script
            entry["chars"] = len(script)
        manifest["reflow_script"] = manifest_template()["reflow_script"]
        outputs[name] = json.dumps(manifest, indent=2)
    outputs["00_reflow_collection.js"] = REFLOW_JS
    write_outputs(directory, outputs, refresh=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reflow-only", action="store_true")
    mode.add_argument("--curated", type=Path)
    mode.add_argument("--refresh-manifests", nargs="+")
    parser.add_argument("--dedup-against", type=Path, nargs="*", default=[])
    parser.add_argument("--start-batch", type=int, default=1)
    parser.add_argument("--manifest-name", default="batch_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=BATCH_DIR)
    parser.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    args = parser.parse_args()
    directory = args.output_dir

    if args.reflow_only:
        # A reflow-only run must never replace a real import manifest.
        write_outputs(directory, {"00_reflow_collection.js": REFLOW_JS})
        return
    if args.refresh_manifests:
        refresh_manifests(directory, args.refresh_manifests)
        return

    manifest_name = checked_filename(args.manifest_name)
    if not manifest_name.endswith(".json"):
        parser.error("--manifest-name must end in .json")
    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    existing = {k: set(v) for k, v in ledger.get("existing_names_by_set", {}).items()}
    existing_ids = set()
    # A missing dedup source is an error, not permission to duplicate assets.
    for previous in args.dedup_against:
        for raw in load_curated_items(previous):
            item = normalize_item(raw)
            existing.setdefault(SET_IDS[item["category"]], set()).add(item["variant_name"])
            existing_ids.add(item["figure_id"])

    # Do not silently duplicate previously prepared waves in this directory (or baseline BATCH_DIR).
    owned_files = set()
    prior_dirs = [directory]
    if directory.resolve() != BATCH_DIR.resolve() and args.ledger.resolve() == LEDGER_PATH.resolve() and BATCH_DIR.exists():
        prior_dirs.append(BATCH_DIR)
    for prior_dir in prior_dirs:
        for prior in sorted(prior_dir.glob("batch_manifest*.json")):
            if prior_dir == directory and prior.name == manifest_name:
                continue
            prior_manifest = json.loads(prior.read_text(encoding="utf-8"))
            for entry in prior_manifest["batches"]:
                name = checked_filename(entry["file"])
                owned_files.add(name)
                items = read_batch_items((prior_dir / name).read_text(encoding="utf-8"))
                existing.setdefault(entry["set_id"], set()).update(i["variant_name"] for i in items)
                existing_ids.update(i["figure_id"] for i in items)

    manifest, outputs = plan_batches(load_curated_items(args.curated), existing, args.start_batch, existing_ids)
    if owned_files.intersection(outputs):
        parser.error("Batch filenames overlap an existing wave; select a new --start-batch")
    if manifest_name in outputs:
        parser.error("Manifest name collides with a batch")
    outputs["00_reflow_collection.js"] = REFLOW_JS
    outputs[manifest_name] = json.dumps(manifest, indent=2)
    write_outputs(directory, outputs)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
