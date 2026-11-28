#!/usr/bin/env python3
"""Export the verified Figma rock-art collection as uniform, transparent GIF frames."""
from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.sax.saxutils import quoteattr

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HELLER = ROOT / "helleristninger"
SYNC = HELLER / "figma_sync"
SHEETS = HELLER / "jigsaw_corpus" / "processed" / "figma_sheets"
NS = {"s": "http://www.w3.org/2000/svg"}
CATEGORIES = {
    "symbols": ("symbols", 8, 82, "28:10537"),
    "human": ("humans", 74, 512, "28:10388"),
    "vessels": ("vessels", 181, 968, "28:9582"),
    "animals": ("animals", 221, 524, "28:9945"),
    "unclassified": ("unclassified", 962, 1919, "28:10554"),
}
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
TOKEN = re.compile(r"[MLZ]|" + NUMBER)
SOURCE_TOTAL = 4005


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def polygon_contours(d: str) -> list[np.ndarray]:
    """Parse this corpus's closed, absolute M/L/Z paths without resampling."""
    tokens = TOKEN.findall(d)
    if TOKEN.sub("", d).strip(" ,\t\r\n"):
        raise ValueError("Unsupported SVG path command")
    contours, current = [], []
    i = 0
    while i < len(tokens):
        cmd = tokens[i]
        i += 1
        if cmd == "Z":
            if len(current) < 3:
                raise ValueError("Degenerate closed contour")
            contours.append(np.array(current, dtype=np.float64))
            current = []
        elif cmd in ("M", "L"):
            if cmd == "M" and current:
                raise ValueError("Unclosed contour")
            if cmd == "L" and not current:
                raise ValueError("Missing move command")
            if i + 1 >= len(tokens):
                raise ValueError("Incomplete coordinates")
            current.append((float(tokens[i]), float(tokens[i + 1])))
            i += 2
        else:
            raise ValueError(f"Unexpected token {cmd!r}")
    if current or not contours:
        raise ValueError("Open or empty SVG path")
    return contours


def sheet_entries(filename: str) -> list[dict]:
    root = ET.parse(SHEETS / filename).getroot()
    group = root.find("s:g[@id='silhouettes']", NS)
    if group is None:
        raise ValueError(f"No silhouettes in {filename}")
    out = []
    for element in group:
        path = element.find("s:path", NS)
        if path is None or len(element) != 1:
            raise ValueError(f"Unexpected silhouette structure: {element.attrib}")
        out.append({
            "figure_id": element.attrib["data-asset-id"],
            "variant_name": element.attrib["id"],
            "d": path.attrib["d"],
            "fill_rule": path.attrib.get("fill-rule", "nonzero"),
        })
    return out


def live_records(directory: Path, category: str, parts: int = 1) -> list:
    names = [category] if parts == 1 else [f"{category}-{i}" for i in range(1, parts + 1)]
    result = []
    for name in names:
        data = read_json(directory / f"jigsaw-export-{name}.json")
        result.extend(data["originals"])
    return result


def build_inventory(live_dir: Path | None):
    catalog_path = HELLER / "jigsaw_corpus" / "processed" / "catalog.json"
    if not catalog_path.is_file():
        raise FileNotFoundError("The original processed corpus is missing. Restore it using SHADOW_PC.md.")
    catalog = {x["asset_id"]: x for x in read_json(catalog_path)}
    ledger = read_json(SYNC / "collection_sync_verified.json")
    verified = {x["figure_id"]: x for x in ledger["records"]}
    curated = {}
    for wave in ("a", "b"):
        data = read_json(HELLER / "figma_assets" / f"curated_wave_{wave}.json")
        for item in data["assets"]:
            fid = item["figure_id"]
            if fid in curated:
                raise ValueError(f"Repeated curated figure {fid}")
            curated[fid] = {**item, "wave": wave}
    if set(curated) != set(verified):
        raise ValueError("Curated assets and verified Figma ledger disagree")
    dataset = {}
    with (HELLER / "dataset" / "figures.jsonl").open(encoding="utf-8-sig") as file:
        for line in file:
            item = json.loads(line)
            fid = item["figure_id"]
            if fid in curated:
                if fid in dataset:
                    raise ValueError(f"Duplicate dataset figure {fid}")
                dataset[fid] = item
    if set(dataset) != set(curated):
        raise ValueError(f"{len(set(curated) - set(dataset))} curated figures lack dataset provenance")

    entries, placements = [], []
    original_by_id = {}
    for category, (sheet, baseline, count, set_id) in CATEGORIES.items():
        originals = sheet_entries(f"by_family_{sheet}.svg")
        if len(originals) != baseline:
            raise ValueError(f"Unexpected original count in {category}")
        live = live_records(live_dir, category, 3 if category == "unclassified" else 1) if live_dir else []
        live_by_id = {row[1]: row for row in live}
        if live_dir and (len(live_by_id) != baseline or set(live_by_id) != {x["figure_id"] for x in originals}):
            raise ValueError(f"Live Figma baseline does not match {category}")
        for item in originals:
            fid = item["figure_id"]
            c = catalog[fid]
            if fid in original_by_id:
                raise ValueError(f"Repeated original primary figure: {fid}")
            row = live_by_id.get(fid)
            entry = {
                **item, "category": category, "wave": "original",
                "node_id": row[0] if row else "", "set_id": set_id,
                "motif_class": c.get("motif_class"), "site": c.get("site"),
                "country": c.get("country"), "source_id": c.get("source_id"),
                "source_url": c.get("source_url"), "rights_holder": c.get("creator"),
                "licence": c.get("license"), "licence_url": c.get("license_url"),
                "commercial_ok": c.get("commercial_ok"),
                "live_size": row[2:4] if row else None,
            }
            entries.append(entry)
            original_by_id[fid] = entry
        for record in ledger["records"]:
            if record["category"] != category:
                continue
            fid = record["figure_id"]
            c, meta = curated[fid], dataset[fid]
            if c["variant_name"] != record["name"] or c["set_id"] != set_id or c["wave"] != record["wave"]:
                raise ValueError(f"Figma ledger identity mismatch: {fid}")
            entries.append({
                "figure_id": fid, "variant_name": c["variant_name"], "d": c["d"],
                "fill_rule": c.get("fill_rule", "evenodd"), "category": category,
                "wave": c["wave"], "node_id": record["nodeId"], "set_id": set_id,
                "motif_class": c.get("motif_class"), "site": c.get("site"),
                "country": c.get("country"), "source_id": meta.get("source_id"),
                "source_url": meta.get("source_url"), "rights_holder": meta.get("rights_holder"),
                "licence": meta.get("licence"), "licence_url": meta.get("licence_url"),
                "commercial_ok": meta.get("commercial_ok"), "live_size": None,
            })
        if sum(x["category"] == category for x in entries) != count:
            raise ValueError(f"Unexpected primary component count in {category}")
    if len(entries) != SOURCE_TOTAL or len({x["figure_id"] for x in entries}) != SOURCE_TOTAL:
        raise ValueError("Primary collection count/uniqueness check failed")

    for index, entry in enumerate(entries, 1):
        entry["index"] = index
        entry["filename"] = f"{index:05d}_{entry['category']}_{entry['figure_id']}.png"
        placements.append({
            "placement": "primary", "category": entry["category"],
            "figure_id": entry["figure_id"], "node_id": entry["node_id"],
            "set_id": entry["set_id"], "filename": entry["filename"],
        })
    tier_specs = [
        ("tier_a_norway", "tierA_norway.svg", 38, "28:12628", 1),
        ("animals_tier_a", "tierA_nordic.svg", 74, "28:12479", 1),
        ("tier_b", "tierB_thickened.svg", 1372, "28:12709", 4),
    ]
    for category, filename, count, set_id, parts in tier_specs:
        tier = sheet_entries(filename)
        if len(tier) != count:
            raise ValueError(f"Unexpected tier count {category}")
        live = live_records(live_dir, category, parts) if live_dir else []
        live_by_id = {row[1]: row for row in live}
        if live_dir and (len(live_by_id) != count or set(live_by_id) != {x["figure_id"] for x in tier}):
            raise ValueError(f"Live tier inventory mismatch: {category}")
        for item in tier:
            fid = item["figure_id"]
            primary = original_by_id[fid]
            if item["d"] != primary["d"] or item["fill_rule"] != primary["fill_rule"]:
                raise ValueError(f"Tier is not an exact source-path repeat: {fid}")
            row = live_by_id.get(fid)
            placements.append({
                "placement": "supplementary", "category": category, "figure_id": fid,
                "node_id": row[0] if row else "", "set_id": set_id,
                "filename": primary["filename"],
            })
    if len(placements) != 5489:
        raise ValueError("Unexpected placement count")
    return entries, placements


def render(entry: dict, directory: Path, size: int, margin: int, ss: int, ink: tuple[int, ...]):
    contours = polygon_contours(entry["d"])
    points = np.concatenate(contours)
    lo, hi = points.min(axis=0), points.max(axis=0)
    width, height = hi - lo
    if min(width, height) <= 0 or not np.isfinite(points).all():
        raise ValueError(f"Invalid bounds: {entry['figure_id']}")
    if entry["live_size"]:
        expected = np.array(entry["live_size"])
        actual = np.array([width, height]) * (80 / max(width, height))
        if not np.allclose(expected, actual, atol=0.15):
            raise ValueError(f"Live Figma dimensions differ: {entry['figure_id']} {expected} {actual}")
    scale = (size - 2 * margin) / max(width, height)
    center = (lo + hi) / 2
    polys = [
        np.rint(((c - center) * scale + size / 2) * ss).astype(np.int32)
        for c in contours
    ]
    canvas = (size * ss, size * ss)
    mask = np.zeros(canvas, dtype=np.uint8)
    rule = entry["fill_rule"].lower()
    if rule == "evenodd" or len(polys) == 1:
        cv2.fillPoly(mask, polys, 255, lineType=cv2.LINE_8)
    elif rule == "nonzero":
        # Sum signed contour masks, retaining same-direction nesting and holes.
        winding = np.zeros(canvas, dtype=np.int16)
        tmp = np.zeros(canvas, dtype=np.uint8)
        for poly in polys:
            tmp.fill(0)
            cv2.fillPoly(tmp, [poly], 1)
            direction = 1 if cv2.contourArea(poly, oriented=True) > 0 else -1
            if direction == 1:
                winding += tmp
            else:
                winding -= tmp
        mask[winding != 0] = 255
    else:
        raise ValueError(f"Unsupported fill rule {rule}")
    alpha = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
    nonzero = cv2.findNonZero(alpha)
    if nonzero is None:
        raise ValueError(f"Empty raster: {entry['figure_id']}")
    x, y, w, h = cv2.boundingRect(nonzero)
    if x < margin - 2 or y < margin - 2 or x + w > size - margin + 2 or y + h > size - margin + 2:
        raise ValueError(f"Clipped raster: {entry['figure_id']}")
    # Straight alpha: one consistent ink color even in anti-aliased pixels.
    bgra = np.empty((size, size, 4), dtype=np.uint8)
    bgra[:, :, :3] = ink[::-1]
    bgra[:, :, 3] = alpha
    ok, encoded = cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError(f"Could not encode {entry['figure_id']}")
    (directory / entry["filename"]).write_bytes(encoded.tobytes())
    side = size / scale
    view = f"{center[0]-side/2:.9g} {center[1]-side/2:.9g} {side:.9g} {side:.9g}"
    color = "#" + "".join(f"{n:02x}" for n in ink)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
           f'viewBox="{view}"><path d={quoteattr(entry["d"])} '
           f'fill="{color}" fill-rule="{rule}"/></svg>\n')
    (directory / "svg" / Path(entry["filename"]).with_suffix(".svg")).write_text(svg, encoding="utf-8")
    return (x, y, w, h)


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live-inventory-dir", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--margin", type=int, default=32)
    parser.add_argument("--supersample", type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument("--ink", default="#111111", help="Six-digit RGB hex, e.g. #FFFFFF for white")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if not (16 <= args.size <= 4096 and 2 <= args.margin < args.size / 2 and 1 <= args.workers <= 16):
        parser.error("Invalid size, margin or worker count")
    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", args.ink):
        parser.error("Invalid ink color")
    ink = tuple(int(args.ink[i:i+2], 16) for i in (1, 3, 5))
    cv2.setNumThreads(1)
    entries, placements = build_inventory(args.live_inventory_dir)
    print(f"Verified source inventory: {len(entries)} primary figures, {len(placements)} placements", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=output.name + "-partial-", dir=output.parent))
    try:
        (temp / "svg").mkdir()
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(lambda entry: render(entry, temp, args.size, args.margin, args.supersample, ink), entries)
            for i, bbox in enumerate(results, 1):
                entries[i - 1]["raster_bbox"] = ",".join(map(str, bbox))
                if i % 250 == 0 or i == len(entries):
                    print(f"Rendered {i}/{len(entries)} PNG + SVG pairs", flush=True)
        for name, sequence in [
            ("primary_order.txt", [x["filename"] for x in entries]),
            ("all_placements_order.txt", [x["filename"] for x in placements]),
        ]:
            (temp / name).write_text("\n".join(sequence) + "\n", encoding="utf-8")
        write_csv(temp / "manifest.csv", entries, [
            "index", "filename", "figure_id", "variant_name", "category", "wave",
            "node_id", "set_id", "motif_class", "site", "country", "source_id",
            "source_url", "rights_holder", "licence", "licence_url", "commercial_ok",
            "fill_rule", "raster_bbox",
        ])
        write_csv(temp / "placements.csv", placements, [
            "placement", "category", "figure_id", "node_id", "set_id", "filename",
        ])
        counts = {category: sum(e["category"] == category for e in entries) for category in CATEGORIES}
        summary = {
            "primary_figures": len(entries), "all_placements": len(placements),
            "repeated_supplementary_placements": len(placements) - len(entries),
            "categories": counts, "size_px": args.size, "margin_px": args.margin,
            "supersampling": args.supersample, "ink": args.ink.upper(), "background": "transparent",
            "source": "original local Figma sheet paths + verified curated Wave A/B source paths",
            "live_original_inventory_checked": args.live_inventory_dir is not None,
            "curated_figma_nodes_verified_by": "helleristninger/figma_sync/collection_sync_verified.json",
        }
        (temp / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (temp / "README.txt").write_text(
            "HELLERISTNINGER - GIF FRAME EXPORT\n"
            f"{len(entries)} individual transparent {args.size} x {args.size} PNG files; corresponding editable SVGs in svg/.\n"
            "Use primary_order.txt to cycle through every primary figure once. Use all_placements_order.txt\n"
            "to include the supplemental Tier A/B placements (which repeat original source geometry).\n"
            "The files are rendered directly from the source SVG paths, not interpolated between shapes.\n"
            "manifest.csv preserves individual provenance, licensing and node references. Check the rights\n"
            "of every source before sharing or selling the resulting GIF; a commercial_ok flag is not legal clearance.\n",
            encoding="utf-8")
        expected = {e["filename"] for e in entries}
        if {p.name for p in temp.glob("*.png")} != expected:
            raise ValueError("Final PNG inventory mismatch")
        if {p.name for p in (temp / "svg").glob("*.svg")} != {Path(n).with_suffix(".svg").name for n in expected}:
            raise ValueError("Final SVG inventory mismatch")
        if output.exists():
            raise FileExistsError(f"Output appeared while rendering: {output}")
        # Windows Explorer and antivirus indexing can briefly hold new files open.
        for attempt in range(10):
            try:
                temp.rename(output)
                break
            except PermissionError:
                if attempt == 9 or output.exists():
                    raise
                time.sleep(0.5 * (attempt + 1))
    except BaseException:
        print(f"Partial output retained for inspection: {temp}", flush=True)
        raise
    print(json.dumps(summary, indent=2), flush=True)
    print(f"EXPORTED: {output}", flush=True)


if __name__ == "__main__":
    main()
