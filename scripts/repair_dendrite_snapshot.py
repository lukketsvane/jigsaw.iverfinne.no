#!/usr/bin/env python3
"""Propose conservative shared-seam repairs on a saved dendrite puzzle.

This is a geometry preflight, not a production release. The original bundle is
never modified; motif alignment and the full motion/SVG audits are not reused.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from heller_jigsaw.geometry.export import write_outline_svg, write_cut_svg, write_pieces_svg
from heller_jigsaw.geometry.outline import from_svg
from heller_jigsaw.geometry.partition import CanonicalEdge, FaceRecord, PlanarPartition
from heller_jigsaw.geometry.validate import ValidationConfig, analyze_piece_fabrication, validate_partition
from heller_jigsaw.production.audit import measure
from heller_jigsaw.production.geometry import face_from_edges
from heller_jigsaw.trilobite_dendrite.audit_and_lock import sparse_lock_check, sparse_pair_margin
from heller_jigsaw.trilobite_dendrite.export_and_render import (
    verify_exported_svgs, write_dendrite_assembly_svg, write_engrave_svg, write_production_svg,
)
from heller_jigsaw.trilobite_dendrite.trilobites import verify_engraving_clearance

TIP_LIMIT = 6.0
TARGET_TIP = 5.95
AREA_RATIO_LIMIT = 4.0
AREA_RATIO_TARGET = 3.95
MIN_SEG = 0.065
MIN_LOCK = 3.0
KERFS = (0.10, 0.15, 0.20, 0.25)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_engraving(path: Path):
    root = ET.parse(path).getroot()
    strokes = {}
    for group in root.iter():
        if "data-face-id" not in group.attrib:
            continue
        face = int(group.attrib["data-face-id"])
        if face in strokes:
            raise ValueError(f"Duplicate engraving group: {face}")
        paths = []
        for element in group:
            if element.tag.split("}")[-1] != "path":
                raise ValueError("Unexpected engraving element")
            tokens = element.attrib["d"].split()
            if len(tokens) % 3 or tokens[0] != "M" or any(
                tokens[i] != "L" for i in range(3, len(tokens), 3)
            ):
                raise ValueError("Only absolute open M/L engraving paths are supported")
            points = [(float(tokens[i+1]), float(tokens[i+2])) for i in range(0, len(tokens), 3)]
            if len(points) < 2:
                raise ValueError("Degenerate engraving path")
            paths.append(points)
        strokes[face] = paths
    return strokes


def rebuild(data, outline, *, stale_faces=()):
    """Reconstruct every face from shared seams, never trusting stale exteriors."""
    vertices = [tuple(x) for x in data["vertices"]]
    edges = []
    raw_edges = data["edges"]
    if data["units"] != "mm" or data["num_pieces"] != len(data["faces"]):
        raise ValueError("Unexpected partition units or count")
    for eid, row in enumerate(raw_edges):
        if row["edge_id"] != eid:
            raise ValueError("Noncontiguous edge IDs")
        coords = [tuple(x) for x in row["coords"]]
        start, end = row["v_start"], row["v_end"]
        if not (0 <= start < len(vertices) and 0 <= end < len(vertices)):
            raise ValueError(f"Invalid edge vertex reference: {eid}")
        if len(coords) < 2 or coords[0] != vertices[start] or coords[-1] != vertices[end]:
            raise ValueError(f"Invalid edge endpoint {eid}")
        edges.append(CanonicalEdge(eid, start, end, row["left_face"], row["right_face"], coords))
    faces = []
    stale = set(stale_faces)
    for i, row in enumerate(data["faces"]):
        if row["face_id"] != i:
            raise ValueError("Noncontiguous face IDs")
        refs = row["edge_refs"]
        if not refs or any(not 0 <= eid < len(raw_edges) for eid, _ in refs):
            raise ValueError(f"Invalid face edge references: {i}")
        first, first_rev = refs[0]
        last, last_rev = refs[-1]
        if raw_edges[first]["coords"][-1 if first_rev else 0] != raw_edges[last]["coords"][0 if last_rev else -1]:
            raise ValueError(f"Unclosed shared-edge ring: {i}")
        poly = face_from_edges(row, raw_edges)
        if not poly.is_valid or poly.interiors or poly.area <= 0:
            raise ValueError(f"Invalid reconstructed face: {i}")
        if i not in stale and poly.symmetric_difference(Polygon(row["exterior"])).area > 1e-6:
            raise ValueError(f"Face/edge disagreement: {i}")
        metadata = copy.deepcopy(row["metadata"])
        if i in stale:
            # The previous source-motif fidelity is no longer measured for this face.
            metadata.pop("aligned_iou", None)
            metadata.pop("direct_iou", None)
        faces.append(FaceRecord(i, [tuple(r) for r in row["edge_refs"]], poly, metadata))
    return PlanarPartition(outline, vertices, edges, faces,
                           {int(k): list(v) for k, v in data["adjacency"].items()})


def tip(poly):
    return float(measure(poly, kerf=0.25, r=1.5)["max_tip_loss_mm"])


def fabrication_ok(poly):
    for kerf in KERFS:
        report = analyze_piece_fabrication(poly, kerf_mm=kerf, min_neck_mm=3.0)
        if not (report["kerf_pass"] and report["neck_pass"]):
            return False
    return True


def safe_pair(data, polys, strokes, i, j, eid, coords, limit=TARGET_TIP, *, min_gain=None, neighbor_floor=0.0):
    """Check a proposed canonical edge edit against both incident pieces."""
    edge = data["edges"][eid]
    old = edge["coords"]
    if {edge["left_face"], edge["right_face"]} != {i, j} or min(i, j) < 0:
        return None
    if coords[0] != old[0] or coords[-1] != old[-1]:
        return None
    lengths = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    if len(lengths) == 0 or lengths.min() < MIN_SEG - 1e-9:
        return None
    p, q = polys[i], polys[j]
    union = p.union(q)
    if union.geom_type != "Polygon" or not union.is_valid:
        return None
    line = LineString(coords)
    if not line.is_simple or line.difference(union.buffer(0.0005)).length > 0.001:
        return None
    old_margin = sparse_pair_margin(data["edges"], i, j)
    edge["coords"] = coords
    try:
        a = face_from_edges(data["faces"][i], data["edges"])
        b = face_from_edges(data["faces"][j], data["edges"])
        if any(not x.is_valid or x.interiors or x.area <= 0 for x in (a, b)):
            return None
        if a.intersection(b).area > 1e-5 or a.union(b).symmetric_difference(union).area > 1e-5:
            return None
        if a.area < 0.8*p.area or b.area < 0.8*q.area:
            return None
        if min_gain is not None and (a.area-p.area < min_gain or b.area < neighbor_floor):
            return None
        ta, tb = tip(a), tip(b)
        if max(ta, tb) > limit:
            return None
        if sparse_pair_margin(data["edges"], i, j) < min(old_margin, 3.15) - 1e-6:
            return None
        if not fabrication_ok(a) or not fabrication_ok(b):
            return None
        for fid, poly in ((i, a), (j, b)):
            if fid in strokes and not verify_engraving_clearance(strokes[fid], poly)["passed"]:
                return None
        return a, b, ta, tb
    except (ValueError, ArithmeticError, GEOSException):
        return None
    finally:
        edge["coords"] = old


def accept(data, polys, option):
    """Commit a local edit only if the global directional lock still passes."""
    i, j, eid, coords, result = option
    row = data["edges"][eid]
    old = row["coords"]
    row["coords"] = coords
    try:
        lock = sparse_lock_check(data["edges"], len(polys))
    except BaseException:
        row["coords"] = old
        raise
    if lock["lock_margin_mm"] < MIN_LOCK or lock["unlocked_directions_at_3mm"]:
        row["coords"] = old
        return None
    a, b, ta, tb = result
    record = {
        "piece": i + 1, "neighbor": j + 1, "edge_id": eid,
        "area_before": [polys[i].area, polys[j].area],
        "area_after": [a.area, b.area], "tip_after_mm": [ta, tb],
        "lock_margin_mm": lock["lock_margin_mm"],
        "changed_area_mm2": a.symmetric_difference(polys[i]).area,
    }
    polys[i], polys[j] = a, b
    return record


def tip_options(data, polys, strokes, i, target=TARGET_TIP):
    p = polys[i]
    report = measure(p)
    point = Point(report["worst_tip"])
    options = []
    for eid, _ in data["faces"][i]["edge_refs"]:
        edge = data["edges"][eid]
        j = edge["right_face"] if edge["left_face"] == i else edge["left_face"]
        if j < 0 or len(edge["coords"]) < 3:
            continue
        xy = np.array(edge["coords"])
        line = LineString(xy)
        if line.distance(point) > 10:
            continue
        t = line.project(point)
        cumul = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        for u in range(len(xy)-2):
            for v in range(u+2, len(xy)):
                if not cumul[u]-0.2 <= t <= cumul[v]+0.2 or cumul[v]-cumul[u] > 32:
                    continue
                f = (cumul[u:v+1]-cumul[u])/(cumul[v]-cumul[u])
                chord = xy[u]+(xy[v]-xy[u])*f[:,None]
                for blend in (.5,.8,1.0):
                    trial = xy.copy()
                    trial[u:v+1] = (1-blend)*xy[u:v+1]+blend*chord
                    coords = np.round(trial, 4).tolist()
                    result = safe_pair(data, polys, strokes, i, j, eid, coords, target)
                    if result:
                        a, _, _, _ = result
                        options.append((a.symmetric_difference(p).area, (i,j,eid,coords,result)))
    return sorted(options, key=lambda x:x[0])


def area_options(data, polys, strokes, i, floor):
    """Grow a small piece by moving an interior seam with pinned endpoints."""
    p = polys[i]
    needed = floor - p.area
    options = []
    for eid, _ in data["faces"][i]["edge_refs"]:
        e = data["edges"][eid]
        j = e["right_face"] if e["left_face"] == i else e["left_face"]
        if j < 0 or polys[j].area <= floor + 12:
            continue
        xy = np.array(e["coords"], dtype=float)
        if len(xy) < 4:
            continue
        cumul = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if cumul[-1] < 9:
            continue
        chord = xy[-1]-xy[0]
        length = np.linalg.norm(chord)
        if length < 4:
            continue
        # Both directions are screened; preserve the canonical edge endpoints.
        normal = np.array([-chord[1], chord[0]]) / length
        f = cumul / cumul[-1]
        for power in (1, 2):
            taper = np.sin(np.pi * f)**power
            for amount in (1,2,3,4,5,6,8):
                for sign in (-1,1):
                    trial = xy + sign*amount*taper[:,None]*normal
                    trial[0], trial[-1] = xy[0], xy[-1]
                    coords = np.round(trial,4).tolist()
                    result = safe_pair(data,polys,strokes,i,j,eid,coords,5.99,
                                       min_gain=min(8.0, needed), neighbor_floor=floor)
                    if result is None:
                        continue
                    a,b,_,_ = result
                    gain = a.area-p.area
                    if gain < min(8.0, needed) or b.area < floor:
                        continue
                    # Prefer meeting the floor with the least changed area.
                    score = 4*max(0,floor-a.area)+a.symmetric_difference(p).area
                    options.append((score,(i,j,eid,coords,result)))
    return sorted(options,key=lambda x:x[0])


def propose(data, outline, strokes, max_area_edits=16):
    data = copy.deepcopy(data)
    baseline = rebuild(data, outline)
    polys = [f.polygon for f in baseline.faces]
    original = list(polys)
    if unary_union(original).symmetric_difference(outline).area > 1e-5:
        raise ValueError("Source faces do not cover the original outline")
    baseline_lock = sparse_lock_check(baseline.edges, baseline.num_pieces)
    edits = []
    changed = set()
    for i in sorted(range(len(polys)), key=lambda k:-tip(polys[k])):
        before = tip(polys[i])
        if before <= TIP_LIMIT:
            continue
        for _, option in tip_options(data, polys, strokes, i):
            rec = accept(data, polys, option)
            if rec:
                rec.update(mode="tip", tip_before_mm=before)
                edits.append(rec)
                changed.update((option[0],option[1]))
                print("Tip edit", rec, flush=True)
                break
    for _ in range(max_area_edits):
        areas = [p.area for p in polys]
        floor = max(areas)/AREA_RATIO_TARGET
        if max(areas)/min(areas) <= AREA_RATIO_TARGET:
            break
        committed = False
        for i in sorted(range(len(polys)), key=lambda k: areas[k]):
            if areas[i] >= floor:
                break
            for _, option in area_options(data,polys,strokes,i,floor):
                rec = accept(data,polys,option)
                if rec:
                    rec.update(mode="area", target_floor_mm2=floor)
                    edits.append(rec)
                    changed.update((option[0],option[1]))
                    print("Area edit",rec,flush=True)
                    committed = True
                    break
            if committed:
                break
        if not committed:
            break
    candidate = rebuild(data, outline, stale_faces=changed)
    def summary(pieces):
        areas = [p.area for p in pieces]
        values = [tip(p) for p in pieces]
        return {
            "piece_count": len(pieces), "area_ratio": max(areas)/min(areas),
            "worst_tip_mm": max(values),
            "tips_over_6mm": [{"piece": i+1, "tip_mm": t} for i,t in enumerate(values) if t > TIP_LIMIT],
        }
    return candidate, {
        "schema_version": 1,
        "status": "preflight_only_not_production_approved",
        "original_lock_360": baseline_lock,
        "before": summary(original), "after": summary(polys),
        "edits": edits, "changed_faces": sorted(i+1 for i in changed),
        "previous_fidelity_removed_for_changed_faces": True,
    }



def verify_candidate_svg(candidate, strokes):
    """Round-trip temporary manufacturing layers without publishing cut files."""
    with tempfile.TemporaryDirectory(prefix="dendrite-reimport-") as directory:
        folder = Path(directory)
        write_outline_svg(candidate.outline, folder / "outline.svg")
        write_cut_svg(candidate, folder / "cut.svg")
        write_pieces_svg(candidate, folder / "pieces.svg")
        write_engrave_svg(candidate, strokes, folder / "engrave.svg")
        write_production_svg(candidate, strokes, folder / "production.svg")
        return verify_exported_svgs(
            folder, expected_n=candidate.num_pieces, expected_trilobites=len(strokes),
            min_segment_mm=0.05, min_engrave_clearance_mm=1.5,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-area-edits", type=int, default=16)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or output == source or output.is_relative_to(source):
        raise FileExistsError("Use a new candidate directory outside the source bundle")
    if args.max_area_edits < 0:
        parser.error("--max-area-edits must be nonnegative")
    files = ("partition.json","outline.svg","engrave.svg","production-audit.json")
    hashes = {name: sha256(source/name) for name in files}
    data = json.loads((source/"partition.json").read_text(encoding="utf-8"))
    outline = from_svg(source/"outline.svg")
    strokes = read_engraving(source/"engrave.svg")
    expected = {i for i,f in enumerate(data["faces"]) if f["metadata"].get("kind") == "trilobite"}
    if not expected or set(strokes) != expected:
        raise ValueError("Engraving inventory differs from trilobite faces or no trilobites are present")
    candidate, report = propose(data,outline,strokes,args.max_area_edits)
    report["source_sha256"] = hashes
    report["validation"] = validate_partition(candidate,expected_n=len(data["faces"]),
        config=ValidationConfig(min_segment_mm=.05,kerf_mm=.15,min_neck_mm=3.0))
    report["lock_360"] = sparse_lock_check(candidate.edges,candidate.num_pieces)
    engraving = [verify_engraving_clearance(paths,candidate.faces[i].polygon) for i,paths in strokes.items()]
    report["engraving_clearance"] = {"all_passed":all(r["passed"] for r in engraving),
        "global_min_clearance_mm":min((r["min_clearance_mm"] or 0) for r in engraving)}
    report["preflight_passed"] = (
        report["validation"]["all_hard_gates_passed"]
        and report["validation"]["summary"]["coverage_sym_diff_mm2"] == 0.0
        and report["validation"]["summary"]["max_pairwise_overlap_mm2"] == 0.0
        and report["validation"]["summary"]["min_segment_mm"] >= 0.05
        and not report["after"]["tips_over_6mm"]
        and report["after"]["area_ratio"] <= AREA_RATIO_LIMIT
        and report["lock_360"]["lock_margin_mm"] >= MIN_LOCK
        and report["engraving_clearance"]["all_passed"]
        and all(fabrication_ok(f.polygon) for f in candidate.faces)
    )
    report["independent_svg_reimport"] = verify_candidate_svg(candidate, strokes)
    report["preflight_passed"] = (
        report["preflight_passed"] and report["independent_svg_reimport"]["all_svg_gates_passed"]
    )
    report["pending_checks"] = ["source motif fidelity", "full finite translation motion",
        "full sampled rigid motion", "physical fabrication"]
    if not report["independent_svg_reimport"]["all_svg_gates_passed"]:
        report["pending_checks"].append("independent production SVG re-import")
    report["all_production_gates_passed"] = False
    if {name: sha256(source/name) for name in files} != hashes:
        raise RuntimeError("Source bundle changed during candidate generation")
    output.mkdir(parents=True,exist_ok=False)
    (output/"partition.json").write_text(json.dumps(candidate.to_dict(),indent=2),encoding="utf-8")
    report["candidate_partition_sha256"] = sha256(output/"partition.json")
    write_dendrite_assembly_svg(candidate, strokes, output/"REVIEW-ONLY-assembly.svg")
    (output/"candidate-audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("before","after","preflight_passed","changed_faces","pending_checks")},indent=2),flush=True)
    print("Candidate only:",output,flush=True)
    return 0 if report["preflight_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
