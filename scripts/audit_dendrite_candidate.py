#!/usr/bin/env python3
"""Hash-bound motion and shape-drift review for a repaired dendrite snapshot.

Affected-only mode re-evaluates every changed collision environment and inherits
unchanged results from the hash-verified original audit. Full mode independently
samples all pieces. Neither mode certifies motif fidelity or physical safety.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heller_jigsaw.geometry.outline import from_svg
from heller_jigsaw.production.audit import motion_grid
from heller_jigsaw.trilobite_dendrite.audit_and_lock import (
    rigid_affected_faces, sparse_rigid_motion_audit, sparse_translation_audit,
)
from scripts.repair_dendrite_snapshot import rebuild, sha256

SOURCE_FILES = {"partition.json", "outline.svg", "engrave.svg", "production-audit.json"}
KERF = 0.25
DISTANCES = [0.5, 1.0, 2.0, 3.0]
FRACTIONS = [0.25, 0.5, 0.75, 1.0]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_source(source: Path, hashes: dict) -> None:
    if set(hashes) != SOURCE_FILES:
        raise ValueError("Unexpected source hash inventory")
    for name in sorted(SOURCE_FILES):
        if sha256(source / name) != hashes[name]:
            raise ValueError(f"Original source has changed: {name}")


def check_translation(result: dict) -> bool:
    if (
        result.get("kerf_mm") != KERF or result.get("directions") != 360
        or result.get("displacements_mm") != DISTANCES
        or result.get("intersection_area_threshold_mm2") != 0.01
        or type(result.get("tested_pairs")) is not int or result["tested_pairs"] < 0
    ):
        raise ValueError("Translation report does not match the required sampling configuration")
    counts = result["unblocked_directions_by_distance"]
    if set(counts) != {str(x) for x in DISTANCES} or any(
        type(n) is not int or not 0 <= n <= 360 for n in counts.values()
    ):
        raise ValueError("Invalid translation direction counts")
    passed = counts["3.0"] == 0
    if result.get("all_proper_groups_blocked_within_3mm") is not passed:
        raise ValueError("Contradictory translation report")
    return passed


def check_baseline_rigid(result: dict, n: int) -> None:
    """Only inherit a recorded full-board result if every tested piece passed."""
    expected = {
        "kerf_mm": KERF, "rotation_center": "individual piece centroid",
        "path_fractions": FRACTIONS, "collision_area_threshold_mm2": 0.01,
        "piece_count": n, "paths_per_piece": len(motion_grid()),
        "pieces_with_rotation_4deg_or_more": 0,
        "pieces_with_translation_3mm": 0,
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("Original rigid-motion baseline is not a matching full-board pass")
    if result.get("scope", "all") != "all" or result.get("evaluated_piece_count", n) != n:
        raise ValueError("Cannot inherit results from a partial original audit")


def changed_geometry_metrics(original, candidate):
    rows = []
    for a, b in zip(original.faces, candidate.faces):
        if a.polygon.equals_exact(b.polygon, tolerance=0.0):
            continue
        inter = a.polygon.intersection(b.polygon).area
        union = a.polygon.union(b.polygon).area
        rows.append({
            "piece": a.face_id + 1,
            "asset_id": a.metadata.get("asset_id"),
            "before_area_mm2": round(a.polygon.area, 5),
            "after_area_mm2": round(b.polygon.area, 5),
            "previous_piece_geometry_iou": round(inter / union, 6),
            "symmetric_difference_mm2": round(a.polygon.symmetric_difference(b.polygon).area, 5),
            "hausdorff_distance_mm": round(a.polygon.hausdorff_distance(b.polygon), 5),
        })
    return rows


def write_new_json(path: Path, payload: dict):
    # Exclusive creation: never overwrite existing review evidence.
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--mode", choices=("affected", "full"), default="affected")
    args = parser.parse_args()
    source, candidate = args.source.resolve(), args.candidate.resolve()
    if source == candidate or candidate.is_relative_to(source):
        raise ValueError("Candidate must be separate from the original bundle")
    output = candidate / f"motion-review-{args.mode}.json"
    if output.exists():
        raise FileExistsError(output)
    review = read_json(candidate / "candidate-audit.json")
    if review.get("preflight_passed") is not True:
        raise ValueError("Candidate has not passed geometric preflight")
    source_hashes = review["source_sha256"]
    verify_source(source, source_hashes)
    digest = sha256(candidate / "partition.json")
    if digest != review["candidate_partition_sha256"]:
        raise ValueError("Candidate partition differs from verified preflight")
    outline = from_svg(source / "outline.svg")
    old = rebuild(read_json(source / "partition.json"), outline)
    new = rebuild(read_json(candidate / "partition.json"), outline)
    selected = rigid_affected_faces(old, new, kerf=KERF)
    drift = changed_geometry_metrics(old, new)
    if {r["piece"] for r in drift} != set(review["changed_faces"]):
        raise ValueError("Candidate changed-face ledger disagrees with geometry")
    n = new.num_pieces
    baseline = read_json(source / "production-audit.json")["rigid_motion_screen"]
    if args.mode == "affected":
        check_baseline_rigid(baseline, n)
        ids = selected["affected"]
    else:
        ids = list(range(n))
    print(f"Candidate {digest[:12]}: {len(drift)} changed cut pieces, "
          f"{len(selected['affected'])} affected rigid-motion environments; "
          f"testing {len(ids)}/{n} moving pieces", flush=True)

    translation_path = candidate / "motion-translation.json"
    if translation_path.exists():
        sidecar = read_json(translation_path)
        if sidecar["candidate_partition_sha256"] != digest:
            raise ValueError("Translation sidecar belongs to a different candidate")
        translation = sidecar["result"]
        translation_passed = check_translation(translation)
        print("Reusing hash-matched full translation audit", flush=True)
    else:
        translation = sparse_translation_audit(new, kerf=KERF)
        translation_passed = check_translation(translation)
        verify_source(source, source_hashes)
        if sha256(candidate / "partition.json") != digest:
            raise RuntimeError("Candidate changed during translation audit")
        write_new_json(translation_path, {"candidate_partition_sha256": digest, "result": translation})
    rigid = sparse_rigid_motion_audit(new, kerf=KERF, face_ids=ids)
    if rigid["evaluated_piece_ids"] != [i + 1 for i in ids]:
        raise RuntimeError("Rigid-motion evaluated inventory mismatch")
    rigid_passed = (
        rigid["pieces_with_rotation_4deg_or_more"] == 0
        and rigid["pieces_with_translation_3mm"] == 0
    )
    verify_source(source, source_hashes)
    if sha256(candidate / "partition.json") != digest:
        raise RuntimeError("Candidate changed during motion audit")
    report = {
        "schema_version": 1,
        "status": "motion_review_only_not_production_approved",
        "candidate_partition_sha256": digest,
        "source_sha256": source_hashes,
        "mode": args.mode,
        "total_pieces": n,
        "changed_cut_geometry": drift,
        "changed_kerf_geometry_piece_ids": [i+1 for i in selected["changed"]],
        "affected_rigid_piece_ids": [i+1 for i in selected["affected"]],
        "rigid_reevaluated_piece_count": len(ids),
        "rigid_inherited_unchanged_environment_count": n-len(ids),
        "baseline_rigid_report": baseline if args.mode == "affected" else None,
        "translation": translation,
        "translation_passed": translation_passed,
        "rigid": rigid,
        "rigid_screen_passed": rigid_passed,
        "motion_screen_passed": translation_passed and rigid_passed,
        "all_production_gates_passed": False,
        "pending_checks": ["original source motif fidelity", "final production SVG re-import",
                           "physical fabrication", "rights review"],
        "note": "Shape-drift IoU compares cut geometry with the prior cut geometry, not with the original motif. Affected-only rigid results inherit the unchanged collision environments from the recorded original audit; they are not an independent full-board rerun.",
    }
    write_new_json(output, report)
    print(json.dumps({key: report[key] for key in (
        "mode", "total_pieces", "rigid_reevaluated_piece_count",
        "rigid_inherited_unchanged_environment_count", "translation_passed",
        "rigid_screen_passed", "motion_screen_passed", "pending_checks",
    )}, indent=2), flush=True)
    print("Saved", output, flush=True)
    return 0 if report["motion_screen_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
