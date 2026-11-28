"""Regression tests for the hash-bound incremental motion audit."""
from __future__ import annotations

import pytest
from shapely.geometry import box

from heller_jigsaw.geometry.partition import partition_from_polygons
from heller_jigsaw.production.audit import motion_grid
from heller_jigsaw.trilobite_dendrite.audit_and_lock import (
    rigid_affected_faces, sparse_rigid_motion_audit,
)
from scripts.audit_dendrite_candidate import (
    check_baseline_rigid, check_translation, changed_geometry_metrics,
)


def make_partition(boundaries):
    polys = [box(a, 0, b, 20) for a, b in zip(boundaries, boundaries[1:])]
    return partition_from_polygons(polys, box(boundaries[0], 0, boundaries[-1], 20),
        face_metadata=[{"asset_id": f"piece-{i}"} for i in range(len(polys))])


def test_affected_neighborhoods_include_unchanged_neighbors_and_exclude_remote_pieces():
    old = make_partition([0,20,40,60,80,100,120])
    new = make_partition([0,22,40,60,80,100,120])
    result = rigid_affected_faces(old,new)
    assert result["changed"] == [0,1]
    assert result["affected"] == [0,1,2]
    assert result["unchanged_environment"] == [3,4,5]
    assert rigid_affected_faces(old,old)["affected"] == []
    drift = changed_geometry_metrics(old,new)
    assert [r["piece"] for r in drift] == [1,2]
    assert all(0 < r["previous_piece_geometry_iou"] < 1 for r in drift)


def test_rigid_subset_matches_full_piece_reports():
    part = make_partition([0,20,40,60])
    full = sparse_rigid_motion_audit(part)
    subset = sparse_rigid_motion_audit(part,face_ids=[2,0])
    assert full["scope"] == "all"
    assert subset["scope"] == "subset"
    assert subset["evaluated_piece_count"] == 2
    assert subset["evaluated_piece_ids"] == [1,3]
    assert subset["per_piece"] == [full["per_piece"][0],full["per_piece"][2]]
    for invalid in ([0,0],[-1],[3],[False]):
        with pytest.raises(ValueError,match="face_ids"):
            sparse_rigid_motion_audit(part,face_ids=invalid)


def test_inherited_baseline_must_be_full_matching_and_zero_failures():
    baseline = {
        "kerf_mm":.25, "rotation_center":"individual piece centroid",
        "path_fractions":[.25,.5,.75,1.], "collision_area_threshold_mm2":.01,
        "piece_count":750, "paths_per_piece":len(motion_grid()),
        "pieces_with_rotation_4deg_or_more":0, "pieces_with_translation_3mm":0,
    }
    check_baseline_rigid(baseline,750)
    for change in ({"scope":"subset"},{"evaluated_piece_count":749},{"piece_count":749},
                   {"kerf_mm":.15},{"pieces_with_rotation_4deg_or_more":1}):
        with pytest.raises(ValueError):
            check_baseline_rigid({**baseline,**change},750)


def test_translation_sidecar_rejects_mismatched_or_contradictory_evidence():
    data = {"kerf_mm":.25,"directions":360,"displacements_mm":[.5,1.,2.,3.],
            "intersection_area_threshold_mm2":.01,"tested_pairs":3323,
            "unblocked_directions_by_distance":{"0.5":0,"1.0":0,"2.0":0,"3.0":0},
            "all_proper_groups_blocked_within_3mm":True}
    assert check_translation(data)
    failed = {**data,"unblocked_directions_by_distance":{**data["unblocked_directions_by_distance"],"3.0":1}}
    with pytest.raises(ValueError,match="Contradictory"):
        check_translation(failed)
    assert not check_translation({**failed,"all_proper_groups_blocked_within_3mm":False})
    with pytest.raises(ValueError,match="sampling configuration"):
        check_translation({**data,"directions":180})
