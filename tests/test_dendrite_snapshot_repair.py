"""Regression tests for immutable snapshots and strict fabrication gates."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
from shapely.geometry import Polygon, box

from heller_jigsaw.geometry.partition import partition_from_polygons
from heller_jigsaw.geometry.validate import ValidationConfig, validate_partition
from heller_jigsaw.trilobite_dendrite.audit_and_lock import sparse_translation_audit, run_full_750_audit
from scripts import repair_dendrite_snapshot as repair
from scripts import build_dendrite_trilobite_750 as builder


def fixture_partition():
    # A two-cell seam with a gentle bulge and enough room for both pieces.
    a = Polygon([(0,0),(20,0),(20,8),(23,12),(23,18),(20,22),(20,30),(0,30)])
    b = box(0,0,45,30).difference(a)
    return partition_from_polygons([a,b], box(0,0,45,30),
        face_metadata=[{"asset_id":"a","aligned_iou":.8,"direct_iou":.7},{"asset_id":"b","aligned_iou":.9}])


def test_rebuild_keeps_shared_geometry_and_discards_stale_fidelity():
    part = fixture_partition()
    data = part.to_dict()
    rebuilt = repair.rebuild(data, part.outline)
    assert rebuilt.num_pieces == 2
    assert rebuilt.faces[0].polygon.equals(part.faces[0].polygon)
    assert rebuilt.faces[0].metadata["aligned_iou"] == .8
    changed = repair.rebuild(data,part.outline,stale_faces=[0])
    assert "aligned_iou" not in changed.faces[0].metadata
    assert "direct_iou" not in changed.faces[0].metadata
    assert changed.faces[1].metadata["aligned_iou"] == .9
    assert data["faces"][0]["metadata"]["aligned_iou"] == .8
    broken = copy.deepcopy(data)
    broken["faces"][0]["exterior"] = list(box(0,0,1,1).exterior.coords)
    with pytest.raises(ValueError,match="Face/edge disagreement"):
        repair.rebuild(broken,part.outline)


def test_pair_edit_checks_pinned_vertices_and_preserves_input():
    part = fixture_partition()
    data = part.to_dict()
    e = next(e for e in part.edges if e.is_interior)
    orig = data["edges"][e.edge_id]["coords"]
    polys = [f.polygon for f in part.faces]
    bad = copy.deepcopy(orig)
    bad[0][0] += 1
    assert repair.safe_pair(data,polys,{},e.left_face,e.right_face,e.edge_id,bad) is None
    assert data["edges"][e.edge_id]["coords"] == orig


def test_area_ratio_failure_is_reported_separately_from_short_segments():
    outline=box(0,0,60,30)
    part=partition_from_polygons([box(0,0,10,30),box(10,0,60,30)],outline)
    report=validate_partition(part,expected_n=2,config=ValidationConfig(min_segment_mm=.05))
    assert report["summary"]["area_ratio_max_min"] == 5
    assert report["summary"]["area_ratio_limit"] == 4
    assert not report["gates"]["piece_area_ratio"]
    assert report["gates"]["minimum_segment_length"]
    assert report["diagnostics"]["faces_below_ratio_target"] == [0]
    assert report["diagnostics"]["smallest_face_id"] == 0


@pytest.mark.parametrize("kwargs",[
    {"ndir":3},{"ndir":0},{"distances":()},{"distances":(3,1)},
    {"distances":(1,float("nan"))},{"kerf":-1},
])
def test_translation_audit_rejects_invalid_sampling(kwargs):
    with pytest.raises(ValueError):
        sparse_translation_audit(fixture_partition(),**kwargs)


def test_full_audit_rejects_mismatched_motif_inventory():
    with pytest.raises(ValueError,match="matching nonzero counts"):
        run_full_750_audit(fixture_partition(),[],[],[],{})


def test_build_refuses_existing_run(tmp_path):
    (tmp_path/"partition.json").write_text("keep")
    with pytest.raises(FileExistsError,match="Refusing to overwrite"):
        builder.build_puzzle(tmp_path)
    assert (tmp_path/"partition.json").read_text()=="keep"


def test_failed_production_cli_returns_nonzero(monkeypatch,tmp_path):
    monkeypatch.setattr(builder,"build_puzzle",lambda **kwargs:{"all_production_gates_passed":False})
    monkeypatch.setattr(sys,"argv",["builder","--output",str(tmp_path/"new")])
    assert builder.main()==2
    monkeypatch.setattr(builder,"build_puzzle",lambda **kwargs:{"all_production_gates_passed":True})
    assert builder.main()==0


def test_audit_inputs_preserve_exact_original_targets_and_refuse_overwrite(tmp_path):
    import json
    from heller_jigsaw.trilobite_dendrite.catalog import PuzzleMotif
    from heller_jigsaw.trilobite_dendrite.export_and_render import write_audit_inputs

    local = box(-5,-5,5,5)
    placed = box(10,15,20,25)
    motif = PuzzleMotif(0,"trilobite","fossil-a","animal","trilobite",local,100,
                       engrave_paths_local=[[(-2.123456,0),(2,0)]])
    pose = {"cx":15.0,"cy":20.0,"angle_rad":0.0,"scale":1.0}
    path = tmp_path/"audit-inputs.json"
    write_audit_inputs(path,[motif],[placed],[pose])
    before = path.read_bytes()
    record = json.loads(before)["entries"][0]
    assert Polygon(record["local_polygon"]).equals(local)
    assert Polygon(record["placed_polygon"]).equals(placed)
    assert record["pose"] == pose
    assert record["local_engraving"][0][0][0] == -2.123456
    with pytest.raises(FileExistsError):
        write_audit_inputs(path,[motif],[placed],[pose])
    assert path.read_bytes() == before
    with pytest.raises(ValueError,match="matching nonempty"):
        write_audit_inputs(tmp_path/"bad.json",[motif],[],[pose])


def test_pair_edit_validates_both_incident_faces():
    part = fixture_partition()
    data = part.to_dict()
    e = next(e for e in part.edges if e.is_interior)
    row = data["edges"][e.edge_id]
    old = copy.deepcopy(row["coords"])
    coords = copy.deepcopy(old)
    # A gentle reduction of the existing bulge; preserve pinned endpoints.
    for p in coords[1:-1]:
        p[0] = 20 + .9*(p[0]-20)
    polys = [f.polygon for f in part.faces]
    result = repair.safe_pair(data,polys,{},e.left_face,e.right_face,e.edge_id,coords,limit=6)
    assert result is not None
    a,b,_,_ = result
    assert a.union(b).symmetric_difference(polys[0].union(polys[1])).area < 1e-6
    assert row["coords"] == old


def test_candidate_independent_svg_roundtrip():
    part = fixture_partition()
    strokes = {0: [[(4, y), (12, y)] for y in (4, 7, 10, 13, 16, 19)]}
    result = repair.verify_candidate_svg(part, strokes)
    assert result["all_svg_gates_passed"], result["gates"]
    assert result["reimported_face_count"] == 2
    assert result["duplicate_cut_pairs"] == 0
    assert result["engrave_path_count"] == 6
    assert result["engrave_reimport_violations"] == 0
