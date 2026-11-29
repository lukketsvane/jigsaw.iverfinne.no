"""Regression checks for the private neural shape maker."""
import hashlib
import numpy as np
import pytest
import torch

from scripts.neural_glyph_puzzle import (
    ShapeNet, objective, normalize, rasterize, split_groups, shape_core, parse_path,
    SIZE, LATENT, audit_export,
)
from scripts.neural_glyph_studio import validate_request
from heller_jigsaw.geometry.partition import partition_from_polygons
from heller_jigsaw.geometry.export import write_outline_svg, write_cut_svg, write_pieces_svg
from shapely.geometry import box


def test_source_path_winding_preserves_open_internal_detail(tmp_path):
    p=tmp_path/"glyph.svg"
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg"><path d="M 0 0 L 40 0 L 40 40 L 0 40 Z M 10 10 L 30 10 L 30 30 L 10 30 Z"/></svg>')
    even=rasterize(p,"evenodd")
    nonzero=rasterize(p,"nonzero")
    assert even[128,128]==0 and nonzero[128,128]==1
    assert even.sum()<nonzero.sum()
    core,retention=shape_core(even)
    assert core[128,128]==1 and retention==1
    with pytest.raises(ValueError):
        parse_path("M 0 0 C 1 2 3 4 5 6 Z")


def test_split_keeps_documents_and_mirror_masks_together():
    a=np.zeros((48,48),np.uint8);a[4:12,2:5]=1
    b=np.zeros_like(a);b[15:20,12:40]=1
    c=np.zeros_like(a);c[25:40,25:39]=1
    d=np.zeros_like(a);d[10:18,15:19]=1
    rows=[{"source_id":s,"figure_id":str(i)} for i,s in enumerate(["one","two","one","three","four"])]
    train,val,groups=split_groups(rows,np.stack([a,a[:,::-1],b,c,d]),42)
    assert groups==3
    assert set(train).isdisjoint(val)
    assert {0,1,2}<=set(train) or {0,1,2}<=set(val)


def test_encoder_decoder_shapes_and_gradient():
    model=ShapeNet()
    x=torch.zeros(2,SIZE,SIZE)
    x[:,8:26,12:19]=1
    z=model.encode(x)
    assert z.shape==(2,LATENT)
    y=model.decode(z)
    assert y.shape==x.shape
    loss=objective(y,x);loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in model.parameters())


def test_local_request_limits():
    valid={"a","b"}
    req={"mode":"archive","count":16,"seed":42,"references":["a","b"]}
    assert validate_request(req,valid)==("archive",16,42,["a","b"])
    for change in ({"count":999},{"seed":True},{"references":["a","a"]},{"references":["../secrets"]},{"mode":"unknown"}):
        with pytest.raises(ValueError):
            validate_request({**req,**change},valid)


def test_independent_common_line_reimport(tmp_path):
    outline=box(0,0,60,30)
    part=partition_from_polygons([box(0,0,30,30),box(30,0,60,30)],outline)
    write_outline_svg(outline,tmp_path/"outline.svg")
    write_cut_svg(part,tmp_path/"REVIEW-ONLY-common-line-cut.svg")
    write_pieces_svg(part,tmp_path/"closed-pieces.svg")
    r=audit_export(tmp_path,2)
    assert r["reimported_faces"]==2 and not r["duplicate_cut_pairs"]
    assert r["gates"]["svg_closed_piece_correspondence"]
