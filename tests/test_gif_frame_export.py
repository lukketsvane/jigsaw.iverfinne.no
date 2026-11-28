"""Verify transparent frame rendering and the optional restored corpus inventory."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from scripts import export_helleristninger_gif_frames as exporter


def test_parser_preserves_contours_and_rejects_unclosed_paths():
    contours = exporter.polygon_contours("M 0,0 L 10,0 L 10,10 Z M 2 2 L 3 2 L 3 3 Z")
    assert len(contours) == 2
    assert np.array_equal(contours[0], [[0, 0], [10, 0], [10, 10]])
    for d in ("M 0 0 L 1 1", "M 0 0 Z", "M 0 0 C 1 1 2 2 3 3 Z", ""):
        with pytest.raises(ValueError):
            exporter.polygon_contours(d)


@pytest.mark.parametrize("rule,inner,expect_hole", [
    ("evenodd", "M 3 3 L 7 3 L 7 7 L 3 7 Z", True),
    ("nonzero", "M 3 3 L 3 7 L 7 7 L 7 3 Z", True),
    ("nonzero", "M 3 3 L 7 3 L 7 7 L 3 7 Z", False),
])
def test_render_preserves_winding_rule_and_transparent_canvas(tmp_path, rule, inner, expect_hole):
    (tmp_path / "svg").mkdir()
    d = "M 0 0 L 10 0 L 10 10 L 0 10 Z " + inner
    record = {
        "figure_id": "test", "filename": "test.png",
        "d": d, "fill_rule": rule, "live_size": [80, 80],
    }
    bbox = exporter.render(record, tmp_path, 128, 12, 4, (17, 17, 17))
    assert bbox[0] >= 10 and bbox[1] >= 10
    with Image.open(tmp_path / "test.png") as img:
        assert img.mode == "RGBA" and img.size == (128, 128)
        assert img.getpixel((0, 0))[3] == 0
        assert img.getpixel((25, 25)) == (17, 17, 17, 255)
        assert img.getpixel((64, 64))[3] == (0 if expect_hole else 255)
    root = ET.parse(tmp_path / "svg/test.svg").getroot()
    path = root.find("{http://www.w3.org/2000/svg}path")
    assert path is not None
    assert path.attrib["d"] == d and path.attrib["fill-rule"] == rule


def test_render_rejects_invalid_geometry(tmp_path):
    record = {
        "figure_id": "bad", "filename": "bad.png",
        "d": "M 0 0 L 1 0 L 2 0 Z", "fill_rule": "evenodd", "live_size": None,
    }
    with pytest.raises(ValueError, match="Invalid bounds"):
        exporter.render(record, tmp_path, 128, 12, 4, (17, 17, 17))
    assert not (tmp_path / "bad.png").exists()


def test_complete_restored_corpus_inventory():
    catalog = exporter.HELLER / "jigsaw_corpus" / "processed" / "catalog.json"
    if not catalog.is_file():
        pytest.skip("Private processed corpus has not been restored")
    entries, placements = exporter.build_inventory(None)
    assert len(entries) == len({x["figure_id"] for x in entries}) == 4005
    assert len(placements) == 5489
    assert {x["filename"] for x in entries} == {x["filename"] for x in placements}
    assert all(x["licence"] for x in entries)
