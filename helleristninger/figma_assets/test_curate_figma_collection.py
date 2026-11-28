"""Unit tests for Figma 42:17 Wave A/B curation, pruning, hole preservation, and 80px normalization."""

from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon

from .curate_figma_collection import (
    _evaluate_candidate,
    _geom_to_svg_d_and_stats,
    _normalize_to_80px,
    _parse_d_to_geometry,
    _rasterize_geom_mask,
    compute_phash64_pair,
)


def _dummy_rec(media_type: str = "bw_tracing", motif_class: str = "sun_wheel", family: str = "symbol") -> dict:
    return {
        "figure_id": "hr_test_000",
        "source_image": {"media_type": media_type, "source_id": "test:1", "source_archive": "shfa"},
        "motif": {"family": family, "motif_class": motif_class},
        "confidence": 0.9,
        "layers": {"cracks_count": 0, "uncertain_count": 0},
    }


def test_alternating_checkered_scale_bar_rejected() -> None:
    """Checkered scale bars with aligned rectangular holes (hr_001e9016dc21_000 pattern) must be rejected."""
    d = (
        "M 80,275 L 1334,275 L 1334,332 L 80,332 Z "
        "M 1084,281 L 1209,281 L 1209,326 L 1084,326 Z "
        "M 832,281 L 958,281 L 958,326 L 832,326 Z "
        "M 580,281 L 706,281 L 706,326 L 580,326 Z "
        "M 329,281 L 454,281 L 454,326 L 329,326 Z"
    )
    geom = _parse_d_to_geometry(d)
    assert geom is not None
    geom_80, w80, h80, n_holes = _normalize_to_80px(geom)
    d_80, n_verts, n_polys, n_h = _geom_to_svg_d_and_stats(geom_80)
    assert d_80 and n_h == 4
    mask_256 = _rasterize_geom_mask(geom_80, 256, 0.10)
    ok, reason, _ = _evaluate_candidate(
        _dummy_rec(motif_class="unclassified_motif", family="scene_or_unclassified"),
        geom_80,
        w80,
        h80,
        n_holes,
        n_verts,
        n_polys,
        mask_256,
        category="unclassified",
    )
    assert ok is False
    assert "scale_bar" in reason


def test_spoked_sun_wheel_preserves_holes_while_solid_blob_rejected() -> None:
    """Spoked wheel-cross keeps its 4 interior holes and survives; solid oval cupmark is rejected."""
    outer = Polygon([(np.cos(a) * 50, np.sin(a) * 50) for a in np.linspace(0, 2 * np.pi, 36, endpoint=False)])
    cross_h = Polygon([(-52, -6), (52, -6), (52, 6), (-52, 6)])
    cross_v = Polygon([(-6, -52), (6, -52), (6, 52), (-6, 52)])
    inner = Polygon([(np.cos(a) * 38, np.sin(a) * 38) for a in np.linspace(0, 2 * np.pi, 36, endpoint=False)])
    wheel = outer.difference(inner).union(cross_h).union(cross_v).intersection(outer)

    geom_80, w80, h80, n_holes = _normalize_to_80px(wheel)
    d_80, n_verts, n_polys, n_h = _geom_to_svg_d_and_stats(geom_80)
    assert n_h == 4
    assert max(w80, h80) == 80.0
    mask_256 = _rasterize_geom_mask(geom_80, 256, 0.10)
    ok, reason, _ = _evaluate_candidate(
        _dummy_rec(motif_class="sun_wheel", family="symbol"),
        geom_80,
        w80,
        h80,
        n_h,
        n_verts,
        n_polys,
        mask_256,
        category="symbols",
    )
    assert ok is True, reason

    # Plain solid circle without holes -> rejected as cupmark blob
    geom_solid, ws, hs, nhs = _normalize_to_80px(outer)
    _, nvs, nps, _ = _geom_to_svg_d_and_stats(geom_solid)
    mask_solid = _rasterize_geom_mask(geom_solid, 256, 0.10)
    ok_s, reason_s, _ = _evaluate_candidate(
        _dummy_rec(motif_class="unclassified_motif", family="symbol"),
        geom_solid,
        ws,
        hs,
        nhs,
        nvs,
        nps,
        mask_solid,
        category="symbols",
    )
    assert ok_s is False
    assert "cupmark" in reason_s or "blob" in reason_s


def test_thin_bronze_ship_survives_without_kerf_thickening_and_mirror_phash_matches() -> None:
    """Thin-lined Bronze Age ship must pass at exact 80px scale and match its horizontal mirror phash."""
    canvas = np.zeros((320, 420), dtype=np.uint8)
    hull = np.array([[50, 175], [140, 210], [280, 210], [370, 170], [358, 182], [278, 222], [142, 222], [62, 186]], dtype=np.int32)
    cv2.fillPoly(canvas, [hull], 255)
    for cx in (110, 150, 190, 230, 270, 310):
        cv2.line(canvas, (cx, 210), (cx, 145), 255, 4)

    # Convert via findContours + Polygon
    cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly = Polygon([(float(p[0][0]), float(p[0][1])) for p in cnts[0]]).buffer(0)
    geom_80, w80, h80, n_h = _normalize_to_80px(poly)
    d_80, n_verts, n_polys, _ = _geom_to_svg_d_and_stats(geom_80)
    assert max(w80, h80) == 80.0
    assert n_verts <= 240
    mask_256 = _rasterize_geom_mask(geom_80, 256, 0.10)
    ok, reason, _ = _evaluate_candidate(
        _dummy_rec(motif_class="bronze_age_ship", family="vessel"),
        geom_80,
        w80,
        h80,
        n_h,
        n_verts,
        n_polys,
        mask_256,
        category="vessels",
    )
    assert ok is True, reason

    h0, h1 = compute_phash64_pair(mask_256)
    hm0, hm1 = compute_phash64_pair(np.fliplr(mask_256))
    assert (h0 ^ hm1).bit_count() <= 1
    assert (h1 ^ hm0).bit_count() <= 1


def test_open_chevron_arrow_and_parallel_bars_rejected() -> None:
    """Open-chevron north arrows ('-->') and parallel bars ('||') must be rejected cleanly."""
    from shapely.ops import unary_union

    # Open chevron arrow
    arr_cv = np.zeros((256, 256), dtype=np.uint8)
    cv2.line(arr_cv, (30, 128), (210, 128), 255, 8)
    cv2.line(arr_cv, (155, 85), (215, 128), 255, 8)
    cv2.line(arr_cv, (155, 171), (215, 128), 255, 8)
    cnts, _ = cv2.findContours(arr_cv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly = Polygon([(float(p[0][0]), float(p[0][1])) for p in cnts[0]]).buffer(0)
    g80, w80, h80, nh = _normalize_to_80px(poly)
    _, nv, np_, _ = _geom_to_svg_d_and_stats(g80)
    m256 = _rasterize_geom_mask(g80, 256, 0.10)
    ok_a, r_a, _ = _evaluate_candidate(_dummy_rec(), g80, w80, h80, nh, nv, np_, m256, category="symbols")
    assert ok_a is False and "arrow" in r_a

    # Parallel straight bars ('||')
    bars = unary_union([Polygon([(0, 0), (8, 0), (8, 120), (0, 120)]), Polygon([(28, 0), (36, 0), (36, 120), (28, 120)])])
    g80_b, w_b, h_b, nh_b = _normalize_to_80px(bars)
    _, nv_b, np_b, _ = _geom_to_svg_d_and_stats(g80_b)
    m256_b = _rasterize_geom_mask(g80_b, 256, 0.10)
    ok_b, r_b, _ = _evaluate_candidate(_dummy_rec(motif_class="quadruped_other", family="animal"), g80_b, w_b, h_b, nh_b, nv_b, np_b, m256_b, category="animals")
    assert ok_b is False and "parallel_bars" in r_b


def test_svg_d_command_spacing_and_scale_ladder_rejected() -> None:
    """SVG path d must have space after command letter; vertical scale ladders must be rejected."""
    outer = Polygon([(0, 0), (40, 0), (40, 120), (0, 120)])
    rungs = [Polygon([(5, 10 + i * 28), (35, 10 + i * 28), (35, 30 + i * 28), (5, 30 + i * 28)]) for i in range(4)]
    ladder = outer
    for r in rungs:
        ladder = ladder.difference(r)
    g80, w80, h80, nh = _normalize_to_80px(ladder)
    d80, nv, np_, _ = _geom_to_svg_d_and_stats(g80)
    assert d80.startswith("M ") and " L " in d80
    m256 = _rasterize_geom_mask(g80, 256, 0.10)
    ok, reason, _ = _evaluate_candidate(_dummy_rec(motif_class="unclassified_motif", family="scene_or_unclassified"), g80, w80, h80, nh, nv, np_, m256, category="unclassified")
    assert ok is False and "scale_bar" in reason

