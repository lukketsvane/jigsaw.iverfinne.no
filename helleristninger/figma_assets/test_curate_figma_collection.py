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

    # Open chevron arrow (standard short head)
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

    # Long-head thin diagonal arrow (~45% arrowhead length, 55% straight shaft)
    arr_long = np.zeros((256, 256), dtype=np.uint8)
    cv2.line(arr_long, (25, 225), (225, 25), 255, 7)
    cv2.line(arr_long, (118, 82), (225, 25), 255, 7)
    cv2.line(arr_long, (174, 138), (225, 25), 255, 7)
    cnts_l, _ = cv2.findContours(arr_long, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly_l = Polygon([(float(p[0][0]), float(p[0][1])) for p in cnts_l[0]]).buffer(0)
    g80_l, w80_l, h80_l, nh_l = _normalize_to_80px(poly_l)
    _, nv_l, np_l, _ = _geom_to_svg_d_and_stats(g80_l)
    m256_l = _rasterize_geom_mask(g80_l, 256, 0.10)
    ok_l, r_l, _ = _evaluate_candidate(_dummy_rec(motif_class="bronze_age_ship", family="vessel"), g80_l, w80_l, h80_l, nh_l, nv_l, np_l, m256_l, category="vessels")
    assert ok_l is False and "arrow" in r_l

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


def test_micro_speck_recovery_and_strict_artifact_rejection() -> None:
    """Wave C+ strips tiny (<3.5%) dust specks from real carvings, while still rejecting words/bars/cupmarks/arrows."""
    from shapely.ops import unary_union
    from .curate_figma_collection import _prepare_80px_candidate

    # 1. Bronze Age ship + 3 tiny dust specks (<2% area each)
    canvas = np.zeros((320, 420), dtype=np.uint8)
    hull = np.array([[50, 175], [140, 210], [280, 210], [370, 170], [358, 182], [278, 222], [142, 222], [62, 186]], dtype=np.int32)
    cv2.fillPoly(canvas, [hull], 255)
    for cx in (110, 150, 190, 230, 270, 310):
        cv2.line(canvas, (cx, 210), (cx, 145), 255, 4)
    cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ship = Polygon([(float(p[0][0]), float(p[0][1])) for p in cnts[0]]).buffer(0)
    specks = [
        Polygon([(10, 10), (15, 10), (15, 15), (10, 15)]),
        Polygon([(400, 15), (405, 15), (405, 20), (400, 20)]),
        Polygon([(20, 300), (26, 300), (26, 305), (20, 305)]),
    ]
    dirty_ship = unary_union([ship] + specks)

    # Wave A/B behavior (recover_silhouettes=False) -> rejected as fragmented_multi_part
    g_a, w_a, h_a, _, nv_a, np_a, nh_a, m_a, _ = _prepare_80px_candidate(dirty_ship, mclass="bronze_age_ship", recover_silhouettes=False)
    ok_a, reason_a, _ = _evaluate_candidate(_dummy_rec(motif_class="bronze_age_ship", family="vessel"), g_a, w_a, h_a, nh_a, nv_a, np_a, m_a, category="vessels")
    assert ok_a is False and reason_a == "fragmented_multi_part"

    # Wave C+ recovery (recover_silhouettes=True) -> specks stripped, clean ship accepted
    g_c, w_c, h_c, _, nv_c, np_c, nh_c, m_c, flags = _prepare_80px_candidate(dirty_ship, mclass="bronze_age_ship", recover_silhouettes=True)
    ok_c, reason_c, _ = _evaluate_candidate(_dummy_rec(motif_class="bronze_age_ship", family="vessel"), g_c, w_c, h_c, nh_c, nv_c, np_c, m_c, category="vessels")
    assert ok_c is True, reason_c
    assert flags["speck_recovered"] is True and np_c == 1

    # 2. Printed glyphs aligned in a row MUST STILL be rejected even with recover_silhouettes=True
    letters = unary_union([Polygon([(i * 25, 0), (i * 25 + 14, 0), (i * 25 + 14, 30), (i * 25, 30)]) for i in range(4)])
    g_l, w_l, h_l, _, nv_l, np_l, nh_l, m_l, _ = _prepare_80px_candidate(letters, mclass="quadruped_other", recover_silhouettes=True)
    ok_l, reason_l, _ = _evaluate_candidate(_dummy_rec(motif_class="quadruped_other", family="animal"), g_l, w_l, h_l, nh_l, nv_l, np_l, m_l, category="animals")
    assert ok_l is False and reason_l in ("printed_word_glyphs", "fragmented_multi_part")

    # 3. North arrow + dust speck -> speck stripped, THEN arrow STILL rejected
    arr_cv = np.zeros((256, 256), dtype=np.uint8)
    cv2.line(arr_cv, (30, 128), (210, 128), 255, 8)
    cv2.line(arr_cv, (155, 85), (215, 128), 255, 8)
    cv2.line(arr_cv, (155, 171), (215, 128), 255, 8)
    acnts, _ = cv2.findContours(arr_cv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arrow_dirty = unary_union([Polygon([(float(p[0][0]), float(p[0][1])) for p in acnts[0]]).buffer(0), Polygon([(5, 5), (9, 5), (9, 9), (5, 9)])])
    g_ar, w_ar, h_ar, _, nv_ar, np_ar, nh_ar, m_ar, _ = _prepare_80px_candidate(arrow_dirty, mclass="sun_wheel", recover_silhouettes=True)
    ok_ar, reason_ar, _ = _evaluate_candidate(_dummy_rec(), g_ar, w_ar, h_ar, nh_ar, nv_ar, np_ar, m_ar, category="symbols")
    assert ok_ar is False and "arrow" in reason_ar


def test_adaptive_vertex_simplification_preserves_holes_and_caps_tangles() -> None:
    """Wave C+ simplifies 240<verts<=520 shapes cleanly under 240 while rejecting >520 chaotic tangles."""
    from .curate_figma_collection import _prepare_80px_candidate

    def _wavy_wheel(n_pts: int, amp: float, freq: int) -> Polygon:
        angs = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        outer_r = 60.0 + amp * np.sin(freq * angs)
        outer = Polygon([(np.cos(a) * r, np.sin(a) * r) for a, r in zip(angs, outer_r)]).buffer(0)
        inner = Polygon([(np.cos(a) * 38.0, np.sin(a) * 38.0) for a in np.linspace(0, 2 * np.pi, 32, endpoint=False)])
        cross_h = Polygon([(-64, -7), (64, -7), (64, 7), (-64, 7)])
        cross_v = Polygon([(-7, -64), (7, -64), (7, 64), (-7, 64)])
        return outer.difference(inner).union(cross_h).union(cross_v).intersection(outer)

    # 0.85 amp on R=60 -> ~0.56px in 80px space: preserved at 0.35px (~320 verts), collapsed <=240 at 0.55-0.75px!
    med_wheel = _wavy_wheel(520, amp=0.85, freq=120)
    # Without adaptive simplify -> >240 vertices -> rejected as chaotic_tangle_vertices
    g_no, w_no, h_no, _, nv_no, np_no, nh_no, m_no, _ = _prepare_80px_candidate(med_wheel, mclass="sun_wheel", recover_silhouettes=False)
    assert 240 < nv_no <= 520
    ok_no, r_no, _ = _evaluate_candidate(_dummy_rec(motif_class="sun_wheel", family="symbol"), g_no, w_no, h_no, nh_no, nv_no, np_no, m_no, category="symbols")
    assert ok_no is False and r_no == "chaotic_tangle_vertices"

    # With adaptive simplify -> simplified <=240 with all 4 interior holes intact -> accepted
    g_ok, w_ok, h_ok, _, nv_ok, np_ok, nh_ok, m_ok, flags = _prepare_80px_candidate(med_wheel, mclass="sun_wheel", recover_silhouettes=True)
    assert nv_ok <= 240 and nh_ok == 4 and flags["adaptive_simplified"] is True
    ok_yes, r_yes, _ = _evaluate_candidate(_dummy_rec(motif_class="sun_wheel", family="symbol"), g_ok, w_ok, h_ok, nh_ok, nv_ok, np_ok, m_ok, category="symbols")
    assert ok_yes is True, r_yes

    # >520 vertices huge outer-ring squiggle -> NOT over-simplified, remains rejected
    huge_wheel = _wavy_wheel(1200, amp=2.2, freq=260)
    g_hg, w_hg, h_hg, _, nv_hg, np_hg, nh_hg, m_hg, flags_hg = _prepare_80px_candidate(huge_wheel, mclass="sun_wheel", recover_silhouettes=True)
    assert nv_hg > 520 and flags_hg["adaptive_simplified"] is False
    ok_hg, r_hg, _ = _evaluate_candidate(_dummy_rec(motif_class="sun_wheel", family="symbol"), g_hg, w_hg, h_hg, nh_hg, nv_hg, np_hg, m_hg, category="symbols")
    assert ok_hg is False and r_hg == "chaotic_tangle_vertices"


def test_multi_wave_exclusion_covers_all_prior_waves_and_qa_drops(tmp_path) -> None:
    """Running wave='c' excludes prior curated_wave_{a,b}.json and qa_drop_ids_wave_{a,b}.json."""
    import json
    from .curate_figma_collection import curate_figma_wave

    base = tmp_path / "helleristninger"
    (base / "scientific_record" / "svg").mkdir(parents=True)
    (base / "jigsaw_corpus" / "processed").mkdir(parents=True)
    (base / "figma_sync").mkdir(parents=True)
    (base / "figma_assets").mkdir(parents=True)

    (base / "jigsaw_corpus" / "processed" / "catalog.json").write_text("[]", encoding="utf-8")
    (base / "figma_sync" / "collection_state_ledger.json").write_text(json.dumps({"fileKey": "k", "existing_names_by_set": {}}), encoding="utf-8")

    # Build synthetic SVG fixture (spoked wheel = accepted silhouette)
    outer = Polygon([(np.cos(a) * 50 + 60, np.sin(a) * 50 + 60) for a in np.linspace(0, 2 * np.pi, 36, endpoint=False)])
    inner = Polygon([(np.cos(a) * 38 + 60, np.sin(a) * 38 + 60) for a in np.linspace(0, 2 * np.pi, 36, endpoint=False)])
    wheel = outer.difference(inner).union(Polygon([(8, 54), (112, 54), (112, 66), (8, 66)])).union(Polygon([(54, 8), (66, 8), (66, 112), (54, 112)])).intersection(outer)
    ext = " ".join(f"{x:.1f},{y:.1f}" for x, y in wheel.exterior.coords[:-1])
    holes_d = " ".join("M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in h.coords[:-1]) + " Z" for h in wheel.interiors)
    d_attr = f"M {ext.replace(' ', ' L ', 1).replace(' ', ' L ')} Z {holes_d}".strip()
    # Fix clean M x,y L ... format directly:
    pts = list(wheel.exterior.coords[:-1])
    d_attr = "M " + f"{pts[0][0]:.1f},{pts[0][1]:.1f} " + " ".join(f"L {x:.1f},{y:.1f}" for x, y in pts[1:]) + " Z " + holes_d

    ids = ["hr_wave_a_000", "hr_drop_a_000", "hr_wave_b_000", "hr_drop_b_000", "hr_wave_c_new_000"]
    fig_rows = []
    for i, fid in enumerate(ids):
        svg_rel = f"scientific_record/svg/{fid}.svg"
        (base / svg_rel).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120"><g id="figures"><path id="path_{fid}" d="{d_attr}" fill="#18181B" fill-rule="evenodd"/></g></svg>',
            encoding="utf-8",
        )
        fig_rows.append(
            {
                "figure_id": fid,
                "site": "Tanum",
                "country": "SE",
                "core_region": "bohuslan_tanum",
                "period": "bronze_age_agrarian",
                "period_label": "Bronze Age",
                "motif": {"family": "symbol", "motif_class": "sun_wheel"},
                "source_image": {"source_id": f"src_{i}", "source_archive": "shfa", "media_type": "bw_tracing"},
                "crop_px": [0, 0, 120, 120],
                "svg_path": svg_rel,
                "coordinates": {"lat": 58.7, "lon": 11.3},
                "licence": "CC BY 4.0",
                "confidence": 0.95,
                "layers": {"cracks_count": 0, "uncertain_count": 0},
            }
        )
    (base / "scientific_record" / "figures.jsonl").write_text("\n".join(json.dumps(r) for r in fig_rows) + "\n", encoding="utf-8")

    (base / "figma_assets" / "curated_wave_a.json").write_text(json.dumps({"assets": [{"figure_id": "hr_wave_a_000", "variant_name": "v_a"}]}), encoding="utf-8")
    (base / "figma_assets" / "qa_drop_ids_wave_a.json").write_text(json.dumps({"drop_ids": ["hr_drop_a_000"]}), encoding="utf-8")
    (base / "figma_assets" / "curated_wave_b.json").write_text(json.dumps({"assets": [{"figure_id": "hr_wave_b_000", "variant_name": "v_b"}]}), encoding="utf-8")
    (base / "figma_assets" / "qa_drop_ids_wave_b.json").write_text(json.dumps({"drop_ids": ["hr_drop_b_000"]}), encoding="utf-8")

    summary = curate_figma_wave(base_dir=base, wave="c")
    assert summary["accepted_total"] == 1
    assert summary["reject_reasons"].get("already_in_prior_wave") == 4
    assert set(summary["prior_waves_excluded"]) == {
        "curated_wave_a.json",
        "curated_wave_b.json",
        "qa_drop_ids_wave_a.json",
        "qa_drop_ids_wave_b.json",
    }
    wave_c = json.loads((base / "figma_assets" / "curated_wave_c.json").read_text(encoding="utf-8"))
    assert [a["figure_id"] for a in wave_c["assets"]] == ["hr_wave_c_new_000"]
    assert (base / "figma_assets" / "qa_sheets" / "symbols_wave_c_01.png").is_file()
    assert (base / "figma_assets" / "svg_sheets" / "symbols_wave_c.svg").is_file()


