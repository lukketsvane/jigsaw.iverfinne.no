"""Curate clean, deduplicated 80px Nordic rock-art vector assets for Figma section 42:17.

Reads verified traced figures from `helleristninger/scientific_record/figures.jsonl` +
`svg/*.svg`, applies strict artifact/scale-bar/north-arrow/cupmark/text pruning (without
jigsaw 3.0mm kerf erosion, and preserving even-odd interior holes), deduplicates against
all 1,446 baseline assets in `catalog.json` + `collection_state_ledger.json`, normalizes
each silhouette to max(w, h) == 80.0 px with `fill-rule="evenodd"`, and emits:
  - `helleristninger/figma_assets/curated_wave_<wave>.json`
  - `helleristninger/figma_assets/qa_sheets/<cat>_qa_01.png` (100 assets/sheet, #111111 on white)
  - `helleristninger/figma_assets/svg_sheets/<cat>_wave_<wave>.svg`
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn
from shapely.affinity import scale as shp_scale, translate as shp_translate
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from helleristninger.jigsaw_corpus.pipeline.prune_corpus import (
    _count_convexity_bays,
    _edge_flatness,
    _is_cupmark_cluster,
    _is_printed_T_or_m,
    _is_straight_north_arrow,
    _longest_straight_run_ratio,
    _skeleton_topology,
)

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

TARGET_SETS: Dict[str, str] = {
    "vessels": "28:9582",
    "animals": "28:9945",
    "human": "28:10388",
    "symbols": "28:10537",
    "unclassified": "28:10554",
}

FAMILY_TO_CATEGORY: Dict[str, str] = {
    "vessel": "vessels",
    "animal": "animals",
    "human": "human",
    "symbol": "symbols",
    "scene_or_unclassified": "unclassified",
}

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_COORD_PAIR_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)")
_RING_D_RE = re.compile(r"M\s*([^MZ]+?)\s*Z", re.IGNORECASE)
_PATH_D_ATTR_RE = re.compile(r'<g\b[^>]*\bid=["\']figures["\'][^>]*>.*?<path\b[^>]*\bd=["\']([^"\']+)["\']', re.DOTALL)


def _slugify_ascii(text: str, max_len: int = 40) -> str:
    norm = unicodedata.normalize("NFKD", str(text or ""))
    ascii_txt = norm.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", ascii_txt).strip("_")
    return cleaned[:max_len].strip("_") or "unknown"


def _make_variant_name(figure_id: str, motif_class: str, country: str, site: str) -> str:
    prefix = f"Property 1={figure_id}_{_slugify_ascii(motif_class, 24)}_{_slugify_ascii(country or 'XX', 4)}_"
    rem = max(6, 96 - len(prefix))
    site_slug = _slugify_ascii(site or "site", rem)
    name = f"{prefix}{site_slug}"
    return name[:96].rstrip("_")


def _make_description(rec: Dict[str, Any]) -> str:
    site = str(rec.get("site") or "Unknown site").strip()
    country = str(rec.get("country") or "").strip()
    site_full = f"{site} ({country})" if country else site
    motif_cls = str(rec.get("motif", {}).get("motif_class") or "unclassified_motif")
    period = str(rec.get("period_label") or rec.get("period") or "unknown")
    src = rec.get("source_image") or {}
    arch = str(src.get("source_archive") or "")
    sid = str(src.get("source_id") or "")
    src_str = f"{arch}:{sid}" if arch else sid
    coords = rec.get("coordinates")
    if isinstance(coords, dict) and coords.get("lat") is not None and coords.get("lon") is not None:
        c_str = f"{float(coords['lat']):.4f},{float(coords['lon']):.4f}"
    else:
        c_str = "coords:null"
    lic = str(rec.get("licence") or "unknown")
    return f"{site_full} | {motif_cls} | {period} | {src_str} | {c_str} | {lic}"[:320]


def _extract_figures_path_d(svg_path: Path) -> Optional[str]:
    text = svg_path.read_text(encoding="utf-8", errors="ignore")
    m = _PATH_D_ATTR_RE.search(text)
    if m:
        return m.group(1)
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    for g in root.iter():
        tag = g.tag.split("}", 1)[-1] if "}" in g.tag else g.tag
        if tag == "g" and g.attrib.get("id") == "figures":
            for ch in g:
                ctag = ch.tag.split("}", 1)[-1] if "}" in ch.tag else ch.tag
                if ctag == "path" and ch.attrib.get("d"):
                    return ch.attrib["d"]
    return None


def _parse_d_to_geometry(d_str: str) -> Optional[Any]:
    """Parse multi-ring `M x,y L ... Z` SVG path using exact even-odd containment rules."""
    rings: List[Tuple[float, Polygon]] = []
    for match in _RING_D_RE.finditer(d_str):
        seg = match.group(1)
        pts = [(float(x), float(y)) for x, y in _COORD_PAIR_RE.findall(seg)]
        if len(pts) < 3:
            continue
        if pts[0] != pts[-1]:
            pts.append(pts[0])
        try:
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.area <= 1e-3:
                continue
            if poly.geom_type == "Polygon":
                rings.append((float(poly.area), poly))
            elif poly.geom_type == "MultiPolygon":
                for g in poly.geoms:
                    if g.area > 1e-3:
                        rings.append((float(g.area), g))
        except Exception:
            continue

    if not rings:
        return None

    # Sort largest area first and pre-prune micro-speckle rings (< 0.15% of largest ring)
    # before even-odd containment to avoid O(N^2) work on 6,000+ micro-hole noisy plates.
    rings.sort(key=lambda t: t[0], reverse=True)
    max_area = rings[0][0]
    min_keep = max(1e-3, 0.0015 * max_area)
    rings = [r for r in rings if r[0] >= min_keep]
    if len(rings) > 120:
        return None

    n = len(rings)
    parents: List[int] = [-1] * n
    depths: List[int] = [0] * n
    bounds_list = [r[1].bounds for r in rings]
    rep_pts = [r[1].representative_point() for r in rings]

    for i in range(n):
        pt = rep_pts[i]
        px, py = pt.x, pt.y
        best_p = -1
        for j in range(i - 1, -1, -1):
            bx0, by0, bx1, by1 = bounds_list[j]
            if bx0 <= px <= bx1 and by0 <= py <= by1 and rings[j][1].contains(pt):
                best_p = j
                break
        parents[i] = best_p
        depths[i] = 0 if best_p == -1 else depths[best_p] + 1

    # Even depth = positive shell; immediate odd-depth children = holes of that shell
    holes_by_shell: Dict[int, List[List[Tuple[float, float]]]] = {
        i: [] for i in range(n) if depths[i] % 2 == 0
    }
    for i in range(n):
        if depths[i] % 2 == 1 and parents[i] in holes_by_shell:
            holes_by_shell[parents[i]].append(list(rings[i][1].exterior.coords))

    polys: List[Polygon] = []
    for i, holes in holes_by_shell.items():
        ext_coords = list(rings[i][1].exterior.coords)
        try:
            p = Polygon(ext_coords, holes)
            if not p.is_valid:
                p = p.buffer(0)
            if p.is_empty or p.area <= 1e-3:
                continue
            if p.geom_type == "Polygon":
                polys.append(p)
            elif p.geom_type == "MultiPolygon":
                polys.extend(g for g in p.geoms if g.area > 1e-3)
        except Exception:
            continue

    if not polys:
        return None
    geom = polys[0] if len(polys) == 1 else unary_union(polys)
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty or geom.area <= 1e-3:
        return None
    return geom


def _normalize_to_80px(geom: Any, simplify_tol: float = 0.35) -> Tuple[Any, float, float, int]:
    """Scale geometry preserving aspect ratio so max(w, h) == 80.0 at origin (0, 0), and simplify."""
    minx, miny, maxx, maxy = geom.bounds
    bw = max(maxx - minx, 1e-6)
    bh = max(maxy - miny, 1e-6)
    s = 80.0 / max(bw, bh)
    shifted = shp_translate(geom, xoff=-minx, yoff=-miny)
    scaled = shp_scale(shifted, xfact=s, yfact=s, origin=(0.0, 0.0))
    simp = scaled.simplify(simplify_tol, preserve_topology=True)
    if not simp.is_valid:
        simp = simp.buffer(0)
    if simp.is_empty:
        return simp, 0.0, 0.0, 0

    # Re-align strictly to (0, 0) after simplify & drop micro-holes (< 0.4% shell area or < 1.2 px^2)
    polys = [simp] if simp.geom_type == "Polygon" else ([g for g in simp.geoms if g.area > 0.25] if simp.geom_type == "MultiPolygon" else [])
    if not polys:
        return Polygon(), 0.0, 0.0, 0

    cleaned_polys: List[Polygon] = []
    total_holes = 0
    for p in polys:
        ext_area = max(float(Polygon(p.exterior).area), 1e-6)
        kept_holes = []
        for h in p.interiors:
            hp = Polygon(h)
            if hp.area >= max(1.2, 0.0035 * ext_area):
                kept_holes.append(list(h.coords))
        total_holes += len(kept_holes)
        cp = Polygon(list(p.exterior.coords), kept_holes)
        if not cp.is_valid:
            cp = cp.buffer(0)
        if not cp.is_empty and cp.area > 0.25:
            if cp.geom_type == "Polygon":
                cleaned_polys.append(cp)
            elif cp.geom_type == "MultiPolygon":
                cleaned_polys.extend(g for g in cp.geoms if g.area > 0.25)

    if not cleaned_polys:
        return Polygon(), 0.0, 0.0, 0

    final_geom = cleaned_polys[0] if len(cleaned_polys) == 1 else unary_union(cleaned_polys)
    if not final_geom.is_valid:
        final_geom = final_geom.buffer(0)
    if final_geom.is_empty:
        return Polygon(), 0.0, 0.0, 0

    f_minx, f_miny, f_maxx, f_maxy = final_geom.bounds
    fw = max(f_maxx - f_minx, 1e-6)
    fh = max(f_maxy - f_miny, 1e-6)
    s2 = 80.0 / max(fw, fh)
    final_geom = shp_scale(shp_translate(final_geom, xoff=-f_minx, yoff=-f_miny), xfact=s2, yfact=s2, origin=(0.0, 0.0))
    _, _, w, h = final_geom.bounds
    return final_geom, round(float(w), 1), round(float(h), 1), int(total_holes)


def _geom_to_svg_d_and_stats(geom: Any) -> Tuple[str, int, int, int]:
    """Serialize Polygon/MultiPolygon into compound `M...Z` path with even-odd holes."""
    polys = [geom] if geom.geom_type == "Polygon" else ([g for g in geom.geoms if g.area > 0.2] if geom.geom_type == "MultiPolygon" else [])
    parts: List[str] = []
    n_verts = 0
    n_holes = 0

    def _ring_cmd(coords: Any) -> Optional[str]:
        nonlocal n_verts
        pts = list(coords)
        if len(pts) >= 2 and pts[0] == pts[-1]:
            pts = pts[:-1]
        if len(pts) < 3:
            return None
        n_verts += len(pts)
        seg = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
        for x, y in pts[1:]:
            seg.append(f"L {x:.1f} {y:.1f}")
        seg.append("Z")
        return " ".join(seg)

    for p in polys:
        ext_d = _ring_cmd(p.exterior.coords)
        if not ext_d:
            continue
        parts.append(ext_d)
        for h in p.interiors:
            hd = _ring_cmd(h.coords)
            if hd:
                parts.append(hd)
                n_holes += 1

    return " ".join(parts), n_verts, len(polys), n_holes


def _recover_micro_specks(geom_80: Any, mask_256: np.ndarray, mclass: str = "") -> Tuple[Any, bool]:
    """Safely strip tiny disconnected dust specks (<3.5% of primary area) while preserving real text/cupmark gates."""
    if geom_80.geom_type != "MultiPolygon":
        return geom_80, False
    polys = sorted([g for g in geom_80.geoms if g.area > 1e-3], key=lambda g: g.area, reverse=True)
    if len(polys) <= 1:
        return geom_80, False
    p_areas = [float(g.area) for g in polys]
    if len(polys) == 2 and p_areas[1] >= 0.14 * p_areas[0]:
        return geom_80, False

    # Strictly skip speck-stripping if raw shape triggers printed word/parallel-bars or cupmark cluster
    if _is_printed_word_or_parallel_bars(geom_80, mclass=mclass) is not None:
        return geom_80, False
    if mclass != "footprint" and _is_cupmark_cluster(mask_256):
        return geom_80, False

    primary_area = p_areas[0]
    total_area = sum(p_areas)
    kept = [g for g, a in zip(polys, p_areas) if a >= 0.035 * primary_area]
    dust = [g for g, a in zip(polys, p_areas) if a < 0.035 * primary_area]
    if not dust or not (1 <= len(kept) <= 2):
        return geom_80, False
    dust_area = sum(float(g.area) for g in dust)
    if dust_area >= 0.08 * primary_area:
        return geom_80, False
    if len(kept) == 1 and float(kept[0].area) < 0.88 * total_area:
        return geom_80, False
    if len(kept) == 2:
        a0, a1 = float(kept[0].area), float(kept[1].area)
        if (a0 + a1) < 0.92 * total_area or a1 < 0.14 * a0:
            return geom_80, False

    cleaned = kept[0] if len(kept) == 1 else unary_union(kept)
    if not cleaned.is_valid:
        cleaned = cleaned.buffer(0)
    if cleaned.is_empty:
        return geom_80, False
    return cleaned, True


def _prepare_80px_candidate(
    geom_raw: Any,
    mclass: str = "",
    recover_silhouettes: bool = False,
) -> Tuple[Any, float, float, str, int, int, int, np.ndarray, Dict[str, bool]]:
    """Normalize geometry to 80px and optionally apply Wave C+ micro-speck & adaptive simplification recovery."""
    flags = {"speck_recovered": False, "adaptive_simplified": False}
    geom_80, w80, h80, _ = _normalize_to_80px(geom_raw, simplify_tol=0.35)
    if geom_80.is_empty:
        return geom_80, 0.0, 0.0, "", 0, 0, 0, np.zeros((256, 256), dtype=np.uint8), flags

    d_80, n_verts, n_polys, n_holes = _geom_to_svg_d_and_stats(geom_80)
    mask_256 = _rasterize_geom_mask(geom_80, size=256, pad_frac=0.10)

    if recover_silhouettes:
        source_for_simplify = geom_raw
        cleaned_80, did_specks = _recover_micro_specks(geom_80, mask_256, mclass=mclass)
        if did_specks:
            flags["speck_recovered"] = True
            source_for_simplify = cleaned_80
            geom_80, w80, h80, _ = _normalize_to_80px(source_for_simplify, simplify_tol=0.35)
            d_80, n_verts, n_polys, n_holes = _geom_to_svg_d_and_stats(geom_80)
            mask_256 = _rasterize_geom_mask(geom_80, size=256, pad_frac=0.10)

        if 240 < n_verts <= 520:
            for tol in (0.55, 0.75):
                g_try, w_try, h_try, _ = _normalize_to_80px(source_for_simplify, simplify_tol=tol)
                if g_try.is_empty:
                    continue
                d_try, nv_try, np_try, nh_try = _geom_to_svg_d_and_stats(g_try)
                if d_try:
                    geom_80, w80, h80 = g_try, w_try, h_try
                    d_80, n_verts, n_polys, n_holes = d_try, nv_try, np_try, nh_try
                    flags["adaptive_simplified"] = True
                    if n_verts <= 240:
                        break
            if flags["adaptive_simplified"]:
                mask_256 = _rasterize_geom_mask(geom_80, size=256, pad_frac=0.10)

    return geom_80, w80, h80, d_80, n_verts, n_polys, n_holes, mask_256, flags


def _rasterize_geom_mask(geom: Any, size: int = 256, pad_frac: float = 0.10) -> np.ndarray:
    """Rasterize Shapely geometry centered inside [pad..size-pad]^2 preserving even-odd holes."""
    canvas = np.zeros((size, size), dtype=np.uint8)
    if geom.is_empty:
        return canvas
    minx, miny, maxx, maxy = geom.bounds
    bw = max(maxx - minx, 1e-6)
    bh = max(maxy - miny, 1e-6)
    span = size * (1.0 - 2.0 * pad_frac)
    s = span / max(bw, bh)
    ox = (size - bw * s) * 0.5 - minx * s
    oy = (size - bh * s) * 0.5 - miny * s

    polys = [geom] if geom.geom_type == "Polygon" else ([g for g in geom.geoms] if geom.geom_type == "MultiPolygon" else [])
    for p in polys:
        ext = np.round(np.array(p.exterior.coords) * s + np.array([ox, oy])).astype(np.int32)
        rings = [ext.reshape(-1, 1, 2)]
        for h in p.interiors:
            hr = np.round(np.array(h.coords) * s + np.array([ox, oy])).astype(np.int32)
            rings.append(hr.reshape(-1, 1, 2))
        cv2.fillPoly(canvas, rings, 255)
    return canvas


def compute_phash64_pair(mask: np.ndarray) -> Tuple[int, int]:
    """Compute 64-bit DCT perceptual hash over a normalized 64x64 tight-fit binary silhouette & H-mirror."""
    fg = mask > 127
    ys, xs = np.nonzero(fg)
    if len(xs) == 0:
        return 0, 0
    crop = fg[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1].astype(np.uint8) * 255
    ch, cw = crop.shape
    scale = 60.0 / max(ch, cw, 1)
    nw = max(1, min(60, int(round(cw * scale))))
    nh = max(1, min(60, int(round(ch * scale))))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    norm64 = np.zeros((64, 64), dtype=np.float32)
    y0 = (64 - nh) // 2
    x0 = (64 - nw) // 2
    norm64[y0 : y0 + nh, x0 : x0 + nw] = resized

    def _dct64(arr: np.ndarray) -> int:
        small = cv2.resize(arr, (32, 32), interpolation=cv2.INTER_AREA)
        dct = dctn(small, type=2, norm="ortho")
        low = dct[:8, :8].flatten()
        med = float(np.median(low[1:]))
        bits = low > med
        val = 0
        for b in bits:
            val = (val << 1) | int(bool(b))
        return val

    return _dct64(norm64), _dct64(np.fliplr(norm64))


def _min_hamming_vec(target_pair: Tuple[int, int], pool_u64: np.ndarray) -> int:
    if len(pool_u64) == 0:
        return 64
    h0, h1 = target_pair
    d0 = _POPCOUNT8[(pool_u64 ^ np.uint64(h0)).view(np.uint8).reshape(-1, 8)].sum(axis=1)
    if h1 == h0:
        return int(d0.min())
    d1 = _POPCOUNT8[(pool_u64 ^ np.uint64(h1)).view(np.uint8).reshape(-1, 8)].sum(axis=1)
    return int(min(d0.min(), d1.min()))


def _bbox_iou(a: List[int], b: List[int]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    union = float(max(1, aw * ah + bw * bh - inter))
    return inter / union


def _is_open_or_detached_north_arrow(mask_256: np.ndarray) -> bool:
    """Catch straight/open-chevron arrows even with a small detached 'N' label."""
    if _is_straight_north_arrow(mask_256):
        return True
    fg = (mask_256 > 0).astype(np.uint8)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_lbl <= 1:
        return False
    # Inspect the largest connected component so detached 'N' doesn't mask the arrow
    areas = stats[1:, cv2.CC_STAT_AREA]
    main_id = int(np.argmax(areas)) + 1
    main_fg = lbls == main_id
    if n_lbl > 2 and _is_straight_north_arrow((main_fg.astype(np.uint8)) * 255):
        return True

    ys, xs = np.nonzero(main_fg)
    if len(xs) < 90:
        return False
    pts = np.column_stack([xs, ys]).astype(np.float32)
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    _, eigvecs = np.linalg.eigh(cov)
    proj_maj = centered @ eigvecs[:, 1]
    proj_min = centered @ eigvecs[:, 0]
    span_l = float(proj_maj.max() - proj_maj.min())
    span_w = float(proj_min.max() - proj_min.min())
    if span_l < 45.0 or span_w < 10.0 or (span_l / max(span_w, 1.0)) < 1.95:
        return False
    edges = np.linspace(proj_maj.min(), proj_maj.max(), 21)
    widths = np.zeros(20, dtype=np.float64)
    centers = np.zeros(20, dtype=np.float64)
    for i in range(20):
        sel = (proj_maj >= edges[i]) & (proj_maj <= edges[i + 1])
        if np.sum(sel) >= 3:
            pmin = proj_min[sel]
            widths[i] = float(pmin.max() - pmin.min())
            centers[i] = float(np.mean(pmin))
    for w_arr, c_arr in ((widths, centers), (widths[::-1], centers[::-1])):
        # Check both standard short-head arrows (shaft bins 1:12) and long-head arrows (shaft bins 1:9)
        for shaft_end in (12, 9):
            shaft_w = w_arr[1:shaft_end]
            head_w = w_arr[shaft_end:20]
            med_shaft = float(np.median(shaft_w))
            if med_shaft <= 1.0:
                continue
            shaft_cv = float(np.std(shaft_w)) / med_shaft
            shaft_straight = float(np.std(c_arr[1:shaft_end])) / max(span_l, 1.0)
            head_max = float(np.max(head_w))
            flare_ratio = head_max / med_shaft
            min_cv = 0.34 if shaft_end == 12 else 0.22
            min_str = 0.032 if shaft_end == 12 else 0.018
            min_flare = 2.05 if shaft_end == 12 else 2.60
            # Open/filled arrowheads flare strongly at one end while keeping a straight uniform shaft
            if shaft_cv < min_cv and shaft_straight < min_str and flare_ratio >= min_flare and float(np.max(w_arr[shaft_end + 1 : 19])) >= 1.8 * med_shaft:
                return True
    return False


def _is_printed_word_or_parallel_bars(geom_80: Any, mclass: str = "") -> Optional[str]:
    """Detect rotated/horizontal multi-glyph text words ('Kant', 'prekk', 'cm', 'RA', 'RAA', 'Exf') or parallel straight bars ('||')."""
    if geom_80.geom_type != "MultiPolygon":
        return None
    polys = [g for g in geom_80.geoms if g.area > 0.5]
    if len(polys) < 2:
        return None

    # Check if ALL components are skinny straight bars/cracks ('||', '///')
    all_bars = True
    for p in polys:
        mrr = p.minimum_rotated_rectangle
        mc = list(mrr.exterior.coords)
        e1 = math.hypot(mc[1][0] - mc[0][0], mc[1][1] - mc[0][1])
        e2 = math.hypot(mc[2][0] - mc[1][0], mc[2][1] - mc[1][1])
        par = max(e1, e2) / max(min(e1, e2), 1e-4)
        pfill = float(p.area) / max(float(mrr.area), 1e-4)
        if par < 2.8 or pfill < 0.58:
            all_bars = False
            break
    if all_bars:
        return "parallel_bars_or_cracks"

    # Check if >=2 glyphs of comparable height align along a baseline ('cm', 'RA', 'RAA', 'Exf', 'Kant', 'prekk', 'IM 1972')
    if len(polys) >= 2 and mclass not in ("footprint", "handprint"):
        cents = np.array([[p.centroid.x, p.centroid.y] for p in polys], dtype=np.float64)
        hs = [p.bounds[3] - p.bounds[1] for p in polys]
        ws = [p.bounds[2] - p.bounds[0] for p in polys]
        if len(polys) == 2:
            # Two upright glyph blocks side-by-side (e.g. 'cm', 'RA', 'RAA', 'Exf', 'IM 1972')
            h_ratio = min(hs) / max(max(hs), 1e-4)
            dy = abs(cents[0][1] - cents[1][1])
            dx = abs(cents[0][0] - cents[1][0])
            both_compact = all(0.25 <= (w / max(h, 1e-4)) <= 2.4 for w, h in zip(ws, hs))
            if h_ratio >= 0.45 and dy <= 0.35 * max(hs) and dx >= 0.30 * max(ws) and both_compact:
                return "printed_word_glyphs"
        if len(polys) >= 3:
            centered = cents - cents.mean(axis=0)
            cov = np.cov(centered.T)
            _, eigvecs = np.linalg.eigh(cov)
            proj_maj = centered @ eigvecs[:, 1]
            proj_min = centered @ eigvecs[:, 0]
            span_l = float(proj_maj.max() - proj_maj.min())
            spread_perp = float(np.std(proj_min))
            if span_l >= 18.0 and spread_perp <= max(4.5, 0.12 * span_l):
                return "printed_word_glyphs"
    return None


def _is_isolated_digit_or_letter(
    mask_256: np.ndarray,
    n_holes: int,
    n_verts: int,
    n_polys: int,
    n_junc: int,
    n_end: int,
    ar: float,
    sol: float,
    bbox_fill: float,
) -> bool:
    """Detect single sans-serif digits/letters ('8', '3', 'Z', 'd', 'C', 'J', 'T', '2', '?') masquerading as motifs."""
    if n_polys != 1 or n_verts > 145 or n_holes > 2 or n_junc > 3:
        return False
    if ar > 3.6 or bbox_fill < 0.14 or bbox_fill > 0.65:
        return False
    fg = (mask_256 > 127).astype(np.uint8)
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    small = cv2.resize(fg * 255, (128, 128), interpolation=cv2.INTER_AREA) > 127
    if not np.any(small):
        return False
    from skimage import morphology as _morph
    skel_128 = _morph.skeletonize(small)
    skel_256 = cv2.resize(skel_128.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    radii = dist[skel_256 & (dist > 0.5)]
    if len(radii) < 16:
        return False
    med_r = float(np.median(radii))
    stroke_cv = float(np.std(radii)) / max(med_r, 1e-4)
    if med_r < 3.4 or stroke_cv > 0.34:
        return False
    if n_holes == 2 and n_end == 0 and ar >= 1.20:
        return True  # '8' / 'B'
    if n_holes == 1 and n_end >= 1:
        return True  # 'd', 'b', 'p', 'q', '6', '9', 'a', 'P', 'R'
    if n_holes == 0 and n_junc <= 2 and n_end <= 4 and sol <= 0.78:
        return True  # 'Z', '3', 'S', '5', '2', 'C', 'J', '7', '?'
    return False


def _is_connected_printed_acronym(mask_256: np.ndarray, ar: float, n_holes: int) -> bool:
    """Catch touching sans-serif short acronyms ('RAA', 'RA', 'SKA') split by vertical letter valleys."""
    if ar < 1.35 or n_holes > 4:
        return False
    fg = mask_256 > 127
    ys, xs = np.nonzero(fg)
    if len(xs) < 100:
        return False
    sub = fg[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    bh, bw = sub.shape
    if min(bh, bw) < 20:
        return False
    # Look for near-empty vertical column valleys separating 2..5 uniform-height uppercase glyphs
    col_cov = np.mean(sub, axis=0)
    active = col_cov > 0.05
    runs: List[Tuple[int, int]] = []
    in_run = False
    start = 0
    for idx, val in enumerate(active):
        if val and not in_run:
            start = idx
            in_run = True
        elif not val and in_run:
            if idx - start >= max(4, bw // 25):
                runs.append((start, idx))
            in_run = False
    if in_run and len(active) - start >= max(4, bw // 25):
        runs.append((start, len(active)))
    if 2 <= len(runs) <= 5:
        glyph_hs = []
        for s_i, e_i in runs:
            ry = np.nonzero(sub[:, s_i:e_i])[0]
            if len(ry) > 0:
                glyph_hs.append(int(ry.max() - ry.min() + 1))
        if len(glyph_hs) == len(runs) and min(glyph_hs) >= 0.72 * bh and max(glyph_hs) >= 0.85 * bh:
            return True
    return False


def _is_alternating_scale_bar(
    poly_primary: Polygon,
    rot_ar: float,
    max_flat_edge: float,
    longest_seg: float,
    n_holes: int,
) -> bool:
    """Detect checkered/alternating-block scale bars & scale ladders (e.g. hr_001e9016dc21_000)."""
    if rot_ar >= 3.5 and max_flat_edge >= 0.65:
        return True
    # Check >= 2 aligned rectangular interior holes inside a bar or scale ladder
    if n_holes >= 2 and rot_ar >= 1.55:
        rect_holes: List[Tuple[float, float, float, float]] = []
        for ring in poly_primary.interiors:
            hp = Polygon(ring)
            if hp.area <= 0.5:
                continue
            hmrr = hp.minimum_rotated_rectangle
            rfill = float(hp.area) / max(float(hmrr.area), 1e-6)
            if rfill >= 0.66:
                cx, cy = hp.centroid.x, hp.centroid.y
                bx0, by0, bx1, by1 = hp.bounds
                rect_holes.append((cx, cy, max(1e-3, bx1 - bx0), max(1e-3, by1 - by0)))
        if len(rect_holes) >= 2:
            cys = [h[1] for h in rect_holes]
            cxs = [h[0] for h in rect_holes]
            med_h = float(np.median([h[3] for h in rect_holes]))
            med_w = float(np.median([h[2] for h in rect_holes]))
            # Aligned along horizontal row or vertical column (catches both rulers & scale ladders)
            if (max(cys) - min(cys)) <= max(4.5, 0.65 * med_h) or (max(cxs) - min(cxs)) <= max(4.5, 0.65 * med_w):
                return True
    if max_flat_edge >= 0.74 and longest_seg >= 0.16 and rot_ar >= 2.8:
        return True
    return False


def _evaluate_candidate(
    rec: Dict[str, Any],
    geom_80: Any,
    w80: float,
    h80: float,
    n_holes: int,
    n_verts: int,
    n_polys: int,
    mask_256: np.ndarray,
    category: str,
) -> Tuple[bool, str, float]:
    """Apply adapted prune_corpus visual detectors (NO 3mm kerf gate, holes preserved)."""
    mtype = str(rec.get("source_image", {}).get("media_type") or "").lower()
    mclass = str(rec.get("motif", {}).get("motif_class") or "unclassified_motif")
    conf = float(rec.get("confidence") or 0.0)
    lay = rec.get("layers") or {}
    cracks_cnt = int(lay.get("cracks_count") or 0)
    uncertain_cnt = int(lay.get("uncertain_count") or 0)

    # Strict media filter
    if mtype in ("painted_photo", "photo_other", "rubbing_frottage"):
        return False, f"excluded_media:{mtype}", 0.0
    if mtype not in ("bw_tracing", "svg_vector", "rti_3d"):
        return False, f"unsupported_media:{mtype}", 0.0

    # 80px-cell readability & hole/vertex caps
    if w80 <= 1.0 or h80 <= 1.0 or max(w80, h80) < 79.0:
        return False, "degenerate_bounds", 0.0
    if n_holes > 18:
        return False, "too_many_holes", 0.0
    if n_verts > 240:
        return False, "chaotic_tangle_vertices", 0.0
    if n_verts < 8:
        return False, "too_few_vertices", 0.0
    if n_polys > 2:
        return False, "fragmented_multi_part", 0.0
    if n_polys == 2:
        p_areas = sorted([float(g.area) for g in geom_80.geoms], reverse=True)
        if p_areas[1] < 0.14 * p_areas[0]:
            return False, "fragment_with_stray_speck", 0.0

    word_reason = _is_printed_word_or_parallel_bars(geom_80, mclass=mclass)
    if word_reason:
        return False, word_reason, 0.0

    area_80 = float(geom_80.area)
    bbox_area_80 = max(w80 * h80, 1.0)
    bbox_fill = area_80 / bbox_area_80
    if bbox_fill < 0.022:
        return False, "invisible_hair_thread", 0.0

    # Primary largest shell for shape descriptors
    if geom_80.geom_type == "Polygon":
        primary = geom_80
    else:
        primary = max(geom_80.geoms, key=lambda g: g.area)

    hull = geom_80.convex_hull
    hull_area = max(float(hull.area), 1e-6)
    perim = max(float(geom_80.length), 1e-6)
    sol = area_80 / hull_area
    cmp = (4.0 * math.pi * area_80) / (perim * perim)
    ar = max(w80 / max(h80, 1e-3), h80 / max(w80, 1e-3))

    mrr = geom_80.minimum_rotated_rectangle
    mc = list(mrr.exterior.coords)
    e1 = math.hypot(mc[1][0] - mc[0][0], mc[1][1] - mc[0][1])
    e2 = math.hypot(mc[2][0] - mc[1][0], mc[2][1] - mc[1][1])
    rot_ar = max(e1, e2) / max(min(e1, e2), 1e-4)
    rot_fill = area_80 / max(float(mrr.area), 1e-4)

    pts_tri = np.array(primary.convex_hull.exterior.coords[:-1], dtype=np.float32).reshape(-1, 1, 2)
    tri_fill = 0.0
    if len(pts_tri) >= 3:
        try:
            tri_area, _ = cv2.minEnclosingTriangle(pts_tri)
            tri_fill = float(primary.area) / max(float(tri_area), 1e-4)
        except cv2.error:
            tri_fill = 0.0

    top_c, bot_c, left_c, right_c = _edge_flatness(mask_256)
    max_flat_edge = max(top_c, bot_c, left_c, right_c)
    longest_seg = _longest_straight_run_ratio(Polygon(primary.exterior))
    if _is_alternating_scale_bar(primary, rot_ar=rot_ar, max_flat_edge=max_flat_edge, longest_seg=longest_seg, n_holes=n_holes):
        return False, "alternating_or_flat_scale_bar", 0.0

    # Fast cheap geometry gates before skeletonization
    if mtype == "rti_3d":
        if n_polys > 2 or cracks_cnt > 8 or uncertain_cnt > 10:
            return False, "noisy_rti_relief", 0.0
        if bbox_fill < 0.08 or bbox_fill > 0.76 or sol < 0.28 or n_verts > 175:
            return False, "rti_contour_unclean", 0.0
    if category == "unclassified":
        if bbox_fill < 0.06 or bbox_fill > 0.68 or cracks_cnt > 8:
            return False, "unclassified_clutter", 0.0
        if n_verts < 28 or n_verts > 170:
            return False, "unclassified_complexity_out_of_range", 0.0
    if (w80 / max(h80, 1.0)) >= 2.25 and sol >= 0.68 and rot_fill >= 0.58 and mclass not in ("bronze_age_ship", "stone_age_boat", "footprint"):
        return False, "handwritten_text_strip", 0.0
    if cmp < 0.025 or sol < 0.14:
        return False, "spindly_crack_web", 0.0

    n_bays, max_bay = _count_convexity_bays(Polygon(primary.exterior))
    if category == "unclassified" and n_bays < 2:
        return False, "unclassified_low_branching", 0.0

    # 1. Printed glyphs, cupmarks, north arrows
    if n_holes == 0 and _is_printed_T_or_m(mask_256, neck_mm=0.0):
        return False, "printed_T_or_m_glyph", 0.0
    if mclass != "footprint" and _is_cupmark_cluster(mask_256):
        return False, "cupmark_cluster_or_dumbbell", 0.0
    if _is_open_or_detached_north_arrow(mask_256):
        return False, "straight_north_arrow", 0.0

    # 2. Triangular north arrows, straight geometric boxes, & plain round cupmark blobs
    if tri_fill >= 0.72 and sol >= 0.85 and n_holes == 0:
        return False, "triangular_north_arrow", 0.0
    if longest_seg >= 0.28 and sol >= 0.84 and n_holes == 0:
        return False, "straight_sided_box_or_arrow", 0.0
    if n_holes == 0 and cmp >= 0.62 and sol >= 0.86 and rot_ar < 1.95:
        return False, "round_oval_cupmark_blob", 0.0
    if n_holes <= 4 and rot_ar <= 1.35 and bbox_fill >= 0.56 and mclass in ("bronze_age_ship", "quadruped_other", "anthropomorph", "unclassified_motif"):
        ext_sol = float(primary.area + sum(Polygon(r).area for r in primary.interiors)) / max(float(Polygon(primary.exterior).convex_hull.area), 1e-6)
        if ext_sol >= 0.90:
            return False, "solid_round_disc_or_cupmark", 0.0
    if category == "symbols" and mclass in ("axe_weapon", "chariot_plough", "sun_wheel") and n_holes == 0:
        if bbox_fill < 0.085 or (cmp < 0.045 and sol < 0.28):
            return False, "rock_crack_squiggle", 0.0
    if _is_connected_printed_acronym(mask_256, ar=ar, n_holes=n_holes):
        return False, "printed_word_glyphs", 0.0
    if n_holes == 0 and sol >= 0.89 and n_bays == 0:
        if not (mclass == "footprint" and 1.85 <= rot_ar <= 3.15):
            return False, "convex_featureless_blob", 0.0

    # 3. Straight/diagonal bars, planks, brackets, flat scale bars
    if rot_ar >= 2.7 and rot_fill >= 0.56 and max_bay < 0.14:
        if not (mclass == "footprint" and longest_seg < 0.15 and rot_ar <= 3.1):
            return False, "rotated_bar_or_stick", 0.0
    if rot_ar >= 4.2 and (max_flat_edge >= 0.62 or n_bays < 2 or longest_seg >= 0.22):
        return False, "skinny_stick_or_scale_bar", 0.0
    if rot_fill >= 0.73 and sol >= 0.86 and n_holes == 0:
        if not (mclass == "footprint" and 1.85 <= rot_ar <= 3.1 and longest_seg < 0.15):
            return False, "rectangular_block_or_plank", 0.0
    if max_flat_edge >= 0.70 and longest_seg >= 0.20 and n_holes == 0:
        return False, "flat_scale_bar_or_bracket", 0.0
    if (bot_c >= 0.78 or top_c >= 0.78) and ar >= 1.8 and longest_seg >= 0.17 and n_holes == 0:
        return False, "horizontal_scale_bar", 0.0
    if (left_c >= 0.78 or right_c >= 0.78) and ar <= 0.62 and longest_seg >= 0.17 and n_holes == 0:
        return False, "vertical_bracket_or_bar", 0.0
    if top_c >= 0.72 and ar <= 1.25 and sol <= 0.55 and longest_seg >= 0.16 and n_bays <= 2:
        return False, "printed_T_or_L_glyph", 0.0

    # 4. Skeleton topology checks (after fast geometry filters)
    n_junc, n_end = _skeleton_topology(mask_256)
    if _is_isolated_digit_or_letter(
        mask_256, n_holes=n_holes, n_verts=n_verts, n_polys=n_polys, n_junc=n_junc, n_end=n_end, ar=ar, sol=sol, bbox_fill=bbox_fill
    ):
        return False, "printed_digit_or_letter", 0.0
    if n_junc == 0 and n_end <= 2 and n_holes == 0:
        is_curved_ship = (ar >= 1.45 and n_bays >= 1 and max_bay >= 0.045 and rot_fill <= 0.74 and longest_seg < 0.22)
        is_allowed_footprint = (mclass == "footprint" and 1.65 <= rot_ar <= 3.35 and longest_seg < 0.17)
        is_allowed_spiral = (mclass == "geometric_spiral" and rot_ar <= 1.65 and sol <= 0.75)
        is_dumbbell = (n_bays == 2 and sol >= 0.74 and rot_ar <= 2.4)
        if is_dumbbell or not (is_curved_ship or is_allowed_footprint or is_allowed_spiral):
            return False, "unbranched_stick_hook_or_dumbbell", 0.0

    if mtype == "rti_3d" and n_junc < 1 and n_holes == 0:
        return False, "rti_featureless_fragment", 0.0
    if category == "unclassified":
        if mtype == "rti_3d" and n_junc < 3:
            return False, "unclassified_rti_low_clarity", 0.0
        if n_junc < 2:
            return False, "unclassified_low_branching", 0.0

    # Compute clarity/ranking score for deduplication precedence and unclassified top-K selection
    media_bonus = {"svg_vector": 2.0, "bw_tracing": 1.2, "rti_3d": 0.4}.get(mtype, 0.0)
    cat_bonus = 1.5 if category != "unclassified" else 0.0
    hole_bonus = 0.25 if 1 <= n_holes <= 8 else 0.0
    branch_score = min(1.5, 0.18 * n_junc + 0.12 * n_bays)
    fill_score = 1.0 - abs(bbox_fill - 0.30)
    clarity = media_bonus + cat_bonus + hole_bonus + branch_score + 0.6 * fill_score + 0.6 * conf - 0.03 * cracks_cnt
    return True, "keep", round(float(clarity), 4)


def _render_qa_sheets(
    assets_by_cat: Dict[str, List[Dict[str, Any]]],
    geoms_by_id: Dict[str, Any],
    qa_dir: Path,
    wave: str = "a",
) -> Dict[str, List[str]]:
    """Render 100 silhouettes per PNG contact sheet (#111111 on white at 80px cell fidelity)."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    wave_l = wave.strip().lower()
    pattern = "*_qa_*.png" if wave_l == "a" else f"*_wave_{wave_l}_*.png"
    for old in qa_dir.glob(pattern):
        old.unlink(missing_ok=True)

    out_files: Dict[str, List[str]] = {}
    cols, rows = 10, 10
    per_page = cols * rows
    cell_w, cell_h = 112, 128
    header_h = 42
    pad_x, pad_y = 16, 16

    for cat in ("vessels", "animals", "human", "symbols", "unclassified"):
        items = assets_by_cat.get(cat, [])
        if not items:
            continue
        out_files[cat] = []
        n_pages = math.ceil(len(items) / float(per_page))
        for p_idx in range(n_pages):
            batch = items[p_idx * per_page : (p_idx + 1) * per_page]
            n_rows_used = math.ceil(len(batch) / float(cols))
            img_w = pad_x * 2 + cols * cell_w
            img_h = header_h + pad_y * 2 + n_rows_used * cell_h
            im = Image.new("RGB", (img_w, img_h), (255, 255, 255))
            draw = ImageDraw.Draw(im)
            draw.text(
                (pad_x, 12),
                f"Figma 42:17 Wave {wave_l.upper()} — {cat} (page {p_idx + 1}/{n_pages}, {len(batch)} assets, 80px fidelity, #111111)",
                fill=(17, 24, 39),
            )
            arr = np.array(im, dtype=np.uint8)

            for i, item in enumerate(batch):
                r = i // cols
                c = i % cols
                cx0 = pad_x + c * cell_w
                cy0 = header_h + pad_y + r * cell_h
                box_x = cx0 + (cell_w - 80) // 2
                box_y = cy0 + 8

                # Subtle cell border
                cv2.rectangle(arr, (box_x - 4, box_y - 4), (box_x + 84, box_y + 84), (229, 231, 235), 1)

                geom = geoms_by_id[item["figure_id"]]
                w80 = float(item["w"])
                h80 = float(item["h"])
                ox = box_x + (80.0 - w80) * 0.5
                oy = box_y + (80.0 - h80) * 0.5
                polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
                for poly in polys:
                    ext = np.round(np.array(poly.exterior.coords) + np.array([ox, oy])).astype(np.int32)
                    rings = [ext.reshape(-1, 1, 2)]
                    for h in poly.interiors:
                        hr = np.round(np.array(h.coords) + np.array([ox, oy])).astype(np.int32)
                        rings.append(hr.reshape(-1, 1, 2))
                    cv2.fillPoly(arr, rings, (17, 17, 17))

            im2 = Image.fromarray(arr, mode="RGB")
            draw2 = ImageDraw.Draw(im2)
            for i, item in enumerate(batch):
                r = i // cols
                c = i % cols
                cx0 = pad_x + c * cell_w
                cy0 = header_h + pad_y + r * cell_h
                lbl1 = item["figure_id"][:15]
                lbl2 = f"{item['motif_class'][:13]} ({item['country']})"
                draw2.text((cx0 + 8, cy0 + 93), lbl1, fill=(55, 65, 81))
                draw2.text((cx0 + 8, cy0 + 107), lbl2, fill=(107, 114, 128))

            fname = f"{cat}_qa_{p_idx + 1:02d}.png" if wave_l == "a" else f"{cat}_wave_{wave_l}_{p_idx + 1:02d}.png"
            im2.save(qa_dir / fname)
            out_files[cat].append(f"figma_assets/qa_sheets/{fname}")
    return out_files


def _write_svg_sheets(
    assets_by_cat: Dict[str, List[Dict[str, Any]]],
    svg_dir: Path,
    wave: str,
) -> Dict[str, str]:
    """Write standalone 10-col SVG contact sheets at exact 80px cell geometry."""
    svg_dir.mkdir(parents=True, exist_ok=True)
    for old in svg_dir.glob(f"*_wave_{wave}.svg"):
        old.unlink(missing_ok=True)

    out_files: Dict[str, str] = {}
    cols = 10
    step_x, step_y = 118, 134
    pad = 20

    for cat in ("vessels", "animals", "human", "symbols", "unclassified"):
        items = assets_by_cat.get(cat, [])
        if not items:
            continue
        rows = math.ceil(len(items) / float(cols))
        total_w = 1182
        total_h = 120 + max(0, rows - 1) * step_y + 30
        svg = ET.Element(
            f"{{{SVG_NS}}}svg",
            {
                "version": "1.1",
                "viewBox": f"0 0 {total_w} {total_h}",
                "width": f"{total_w}px",
                "height": f"{total_h}px",
            },
        )
        g_bg = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "background"})
        ET.SubElement(g_bg, f"{{{SVG_NS}}}rect", {"x": "0", "y": "0", "width": str(total_w), "height": str(total_h), "fill": "#FFFFFF"})
        g_vec = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": cat})

        for idx, item in enumerate(items):
            r = idx // cols
            c = idx % cols
            ox = pad + c * step_x + (80.0 - float(item["w"])) * 0.5
            oy = pad + r * step_y + (80.0 - float(item["h"])) * 0.5
            g_item = ET.SubElement(
                g_vec,
                f"{{{SVG_NS}}}g",
                {
                    "id": item["figure_id"],
                    "transform": f"translate({ox:.1f},{oy:.1f})",
                    "data-variant": item["variant_name"],
                },
            )
            ET.SubElement(
                g_item,
                f"{{{SVG_NS}}}path",
                {
                    "id": f"path_{item['figure_id']}",
                    "d": item["d"],
                    "fill": "#111111",
                    "fill-rule": "evenodd",
                    "stroke": "none",
                },
            )
        fname = f"{cat}_wave_{wave}.svg"
        ET.ElementTree(svg).write(svg_dir / fname, encoding="utf-8", xml_declaration=True)
        out_files[cat] = f"figma_assets/svg_sheets/{fname}"
    return out_files


def curate_figma_wave(
    base_dir: Path,
    wave: str = "a",
    unclassified_cap: int = 500,
    phash_hamming_max: int = 6,
    crop_iou_max: float = 0.35,
    recover_silhouettes: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run full curation, artifact pruning, baseline+internal dedup, 80px normalization, and QA sheets."""
    t0 = time.time()
    wave = wave.strip().lower()
    if recover_silhouettes is None:
        recover_silhouettes = wave not in ("a", "b")
    sci_dir = base_dir / "scientific_record"
    figures_path = sci_dir / "figures.jsonl"
    jigsaw_dir = base_dir / "jigsaw_corpus"
    catalog_path = jigsaw_dir / "processed" / "catalog.json"
    ledger_path = base_dir / "figma_sync" / "collection_state_ledger.json"
    out_dir = base_dir / "figma_assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load existing Figma ledger variant names & baseline catalog overlap/phash pool
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    existing_slugs: Set[str] = set()
    for names in (ledger.get("existing_names_by_set") or {}).values():
        existing_slugs.update(str(n) for n in names)

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    baseline_crops_by_source: Dict[str, List[List[int]]] = {}
    baseline_hashes: List[int] = []
    for rec in catalog:
        sid = str(rec.get("source_id") or "")
        bbox = rec.get("raw_bbox_px")
        if sid and isinstance(bbox, list) and len(bbox) == 4:
            baseline_crops_by_source.setdefault(sid, []).append([int(v) for v in bbox])
        mp = jigsaw_dir / str(rec.get("mask_path") or "")
        if mp.is_file():
            m = np.array(Image.open(mp).convert("L"), dtype=np.uint8)
            h0, h1 = compute_phash64_pair(m)
            baseline_hashes.append(h0)
            baseline_hashes.append(h1)

    # Exclude ALL prior curated_wave_*.json and qa_drop_ids_wave_*.json (except self) when wave != 'a'
    prior_ids: Set[str] = set()
    prior_waves_excluded: List[str] = []
    if wave != "a":
        self_curated_stem = f"curated_wave_{wave}"
        for prior_path in sorted(out_dir.glob("curated_wave_*.json")):
            if prior_path.stem == self_curated_stem:
                continue
            prior_waves_excluded.append(prior_path.name)
            wa = json.loads(prior_path.read_text(encoding="utf-8"))
            for a in wa.get("assets", []):
                prior_ids.add(str(a["figure_id"]))
                if a.get("variant_name"):
                    existing_slugs.add(str(a["variant_name"]))
                if a.get("shape_phash"):
                    baseline_hashes.append(int(str(a["shape_phash"]), 16))
                if a.get("shape_phash_mirror"):
                    baseline_hashes.append(int(str(a["shape_phash_mirror"]), 16))
        self_drops_stem = f"qa_drop_ids_wave_{wave}"
        for drops_path in sorted(out_dir.glob("qa_drop_ids_wave_*.json")):
            if drops_path.stem == self_drops_stem:
                continue
            prior_waves_excluded.append(drops_path.name)
            d_ids, _ = _load_drop_spec(drops_path)
            prior_ids.update(d_ids)

    baseline_u64 = np.array(sorted(set(baseline_hashes)), dtype=np.uint64)

    # 2. Scan figures.jsonl, evaluate visual cleanliness & geometry
    rejects: Counter = Counter()
    media_seen: Counter = Counter()
    recovery_counts: Counter = Counter()
    candidates: List[Dict[str, Any]] = []
    geoms_by_id: Dict[str, Any] = {}

    with open(figures_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            fid = str(rec["figure_id"])
            if fid in prior_ids:
                rejects["already_in_prior_wave"] += 1
                continue

            src = rec.get("source_image") or {}
            mtype = str(src.get("media_type") or "").lower()
            media_seen[mtype] += 1
            if mtype not in ("bw_tracing", "svg_vector", "rti_3d"):
                rejects[f"excluded_media:{mtype}"] += 1
                continue

            sid = str(src.get("source_id") or "")
            crop_px = [int(v) for v in (rec.get("crop_px") or [0, 0, 0, 0])]
            if sid in baseline_crops_by_source and any(_bbox_iou(crop_px, b) > crop_iou_max for b in baseline_crops_by_source[sid]):
                rejects["baseline_crop_overlap"] += 1
                continue

            fam = str(rec.get("motif", {}).get("family") or "scene_or_unclassified")
            mclass = str(rec.get("motif", {}).get("motif_class") or "unclassified_motif")
            cat = FAMILY_TO_CATEGORY.get(fam, "unclassified")

            variant_name = _make_variant_name(fid, mclass, str(rec.get("country") or ""), str(rec.get("site") or ""))
            if variant_name in existing_slugs:
                rejects["ledger_slug_exists"] += 1
                continue

            svg_path = base_dir / str(rec.get("svg_path") or "")
            if not svg_path.is_file():
                rejects["missing_svg"] += 1
                continue

            d_raw = _extract_figures_path_d(svg_path)
            if not d_raw:
                rejects["empty_svg_path"] += 1
                continue
            geom_raw = _parse_d_to_geometry(d_raw)
            if geom_raw is None:
                rejects["invalid_raw_geometry"] += 1
                continue

            geom_80, w80, h80, d_80, n_verts, n_polys, n_holes, mask_256, rec_flags = _prepare_80px_candidate(
                geom_raw,
                mclass=mclass,
                recover_silhouettes=recover_silhouettes,
            )
            if geom_80.is_empty:
                rejects["empty_normalized_geometry"] += 1
                continue
            if not d_80:
                rejects["empty_d80"] += 1
                continue

            ok, reason, clarity = _evaluate_candidate(
                rec=rec,
                geom_80=geom_80,
                w80=w80,
                h80=h80,
                n_holes=n_holes,
                n_verts=n_verts,
                n_polys=n_polys,
                mask_256=mask_256,
                category=cat,
            )
            if not ok:
                rejects[reason] += 1
                continue
            if rec_flags.get("speck_recovered"):
                recovery_counts["speck_recovered"] += 1
            if rec_flags.get("adaptive_simplified"):
                recovery_counts["adaptive_simplified"] += 1

            h0, h1 = compute_phash64_pair(mask_256)
            if _min_hamming_vec((h0, h1), baseline_u64) <= phash_hamming_max:
                rejects["baseline_phash_duplicate"] += 1
                continue

            geoms_by_id[fid] = geom_80
            candidates.append(
                {
                    "figure_id": fid,
                    "category": cat,
                    "set_id": TARGET_SETS[cat],
                    "variant_name": variant_name,
                    "description": _make_description(rec),
                    "w": w80,
                    "h": h80,
                    "d": d_80,
                    "fill": "#111111",
                    "fill_rule": "evenodd",
                    "holes_count": n_holes,
                    "vertex_count": n_verts,
                    "subpath_polys": n_polys,
                    "shape_phash": f"{h0:016x}",
                    "shape_phash_mirror": f"{h1:016x}",
                    "_h0": h0,
                    "_h1": h1,
                    "source_id": sid,
                    "source_archive": str(src.get("source_archive") or ""),
                    "media_type": mtype,
                    "motif_family": fam,
                    "motif_class": mclass,
                    "site": str(rec.get("site") or ""),
                    "country": str(rec.get("country") or ""),
                    "core_region": str(rec.get("core_region") or ""),
                    "period": str(rec.get("period") or ""),
                    "period_label": str(rec.get("period_label") or ""),
                    "licence": str(rec.get("licence") or ""),
                    "confidence": float(rec.get("confidence") or 0.0),
                    "clarity_score": clarity,
                    "svg_path": str(rec.get("svg_path") or ""),
                }
            )

    # 3. Rank highest-clarity candidates first and run internal perceptual deduplication (Hamming <= 6)
    candidates.sort(key=lambda c: (1 if c["category"] != "unclassified" else 0, c["clarity_score"], c["confidence"], c["figure_id"]), reverse=True)

    accepted_hashes: List[int] = []
    accepted_u64 = np.empty(0, dtype=np.uint64)
    deduped_by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in TARGET_SETS}

    for idx, cand in enumerate(candidates):
        if len(accepted_hashes) > len(accepted_u64):
            accepted_u64 = np.array(accepted_hashes, dtype=np.uint64)
        # Incremental slice since last rebuild
        tail = accepted_hashes[len(accepted_u64) :]
        dup = False
        h0, h1 = cand["_h0"], cand["_h1"]
        if len(accepted_u64) and _min_hamming_vec((h0, h1), accepted_u64) <= phash_hamming_max:
            dup = True
        elif tail:
            for th in tail:
                if (h0 ^ th).bit_count() <= phash_hamming_max or (h1 ^ th).bit_count() <= phash_hamming_max:
                    dup = True
                    break
        if dup:
            rejects["internal_phash_duplicate"] += 1
            continue

        accepted_hashes.append(h0)
        if h1 != h0:
            accepted_hashes.append(h1)
        if len(accepted_hashes) - len(accepted_u64) >= 128:
            accepted_u64 = np.array(accepted_hashes, dtype=np.uint64)

        cand.pop("_h0", None)
        cand.pop("_h1", None)
        deduped_by_cat[cand["category"]].append(cand)

    # 4. Enforce unclassified cap (top-ranked crisp silhouettes)
    if len(deduped_by_cat["unclassified"]) > unclassified_cap:
        dropped_unc = len(deduped_by_cat["unclassified"]) - unclassified_cap
        deduped_by_cat["unclassified"] = deduped_by_cat["unclassified"][:unclassified_cap]
        rejects["unclassified_cap_trimmed"] += dropped_unc

    final_assets: List[Dict[str, Any]] = []
    for cat in ("symbols", "vessels", "animals", "human", "unclassified"):
        # Deterministic ordering within each category by clarity descending, then figure_id
        items = deduped_by_cat[cat]
        items.sort(key=lambda x: (-x["clarity_score"], x["figure_id"]))
        final_assets.extend(items)

    final_by_cat = {cat: deduped_by_cat[cat] for cat in ("vessels", "animals", "human", "symbols", "unclassified")}
    qa_sheets = _render_qa_sheets(final_by_cat, geoms_by_id, out_dir / "qa_sheets", wave=wave)
    svg_sheets = _write_svg_sheets(final_by_cat, out_dir / "svg_sheets", wave=wave)

    payload = {
        "schema_version": "1.0.0",
        "wave": wave,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_file_key": ledger.get("fileKey", "w0sThYnGJQo1cPrYx7GQR8"),
        "target_section_id": "42:17",
        "target_sets": TARGET_SETS,
        "summary": {
            "total_figures_scanned": sum(media_seen.values()),
            "media_seen": dict(media_seen),
            "baseline_catalog_count": len(catalog),
            "accepted_total": len(final_assets),
            "accepted_by_category": {k: len(v) for k, v in final_by_cat.items()},
            "accepted_by_media": dict(Counter(a["media_type"] for a in final_assets)),
            "accepted_by_country": dict(Counter(a["country"] for a in final_assets)),
            "with_interior_holes": sum(1 for a in final_assets if a["holes_count"] > 0),
            "recover_silhouettes": bool(recover_silhouettes),
            "recovery_counts": dict(recovery_counts),
            "prior_waves_excluded": prior_waves_excluded,
            "reject_reasons": dict(rejects.most_common()),
            "qa_sheets": qa_sheets,
            "svg_sheets": svg_sheets,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "assets": final_assets,
    }

    out_json = out_dir / f"curated_wave_{wave}.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload["summary"]


def _load_drop_spec(drops_path: Path) -> Tuple[Set[str], Dict[str, str]]:
    """Parse drop_ids (and optional reclassifications) from JSON file of list or dict formats."""
    raw = json.loads(drops_path.read_text(encoding="utf-8"))
    drop_ids: Set[str] = set()
    reclass: Dict[str, str] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str) and item.strip():
                drop_ids.add(item.strip())
            elif isinstance(item, dict) and item.get("figure_id"):
                drop_ids.add(str(item["figure_id"]).strip())
    elif isinstance(raw, dict):
        if isinstance(raw.get("drop_ids"), list):
            drop_ids.update(str(x).strip() for x in raw["drop_ids"] if str(x).strip())
        elif isinstance(raw.get("drop_ids"), dict):
            drop_ids.update(str(k).strip() for k in raw["drop_ids"].keys() if str(k).strip())
        for k in ("drops", "dropped_ids", "remove"):
            if isinstance(raw.get(k), list):
                drop_ids.update(str(x).strip() for x in raw[k] if str(x).strip())
        if isinstance(raw.get("reclassify"), dict):
            for fid, cat in raw["reclassify"].items():
                if str(cat) in TARGET_SETS:
                    reclass[str(fid).strip()] = str(cat)
        # Fallback: direct {figure_id: reason} mapping when no explicit list key exists
        if not drop_ids and not reclass:
            for k, v in raw.items():
                if str(k).startswith("hr_") and isinstance(v, (str, dict, bool)):
                    drop_ids.add(str(k).strip())
    return drop_ids, reclass


def apply_qa_drops_to_wave(base_dir: Path, wave: str, drops_path: Path) -> Dict[str, Any]:
    """Strip verifier-flagged figure_ids from curated_wave_<wave>.json and regenerate QA/SVG sheets."""
    out_dir = base_dir / "figma_assets"
    json_path = out_dir / f"curated_wave_{wave.strip().lower()}.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    drop_ids, reclass = _load_drop_spec(drops_path)

    kept: List[Dict[str, Any]] = []
    geoms_by_id: Dict[str, Any] = {}
    by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in TARGET_SETS}
    dropped_count = 0
    reclassified_count = 0

    for item in payload.get("assets", []):
        fid = str(item["figure_id"])
        if fid in drop_ids:
            dropped_count += 1
            continue
        if fid in reclass and reclass[fid] != item["category"]:
            item["category"] = reclass[fid]
            item["set_id"] = TARGET_SETS[reclass[fid]]
            reclassified_count += 1
        # Normalize Figma command spacing: space after command letter, no commas
        item["d"] = re.sub(r"([MLCQZ])(?=[0-9\-])", r"\1 ", str(item["d"]).replace(",", " "))
        # Re-parse normalized 80px geometry from `d` for QA contact sheet rendering
        d_polys = item["d"].replace("M ", "M").replace("L ", "L").replace(" Z", "Z")
        rings_parsed: List[Polygon] = []
        for seg in re.findall(r"M([^MZ]+)Z", d_polys):
            nums = [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", seg)]
            pts = list(zip(nums[0::2], nums[1::2]))
            if len(pts) >= 3:
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty:
                    if p.geom_type == "Polygon":
                        rings_parsed.append(p)
                    elif p.geom_type == "MultiPolygon":
                        rings_parsed.extend(p.geoms)
        # Reassemble shell + holes quickly via containment
        if not rings_parsed:
            continue
        rings_parsed.sort(key=lambda g: g.area, reverse=True)
        n_r = len(rings_parsed)
        depths = [0] * n_r
        parents = [-1] * n_r
        for i in range(n_r):
            pt = rings_parsed[i].representative_point()
            for j in range(i - 1, -1, -1):
                if rings_parsed[j].contains(pt):
                    parents[i] = j
                    depths[i] = depths[j] + 1
                    break
        holes_map: Dict[int, List[Any]] = {i: [] for i in range(n_r) if depths[i] % 2 == 0}
        for i in range(n_r):
            if depths[i] % 2 == 1 and parents[i] in holes_map:
                holes_map[parents[i]].append(list(rings_parsed[i].exterior.coords))
        polys_out = [Polygon(list(rings_parsed[i].exterior.coords), hs) for i, hs in holes_map.items()]
        geom = polys_out[0] if len(polys_out) == 1 else unary_union(polys_out)
        geoms_by_id[fid] = geom
        kept.append(item)
        by_cat[item["category"]].append(item)

    qa_sheets = _render_qa_sheets(by_cat, geoms_by_id, out_dir / "qa_sheets", wave=wave)
    svg_sheets = _write_svg_sheets(by_cat, out_dir / "svg_sheets", wave=wave.strip().lower())

    summary = payload.get("summary", {})
    summary["qa_drops_applied"] = dropped_count
    summary["qa_reclassified"] = reclassified_count
    summary["accepted_total"] = len(kept)
    summary["accepted_by_category"] = {k: len(v) for k, v in by_cat.items()}
    summary["accepted_by_media"] = dict(Counter(a["media_type"] for a in kept))
    summary["accepted_by_country"] = dict(Counter(a["country"] for a in kept))
    summary["with_interior_holes"] = sum(1 for a in kept if a["holes_count"] > 0)
    summary["qa_sheets"] = qa_sheets
    summary["svg_sheets"] = svg_sheets
    payload["summary"] = summary
    payload["assets"] = kept
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate clean 80px vector assets for Figma 42:17.")
    parser.add_argument("--wave", default="a", help="Wave identifier (e.g. a, b)")
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--unclassified-cap", type=int, default=500)
    parser.add_argument("--recover-silhouettes", action="store_true", default=None, help="Enable micro-speck & adaptive simplification recovery (auto-enabled for Wave C+)")
    parser.add_argument("--no-recover-silhouettes", action="store_false", dest="recover_silhouettes")
    parser.add_argument("--apply-drops", type=Path, default=None, help="Apply QA drop_ids JSON to curated_wave_<wave>.json")
    args = parser.parse_args()
    if args.apply_drops is not None:
        summary = apply_qa_drops_to_wave(base_dir=args.base_dir, wave=args.wave, drops_path=args.apply_drops)
    else:
        summary = curate_figma_wave(
            base_dir=args.base_dir,
            wave=args.wave,
            unclassified_cap=args.unclassified_cap,
            recover_silhouettes=args.recover_silhouettes,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
