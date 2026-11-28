#!/usr/bin/env python3
"""Wave 4 — SHFA Complete bw_tracing Exhaustion + Priority rti_3d Harvester.

Harvests into helleristninger/sources/shfa_wave4/:
  1. ALL remaining ~510 clean Nordic bw_tracing plates from shfa_full/catalog_all.jsonl
     (achieving 100% exhaustion of clean Nordic SHFA bw_tracing).
  2. Up to 700 highest-priority non-painted rti_3d plates (prioritizing symbol,
     human/animal hints, and Nämforsen, Östergötland, Uppland, Skåne, Blekinge, NO/DK).

Deduplicates SHA-256, source_id, and download_url against all existing
helleristninger/sources/*/manifest.jsonl, quarantines any detected painted_photo
to quarantine_raw/, respects polite rate limits, and halts cleanly on >20% 403/429.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCES_ROOT = SCRIPT_DIR.parent
CATALOG_PATH = SOURCES_ROOT / "shfa_full" / "catalog_all.jsonl"
RAW_DIR = SCRIPT_DIR / "raw"
QUARANTINE_DIR = SCRIPT_DIR / "quarantine_raw"
MANIFEST_PATH = SCRIPT_DIR / "manifest.jsonl"
STATS_PATH = SCRIPT_DIR / "shfa_wave4_stats.json"

USER_AGENT = (
    "NordicHelleristningerResearchHarvester/2.2 "
    "(open cultural heritage research; jigsaw.iverfinne.no; polite rate-limited)"
)
HTTP_HEADERS = {"User-Agent": USER_AGENT, "Accept": "image/*, */*;q=0.8"}

SYMBOL_HINTS: Set[str] = {
    "footprint", "sun_wheel", "concentric_circle", "cross", "spiral",
    "double_spiral", "triple_spiral", "labyrinth", "axe", "sword", "spear",
    "shield", "dagger", "bow_arrow", "halberd", "weapon", "chariot_wagon",
    "plough", "tree", "handprint", "net_figure", "frame_figure", "lur_horn",
}

HUMAN_ANIMAL_HINTS: Set[str] = {
    "anthropomorph", "human_female", "warrior", "archer", "lur_blower",
    "acrobat_vaulter", "dancer", "rider", "adorant", "bridal_couple",
    "spear_bearer", "axe_bearer", "shield_bearer", "ship_bearer",
    "sword_lifter", "human_procession", "elk_head_staff_bearer",
    "sun_holder", "fishing_scene",
    "elk_moose", "deer", "bear", "horse", "bird", "snake", "fish",
    "cattle", "dog_canine", "wolf", "pig", "goat", "quadruped_animal",
    "animal_procession",
}

PRIORITY_REGION_TOKENS: Tuple[str, ...] = (
    "ådals-liden", "nämforsen", "ångermanland",
    "östergötland", "östra eneby", "himmelstalund", "norrköping", "borg", "kvillinge", "sankt johannes", "tåby", "kuddby", "östra husby",
    "uppland", "uppsala", "boglösa", "litslena", "veckholm", "villberga", "vårfrukyrka", "bred", "enköping",
    "skåne", "simris", "simrishamn", "järrestad", "södra mellby", "kivik", "gladsax", "valleberga", "frännarp",
    "blekinge", "torhamn", "hällaryd", "mörrum", "jämjö",
)

_thread_local = threading.local()


def get_session() -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HTTP_HEADERS)
        _thread_local.session = s
    return s


def load_existing_dedup() -> Tuple[Set[str], Set[str], Set[str]]:
    shas: Set[str] = set()
    sids: Set[str] = set()
    urls: Set[str] = set()
    for mf in sorted(SOURCES_ROOT.glob("*/manifest.jsonl")):
        if mf.parent == SCRIPT_DIR:
            continue
        with open(mf, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("sha256"):
                    shas.add(str(rec["sha256"]).lower())
                if rec.get("source_id"):
                    sids.add(str(rec["source_id"]))
                if rec.get("download_url"):
                    urls.add(str(rec["download_url"]))
    return shas, sids, urls


def select_wave4_candidates(
    existing_sids: Set[str],
    existing_urls: Set[str],
    rti_cap: int = 700,
) -> Tuple[List[Dict[str, Any]], int, int]:
    bw_pool: List[Dict[str, Any]] = []
    rti_pool: List[Dict[str, Any]] = []

    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("is_painted_tagged"):
                continue
            if r.get("country") == "NON_NORDIC":
                continue
            url = r.get("download_url") or ""
            sid = r.get("source_id") or ""
            if not url or not sid or sid in existing_sids or url in existing_urls:
                continue
            mt = r.get("media_type")
            if mt == "bw_tracing":
                bw_pool.append(r)
            elif mt == "rti_3d":
                rti_pool.append(r)

    def rti_rank(r: Dict[str, Any]) -> Tuple[int, int, int, int, int, int]:
        hints = set(r.get("motif_hints") or [])
        n_sym = len(hints & SYMBOL_HINTS)
        n_ha = len(hints & HUMAN_ANIMAL_HINTS)
        is_no_dk = 1 if r.get("country") in ("NO", "DK") else 0
        loc_blob = f"{r.get('parish') or ''} {r.get('region') or ''} {r.get('province') or ''} {r.get('site') or ''}".lower()
        is_prio_reg = 1 if (is_no_dk or any(tok in loc_blob for tok in PRIORITY_REGION_TOKENS)) else 0
        # Prefer pure 3D/laser/SfM visualizations over photo-derived SfM
        doc_rank = {943: 4, 959: 4, 958: 3, 954: 2, 957: 1, 956: 1}.get(r.get("documentation_type_id") or 0, 0)
        has_coords = 1 if r.get("coordinates") else 0
        return (1 if n_sym > 0 else 0, n_sym, 1 if n_ha > 0 else 0, is_prio_reg, doc_rank, has_coords + min(n_ha, 4))

    rti_pool.sort(key=rti_rank, reverse=True)
    rti_selected = rti_pool[:rti_cap]
    combined = bw_pool + rti_selected
    print(
        f"Wave 4 selection: bw_tracing={len(bw_pool)} (ALL remaining), "
        f"rti_3d={len(rti_selected)}/{len(rti_pool)} (total={len(combined)})"
    )
    return combined, len(bw_pool), len(rti_selected)


def inspect_image_bytes(raw_bytes: bytes, media_type: str, doc_type_id: Optional[int]) -> Tuple[str, int, int, str]:
    if len(raw_bytes) < 2048:
        return "reject", 0, 0, "file_too_small"
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            if w < 250 or h < 180:
                return "reject", w, h, f"too_small_{w}x{h}"
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                small = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                small = im.convert("RGB")
            small.thumbnail((512, 512))
            arr = np.asarray(small, dtype=np.float32)
    except Exception as exc:
        return "reject", 0, 0, f"corrupt:{exc}"

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)

    # Check painted rock on bw_tracing or photo-derived rti_3d (never 943/959/958 3D colormaps)
    if media_type == "bw_tracing" or doc_type_id in (956, 957, 954):
        red_paint = (r > 115) & ((r - np.maximum(g, b)) > 45)
        rock_bg = (lum > 35) & (lum < 175) & (sat < 35)
        if float(np.mean(red_paint)) > 0.008 and float(np.mean(rock_bg)) > 0.28:
            return "painted_photo", w, h, "painted_photo_detected"

    if media_type == "bw_tracing":
        p99 = float(np.percentile(lum, 99))
        p01 = float(np.percentile(lum, 1))
        span = float(np.max(lum) - np.min(lum))
        if (p99 - p01) < 35 and span < 60:
            return "reject", w, h, f"flat_contrast({p99-p01:.0f})"

    return media_type, w, h, "ok"


def ext_from_response(resp: requests.Response, url: str) -> str:
    ct = (resp.headers.get("content-type") or "").lower().split(";")[0].strip()
    if ct == "image/png":
        return ".png"
    if ct == "image/webp":
        return ".webp"
    if ct in ("image/tiff", "image/tif"):
        return ".tif"
    if ct == "image/jpeg":
        return ".jpg"
    ext = Path(urlparse(url).path).suffix.lower()
    return ext if ext in (".jpg", ".jpeg", ".png", ".webp", ".tif") else ".jpg"


def main() -> None:
    t0 = time.time()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

    existing_shas, existing_sids, existing_urls = load_existing_dedup()
    print(f"Loaded existing dedup index: {len(existing_shas)} sha256, {len(existing_sids)} source_ids")

    candidates, bw_target, rti_target = select_wave4_candidates(existing_sids, existing_urls, rti_cap=700)

    lock = threading.Lock()
    seen_shas = set(existing_shas)
    manifest_recs: List[Dict[str, Any]] = []
    stats: Counter = Counter()
    stop_event = threading.Event()

    def fetch_one(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if stop_event.is_set():
            return None
        url = rec["download_url"]
        sess = get_session()
        resp = None
        for attempt in range(3):
            if stop_event.is_set():
                return None
            time.sleep(0.03)
            try:
                r = sess.get(url, timeout=45, allow_redirects=True)
                with lock:
                    stats["http_requests"] += 1
                    if r.status_code in (403, 429):
                        stats[f"http_{r.status_code}"] += 1
                        blocked = stats["http_403"] + stats["http_429"]
                        if stats["http_requests"] >= 25 and (blocked / stats["http_requests"]) > 0.20:
                            stop_event.set()
                            print(f"ABORTING cleanly: >20% blocked ({blocked}/{stats['http_requests']})")
                            return None
                if r.status_code == 200:
                    resp = r
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                with lock:
                    stats[f"http_other_{r.status_code}"] += 1
                return None
            except requests.RequestException:
                time.sleep(1.5 * (attempt + 1))

        if resp is None or not resp.content:
            with lock:
                stats["download_failed"] += 1
            return None

        raw_bytes = resp.content
        sha = hashlib.sha256(raw_bytes).hexdigest()
        with lock:
            if sha in seen_shas:
                stats["sha256_duplicate_skipped"] += 1
                return None
            seen_shas.add(sha)

        kind, w, h, note = inspect_image_bytes(raw_bytes, rec["media_type"], rec.get("documentation_type_id"))
        if kind == "reject":
            with lock:
                stats[f"rejected_{note.split('(')[0]}"] += 1
            return None

        ext = ext_from_response(resp, url)
        fname = f"{rec['source_id']}_{sha[:8]}{ext}"
        out = dict(rec)
        out["sha256"] = sha
        out["width_px"] = w
        out["height_px"] = h

        if kind == "painted_photo":
            (QUARANTINE_DIR / fname).write_bytes(raw_bytes)
            out["media_type"] = "painted_photo"
            out["raw_path"] = f"sources/shfa_wave4/quarantine_raw/{fname}"
            out["quarantined"] = True
            out["quarantine_reason"] = "painted_photo: modern paint detected — NEVER trace"
            out["traceable"] = False
            with lock:
                stats["quarantined_painted"] += 1
            return out

        (RAW_DIR / fname).write_bytes(raw_bytes)
        out["media_type"] = kind
        out["raw_path"] = f"sources/shfa_wave4/raw/{fname}"
        out["quarantined"] = False
        out["quarantine_reason"] = None
        out["traceable"] = True
        out["title"] = f"{rec.get('site') or rec.get('raa_id') or rec['source_id']} — {rec.get('documentation_type_en') or kind}" + (f" ({rec['year']})" if rec.get("year") else "")
        out["description"] = (
            f"SHFA {rec.get('documentation_type_en') or kind} ({rec.get('documentation_type_sv') or ''}) "
            f"from {rec.get('site')} ({rec.get('region')}, {rec.get('country')}). "
            f"RAÄ: {rec.get('raa_id') or 'n/a'}, L-nr: {rec.get('lamning_id') or 'n/a'}."
        )
        with lock:
            stats["downloaded_ok"] += 1
            if stats["downloaded_ok"] % 200 == 0:
                print(f"  Downloaded {stats['downloaded_ok']} SHFA Wave 4 plates...")
        return out

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch_one, c) for c in candidates]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                manifest_recs.append(res)

    manifest_recs.sort(key=lambda r: r["source_id"])
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        for r in manifest_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sym_cnt = sum(1 for r in manifest_recs if r.get("traceable") and (set(r.get("motif_hints") or []) & SYMBOL_HINTS))
    ha_cnt = sum(1 for r in manifest_recs if r.get("traceable") and (set(r.get("motif_hints") or []) & HUMAN_ANIMAL_HINTS))
    summary = {
        "candidates_selected": len(candidates),
        "bw_tracing_selected": bw_target,
        "rti_3d_selected": rti_target,
        "aborted_rate_limit": stop_event.is_set(),
        "manifest_total": len(manifest_recs),
        "manifest_traceable": sum(1 for r in manifest_recs if r.get("traceable")),
        "manifest_quarantined": sum(1 for r in manifest_recs if r.get("quarantined")),
        "by_media_type": dict(Counter(r.get("media_type") for r in manifest_recs)),
        "by_doc_type": dict(Counter(r.get("documentation_type_sv") for r in manifest_recs)),
        "by_country": dict(Counter(r.get("country") for r in manifest_recs)),
        "symbol_tagged_traceable": sym_cnt,
        "human_animal_tagged_traceable": ha_cnt,
        "with_epsg4326_coords": sum(1 for r in manifest_recs if isinstance(r.get("coordinates"), dict) and r["coordinates"].get("lat") is not None),
        "top_25_parishes": dict(Counter(r.get("parish") or r.get("region") for r in manifest_recs).most_common(25)),
        "download_stats": dict(stats),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    STATS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SHFA Wave 4 complete:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
