#!/usr/bin/env python3
"""Track B1 — SHFA bw_tracing Wave 3 Harvester.

Harvests 1,200–2,000+ previously undownloaded B&W tracing/drawing/graphic plates
(`Kalkering (Plast)`, `Kalkering (Papper)`, `Ritning`, `Grafik`) from
helleristninger/sources/shfa_full/catalog_all.jsonl into
helleristninger/sources/shfa_bw_wave3/ (manifest.jsonl + raw/).

Prioritization:
  1. Symbol-tagged plates (footprints, sun wheels, spirals, axes/weapons, chariots, ploughs, trees, handprints, etc.)
  2. Human & animal-tagged plates
  3. Priority regions (Nämforsen, Östergötland, Uppland, Skåne, Blekinge, diverse Tanum/Bohuslän)
  4. Remaining clean undownloaded bw_tracing plates up to target_count (2,100)

Enforces SHA-256 deduplication against all existing manifests, quarantines any
detected painted_photo into quarantine_raw/, respects polite rate limits, and
halts cleanly if >20% of responses are HTTP 403/429.
"""

from __future__ import annotations

import glob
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
STATS_PATH = SCRIPT_DIR / "shfa_bw_wave3_stats.json"

USER_AGENT = (
    "NordicHelleristningerResearchHarvester/2.1 "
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

PRIORITY_PARISH_TOKENS: Tuple[str, ...] = (
    "ådals-liden", "nämforsen",
    "östra eneby", "borg", "kvillinge", "sankt johannes", "tåby", "kuddby", "östra husby",
    "boglösa", "litslena", "veckholm", "villberga", "vårfrukyrka", "bred", "enköping",
    "simris", "simrishamn", "järrestad", "södra mellby", "gladsax", "valleberga", "frännarp",
    "torhamn", "hällaryd", "mörrum", "jämjö",
    "tanum", "kville", "tossene", "brastad", "askum", "skee", "svenneby",
    "bottna", "bro", "foss", "lyse", "svarteborg", "hogdal", "bäve",
)

NOISY_COLLECTIONS = ("kjellén", "kjellen", "burenhult", "baltzer", "mandelgren", "holmberg", "brunius")

_thread_local = threading.local()


def get_session() -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HTTP_HEADERS)
        _thread_local.session = s
    return s


def load_existing_dedup() -> Tuple[Set[str], Set[str], Set[str], List[Dict[str, Any]]]:
    shas: Set[str] = set()
    sids: Set[str] = set()
    urls: Set[str] = set()
    own_recs: List[Dict[str, Any]] = []
    for mf in sorted(SOURCES_ROOT.glob("*/manifest.jsonl")):
        is_own = (mf.parent == SCRIPT_DIR)
        with open(mf, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if is_own:
                    own_recs.append(rec)
                if rec.get("sha256"):
                    shas.add(str(rec["sha256"]).lower())
                if rec.get("source_id"):
                    sids.add(str(rec["source_id"]))
                if rec.get("download_url"):
                    urls.add(str(rec["download_url"]))
    return shas, sids, urls, own_recs


def select_wave3_candidates(
    existing_sids: Set[str],
    existing_urls: Set[str],
    target_count: int = 2100,
) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("media_type") != "bw_tracing":
                continue
            if r.get("is_painted_tagged"):
                continue
            if r.get("country") == "NON_NORDIC":
                continue
            url = r.get("download_url") or ""
            sid = r.get("source_id") or ""
            if not url or not sid or sid in existing_sids or url in existing_urls:
                continue
            w = r.get("width_px") or 1000
            h = r.get("height_px") or 1000
            if w < 350 or h < 250:
                continue
            pool.append(r)

    def rank_key(r: Dict[str, Any]) -> Tuple[int, int, int, int, int, int]:
        hints = set(r.get("motif_hints") or [])
        n_sym = len(hints & SYMBOL_HINTS)
        n_ha = len(hints & HUMAN_ANIMAL_HINTS)
        has_sym = 1 if n_sym > 0 else 0
        has_ha = 1 if n_ha > 0 else 0

        loc_blob = f"{r.get('parish') or ''} {r.get('region') or ''} {r.get('site') or ''}".lower()
        is_prio_region = 1 if any(tok in loc_blob for tok in PRIORITY_PARISH_TOKENS) else 0

        coll_author = f"{r.get('collection') or ''} {r.get('author') or ''}".lower()
        is_clean_coll = 0 if any(bad in coll_author for bad in NOISY_COLLECTIONS) else 1

        # Prefer Kalkering (Plast) / Grafik / Kalkering (Papper) / Ritning
        doc_rank = {944: 3, 946: 3, 955: 2, 951: 1}.get(r.get("documentation_type_id") or 0, 0)
        has_coords = 1 if r.get("coordinates") else 0
        return (is_clean_coll, has_sym, n_sym, has_ha, is_prio_region, doc_rank + has_coords + min(n_ha, 4))

    pool.sort(key=rank_key, reverse=True)
    selected = pool[:target_count]
    print(
        f"Pool={len(pool)}, selected={len(selected)} "
        f"(symbol_tagged={sum(1 for r in selected if set(r.get('motif_hints') or []) & SYMBOL_HINTS)}, "
        f"human_animal_tagged={sum(1 for r in selected if set(r.get('motif_hints') or []) & HUMAN_ANIMAL_HINTS)})"
    )
    return selected


def inspect_bw_bytes(raw_bytes: bytes) -> Tuple[str, int, int, str]:
    if len(raw_bytes) < 2048:
        return "reject", 0, 0, "file_too_small"
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            if w < 300 or h < 200:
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
    red_paint = (r > 115) & ((r - np.maximum(g, b)) > 45)
    rock_bg = (lum > 35) & (lum < 175) & (sat < 35)
    if float(np.mean(red_paint)) > 0.008 and float(np.mean(rock_bg)) > 0.28:
        return "painted_photo", w, h, "painted_photo_detected"

    p99 = float(np.percentile(lum, 99))
    p01 = float(np.percentile(lum, 1))
    span = float(np.max(lum) - np.min(lum))
    if (p99 - p01) < 35 and span < 60:
        return "reject", w, h, f"flat_contrast({p99-p01:.0f})"
    return "bw_tracing", w, h, "ok"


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

    existing_shas, existing_sids, existing_urls, own_recs = load_existing_dedup()
    print(f"Loaded existing dedup index: {len(existing_shas)} sha256, {len(existing_sids)} source_ids (own resume: {len(own_recs)})")

    need_more = max(0, 2100 - len(own_recs))
    candidates = select_wave3_candidates(existing_sids, existing_urls, target_count=need_more) if need_more > 0 else []

    lock = threading.Lock()
    seen_shas = set(existing_shas)
    manifest_recs: List[Dict[str, Any]] = list(own_recs)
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

        kind, w, h, note = inspect_bw_bytes(raw_bytes)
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
            out["raw_path"] = f"sources/shfa_bw_wave3/quarantine_raw/{fname}"
            out["quarantined"] = True
            out["quarantine_reason"] = "painted_photo: modern paint detected — NEVER trace"
            out["traceable"] = False
            with lock:
                stats["quarantined_painted"] += 1
            return out

        (RAW_DIR / fname).write_bytes(raw_bytes)
        out["media_type"] = "bw_tracing"
        out["raw_path"] = f"sources/shfa_bw_wave3/raw/{fname}"
        out["quarantined"] = False
        out["quarantine_reason"] = None
        out["traceable"] = True
        out["title"] = f"{rec.get('site') or rec.get('raa_id') or rec['source_id']} — {rec.get('documentation_type_en') or 'Tracing'}" + (f" ({rec['year']})" if rec.get("year") else "")
        out["description"] = (
            f"SHFA {rec.get('documentation_type_en') or 'bw_tracing'} ({rec.get('documentation_type_sv') or ''}) "
            f"from {rec.get('site')} ({rec.get('region')}, {rec.get('country')}). "
            f"RAÄ: {rec.get('raa_id') or 'n/a'}, L-nr: {rec.get('lamning_id') or 'n/a'}."
        )
        with lock:
            stats["downloaded_ok"] += 1
            if stats["downloaded_ok"] % 200 == 0:
                print(f"  Downloaded {stats['downloaded_ok']} SHFA Wave 3 bw_tracing plates...")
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
        "aborted_rate_limit": stop_event.is_set(),
        "manifest_total": len(manifest_recs),
        "manifest_traceable": sum(1 for r in manifest_recs if r.get("traceable")),
        "manifest_quarantined": sum(1 for r in manifest_recs if r.get("quarantined")),
        "symbol_tagged_traceable": sym_cnt,
        "human_animal_tagged_traceable": ha_cnt,
        "with_epsg4326_coords": sum(1 for r in manifest_recs if isinstance(r.get("coordinates"), dict) and r["coordinates"].get("lat") is not None),
        "by_country": dict(Counter(r.get("country") for r in manifest_recs)),
        "by_doc_type": dict(Counter(r.get("documentation_type_sv") for r in manifest_recs)),
        "top_25_parishes": dict(Counter(r.get("parish") or r.get("region") for r in manifest_recs).most_common(25)),
        "download_stats": dict(stats),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    STATS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SHFA Wave 3 complete:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
