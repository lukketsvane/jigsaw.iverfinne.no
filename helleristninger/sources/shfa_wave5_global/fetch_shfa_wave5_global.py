#!/usr/bin/env python3
"""Wave 5 (Ring 1B) — Exhaust 100% of Remaining SHFA Catalog (Nordic + International).

Harvests ALL remaining traceable non-painted plates from
helleristninger/sources/shfa_full/catalog_all.jsonl into
helleristninger/sources/shfa_wave5_global/:
  - Remaining Nordic rubbing_frottage (~698), rti_3d (~4), bw_tracing (~3)
  - All 36 international (NON_NORDIC) traceable plates: Valcamonica (IT),
    Brú na Bóinne / Newgrange (IE), and Cáceres / Extremadura / Sierra Morena (ES),
    mapped cleanly to ISO-2 country codes (IT, IE, ES) without fabricating coords.

Deduplicates SHA-256, source_id, and download_url against ALL existing manifests,
quarantines any detected painted_photo into quarantine_raw/, respects polite rate
limits, and halts cleanly on >20% HTTP 403/429.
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
STATS_PATH = SCRIPT_DIR / "shfa_wave5_global_stats.json"

USER_AGENT = (
    "NordicHelleristningerResearchHarvester/2.4 "
    "(open cultural heritage research; jigsaw.iverfinne.no; polite rate-limited)"
)
HTTP_HEADERS = {"User-Agent": USER_AGENT, "Accept": "image/*, */*;q=0.8"}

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


def map_international_geo(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize NON_NORDIC SHFA sites to verified ISO-2 country & region labels."""
    out = dict(rec)
    if out.get("country") != "NON_NORDIC":
        return out
    blob = f"{out.get('site') or ''} {out.get('placename') or ''}".lower()
    if any(k in blob for k in ("valcamonica", "luine", "cemmo", "campanine", "bagnolo")):
        out["country"] = "IT"
        out["region"] = "Alpine Europe — Valcamonica (Italy)"
        out["period"] = "unknown"
    elif any(k in blob for k in ("newgrange", "boyne valley")):
        out["country"] = "IE"
        out["region"] = "Atlantic Europe — Brú na Bóinne / Newgrange (Ireland)"
        out["period"] = "unknown"
    else:
        out["country"] = "ES"
        out["region"] = "Iberian Peninsula — Extremadura / Sierra Morena (Spain)"
        out["period"] = "unknown"
    return out


def select_remaining_candidates(
    existing_sids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("is_painted_tagged"):
                continue
            if r.get("media_type") not in ("bw_tracing", "rubbing_frottage", "rti_3d"):
                continue
            url = r.get("download_url") or ""
            sid = r.get("source_id") or ""
            if not url or not sid or sid in existing_sids or url in existing_urls:
                continue
            candidates.append(map_international_geo(r))
    print(f"Selected ALL remaining SHFA traceable candidates: {len(candidates)}")
    return candidates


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

    if media_type in ("bw_tracing", "rubbing_frottage") or doc_type_id in (956, 957, 954):
        red_paint = (r > 115) & ((r - np.maximum(g, b)) > 45)
        rock_bg = (lum > 35) & (lum < 175) & (sat < 35)
        if float(np.mean(red_paint)) > 0.008 and float(np.mean(rock_bg)) > 0.28:
            return "painted_photo", w, h, "painted_photo_detected"

    if media_type in ("bw_tracing", "rubbing_frottage"):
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

    candidates = select_remaining_candidates(existing_sids, existing_urls)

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
            out["raw_path"] = f"sources/shfa_wave5_global/quarantine_raw/{fname}"
            out["quarantined"] = True
            out["quarantine_reason"] = "painted_photo: modern paint detected — NEVER trace"
            out["traceable"] = False
            with lock:
                stats["quarantined_painted"] += 1
            return out

        (RAW_DIR / fname).write_bytes(raw_bytes)
        out["media_type"] = kind
        out["raw_path"] = f"sources/shfa_wave5_global/raw/{fname}"
        out["quarantined"] = False
        out["quarantine_reason"] = None
        out["traceable"] = True
        out["title"] = f"{rec.get('site') or rec.get('raa_id') or rec['source_id']} — {rec.get('documentation_type_en') or kind}" + (f" ({rec['year']})" if rec.get("year") else "")
        out["description"] = (
            f"SHFA {rec.get('documentation_type_en') or kind} ({rec.get('documentation_type_sv') or ''}) "
            f"from {rec.get('site')} ({rec.get('region')}, {out['country']}). "
            f"RAÄ: {rec.get('raa_id') or 'n/a'}, L-nr: {rec.get('lamning_id') or 'n/a'}."
        )
        with lock:
            stats["downloaded_ok"] += 1
            if stats["downloaded_ok"] % 200 == 0:
                print(f"  Downloaded {stats['downloaded_ok']} SHFA Wave 5 plates...")
        return out

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch_one, c) for c in candidates]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                manifest_recs.append(res)

    # Final dedup pass against any concurrently created manifests
    latest_shas, latest_sids, _ = load_existing_dedup()
    final_recs: List[Dict[str, Any]] = []
    concurrent_dups = 0
    for r in sorted(manifest_recs, key=lambda x: x["source_id"]):
        if r["sha256"] in latest_shas or r["source_id"] in latest_sids:
            concurrent_dups += 1
            p = SOURCES_ROOT.parent / r["raw_path"]
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
            continue
        final_recs.append(r)

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        for r in final_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "candidates_selected": len(candidates),
        "aborted_rate_limit": stop_event.is_set(),
        "concurrent_dups_pruned": concurrent_dups,
        "manifest_total": len(final_recs),
        "manifest_traceable": sum(1 for r in final_recs if r.get("traceable")),
        "manifest_quarantined": sum(1 for r in final_recs if r.get("quarantined")),
        "by_media_type": dict(Counter(r.get("media_type") for r in final_recs)),
        "by_country": dict(Counter(r.get("country") for r in final_recs)),
        "by_doc_type": dict(Counter(r.get("documentation_type_sv") for r in final_recs)),
        "with_epsg4326_coords": sum(1 for r in final_recs if isinstance(r.get("coordinates"), dict) and r["coordinates"].get("lat") is not None),
        "download_stats": dict(stats),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    STATS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SHFA Wave 5 Global complete:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
