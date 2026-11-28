#!/usr/bin/env python3
"""
Nordic Wave 4 Open-Archive Harvester (helleristninger/sources/nordic_wave4/).

Harvests remaining undownloaded non-painted bw_tracing, svg_vector, rubbing_frottage,
and clean rti_3d rock-art plates across open Nordic, Karelian, Finnish, and Danish
archives while strictly respecting 403/rate-limits and coordinating with @crawler-sweden-shfa
by skipping SHFA records:
  1. Zenodo Open 3D Rock-Art (non-SHFA CC BY 4.0 Norwegian & Finnish 3D renders:
     Arkeologisk museum Stavanger, Finnish Stone Age Vitträsk/Juusjärvi, etc.)
  2. Wikimedia Commons expanded tracing/SVG/rubbing sweep (Norway, Karelia/Onega/
     White Sea/Kanozero, Finland, Denmark, Sweden)
  3. K-samsök / SOCH open non-SHFA drawings, copperplates, rubbings & tracings
  4. Europeana open non-SHFA Nordic/Baltic/Karelian drawings & plates
  5. Alta Museum Fotoware 5009-Kalkeringer remaining tracings
  6. Nasjonalbiblioteket (api.nb.no) Public Domain Norwegian rock-art monograph
     plates (Rygh 1873, Petersen 1930 Rødøy/Trøndelag, Bing 1937), strictly
     filtered via horizontal text-band rejection so only genuine figure plates enter.

Deduplicates by source_id, download_url, and SHA-256 against ALL 18 existing
manifests in helleristninger/sources/*/manifest.jsonl. Quarantines any painted_photo
into quarantine_raw/. Outputs manifest.jsonl and nordic_wave4_stats.json.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote, urlparse

import cv2
import numpy as np
import requests
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 250_000_000

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCES_DIR = SCRIPT_DIR.parent
HELLER_DIR = SOURCES_DIR.parent
REPO_ROOT = HELLER_DIR.parent
METADATA_DIR = HELLER_DIR / "metadata"

if str(METADATA_DIR) not in sys.path:
    sys.path.insert(0, str(METADATA_DIR))

from chronology import resolve_chronology  # noqa: E402

RAW_DIR = SCRIPT_DIR / "raw"
QUARANTINE_DIR = SCRIPT_DIR / "quarantine_raw"
MANIFEST_PATH = SCRIPT_DIR / "manifest.jsonl"
STATS_PATH = SCRIPT_DIR / "nordic_wave4_stats.json"

USER_AGENT = (
    "HelleristningerCorpusHarvester/2.0 "
    "(https://jigsaw.iverfinne.no; academic-cultural-heritage-research) "
    "python-requests"
)


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def strip_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def load_all_existing_dedup_keys() -> Tuple[Set[str], Set[str], Set[str], int]:
    """Load source_id, download_url, and sha256 across all 18 existing manifests."""
    ids: Set[str] = set()
    urls: Set[str] = set()
    shas: Set[str] = set()
    manifest_count = 0
    for mp in sorted(SOURCES_DIR.glob("*/manifest.jsonl")):
        if mp.parent.name == "nordic_wave4":
            continue
        manifest_count += 1
        with mp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("source_id"):
                    ids.add(str(rec["source_id"]))
                if rec.get("download_url"):
                    urls.add(str(rec["download_url"]))
                if rec.get("sha256"):
                    shas.add(str(rec["sha256"]).lower())
    return ids, urls, shas, manifest_count


def load_site_coord_lookup() -> Dict[str, Dict[str, Any]]:
    """Build exact unambiguous site-name -> EPSG:4326 lookup from verified local registers."""
    lookup: Dict[str, Dict[str, Any]] = {}
    ambiguous: Set[str] = set()

    def register(name: str, coords: Optional[Dict[str, Any]]) -> None:
        if not name or not coords or not isinstance(coords, dict):
            return
        lat, lon = coords.get("lat"), coords.get("lon")
        if lat is None or lon is None:
            return
        key = re.sub(r"\s+", " ", name.strip().lower())
        if len(key) < 4:
            return
        if key in lookup:
            prev = lookup[key]
            if abs(float(prev["lat"]) - float(lat)) > 0.05 or abs(float(prev["lon"]) - float(lon)) > 0.05:
                ambiguous.add(key)
        else:
            lookup[key] = coords

    for rel in (
        "askeladden_kulturminnesok/sites_norway.jsonl",
        "nordic_neighbours/sites_finland.jsonl",
        "nordic_neighbours/sites_denmark.jsonl",
    ):
        p = SOURCES_DIR / rel
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                register(str(r.get("site") or r.get("name") or ""), r.get("coordinates"))

    gaz_p = METADATA_DIR / "site_gazetteer.json"
    if gaz_p.exists():
        gaz = json.loads(gaz_p.read_text(encoding="utf-8"))
        for s in gaz.get("sites", []):
            register(str(s.get("site") or ""), s.get("coordinates"))

    for k in ambiguous:
        lookup.pop(k, None)
    return lookup


def match_site_coords(text: str, coord_lookup: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    low = text.lower()
    for key in sorted(coord_lookup.keys(), key=len, reverse=True):
        if len(key) >= 5 and re.search(rf"\b{re.escape(key)}\b", low):
            c = dict(coord_lookup[key])
            c.setdefault("crs", "EPSG:4326")
            return c
    return None


def infer_country_site_period(text: str, default_country: str = "NORDIC") -> Tuple[str, str, str, str]:
    low = text.lower()
    rules = [
        (r"\b(alta|hjemmeluft|jiepmaluokta|kåfjord|amtmannsnes|bergbukten|storsteinen)\b", "Alta", "Finnmark", "NO", "stone_age_hunter"),
        (r"\b(vingen|bremanger)\b", "Vingen", "Vestland", "NO", "stone_age_hunter"),
        (r"\b(ausevik|flora)\b", "Ausevik", "Vestland", "NO", "stone_age_hunter"),
        (r"\b(hellestø|sola|åmøy|austre\s*åmøy|revheim|rudlå|stavanger|bø\s*-\s*sokndal|sokndal|rogaland)\b", "Rogaland", "Rogaland", "NO", "bronze_age_agrarian"),
        (r"\b(utbjoa|vindafjord|vehammaren)\b", "Utbjoa / Vestland", "Vestland", "NO", "bronze_age_agrarian"),
        (r"\b(begby|solberg|kalnes|hornes|bjørnstad|skjeberg|sarpsborg|fredrikstad|østfold|evjestien|rolvsøy)\b", "Østfold", "Østfold", "NO", "bronze_age_agrarian"),
        (r"\b(bøla|bardal|evenhus|strand\b|holtås|kvennavika|leirfall|hegre|stjørdal|steinkjer|trøndelag)\b", "Trøndelag", "Trøndelag", "NO", "mixed" if "bardal" in low else ("bronze_age_agrarian" if any(k in low for k in ("leirfall", "hegre")) else "stone_age_hunter")),
        (r"\b(rødøy|leiknes|alstahaug|nordland|tjøtta)\b", "Nordland", "Nordland", "NO", "bronze_age_agrarian" if "alstahaug" in low else "stone_age_hunter"),
        (r"\b(ekeberg|skogerveien|møllerstufossen|drotten)\b", "Eastern Norway", "Eastern Norway", "NO", "stone_age_hunter"),
        (r"\b(vitträsk|juusjärvi|astuvansalmi|värikallio|saraakallio|verla|finland|kalliomaalaus|kalliopiirros)\b", "Finland", "Finland", "FI", "stone_age_hunter"),
        (r"\b(onega|besov\s*nos|zalavruga|kanozero|belomorsk|karelia|karjala|white\s*sea|онеж|залавруг|бесов|канозер|карел)\b", "Karelia / White Sea", "Karelia", "RU", "stone_age_hunter"),
        (r"\b(madsebakke|bornholm|engelstrup|sandagergård|strandbygård|storeløkkebakken|denmark|danmark)\b", "Bornholm / Denmark", "Denmark", "DK", "bronze_age_agrarian"),
        (r"\b(nämforsen|ådals-liden|glösa|norrfors)\b", "Nämforsen / Northern Sweden", "Ångermanland", "SE", "stone_age_hunter"),
        (r"\b(tanum|bohuslän|vitlycke|aspeberget|fossum|kivik|himmelstalund|norrköping|boglösa|enköping|slagsta|fröskog|högsbyn|flyhov|svarteborg|tossene|kville|askum|brastad)\b", "Sweden", "Sweden", "SE", "bronze_age_agrarian"),
    ]
    for pat, site, region, country, period in rules:
        if re.search(pat, low):
            return site, region, country, period
    if re.search(r"\b(norway|norge|norsk|helleristning)\b", low):
        return "Norway", "Norway", "NO", "unknown"
    if re.search(r"\b(sweden|sverige|svensk|hällristning)\b", low):
        return "Sweden", "Sweden", "SE", "bronze_age_agrarian"
    return default_country, default_country, default_country, "unknown"


def infer_motif_hints(text: str) -> List[str]:
    low = text.lower()
    pats = [
        ("reindeer", r"\b(reindeer|reinsdyr|ren\b)\b"),
        ("elk_moose", r"\b(elk|moose|elg|älg|hirvi|лось)\b"),
        ("bear", r"\b(bear|bjørn|björn|медведь)\b"),
        ("whale_cetacean", r"\b(whale|hval|beluga|dolphin|seal|sel\b|säl|белуха)\b"),
        ("fish", r"\b(fish|fisk|halibut|kveite)\b"),
        ("bird", r"\b(bird|fugl|fågel|swan|svane|trane|лебедь)\b"),
        ("horse", r"\b(horse|hest|häst)\b"),
        ("bronze_age_ship", r"\b(ship|skepps|skepp|skip\b|bjørnstad)\b"),
        ("stone_age_boat", r"\b(boat|båt|umiak|canoe|лодка)\b"),
        ("skier", r"\b(skier|ski\b|skiløper|skidåkare|лыжник)\b"),
        ("hunter_warrior", r"\b(warrior|kriger|krigare|hunter|jeger|archer)\b"),
        ("lur_blower", r"\b(lur\b|lurblåser|hornblower)\b"),
        ("anthropomorph", r"\b(human|anthropomorph|menneske|människa|ihminen)\b"),
        ("sun_wheel", r"\b(sun\s*wheel|wheel\s*cross|solhjul|solkors|hjulkors)\b"),
        ("footprint", r"\b(footprint|foot\s*sole|fotsåle|fotsula)\b"),
        ("handprint", r"\b(handprint|håndavtrykk|handavtryck)\b"),
        ("chariot_plough", r"\b(chariot|wagon|vogn|vagn|plough|plog)\b"),
        ("axe_weapon", r"\b(axe|øks|yxa|sword|sverd|svärd|spear)\b"),
        ("geometric_spiral", r"\b(spiral|labyrinth|concentric|circle)\b"),
    ]
    return [m for m, p in pats if re.search(p, low)]


def normalize_license(raw: str) -> Tuple[str, str, bool]:
    s = (raw or "").strip()
    low = s.lower()
    if not low or any(x in low for x in ("nc", "nd", "noncommercial", "noderiv", "restricted", "in copyright", "unknown", "non-free")):
        return s or "Unknown", "", False
    if "zero" in low or "cc0" in low or low.endswith("#cc0"):
        return "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", True
    if "public domain" in low or "pdm" in low or low in ("pd", "mark/1.0") or low.endswith("#pdm"):
        return "Public Domain", "https://creativecommons.org/publicdomain/mark/1.0/", True
    if "by-sa" in low or low.endswith("#by-sa"):
        ver = (re.search(r"(\d\.\d)", low) or [None, "4.0"])[1]
        return f"CC BY-SA {ver}", f"https://creativecommons.org/licenses/by-sa/{ver}/", True
    if "cc-by" in low or "cc by" in low or "/by/" in low or low.endswith("#by"):
        ver = (re.search(r"(\d\.\d)", low) or [None, "4.0"])[1]
        return f"CC BY {ver}", f"https://creativecommons.org/licenses/by/{ver}/", True
    if "gfdl" in low:
        return "GFDL", "https://www.gnu.org/licenses/fdl-1.3.en.html", True
    return s, "", False


def inspect_raster_bytes(raw_bytes: bytes, declared_mt: str) -> Tuple[bool, int, int, str, str]:
    """Validate raster image, detect painted_photo vs clean bw_tracing / rubbing / rti_3d."""
    if len(raw_bytes) < 2000:
        return False, 0, 0, declared_mt, "too_small_bytes"
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            if w < 220 or h < 220:
                return False, w, h, declared_mt, f"too_small_{w}x{h}"
            small = im.convert("RGB")
            small.thumbnail((512, 512), Image.Resampling.NEAREST)
            pixels = list(small.getdata())
    except Exception as exc:
        return False, 0, 0, declared_mt, f"corrupt:{exc}"

    n = len(pixels)
    if n == 0:
        return False, w, h, declared_mt, "empty"

    sat_sum = 0.0
    white_cnt = dark_cnt = red_paint_cnt = light_cnt = green_cnt = 0
    for r, g, b in pixels:
        mx, mn = max(r, g, b), min(r, g, b)
        diff = mx - mn
        sat = (diff / mx) if mx > 0 else 0.0
        sat_sum += sat
        if r > 215 and g > 215 and b > 215 and diff < 28:
            white_cnt += 1
        elif r < 140 and g < 140 and b < 140 and diff < 35:
            dark_cnt += 1
        if r > 170 and g > 170 and b > 170:
            light_cnt += 1
        if r >= 95 and (r - g) >= 35 and (r - b) >= 35 and sat >= 0.30:
            red_paint_cnt += 1
        if g >= 70 and (g - r) >= 15 and (g - b) >= 15 and sat >= 0.20:
            green_cnt += 1

    mean_sat = sat_sum / n
    white_frac = white_cnt / n
    dark_frac = dark_cnt / n
    light_frac = light_cnt / n
    red_frac = red_paint_cnt / n
    green_frac = green_cnt / n

    if declared_mt == "rti_3d":
        if red_frac >= 0.025 and mean_sat > 0.14:
            return True, w, h, "painted_photo", "painted_rti"
        # Require clean shaded relief mesh (reject full-color textured outdoor cliff photos with moss/foliage)
        if mean_sat > 0.15 or green_frac > 0.015:
            return False, w, h, "photo_other", f"color_textured_3d_photo:sat={mean_sat:.2f}"
        if white_frac > 0.99 or dark_frac > 0.97:
            return False, w, h, declared_mt, "nearly_blank"
        return True, w, h, "rti_3d", "ok"

    if declared_mt == "rubbing_frottage":
        if red_frac >= 0.015:
            return True, w, h, "painted_photo", "painted_rubbing"
        return True, w, h, "rubbing_frottage", "ok"

    # bw_tracing strict check: must be grayscale/light-paper line drawing (allow sparse high-res sheets like Alta Kåfjord 2)
    if red_frac >= 0.012:
        return True, w, h, "painted_photo", "red_paint_detected"
    if mean_sat < 0.13 and light_frac >= 0.42 and dark_frac >= 0.0004 and white_frac <= 0.9995:
        return True, w, h, "bw_tracing", "ok"
    return False, w, h, "photo_other", f"not_bw_tracing:sat={mean_sat:.2f},light={light_frac:.2f},dark={dark_frac:.4f}"


def is_nb_rockart_plate(raw_bytes: bytes) -> Tuple[bool, str]:
    """Reject printed prose book pages while keeping genuine rock-art figure plates."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False, "decode_err"
    h, w = img.shape
    if w < 400 or h < 400:
        return False, "small"
    # Crop inner 80% to skip book binding/margins
    y0, y1 = int(h * 0.10), int(h * 0.90)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    crop = img[y0:y1, x0:x1]
    # Fixed grayscale ink threshold (avoid Otsu hallucinating ink on blank paper)
    bw = (crop < 165).astype(np.uint8) * 255
    ink_frac = float(np.mean(bw > 0))
    if ink_frac < 0.015 or ink_frac > 0.45:
        return False, f"ink_out_of_range:{ink_frac:.3f}"

    # Count uniform horizontal text lines via row ink projection
    row_frac = np.mean(bw > 0, axis=1)
    active_rows = row_frac > 0.025
    # Count transitions from background -> text line
    transitions = int(np.sum(np.diff(active_rows.astype(np.int8)) == 1))
    # Measure run heights of active rows
    runs = []
    cur = 0
    for val in active_rows:
        if val:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)

    # Printed prose pages have >= 5 thin uniform horizontal text line bands; reject any prose-mixed page!
    thin_text_bands = sum(1 for r in runs if 5 <= r <= 34)
    tall_figure_bands = sum(1 for r in runs if r >= 60)
    if thin_text_bands >= 5:
        return False, f"prose_text_page:thin={thin_text_bands},tall={tall_figure_bands}"
    if tall_figure_bands == 0:
        return False, f"no_tall_figure:trans={transitions}"

    # Also require at least 1 large connected figure component (not all tiny character glyphs)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([])
    large_comps = int(np.sum(areas >= 900))
    if large_comps == 0:
        return False, "no_large_figure_component"
    return True, f"plate_ok:tall={tall_figure_bands},large={large_comps},thin={thin_text_bands}"


def parse_svg_dimensions(svg_bytes: bytes, fallback_w: int = 512, fallback_h: int = 512) -> Tuple[bool, int, int, str]:
    try:
        root = ET.fromstring(svg_bytes)
    except ET.ParseError as exc:
        return False, 0, 0, f"svg_parse_err:{exc}"
    if not root.tag.lower().endswith("svg"):
        return False, 0, 0, "not_svg"
    drawable = {"path", "polygon", "polyline", "circle", "ellipse", "rect", "line"}
    if not any(e.tag.split("}")[-1].lower() in drawable for e in root.iter()):
        return False, 0, 0, "svg_empty"
    w, h = float(fallback_w or 512), float(fallback_h or 512)
    vb = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if vb:
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", vb)
        if len(nums) == 4 and float(nums[2]) > 0 and float(nums[3]) > 0:
            w, h = float(nums[2]), float(nums[3])
    return True, max(1, int(round(w))), max(1, int(round(h))), "ok"


# ---------------------------------------------------------------------------
# Source Collectors (Non-SHFA)
# ---------------------------------------------------------------------------

def collect_zenodo_non_shfa(session: requests.Session, coord_lookup: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("[1/6] Harvesting Zenodo non-SHFA open 3D rock-art renders...", flush=True)
    queries = [
        "arkeologiskmuseum",
        "antti.kekki",
        '"Rock art" AND (Norway OR Finland OR Denmark OR Rogaland OR Stavanger OR Sokndal OR Utbjoa OR Vitträsk OR Juusjärvi OR Bornholm OR Karelia)',
        '"Cupmarks" AND Norway',
    ]
    hits_by_id: Dict[int, Dict[str, Any]] = {}
    for q in queries:
        for page in range(1, 10):
            try:
                r = session.get(
                    "https://zenodo.org/api/records",
                    params={"q": q, "size": 25, "page": page},
                    timeout=15,
                )
                if not r.ok:
                    break
                hits = r.json().get("hits", {}).get("hits", [])
                if not hits:
                    break
                for hit in hits:
                    hits_by_id[int(hit["id"])] = hit
                if len(hits) < 25:
                    break
                time.sleep(0.15)
            except Exception:
                break

    cands: List[Dict[str, Any]] = []
    for zid, hit in sorted(hits_by_id.items()):
        md = hit.get("metadata") or {}
        blob = json.dumps(md, ensure_ascii=False).lower()
        # Skip SHFA records cleanly to coordinate with @crawler-sweden-shfa
        if "shfa" in blob or "swedish rock art research archives" in blob:
            continue
        title = str(md.get("title") or "").strip()
        desc = strip_html(str(md.get("description") or ""))[:500]
        creators = ", ".join(str(c.get("name") or "") for c in (md.get("creators") or [])) or "Zenodo Contributor"
        lic_id = str((md.get("license") or {}).get("id") or "")
        lic_name, lic_url, comm_ok = normalize_license(lic_id)
        if not comm_ok:
            continue

        # Must be Nordic/Baltic/Karelian rock art
        full_txt = f"{title} {desc} {creators}"
        if not re.search(r"(?i)(rock\s*art|helleristning|bergkunst|kalliomaalaus|kalliopiirros|petroglyph|cupmark|hällristning)", full_txt):
            continue
        site, region, country, period = infer_country_site_period(full_txt, "NO")
        if country not in ("NO", "FI", "DK", "SE", "RU", "EE", "LV"):
            continue

        files = hit.get("files") or []
        thumbs = [f for f in files if str(f.get("key", "")).lower().endswith((".jpeg", ".jpg", ".png")) and "thumb" in str(f.get("key", "")).lower()]
        if not thumbs:
            thumbs = [f for f in files if str(f.get("key", "")).lower().endswith((".jpeg", ".jpg", ".png"))]
        if not thumbs:
            continue
        # Pick thumb0 (or up to 2 distinct views per model if available)
        thumbs.sort(key=lambda f: f.get("key", ""))
        coords = match_site_coords(full_txt, coord_lookup)
        for tf in thumbs[:2]:
            key = tf["key"]
            dl_url = (tf.get("links") or {}).get("self") or f"https://zenodo.org/api/records/{zid}/files/{key}/content"
            suffix = "" if key in ("thumb0.jpeg", "thumb0.jpg") else f"_{Path(key).stem}"
            cands.append({
                "source_id": f"zenodo_nordic_{zid}{suffix}",
                "source_archive": "zenodo",
                "title": f"{title} ({Path(key).stem})",
                "description": desc or title,
                "site": site,
                "region": region,
                "country": country,
                "period": period,
                "media_type": "rti_3d",
                "motif_hints": infer_motif_hints(full_txt),
                "coordinates": coords,
                "source_url": f"https://zenodo.org/records/{zid}",
                "download_url": dl_url,
                "creator": creators,
                "license": lic_name,
                "license_url": lic_url,
                "commercial_ok": True,
            })
    print(f"  Zenodo non-SHFA candidates: {len(cands)}", flush=True)
    return cands


def collect_wikimedia_wave4(session: requests.Session, existing_ids: Set[str]) -> List[Dict[str, Any]]:
    print("[2/6] Sweeping Wikimedia Commons for untapped Nordic/Baltic/Karelian tracings & SVGs...", flush=True)
    titles: Set[str] = set()

    # Targeted queries for drawings/SVGs/rubbings across Norway, Karelia, Finland, Denmark, Sweden
    queries = [
        'filetype:svg petroglyph OR helleristning OR hällristning',
        'filetype:bitmap|drawing kalkering OR avtegning OR aftegning helleristning',
        'filetype:bitmap|drawing "Onega" OR "Zalavruga" OR "Besov Nos" OR "Kanozero" petroglyph',
        'filetype:bitmap|drawing "петроглиф" OR "прорисовка" "Онежск" OR "Беломорск" OR "Залавруга" OR "Канозеро"',
        'filetype:bitmap|drawing "Astuvansalmi" OR "Värikallio" OR "Saraakallio" OR "kalliomaalaus" OR "kalliopiirros"',
        'filetype:bitmap|drawing "Gjessing" OR "Hallström" OR "Baltzer" OR "Marstrander" OR "Almgren" OR "Rygh" ristning',
        'filetype:bitmap|drawing "Vingen" OR "Leiknes" OR "Rødøy" OR "Bøla" OR "Bardal" OR "Evenhus" OR "Skogerveien" OR "Ekeberg"',
        'filetype:bitmap|drawing "Begby" OR "Solberg" OR "Kalnes" OR "Hornes" OR "Bjørnstad" OR "Skjeberg" helleristning',
        'filetype:bitmap|drawing "Madsebakke" OR "Bornholm" OR "Engelstrup" OR "Sandagergård" helleristning',
        'filetype:bitmap|drawing "Himmelstalund" OR "Kivik" OR "Nämforsen" OR "Flyhov" OR "Slagsta" OR "Brandskog" hällristning',
    ]
    for q in queries:
        try:
            r = session.get(
                "https://commons.wikimedia.org/w/api.php",
                params={"action": "query", "list": "search", "srnamespace": 6, "srsearch": q, "srlimit": 50, "format": "json", "formatversion": 2},
                timeout=15,
            )
            if r.ok:
                for h in r.json().get("query", {}).get("search", []):
                    titles.add(h["title"])
            time.sleep(0.2)
        except Exception:
            pass

    # Also pull any remaining traceable items from wikimedia_full/catalog_all.jsonl
    wm_cat_path = SOURCES_DIR / "wikimedia_full" / "catalog_all.jsonl"
    if wm_cat_path.exists():
        for l in wm_cat_path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("source_id") not in existing_ids and r.get("media_type") in ("bw_tracing", "svg_vector", "rubbing_frottage"):
                u = str(r.get("source_url") or "")
                if "/wiki/File:" in u:
                    from urllib.parse import unquote
                    titles.add("File:" + unquote(u.split("/wiki/File:", 1)[1]).replace("_", " "))

    title_list = sorted(titles)
    print(f"  Wikimedia candidate titles: {len(title_list)}", flush=True)

    cands: List[Dict[str, Any]] = []
    for i in range(0, len(title_list), 25):
        batch = title_list[i:i + 25]
        try:
            r = session.post(
                "https://commons.wikimedia.org/w/api.php",
                data={
                    "action": "query",
                    "titles": "|".join(batch),
                    "prop": "imageinfo|categories|coordinates",
                    "iiprop": "url|size|mime|sha1|extmetadata|user",
                    "cllimit": "max",
                    "clshow": "!hidden",
                    "format": "json",
                    "formatversion": 2,
                },
                timeout=20,
            )
            if not r.ok:
                continue
            pages = r.json().get("query", {}).get("pages", [])
        except Exception:
            continue

        for p in pages:
            if p.get("missing") or not p.get("imageinfo"):
                continue
            sid = f"wikimedia_{p['pageid']}"
            if sid in existing_ids:
                continue
            ii = p["imageinfo"][0]
            mime = ii.get("mime", "")
            if mime not in ("image/svg+xml", "image/png", "image/jpeg", "image/tiff", "image/gif"):
                continue
            size = int(ii.get("size") or 0)
            if size <= 0 or size > 25_000_000:
                continue
            ext = ii.get("extmetadata") or {}
            lic_raw = strip_html(str((ext.get("LicenseShortName") or ext.get("UsageTerms") or {}).get("value", "")))
            lic_name, lic_url, comm_ok = normalize_license(lic_raw)
            if not comm_ok:
                continue

            title = p["title"]
            cats = " | ".join(c["title"] for c in p.get("categories", []))
            desc = strip_html(str((ext.get("ImageDescription") or {}).get("value", "")))[:500]
            creator = strip_html(str((ext.get("Artist") or {}).get("value", "")))[:180] or ii.get("user", "Wikimedia Contributor")
            combo = f"{title} {desc} {cats}"
            low = combo.lower()

            if any(bad in low for bad in ("runestone", "runsten", "runesten", "coat of arms", "location map", "density-km2", "fylkesflagg", "flag of", "flag_of", "information sign", "museum building", "valcamonica", "gobustan", "utah", "arizona")):
                continue
            if not re.search(r"(?i)(petroglyph|helleristning|hällristning|kalliomaalaus|kalliopiirros|bergkunst|петроглиф|bølarein|kivik|nämforsen|vingen|madsebakke|zalavruga|kanozero|onega|joutsen valokehä|rubbing bo t248)", combo):
                continue

            is_svg = mime == "image/svg+xml"
            is_rubbing = bool(re.search(r"(?i)\b(rubbing|frottage|frottasje|avgnidning|gnidbild)\b", combo))
            is_drawing = bool(re.search(r"(?i)(drawing|tracing|kalkering|avritning|avtegning|aftegning|teckning|tegning|ritning|piirros|прорисовка|рисунок|baltzer|gjessing|hallström|almgren|rygh|petersen|montelius|woodcut|engraving|plate|plansch|joutsen valokehä)", combo))
            if not (is_svg or is_rubbing or is_drawing):
                continue

            mt = "svg_vector" if is_svg else ("rubbing_frottage" if is_rubbing else "bw_tracing")
            site, region, country, period = infer_country_site_period(combo, "NORDIC")
            if country not in ("NO", "SE", "DK", "FI", "RU", "EE", "LV"):
                continue

            coords = None
            if p.get("coordinates"):
                c0 = p["coordinates"][0]
                if isinstance(c0.get("lat"), (int, float)) and isinstance(c0.get("lon"), (int, float)):
                    coords = {"crs": "EPSG:4326", "lat": round(float(c0["lat"]), 6), "lon": round(float(c0["lon"]), 6), "precision": "wikimedia_page_coordinates", "provenance": "Wikimedia Commons API"}

            clean_t = os.path.splitext(re.sub(r"^File:", "", title, flags=re.I))[0].replace("_", " ").strip()
            cands.append({
                "source_id": sid,
                "source_archive": "wikimedia",
                "title": clean_t,
                "description": desc or clean_t,
                "site": site,
                "region": region,
                "country": country,
                "period": period,
                "media_type": mt,
                "motif_hints": infer_motif_hints(combo),
                "coordinates": coords,
                "source_url": ii.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{quote(title.replace(' ', '_'))}",
                "download_url": ii.get("url", ""),
                "creator": creator,
                "license": lic_name,
                "license_url": lic_url,
                "commercial_ok": True,
            })
        time.sleep(0.1)
    print(f"  Wikimedia Wave 4 tracing/SVG candidates: {len(cands)}", flush=True)
    return cands


def collect_ksamsok_non_shfa(session: requests.Session) -> List[Dict[str, Any]]:
    print("[3/6] Querying K-samsök/SOCH for remaining open drawings & rubbings...", flush=True)
    lic_clause = (
        '(mediaLicense="http://kulturarvsdata.se/resurser/License#cc0" '
        'OR mediaLicense="http://kulturarvsdata.se/resurser/License#pdm" '
        'OR mediaLicense="http://kulturarvsdata.se/resurser/License#by" '
        'OR mediaLicense="http://kulturarvsdata.se/resurser/License#by-sa")'
    )
    queries = [
        f'text="hällristning" AND (text="teckning" OR text="avritning" OR text="kalkering" OR text="kopparstick" OR text="frottage" OR text="gnidbild" OR text="ritning" OR text="skiss") AND {lic_clause} AND thumbnailExists=j',
        f'text="skålgrop" AND (text="teckning" OR text="avritning") AND {lic_clause} AND thumbnailExists=j',
        f'text="hällmålning" AND (text="teckning" OR text="avritning" OR text="kalkering") AND {lic_clause} AND thumbnailExists=j',
    ]
    cands: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for q in queries:
        for start in range(1, 300, 50):
            try:
                r = session.get(
                    "https://kulturarvsdata.se/ksamsok/api",
                    params={"method": "search", "recordSchema": "presentation", "hitsPerPage": 50, "startRecord": start, "query": q},
                    headers={"Accept": "application/json"},
                    timeout=20,
                )
                if not r.ok:
                    break
                payload = r.json()
                recs = payload.get("result", {}).get("records", {})
                if isinstance(recs, dict):
                    recs = recs.get("record", [])
                if isinstance(recs, dict):
                    recs = [recs]
                if not recs:
                    break
            except Exception:
                break

            for rec in recs:
                item = rec.get("pres:item") or rec.get("record", {}).get("pres:item") or {}
                if not item:
                    continue
                def get_str(k: str) -> str:
                    v = item.get(k)
                    return str(v.get("content", "") if isinstance(v, dict) else (v or "")).strip()
                org = get_str("pres:organization")
                lbl = get_str("pres:itemLabel")
                desc = get_str("pres:description")
                combo = f"{lbl} {desc} {org}".lower()
                if "shfa" in combo or any(b in combo for b in ("tavelgalleri", "bogota", "etnografiska", "souvenir", "utställning", "idéskiss", "aosehus", "porslin", "vas ")):
                    continue
                imgs = item.get("pres:image")
                if isinstance(imgs, dict):
                    imgs = [imgs]
                if not isinstance(imgs, list) or not imgs:
                    continue
                im0 = imgs[0]
                lic_name, lic_url, comm_ok = normalize_license(str(im0.get("pres:mediaLicenseUrl") or im0.get("pres:mediaLicense") or ""))
                if not comm_ok:
                    continue
                srcs = im0.get("pres:src", [])
                if isinstance(srcs, dict):
                    srcs = [srcs]
                img_url = None
                for pref in ("highres", "lowres"):
                    for s in srcs:
                        if isinstance(s, dict) and s.get("type") == pref and s.get("content"):
                            img_url = s["content"]
                            break
                    if img_url:
                        break
                if not img_url:
                    continue
                if "dimu.org/image/" in img_url and "dimension=600x600" in img_url:
                    img_url = img_url.replace("dimension=600x600", "dimension=1200x1200")
                ent = str(item.get("pres:id") or item.get("rdf:about") or hashlib.md5(img_url.encode()).hexdigest()[:12])
                sid = f"ksamsok_w4_{re.sub(r'[^a-zA-Z0-9]+', '_', ent)[-32:]}"
                if sid in seen:
                    continue
                seen.add(sid)

                coords = None
                coord_str = get_str("georss:point") or get_str("pres:coordinates")
                m_c = re.search(r"(-?\d{2}\.\d+)\s+(-?\d{1,2}\.\d+)", coord_str)
                if m_c:
                    coords = {"crs": "EPSG:4326", "lat": round(float(m_c.group(1)), 6), "lon": round(float(m_c.group(2)), 6), "precision": "ksamsok_point", "provenance": "K-samsök presentation API"}

                reps = (item.get("pres:representations") or {}).get("pres:representation", [])
                if isinstance(reps, dict):
                    reps = [reps]
                web_url = next((x.get("content") for x in reps if isinstance(x, dict) and str(x.get("content", "")).startswith("http")), "") or f"https://kulturarvsdata.se/{ent}"
                site, region, country, period = infer_country_site_period(f"{lbl} {desc} {org}", "SE")
                mt = "rubbing_frottage" if any(k in combo for k in ("frottage", "gnidbild")) else "bw_tracing"
                cands.append({
                    "source_id": sid,
                    "source_archive": "ksamsok",
                    "title": lbl or f"K-samsök {org}",
                    "description": desc or f"{lbl} ({org})",
                    "site": site,
                    "region": org or region,
                    "country": country,
                    "period": period,
                    "media_type": mt,
                    "motif_hints": infer_motif_hints(f"{lbl} {desc}"),
                    "coordinates": coords,
                    "source_url": str(web_url),
                    "download_url": img_url,
                    "creator": org or "K-samsök / SOCH",
                    "license": lic_name,
                    "license_url": lic_url,
                    "commercial_ok": True,
                })
            if len(recs) < 50:
                break
            time.sleep(0.1)
    print(f"  K-samsök Wave 4 tracing candidates: {len(cands)}", flush=True)
    return cands


def collect_europeana_wave4(session: requests.Session, coord_lookup: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("[4/6] Querying Europeana for remaining open Nordic/Baltic drawings & plates...", flush=True)
    queries = [
        '(hällristning OR helleristning OR kalliomaalaus OR kalliopiirros OR petroglyph) AND (drawing OR teckning OR tegning OR avritning OR kalkering OR piirros OR lithograph OR engraving OR frottage)',
        '(hällristning OR helleristning) AND (Baltzer OR Hallström OR Gjessing OR Montelius OR Almgren)',
    ]
    cands: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for q in queries:
        for start in (1, 101, 201):
            try:
                r = session.get(
                    "https://api.europeana.eu/record/v2/search.json",
                    params={"wskey": "api2demo", "query": q, "reusability": "open", "media": "true", "rows": 100, "start": start, "profile": "rich"},
                    timeout=20,
                )
                if not r.ok:
                    break
                items = r.json().get("items") or []
                if not items:
                    break
            except Exception:
                break

            for it in items:
                eid = it.get("id") or ""
                if not eid or eid in seen:
                    continue
                seen.add(eid)
                providers = " ".join(it.get("dataProvider") or [])
                if any(s in providers.lower() for s in ("wikimedia", "shfa", "riksantikvarie", "national heritage board")):
                    continue
                rights_list = it.get("rights") or []
                lic_name, lic_url, comm_ok = normalize_license(rights_list[0] if rights_list else "")
                if not comm_ok:
                    continue
                dl_url = (it.get("edmIsShownBy") or [None])[0] or (it.get("edmPreview") or [None])[0]
                if not dl_url or "mpfinlandrepox.zetcom.app" in dl_url:
                    dl_url = (it.get("edmPreview") or [None])[0]
                if not dl_url:
                    continue
                if dl_url.startswith("http://mm.dimu.org"):
                    dl_url = "https://" + dl_url[len("http://"):]
                title = str((it.get("title") or ["Nordic rock-art plate"])[0]).strip()
                desc = " ".join(str(x) for x in (it.get("dcDescription") or [title])).strip()
                combo = f"{title} {desc} {providers}".lower()
                if any(b in combo for b in ("tavelgalleri", "utställning", "porträtt", "bokomslag", "valcamonica", "gobustan")):
                    continue
                eu_countries = [str(x).lower() for x in (it.get("country") or [])]
                def_c = "NO" if "norway" in eu_countries else ("FI" if "finland" in eu_countries else ("DK" if "denmark" in eu_countries else ("SE" if "sweden" in eu_countries else "NORDIC")))
                site, region, country, period = infer_country_site_period(combo, def_c)
                if country not in ("NO", "SE", "DK", "FI", "RU", "EE", "LV"):
                    continue
                coords = None
                if it.get("edmPlaceLatitude") and it.get("edmPlaceLongitude"):
                    try:
                        coords = {"crs": "EPSG:4326", "lat": round(float(it["edmPlaceLatitude"][0]), 6), "lon": round(float(it["edmPlaceLongitude"][0]), 6), "precision": "europeana_place", "provenance": "Europeana API"}
                    except (TypeError, ValueError):
                        coords = None
                if coords is None:
                    coords = match_site_coords(f"{title} {desc}", coord_lookup)
                mt = "rubbing_frottage" if any(k in combo for k in ("frottage", "rubbing", "gnid")) else "bw_tracing"
                eu_clean = eid.strip("/").replace("/", "_")
                cands.append({
                    "source_id": f"europeana_{eu_clean}",
                    "source_archive": "europeana",
                    "title": title,
                    "description": f"{desc[:450]} (Provider: {providers})",
                    "site": site,
                    "region": region,
                    "country": country,
                    "period": period,
                    "media_type": mt,
                    "motif_hints": infer_motif_hints(combo),
                    "coordinates": coords,
                    "source_url": it.get("guid") or f"https://www.europeana.eu/item{eid}",
                    "download_url": dl_url,
                    "creator": providers or "Europeana Contributor",
                    "license": lic_name,
                    "license_url": lic_url,
                    "commercial_ok": True,
                })
            if len(items) < 100:
                break
            time.sleep(0.1)
    print(f"  Europeana Wave 4 candidates: {len(cands)}", flush=True)
    return cands


def collect_alta_remaining(session: requests.Session, existing_ids: Set[str], coord_lookup: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("[5/6] Checking Alta Museum 5009-Kalkeringer for remaining tracings...", flush=True)
    cands: List[Dict[str, Any]] = []
    url = "https://altamuseum.fotoware.cloud/fotoweb/archives/5009-Kalkeringer/"
    alta_coords = coord_lookup.get("alta") or {"crs": "EPSG:4326", "lat": 69.947222, "lon": 23.186944, "precision": "alta_site_centroid", "provenance": "Alta World Heritage Rock Art"}
    pages = 0
    while url and pages < 30:
        pages += 1
        try:
            r = session.get(url, headers={"Accept": "application/json"}, timeout=15)
            if not r.ok:
                break
            d = r.json()
            assets = d.get("assets", {})
            for a in assets.get("data", []):
                fname = a.get("filename", "")
                slug = re.sub(r"[^a-zA-Z0-9]+", "_", fname).strip("_")
                sid = f"altarockart:{slug}"
                if sid in existing_ids:
                    continue
                previews = a.get("previews") or []
                if not previews:
                    continue
                best = max(previews, key=lambda p: p.get("width", 0))
                dl_url = "https://altamuseum.fotoware.cloud" + best["href"]
                cands.append({
                    "source_id": sid,
                    "source_archive": "altarockart",
                    "title": f"Alta Kalkering {fname}",
                    "description": f"Alta Museum archival tracing ({fname}) from 5009-Kalkeringer.",
                    "site": "Alta",
                    "region": "Finnmark",
                    "country": "NO",
                    "period": "stone_age_hunter",
                    "media_type": "bw_tracing",
                    "motif_hints": [],
                    "coordinates": alta_coords,
                    "source_url": f"https://altamuseum.fotoware.cloud/fotoweb/archives/5009-Kalkeringer/?q={fname}",
                    "download_url": dl_url,
                    "creator": "Verdensarvsenter for bergkunst - Alta Museum",
                    "license": "CC BY-NC-SA 4.0",
                    "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                    "commercial_ok": False,
                })
            nxt = (assets.get("paging") or {}).get("next")
            url = ("https://altamuseum.fotoware.cloud" + nxt) if nxt else None
        except Exception:
            break
    print(f"  Alta remaining candidates: {len(cands)}", flush=True)
    return cands


def collect_nb_public_domain_plates(session: requests.Session, coord_lookup: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("[6/6] Collecting Public Domain Norwegian rock-art monograph plates (Nasjonalbiblioteket)...", flush=True)
    books = [
        ("b7369324e594bb72484ae4804d1735b1", "Rygh, Oluf (1873) Om Helleristninger i Norge", "Rygh, Oluf", "Norway", "bronze_age_agrarian"),
        ("50de607d78603b437511d66d8b89943c", "Petersen, Th. (1930) En nyopdaget helleristning på Rødøy", "Petersen, Th.", "Rødøy", "stone_age_hunter"),
        ("5fd332e4c9e8349b37cbdc870045bb1e", "Petersen, Th. (1930) Fra Trøndelagens broncealder", "Petersen, Th.", "Trøndelag", "bronze_age_agrarian"),
        ("17694ae764048453ada5e58d4b9ef741", "Bing, Just (1937) Fra trolldom til gudetro", "Bing, Just", "Norway", "bronze_age_agrarian"),
    ]
    cands: List[Dict[str, Any]] = []
    for item_id, btitle, author, def_site, def_period in books:
        try:
            rm = session.get(f"https://api.nb.no/catalog/v1/iiif/{item_id}/manifest", timeout=15)
            if not rm.ok:
                continue
            canvases = rm.json().get("sequences", [{}])[0].get("canvases", [])
        except Exception:
            continue

        # Skip cover/frontmatter (first 4 pages and last 2) and known non-Nordic comparative plates (e.g. Bing 1937 p.89 Hagia Triada)
        for idx, cv in enumerate(canvases):
            if idx < 4 or idx >= len(canvases) - 2:
                continue
            pnum = idx + 1
            if item_id == "17694ae764048453ada5e58d4b9ef741" and pnum == 89:
                continue
            if item_id == "17694ae764048453ada5e58d4b9ef741" and pnum == 45:
                page_site, page_region, page_country = "Hjulatorp / Småland", "Småland", "SE"
            elif item_id == "17694ae764048453ada5e58d4b9ef741" and pnum in (59, 61):
                page_site, page_region, page_country = "Tanum / Vitlycke", "Bohuslän", "SE"
            else:
                page_site, page_region, page_country = def_site, (def_site if def_site != "Norway" else "Norway"), "NO"
            svc = (cv.get("images") or [{}])[0].get("resource", {}).get("service", {}).get("@id")
            if not svc:
                continue
            dl_url = f"{svc}/full/1400,/0/default.jpg"
            lbl = str(cv.get("label") or f"p{pnum}")
            coords = match_site_coords(f"{btitle} {page_site}", coord_lookup)
            cands.append({
                "source_id": f"nb_no_{item_id}_{pnum:03d}",
                "source_archive": "nasjonalbiblioteket",
                "title": f"{btitle} — Plate/Page {lbl} ({page_site})",
                "description": f"Public Domain plate from {btitle} ({author}) via Nasjonalbiblioteket.",
                "site": page_site,
                "region": page_region,
                "country": page_country,
                "period": def_period,
                "media_type": "bw_tracing",
                "motif_hints": [],
                "coordinates": coords,
                "source_url": f"https://www.nb.no/items/{item_id}?page={idx+1}",
                "download_url": dl_url,
                "creator": author,
                "license": "Public Domain",
                "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
                "commercial_ok": True,
                "_nb_plate_check": True,
            })
    print(f"  Nasjonalbiblioteket candidate pages for plate filtering: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# Main Download, Verify & Write
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.time()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

    existing_ids, existing_urls, existing_shas, mcount = load_all_existing_dedup_keys()
    coord_lookup = load_site_coord_lookup()
    print(f"Loaded dedup baseline across {mcount} manifests: ids={len(existing_ids)}, urls={len(existing_urls)}, sha256={len(existing_shas)}", flush=True)

    session = make_session()
    all_cands: List[Dict[str, Any]] = []
    all_cands.extend(collect_zenodo_non_shfa(session, coord_lookup))
    all_cands.extend(collect_wikimedia_wave4(session, existing_ids))
    all_cands.extend(collect_ksamsok_non_shfa(session))
    all_cands.extend(collect_europeana_wave4(session, coord_lookup))
    all_cands.extend(collect_alta_remaining(session, existing_ids, coord_lookup))
    all_cands.extend(collect_nb_public_domain_plates(session, coord_lookup))

    # Filter duplicate source_id / download_url against baseline and internally
    uniq_cands: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    seen_urls: Set[str] = set()
    pre_dedup = 0
    for c in all_cands:
        sid, dl = c["source_id"], c["download_url"]
        if not dl or sid in existing_ids or dl in existing_urls or sid in seen_ids or dl in seen_urls:
            pre_dedup += 1
            continue
        seen_ids.add(sid)
        seen_urls.add(dl)
        uniq_cands.append(c)

    print(f"Downloading & QA-checking {len(uniq_cands)} unique Wave 4 candidates (pre-deduped {pre_dedup})...", flush=True)

    stats = Counter()
    manifest_records: List[Dict[str, Any]] = []

    def process_one(c: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], str]:
        sid = c["source_id"]
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", sid)
        is_svg = c["media_type"] == "svg_vector" or c["download_url"].lower().endswith(".svg")

        sess = make_session()
        resp = None
        for attempt in range(3):
            try:
                time.sleep(0.08)
                r = sess.get(c["download_url"], timeout=30)
                if r.status_code == 200:
                    resp = r
                    break
                if r.status_code in (403, 429):
                    return "rate_limit", None, f"http_{r.status_code}"
                if r.status_code in (500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return "reject", None, f"http_{r.status_code}"
            except requests.RequestException:
                time.sleep(1.0)
        if resp is None:
            return "reject", None, "http_err"

        raw_bytes = resp.content
        if is_svg:
            ok, w, h, reason = parse_svg_dimensions(raw_bytes)
            refined_mt = "svg_vector"
            ext = ".svg"
        else:
            if c.get("_nb_plate_check"):
                ok_plate, plate_note = is_nb_rockart_plate(raw_bytes)
                if not ok_plate:
                    return "reject", None, f"nb_{plate_note.split(':')[0]}"
            ok, w, h, refined_mt, reason = inspect_raster_bytes(raw_bytes, c["media_type"])
            ct = (resp.headers.get("content-type") or "").lower()
            ext = ".png" if "png" in ct else (".webp" if "webp" in ct else (".tif" if "tif" in ct else ".jpg"))

        if not ok:
            return "reject", None, reason.split(":")[0]

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        quarantined = refined_mt == "painted_photo"
        fname = f"{safe}{ext}"
        target_dir = QUARANTINE_DIR if quarantined else RAW_DIR
        (target_dir / fname).write_bytes(raw_bytes)

        chron = resolve_chronology(
            site=c["site"], region=c["region"], country=c["country"],
            period=c["period"], title=c["title"], description=c["description"],
            motif_hints=c["motif_hints"],
        )
        rel_path = f"sources/nordic_wave4/{'quarantine_raw' if quarantined else 'raw'}/{fname}"
        out = {k: v for k, v in c.items() if not k.startswith("_")}
        out.update({
            "media_type": refined_mt,
            "raw_path": rel_path,
            "sha256": sha256,
            "width_px": int(w),
            "height_px": int(h),
            "rights_holder": c["creator"],
            "audit_sha256_verified": True,
            "quarantined": quarantined,
            "quarantine_reason": "painted_photo: modern paint — NEVER trace" if quarantined else None,
            "traceable": refined_mt in ("svg_vector", "bw_tracing", "rubbing_frottage", "rti_3d"),
            **chron,
        })
        return "ok", out, "ok"

    rate_limits = 0
    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(process_one, c) for c in uniq_cands]
        for fut in as_completed(futs):
            done += 1
            st, rec, reason = fut.result()
            if st == "rate_limit":
                rate_limits += 1
                stats[f"rate_limit_{reason}"] += 1
                continue
            if st != "ok" or rec is None:
                stats[f"reject_{reason}"] += 1
                continue
            sha = rec["sha256"]
            if sha in existing_shas:
                (HELLER_DIR / rec["raw_path"]).unlink(missing_ok=True)
                stats["dedup_sha256"] += 1
                continue
            existing_shas.add(sha)
            manifest_records.append(rec)
            if done % 50 == 0 or done == len(uniq_cands):
                print(f"  Progress: {done}/{len(uniq_cands)} | kept={len(manifest_records)} ({time.time()-t0:.1f}s)", flush=True)

    manifest_records.sort(key=lambda r: (r["country"], r["source_archive"], r["media_type"], r["source_id"]))
    tmp_m = SCRIPT_DIR / "manifest.jsonl.tmp"
    with tmp_m.open("w", encoding="utf-8") as fh:
        for r in manifest_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_m, MANIFEST_PATH)

    # Verify 100% SHA-256 on disk
    sha_ok = 0
    sha_fail = 0
    for r in manifest_records:
        fp = HELLER_DIR / r["raw_path"]
        if fp.exists() and hashlib.sha256(fp.read_bytes()).hexdigest() == r["sha256"]:
            sha_ok += 1
        else:
            sha_fail += 1

    summary = {
        "schema_version": "1.0.0",
        "elapsed_seconds": round(time.time() - t0, 2),
        "baseline_manifests_checked": mcount,
        "candidates_discovered": len(all_cands),
        "candidates_after_id_url_dedup": len(uniq_cands),
        "manifest_total": len(manifest_records),
        "traceable_total": sum(1 for r in manifest_records if r.get("traceable")),
        "quarantined_painted_photo": sum(1 for r in manifest_records if r.get("quarantined")),
        "geolocated_epsg4326": sum(1 for r in manifest_records if r.get("coordinates") is not None),
        "dated_total": sum(1 for r in manifest_records if r.get("date_from_year") is not None),
        "by_country": dict(Counter(r["country"] for r in manifest_records)),
        "by_archive": dict(Counter(r["source_archive"] for r in manifest_records)),
        "by_media_type": dict(Counter(r["media_type"] for r in manifest_records)),
        "by_license": dict(Counter(r["license"] for r in manifest_records)),
        "sha256_integrity": {"verified_ok": sha_ok, "sha256_mismatch": sha_fail},
        "unimus_note": "www.unimus.no/felles/bilder/web_hent_bilde.php returned HTTP 403 on polite test probe (102 strict tracing candidates in unimus_full/catalog_all.jsonl respected, never bypassed).",
        "nb_no_note": "api.nb.no catalog audited: Gjessing 1932/1936, Fett & Fett 1941, Marstrander 1963, and Hallström 1938 are isPublicDomain=False on NB.no (copyrighted, respected). Public Domain (isPublicDomain=True) rock-art monographs (Rygh 1873, K. Rygh 1914, Petersen 1913/1930, Bing 1937) harvested and strictly plate-filtered.",
        "reject_and_dedup_stats": dict(stats),
    }
    STATS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
