#!/usr/bin/env python3
"""
Neighbours Wave 4 Open Rock-Art Harvester (helleristninger/sources/neighbours_wave4/).

Deep-crawls neighbouring Nordic & North European open rock-art B&W tracings,
rubbings, and SVGs across:
  1. Wikimedia Commons:
     - Rock-art drawing / SVG / cup-mark / regional categories for Denmark &
       Bornholm, Finland, Karelia / Lake Onega / White Sea / Kanozero, Norway,
       Sweden, and Northern Europe (Germany, Scotland, Ireland, Lithuania).
     - Uncrawled items in wikimedia_full/catalog_all.jsonl & discovery_cache.json.
     - Wikipedia article image references (ru, fi, da, sv, no, en, de) +
       targeted CirrusSearch queries.
  2. Europeana Open API (reusability=open, CC0 / PDM / CC BY / CC BY-SA):
     - Per-provider queries across RAÄ pub.raa.se kalkering/frottage originals,
       Swedish county/regional museums (Bohuslän, Vänersborg, Västmanland,
       Upplands, Sörmland, Kalmar, Västergötland, Malmö, Blekinge, Gothenburg,
       Småland, Västernorrland), Finnish Heritage Agency & Lusto, Danish Agency
       for Culture (KUAS), Norwegian museums (Glomdal, Domkirkeodden,
       Nord-Østerdalen), Wellcome Collection (full-res IIIF), and Baltic/German
       open rock-art records.
  3. Nationalmuseet Denmark (samlinger.natmus.dk/api/assetbrowse):
     - Paginated search across Danish rock-art keywords, verifying CC licenses
       on asset pages and excluding non-Nordic / Viking runestone records.

Strict deduplication by source_id, normalized download_url, and SHA-256 against
ALL existing manifests in helleristninger/sources/*/manifest.jsonl.
Saves uncompressed images/SVGs to raw/, quarantines any painted_photo to
quarantine_raw/ (quarantined=true, traceable=false), never fabricates coords
or dates, and verifies 100% SHA-256 on disk.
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
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote, unquote, urlparse

import cv2
import numpy as np
import requests
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 250_000_000

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCES_DIR = SCRIPT_DIR.parent
HELLER_DIR = SOURCES_DIR.parent
METADATA_DIR = HELLER_DIR / "metadata"

if str(METADATA_DIR) not in sys.path:
    sys.path.insert(0, str(METADATA_DIR))

from chronology import resolve_chronology  # noqa: E402

RAW_DIR = SCRIPT_DIR / "raw"
QUARANTINE_DIR = SCRIPT_DIR / "quarantine_raw"
MANIFEST_PATH = SCRIPT_DIR / "manifest.jsonl"
STATS_PATH = SCRIPT_DIR / "neighbours_wave4_stats.json"

USER_AGENT = (
    "HelleristningerCorpusHarvester/2.1 "
    "(https://jigsaw.iverfinne.no; academic-cultural-heritage-research) "
    "python-requests"
)

ALLOWED_COUNTRIES = {"NO", "SE", "DK", "FI", "RU", "EE", "LV", "LT", "DE", "GB", "IE", "PL", "NORDIC"}

COUNTRY_CENTROIDS = (
    (61.0, 15.0),
    (62.0, 15.0),
    (60.0, 15.0),
    (64.0, 26.0),
    (65.0, 13.0),
    (56.0, 10.0),
    (60.0, 100.0),
)

NON_NORTH_EUROPEAN_RE = re.compile(
    r"\b(valcamonica|camonica|mont\s*bego|lascaux|altamira|chauvet|coa\s*valley|"
    r"gobustan|azerbaijan|armenia|georgia|tassili|sahara|africa|bhimbetka|india|"
    r"utah|arizona|new\s*mexico|california|nevada|texas|fremont|virgin\s*islands|"
    r"st\.?\s*john|st\.?\s*croix|reef\s*bay|manabao|caribbean|indian\s*bay|bolivia|"
    r"peru|chile|patagonia|argentina|brazil|mexico|australia|kakadu|siberia|altai|"
    r"khakassia|tuva|buryatia|yenisei|ienisse[ïi]|chalabolino|tomskaya|shishkinsk|"
    r"sikachi|pegtymel|maikop|tagar|kazakhstan|tamgaly|kyrgyz|uzbek|mongolia|china|"
    r"japan|hokkaido|temiya|korea|palestine|gezer|olive\s*press|negev|arabia|oman|"
    r"mesa\s*verde|chapin'?s\s*mesa|moccasin\s*mesa|johnson\s*canyon|moccasin\s*canyon|colorado|"
    r"bulgaria|madara\s*rider|cantabria|asturias|nova\s*scotia|kejemkoojic)\b",
    re.IGNORECASE,
)

JUNK_ITEM_RE = re.compile(
    r"\b(runestone|runesten|runsten|runsignum|runristning|church|kyrka|kirke|domkyrka|"
    r"katedra|baptismal|dopfunt|klockstapel|kyrkklocka|gravsten|gravhaug|altarduk|"
    r"kalkmålning|katalogkort|huvudliggare|coat\s*of\s*arms|heraldry|vapen|"
    r"location\s*map|overview\s*map|density-km2|flag\s*of|flag_of|fylkesflagg|"
    r"tröja|sweater|souvenir|utställning|exhibition|information\s*board|info\s*board|"
    r"skylt|skilt|plaque|poster|brochure|bokomslag|building|parking|boardwalk|"
    r"selfie|tourist|visitor|excursion|экскурсия|защитный\s*купол|стенд|музе|"
    r"botanical|herbarium|roman\s*brooch|roman\s*box|medieval\s*mount|coins?)\b",
    re.IGNORECASE,
)

WM_SEED_CATEGORIES: List[Tuple[str, str, int]] = [
    # Drawings
    ("Category:Drawings of petroglyphs", "NORDIC", 0),
    ("Category:Drawings of petroglyphs in Norway", "NO", 1),
    ("Category:Drawings of petroglyphs in Sweden", "SE", 1),
    ("Category:Drawings of petroglyphs in Finland", "FI", 1),
    ("Category:Drawings of petroglyphs in England", "GB", 1),
    ("Category:Drawings of petroglyphs in Russia", "RU", 1),
    # Denmark / Bornholm
    ("Category:Petroglyphs in Denmark", "DK", 2),
    ("Category:Petroglyphs in Bornholm", "DK", 2),
    ("Category:Madsebakke", "DK", 1),
    ("Category:Helleristninger ved Strandbygård", "DK", 1),
    ("Category:Storeløkkebakken", "DK", 1),
    ("Category:Rock art in Denmark", "DK", 1),
    ("Category:Cup marks in Denmark", "DK", 1),
    ("Category:Archaeological grooves in Denmark", "DK", 1),
    # Finland
    ("Category:Petroglyphs in Finland", "FI", 2),
    ("Category:Rock art in Finland", "FI", 1),
    ("Category:Rock paintings in Finland", "FI", 2),
    ("Category:Cup marks in Finland", "FI", 1),
    ("Category:Archaeological grooves in Finland", "FI", 1),
    ("Category:Hauensuoli", "FI", 1),
    ("Category:Imatrankoski rock carvings", "FI", 1),
    ("Category:Kuhasalo petroglyph", "FI", 1),
    ("Category:Astuvansalmi rock paintings", "FI", 1),
    ("Category:Värikallio rock paintings", "FI", 1),
    ("Category:Verla rock painting", "FI", 1),
    ("Category:Saraakallio", "FI", 1),
    ("Category:Juusjärvi rock painting", "FI", 1),
    ("Category:Kolmiköytisienvuori rock painting", "FI", 1),
    ("Category:Salmijärvi rock painting", "FI", 1),
    ("Category:Vierunvuori rock painting", "FI", 1),
    # Karelia / Lake Onega / White Sea / Kanozero
    ("Category:Petroglyphs in the Republic of Karelia", "RU", 2),
    ("Category:Petroglyphs of Lake Onega and the White Sea", "RU", 2),
    ("Category:Onega petroglyphs", "RU", 2),
    ("Category:Belomorsk petroglyphs", "RU", 2),
    ("Category:Petroglyphs in the National museum of Karelia", "RU", 1),
    ("Category:Petroglyphs in Murmansk Oblast", "RU", 2),
    ("Category:Kanozero Petroglyphs", "RU", 2),
    ("Category:Kano-Umbsky", "RU", 1),
    # Norway & Sweden cup marks
    ("Category:Cup marks in Norway", "NO", 1),
    ("Category:Cup marks in Sweden", "SE", 1),
    # Neighbouring Northern Europe
    ("Category:Petroglyphs in Germany", "DE", 1),
    ("Category:Cup marks in Germany", "DE", 1),
    ("Category:Petroglyphs in Lithuania", "LT", 1),
    ("Category:Cup marks in Lithuania", "LT", 1),
    ("Category:Petroglyphs in Scotland", "GB", 1),
    ("Category:Rock art in Scotland", "GB", 1),
    ("Category:Petroglyphs in Ireland", "IE", 1),
    ("Category:Rock art in Ireland", "IE", 1),
    ("Category:Cup and ring marks", "GB", 1),
]

WM_SEARCH_QUERIES: List[Tuple[str, str]] = [
    ("filetype:svg petroglyph", "NORDIC"),
    ("filetype:svg helleristning", "NO"),
    ("filetype:svg hällristning", "SE"),
    ('filetype:svg "Nordic Bronze Age"', "NORDIC"),
    ("kalkering helleristning", "NO"),
    ("kalkering hällristning", "SE"),
    ("avritning hällristning", "SE"),
    ("aftegning helleristning", "DK"),
    ("avtegning helleristning", "NO"),
    ("frottage hällristning", "SE"),
    ("gnidbild hällristning", "SE"),
    ("Bornholm helleristning", "DK"),
    ("Madsebakke", "DK"),
    ("Hiomauurrekivi", "FI"),
    ("Baltzer hällristning", "SE"),
    ("Hallström hällristning", "SE"),
    ("Gjessing helleristning", "NO"),
    ("Nordisk familjebok hällristning", "SE"),
    ("Fornvännen hällristning", "SE"),
    ("Onega petroglyph", "RU"),
    ("Zalavruga", "RU"),
    ("Besov Nos", "RU"),
    ("Peri Nos", "RU"),
    ("Karetski", "RU"),
    ("прорисовка петроглиф", "RU"),
]

WIKIPEDIA_ARTICLES: List[Tuple[str, str]] = [
    ("ru", "Онежские_петроглифы"),
    ("ru", "Беломорские_петроглифы"),
    ("ru", "Канозерские_петроглифы"),
    ("ru", "Бесовы_Следки"),
    ("ru", "Залавруга"),
    ("ru", "Петроглифы_Карелии"),
    ("fi", "Suomen_kalliomaalaukset"),
    ("fi", "Astuvansalmen_kalliomaalaus"),
    ("fi", "Värikallion_kalliomaalaus"),
    ("fi", "Saraakallion_kalliomaalaukset"),
    ("fi", "Hauensuoli"),
    ("da", "Helleristning"),
    ("da", "Madsebakke"),
    ("da", "Skåltegn"),
    ("da", "Sandagergård"),
    ("sv", "Hällristning"),
    ("sv", "Hällristningar_i_Sverige"),
    ("sv", "Kiviksgraven"),
    ("sv", "Nämforsen"),
    ("sv", "Himmelstalund"),
    ("sv", "Brandskogsskeppet"),
    ("sv", "Flyhov"),
    ("sv", "Slagstaristningen"),
    ("no", "Helleristninger"),
    ("no", "Helleristningene_i_Alta"),
    ("no", "Vingen"),
    ("no", "Bardalfeltet"),
    ("no", "Bølareinen"),
    ("no", "Rødøymannen"),
    ("en", "Petroglyphs_of_Lake_Onega"),
    ("en", "White_Sea_petroglyphs"),
    ("en", "Kanozero_Petroglyphs"),
    ("en", "Rock_carvings_at_Tanum"),
    ("en", "Cup_and_ring_mark"),
    ("en", "Finnish_rock_paintings"),
]

SITE_RULES: List[Tuple[str, str, str, str, str]] = [
    # Karelia / White Sea / Kanozero
    (r"\b(onega|onego|besov\s*nos|peri\s*nos|karets|karetskiy|бесов|онеж)\b", "Lake Onega", "Karelia", "RU", "stone_age_hunter"),
    (r"\b(zalavruga|belomorsk|vyg\b|white\s*sea|mer\s*blanche|залавруг|беломор)\b", "Zalavruga / White Sea", "Karelia", "RU", "stone_age_hunter"),
    (r"\b(kanozero|umba|канозер|умб)\b", "Kanozero", "Murmansk / Kola", "RU", "stone_age_hunter"),
    (r"\b(karelia|karjala|карел)\b", "Karelia", "Karelia", "RU", "stone_age_hunter"),
    # Finland
    (r"\b(astuvansalmi|värikallio|saraakallio|verla|juusjärvi|kolmiköytisienvuori|salmijärvi|vierunvuori|hauensuoli|imatrankoski|kuhasalo|hiomauurrekivi|jussarö|kalliomaalaus|kalliopiirros|kuppikivi|finland|suomi)\b", "Finland", "Finland", "FI", "stone_age_hunter"),
    # Denmark / Bornholm
    (r"\b(madsebakke|allinge|sandvig|strandbygård|storeløkkebakken|bornholm)\b", "Bornholm", "Bornholm", "DK", "bronze_age_agrarian"),
    (r"\b(engelstrup|sandagergård|gerlev|bjergagergård|olsker|denmark|danmark|skåltegn)\b", "Denmark", "Denmark", "DK", "bronze_age_agrarian"),
    # Norway
    (r"\b(alta|hjemmeluft|jiepmaluokta|kåfjord|amtmannsnes|bergbukten)\b", "Alta", "Finnmark", "NO", "stone_age_hunter"),
    (r"\b(vingen|ausevik|utbjoa|solbakk|rogaland|stavanger)\b", "Western Norway", "Western Norway", "NO", "stone_age_hunter"),
    (r"\b(bøla|bardal|evenhus|leirfall|hegre|hell\b|stykket|holtås|trøndelag|stjørdal|steinkjer)\b", "Trøndelag", "Trøndelag", "NO", "mixed"),
    (r"\b(begby|solberg|kalnes|hornes|bjørnstad|skjeberg|østfold|ringsaker|stein\s*gård|ekeberg|skogerveien)\b", "Eastern Norway", "Eastern Norway", "NO", "bronze_age_agrarian"),
    (r"\b(rødøy|leiknes|alstahaug|nordland)\b", "Nordland", "Nordland", "NO", "stone_age_hunter"),
    # Sweden
    (r"\b(nämforsen|ådals-liden|glösa|norrfors|lycksele|skellefteå|västernorrland)\b", "Northern Sweden", "Northern Sweden", "SE", "stone_age_hunter"),
    (r"\b(tanum|vitlycke|aspeberget|fossum|kville|tossene|brastad|askum|bohuslän|skredsvik)\b", "Bohuslän", "Bohuslän", "SE", "bronze_age_agrarian"),
    (r"\b(fröskog|högsbyn|dalsland|vänersnäs|flyhov|västergötland|vänersborg)\b", "Western Sweden", "Western Sweden", "SE", "bronze_age_agrarian"),
    (r"\b(himmelstalund|norrköping|östra\s*eneby|östergötland)\b", "Östergötland", "Östergötland", "SE", "bronze_age_agrarian"),
    (r"\b(kivik|simrishamn|järrestad|frännarp|skåne|blekinge|lösen)\b", "Southern Sweden", "Southern Sweden", "SE", "bronze_age_agrarian"),
    (r"\b(brandskog|boglösa|enköping|tillinge|björksta|valla|uppland|västmanland|sörmland|kymlinge|slagsta|hägvide|gotland)\b", "Central Sweden", "Central Sweden", "SE", "bronze_age_agrarian"),
    # Scotland / UK / Ireland / Germany / Baltic
    (r"\b(luss|duinish|perthshire|argyll|scotland|kilmartin|ilkl[ey]+|northumberland)\b", "Scotland / Britain", "Britain", "GB", "bronze_age_agrarian"),
    (r"\b(ireland|newgrange|knowth|dowth|boheh|loughcrew)\b", "Ireland", "Ireland", "IE", "stone_age_hunter"),
    (r"\b(rillenstein|schalenstein|rotenburg|wümme|schleswig|rügen|quoltitz|warringholz|germany)\b", "Northern Germany", "Germany", "DE", "bronze_age_agrarian"),
    (r"\b(lithuania|latvia|estonia)\b", "Baltic", "Baltic", "LT", "unknown"),
]

MOTIF_PATTERNS: List[Tuple[str, str]] = [
    ("reindeer", r"\b(reindeer|reinsdyr|ren\b|renar|bølarein|peura)\b"),
    ("elk_moose", r"\b(elk|moose|elg|älg|hirvi|лось)\b"),
    ("bear", r"\b(bear|bjørn|björn|медведь)\b"),
    ("whale_cetacean", r"\b(whale|hval|beluga|dolphin|seal|sel\b|säl|белуха)\b"),
    ("fish", r"\b(fish|fisk|halibut|kveite)\b"),
    ("bird", r"\b(bird|fugl|fågel|swan|svane|crane|trane|joutsen|лебедь)\b"),
    ("horse", r"\b(horse|hest|häst|hevonen)\b"),
    ("snake", r"\b(snake|serpent|slange|orm|käärme)\b"),
    ("bronze_age_ship", r"\b(ship|skepps|skepp|skip\b|skib|laiva|bjørnstad|brandskog)\b"),
    ("stone_age_boat", r"\b(boat|båt|vene|umiak|canoe|лодка)\b"),
    ("skier", r"\b(skier|ski\b|skiløper|skidåkare|лыжник)\b"),
    ("hunter_warrior", r"\b(warrior|kriger|krigare|hunter|jeger|archer)\b"),
    ("lur_blower", r"\b(lur\b|lurblåser|hornblower)\b"),
    ("anthropomorph", r"\b(human|anthropomorph|menneske|människa|ihminen)\b"),
    ("sun_wheel", r"\b(sun\s*wheel|wheel\s*cross|solhjul|solkors|hjulkors|radkreuz)\b"),
    ("footprint", r"\b(footprint|foot\s*sole|shoe\s*sole|fotsåle|fotsula|fodspor|fussbild)\b"),
    ("handprint", r"\b(handprint|håndavtrykk|handavtryck|håndtegn|käsi)\b"),
    ("chariot_plough", r"\b(chariot|wagon|vogn|vagn|plough|plog)\b"),
    ("axe_weapon", r"\b(axe|øks|yxa|yxämne|sword|sverd|svärd|spear)\b"),
    ("geometric_spiral", r"\b(spiral|labyrinth|concentric|circle|cup\s*and\s*ring|skålgrop|skåltegn|älvkvarn|kuppikivi)\b"),
]

DRAWING_SIGNAL_RE = re.compile(
    r"(drawing|tracing|kalkering|kalkert|avritning|avtegning|aftegning|avbildning|"
    r"teikning|tegning|teckning|ritning|skiss|sketch|illustration|plate|plansch|plansje|"
    r"baltzer|montelius|hallström|hallstrom|gjessing|almgren|marstrander|nordén|gottlund|"
    r"ravdonikas|savvateev|nordisk\s*familjebok|fornvännen|som\.\s*10|"
    r"line\s*art|contour|vector|svg|woodcut|engraving|etching|lithograph|kopparstick|gravyr|"
    r"piirros|peitekuva|прорисовка|рисунок|схема)",
    re.IGNORECASE,
)

RUBBING_SIGNAL_RE = re.compile(
    r"\b(rubbing|frottage|frottasje|avgnidning|gnidbild|gnidning|avtrykk|avtryck)\b",
    re.IGNORECASE,
)


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def strip_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def normalize_url_key(url: str) -> str:
    if not url:
        return ""
    u = url.strip()
    if u.startswith("http://"):
        u = "https://" + u[len("http://"):]
    if "upload.wikimedia.org" in u and "?" in u:
        u = u.split("?", 1)[0]
    return u


def load_all_existing_dedup_keys() -> Tuple[Set[str], Set[str], Set[str], int]:
    """Load source_id, raw+normalized download_url, and sha256 across all sibling manifests."""
    ids: Set[str] = set()
    urls: Set[str] = set()
    shas: Set[str] = set()
    manifest_count = 0
    for mp in sorted(SOURCES_DIR.glob("*/manifest.jsonl")):
        if mp.parent == SCRIPT_DIR:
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
                    dl = str(rec["download_url"])
                    urls.add(dl)
                    urls.add(normalize_url_key(dl))
                if rec.get("sha256"):
                    shas.add(str(rec["sha256"]).lower())
    return ids, urls, shas, manifest_count


def is_valid_north_eu_coord(lat: Any, lon: Any) -> bool:
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    if not (49.0 <= la <= 72.0 and -11.0 <= lo <= 45.0):
        return False
    for cla, clo in COUNTRY_CENTROIDS:
        if abs(la - cla) < 1e-4 and abs(lo - clo) < 1e-4:
            return False
    return True


def load_site_coord_lookup() -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    ambiguous: Set[str] = set()

    def register(name: str, coords: Optional[Dict[str, Any]]) -> None:
        if not name or not isinstance(coords, dict):
            return
        lat, lon = coords.get("lat"), coords.get("lon")
        if not is_valid_north_eu_coord(lat, lon):
            return
        key = re.sub(r"\s+", " ", name.strip().lower())
        if len(key) < 5:
            return
        if key in lookup:
            prev = lookup[key]
            if abs(float(prev["lat"]) - float(lat)) > 0.05 or abs(float(prev["lon"]) - float(lon)) > 0.05:
                ambiguous.add(key)
        else:
            lookup[key] = {
                "crs": "EPSG:4326",
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
                "precision": coords.get("precision") or "verified_site_register",
                "provenance": coords.get("provenance") or coords.get("source") or "Local heritage gazetteer",
            }

    for rel in (
        "askeladden_kulturminnesok/sites_norway.jsonl",
        "nordic_neighbours/sites_finland.jsonl",
        "nordic_neighbours/sites_denmark.jsonl",
    ):
        p = SOURCES_DIR / rel
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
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
        if re.search(rf"\b{re.escape(key)}\b", low):
            return dict(coord_lookup[key])
    return None


def infer_country_site_period(text: str, default_country: str = "NORDIC") -> Tuple[str, str, str, str]:
    low = text.lower()
    for pat, site, region, country, period in SITE_RULES:
        if re.search(pat, low, flags=re.IGNORECASE):
            return site, region, country, period
    if re.search(r"\b(norway|norge|norsk|helleristning|bergkunst)\b", low):
        return "Norway", "Norway", "NO", "unknown"
    if re.search(r"\b(sweden|sverige|svensk|hällristning|hällmålning|skålgrop|älvkvarn)\b", low):
        return "Sweden", "Sweden", "SE", "bronze_age_agrarian"
    if re.search(r"\b(denmark|danmark|danish|skåltegn)\b", low):
        return "Denmark", "Denmark", "DK", "bronze_age_agrarian"
    if re.search(r"\b(finland|suomi|finnish)\b", low):
        return "Finland", "Finland", "FI", "stone_age_hunter"
    return default_country, default_country, default_country, "unknown"


def infer_motif_hints(text: str) -> List[str]:
    low = text.lower()
    return [m for m, p in MOTIF_PATTERNS if re.search(p, low)]


def normalize_license(raw: str) -> Tuple[str, str, bool]:
    s = (raw or "").strip()
    low = s.lower()
    if not low or any(x in low for x in ("nc", "nd", "noncommercial", "non-commercial", "noderiv", "restricted", "in copyright", "unknown", "non-free", "all rights reserved")):
        return s or "Unknown", "", False
    if "zero" in low or "cc0" in low or low.endswith("#cc0"):
        return "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", True
    if "public domain" in low or "public-domain" in low or "pdm" in low or low in ("pd", "mark/1.0") or low.startswith("pd-") or low.endswith("#pdm"):
        return "Public Domain", "https://creativecommons.org/publicdomain/mark/1.0/", True
    if "by-sa" in low or "attribution-sharealike" in low or low.endswith("#by-sa"):
        ver = (re.search(r"(\d\.\d)", low) or [None, "4.0"])[1]
        return f"CC BY-SA {ver}", f"https://creativecommons.org/licenses/by-sa/{ver}/", True
    if "cc-by" in low or "cc by" in low or "/by/" in low or low.endswith("#by") or ("attribution" in low and "creative commons" in low):
        ver = (re.search(r"(\d\.\d)", low) or [None, "4.0"])[1]
        return f"CC BY {ver}", f"https://creativecommons.org/licenses/by/{ver}/", True
    if "gfdl" in low or "gnu free documentation" in low:
        return "GFDL", "https://www.gnu.org/licenses/fdl-1.3.en.html", True
    if "fal" in low or "free art license" in low:
        return "FAL", "https://artlibre.org/licence/lal/en/", True
    return s, "", False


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


def is_text_only_sheet(raw_bytes: bytes) -> Tuple[bool, str]:
    """Reject printed prose book pages or dense typed catalog cards lacking large figure geometry."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False, "ok"
    h, w = img.shape
    if w < 300 or h < 300:
        return False, "ok"
    crop = img[int(h * 0.08):int(h * 0.92), int(w * 0.08):int(w * 0.92)]
    _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_frac = float(np.mean(bw > 0))
    if ink_frac < 0.002 or ink_frac > 0.65:
        return False, "ok"

    row_frac = np.mean(bw > 0, axis=1)
    active_rows = row_frac > 0.025
    runs: List[int] = []
    cur = 0
    for val in active_rows:
        if val:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)

    thin_text_bands = sum(1 for r in runs if 5 <= r <= 30)
    tall_figure_bands = sum(1 for r in runs if r >= 65)
    if thin_text_bands >= 9 and tall_figure_bands == 0:
        return True, f"prose_text_sheet:thin={thin_text_bands}"
    return False, "ok"


def inspect_raster_bytes(
    raw_bytes: bytes,
    declared_mt: str,
    *,
    has_drawing_signal: bool = False,
    is_rock_painting: bool = False,
) -> Tuple[bool, int, int, str, str]:
    """Strictly validate raster bytes: keep clean tracings/rubbings, quarantine painted_photo, reject outdoor photos."""
    if len(raw_bytes) < 1800:
        return False, 0, 0, declared_mt, "too_small_bytes"
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            if w < 180 or h < 180:
                return False, w, h, declared_mt, f"too_small_{w}x{h}"
            small = im.convert("RGBA") if im.mode in ("RGBA", "LA") or "transparency" in im.info else im.convert("RGB")
            small.thumbnail((384, 384), Image.Resampling.NEAREST)
            arr_raw = np.array(small, dtype=np.uint8)
    except Exception as exc:
        return False, 0, 0, declared_mt, f"corrupt:{exc}"

    has_alpha_bg = False
    if arr_raw.ndim == 3 and arr_raw.shape[2] == 4:
        alpha = arr_raw[..., 3]
        if float(np.mean(alpha < 25)) >= 0.20:
            has_alpha_bg = True
        a_f = alpha.astype(np.float32)[..., None] / 255.0
        rgb = np.clip(arr_raw[..., :3].astype(np.float32) * a_f + 255.0 * (1.0 - a_f), 0, 255).astype(np.uint8)
    else:
        rgb = arr_raw[..., :3]

    arr = rgb.astype(np.float32)
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    diff = mx - mn
    sat = np.where(mx > 0, diff / np.maximum(mx, 1.0), 0.0)

    mean_sat = float(np.mean(sat))
    white_frac = float(np.mean((arr[..., 0] > 215) & (arr[..., 1] > 215) & (arr[..., 2] > 215) & (diff < 28)))
    light_frac = float(np.mean((arr[..., 0] > 165) & (arr[..., 1] > 165) & (arr[..., 2] > 165)))
    dark_frac = float(np.mean((arr[..., 0] < 140) & (arr[..., 1] < 140) & (arr[..., 2] < 140) & (diff < 35)))
    red_frac = float(np.mean((arr[..., 0] >= 95) & ((arr[..., 0] - arr[..., 1]) >= 35) & ((arr[..., 0] - arr[..., 2]) >= 35) & (sat >= 0.30)))
    muted_red_frac = float(np.mean((arr[..., 0] >= 80) & ((arr[..., 0] - arr[..., 1]) >= 18) & ((arr[..., 0] - arr[..., 2]) >= 18) & (sat >= 0.16)))
    green_frac = float(np.mean((arr[..., 1] >= 70) & ((arr[..., 1] - arr[..., 0]) >= 15) & ((arr[..., 1] - arr[..., 2]) >= 15) & (sat >= 0.20)))
    sky_top = arr[: max(1, arr.shape[0] // 4), :, :]
    sky_frac = float(np.mean((sky_top[..., 2] >= 145) & ((sky_top[..., 2] - sky_top[..., 0]) >= 25) & (sky_top.max(axis=2) >= 150)))

    # Border uniformity distinguishes white-paper graphic tracings from outdoor rock photos
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    bh = max(2, int(round(gray.shape[0] * 0.04)))
    bw = max(2, int(round(gray.shape[1] * 0.04)))
    border_g = np.concatenate([gray[:bh, :].ravel(), gray[-bh:, :].ravel(), gray[:, :bw].ravel(), gray[:, -bw:].ravel()])
    border_s = np.concatenate([sat[:bh, :].ravel(), sat[-bh:, :].ravel(), sat[:, :bw].ravel(), sat[:, -bw:].ravel()])
    border_mad = float(np.median(np.abs(border_g - float(np.median(border_g)))))
    border_med_g = float(np.median(border_g))
    border_med_s = float(np.median(border_s))

    # Pure-white-background graphic tracings (including color-coded Onega tracings or alpha PNGs)
    is_clean_white_graphic = (
        has_alpha_bg
        or (white_frac >= 0.65 and border_med_g >= 225.0 and border_mad <= 8.0 and border_med_s <= 0.10 and green_frac < 0.05)
    )

    if sky_frac > 0.38 or green_frac > 0.20:
        if (red_frac >= 0.012 or muted_red_frac >= 0.020) and not is_rock_painting:
            return True, w, h, "painted_photo", "red_paint_outdoor"
        return False, w, h, "photo_other", "outdoor_scenic_photo"

    if is_clean_white_graphic:
        if white_frac > 0.9995 and not has_alpha_bg:
            return False, w, h, declared_mt, "nearly_blank"
        is_prose, prose_note = is_text_only_sheet(raw_bytes)
        if is_prose:
            return False, w, h, "photo_other", prose_note
        return True, w, h, "bw_tracing", "clean_white_graphic"

    # Reject / quarantine outdoor rock photos BEFORE bw_tracing (pale granite has light_frac >= 0.44!)
    if not has_drawing_signal and white_frac < 0.45:
        if (red_frac >= 0.008 or muted_red_frac >= 0.015) and not is_rock_painting:
            return True, w, h, "painted_photo", "red_paint_granite"
        return False, w, h, "photo_other", f"granite_or_rock_photo:white={white_frac:.2f},mad={border_mad:.1f}"

    if declared_mt == "rubbing_frottage":
        if (red_frac >= 0.012 or muted_red_frac >= 0.020) and not is_rock_painting:
            return True, w, h, "painted_photo", "painted_rubbing"
        if mean_sat < 0.12 and green_frac < 0.02:
            return True, w, h, "rubbing_frottage", "ok"
        return False, w, h, "photo_other", f"color_not_rubbing:sat={mean_sat:.2f}"

    # Inverted white-on-black archival tracing/rubbing (e.g. Brandskogsskeppet)
    if has_drawing_signal and mean_sat < 0.08 and dark_frac >= 0.60 and light_frac >= 0.015 and green_frac < 0.01:
        return True, w, h, "rubbing_frottage", "inverted_dark_plate"

    # Historical engraving / lithograph plate (e.g. Bohuslän Som. 10., Wellcome Duinish)
    if has_drawing_signal and mean_sat < 0.11 and light_frac >= 0.35 and dark_frac >= 0.02 and green_frac < 0.01 and muted_red_frac < 0.012:
        is_prose, prose_note = is_text_only_sheet(raw_bytes)
        if is_prose:
            return False, w, h, "photo_other", prose_note
        return True, w, h, "bw_tracing", "historical_plate"

    # Standard grayscale B&W line tracing on light/white paper (uniform paper border or high white_frac)
    if (
        mean_sat < 0.10
        and white_frac >= 0.48
        and light_frac >= 0.55
        and dark_frac >= 0.0004
        and white_frac <= 0.9995
        and green_frac < 0.01
        and muted_red_frac < 0.010
        and (border_mad <= 14.0 or white_frac >= 0.60)
    ):
        is_prose, prose_note = is_text_only_sheet(raw_bytes)
        if is_prose:
            return False, w, h, "photo_other", prose_note
        return True, w, h, "bw_tracing", "ok"

    # Quarantine outdoor rock photos with modern red/ochre paint
    if (red_frac >= 0.010 or muted_red_frac >= 0.018) and not is_rock_painting:
        return True, w, h, "painted_photo", "red_paint_detected"

    return False, w, h, "photo_other", f"not_tracing:sat={mean_sat:.2f},light={light_frac:.2f},white={white_frac:.2f}"


# ---------------------------------------------------------------------------
# 1. Wikimedia Commons Deep Neighbours & North-Europe Collector
# ---------------------------------------------------------------------------

def collect_wikimedia_deep(
    session: requests.Session,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    print("[1/3] Deep-crawling Wikimedia Commons categories, caches, Wikipedia & searches...", flush=True)
    titles: Dict[str, str] = {}

    def add_title(t: str, chint: str) -> None:
        if not t.startswith("File:"):
            return
        low = t.lower()
        if any(x in low for x in ("commons-logo", "wikidata", "ambox", "edit-clear", "flag_of", "flag of", "location_map", "map_of", "coat_of_arms", "coat of arms", "vapen", "herald", "density-km2")):
            return
        titles.setdefault(t, chint)

    # A. Walk target categories
    visited_cats: Set[str] = set()
    queue: deque[Tuple[str, str, int]] = deque()
    for cat, chint, depth in WM_SEED_CATEGORIES:
        if cat not in visited_cats:
            visited_cats.add(cat)
            queue.append((cat, chint, depth))

    while queue:
        cat, chint, rem_d = queue.popleft()
        cmcont = None
        while True:
            params: Dict[str, Any] = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmtype": "file|subcat" if rem_d > 0 else "file",
                "cmlimit": 500,
                "format": "json",
                "formatversion": 2,
            }
            if cmcont:
                params["cmcontinue"] = cmcont
            try:
                r = session.get("https://commons.wikimedia.org/w/api.php", params=params, timeout=20)
                if not r.ok:
                    break
                data = r.json()
            except Exception:
                break
            for m in data.get("query", {}).get("categorymembers", []):
                if m.get("ns") == 6:
                    add_title(m["title"], chint)
                elif m.get("ns") == 14 and rem_d > 0:
                    sub = m["title"]
                    low = sub.lower()
                    if any(b in low for b in ("runestone", "runesten", "museum", "visitor", "sign", "map", "herald", "flag", "siberia", "altai", "tomskaya", "shishkinskye", "pegtymel", "maikop", "khakassia", "buryatia", "tyva")):
                        continue
                    if sub not in visited_cats:
                        visited_cats.add(sub)
                        queue.append((sub, chint, rem_d - 1))
            cmcont = data.get("continue", {}).get("cmcontinue")
            if not cmcont:
                break
            time.sleep(0.06)

    # B. Wikipedia embedded images
    for lang, art in WIKIPEDIA_ARTICLES:
        try:
            r = session.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={"action": "query", "titles": art, "prop": "images", "imlimit": 500, "format": "json", "formatversion": 2},
                timeout=15,
            )
            if r.ok:
                for p in r.json().get("query", {}).get("pages", []):
                    for im in p.get("images", []):
                        t = im["title"]
                        if ":" in t:
                            t = "File:" + t.split(":", 1)[1]
                        add_title(t, "NORDIC")
        except Exception:
            pass

    # C. CirrusSearch queries
    for q, chint in WM_SEARCH_QUERIES:
        try:
            r = session.get(
                "https://commons.wikimedia.org/w/api.php",
                params={"action": "query", "list": "search", "srnamespace": 6, "srsearch": q, "srlimit": 50, "format": "json", "formatversion": 2},
                timeout=15,
            )
            if r.ok:
                for h in r.json().get("query", {}).get("search", []):
                    add_title(h["title"], chint)
            time.sleep(0.1)
        except Exception:
            pass

    # D. Uncrawled non-JPG / drawing-candidate entries from wikimedia_full/catalog_all.jsonl & discovery_cache.json
    cat_p = SOURCES_DIR / "wikimedia_full" / "catalog_all.jsonl"
    if cat_p.exists():
        for line in cat_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source_id") in existing_ids:
                continue
            ext = str(r.get("download_url") or "").split("?")[0].rsplit(".", 1)[-1].lower()
            blob = f"{r.get('title','')} {r.get('description','')}".lower()
            if (
                r.get("media_type") in ("svg_vector", "bw_tracing", "rubbing_frottage")
                or ext in ("svg", "png", "tif", "tiff", "gif")
                or DRAWING_SIGNAL_RE.search(blob)
                or RUBBING_SIGNAL_RE.search(blob)
            ):
                u = str(r.get("source_url") or "")
                if "/wiki/File:" in u:
                    add_title("File:" + unquote(u.split("/wiki/File:", 1)[1]).replace("_", " "), r.get("country") or "NORDIC")

    dc_p = SOURCES_DIR / "wikimedia_full" / "discovery_cache.json"
    if dc_p.exists():
        for c in json.loads(dc_p.read_text(encoding="utf-8")):
            sid = f"wikimedia_{c.get('pageid')}"
            if sid in existing_ids:
                continue
            t = str(c.get("title") or "")
            mime = str(c.get("mime") or "")
            if mime in ("image/svg+xml", "image/png", "image/tiff", "image/gif") or DRAWING_SIGNAL_RE.search(t) or RUBBING_SIGNAL_RE.search(t):
                add_title(t, (c.get("country_hints") or ["NORDIC"])[0])

    all_titles = sorted(titles.keys())
    print(f"  Wikimedia candidate titles gathered: {len(all_titles)} across {len(visited_cats)} categories", flush=True)

    cands: List[Dict[str, Any]] = []
    for i in range(0, len(all_titles), 30):
        batch = all_titles[i:i + 30]
        try:
            r = session.post(
                "https://commons.wikimedia.org/w/api.php",
                data={
                    "action": "query",
                    "titles": "|".join(batch),
                    "prop": "imageinfo|categories|coordinates",
                    "iiprop": "url|size|mime|extmetadata|user",
                    "cllimit": "max",
                    "clshow": "!hidden",
                    "format": "json",
                    "formatversion": 2,
                },
                timeout=25,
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
            ii = p["imageinfo"][0]
            dl_url = ii.get("url") or ""
            if sid in existing_ids or dl_url in existing_urls or normalize_url_key(dl_url) in existing_urls:
                continue
            mime = ii.get("mime", "")
            if mime not in ("image/svg+xml", "image/png", "image/jpeg", "image/tiff", "image/gif"):
                continue
            size = int(ii.get("size") or 0)
            if size <= 0 or size > 25_000_000:
                continue

            ext = ii.get("extmetadata") or {}
            if strip_html(str((ext.get("NonFree") or {}).get("value", ""))).lower() in ("true", "1", "yes"):
                continue
            lic_raw = strip_html(str((ext.get("LicenseShortName") or ext.get("UsageTerms") or ext.get("License") or {}).get("value", "")))
            lic_name, lic_url, comm_ok = normalize_license(lic_raw)
            if not comm_ok:
                continue

            title = p["title"]
            cats = " | ".join(c["title"] for c in p.get("categories", []))
            desc = strip_html(str((ext.get("ImageDescription") or {}).get("value", "")))[:550]
            creator = strip_html(str((ext.get("Artist") or {}).get("value", "")))[:180] or ii.get("user", "Wikimedia Contributor")
            combo = f"{title} {desc} {cats}"

            if NON_NORTH_EUROPEAN_RE.search(combo) or JUNK_ITEM_RE.search(f"{title} {cats}"):
                continue
            if not re.search(
                r"(?i)(petroglyph|helleristning|hällristning|kalliomaalaus|kalliopiirros|"
                r"bergkunst|hällmålning|rock\s*art|rock\s*carving|rock\s*painting|cup\s*and\s*ring|"
                r"cup-marked|skålgrop|skåltegn|älvkvarn|kuppikivi|hiomauurrekivi|петроглиф|"
                r"наскальн|bølarein|kivik|nämforsen|vingen|madsebakke|zalavruga|kanozero|"
                r"onega|onego|besov\s*nos|peri\s*nos|karets)",
                combo,
            ):
                continue

            is_svg = mime == "image/svg+xml"
            has_rub = bool(RUBBING_SIGNAL_RE.search(combo))
            has_draw = bool(DRAWING_SIGNAL_RE.search(combo)) or ("drawings of petroglyphs" in cats.lower())
            is_non_jpg = mime in ("image/svg+xml", "image/png", "image/tiff", "image/gif")
            # Skip obvious outdoor .jpg photographs that carry zero drawing/rubbing/plate signals to avoid Wikimedia 429s
            if not (is_svg or has_rub or has_draw or is_non_jpg):
                continue
            mt = "svg_vector" if is_svg else ("rubbing_frottage" if has_rub else "bw_tracing")

            chint = titles.get(title, "NORDIC")
            site, region, country, period = infer_country_site_period(combo, chint)
            if country not in ALLOWED_COUNTRIES:
                continue

            coords = None
            if p.get("coordinates"):
                c0 = p["coordinates"][0]
                if is_valid_north_eu_coord(c0.get("lat"), c0.get("lon")):
                    coords = {
                        "crs": "EPSG:4326",
                        "lat": round(float(c0["lat"]), 6),
                        "lon": round(float(c0["lon"]), 6),
                        "precision": "wikimedia_page_coordinates",
                        "provenance": "Wikimedia Commons API",
                    }
            if coords is None:
                lat_raw = (ext.get("GPSLatitude") or {}).get("value")
                lon_raw = (ext.get("GPSLongitude") or {}).get("value")
                if lat_raw is not None and lon_raw is not None:
                    lat_s = strip_html(str(lat_raw))
                    lon_s = strip_html(str(lon_raw))
                    if is_valid_north_eu_coord(lat_s, lon_s):
                        coords = {
                            "crs": "EPSG:4326",
                            "lat": round(float(lat_s), 6),
                            "lon": round(float(lon_s), 6),
                            "precision": "exif_gps",
                            "provenance": "Wikimedia Commons EXIF GPS extmetadata",
                        }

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
                "download_url": dl_url,
                "creator": creator,
                "license": lic_name,
                "license_url": lic_url,
                "commercial_ok": True,
                "_has_draw_signal": has_draw or is_svg or has_rub,
                "_is_rock_painting": "rock painting" in combo.lower() or "kalliomaalaus" in combo.lower() or "hällmålning" in combo.lower(),
            })
        time.sleep(0.06)

    print(f"  Wikimedia candidates after metadata filter: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# 2. Europeana Open API Per-Provider Neighbours & North-Europe Collector
# ---------------------------------------------------------------------------

def collect_europeana_neighbours(
    session: requests.Session,
    existing_ids: Set[str],
    existing_urls: Set[str],
    coord_lookup: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    print("[2/3] Querying Europeana open API across Nordic & North European providers...", flush=True)
    provider_queries: List[Tuple[str, str, int]] = [
        ("raa_pub", 'DATA_PROVIDER:"Swedish National Heritage Board" AND (kalkering OR avritning OR frottage OR gnidbild)', 400),
        ("bohuslan", 'DATA_PROVIDER:"Bohuslän Museum" AND (hällristning OR hällmålning OR skålgrop)', 500),
        ("vanersborg", 'DATA_PROVIDER:"Vänersborgs museum" AND (hällristning OR hällmålning OR skålgrop)', 250),
        ("vastmanland", 'DATA_PROVIDER:"Västmanland County Museum" AND (hällristning OR hällmålning OR skålgrop)', 150),
        ("upplands", 'DATA_PROVIDER:"Upplands Museum" AND (hällristning OR hällmålning OR skålgrop)', 100),
        ("sormland", 'DATA_PROVIDER:"Sörmland Museum" AND (hällristning OR hällmålning OR skålgrop)', 100),
        ("kalmar", 'DATA_PROVIDER:"Kalmar County Museum" AND (hällristning OR hällmålning OR skålgrop)', 100),
        ("vastergotland", 'DATA_PROVIDER:"Västergötlands Museum" AND (hällristning OR hällmålning OR skålgrop)', 100),
        ("skelleftea", 'DATA_PROVIDER:"Skelleftea museum" AND (hällristning OR hällmålning OR skålgrop)', 250),
        ("other_se", '(DATA_PROVIDER:"Malmö Museum" OR DATA_PROVIDER:"Blekinge Museum" OR DATA_PROVIDER:"Museum of Gothenburg" OR DATA_PROVIDER:"Kulturparken Småland" OR DATA_PROVIDER:"Västernorrlands museum") AND (hällristning OR hällmålning OR skålgrop)', 100),
        ("fi_museovirasto", 'DATA_PROVIDER:"Finnish Heritage Agency" AND (kalliomaalaus OR kalliopiirros OR kuppikivi)', 950),
        ("fi_lusto", 'DATA_PROVIDER:"Lusto - The Finnish Forest Museum" AND (kalliopiirros OR kalliomaalaus)', 50),
        ("dk_kuas", 'DATA_PROVIDER:"The Danish Agency for Culture" AND (helleristning OR skåltegn OR Madsebakke OR Bornholm)', 200),
        ("no_museums", '(DATA_PROVIDER:"Glomdal Museum" OR DATA_PROVIDER:"Domkirkeodden" OR DATA_PROVIDER:"Museum in Nord-Østerdalen") AND (helleristning OR bergkunst)', 100),
        ("wellcome", 'DATA_PROVIDER:"Wellcome Collection" AND ("rock carving" OR "rock art" OR petroglyph OR "cup and ring" OR "cup marked" OR "cup-marked")', 50),
        ("baltic_de", '(DATA_PROVIDER:"Estonian National Heritage Board" OR DATA_PROVIDER:"District Archeology Rotenburg (Wümme)") AND (Rillenstein OR petroglyph OR rock)', 50),
    ]

    raw_items: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for tag, q, max_rows in provider_queries:
        start = 1
        got = 0
        while got < max_rows:
            rows = min(100, max_rows - got)
            try:
                r = session.get(
                    "https://api.europeana.eu/record/v2/search.json",
                    params={
                        "wskey": "api2demo",
                        "query": q,
                        "reusability": "open",
                        "media": "true",
                        "rows": rows,
                        "start": start,
                        "profile": "rich",
                    },
                    timeout=20,
                )
                if not r.ok:
                    break
                items = r.json().get("items") or []
                if not items:
                    break
                for it in items:
                    eid = it.get("id")
                    if eid and eid not in raw_items:
                        raw_items[eid] = (tag, it)
                got += len(items)
                start += len(items)
                if len(items) < rows:
                    break
                time.sleep(0.08)
            except Exception:
                break

    print(f"  Europeana unique raw items fetched: {len(raw_items)}", flush=True)
    cands: List[Dict[str, Any]] = []
    for eid, (tag, it) in raw_items.items():
        sid = "europeana_" + eid.strip("/").replace("/", "_")
        if sid in existing_ids:
            continue
        providers = " ".join(it.get("dataProvider") or [])
        if any(s in providers.lower() for s in ("wikimedia", "shfa", "swedish rock art research archives")):
            continue

        rights_list = it.get("rights") or []
        lic_name, lic_url, comm_ok = normalize_license(rights_list[0] if rights_list else "")
        if not comm_ok:
            continue

        shown_by = (it.get("edmIsShownBy") or [None])[0]
        preview = (it.get("edmPreview") or [None])[0]
        if shown_by and "mpfinlandrepox.zetcom.app" in shown_by:
            dl_url = preview
        else:
            dl_url = shown_by or preview
        if not dl_url:
            continue
        if dl_url.startswith("http://mm.dimu.org"):
            dl_url = "https://" + dl_url[len("http://"):]
        if "iiif.wellcomecollection.org/image/" in dl_url and "/full/" in dl_url:
            dl_url = re.sub(r"/full/[^/]+/0/default\.jpg$", "/full/full/0/default.jpg", dl_url)

        # Strict rejection of FMIS handwritten/typed archival inventory notebook pages
        if "fmis.raa.se" in dl_url.lower() or "bebyggelseregistret.raa.se" in dl_url.lower():
            continue
        if tag == "raa_pub" and "pub.raa.se" not in dl_url.lower():
            continue
        if "pub.raa.se" in dl_url.lower() and "/visning/" in dl_url.lower():
            # /visning/1 under church/runestone queries are murals/gravestones; only keep /original or explicit rock-art
            pass

        if dl_url in existing_urls or normalize_url_key(dl_url) in existing_urls:
            continue

        title = str((it.get("title") or ["Nordic rock-art record"])[0]).strip()
        desc = " ".join(str(x) for x in (it.get("dcDescription") or [title])).strip()[:500]
        spatial = " ".join(str(x) for x in (it.get("dctermsSpatial") or [])).strip()
        combo = f"{title} {desc} {spatial} {providers}"
        low = combo.lower()

        if NON_NORTH_EUROPEAN_RE.search(combo) or JUNK_ITEM_RE.search(combo):
            continue
        if tag == "raa_pub" and "/original" not in dl_url.lower():
            if not any(k in low for k in ("hällristning", "hällmålning", "skålgrop", "älvkvarn")):
                continue

        eu_countries = [str(x).lower() for x in (it.get("country") or [])]
        def_c = (
            "FI" if ("finland" in eu_countries or tag.startswith("fi_")) else
            ("DK" if ("denmark" in eu_countries or tag == "dk_kuas") else
             ("NO" if ("norway" in eu_countries or tag == "no_museums") else
              ("GB" if "united kingdom" in eu_countries else
               ("DE" if "germany" in eu_countries else
                ("EE" if "estonia" in eu_countries else "SE")))))
        )
        site, region, country, period = infer_country_site_period(combo, def_c)
        if "scandinavia" in low and country == "GB":
            country, site, region = "NORDIC", "Scandinavia", "Scandinavia"
        if country not in ALLOWED_COUNTRIES:
            continue

        coords = None
        if it.get("edmPlaceLatitude") and it.get("edmPlaceLongitude"):
            la, lo = it["edmPlaceLatitude"][0], it["edmPlaceLongitude"][0]
            if is_valid_north_eu_coord(la, lo):
                coords = {
                    "crs": "EPSG:4326",
                    "lat": round(float(la), 6),
                    "lon": round(float(lo), 6),
                    "precision": "europeana_place",
                    "provenance": "Europeana API",
                }
        if coords is None:
            coords = match_site_coords(combo, coord_lookup)

        has_rub = bool(RUBBING_SIGNAL_RE.search(combo))
        has_draw = bool(DRAWING_SIGNAL_RE.search(combo))
        mt = "rubbing_frottage" if has_rub else "bw_tracing"
        is_painting = any(k in low for k in ("kalliomaalaus", "hällmålning", "rock painting"))

        cands.append({
            "source_id": sid,
            "source_archive": "europeana",
            "title": title,
            "description": f"{desc[:440]} (Provider: {providers})",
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
            "_has_draw_signal": has_draw or has_rub,
            "_is_rock_painting": is_painting,
        })

    print(f"  Europeana candidates after metadata filter: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# 3. Nationalmuseet Denmark (samlinger.natmus.dk) Collector
# ---------------------------------------------------------------------------

def collect_natmus_dk(
    session: requests.Session,
    existing_ids: Set[str],
    existing_urls: Set[str],
    coord_lookup: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    print("[3/3] Querying Nationalmuseet Denmark (samlinger.natmus.dk)...", flush=True)
    keywords = [
        "helleristning",
        "helleristninger",
        "helleristningssten",
        "skåltegn",
        "skålgrube",
        "håndtegn",
        "sandagergård",
        "engelstrup",
        "madsebakke",
        "bjergagergård",
    ]
    hits_by_url: Dict[str, Dict[str, Any]] = {}
    for kw in keywords:
        for offset in (0, 50, 100):
            try:
                r = session.get(
                    "https://samlinger.natmus.dk/api/assetbrowse",
                    params={"keyword": kw, "size": 50, "from": offset},
                    timeout=15,
                )
                if not r.ok:
                    break
                hits = r.json().get("hits") or []
                if not hits:
                    break
                for h in hits:
                    u = h.get("url")
                    if u and u not in hits_by_url:
                        hits_by_url[u] = h
                if len(hits) < 50:
                    break
                time.sleep(0.06)
            except Exception:
                break

    cands: List[Dict[str, Any]] = []
    for path, h in hits_by_url.items():
        title = str(h.get("title") or "").strip()
        low = title.lower()
        if NON_NORTH_EUROPEAN_RE.search(low) or JUNK_ITEM_RE.search(low):
            continue
        if any(b in low for b in ("frihedsmuse", "bondegård", "laesø", "læsø", "mapa de", "takoffer", "høhøst", "ryttere på saddel", "munkesten", "kalundborg", "seglstampe")):
            continue
        if "/fhm/" in path or "/es/" in path:
            continue

        asset_num = path.rsplit("/", 1)[-1]
        coll = path.strip("/").split("/")[0]
        sid = f"natmus_dk_{coll}_{asset_num}"
        page_url = f"https://samlinger.natmus.dk{path}"
        dl_url = f"{page_url}.jpg"
        if sid in existing_ids or dl_url in existing_urls:
            continue

        try:
            pr = session.get(page_url, timeout=12)
            if not pr.ok:
                continue
        except Exception:
            continue
        m_lic = re.search(r"https?://creativecommons\.org/[^\s\"'<>]+", pr.text, re.I)
        lic_name, lic_url, comm_ok = normalize_license(m_lic.group(0) if m_lic else "")
        if not comm_ok:
            continue

        site, region, country, period = infer_country_site_period(title, "DK")
        if country not in ("DK", "SE", "NO"):
            country = "DK"
        coords = match_site_coords(title, coord_lookup)
        has_draw = bool(DRAWING_SIGNAL_RE.search(title))
        has_rub = bool(RUBBING_SIGNAL_RE.search(title))

        cands.append({
            "source_id": sid,
            "source_archive": "nationalmuseet",
            "title": title,
            "description": f"Nationalmuseet Denmark collection item ({coll}): {title}",
            "site": site,
            "region": region,
            "country": country,
            "period": period if period != "unknown" else "bronze_age_agrarian",
            "media_type": "rubbing_frottage" if has_rub else "bw_tracing",
            "motif_hints": infer_motif_hints(title),
            "coordinates": coords,
            "source_url": page_url,
            "download_url": dl_url,
            "creator": "Nationalmuseet (Danmark)",
            "license": lic_name,
            "license_url": lic_url,
            "commercial_ok": True,
            "_has_draw_signal": has_draw or has_rub,
            "_is_rock_painting": False,
        })

    print(f"  Nationalmuseet DK candidates after metadata filter: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# Main Download, Quality Gate, Dedup & Verification
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.time()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
    for d in (RAW_DIR, QUARANTINE_DIR):
        for p in list(d.iterdir()):
            if p.is_file():
                p.unlink(missing_ok=True)

    existing_ids, existing_urls, existing_shas, mcount = load_all_existing_dedup_keys()
    coord_lookup = load_site_coord_lookup()
    print(f"Baseline dedup loaded across {mcount} sibling manifests: ids={len(existing_ids)}, urls={len(existing_urls)}, sha256={len(existing_shas)}", flush=True)

    session = make_session()
    all_cands: List[Dict[str, Any]] = []
    all_cands.extend(collect_wikimedia_deep(session, existing_ids, existing_urls))
    all_cands.extend(collect_europeana_neighbours(session, existing_ids, existing_urls, coord_lookup))
    all_cands.extend(collect_natmus_dk(session, existing_ids, existing_urls, coord_lookup))

    uniq_cands: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    seen_urls: Set[str] = set()
    pre_dedup = 0
    for c in all_cands:
        sid = c["source_id"]
        dl = c["download_url"]
        norm_dl = normalize_url_key(dl)
        if not dl or sid in existing_ids or dl in existing_urls or norm_dl in existing_urls or sid in seen_ids or dl in seen_urls or norm_dl in seen_urls:
            pre_dedup += 1
            continue
        seen_ids.add(sid)
        seen_urls.add(dl)
        seen_urls.add(norm_dl)
        uniq_cands.append(c)

    print(f"Processing {len(uniq_cands)} unique candidates (pre-deduped {pre_dedup})...", flush=True)
    stats: Counter[str] = Counter()
    manifest_records: List[Dict[str, Any]] = []

    def process_one(c: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], str]:
        sid = c["source_id"]
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", sid)
        is_svg = c["media_type"] == "svg_vector" or c["download_url"].split("?")[0].lower().endswith(".svg")

        sess = make_session()
        is_wm = "wikimedia.org" in c["download_url"]
        resp = None
        for attempt in range(4):
            try:
                time.sleep(0.45 if is_wm else 0.08)
                r = sess.get(c["download_url"], timeout=30)
                if r.status_code == 200:
                    resp = r
                    break
                if r.status_code == 429:
                    if is_wm and attempt < 3:
                        time.sleep(2.5 * (attempt + 1))
                        continue
                    return "rate_limit", None, "http_429"
                if r.status_code == 403:
                    return "rate_limit", None, "http_403"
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
            ok, w, h, refined_mt, reason = inspect_raster_bytes(
                raw_bytes,
                c["media_type"],
                has_drawing_signal=bool(c.get("_has_draw_signal")),
                is_rock_painting=bool(c.get("_is_rock_painting")),
            )
            ct = (resp.headers.get("content-type") or "").lower()
            url_ext = Path(urlparse(c["download_url"]).path).suffix.lower()
            if "png" in ct or url_ext == ".png":
                ext = ".png"
            elif "webp" in ct or url_ext == ".webp":
                ext = ".webp"
            elif "tif" in ct or url_ext in (".tif", ".tiff"):
                ext = ".tif"
            elif "gif" in ct or url_ext == ".gif":
                ext = ".gif"
            else:
                ext = ".jpg"

        if not ok:
            return "reject", None, reason.split(":")[0]

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        quarantined = refined_mt == "painted_photo"
        fname = f"{safe}{ext}"
        target_dir = QUARANTINE_DIR if quarantined else RAW_DIR
        (target_dir / fname).write_bytes(raw_bytes)

        chron = resolve_chronology(
            site=c["site"],
            region=c["region"],
            country=c["country"],
            period=c["period"],
            title=c["title"],
            description=c["description"],
            motif_hints=c["motif_hints"],
        )
        rel_path = f"sources/neighbours_wave4/{'quarantine_raw' if quarantined else 'raw'}/{fname}"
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

    done = 0
    wm_cands = [c for c in uniq_cands if "wikimedia.org" in c["download_url"]]
    other_cands = [c for c in uniq_cands if "wikimedia.org" not in c["download_url"]]

    def handle_result(st: str, rec: Optional[Dict[str, Any]], reason: str) -> None:
        if st != "ok" or rec is None:
            stats[f"reject_{reason}"] += 1
            return
        sha = rec["sha256"]
        if sha in existing_shas:
            (HELLER_DIR / rec["raw_path"]).unlink(missing_ok=True)
            stats["dedup_sha256"] += 1
            return
        existing_shas.add(sha)
        manifest_records.append(rec)

    for c in wm_cands:
        done += 1
        st, rec, reason = process_one(c)
        handle_result(st, rec, reason)
        if done % 50 == 0:
            print(f"  Progress (Wikimedia): {done}/{len(uniq_cands)} | kept={len(manifest_records)} ({time.time()-t0:.1f}s)", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(process_one, c) for c in other_cands]
        for fut in as_completed(futs):
            done += 1
            st, rec, reason = fut.result()
            handle_result(st, rec, reason)
            if done % 100 == 0 or done == len(uniq_cands):
                print(f"  Progress: {done}/{len(uniq_cands)} | kept={len(manifest_records)} ({time.time()-t0:.1f}s)", flush=True)

    # Refresh sibling dedup keys right before finalizing in case sibling workers finished concurrently
    fresh_ids, fresh_urls, fresh_shas, fresh_mcount = load_all_existing_dedup_keys()
    final_records: List[Dict[str, Any]] = []
    for rec in manifest_records:
        if (
            rec["source_id"] in fresh_ids
            or rec["download_url"] in fresh_urls
            or normalize_url_key(rec["download_url"]) in fresh_urls
            or rec["sha256"] in fresh_shas
        ):
            (HELLER_DIR / rec["raw_path"]).unlink(missing_ok=True)
            stats["dedup_concurrent_sibling"] += 1
            continue
        final_records.append(rec)

    final_records.sort(key=lambda r: (r["country"], r["source_archive"], r["media_type"], r["source_id"]))
    tmp_m = SCRIPT_DIR / "manifest.jsonl.tmp"
    with tmp_m.open("w", encoding="utf-8") as fh:
        for r in final_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_m, MANIFEST_PATH)

    # Verify 100% SHA-256 on disk
    sha_ok = 0
    sha_fail = 0
    for r in final_records:
        fp = HELLER_DIR / r["raw_path"]
        if fp.exists() and hashlib.sha256(fp.read_bytes()).hexdigest() == r["sha256"]:
            sha_ok += 1
        else:
            sha_fail += 1

    summary = {
        "schema_version": "1.0.0",
        "elapsed_seconds": round(time.time() - t0, 2),
        "baseline_manifests_checked": fresh_mcount,
        "candidates_discovered": len(all_cands),
        "candidates_after_id_url_dedup": len(uniq_cands),
        "manifest_total": len(final_records),
        "traceable_total": sum(1 for r in final_records if r.get("traceable")),
        "quarantined_painted_photo": sum(1 for r in final_records if r.get("quarantined")),
        "geolocated_epsg4326": sum(1 for r in final_records if r.get("coordinates") is not None),
        "dated_total": sum(1 for r in final_records if r.get("date_from_year") is not None),
        "by_country": dict(Counter(r["country"] for r in final_records)),
        "by_archive": dict(Counter(r["source_archive"] for r in final_records)),
        "by_media_type": dict(Counter(r["media_type"] for r in final_records)),
        "by_license": dict(Counter(r["license"] for r in final_records)),
        "sha256_integrity": {"verified_ok": sha_ok, "sha256_mismatch": sha_fail},
        "reject_and_dedup_stats": dict(stats),
    }
    STATS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
