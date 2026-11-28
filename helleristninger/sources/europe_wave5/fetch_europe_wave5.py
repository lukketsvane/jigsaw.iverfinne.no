#!/usr/bin/env python3
"""
Europe Wave 5 Open-Archive Harvester (helleristninger/sources/europe_wave5/).

Ring 2 — Greater Europe & Northern Eurasia Expansion:
  - Alpine Europe: Valcamonica (IT: Naquane, Cemmo, Luine, Foppe di Nadro,
    Ossimo, Bagnolo, Capo di Ponte) & Mont Bégo / Vallée des Merveilles (FR)
  - Atlantic Europe: Britain & Ireland cup-and-ring & passage-tomb rock art
    (GB/IE: Kilmartin, Northumberland, Yorkshire, Perthshire, Newgrange, Knowth,
    Dowth, Loughcrew)
  - Iberian Peninsula: Galicia, Vale do Côa, Siega Verde, Extremadura, Canary
    Islands (ES/PT)
  - Karelia & White Sea: Lake Onega (Besov Nos, Peri Nos, Karetskiy), White Sea
    (Zalavruga, Besovy Sledki), Kanozero (RU)
  - Caucasus & Central Asia: Gobustan (AZ), Tamgaly (KZ), Ughtasar (AM),
    Saimaluu-Tash (KG)
  - Siberia, Altai & Minusinsk: Tomskaya Pisanitsa, Shishkinskye Pisanitsy,
    Pegtymel, Khakassia / Minusinsk, Altai Mountains, Buryatia, Mongolia (RU/MN)

Sources:
  1. Wikimedia Commons API (category traversal + Wikipedia embedded images +
     CirrusSearch; polite time.sleep(0.35) + exponential backoff on 429, halts
     cleanly if >20% 429).
  2. Europeana Open API (reusability=open, CC0 / PDM / CC BY / CC BY-SA,
     excluding botanical/herbarium & SHFA/Wikimedia).
  3. Zenodo Open Access API (non-SHFA open CC BY / CC0 rock-art image & 3D
     render files).

Strict deduplication by source_id, normalized download_url, and SHA-256 against
all existing manifests in helleristninger/sources/*/manifest.jsonl.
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
METADATA_DIR = HELLER_DIR / "metadata"

if str(METADATA_DIR) not in sys.path:
    sys.path.insert(0, str(METADATA_DIR))

from chronology import resolve_chronology  # noqa: E402

RAW_DIR = SCRIPT_DIR / "raw"
QUARANTINE_DIR = SCRIPT_DIR / "quarantine_raw"
MANIFEST_PATH = SCRIPT_DIR / "manifest.jsonl"
STATS_PATH = SCRIPT_DIR / "europe_wave5_stats.json"

USER_AGENT = (
    "HelleristningerCorpusHarvester/2.2 "
    "(https://jigsaw.iverfinne.no; academic-cultural-heritage-research) "
    "python-requests"
)

ALLOWED_COUNTRIES = {
    "IT", "FR", "CH", "AT",
    "GB", "IE",
    "ES", "PT",
    "RU", "AZ", "KZ", "AM", "KG", "UZ", "MN", "GE",
    "DE", "PL", "LT", "LV", "EE",
}

OUT_OF_SCOPE_RE = re.compile(
    r"\b(utah|arizona|new\s*mexico|california|nevada|texas|fremont|colorado|"
    r"mesa\s*verde|virgin\s*islands|st\.?\s*john|reef\s*bay|manabao|peru|"
    r"toro\s*muerto|chile|atacama|patagonia|argentina|brazil|serra\s*da\s*capivara|"
    r"pedra\s*do\s*ing[aá]|mexico|nova\s*scotia|kejemkoojic|ontario|peterborough|"
    r"hawaii|rapa\s*nui|easter\s*island|australia|murujuga|burrup|kakadu|"
    r"new\s*zealand|tassili|acacus|messak|dabous|sahara|twyfelfontein|namibia|"
    r"south\s*africa|jubbah|shuwaymis|negev|wadi\s*rum|oman|palestine|gezer|"
    r"bangudae|korea|bhimbetka|edakkal|india|helan|yinshan|japan|hokkaido)\b",
    re.IGNORECASE,
)

JUNK_RE = re.compile(
    r"\b(coat\s*of\s*arms|heraldry|flag\s*of|flag_of|location\s*map|overview\s*map|"
    r"locator\s*map|relief\s*map|municipality|province\s*of|commune\s*of|"
    r"botanical|herbarium|flora|orchid|fungi|beetle|diptera|lepidoptera|"
    r"museum\s*building|entrance|parking|ticket|signpost|information\s*board|"
    r"plaque|brochure|panorama|landscape|valley\s*view|scenery|selfie|tourist|"
    r"visitor|excursion|bus|train|hotel|church|cathedral|mosque|stamp|coin|logo|"
    r"book\s*cover|portada|roman\s*brooch|roman\s*box|medieval\s*mount)\b",
    re.IGNORECASE,
)

WM_SEED_CATEGORIES: List[Tuple[str, str, int]] = [
    # Valcamonica & Alpine Europe
    ("Category:Rock art in Valcamonica", "IT", 2),
    ("Category:Rock carvings in Valcamonica", "IT", 2),
    ("Category:Petroglyphs in Italy", "IT", 2),
    ("Category:Drawings of petroglyphs in Italy", "IT", 1),
    ("Category:Naquane", "IT", 1),
    ("Category:Cemmo", "IT", 1),
    ("Category:Luine", "IT", 1),
    ("Category:Stele di Ossimo", "IT", 1),
    ("Category:Mount Bégo", "FR", 2),
    ("Category:Vallée des Merveilles", "FR", 2),
    ("Category:Petroglyphs in France", "FR", 2),
    ("Category:Drawings of petroglyphs in France", "FR", 1),
    ("Category:Rock art in France", "FR", 1),
    ("Category:Rock art in Switzerland", "CH", 1),
    ("Category:Rock art in Austria", "AT", 1),
    # Britain & Ireland Atlantic Rock Art
    ("Category:Cup and ring marks", "GB", 2),
    ("Category:Petroglyphs in Scotland", "GB", 2),
    ("Category:Rock art in Scotland", "GB", 2),
    ("Category:Petroglyphs in England", "GB", 2),
    ("Category:Drawings of petroglyphs in England", "GB", 1),
    ("Category:Rock art in the United Kingdom", "GB", 2),
    ("Category:Petroglyphs in Ireland", "IE", 2),
    ("Category:Rock art in Ireland", "IE", 2),
    ("Category:Newgrange", "IE", 1),
    ("Category:Knowth", "IE", 1),
    ("Category:Loughcrew", "IE", 1),
    # Iberia (Galicia, Côa, Siega Verde, Canaries)
    ("Category:Petroglyphs in Galicia (Spain)", "ES", 2),
    ("Category:Petroglyphs in Spain", "ES", 2),
    ("Category:Drawings of petroglyphs in Spain", "ES", 1),
    ("Category:Rock art in Spain", "ES", 1),
    ("Category:Petroglyphs in the Canary Islands", "ES", 2),
    ("Category:Petroglyphs in Portugal", "PT", 2),
    ("Category:Rock art in Portugal", "PT", 2),
    ("Category:Côa Valley", "PT", 1),
    ("Category:Prehistoric rock art of the Côa Valley", "PT", 1),
    # Karelia & White Sea & Kanozero
    ("Category:Petroglyphs in the Republic of Karelia", "RU", 2),
    ("Category:Petroglyphs of Lake Onega and the White Sea", "RU", 2),
    ("Category:Onega petroglyphs", "RU", 2),
    ("Category:Belomorsk petroglyphs", "RU", 2),
    ("Category:Petroglyphs in Murmansk Oblast", "RU", 2),
    ("Category:Kanozero Petroglyphs", "RU", 2),
    # Caucasus & Central Asia
    ("Category:Gobustan State Reserve", "AZ", 2),
    ("Category:Petroglyphs in Azerbaijan", "AZ", 2),
    ("Category:Tamgaly", "KZ", 2),
    ("Category:Petroglyphs in Kazakhstan", "KZ", 2),
    ("Category:Ughtasar", "AM", 2),
    ("Category:Petroglyphs in Armenia", "AM", 2),
    ("Category:Petroglyphs in Kyrgyzstan", "KG", 2),
    ("Category:Saimaluu Tash", "KG", 1),
    # Siberia, Altai & Minusinsk
    ("Category:Petroglyphs in Siberia", "RU", 2),
    ("Category:Petroglyphs in the Altai Mountains", "RU", 2),
    ("Category:Petroglyphs in Khakassia", "RU", 2),
    ("Category:Tomskaya Pisanitsa", "RU", 1),
    ("Category:Shishkinskye Pisanitsy", "RU", 1),
    ("Category:Pegtymel Petroglyphs", "RU", 1),
    ("Category:Petroglyphs in Buryatia", "RU", 2),
    ("Category:Petroglyphs in Krasnoyarsk Krai", "RU", 2),
    ("Category:Petroglyphs in Kemerovo Oblast", "RU", 2),
    ("Category:Petroglyphs in Tyva", "RU", 2),
    ("Category:Petroglyphs in Mongolia", "MN", 2),
    ("Category:Drawings of petroglyphs in Russia", "RU", 1),
]

WM_SEARCH_QUERIES: List[Tuple[str, str]] = [
    ("filetype:svg Valcamonica", "IT"),
    ("filetype:svg petroglyph", "GB"),
    ('filetype:svg "cup and ring"', "GB"),
    ("filetype:svg Newgrange", "IE"),
    ("filetype:svg petroglifo", "ES"),
    ("filetype:svg Gobustan", "AZ"),
    ("filetype:svg Tamgaly", "KZ"),
    ("Valcamonica incisioni", "IT"),
    ("Valcamonica rilievo", "IT"),
    ("Rosa camuna", "IT"),
    ("Mont Bégo gravure", "FR"),
    ("Vallée des Merveilles gravure", "FR"),
    ("cup and ring drawing", "GB"),
    ("cup and ring rubbing", "GB"),
    ("Newgrange spiral", "IE"),
    ("Knowth kerbstone", "IE"),
    ("petroglifo Galicia calco", "ES"),
    ("petroglifo Galicia dibujo", "ES"),
    ("Côa gravura", "PT"),
    ("Siega Verde grabado", "ES"),
    ("Gobustan petroglyph drawing", "AZ"),
    ("Tamgaly petroglyph", "KZ"),
    ("Ughtasar petroglyph", "AM"),
    ("Tomskaya Pisanitsa", "RU"),
    ("Shishkinskye Pisanitsy", "RU"),
    ("Minusinsk petroglyph", "RU"),
    ("Окладников петроглиф", "RU"),
    ("Дэвлет петроглиф", "RU"),
    ("Томская писаница прорисовка", "RU"),
    ("Шишкинские писаницы", "RU"),
]

WIKIPEDIA_ARTICLES: List[Tuple[str, str, str]] = [
    ("it", "Incisioni_rupestri_della_Valcamonica", "IT"),
    ("it", "Parco_nazionale_delle_incisioni_rupestri_di_Naquane", "IT"),
    ("it", "Rosa_camuna", "IT"),
    ("fr", "Vallée_des_Merveilles", "FR"),
    ("fr", "Mont_Bégo", "FR"),
    ("es", "Arte_rupestre_galaico", "ES"),
    ("es", "Sitio_de_arte_rupestre_de_Siega_Verde", "ES"),
    ("pt", "Sítios_de_arte_rupestre_do_Vale_do_Côa", "PT"),
    ("en", "Rock_Drawings_in_Valcamonica", "IT"),
    ("en", "Cup_and_ring_mark", "GB"),
    ("en", "Atlantic_rock_art", "GB"),
    ("en", "Newgrange", "IE"),
    ("en", "Knowth", "IE"),
    ("en", "Gobustan_National_Park", "AZ"),
    ("en", "Tamgaly", "KZ"),
    ("en", "Ughtasar", "AM"),
    ("ru", "Томская_писаница", "RU"),
    ("ru", "Шишкинские_писаницы", "RU"),
    ("ru", "Пегтымельские_петроглифы", "RU"),
    ("ru", "Онежские_петроглифы", "RU"),
    ("ru", "Беломорские_петроглифы", "RU"),
    ("ru", "Тамгалы", "KZ"),
    ("ru", "Гобустан_(заповедник)", "AZ"),
]

REGION_RULES: List[Tuple[str, str, str, str, str]] = [
    # Valcamonica & Alpine
    (r"\b(valcamonica|val\s*camonica|camuna|camunni|naquane|cemmo|luine|foppe\s*di\s*nadro|ossimo|bagnolo|capo\s*di\s*ponte|paspardo|bedolina|sellero|seradina|caven|trentino|alto\s*adige|monte\s*bego)\b", "Valcamonica", "Lombardy", "IT", "mixed"),
    (r"\b(mont\s*b[eé]go|vall[eé]e\s*des\s*merveilles|fontanalba|mercantour|tende|alpes-maritimes)\b", "Mont Bégo", "Alpes-Maritimes", "FR", "bronze_age_agrarian"),
    (r"\b(carschenna|sils|valais|switzerland|valtellina|grosio)\b", "Alpine Rock Art", "Alps", "CH", "bronze_age_agrarian"),
    # Britain & Ireland Atlantic
    (r"\b(newgrange|knowth|dowth|loughcrew|br[uú]\s*na\s*b[oó]inne|boheh|meath|kerry|cork|donegal|ireland)\b", "Boyne Valley / Ireland", "Ireland", "IE", "stone_age_hunter"),
    (r"\b(kilmartin|achnabreck|cairnbaan|argyll|perthshire|duinish|luss|fife|northumberland|roud?ting\s*linn|chattonpark|ilkley|rombalds|yorkshire|galloway|wigtown|scotland|england|britain)\b", "Atlantic Britain", "Britain", "GB", "bronze_age_agrarian"),
    # Iberia
    (r"\b(c[oô]a|vale\s*do\s*c[oô]a|foz\s*c[oô]a|canada\s*do\s*inferno|penascosa|portugal|minho|tras-os-montes|sabroso)\b", "Côa Valley", "Northern Portugal", "PT", "stone_age_hunter"),
    (r"\b(siega\s*verde|campo\s*lameiro|mogor|tour[oó]n|galicia|pontevedra|canary|canarias|la\s*palma|belmaco|el\s*hierro|tenerife|gran\s*canaria|extremadura|las\s*hurdes|sierra\s*morena|cac[eé]res)\b", "Iberia / Galicia", "Spain", "ES", "bronze_age_agrarian"),
    # Karelia & White Sea
    (r"\b(onega|onego|besov\s*nos|peri\s*nos|karets|zalavruga|belomorsk|vyg\b|white\s*sea|kanozero|karelia|онеж|залавруг|бесов|канозер|карел)\b", "Karelia / White Sea", "Karelia", "RU", "stone_age_hunter"),
    # Caucasus & Central Asia
    (r"\b(gobustan|qobustan|boyukdash|kichikdash|jingirdagh|azerbaijan|гобустан|кобустан)\b", "Gobustan", "Absheron / Gobustan", "AZ", "stone_age_hunter"),
    (r"\b(tamgaly|tanbaly|kazakhstan|kulzhabasy|arpauzen|тамгалы|танбалы)\b", "Tamgaly", "Almaty / Semirechye", "KZ", "bronze_age_agrarian"),
    (r"\b(ughtasar|syunik|aragats|armenia|gegham|ухтасар)\b", "Ughtasar", "Syunik", "AM", "bronze_age_agrarian"),
    (r"\b(saimaluu|sai-maly|kyrgyz|sarmish|uzbek|саймалуу)\b", "Saimaluu-Tash", "Central Asia", "KG", "bronze_age_agrarian"),
    # Siberia, Altai & Minusinsk
    (r"\b(tomskaya|tom\s*river|kemerovo|томск[ао]я\s*писаниц)\b", "Tomskaya Pisanitsa", "Kemerovo / Tom River", "RU", "stone_age_hunter"),
    (r"\b(shishkinsk|lena\s*river|irkutsk|baik?al|sagan-zaba|шишкинск)\b", "Shishkinskye Pisanitsy", "Irkutsk / Lena River", "RU", "mixed"),
    (r"\b(pegtymel|chukotka|пегтымель)\b", "Pegtymel", "Chukotka", "RU", "stone_age_hunter"),
    (r"\b(minusinsk|khakassia|boyary|bojarsk|shalabolino|tepsei|sulek|okunev|tagar|tashtyk|хакаси|минусинск|боярск|шалаболин)\b", "Minusinsk / Khakassia", "Khakassia", "RU", "bronze_age_agrarian"),
    (r"\b(kalbak-tash|altai|yelangash|elengash|chuya|karakol|алтай|калбак-таш|елангаш)\b", "Altai Mountains", "Altai", "RU", "mixed"),
    (r"\b(buryatia|selenga|tyva|tuva|mugur-sargol|siberia|сибирь|бурятия|тува)\b", "Siberia / Yenisei", "Siberia", "RU", "bronze_age_agrarian"),
    (r"\b(mongolia|tsagaan\s*salaa|baga\s*oigor|aral\s*tolgoi|ikh\s*tenger)\b", "Mongolian Altai", "Mongolia", "MN", "bronze_age_agrarian"),
]

MOTIF_PATTERNS: List[Tuple[str, str]] = [
    ("deer_cervid", r"\b(deer|stag|cervid|cervo|ciervo|veado|олень|марал|изюбр)\b"),
    ("elk_moose", r"\b(elk|moose|alces|лось)\b"),
    ("ibex_goat", r"\b(ibex|goat|capra|caprid|коз[её]л|архар|горн)\b"),
    ("horse", r"\b(horse|caballo|cavallo|cheval|лошадь|конь)\b"),
    ("cattle_bovine", r"\b(bull|ox|oxen|cattle|bovine|corniforme|bucrania|бык|тур)\b"),
    ("bear", r"\b(bear|orso|oso|медведь)\b"),
    ("bird", r"\b(bird|uccello|oiseau|птица|лебедь)\b"),
    ("snake", r"\b(snake|serpent|serpente|зм[еи]я)\b"),
    ("whale_cetacean", r"\b(whale|beluga|dolphin|кит|белуха)\b"),
    ("bronze_age_ship", r"\b(ship|barca|nave|bateau|navire)\b"),
    ("stone_age_boat", r"\b(boat|canoe|лодка)\b"),
    ("hunter_warrior", r"\b(warrior|hunter|archer|duel|guerriero|cazador|охотник|воин|лучник)\b"),
    ("rider", r"\b(rider|horseman|cavaliere|jinete|всадник)\b"),
    ("anthropomorph", r"\b(anthropomorph|orante|praying|human|personnage|sorcier|shaman|шаман|антропоморф)\b"),
    ("chariot_plough", r"\b(chariot|wagon|cart|plough|carro|char|колесница|повозка)\b"),
    ("axe_weapon", r"\b(axe|halberd|dagger|sword|spear|alabarda|pugnale|ascia|hallebarde|poignard|топор|кинжал|копье)\b"),
    ("sun_wheel", r"\b(sun|solar|solare|soliform|sunhead|солнце|солярн)\b"),
    ("geometric_spiral", r"\b(spiral|labyrinth|concentric|cup\s*and\s*ring|cup-marked|cupmark|rosa\s*camuna|triskel|petrosomatoglyph|лабиринт|спираль)\b"),
    ("footprint", r"\b(footprint|foot\s*sole|orme|pied|ступня|след)\b"),
]

DRAWING_SIGNAL_RE = re.compile(
    r"(drawing|tracing|rilievo|calco|frottage|rubbing|relev[eé]|dibujo|grabado|"
    r"sketch|illustration|plate|tavola|planche|l[aá]mina|engraving|lithograph|"
    r"svg|vector|contour|line\s*art|diagram|прорисовка|рисунок|схема|таблица|копия|"
    r"anati|priuli|lumley|de\s*lumley|okladnikov|devlet|mari[aá]shev|samashev|"
    r"simpson|morris|brennan|twohig|peña\s*santos|baptista|zilh[aã]o)",
    re.IGNORECASE,
)

RUBBING_SIGNAL_RE = re.compile(
    r"\b(rubbing|frottage|frottasje|calco|estampage)\b",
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


def normalize_license(raw: str) -> Tuple[str, str, bool]:
    s = (raw or "").strip()
    low = s.lower()
    if not low or any(x in low for x in ("nc", "nd", "noncommercial", "non-commercial", "noderiv", "restricted", "in copyright", "unknown", "non-free", "all rights reserved", "other-closed")):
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


def infer_region_country_period(text: str, default_country: str) -> Tuple[str, str, str, str]:
    low = text.lower()
    for pat, site, region, country, period in REGION_RULES:
        if re.search(pat, low, flags=re.IGNORECASE):
            return site, region, country, period
    return default_country, default_country, default_country, "unknown"


def infer_motif_hints(text: str) -> List[str]:
    low = text.lower()
    return [m for m, p in MOTIF_PATTERNS if re.search(p, low)]


def is_valid_eurasia_coord(lat: Any, lon: Any) -> bool:
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    if not (27.0 <= la <= 72.0 and -19.0 <= lo <= 180.0):
        return False
    # Reject round-integer country centroids
    if abs(la - round(la)) < 1e-4 and abs(lo - round(lo)) < 1e-4:
        return False
    return True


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

    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    bh = max(2, int(round(gray.shape[0] * 0.04)))
    bw = max(2, int(round(gray.shape[1] * 0.04)))
    border_g = np.concatenate([gray[:bh, :].ravel(), gray[-bh:, :].ravel(), gray[:, :bw].ravel(), gray[:, -bw:].ravel()])
    border_s = np.concatenate([sat[:bh, :].ravel(), sat[-bh:, :].ravel(), sat[:, :bw].ravel(), sat[:, -bw:].ravel()])
    border_mad = float(np.median(np.abs(border_g - float(np.median(border_g)))))
    border_med_g = float(np.median(border_g))
    border_med_s = float(np.median(border_s))

    if declared_mt == "rti_3d":
        if (red_frac >= 0.020 or muted_red_frac >= 0.030) and mean_sat > 0.14 and not is_rock_painting:
            return True, w, h, "painted_photo", "painted_rti"
        if mean_sat > 0.16 or green_frac > 0.02 or sky_frac > 0.20:
            return False, w, h, "photo_other", f"color_3d_photo:sat={mean_sat:.2f}"
        if white_frac > 0.99 or dark_frac > 0.97:
            return False, w, h, declared_mt, "nearly_blank"
        return True, w, h, "rti_3d", "ok"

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

    if not has_drawing_signal and white_frac < 0.45:
        if (red_frac >= 0.008 or muted_red_frac >= 0.015) and not is_rock_painting:
            return True, w, h, "painted_photo", "red_paint_granite"
        return False, w, h, "photo_other", f"rock_photo:white={white_frac:.2f}"

    if declared_mt == "rubbing_frottage":
        if (red_frac >= 0.012 or muted_red_frac >= 0.020) and not is_rock_painting:
            return True, w, h, "painted_photo", "painted_rubbing"
        if mean_sat < 0.12 and green_frac < 0.02:
            return True, w, h, "rubbing_frottage", "ok"
        return False, w, h, "photo_other", f"color_not_rubbing:sat={mean_sat:.2f}"

    if has_drawing_signal and mean_sat < 0.08 and dark_frac >= 0.60 and light_frac >= 0.015 and green_frac < 0.01:
        return True, w, h, "rubbing_frottage", "inverted_dark_plate"

    if has_drawing_signal and mean_sat < 0.11 and light_frac >= 0.35 and dark_frac >= 0.02 and green_frac < 0.01 and muted_red_frac < 0.012:
        is_prose, prose_note = is_text_only_sheet(raw_bytes)
        if is_prose:
            return False, w, h, "photo_other", prose_note
        return True, w, h, "bw_tracing", "historical_plate"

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

    if (red_frac >= 0.010 or muted_red_frac >= 0.018) and not is_rock_painting:
        return True, w, h, "painted_photo", "red_paint_detected"

    return False, w, h, "photo_other", f"not_tracing:sat={mean_sat:.2f},white={white_frac:.2f}"


# ---------------------------------------------------------------------------
# 1. Wikimedia Commons Collector
# ---------------------------------------------------------------------------

def collect_wikimedia_europe(
    session: requests.Session,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    print("[1/3] Crawling Wikimedia Commons Greater Europe & Eurasia categories/searches...", flush=True)
    titles: Dict[str, str] = {}

    def add_title(t: str, chint: str) -> None:
        if not t.startswith("File:"):
            return
        low = t.lower()
        if any(x in low for x in ("commons-logo", "wikidata", "ambox", "edit-clear", "flag_of", "flag of", "location_map", "map_of", "coat_of_arms", "coat of arms", "locator_map")):
            return
        titles.setdefault(t, chint)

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
                    if any(b in low for b in ("museum", "visitor", "sign", "map", "herald", "flag", "town", "village", "church", "hotel", "landscape", "panorama", "runestone")):
                        continue
                    if sub not in visited_cats:
                        visited_cats.add(sub)
                        queue.append((sub, chint, rem_d - 1))
            cmcont = data.get("continue", {}).get("cmcontinue")
            if not cmcont:
                break
            time.sleep(0.08)

    for lang, art, chint in WIKIPEDIA_ARTICLES:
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
                        add_title(t, chint)
        except Exception:
            pass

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

    all_titles = sorted(titles.keys())
    print(f"  Wikimedia titles gathered: {len(all_titles)} across {len(visited_cats)} categories", flush=True)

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

            if OUT_OF_SCOPE_RE.search(combo) or JUNK_RE.search(f"{title} {cats}"):
                continue
            if not re.search(
                r"(?i)(petroglyph|rock\s*art|rock\s*carving|cup\s*and\s*ring|cup-marked|"
                r"valcamonica|camuna|naquane|cemmo|luine|ossimo|bagnolo|incisioni|"
                r"mont\s*b[eé]go|merveilles|fontanalba|gravure|petroglifo|c[oô]a|siega\s*verde|"
                r"newgrange|knowth|dowth|loughcrew|kilmartin|gobustan|tamgaly|ughtasar|"
                r"saimaluu|tomskaya|shishkinsk|pegtymel|minusinsk|khakassia|altai|"
                r"onega|onego|zalavruga|kanozero|петроглиф|писаниц|прорисовка)",
                combo,
            ):
                continue

            is_svg = mime == "image/svg+xml"
            has_rub = bool(RUBBING_SIGNAL_RE.search(combo))
            has_draw = bool(DRAWING_SIGNAL_RE.search(combo)) or ("drawings of petroglyphs" in cats.lower())
            is_non_jpg = mime in ("image/svg+xml", "image/png", "image/tiff", "image/gif")
            if not (is_svg or has_rub or has_draw or is_non_jpg):
                continue

            mt = "svg_vector" if is_svg else ("rubbing_frottage" if has_rub else "bw_tracing")
            chint = titles.get(title, "IT")
            site, region, country, period = infer_region_country_period(combo, chint)
            if country not in ALLOWED_COUNTRIES:
                continue

            coords = None
            if p.get("coordinates"):
                c0 = p["coordinates"][0]
                if is_valid_eurasia_coord(c0.get("lat"), c0.get("lon")):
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
                    if is_valid_eurasia_coord(lat_s, lon_s):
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
                "_is_rock_painting": "rock painting" in combo.lower() or "pintura rupestre" in combo.lower(),
            })
        time.sleep(0.08)

    print(f"  Wikimedia candidates after metadata filter: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# 2. Europeana Open API Collector (Greater Europe)
# ---------------------------------------------------------------------------

def collect_europeana_europe(
    session: requests.Session,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    print("[2/3] Querying Europeana open API for Greater Europe & Eurasia rock-art records...", flush=True)
    queries = [
        ('galiciana', 'DATA_PROVIDER:"Galiciana: Digital Library of Galicia" AND (petroglifo OR gravado OR "arte rupestre")', 200),
        ('iberia', '(petroglifo OR "Siega Verde" OR "Vale do Côa" OR "arte rupestre") AND (COUNTRY:spain OR COUNTRY:portugal) AND NOT "Naturalis" AND NOT "Meise"', 300),
        ('alpine', '(Valcamonica OR "Val Camonica" OR "incisioni rupestri" OR "Mont Bégo" OR "Vallée des Merveilles" OR "gravures rupestres") AND NOT "Naturalis" AND NOT "Meise" AND NOT "Botanic"', 300),
        ('atlantic', '("cup and ring" OR "cup-and-ring" OR "cup marked" OR "cup-marked" OR Newgrange OR Knowth OR Kilmartin) AND (COUNTRY:"united kingdom" OR COUNTRY:ireland) AND NOT "Naturalis" AND NOT "Botanic"', 200),
        ('eurasia', '(Gobustan OR Tamgaly OR Ughtasar OR "Tomskaya Pisanitsa" OR "Shishkinskye" OR Minusinsk OR "petroglyph" AND (Azerbaijan OR Kazakhstan OR Armenia OR Siberia OR Altai))', 200),
    ]

    raw_items: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for tag, q, max_rows in queries:
        start = 1
        got = 0
        while got < max_rows:
            rows = min(100, max_rows - got)
            try:
                r = session.get(
                    "https://api.europeana.eu/record/v2/search.json",
                    params={"wskey": "api2demo", "query": q, "reusability": "open", "media": "true", "rows": rows, "start": start, "profile": "rich"},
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

    cands: List[Dict[str, Any]] = []
    for eid, (tag, it) in raw_items.items():
        sid = "europeana_" + eid.strip("/").replace("/", "_")
        if sid in existing_ids:
            continue
        providers = " ".join(it.get("dataProvider") or [])
        if any(s in providers.lower() for s in ("wikimedia", "shfa", "swedish rock art", "naturalis", "botanic", "herbarium")):
            continue
        rights_list = it.get("rights") or []
        lic_name, lic_url, comm_ok = normalize_license(rights_list[0] if rights_list else "")
        if not comm_ok:
            continue
        dl_url = (it.get("edmIsShownBy") or [None])[0] or (it.get("edmPreview") or [None])[0]
        if not dl_url:
            continue
        if "iiif.wellcomecollection.org/image/" in dl_url and "/full/" in dl_url:
            dl_url = re.sub(r"/full/[^/]+/0/default\.jpg$", "/full/full/0/default.jpg", dl_url)
        if dl_url in existing_urls or normalize_url_key(dl_url) in existing_urls:
            continue

        title = str((it.get("title") or ["European rock-art record"])[0]).strip()
        desc = " ".join(str(x) for x in (it.get("dcDescription") or [title])).strip()[:500]
        spatial = " ".join(str(x) for x in (it.get("dctermsSpatial") or [])).strip()
        combo = f"{title} {desc} {spatial} {providers}"
        if OUT_OF_SCOPE_RE.search(combo) or JUNK_RE.search(combo):
            continue

        eu_countries = [str(x).lower() for x in (it.get("country") or [])]
        def_c = "ES" if "spain" in eu_countries else ("PT" if "portugal" in eu_countries else ("IT" if "italy" in eu_countries else ("FR" if "france" in eu_countries else ("GB" if "united kingdom" in eu_countries else ("IE" if "ireland" in eu_countries else "ES")))))
        site, region, country, period = infer_region_country_period(combo, def_c)
        if country not in ALLOWED_COUNTRIES:
            continue

        coords = None
        if it.get("edmPlaceLatitude") and it.get("edmPlaceLongitude"):
            la, lo = it["edmPlaceLatitude"][0], it["edmPlaceLongitude"][0]
            if is_valid_eurasia_coord(la, lo):
                coords = {"crs": "EPSG:4326", "lat": round(float(la), 6), "lon": round(float(lo), 6), "precision": "europeana_place", "provenance": "Europeana API"}

        has_rub = bool(RUBBING_SIGNAL_RE.search(combo))
        has_draw = bool(DRAWING_SIGNAL_RE.search(combo))
        cands.append({
            "source_id": sid,
            "source_archive": "europeana",
            "title": title,
            "description": f"{desc[:440]} (Provider: {providers})",
            "site": site,
            "region": region,
            "country": country,
            "period": period,
            "media_type": "rubbing_frottage" if has_rub else "bw_tracing",
            "motif_hints": infer_motif_hints(combo),
            "coordinates": coords,
            "source_url": it.get("guid") or f"https://www.europeana.eu/item{eid}",
            "download_url": dl_url,
            "creator": providers or "Europeana Contributor",
            "license": lic_name,
            "license_url": lic_url,
            "commercial_ok": True,
            "_has_draw_signal": has_draw or has_rub,
            "_is_rock_painting": False,
        })

    print(f"  Europeana candidates after metadata filter: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# 3. Zenodo Open Access Collector
# ---------------------------------------------------------------------------

def collect_zenodo_europe(
    session: requests.Session,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    print("[3/3] Querying Zenodo open datasets for European & Eurasian rock art...", flush=True)
    queries = [
        '"Valcamonica"',
        '"Mont Bégo" OR "Vallée des Merveilles" OR "Roche de l\'Archer"',
        '"Atlantic rock art" OR "cup and ring"',
        '"petroglyph" AND (Iberia OR Galicia OR Côa OR Siega OR Gobustan OR Tamgaly OR Altai OR Siberia OR Armenia)',
    ]
    hits_by_id: Dict[int, Dict[str, Any]] = {}
    for q in queries:
        for page in (1, 2, 3):
            try:
                r = session.get("https://zenodo.org/api/records", params={"q": q, "size": 25, "page": page}, timeout=15)
                if not r.ok:
                    break
                hits = r.json().get("hits", {}).get("hits", [])
                if not hits:
                    break
                for h in hits:
                    hits_by_id[int(h["id"])] = h
                if len(hits) < 25:
                    break
                time.sleep(0.15)
            except Exception:
                break

    cands: List[Dict[str, Any]] = []
    for zid, hit in sorted(hits_by_id.items()):
        md = hit.get("metadata") or {}
        blob = json.dumps(md, ensure_ascii=False)
        if "shfa" in blob.lower() or "swedish rock art" in blob.lower():
            continue
        title = str(md.get("title") or "").strip()
        desc = strip_html(str(md.get("description") or ""))[:500]
        creators = ", ".join(str(c.get("name") or "") for c in (md.get("creators") or [])) or "Zenodo Contributor"
        lic_id = str((md.get("license") or {}).get("id") or "")
        lic_name, lic_url, comm_ok = normalize_license(lic_id)
        if not comm_ok:
            continue
        full_txt = f"{title} {desc} {creators}"
        if OUT_OF_SCOPE_RE.search(full_txt) or JUNK_RE.search(full_txt):
            continue
        if not re.search(r"(?i)(rock\s*art|petroglyph|valcamonica|b[eé]go|merveilles|archer|cup\s*and\s*ring|gobustan|tamgaly|c[oô]a|siega)", full_txt):
            continue
        site, region, country, period = infer_region_country_period(full_txt, "FR")
        if country not in ALLOWED_COUNTRIES:
            continue

        files = [f for f in (hit.get("files") or []) if str(f.get("key", "")).lower().endswith((".jpeg", ".jpg", ".png", ".svg", ".tif"))]
        for f in files[:6]:
            key = f["key"]
            dl_url = (f.get("links") or {}).get("self") or f"https://zenodo.org/api/records/{zid}/files/{key}/content"
            sid = f"zenodo_eu_{zid}_{Path(key).stem}"
            if sid in existing_ids or dl_url in existing_urls:
                continue
            is_svg = key.lower().endswith(".svg")
            is_3d = "thumb" in key.lower() or any(str(x.get("key", "")).lower().endswith((".glb", ".obj", ".ply")) for x in (hit.get("files") or []))
            mt = "svg_vector" if is_svg else ("rti_3d" if is_3d else "bw_tracing")
            cands.append({
                "source_id": sid,
                "source_archive": "zenodo",
                "title": f"{title} ({Path(key).stem})",
                "description": desc or title,
                "site": site,
                "region": region,
                "country": country,
                "period": period,
                "media_type": mt,
                "motif_hints": infer_motif_hints(full_txt),
                "coordinates": None,
                "source_url": f"https://zenodo.org/records/{zid}",
                "download_url": dl_url,
                "creator": creators,
                "license": lic_name,
                "license_url": lic_url,
                "commercial_ok": True,
                "_has_draw_signal": not is_3d,
                "_is_rock_painting": False,
            })

    print(f"  Zenodo Europe/Eurasia candidates: {len(cands)}", flush=True)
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
    print(f"Baseline dedup loaded across {mcount} sibling manifests: ids={len(existing_ids)}, urls={len(existing_urls)}, sha256={len(existing_shas)}", flush=True)

    session = make_session()
    all_cands: List[Dict[str, Any]] = []
    all_cands.extend(collect_wikimedia_europe(session, existing_ids, existing_urls))
    all_cands.extend(collect_europeana_europe(session, existing_ids, existing_urls))
    all_cands.extend(collect_zenodo_europe(session, existing_ids, existing_urls))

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

    print(f"Processing {len(uniq_cands)} unique Europe Wave 5 candidates (pre-deduped {pre_dedup})...", flush=True)
    stats: Counter[str] = Counter()
    manifest_records: List[Dict[str, Any]] = []
    wm_429 = 0
    wm_reqs = 0
    aborted_rate_limit = False

    def process_one(c: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], str]:
        sid = c["source_id"]
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", sid)
        is_svg = c["media_type"] == "svg_vector" or c["download_url"].split("?")[0].lower().endswith(".svg")
        is_wm = "wikimedia.org" in c["download_url"]

        sess = make_session()
        resp = None
        for attempt in range(4):
            try:
                time.sleep(0.35 if is_wm else 0.10)
                r = sess.get(c["download_url"], timeout=30)
                if r.status_code == 200:
                    resp = r
                    break
                if r.status_code == 429:
                    if attempt < 3:
                        time.sleep(2.5 * (2 ** attempt))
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
        rel_path = f"sources/europe_wave5/{'quarantine_raw' if quarantined else 'raw'}/{fname}"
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

    wm_cands = [c for c in uniq_cands if "wikimedia.org" in c["download_url"]]
    other_cands = [c for c in uniq_cands if "wikimedia.org" not in c["download_url"]]

    done = 0
    for c in wm_cands:
        done += 1
        wm_reqs += 1
        st, rec, reason = process_one(c)
        if reason == "http_429":
            wm_429 += 1
        handle_result(st, rec, reason)
        if wm_reqs >= 25 and (wm_429 / wm_reqs) > 0.20:
            aborted_rate_limit = True
            print(f"  Halting Wikimedia cleanly due to >20% 429 ({wm_429}/{wm_reqs})", flush=True)
            break
        if done % 50 == 0:
            print(f"  Progress (Wikimedia): {done}/{len(uniq_cands)} | kept={len(manifest_records)} ({time.time()-t0:.1f}s)", flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(process_one, c) for c in other_cands]
        for fut in as_completed(futs):
            done += 1
            st, rec, reason = fut.result()
            handle_result(st, rec, reason)
            if done % 100 == 0 or done == len(uniq_cands):
                print(f"  Progress: {done}/{len(uniq_cands)} | kept={len(manifest_records)} ({time.time()-t0:.1f}s)", flush=True)

    # Refresh sibling dedup keys right before finalizing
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
        "aborted_rate_limit": aborted_rate_limit,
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
