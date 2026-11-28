#!/usr/bin/env python3
"""
Americas Wave 5 Open Rock-Art Harvester (helleristninger/sources/americas_wave5/).

Ring 3A — North, Central & South America open-licensed (CC0, Public Domain,
CC BY, CC BY-SA) carved rock-art documentation (bw_tracing, svg_vector,
rubbing_frottage, rti_3d hillshades):

Sources:
  1. Public Domain Bureau of American Ethnology & Classic Americas Monographs
     (Internet Archive / Project Gutenberg Smithsonian & PD digitizations):
     - Garrick Mallery 1893 (10th Annual Report BAE, "Picture-Writing of the
       American Indians", IA picturewritingof54653gut) — Chapters I-III, V,
       and explicit Americas rock-art figures (excluding Ch. IV Extra-Limital
       and non-rock birchbark/hide winter counts).
     - Garrick Mallery 1886 (4th Annual Report BAE, "Pictographs of the North
       American Indians", IA pictographsofthe54643gut) — petroglyph sections.
     - Pre-1929 PD South/Central/North America & Caribbean monographs via IA
       scandata/page images (Koch-Grunberg 1907 Sudamerikanische Felszeichnungen,
       Judd 1904 Hawaii, Oyarzun 1910 Chile, Branner 1884 Brazil, Huckerby
       1914/1921 St. Vincent & Grenada, Bovallius 1886 Nicaragua).
  2. Wikimedia Commons API (categories & CirrusSearch across US Southwest,
     California, Great Basin, Columbia River, Hawaii, Puerto Rico/Caribbean,
     Canada/Peterborough, Mexico, Peru/Toro Muerto, Chile/Atacama excluding
     Easter Island/Rapa Nui, Brazil/Serra da Capivara/Pedra do Inga,
     Colombia, Argentina, Venezuela, Ecuador).
  3. Smithsonian Open Access API (api.si.edu, CC0, polite pacing).
  4. Zenodo Open Access API (CC0/CC BY/CC BY-SA Americas petroglyph/3D/RTI).
  5. NPS NPGallery Open API (npgallery.nps.gov, Public Domain US parks) +
     polite Library of Congress check (never bypassing 403).

Guardrails:
  - Polite User-Agent, max_workers <= 3, >=0.35s delay per request + exponential
    backoff on HTTP 429 (clean halt if 429 rate > 20%).
  - Never bypass 403/auth/CAPTCHAs.
  - Never trace painted_photo or modern scenic photos; quarantine painted
    rock-art photos into quarantine_raw/ (quarantined=true, traceable=false).
  - Never fabricate coordinates, IDs, mm scales, or dates.
  - Deduplicate source_id, normalized download_url, and SHA-256 against ALL
    existing sibling manifests in helleristninger/sources/*/manifest.jsonl.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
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
STATS_PATH = SCRIPT_DIR / "americas_wave5_stats.json"

USER_AGENT = (
    "HelleristningerCorpusHarvester/2.3 "
    "(https://jigsaw.iverfinne.no; academic-cultural-heritage-research) "
    "python-requests"
)

REQUEST_DELAY_S = 0.35
MAX_WORKERS = 3

ALLOWED_COUNTRIES = {
    "US", "CA", "MX", "PR", "PE", "CL", "BR", "CO", "AR", "VE",
    "GY", "SR", "GF", "EC", "BO", "PY", "UY", "NI", "CR", "PA",
    "HN", "GT", "BZ", "SV", "CU", "DO", "HT", "JM", "TT", "VC",
    "GD", "BB", "BS", "VI", "GP", "MQ", "DM", "LC", "KN", "AG",
    "AW", "CW",
}

# Exclude non-Americas regions and Easter Island / Rapa Nui (covered by Ring 3B)
NON_AMERICAS_RE = re.compile(
    r"\b(easter\s*island|rapa\s*nui|orongo|papa\s*vaka|hanga\s*roa|motu\s*nui|"
    r"bohusl[äa]n|tanum|vitlycke|alta|hjemmeluft|vingen|kivik|n[äa]mforsen|"
    r"madsebakke|bornholm|onega|zalavruga|kanozero|valcamonica|mont\s*b[ée]go|"
    r"f[ôo]z\s*c[ôo]a|siega\s*verde|altamira|lascaux|chauvet|newgrange|knowth|"
    r"kilmartin|northumberland|gobustan|tamgaly|tassili|acacus|messak|twyfelfontein|"
    r"bhimbetka|edakkal|bangudae|murujuga|burrup|kakadu|pilbara|jubbah|shuwaymis|"
    r"wad[ií]\s*rum|siberia|minusinsk|khakassia|shishkino|sikachi|tomskaya|"
    r"norway|sweden|denmark|finland|karelia|scotland|ireland|england|azerbaijan|"
    r"kazakhstan|australia|new\s*zealand|aotearoa|indonesia|sulawesi|borneo|"
    r"saudi\s*arabia|egypt|sudan|namibia|algeria|libya|morocco|jordan|oman)\b",
    re.IGNORECASE,
)

JUNK_ITEM_RE = re.compile(
    r"\b(church|cathedral|mosque|palace|hotel|parking|restroom|visitor\s*center|"
    r"gift\s*shop|trailhead|trail\s*sign|park\s*sign|interpretive\s*sign|wayfinding|"
    r"information\s*board|plaque|brochure|poster|book\s*cover|title\s*page|"
    r"coat\s*of\s*arms|heraldry|flag\s*of|flag_of|location\s*map|locator\s*map|"
    r"distribution\s*map|density\s*map|satellite|aerial\s*view|selfie|portrait|"
    r"botanical|herbarium|beetle|spider|butterfly|moth|fungus|mushroom|lichen|"
    r"fossil\s*bat|parasite|nematode|museum\s*exterior|gift\s*store|souvenir|"
    r"birch[\s-]*bark\s*scroll|winter\s*count|buffalo\s*robe|wampum\s*belt|"
    r"colophon|endpaper)\b",
    re.IGNORECASE,
)

PAINTED_SIGNAL_RE = re.compile(
    r"\b(pictograph|rock\s*painting|cave\s*painting|painted\s*rock|pigment|"
    r"ochre|hematite|polychrome|great\s*mural|pintura\s*rupestre|arte\s*rupestre\s*pintad|"
    r"cueva\s*de\s*las\s*manos|serra\s*da\s*capivara|pedra\s*furada|chiribiquete|"
    r"guaviare|chumash\s*painted|painted\s*cave|barrier\s*canyon\s*style\s*painting)\b",
    re.IGNORECASE,
)

DRAWING_SIGNAL_RE = re.compile(
    r"(drawing|tracing|sketch|diagram|vector|svg|line\s*art|plate|pl\.?\s*[ivx\d]+|"
    r"fig\.?\s*\d+|engraving|etching|lithograph|woodcut|illustration|copy\s*of|"
    r"mallery|steward|fewkes|koch[-\s]*gr[üu]nberg|huckerby|branner|bovallius|"
    r"oyarz[úu]n|judd|dibujo|calco|relevamiento|croquis|desenho|gravura|l[áa]mina|"
    r"felszeichnung|abb\.?\s*\d+|tafel)",
    re.IGNORECASE,
)

RUBBING_SIGNAL_RE = re.compile(
    r"\b(rubbing|frottage|frottis|calco\s*sobre\s*papel|tampograf[íi]a)\b",
    re.IGNORECASE,
)

RTI_3D_SIGNAL_RE = re.compile(
    r"\b(rti|reflectance\s*transformation|hillshade|3d\s*model|3d\s*scan|"
    r"photogrammetry|laser\s*scan|dem\b|digital\s*elevation|mesh\s*render|d[-\s]?stretch)\b",
    re.IGNORECASE,
)

# Ordered site / region rules -> (regex, site, region, country)
AMERICAS_SITE_RULES: List[Tuple[str, str, str, str]] = [
    # US Southwest & California / Great Basin / Columbia / Hawaii / Other US
    (r"\b(newspaper\s*rock)\b", "Newspaper Rock", "Utah", "US"),
    (r"\b(nine\s*mile\s*canyon)\b", "Nine Mile Canyon", "Utah", "US"),
    (r"\b(barrier\s*canyon|horseshoe\s*canyon|sego\s*canyon|san\s*rafael\s*swell)\b", "Barrier / Sego Canyon", "Utah", "US"),
    (r"\b(fremont|dinosaur\s*national\s*monument|capitol\s*reef|canyonlands|arches\s*national|bears\s*ears|mckee\s*springs|dry\s*fork)\b", "Fremont / Utah", "Utah", "US"),
    (r"\b(petroglyph\s*national\s*monument|boca\s*negra|rinconada\s*canyon|piedras\s*marcadas|chaco|three\s*rivers|galisteo|la\s*cieneguilla|comanche\s*gap|abo\b)\b", "New Mexico Rock Art", "New Mexico", "US"),
    (r"\b(oakley\s*springs|canyon\s*de\s*chelly|painted\s*desert|agua\s*fria|deer\s*valley|saguaro|signal\s*hill|petrified\s*forest|wupatki|v[-\s]*bar[-\s]*v|palatki|honanki|hopi|zuni|keams\s*ca[ñn]on)\b", "Arizona Rock Art", "Arizona", "US"),
    (r"\b(coso\s*range|little\s*petroglyph|inyo|chalfant|bishop\s*petroglyph|chumash|blythe|lava\s*beds|modoc|tulare|owens\s*valley|mojave|joshua\s*tree)\b", "California / Great Basin", "California", "US"),
    (r"\b(columbia\s*river|horsethief|tsagaglalal|buffalo\s*eddy|dalles|celilo|vantage|gingko|ginkgo|wanapum|snake\s*river|picture\s*rock\s*pass|yakima)\b", "Columbia / Snake River", "Washington / Oregon", "US"),
    (r"\b(pu['’]?u\s*loa|puako|waikoloa|olowalu|ka['’]?u|hawai['’]?i|hawaii|koko\s*head|keoneloa|nuuanu|kahuku)\b", "Hawaiian Petroglyphs", "Hawaii", "US"),
    (r"\b(alibates|hueco\s*tanks|pecos|seminole\s*canyon|paint\s*rock)\b", "Texas Rock Art", "Texas", "US"),
    (r"\b(dighton\s*rock|tiverton|narragansett|plymouth\s*colony)\b", "Dighton Rock / New England", "Massachusetts / Rhode Island", "US"),
    (r"\b(jeffers|pipestone|petroglyph\s*park|leo\s*petroglyph|barnesville|independence\s*creek|paint\s*lick|millsboro|safe\s*harbor|indian\s*god\s*rock|balcony\s*rock|chevelon|brown'?s\s*valley)\b", "Eastern / Plains US", "United States", "US"),
    (r"\b(wrangell|sitka|kodiak|alaska|alutiiq|tlingit|cape\s*alava|ozette)\b", "Alaska / Northwest Coast", "Alaska", "US"),
    (r"\b(utah)\b", "Utah", "Utah", "US"),
    (r"\b(arizona)\b", "Arizona", "Arizona", "US"),
    (r"\b(new\s*mexico)\b", "New Mexico", "New Mexico", "US"),
    (r"\b(california)\b", "California", "California", "US"),
    (r"\b(nevada|grapevine\s*canyon|valley\s*of\s*fire|grimes\s*point|gold\s*butte)\b", "Nevada", "Nevada", "US"),
    (r"\b(colorado|mesa\s*verde|pinon\s*canyon|canon\s*city)\b", "Colorado", "Colorado", "US"),
    (r"\b(wyoming|dinwoody|legend\s*rock|castle\s*gardens|wind\s*river)\b", "Wyoming", "Wyoming", "US"),
    (r"\b(idaho|celebration\s*park|map\s*rock)\b", "Idaho", "Idaho", "US"),
    (r"\b(montana|pictograph\s*cave|bear\s*gulch)\b", "Montana", "Montana", "US"),
    (r"\b(south\s*dakota|black\s*hills|north\s*dakota|minnesota|wisconsin|michigan|sanilac|ohio|pennsylvania|west\s*virginia|virginia|kentucky|tennessee|georgia|north\s*carolina|iowa|kansas|nebraska|oregon|washington|connecticut|maine|maryland|massachusetts|new\s*york|illinois)\b", "United States", "United States", "US"),
    # Puerto Rico & Caribbean
    (r"\b(puerto\s*rico|porto\s*rico|caguana|piedra\s*escrita|jayuya|utuado|tibes|cueva\s*del\s*indio|ta[íi]no)\b", "Puerto Rico Taíno", "Puerto Rico", "PR"),
    (r"\b(saint\s*vincent|st\.?\s*vincent|layou|barrouallie)\b", "St. Vincent", "Lesser Antilles", "VC"),
    (r"\b(grenada|mt\.?\s*rich|mount\s*rich)\b", "Grenada", "Lesser Antilles", "GD"),
    (r"\b(virgin\s*islands|st\.?\s*john|st\.?\s*croix|reef\s*bay|congo\s*cay)\b", "Virgin Islands", "Caribbean", "VI"),
    (r"\b(guadeloupe|trois[-\s]*rivi[èe]res)\b", "Guadeloupe", "Caribbean", "GP"),
    (r"\b(jamaica|mountain\s*river\s*cave)\b", "Jamaica", "Caribbean", "JM"),
    (r"\b(dominican\s*republic|cueva\s*de\s*las\s*maravillas|pomier|haiti)\b", "Hispaniola", "Caribbean", "DO"),
    (r"\b(cuba|matanzas|punta\s*del\s*este)\b", "Cuba", "Caribbean", "CU"),
    (r"\b(aruba|curacao|cura[çc]ao|bonaire|arikok)\b", "ABC Islands", "Caribbean", "AW"),
    # Canada
    (r"\b(peterborough|kawartha|lake\s*of\s*the\s*woods|superior|agava|agaw[ae]|fairy\s*point|keji|kejimkujik|nova\s*scotia|ontario)\b", "Eastern Canada", "Ontario / Nova Scotia", "CA"),
    (r"\b(writing[-\s]*on[-\s]*stone|[áa][íi]s[íi]nai'?pi|milk\s*river|st\.?\s*victor|manitoba|saskatchewan|alberta)\b", "Canadian Plains", "Alberta / Plains", "CA"),
    (r"\b(sproat\s*lake|nanaimo|petroglyph\s*provincial\s*park|sooke|vancouver\s*island|bella\s*coola|british\s*columbia|canada)\b", "British Columbia / Canada", "Canada", "CA"),
    # Mexico & Central America
    (r"\b(boca\s*de\s*potrerillos|las\s*labradas|chiquihuitillos|sierra\s*de\s*san\s*francisco|baja\s*california|sonora|coahuila|nuevo\s*le[óo]n|sinaloa|guerrero|palma\s*sola|juxtlahuaca|teotihuacan|xochicalco|chalcatzingo|plazuelas|cempoala|mexico|m[ée]xico)\b", "Mexico", "Mexico", "MX"),
    (r"\b(nicaragua|ometepe|zapatera|ceiba)\b", "Nicaragua", "Central America", "NI"),
    (r"\b(panama|panam[áa]|el\s*valle|la\s*pintada|piedra\s*pintada)\b", "Panama", "Central America", "PA"),
    (r"\b(costa\s*rica|guayabo|guatemala|honduras|el\s*salvador)\b", "Central America", "Central America", "CR"),
    # Peru, Chile, Brazil, Colombia, Argentina, Venezuela, Ecuador, Guianas
    (r"\b(toro\s*muerto|majes|arequipa|miculla|tacna|cumbe\s*mayo|huayc[áa]n|checta|chichictara|chavin|pusharo|peru|per[úu])\b", "Toro Muerto / Peru", "Peru", "PE"),
    (r"\b(atacama|chug[-\s]*chug|cerros?\s*pintados|ofrag[íi]a|yerbas\s*buenas|valle\s*del\s*encanto|el\s*m[ée]dano|llaima|tamentica|tarapac[áa]|arica|coquimbo|chile)\b", "Atacama / Chile", "Chile", "CL"),
    (r"\b(serra\s*da\s*capivara|pedra\s*furada|s[ãa]o\s*raimundo\s*nonato|piau[íi])\b", "Serra da Capivara", "Piauí", "BR"),
    (r"\b(pedra\s*do\s*ing[áa]|itacoatiara|para[íi]ba|cost[ãa]o\s*do\s*santinho|novo\s*air[ãa]o|amazonas|rio\s*negro|aiu[áa]|ca[áa]ri|brazil|brasil|pernambuco|cear[áa]|minas\s*gerais|bahia|santa\s*catarina|serra\s*da\s*lapa)\b", "Brazil", "Brazil", "BR"),
    (r"\b(chiribiquete|guaviare|san\s*agust[íi]n|el\s*abra|sutatausa|soacha|piedra\s*del\s*sol|cundinamarca|boyac[áa]|colombia)\b", "Colombia", "Colombia", "CO"),
    (r"\b(talampaya|tundukeral|cueva\s*de\s*las\s*manos|patagonia|rio\s*pinturas|la\s*rioja|catamarca|salta|jujuy|neuqu[ée]n|mendoza|c[óo]rdoba|cerro\s*colorado|argentina)\b", "Argentina", "Argentina", "AR"),
    (r"\b(caicara|orinoco|canaima|la\s*cumaca|morrocoy|venezuela|guiana|guyana|essequibo|timehri|suriname)\b", "Guiana Shield / Venezuela", "Northern South America", "VE"),
    (r"\b(ecuador|loja|cotopaxi|paute|carchi|napo)\b", "Ecuador", "Ecuador", "EC"),
    (r"\b(bolivia|samaipata|calacala|titicaca|oruro)\b", "Bolivia", "Bolivia", "BO"),
    (r"\b(uruguay|paraguay|amambay)\b", "Southern Cone", "South America", "UY"),
]

# Strictly Americas-appropriate motif patterns (avoid Nordic ship/lur/elk triggers in chronology.py)
MOTIF_PATTERNS: List[Tuple[str, str]] = [
    ("anthropomorph", r"\b(anthropomorph|human\s*figure|human|person|dancer|shaman|man\b|woman\b|figur[ae])\b"),
    ("mask_face", r"\b(mask|face|head|carita|rostro)\b"),
    ("hunter_warrior", r"\b(hunter|warrior|archer|bow\s*and\s*arrow|spear|atlatl)\b"),
    ("bighorn_sheep", r"\b(bighorn|mountain\s*sheep|sheep|ram\b)\b"),
    ("camelid", r"\b(llama|camelid|alpaca|guanaco|vicu[ñn]a)\b"),
    ("deer_cervid", r"\b(deer|stag|cervid|antler|venado|taruca)\b"),
    ("feline_jaguar", r"\b(jaguar|puma|cougar|mountain\s*lion|feline)\b"),
    ("quadruped", r"\b(quadruped|animal|dog|coyote|wolf|fox|tapir)\b"),
    ("bird", r"\b(bird|eagle|condor|thunderbird|owl|crane|heron|turkey|parrot|ave\b)\b"),
    ("snake", r"\b(snake|serpent|rattlesnake|serpiente|cobra)\b"),
    ("lizard_turtle", r"\b(lizard|frog|toad|turtle|tortoise|alligator|lagarto|sapo|rana)\b"),
    ("fish", r"\b(fish|salmon|whale|pez\b|peixe)\b"),
    ("handprint", r"\b(handprint|hand\s*print|hand\b|manos\b|mano\b)\b"),
    ("footprint", r"\b(footprint|foot\s*print|foot\s*sole|track|bear\s*track|huella|pie\b)\b"),
    ("geometric_spiral", r"\b(spiral|concentric|circle|labyrinth|maze|scroll|espiral|c[íi]rculo|laberinto)\b"),
    ("sun_symbol", r"\b(sun\b|solar|star|rayed|sol\b|estrella|aster)\b"),
    ("cup_mark", r"\b(cup[-\s]*(?:stone|mark|sculpture|and[-\s]*ring)|cupule|pocito)\b"),
    ("multi_motif_panel", r"\b(panel|frieze|wall|boulder|group|palimpsest|conjunto|mural)\b"),
]

WM_SEED_CATEGORIES: List[Tuple[str, str, int]] = [
    ("Category:Drawings of petroglyphs in the United States", "US", 2),
    ("Category:Annual report of the Bureau of American Ethnology to the Secretary of the Smithsonian Institution", "US", 1),
    ("Category:Petroglyphs in the United States", "US", 2),
    ("Category:Rock art in the United States", "US", 2),
    ("Category:Rock paintings in the United States", "US", 2),
    ("Category:Petroglyphs in Hawaii", "US", 1),
    ("Category:Petroglyphs in Puerto Rico", "PR", 2),
    ("Category:Caguana Indigenous Ceremonial Center", "PR", 1),
    ("Category:Piedra Escrita (Jayuya, Puerto Rico)", "PR", 1),
    ("Category:Petroglyphs in the Caribbean", "PR", 2),
    ("Category:Petroglyphs in Canada", "CA", 2),
    ("Category:Rock art in Canada", "CA", 2),
    ("Category:Peterborough Petroglyphs", "CA", 1),
    ("Category:Petroglyphs in Mexico", "MX", 2),
    ("Category:Rock art in Mexico", "MX", 2),
    ("Category:Rock paintings in Mexico", "MX", 2),
    ("Category:Petroglyphs in Peru", "PE", 2),
    ("Category:Rock art in Peru", "PE", 2),
    ("Category:Toro Muerto", "PE", 1),
    ("Category:Petroglyphs in Chile", "CL", 2),
    ("Category:Rock art in Chile", "CL", 2),
    ("Category:Petroglyphs in Brazil", "BR", 2),
    ("Category:Rock art in Brazil", "BR", 2),
    ("Category:Pedra do Ingá", "BR", 1),
    ("Category:Rock paintings in Brazil", "BR", 2),
    ("Category:Petroglyphs in Colombia", "CO", 2),
    ("Category:Rock art in Colombia", "CO", 2),
    ("Category:Petroglyphs in Argentina", "AR", 2),
    ("Category:Rock art in Argentina", "AR", 2),
    ("Category:Petroglyphs in Venezuela", "VE", 2),
    ("Category:Petroglyphs in Ecuador", "EC", 2),
    ("Category:Petroglyphs in Bolivia", "BO", 2),
    ("Category:Rock paintings in South America", "AR", 2),
]

WM_SEARCH_QUERIES: List[Tuple[str, str]] = [
    ('Mallery "Bureau of Ethnology" petroglyph OR pictograph', "US"),
    ('"Picture-writing of the American Indians"', "US"),
    ("filetype:svg petroglyph", "US"),
    ("filetype:svg petroglifo", "PE"),
    ("filetype:drawing petroglyph", "US"),
    ('"Toro Muerto" petroglyph OR petroglifo', "PE"),
    ('"Pedra do Ingá" OR "Serra da Capivara"', "BR"),
    ('"Newspaper Rock" OR "Nine Mile Canyon" OR "Barrier Canyon" OR "Sego Canyon"', "US"),
    ('"Petroglyph National Monument" OR "Coso" OR "Chalfant" OR "Pu\'u Loa"', "US"),
    ('"Peterborough Petroglyphs" OR "Writing-on-Stone" OR "Dighton Rock"', "US"),
    ('petroglifo dibujo OR calco OR relevamiento', "PE"),
    ('"Koch-Grünberg" Felszeichnungen', "BR"),
    ("Fewkes Porto Rico petroglyph", "PR"),
]

# Pre-1929 Public Domain IA monographs with Americas petroglyph plates
IA_PLATE_BOOKS: List[Dict[str, Any]] = [
    {
        "ident": "122921266-sudamerikanische-felszeichnungen",
        "title_prefix": "Koch-Grünberg 1907 Südamerikanische Felszeichnungen",
        "creator": "Theodor Koch-Grünberg (1872-1924)",
        "default_country": "BR",
        "default_site": "Rio Negro / Guiana Shield",
        "default_region": "Amazonas / Northern South America",
        "license": "Public Domain",
        "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
        "leaf_start": 6,
        "text_filter": True,
    },
    {
        "ident": "lospetroglifosde00oyar",
        "title_prefix": "Oyarzún 1910 Los petroglifos del Llaima",
        "creator": "Aureliano Oyarzún Navarro (1858-1947)",
        "default_country": "CL",
        "default_site": "Llaima",
        "default_region": "Araucanía, Chile",
        "license": "Public Domain",
        "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
        "leaf_start": 3,
        "text_filter": True,
    },
    {
        "ident": "rockinscriptions00bran",
        "title_prefix": "Branner 1884 Rock inscriptions in Brazil",
        "creator": "John Casper Branner (1850-1922)",
        "default_country": "BR",
        "default_site": "Pernambuco / Paraíba",
        "default_region": "Northeast Brazil",
        "license": "Public Domain",
        "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
        "leaf_start": 2,
        "text_filter": True,
    },
    {
        "ident": "rockcarvingsofha00judd",
        "title_prefix": "Judd 1904 Rock carvings of Hawaii",
        "creator": "Albert Francis Judd (1874-1939)",
        "default_country": "US",
        "default_site": "Hawaiian Petroglyphs",
        "default_region": "Hawaii",
        "license": "Public Domain",
        "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
        "leaf_start": 2,
        "text_filter": True,
    },
    {
        "ident": "petroglyphsofsai00huck",
        "title_prefix": "Huckerby 1914 Petroglyphs of Saint Vincent",
        "creator": "Thomas Huckerby",
        "default_country": "VC",
        "default_site": "St. Vincent",
        "default_region": "Lesser Antilles",
        "license": "Public Domain",
        "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
        "leaf_start": 2,
        "text_filter": True,
    },
    {
        "ident": "petroglyphsofgre13huck",
        "title_prefix": "Huckerby 1921 Petroglyphs of Grenada and St. Vincent",
        "creator": "Thomas Huckerby",
        "default_country": "GD",
        "default_site": "Grenada / St. Vincent",
        "default_region": "Lesser Antilles",
        "license": "Public Domain",
        "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
        "leaf_start": 2,
        "text_filter": True,
    },
    {
        "ident": "nicaraguanantiq00bova",
        "title_prefix": "Bovallius 1886 Nicaraguan Antiquities",
        "creator": "Carl Bovallius (1849-1907)",
        "default_country": "NI",
        "default_site": "Ometepe / Zapatera / Ceiba",
        "default_region": "Nicaragua",
        "license": "Public Domain",
        "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
        "leaf_start": 5,
        "illus_only": True,
        "text_filter": True,
    },
]


class RateLimiter:
    """Thread-safe polite HTTP fetcher with per-request pacing and 429 tracking."""

    def __init__(self, delay_s: float = REQUEST_DELAY_S) -> None:
        self.delay_s = delay_s
        self._lock = threading.Lock()
        self._last_t = 0.0
        self.total_requests = 0
        self.count_429 = 0
        self.halted = False

    def should_halt(self) -> bool:
        with self._lock:
            if self.halted:
                return True
            if self.total_requests >= 25 and (self.count_429 / self.total_requests) > 0.20:
                self.halted = True
                return True
            return False

    def get(
        self,
        session: requests.Session,
        url: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        timeout: int = 25,
        min_delay: Optional[float] = None,
    ) -> Optional[requests.Response]:
        if self.should_halt():
            return None
        wait_d = self.delay_s if min_delay is None else max(self.delay_s, min_delay)
        for attempt in range(4):
            if self.should_halt():
                return None
            with self._lock:
                now = time.monotonic()
                sleep_for = wait_d - (now - self._last_t)
                if sleep_for > 0:
                    time.sleep(sleep_for)
                self._last_t = time.monotonic()
                self.total_requests += 1
            try:
                r = session.get(url, params=params, timeout=timeout)
            except requests.RequestException:
                time.sleep(1.0 * (attempt + 1))
                continue
            if r.status_code == 429:
                with self._lock:
                    self.count_429 += 1
                if self.should_halt():
                    return r
                retry_after = r.headers.get("Retry-After")
                backoff = float(retry_after) if (retry_after and retry_after.isdigit()) else (2.0 * (2 ** attempt))
                time.sleep(min(backoff, 30.0))
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return r
        return None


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


def is_valid_americas_coord(lat: Any, lon: Any) -> bool:
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    # Americas bounding box including Alaska / Hawaii (-175 to -32 lon, -57 to 72 lat)
    return (-57.0 <= la <= 72.0) and (-175.0 <= lo <= -32.0)


def infer_americas_location(text: str, default_country: str = "US", default_site: str = "", default_region: str = "") -> Tuple[str, str, str]:
    low = text.lower()
    for pat, site, region, country in AMERICAS_SITE_RULES:
        if re.search(pat, low, flags=re.IGNORECASE):
            return site, region, country
    if re.search(r"\b(canada|canadian|ontario|quebec|alberta|manitoba|british\s*columbia)\b", low):
        return default_site or "Canada", default_region or "Canada", "CA"
    if re.search(r"\b(mexico|m[ée]xico|mexican)\b", low):
        return default_site or "Mexico", default_region or "Mexico", "MX"
    if re.search(r"\b(peru|per[úu]|peruvian)\b", low):
        return default_site or "Peru", default_region or "Peru", "PE"
    if re.search(r"\b(chile|chilean)\b", low):
        return default_site or "Chile", default_region or "Chile", "CL"
    if re.search(r"\b(brazil|brasil|brazilian)\b", low):
        return default_site or "Brazil", default_region or "Brazil", "BR"
    if re.search(r"\b(colombia|colombian)\b", low):
        return default_site or "Colombia", default_region or "Colombia", "CO"
    if re.search(r"\b(argentina|argentine|patagonia)\b", low):
        return default_site or "Argentina", default_region or "Argentina", "AR"
    if re.search(r"\b(puerto\s*rico|porto\s*rico)\b", low):
        return default_site or "Puerto Rico", default_region or "Puerto Rico", "PR"
    if re.search(r"\b(united\s*states|u\.s\.a\.|american\s*indians)\b", low):
        return default_site or "United States", default_region or "United States", "US"
    c = default_country if default_country in ALLOWED_COUNTRIES else "US"
    return default_site or c, default_region or c, c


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
    """Reject printed prose book pages lacking figure geometry."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False, "ok"
    h, w = img.shape
    if w < 260 or h < 260:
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

    thin_text_bands = sum(1 for r in runs if 4 <= r <= 32)
    tall_figure_bands = sum(1 for r in runs if r >= 65)
    if thin_text_bands >= 8 and tall_figure_bands == 0:
        return True, f"prose_text_sheet:thin={thin_text_bands}"
    return False, "ok"


def inspect_raster_bytes(
    raw_bytes: bytes,
    declared_mt: str,
    *,
    has_drawing_signal: bool = False,
    is_painted_signal: bool = False,
    is_monograph_plate: bool = False,
) -> Tuple[bool, int, int, str, str]:
    """Validate raster bytes: keep clean tracings/rubbings/RTI, quarantine painted_photo, reject scenic photos."""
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
    light_frac = float(np.mean((arr[..., 0] > 155) & (arr[..., 1] > 155) & (arr[..., 2] > 155)))
    dark_frac = float(np.mean((arr[..., 0] < 140) & (arr[..., 1] < 140) & (arr[..., 2] < 140) & (diff < 35)))
    red_frac = float(np.mean((arr[..., 0] >= 95) & ((arr[..., 0] - arr[..., 1]) >= 30) & ((arr[..., 0] - arr[..., 2]) >= 30) & (sat >= 0.25)))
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

    # Quarantine painted/pigment rock-art photos explicitly (never trace painted pictographs)
    if is_painted_signal and not is_monograph_plate and not (has_alpha_bg or (white_frac >= 0.72 and border_med_g >= 230.0 and border_mad <= 8.0 and mean_sat < 0.08)):
        if red_frac >= 0.01 or mean_sat >= 0.12 or sky_frac > 0.05:
            return True, w, h, "painted_photo", "pigment_pictograph_quarantined"

    if sky_frac > 0.35 or green_frac > 0.28:
        if is_painted_signal or red_frac >= 0.015:
            return True, w, h, "painted_photo", "painted_outdoor_quarantined"
        return False, w, h, "photo_other", "outdoor_scenic_photo"

    if declared_mt == "rti_3d":
        if mean_sat < 0.18 and sky_frac < 0.10 and green_frac < 0.10:
            return True, w, h, "rti_3d", "ok"
        return False, w, h, "photo_other", f"color_not_rti:sat={mean_sat:.2f}"

    is_clean_white_graphic = (
        has_alpha_bg
        or (white_frac >= 0.62 and border_med_g >= 225.0 and border_mad <= 10.0 and border_med_s <= 0.12 and green_frac < 0.15)
    )
    if is_clean_white_graphic:
        if white_frac > 0.9995 and not has_alpha_bg:
            return False, w, h, declared_mt, "nearly_blank"
        is_prose, prose_note = is_text_only_sheet(raw_bytes)
        if is_prose:
            return False, w, h, "photo_other", prose_note
        return True, w, h, "bw_tracing", "clean_white_graphic"

    if declared_mt == "rubbing_frottage":
        if red_frac >= 0.015:
            return True, w, h, "painted_photo", "painted_rubbing"
        if mean_sat < 0.14:
            return True, w, h, "rubbing_frottage", "ok"
        return False, w, h, "photo_other", f"color_not_rubbing:sat={mean_sat:.2f}"

    # Inverted white-on-black archival tracing/rubbing
    if has_drawing_signal and mean_sat < 0.09 and dark_frac >= 0.55 and light_frac >= 0.015:
        return True, w, h, "rubbing_frottage", "inverted_dark_plate"

    # Historical engraving / lithograph / aged cream-paper monograph plate (e.g. Mallery / Koch-Grunberg)
    if (has_drawing_signal or is_monograph_plate) and mean_sat < 0.24 and light_frac >= 0.35 and dark_frac >= 0.008 and sky_frac < 0.05 and green_frac < 0.08:
        is_prose, prose_note = is_text_only_sheet(raw_bytes)
        if is_prose:
            return False, w, h, "photo_other", prose_note
        return True, w, h, "bw_tracing", "historical_plate"

    # Standard grayscale B&W line tracing on light paper
    if mean_sat < 0.13 and light_frac >= 0.44 and dark_frac >= 0.0004 and white_frac <= 0.9995:
        is_prose, prose_note = is_text_only_sheet(raw_bytes)
        if is_prose:
            return False, w, h, "photo_other", prose_note
        return True, w, h, "bw_tracing", "ok"

    if is_painted_signal or red_frac >= 0.018:
        return True, w, h, "painted_photo", "pigment_or_red_paint_detected"

    return False, w, h, "photo_other", f"not_tracing:sat={mean_sat:.2f},light={light_frac:.2f},white={white_frac:.2f}"


# ---------------------------------------------------------------------------
# 1. Public Domain BAE / Mallery 1893 & 1886 + Pre-1929 IA Monographs
# ---------------------------------------------------------------------------

class MalleryHTMLParser(HTMLParser):
    """Extract section hierarchy and figure blocks (href/src + caption) from Gutenberg HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.h2 = ""
        self.h3 = ""
        self.h4 = ""
        self._in_heading: Optional[str] = None
        self._heading_buf: List[str] = []
        self._fig_depth = 0
        self._cap_depth = 0
        self._cur_href: Optional[str] = None
        self._cur_src: Optional[str] = None
        self._cap_buf: List[str] = []
        self.figures: List[Dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        ad = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t in ("h1", "h2", "h3", "h4"):
            self._in_heading = t
            self._heading_buf = []
        elif t == "div":
            cls = ad.get("class", "").lower()
            if self._fig_depth > 0:
                self._fig_depth += 1
                if self._cap_depth > 0:
                    self._cap_depth += 1
                elif "caption" in cls:
                    self._cap_depth = 1
            elif "figcenter" in cls or "figleft" in cls or "figright" in cls or cls == "fig":
                self._fig_depth = 1
                self._cap_depth = 0
                self._cur_href = None
                self._cur_src = None
                self._cap_buf = []
        elif self._fig_depth > 0:
            if t == "a" and not self._cur_href:
                href = ad.get("href", "")
                if "images/" in href:
                    self._cur_href = href
            elif t == "img" and not self._cur_src:
                src = ad.get("src", "")
                if "images/" in src:
                    self._cur_src = src
            elif t == "p" and "caption" in ad.get("class", "").lower() and self._cap_depth == 0:
                self._cap_depth = 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._in_heading == t:
            txt = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if t in ("h1", "h2"):
                self.h2, self.h3, self.h4 = txt, "", ""
            elif t == "h3":
                self.h3, self.h4 = txt, ""
            elif t == "h4":
                self.h4 = txt
            self._in_heading = None
        elif t == "div" and self._fig_depth > 0:
            if self._cap_depth > 0:
                self._cap_depth -= 1
            self._fig_depth -= 1
            if self._fig_depth == 0:
                img_rel = self._cur_href or self._cur_src
                cap = re.sub(r"\s+", " ", "".join(self._cap_buf)).strip()
                if img_rel:
                    self.figures.append({
                        "img_rel": img_rel,
                        "caption": cap,
                        "h2": self.h2,
                        "h3": self.h3,
                        "h4": self.h4,
                    })
        elif t == "p" and self._fig_depth > 0 and self._cap_depth == 1:
            self._cap_depth = 0

    def handle_data(self, data: str) -> None:
        if self._in_heading:
            self._heading_buf.append(data)
        elif self._fig_depth > 0 and self._cap_depth > 0:
            self._cap_buf.append(data)


def _extract_mallery_figures(
    session: requests.Session,
    limiter: RateLimiter,
    ident: str,
    htm_rel: str,
    year_label: str,
    report_label: str,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    url = f"https://archive.org/download/{ident}/{htm_rel}"
    r = limiter.get(session, url, timeout=45)
    if not r or not r.ok:
        return []
    parser = MalleryHTMLParser()
    parser.feed(r.text)

    base_dir = htm_rel.rsplit("/", 1)[0] if "/" in htm_rel else ""
    cands: List[Dict[str, Any]] = []
    seen_img: Set[str] = set()
    rock_cap_re = re.compile(
        r"\b(petroglyph|rock\s*carving|carved\s*on\s*rock|on\s*rock|dighton|"
        r"boulder|cliff|cup[-\s]*sculpture|inscribed\s*rock|painted\s*rock|"
        r"colored\s*pictograph|pipe[-\s]*stone|pipestone|oakley|keams|"
        r"canyon|gorge|river\s*bank|guiana|brazil|peru|chile|mexico|porto\s*rico|"
        r"puerto\s*rico|utah|arizona|new\s*mexico|california|nevada|oregon|"
        r"washington|idaho|wyoming|colorado|texas|ontario|nova\s*scotia|manitoba|"
        r"british\s*columbia|alaska|pennsylvania|ohio|west\s*virginia)\b",
        re.IGNORECASE,
    )
    non_rock_re = re.compile(
        r"\b(birch[\s-]*bark|winter\s*count|buffalo|robe|skin\b|hide\b|blanket|"
        r"wampum|belt|bark\s*scroll|song\s*record|tattoo|totem\s*post|wooden|"
        r"gourd|shell\s*gorget|pottery|vessel|calendar\s*stick|notched\s*stick|"
        r"sign\s*language|gesture|census|roster|colophon|cover)\b",
        re.IGNORECASE,
    )

    for fig in parser.figures:
        rel = fig["img_rel"]
        if rel in seen_img:
            continue
        seen_img.add(rel)
        if any(x in rel.lower() for x in ("colophon", "cover", "sig.", "title")):
            continue

        h2, h3, h4 = fig["h2"], fig["h3"], fig["h4"]
        cap = fig["caption"]
        sec_blob = f"{h2} {h3} {h4}".lower()

        # Skip Extra-Limital (Australia, Oceania, Europe, Africa, Asia)
        if any(x in sec_blob for x in ("extra-limital", "australia", "oceanica", "europe", "africa", "asia", "foreign petroglyphs")):
            if not any(x in sec_blob for x in ("south america", "british guiana", "brazil", "peru")):
                continue
        if NON_AMERICAS_RE.search(f"{h3} {h4} {cap}"):
            continue

        in_petro_ch = (
            "petroglyphs" in sec_blob
            or "distribution of petroglyphs" in sec_blob
            or "cup sculptures" in sec_blob
            or "colored pictographs on rocks" in sec_blob
            or "dighton rock" in sec_blob
        )
        if in_petro_ch:
            if non_rock_re.search(cap):
                continue
        else:
            # Outside Ch I-III, require explicit rock/petroglyph wording and zero non-rock media
            if non_rock_re.search(cap) or not rock_cap_re.search(cap):
                continue
            # Also exclude birchbark/hide sections even if caption mentions a state
            if any(x in sec_blob for x in ("winter count", "tattoo", "wampum", "bark", "skins", "census", "roster", "songs", "gesture")):
                continue

        full_rel = f"{base_dir}/{rel}" if base_dir else rel
        dl_url = f"https://archive.org/download/{ident}/{full_rel}"
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(rel).stem)
        sid = f"mallery_{year_label}_{slug}"
        if sid in existing_ids or dl_url in existing_urls:
            continue

        combo = f"{h2} {h3} {h4} {cap}"
        site, region, country = infer_americas_location(combo, default_country="US")
        if country not in ALLOWED_COUNTRIES:
            continue

        is_painted = "colored pictographs" in sec_blob or bool(re.search(r"\b(painted\s*in\s*red|red\s*ochre|colored\s*pictograph)\b", cap, re.I))
        title = cap[:180] if cap else f"Mallery {year_label} {h4 or h3 or h2}"
        cands.append({
            "source_id": sid,
            "source_archive": "smithsonian_bae_ia",
            "title": title,
            "description": f"Garrick Mallery ({year_label}), {report_label} [{h2} / {h3} / {h4}]: {cap}".strip()[:500],
            "site": site,
            "region": region,
            "country": country,
            "period": "unknown",
            "media_type": "bw_tracing",
            "motif_hints": infer_motif_hints(combo),
            "coordinates": None,
            "source_url": f"https://archive.org/details/{ident}",
            "download_url": dl_url,
            "creator": f"Garrick Mallery (1831-1894), Bureau of American Ethnology ({year_label})",
            "license": "Public Domain",
            "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
            "commercial_ok": True,
            "_has_draw_signal": True,
            "_is_painted_signal": is_painted,
            "_is_monograph_plate": True,
        })
    return cands


def collect_ia_monographs(
    session: requests.Session,
    limiter: RateLimiter,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    print("[1/5] Harvesting Public Domain BAE Mallery (1886/1893) & Pre-1929 Americas Monographs...", flush=True)
    cands: List[Dict[str, Any]] = []

    cands.extend(_extract_mallery_figures(
        session, limiter,
        "picturewritingof54653gut", "54653-h/54653-h.htm",
        "1893", "10th Annual Report of the Bureau of Ethnology (1888-89)",
        existing_ids, existing_urls,
    ))
    cands.extend(_extract_mallery_figures(
        session, limiter,
        "pictographsofthe54643gut", "54643-h/54643-h.htm",
        "1886", "4th Annual Report of the Bureau of Ethnology (1882-83)",
        existing_ids, existing_urls,
    ))
    print(f"  Mallery 1893+1886 extracted candidates: {len(cands)}", flush=True)

    # Pre-1929 PD monograph plates via IA scandata.xml
    for bk in IA_PLATE_BOOKS:
        if limiter.should_halt():
            break
        ident = bk["ident"]
        mr = limiter.get(session, f"https://archive.org/metadata/{ident}/files", timeout=25)
        if not mr or not mr.ok:
            continue
        sc_name = None
        for f in mr.json().get("result", []):
            if str(f.get("name", "")).endswith("scandata.xml"):
                sc_name = f["name"]
                break
        if not sc_name:
            continue
        sr = limiter.get(session, f"https://archive.org/download/{ident}/{sc_name}", timeout=25)
        if not sr or not sr.ok:
            continue
        try:
            root = ET.fromstring(sr.content)
        except ET.ParseError:
            continue

        bk_count = 0
        for p in root.findall(".//page"):
            leaf_s = p.attrib.get("leafNum")
            if not leaf_s or not leaf_s.isdigit():
                continue
            leaf = int(leaf_s)
            if leaf < bk.get("leaf_start", 2):
                continue
            pt = (p.findtext("pageType") or "").strip().lower()
            if pt in ("cover", "color card", "white card", "delete", "copyright", "title", "contents", "index"):
                continue
            if bk.get("illus_only") and pt not in ("illustrations", "illustration", "plate", "fold out", "foldout"):
                continue
            sid = f"ia_{re.sub(r'[^a-zA-Z0-9]+', '_', ident)}_n{leaf}"
            dl_url = f"https://archive.org/download/{ident}/page/n{leaf}_w1200.jpg"
            if sid in existing_ids or dl_url in existing_urls:
                continue
            cands.append({
                "source_id": sid,
                "source_archive": "internet_archive",
                "title": f"{bk['title_prefix']} — Plate/Leaf {leaf}",
                "description": f"{bk['title_prefix']} (Public Domain digitization, leaf {leaf})",
                "site": bk["default_site"],
                "region": bk["default_region"],
                "country": bk["default_country"],
                "period": "unknown",
                "media_type": "bw_tracing",
                "motif_hints": [],
                "coordinates": None,
                "source_url": f"https://archive.org/details/{ident}/page/n{leaf}/mode/1up",
                "download_url": dl_url,
                "creator": bk["creator"],
                "license": bk["license"],
                "license_url": bk["license_url"],
                "commercial_ok": True,
                "_has_draw_signal": True,
                "_is_painted_signal": False,
                "_is_monograph_plate": True,
            })
            bk_count += 1
        print(f"  IA book {ident}: {bk_count} candidate leaves", flush=True)

    return cands


# ---------------------------------------------------------------------------
# 2. Wikimedia Commons Americas Deep Crawler
# ---------------------------------------------------------------------------

def collect_wikimedia_americas(
    session: requests.Session,
    limiter: RateLimiter,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    print("[2/5] Crawling Wikimedia Commons Americas categories & CirrusSearch...", flush=True)
    titles: Dict[str, str] = {}

    def add_title(t: str, chint: str) -> None:
        if not t.startswith("File:"):
            return
        low = t.lower()
        if any(x in low for x in (
            "commons-logo", "wikidata", "ambox", "edit-clear", "flag_of", "flag of",
            "location_map", "map_of", "coat_of_arms", "coat of arms", "herald",
            "easter_island", "easter island", "rapa_nui", "rapa nui", "orongo",
            "parking", "sign_", "trail_sign",
        )):
            return
        titles.setdefault(t, chint)

    visited_cats: Set[str] = set()
    queue: deque[Tuple[str, str, int]] = deque()
    for cat, chint, depth in WM_SEED_CATEGORIES:
        if cat not in visited_cats:
            visited_cats.add(cat)
            queue.append((cat, chint, depth))

    skip_sub_re = re.compile(
        r"(easter\s*island|rapa\s*nui|orongo|visitor|parking|trail|flora|fauna|"
        r"bird|mammal|amphibian|reptile|landscape|geology|canyon\s*view|hotel|"
        r"museum\s*building|people|tourist|map|flag|herald)",
        re.IGNORECASE,
    )

    while queue and len(visited_cats) < 420 and not limiter.should_halt():
        cat, chint, rem_d = queue.popleft()
        cmcont = None
        while not limiter.should_halt():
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
            r = limiter.get(session, "https://commons.wikimedia.org/w/api.php", params=params, timeout=20)
            if not r or not r.ok:
                break
            data = r.json()
            for m in data.get("query", {}).get("categorymembers", []):
                if m.get("ns") == 6:
                    add_title(m["title"], chint)
                elif m.get("ns") == 14 and rem_d > 0:
                    sub = m["title"]
                    if not skip_sub_re.search(sub) and sub not in visited_cats:
                        visited_cats.add(sub)
                        queue.append((sub, chint, rem_d - 1))
            cmcont = data.get("continue", {}).get("cmcontinue")
            if not cmcont:
                break

    for q, chint in WM_SEARCH_QUERIES:
        if limiter.should_halt():
            break
        r = limiter.get(
            session,
            "https://commons.wikimedia.org/w/api.php",
            params={"action": "query", "list": "search", "srnamespace": 6, "srsearch": q, "srlimit": 50, "format": "json", "formatversion": 2},
            timeout=20,
        )
        if r and r.ok:
            for h in r.json().get("query", {}).get("search", []):
                add_title(h["title"], chint)

    all_titles = sorted(titles.keys())
    print(f"  Wikimedia Americas titles gathered: {len(all_titles)} across {len(visited_cats)} categories", flush=True)

    cands: List[Dict[str, Any]] = []
    rock_signal_re = re.compile(
        r"(petroglyph|pictograph|rock\s*art|rock\s*carving|rock\s*painting|rock\s*drawing|"
        r"petroglifo|pintura\s*rupestre|arte\s*rupestre|gravura\s*rupestre|itacoatiara|"
        r"felszeichnung|boulder|newspaper\s*rock|nine\s*mile|barrier\s*canyon|fremont|"
        r"toro\s*muerto|pedra\s*do\s*ing[áa]|serra\s*da\s*capivara|peterborough|dighton|"
        r"caguana|piedra\s*escrita|pu['’]?u\s*loa|puako|mallery|bureau\s*of\s*(?:american\s*)?ethnology|"
        r"cup[-\s]*mark|cupule)",
        re.IGNORECASE,
    )

    for i in range(0, len(all_titles), 30):
        if limiter.should_halt():
            break
        batch = all_titles[i:i + 30]
        r = limiter.get(
            session,
            "https://commons.wikimedia.org/w/api.php",
            params={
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
        if not r or not r.ok:
            continue
        pages = r.json().get("query", {}).get("pages", [])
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

            if NON_AMERICAS_RE.search(combo) or JUNK_ITEM_RE.search(f"{title} {cats}"):
                continue
            if not rock_signal_re.search(combo):
                continue

            is_svg = mime == "image/svg+xml"
            has_rub = bool(RUBBING_SIGNAL_RE.search(combo))
            has_rti = bool(RTI_3D_SIGNAL_RE.search(combo))
            has_draw = bool(DRAWING_SIGNAL_RE.search(combo)) or ("drawings of petroglyphs" in cats.lower())
            is_painted = bool(PAINTED_SIGNAL_RE.search(combo)) or ("rock paintings" in cats.lower())

            # For JPEG photos without drawing/rubbing/RTI/painted signal, still inspect pixels,
            # EXCEPT skip obvious non-drawing park photos from Serra da Capivara unless rock/painting is in title/desc
            if "serra da capivara" in cats.lower() and not rock_signal_re.search(f"{title} {desc}"):
                continue

            mt = "svg_vector" if is_svg else ("rti_3d" if has_rti else ("rubbing_frottage" if has_rub else "bw_tracing"))
            chint = titles.get(title, "US")
            site, region, country = infer_americas_location(combo, default_country=chint)
            if country not in ALLOWED_COUNTRIES:
                continue

            coords = None
            if p.get("coordinates"):
                c0 = p["coordinates"][0]
                if is_valid_americas_coord(c0.get("lat"), c0.get("lon")):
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
                    if is_valid_americas_coord(lat_s, lon_s):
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
                "period": "unknown",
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
                "_is_painted_signal": is_painted,
                "_is_monograph_plate": "bureau of american ethnology" in combo.lower() or "mallery" in combo.lower(),
            })

    print(f"  Wikimedia Americas candidates after metadata filter: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# 3. Smithsonian Open Access API (api.si.edu)
# ---------------------------------------------------------------------------

def collect_smithsonian(
    session: requests.Session,
    limiter: RateLimiter,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> Tuple[List[Dict[str, Any]], str]:
    print("[3/5] Querying Smithsonian Open Access API (api.si.edu, CC0)...", flush=True)
    cands: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    status_note = "ok"

    for q in ['petroglyph', '"rock art"', 'pictograph rock', 'Mallery petroglyph']:
        if limiter.should_halt():
            status_note = "halted_429"
            break
        r = limiter.get(
            session,
            "https://api.si.edu/openaccess/api/v1.0/search",
            params={"q": q, "api_key": "DEMO_KEY", "rows": 200},
            timeout=25,
            min_delay=1.5,
        )
        if not r:
            status_note = "request_failed"
            continue
        if r.status_code == 429:
            status_note = "rate_limited_429"
            break
        if not r.ok:
            status_note = f"http_{r.status_code}"
            continue

        rows = r.json().get("response", {}).get("rows", [])
        for row in rows:
            rid = str(row.get("id") or "")
            if not rid or rid in seen_ids:
                continue
            seen_ids.add(rid)
            content = row.get("content", {})
            dnr = content.get("descriptiveNonRepeating", {})
            usage = (dnr.get("metadata_usage") or {}).get("access", "")
            if usage and usage.upper() != "CC0":
                continue
            media = (dnr.get("online_media") or {}).get("media", [])
            if not media:
                continue

            img_url = None
            for m in media:
                if str(m.get("type", "")).lower() == "images":
                    c_url = m.get("content") or m.get("thumbnail")
                    if c_url and ("ids.si.edu" in c_url or c_url.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))):
                        img_url = c_url
                        break
            if not img_url:
                continue

            sid = f"si_{re.sub(r'[^a-zA-Z0-9_-]+', '_', rid)}"
            if sid in existing_ids or img_url in existing_urls:
                continue

            title = str(row.get("title") or "Smithsonian Rock Art").strip()
            freetext = content.get("freetext", {})
            notes = " ".join(str(x.get("content", "")) for k in ("notes", "physicalDescription", "topic") for x in freetext.get(k, []))
            place_list = content.get("indexedStructured", {}).get("place", [])
            place_str = " ".join(str(p) for p in place_list)
            combo = f"{title} {notes} {place_str}"
            if NON_AMERICAS_RE.search(combo) or JUNK_ITEM_RE.search(combo):
                continue

            site, region, country = infer_americas_location(combo, default_country="US")
            if country not in ALLOWED_COUNTRIES:
                continue

            has_draw = bool(DRAWING_SIGNAL_RE.search(combo))
            has_rub = bool(RUBBING_SIGNAL_RE.search(combo))
            is_painted = bool(PAINTED_SIGNAL_RE.search(combo))

            cands.append({
                "source_id": sid,
                "source_archive": "smithsonian",
                "title": title[:180],
                "description": (notes or title)[:500],
                "site": site,
                "region": region,
                "country": country,
                "period": "unknown",
                "media_type": "rubbing_frottage" if has_rub else "bw_tracing",
                "motif_hints": infer_motif_hints(combo),
                "coordinates": None,
                "source_url": dnr.get("record_link") or f"https://collections.si.edu/search/detail/{rid}",
                "download_url": img_url,
                "creator": f"Smithsonian Institution ({dnr.get('data_source', 'Open Access')})",
                "license": "CC0 1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "commercial_ok": True,
                "_has_draw_signal": has_draw or has_rub,
                "_is_painted_signal": is_painted,
                "_is_monograph_plate": False,
            })

    print(f"  Smithsonian Open Access status={status_note}, candidates={len(cands)}", flush=True)
    return cands, status_note


# ---------------------------------------------------------------------------
# 4. Zenodo Open Access API (Americas Petroglyph / 3D / RTI / Tracings)
# ---------------------------------------------------------------------------

def collect_zenodo_americas(
    session: requests.Session,
    limiter: RateLimiter,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    print("[4/5] Querying Zenodo Open Access API for Americas rock art...", flush=True)
    hits_by_id: Dict[int, Dict[str, Any]] = {}
    queries = [
        'petroglyph AND (Texas OR Alibates OR Utah OR Arizona OR California OR Nevada OR "New Mexico" OR Hawaii OR Peru OR Chile OR Brazil OR Argentina OR Colombia OR Canada OR Mexico)',
        '"Toro Muerto" AND (petroglyph OR rock)',
        '"rock art" AND (Peru OR Chile OR Brazil OR Argentina OR Colombia OR Utah OR Arizona OR California OR "Puerto Rico")',
        'petroglifo AND (Peru OR Chile OR Brazil OR Argentina OR Colombia OR Mexico OR Venezuela)',
    ]
    for q in queries:
        if limiter.should_halt():
            break
        r = limiter.get(session, "https://zenodo.org/api/records", params={"q": q, "size": 50}, timeout=20)
        if not r or not r.ok:
            continue
        for h in r.json().get("hits", {}).get("hits", []):
            hid = h.get("id")
            if hid:
                hits_by_id[int(hid)] = h

    cands: List[Dict[str, Any]] = []
    for hid, h in hits_by_id.items():
        meta = h.get("metadata", {})
        lic_id = str((meta.get("license") or {}).get("id") or "")
        lic_name, lic_url, comm_ok = normalize_license(lic_id)
        if not comm_ok:
            continue
        title = str(meta.get("title") or "").strip()
        desc = strip_html(str(meta.get("description") or ""))[:500]
        combo = f"{title} {desc}"
        if NON_AMERICAS_RE.search(combo) or JUNK_ITEM_RE.search(combo):
            continue
        if not re.search(r"\b(petroglyph|petroglifo|rock\s*art|rock\s*carving|arte\s*rupestre|gravura\s*rupestre|pictograph)\b", combo, re.I):
            continue

        site, region, country = infer_americas_location(combo, default_country="US")
        if country not in ALLOWED_COUNTRIES:
            continue

        creators = ", ".join(c.get("name", "") for c in meta.get("creators", []) if c.get("name")) or "Zenodo Contributor"
        has_3d_glb = any(str(f.get("key", "")).lower().endswith((".glb", ".obj", ".ply")) for f in h.get("files", []))
        is_rti_or_3d = has_3d_glb or bool(RTI_3D_SIGNAL_RE.search(combo))
        is_painted = bool(PAINTED_SIGNAL_RE.search(combo))

        for f in h.get("files", []):
            key = str(f.get("key") or "")
            ext = Path(key).suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg", ".svg", ".tif", ".tiff"):
                continue
            dl_url = (f.get("links") or {}).get("self") or f"https://zenodo.org/api/records/{hid}/files/{quote(key)}/content"
            sid = f"zenodo_{hid}_{re.sub(r'[^a-zA-Z0-9_-]+', '_', key)}"
            if sid in existing_ids or dl_url in existing_urls:
                continue
            mt = "svg_vector" if ext == ".svg" else ("rti_3d" if is_rti_or_3d else "bw_tracing")
            cands.append({
                "source_id": sid,
                "source_archive": "zenodo",
                "title": f"{title} ({key})"[:180],
                "description": desc or title,
                "site": site,
                "region": region,
                "country": country,
                "period": "unknown",
                "media_type": mt,
                "motif_hints": infer_motif_hints(combo),
                "coordinates": None,
                "source_url": f"https://zenodo.org/records/{hid}",
                "download_url": dl_url,
                "creator": creators[:180],
                "license": lic_name,
                "license_url": lic_url,
                "commercial_ok": True,
                "_has_draw_signal": True,
                "_is_painted_signal": is_painted,
                "_is_monograph_plate": False,
            })

    print(f"  Zenodo Americas candidates: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# 5. NPS NPGallery Open API + Polite Library of Congress Check
# ---------------------------------------------------------------------------

def collect_nps_and_loc_check(
    session: requests.Session,
    limiter: RateLimiter,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> Tuple[List[Dict[str, Any]], str]:
    print("[5/5] Checking Library of Congress & querying NPS NPGallery (Public Domain)...", flush=True)

    # Polite single check on Library of Congress (never bypass 403)
    loc_status = "unknown"
    r_loc = limiter.get(
        session,
        "https://www.loc.gov/pictures/search/",
        params={"q": "petroglyph", "fo": "json", "c": 20},
        timeout=15,
    )
    if r_loc is None:
        loc_status = "unreachable"
    elif r_loc.status_code == 403:
        loc_status = "403_blocked_not_bypassed"
    elif r_loc.ok:
        loc_status = "200_ok"
    else:
        loc_status = f"http_{r_loc.status_code}"
    print(f"  loc.gov status: {loc_status}", flush=True)

    cands: List[Dict[str, Any]] = []
    seen_assets: Set[str] = set()
    for q in ['petroglyph', 'petroglyphs', '"Newspaper Rock"', '"Petroglyph National Monument"', 'pictograph']:
        for page in (1, 2, 3):
            if limiter.should_halt():
                break
            r = limiter.get(
                session,
                "https://npgallery.nps.gov/Search/SearchResults",
                params={"q": q, "pageSize": 50, "page": page},
                timeout=20,
            )
            if not r or not r.ok:
                break
            results = r.json().get("Results") or []
            if not results:
                break
            for item in results:
                asset = item.get("Asset") or {}
                aid = str(asset.get("AssetID") or "")
                if not aid or aid in seen_assets:
                    continue
                seen_assets.add(aid)
                ci = asset.get("ConstraintsInformation") or {}
                lic_raw = str(ci.get("Constraint") or "")
                lic_name, lic_url, comm_ok = normalize_license(lic_raw)
                if not comm_ok:
                    continue
                if str(asset.get("AssetBaseType") or "").lower() not in ("image", "file", "graphic"):
                    continue
                title = str(asset.get("Title") or "").strip()
                desc = str(asset.get("Description") or "").strip()[:500]
                park = str(asset.get("ParkName") or "").strip()
                combo = f"{title} {desc} {park}"
                if NON_AMERICAS_RE.search(combo) or JUNK_ITEM_RE.search(combo):
                    continue
                if not re.search(r"\b(petroglyph|pictograph|rock\s*art|rock\s*carving|newspaper\s*rock|pu['’]?u\s*loa|puako)\b", combo, re.I):
                    continue

                sid = f"nps_{aid}"
                dl_url = f"https://npgallery.nps.gov/GetAsset/{aid}/original"
                if sid in existing_ids or dl_url in existing_urls:
                    continue

                site, region, country = infer_americas_location(combo, default_country="US")
                has_draw = bool(DRAWING_SIGNAL_RE.search(combo))
                is_painted = bool(PAINTED_SIGNAL_RE.search(combo))
                cands.append({
                    "source_id": sid,
                    "source_archive": "nps_npgallery",
                    "title": title or f"NPS {park} Petroglyph",
                    "description": f"{desc} (Park: {park})".strip()[:500],
                    "site": site,
                    "region": region,
                    "country": country,
                    "period": "unknown",
                    "media_type": "bw_tracing",
                    "motif_hints": infer_motif_hints(combo),
                    "coordinates": None,
                    "source_url": f"https://npgallery.nps.gov/AssetDetail/{aid}",
                    "download_url": dl_url,
                    "creator": f"National Park Service ({park or 'NPS'})",
                    "license": lic_name,
                    "license_url": lic_url,
                    "commercial_ok": True,
                    "_has_draw_signal": has_draw,
                    "_is_painted_signal": is_painted,
                    "_is_monograph_plate": False,
                })
            if len(results) < 50:
                break

    print(f"  NPS NPGallery candidates: {len(cands)}", flush=True)
    return cands, loc_status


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
    limiter = RateLimiter(delay_s=REQUEST_DELAY_S)

    all_cands: List[Dict[str, Any]] = []
    all_cands.extend(collect_ia_monographs(session, limiter, existing_ids, existing_urls))
    all_cands.extend(collect_wikimedia_americas(session, limiter, existing_ids, existing_urls))
    si_cands, si_status = collect_smithsonian(session, limiter, existing_ids, existing_urls)
    all_cands.extend(si_cands)
    all_cands.extend(collect_zenodo_americas(session, limiter, existing_ids, existing_urls))
    nps_cands, loc_status = collect_nps_and_loc_check(session, limiter, existing_ids, existing_urls)
    all_cands.extend(nps_cands)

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

    print(f"Processing {len(uniq_cands)} unique candidates (pre-deduped {pre_dedup}) with max_workers={MAX_WORKERS}...", flush=True)
    stats: Counter[str] = Counter()
    manifest_records: List[Dict[str, Any]] = []

    def process_one(c: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], str]:
        if limiter.should_halt():
            return "halted", None, "halted_429_threshold"
        sid = c["source_id"]
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", sid)
        is_svg = c["media_type"] == "svg_vector" or c["download_url"].split("?")[0].lower().endswith(".svg")

        sess = make_session()
        resp = limiter.get(sess, c["download_url"], timeout=35)
        if resp is None:
            return "reject", None, "http_err"
        if resp.status_code in (403, 429):
            return "rate_limit", None, f"http_{resp.status_code}"
        if resp.status_code != 200:
            return "reject", None, f"http_{resp.status_code}"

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
                is_painted_signal=bool(c.get("_is_painted_signal")),
                is_monograph_plate=bool(c.get("_is_monograph_plate")),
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
        rel_path = f"sources/americas_wave5/{'quarantine_raw' if quarantined else 'raw'}/{fname}"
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
            "quarantine_reason": "painted_photo: pigment rock painting — NEVER trace" if quarantined else None,
            "traceable": refined_mt in ("svg_vector", "bw_tracing", "rubbing_frottage", "rti_3d"),
            **chron,
        })
        return "ok", out, "ok"

    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(process_one, c) for c in uniq_cands]
        for fut in as_completed(futs):
            done += 1
            st, rec, reason = fut.result()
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
            if done % 100 == 0 or done == len(uniq_cands):
                print(f"  Progress: {done}/{len(uniq_cands)} | kept={len(manifest_records)} | 429s={limiter.count_429}/{limiter.total_requests} ({time.time()-t0:.1f}s)", flush=True)

    # Refresh sibling dedup keys right before finalizing in case sibling crawlers finished concurrently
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
        "http_rate_limiting": {
            "total_requests": limiter.total_requests,
            "count_429": limiter.count_429,
            "halted_early": limiter.halted,
            "loc_gov_status": loc_status,
            "smithsonian_status": si_status,
        },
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
