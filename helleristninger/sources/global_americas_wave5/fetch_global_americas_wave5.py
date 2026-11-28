#!/usr/bin/env python3
"""
Global Americas Wave 5 Open Rock-Art & Petroglyph Harvester
(helleristninger/sources/global_americas_wave5/).

Harvests a massive, geographically & chronologically diverse corpus of traceable
petroglyph/pictograph drawings, tracings, vector SVGs, rubbings, and 3D reliefs
strictly across North America, Mesoamerica, the Caribbean, and South America:

  1. Landmark Public Domain Tracing Corpora (Internet Archive / Project Gutenberg / BAE):
     - Garrick Mallery (1893) *Picture-Writing of the American Indians*
       (10th Annual Report of the Bureau of Ethnology, Smithsonian — PG #54653 / IA)
       with strict exclusion of Chapter IV (Extra-limital / Old World) & non-Americas
       comparative figures, keeping high-res pre-cropped Indigenous American plates/figures.
     - Garrick Mallery (1886) *Pictographs of the North American Indians*
       (4th Annual Report BAE — PG #54643 / IA), deduplicated by SHA-256 & perceptual
       dHash against 1893 and strictly excluding Foreign Petroglyphs.
     - Adán Quiroga (1901) *La cruz en América* (Argentina, PG #54064 / IA) — rock-art
       petroglyph/pictograph figures only.
     - Dedicated Worldwide Public Domain Rock-Art Plate Monographs (strict OCR +
       visual prose-band plate filtering so ONLY pure petroglyph plates enter):
         * Theodor Koch-Grünberg (1907) *Südamerikanische Felszeichnungen* (BR/VE/CO/GY)
         * Aureliano Oyarzún Navarro (1910) *Los petroglifos del Llaima* (CL)
         * Thomas Huckerby (1914) *Petroglyphs of Saint Vincent* (VC)
         * Thomas Huckerby (1921) *Petroglyphs of Grenada and St. Vincent* (GD/VC)
         * C.F. Newcombe (1907) *Petroglyphs in British Columbia* (CA)
         * John Casper Branner (1884) *Rock Inscriptions in Brazil* (BR)
         * Charles Frederick Hartt (1871) *Brazilian Rock Inscriptions* (BR)
         * Alphonse Pinart (1890) *Aperçu sur l'île d'Aruba... ses pétroglyphes* (AW)
         * T.A. Bendrat (1912) *Petroglyphs near Caicara on the Orinoco* (VE)
         * Jesse Walter Fewkes (1890) *A Pictograph from Nova Scotia* (CA)
     - Targeted IIIF Plate Extractions from Multi-Topic PD Monographs:
         * Edmund Burke Delabarre (1928) *Dighton Rock* (US — New England tracings)
         * Harlan I. Smith (1923) *An Album of Prehistoric Canadian Art* (CA — rock art plates)
         * A.V. Kidder & S.J. Guernsey (1919) *Northeastern Arizona* BAE Bull. 65 (US — pictographs)
         * Jesse Walter Fewkes (1907) *Aborigines of Porto Rico* BAE 25th Rep. (PR/VC — petroglyphs)
         * Carl Bovallius (1886) *Nicaraguan Antiquities* (NI — Ceiba rock carvings)
  2. Wikimedia Commons Deep Americas Crawl:
     - North America (US Southwest/Utah/Fremont/Barrier Canyon/Newspaper Rock/
       Petroglyph NM/Coso/Columbia River/Dinwoody/Hohokam/Anasazi/Chumash, Canada
       Peterborough/Writing-on-Stone/Kejimkujik), Mexico, Caribbean (Taíno/Caguana/
       Reef Bay/Aruba/Puerto Rico/DR), South America (Peru Toro Muerto/Miculla/Checta,
       Chile Atacama, Brazil Pedra do Ingá/Serra da Capivara, Argentina Patagonia,
       Bolivia, Colombia, Venezuela, Ecuador, Uruguay).
     - Strict traceable filter (svg_vector, bw_tracing, rubbing_frottage, rti_3d);
       scenic rock photos rejected; painted_photo quarantined to quarantine_raw/.
  3. Zenodo Open Americas 3D & Rock-Art Datasets (CC BY / CC BY-SA / CC0):
     - US & Latin American open 3D relief renders (Alibates TX, NE Arizona, Utah Lake,
       Virgin Branch Puebloan, Mojave CA, La Piedra Escrita, etc.) with strict grayscale/
       relief quality gate (rejecting color textured outdoor cliff photos).

Strict deduplication by source_id, normalized download_url, and SHA-256 against
ALL sibling manifests in helleristninger/sources/*/manifest.jsonl.
Verifies 100% SHA-256 on disk and writes manifest.jsonl + global_americas_wave5_stats.json.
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
import zipfile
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
RAW_DIR = SCRIPT_DIR / "raw"
QUARANTINE_DIR = SCRIPT_DIR / "quarantine_raw"
MANIFEST_PATH = SCRIPT_DIR / "manifest.jsonl"
STATS_PATH = SCRIPT_DIR / "global_americas_wave5_stats.json"

# Optional local scratch cache for IA zips (falls back to direct IA download if absent)
CACHE_DIRS = [
    Path(r"C:\Users\Shadow\.gemini\antigravity\brain\c671aaa1-0a43-4318-9714-9d9d4b833c47\scratch"),
    SCRIPT_DIR / "_cache",
]

USER_AGENT = (
    "HelleristningerCorpusHarvester/2.2 "
    "(https://jigsaw.iverfinne.no; academic-cultural-heritage-research) "
    "python-requests"
)

ALLOWED_AMERICAS_COUNTRIES: Set[str] = {
    # North America
    "US", "CA",
    # Mesoamerica / Central America
    "MX", "GT", "BZ", "HN", "SV", "NI", "CR", "PA",
    # Caribbean
    "CU", "JM", "HT", "DO", "PR", "VI", "BS", "AW", "CW", "BQ",
    "GP", "MQ", "VC", "GD", "TT", "BB", "LC", "DM", "AG", "KN", "VG", "KY",
    # South America
    "CO", "VE", "GY", "SR", "GF", "EC", "PE", "BO", "BR", "CL", "AR", "PY", "UY",
}

NON_AMERICAS_RE = re.compile(
    r"\b(australia|australian|new\s*south\s*wales|kakadu|kimberley|pilbara|murujuga|arnhem|"
    r"new\s*zealand|maori|easter\s*island|rapa\s*nui|hawaii|pu.?u\s*loa|oahu|maui|kauai|polynesia|"
    r"melanesia|micronesia|kei\s*islands|fiji|samoa|tahiti|marquesas|guam|new\s*caledonia|"
    r"egypt|egyptian|nubia|sudan|libya|algeria|tassili|sahara|morocco|tunisia|namibia|twyfelfontein|"
    r"south\s*africa|bushman|bushmen|drakensberg|zimbabwe|tanzania|kondoa|kenya|ethiopia|niger|chad|"
    r"canary\s*islands|la\s*palma|el\s*hierro|tenerife|lanzarote|gran\s*canaria|"
    r"norway|norge|sweden|sverige|bohusl[äa]n|tanum|vitlycke|nämforsen|kivik|denmark|bornholm|finland|"
    r"karelia|onega|zalavruga|kanozero|siberia|altai|yenisei|khakassia|tuva|buryatia|amoor|amur|"
    r"mongolia|kazakhstan|tamgaly|kyrgyzstan|uzbekistan|xinjiang|turpan|inner\s*mongolia|yinshan|"
    r"china|chinese|japan|japanese|hokkaido|temiya|korea|bangudae|india|bhimbetka|kumaon|ladakh|"
    r"pakistan|iran|arabia|saudi|jubbah|shuwaymis|oman|yemen|jordan|wadi\s*rum|negev|sinai|israel|palestine|"
    r"gobustan|azerbaijan|armenia|georgia|turkey|anatolia|cyprus|greece|crete|cretan|malia|"
    r"italy|valcamonica|camonica|mont\s*b[ée]go|france|lascaux|chauvet|font-de-gaume|rouffignac|"
    r"spain|altamira|cantabria|asturias|galicia|coru[ñn]a|portugal|c[ôo]a\s*valley|"
    r"scotland|kilmartin|loch\s*thom|ireland|newgrange|knowth|dowth|england|northumberland|ilkley|wales|"
    r"germany|switzerland|austria|bulgaria|madara|romania|poland|lithuania|estonia|latvia|"
    r"extra-limital|foreign\s*petroglyphs|egyptian\s*hieroglyph|chinese\s*character|assyria|babylon|mesopotamia|phoenicia|etruscan|runic|ogham)\b",
    re.IGNORECASE,
)

JUNK_ITEM_RE = re.compile(
    r"\b(coat\s*of\s*arms|heraldry|escudo\s*de|flag\s*of|flag_of|location\s*map|overview\s*map|"
    r"distribution\s*map|commons-logo|wikidata|ambox|edit-clear|information\s*board|info\s*board|"
    r"visitor\s*center|trailhead|parking|boardwalk|selfie|tourist|exhibition|brochure|poster|"
    r"plaque|signpost|souvenir|t-shirt|stamp\s*of|postage\s*stamp|coin\b|banknote|currency|"
    r"runestone|church|cathedral|baptismal|gravestone|portrait\s*of|photograph\s*of\s*chief|"
    r"botanical|herbarium|colophon|title\s*page|frontispiece\s*portrait)\b",
    re.IGNORECASE,
)

DRAWING_SIGNAL_RE = re.compile(
    r"(drawing|tracing|sketch|illustration|plate|figure|fig\.|line\s*art|contour|vector|svg|"
    r"woodcut|engraving|etching|lithograph|facsimile|copy\s*of|diagram|transcription|"
    r"calco|dibujo|ilustraci[óo]n|l[áa]mina|grabado|desenho|dessin|relev[ée]|zeichnung|tafel|"
    r"mallery|steward|koch-gr[üu]nberg|fewkes|huckerby|newcombe|branner|hartt|delabarre|"
    r"oyarz[úu]n|bovallius|quiroga|boman|im\s*thurn|pinart|kidder|schoolcraft|squier)",
    re.IGNORECASE,
)

RUBBING_SIGNAL_RE = re.compile(
    r"\b(rubbing|frottage|crayon\s*rubbing|chalk\s*rubbing|impression|calco\s*directo)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Americas Geographic Inference & Verified Coordinate Gazetteer (Never Centroids)
# ---------------------------------------------------------------------------

# (regex, site, region, country, period)
AMERICAS_SITE_RULES: List[Tuple[str, str, str, str, str]] = [
    # --- SOUTH AMERICA ---
    (r"\btoro\s*muerto\b", "Toro Muerto", "Arequipa", "PE", "pre_columbian_andean"),
    (r"\bmiculla\b", "Miculla", "Tacna", "PE", "pre_columbian_andean"),
    (r"\bchecta\b", "Checta", "Lima", "PE", "pre_columbian_andean"),
    (r"\b(pusharo|huancor|alto\s*de\s*la\s*guitarra|yonan|yon[áa]n|lachay|sumbay|toquepala|chavin|nazca|nasca|paracas|cusco|cuzco|arequipa|peru|peruvian|per[úu])\b", "Peru", "Peru", "PE", "pre_columbian_andean"),
    (r"\b(llaima|araucan[íi]a)\b", "Llaima", "Araucanía", "CL", "pre_columbian_andean"),
    (r"\b(atacama|tarapac[áa]|arica|tamentica|pintados|chug-chug|cerro\s*unitas|valle\s*del\s*encanto|el\s*encanto|coquimbo|limar[íi]|illapel|san\s*pedro\s*de\s*atacama|antofagasta|chile|chilean)\b", "Atacama / Chile", "Northern Chile", "CL", "pre_columbian_andean"),
    (r"\b(pedra\s*do\s*ing[áa]|itacoatiara\s*do\s*ing[áa]|ing[áa]\b)\b", "Pedra do Ingá", "Paraíba", "BR", "pre_columbian_south_america"),
    (r"\b(serra\s*da\s*capivara|s[ãa]o\s*raimundo\s*nonato|pedra\s*furada|piau[íi])\b", "Serra da Capivara", "Piauí", "BR", "paleoindian_holocene_brazil"),
    (r"\b(monte\s*alegre|serra\s*da\s*lua|tapaj[óo]s|erere|erer[êe]|rio\s*negro|uaup[ée]s|vaup[ée]s|caiary|aiar[iy]|i[çc]ana|tiquie|amazonas|par[áa]\b|pernambuco|para[íi]ba|cear[áa]|bahia|minas\s*gerais|lagoa\s*santa|perua[çc]u|serid[óo]|brazil|brasil|brazilian)\b", "Brazil", "Brazil", "BR", "pre_columbian_south_america"),
    (r"\b(cueva\s*de\s*las\s*manos|r[íi]o\s*pinturas|santa\s*cruz\s*patagonia|patagonia|neuqu[ée]n|chubut|r[íi]o\s*negro\s*argentin)\b", "Patagonia", "Patagonia", "AR", "patagonian_holocene"),
    (r"\b(calchaqu[íi]|cafayate|salta|catamarca|condorhuasi|loma\s*colorada|cerro\s*negro|quilmes|molinos|taf[íi]|tastil|incahuasi|jujuy|humahuaca|la\s*rioja|talampaya|cerro\s*colorado|c[óo]rdoba|mendoza|san\s*juan|argentin)\b", "Northwest Argentina", "Andean Argentina", "AR", "pre_columbian_andean"),
    (r"\b(samaipata|calacala|cala\s*cala|tiwanaku|tiahuanaco|bolivia|bolivian|oruro|potos[íi]|cochabamba|la\s*paz)\b", "Bolivia", "Andean Bolivia", "BO", "pre_columbian_andean"),
    (r"\b(chiribiquete|lindosa|cerro\s*azul|guaviare|san\s*agust[íi]n|el\s*abra|suesca|facatativ[áa]|chibcha|muisca|boyac[áa]|cundinamarca|huila|cauca|colombia|colombian)\b", "Colombia", "Colombia", "CO", "pre_columbian_south_america"),
    (r"\b(caicara|orinoco|atalaya|cueva\s*del\s*elefante|vigirima|guri|guayana|carabobo|aragua|bol[íi]var|venezuela|venezuelan)\b", "Orinoco / Venezuela", "Venezuela", "VE", "pre_columbian_south_america"),
    (r"\b(timehri|essequibo|corentyne|berbice|mazaruni|waraputa|guiana|guyana|british\s*guiana)\b", "Guiana / Essequibo", "Guiana Shield", "GY", "pre_columbian_south_america"),
    (r"\b(suriname|surinam|dutch\s*guiana)\b", "Suriname", "Guiana Shield", "SR", "pre_columbian_south_america"),
    (r"\b(french\s*guiana|guyane|kourou|roches\s*grav[ée]es\s*de\s*la\s*carapa)\b", "French Guiana", "Guiana Shield", "GF", "pre_columbian_south_america"),
    (r"\b(ecuador|ecuadorian|napo|morona|loja|manab[íi]|cotundo|archidona)\b", "Ecuador", "Ecuador", "EC", "pre_columbian_andean"),
    (r"\b(uruguay|chamang[áa]|flores|artigas|salto\s*uruguay)\b", "Uruguay", "Uruguay", "UY", "pre_columbian_south_america"),
    (r"\b(paraguay|amambay|cerro\s*guaz[úu]|ita\s*letra)\b", "Paraguay", "Paraguay", "PY", "pre_columbian_south_america"),

    # --- CARIBBEAN ---
    (r"\b(caguana|utuado|tibes|piedra\s*escrita|jayuya|cueva\s*del\s*indio|arecibo|mora|puerto\s*rico|porto\s*rico|borinquen)\b", "Puerto Rico (Taíno)", "Puerto Rico", "PR", "taino_ceramic_caribbean"),
    (r"\b(reef\s*bay|st\.?\s*john|saint\s*john|st\.?\s*croix|salt\s*river|virgin\s*islands|congo\s*cay)\b", "Reef Bay / Virgin Islands", "US Virgin Islands", "VI", "taino_ceramic_caribbean"),
    (r"\b(saint\s*vincent|st\.?\s*vincent|layou|barrouallie|yambou|buccament|colonarie|petit\s*bordel)\b", "Saint Vincent", "Lesser Antilles", "VC", "pre_columbian_caribbean"),
    (r"\b(grenada|mount\s*rich|mt\.?\s*rich|victoria\s*grenada|duquesne)\b", "Grenada", "Lesser Antilles", "GD", "pre_columbian_caribbean"),
    (r"\b(aruba|ayo\b|fontein|arikok|quaddirikiri|guadirikiri|canashito)\b", "Aruba", "ABC Islands", "AW", "pre_columbian_caribbean"),
    (r"\b(guadeloupe|trois-rivi[èe]res|parc\s*arch[ée]ologique\s*des\s*roches\s*grav[ée]es|plessis)\b", "Trois-Rivières / Guadeloupe", "Guadeloupe", "GP", "pre_columbian_caribbean"),
    (r"\b(dominican\s*republic|rep[úu]blica\s*dominicana|pomier|borb[óo]n|los\s*haitises|cueva\s*de\s*las\s*maravillas|chacuey|manabao|santo\s*domingo|hispaniola)\b", "Dominican Republic (Taíno)", "Hispaniola", "DO", "taino_ceramic_caribbean"),
    (r"\b(cuba|cuban|punta\s*del\s*este|isla\s*de\s*la\s*juventud|matanzas|vi[ñn]ales|guant[áa]namo)\b", "Cuba", "Greater Antilles", "CU", "taino_ceramic_caribbean"),
    (r"\b(jamaica|jamaican|mountain\s*river\s*cave|dryland\s*tour|clarendon\s*jamaica)\b", "Jamaica (Taíno)", "Greater Antilles", "JM", "taino_ceramic_caribbean"),
    (r"\b(bahama|bahamas|rum\s*cay|hartford\s*cave|long\s*island\s*bahama)\b", "Bahamas (Lucayan)", "Lucayan Archipelago", "BS", "taino_ceramic_caribbean"),
    (r"\b(haiti|haitian)\b", "Haiti (Taíno)", "Hispaniola", "HT", "taino_ceramic_caribbean"),
    (r"\b(trinidad|tobago|caille|carib\s*petroglyph|ta[íi]no)\b", "Caribbean (Taíno / Carib)", "Caribbean", "PR", "taino_ceramic_caribbean"),

    # --- MESOAMERICA / CENTRAL AMERICA ---
    (r"\b(ometepe|ceiba|zapatera|el\s*muerto|nicaragua|nicaraguan)\b", "Lake Nicaragua / Ometepe", "Nicaragua", "NI", "pre_columbian_central_america"),
    (r"\b(guayabo|costa\s*rica|guanacaste|diqu[íi]s|turrialba|talamanca)\b", "Costa Rica", "Costa Rica", "CR", "pre_columbian_central_america"),
    (r"\b(piedra\s*pintada\s*panam|el\s*valle\s*de\s*ant[óo]n|caldera\s*chiriqu[íi]|chiriqu[íi]|panama|panam[áa])\b", "Panama", "Panama", "PA", "pre_columbian_central_america"),
    (r"\b(guatemala|casa\s*de\s*las\s*golondrinas|bilbao\s*cotzumalguapa|el\s*ba[úu]l|pet[ée]n)\b", "Guatemala", "Mesoamerica", "GT", "mesoamerican_precolumbian"),
    (r"\b(el\s*salvador|igualtepeque|titihuapa|corinto\s*salvador)\b", "El Salvador", "Central America", "SV", "mesoamerican_precolumbian"),
    (r"\b(honduras|walpaulbansirpe|cop[áa]n)\b", "Honduras", "Central America", "HN", "mesoamerican_precolumbian"),
    (r"\b(baja\s*california|sierra\s*de\s*san\s*francisco|boca\s*de\s*potrerillos|chiquihuitillos|nuevo\s*le[óo]n|coahuila|sonora|la\s*proveedora|trincheras|sinaloa|las\s*labradas|nayarit|altavista|jalisco|michoac[áa]n|oaxaca|monte\s*alb[áa]n|chiapas|yucat[áa]n|maya\b|aztec|mexica|teotihuacan|olmec|zapotec|mixtec|mexico|m[ée]xico|mexican)\b", "Mexico", "Mexico", "MX", "mesoamerican_precolumbian"),

    # --- CANADA ---
    (r"\b(peterborough|kinoomaagewaabkong|petroglyphs\s*provincial\s*park|agawa|lake\s*superior\s*ontario|mazinaw|lake\s*of\s*the\s*woods|ontario)\b", "Ontario / Peterborough", "Ontario", "CA", "woodland_algonquian"),
    (r"\b(writing-on-stone|[áa][íi]sinai.?pi|milk\s*river|alberta)\b", "Writing-on-Stone (Áísínai'pi)", "Alberta", "CA", "plains_rock_art"),
    (r"\b(kejimkujik|kejemkoojic|mcgowan\s*lake|bedford\s*barrens|fairy\s*bay|nova\s*scotia|micmac|mi.?kmaq)\b", "Kejimkujik / Nova Scotia", "Nova Scotia", "CA", "woodland_algonquian"),
    (r"\b(sproat\s*lake|nanaimo|gabriel|gabriola|vancouver\s*island|bellacoola|bella\s*coola|kitimat|haida|tsimshian|kwakiutl|salish|nuxalk|similkameen|okanagan|fraser\s*river|british\s*columbia)\b", "British Columbia", "British Columbia", "CA", "pacific_northwest_coast"),
    (r"\b(canada|canadian|manitoba|saskatchewan|quebec|newfoundland|yukon|northwest\s*territories|nunavut|inuit|eskimo|cree\b)\b", "Canada", "Canada", "CA", "pre_contact_north_america"),

    # --- UNITED STATES ---
    (r"\b(barrier\s*canyon|great\s*gallery|horseshoe\s*canyon|sego\s*canyon|buckhorn\s*wash)\b", "Barrier Canyon", "Utah", "US", "barrier_canyon_archaic"),
    (r"\b(newspaper\s*rock|bears\s*ears|indian\s*creek\s*utah|nine\s*mile\s*canyon|fremont\s*rock|fremont\s*indian|mckee\s*springs|dinosaur\s*national|vernal\s*utah|san\s*rafael\s*swell|capitol\s*reef|moab|parowan\s*gap|utah\s*lake|utah)\b", "Utah", "US Southwest / Colorado Plateau", "US", "fremont_puebloan"),
    (r"\b(petroglyph\s*national\s*monument|boca\s*negra|rinconada\s*canyon|piedras\s*marcadas|three\s*rivers\s*petroglyph|galisteo|chaco|el\s*morro|zuni|zu[ñn]i|mimbres|jornada\s*mogollon|new\s*mexico)\b", "New Mexico", "US Southwest", "US", "ancestral_puebloan_mogollon"),
    (r"\b(painted\s*rock\s*arizona|deer\s*valley|saguaro|signal\s*hill|hohokam|moki|hopi|canyon\s*de\s*chelly|kayenta|petrified\s*forest|v-bar-v|palatki|honanki|sedona|sinagua|navajo|arizona)\b", "Arizona", "US Southwest", "US", "ancestral_puebloan_hohokam"),
    (r"\b(coso\s*rock|coso\s*range|little\s*petroglyph|china\s*lake|inyo|owens\s*valley|bishop\s*california)\b", "Coso Range / Eastern California", "California / Great Basin", "US", "great_basin_coso"),
    (r"\b(chumash|painted\s*cave|santa\s*barbara|carrizo\s*plain|painted\s*rock\s*carrizo|tulare|tule\s*river|yokuts)\b", "Chumash / South-Central California", "California", "US", "california_chumash"),
    (r"\b(mojave|lava\s*beds|captain\s*jack|modoc|blythe\s*intaglio|california)\b", "California", "California", "US", "great_basin_california"),
    (r"\b(valley\s*of\s*fire|grimes\s*point|walker\s*lake|lagomarsino|virgin\s*branch|grapevine\s*canyon|nevada|paiute|shoshone)\b", "Nevada", "Great Basin", "US", "great_basin_archaic"),
    (r"\b(dinwoody|legend\s*rock|castle\s*gardens|medicine\s*lodge|white\s*mountain\s*wyoming|wyoming)\b", "Wyoming / Dinwoody", "Northern Plains / Rockies", "US", "dinwoody_plains"),
    (r"\b(alibates|hueco\s*tanks|pecos\s*river|lower\s*pecos|seminole\s*canyon|white\s*shaman|paint\s*rock\s*texas|texas)\b", "Texas", "Southern Plains / Lower Pecos", "US", "pecos_southern_plains"),
    (r"\b(dighton\s*rock|assonet|berkley|narragansett|tiverton|portsmouth\s*rhode|massachusetts|rhode\s*island|new\s*england|machias\s*bay|kennebec|maine|bellows\s*falls|vermont)\b", "Dighton Rock / New England", "US Northeast", "US", "woodland_algonquian"),
    (r"\b(columbia\s*river|tsagaglalal|horsethief|dalles|petroglyph\s*canyon|washington\s*state|oregon|klamat|klamath|idaho|celebration\s*park|snake\s*river)\b", "Columbia Plateau / Pacific NW", "US Northwest", "US", "columbia_plateau"),
    (r"\b(safe\s*harbor|indian\s*god\s*rock|bald\s*friar|susquehanna|pennsylvania|maryland|ohio|newark|barnesville|west\s*virginia|grave\s*creek|hamilton\s*farm|virginia|judaculla|north\s*carolina|track\s*rock|georgia|tennessee|kentucky|alabama|illinois|piasa|missouri|washington\s*state\s*park|jeffers|pipestone|minnesota|wisconsin|gottschall|iowa|kansas|nebraska|colorado|mesa\s*verde|pinon\s*canyon|montana|pictograph\s*cave|south\s*dakota|north\s*dakota|black\s*hills|oklahoma|arkansas|new\s*york|alaska|wrangell|kodiak|alutiiq|tlingit)\b", "United States", "United States", "US", "pre_contact_north_america"),
    (r"\b(dakota|lakota|sioux|oglala|brul[ée]|cheyenne|arapaho|crow\b|blackfoot|pawnee|kiowa|comanche|apache|ojibwa|ojibwe|chippewa|algonquian|algonkin|iroquois|seneca|mohawk|cherokee|choctaw|creek|lenape|delaware|winnebago|menomini|ottawa|potawatomi|mandan|hidatsa|arikara|omaha|osage|ponca|pueblo|anasazi|basketmaker|mimbres|mogollon|pima|papago|mohave|yuma|kansa|shoshoni|ute\b|bannock|nez\s*perc[ée]|yakima|chinook|makah|tlingit|inupiaq|yupik)\b", "North America (Indigenous)", "North America", "US", "pre_contact_north_america"),
]

# Verified site coordinates for landmark Americas sites ONLY when explicitly named (never country centroids!)
VERIFIED_AMERICAS_COORDS: Dict[str, Tuple[float, float, str]] = {
    "toro muerto": (-16.224444, -72.495556, "Toro Muerto Petroglyph Complex, Arequipa, Peru"),
    "miculla": (-17.878056, -70.097222, "Miculla Petroglyph Complex, Tacna, Peru"),
    "checta": (-11.693611, -76.819167, "Checta Petroglyph Site, Lima, Peru"),
    "pedra do ingá": (-7.325278, -35.585000, "Itacoatiara do Ingá, Paraíba, Brazil"),
    "pedra do inga": (-7.325278, -35.585000, "Itacoatiara do Ingá, Paraíba, Brazil"),
    "serra da capivara": (-8.833333, -42.550000, "Serra da Capivara National Park, Piauí, Brazil"),
    "cueva de las manos": (-47.155278, -70.654444, "Cueva de las Manos, Santa Cruz, Argentina"),
    "newspaper rock": (37.988333, -109.518611, "Newspaper Rock State Historic Monument, Utah, USA"),
    "petroglyph national monument": (35.139722, -106.711667, "Petroglyph National Monument, New Mexico, USA"),
    "three rivers petroglyph": (33.356389, -106.000556, "Three Rivers Petroglyph Site, New Mexico, USA"),
    "sego canyon": (39.020556, -109.712778, "Sego Canyon Rock Art Site, Utah, USA"),
    "nine mile canyon": (39.776667, -110.220278, "Nine Mile Canyon, Utah, USA"),
    "horseshoe canyon": (38.452500, -110.207222, "Horseshoe Canyon / Great Gallery, Utah, USA"),
    "great gallery": (38.452500, -110.207222, "Great Gallery, Horseshoe Canyon, Utah, USA"),
    "dighton rock": (41.812778, -71.111944, "Dighton Rock, Berkley, Massachusetts, USA"),
    "alibates": (35.581944, -101.671667, "Alibates Flint Quarries National Monument, Texas, USA"),
    "writing-on-stone": (49.080833, -111.640833, "Writing-on-Stone / Áísínai'pi, Alberta, Canada"),
    "petroglyphs provincial park": (44.616944, -78.046944, "Petroglyphs Provincial Park, Ontario, Canada"),
    "kejimkujik": (44.396389, -65.217500, "Kejimkujik National Park, Nova Scotia, Canada"),
    "sproat lake": (49.293056, -124.915833, "Sproat Lake Petroglyphs, British Columbia, Canada"),
    "caguana": (18.295278, -66.781944, "Caguana Ceremonial Indigenous Heritage Center, Puerto Rico"),
    "reef bay": (18.327778, -64.745833, "Reef Bay Petroglyphs, St. John, US Virgin Islands"),
    "piedra escrita": (18.219444, -66.588056, "La Piedra Escrita, Jayuya, Puerto Rico"),
    "mount rich": (12.198611, -61.643889, "Mount Rich Petroglyphs, Grenada"),
    "layou": (13.203611, -61.268333, "Layou Petroglyph, Saint Vincent"),
    "trois-rivières": (15.975278, -61.642500, "Parc Archéologique des Roches Gravées, Guadeloupe"),
    "trois-rivieres": (15.975278, -61.642500, "Parc Archéologique des Roches Gravées, Guadeloupe"),
    "valle del encanto": (-30.706944, -71.425278, "Valle del Encanto, Coquimbo, Chile"),
    "judaculla": (35.291389, -83.128611, "Judaculla Rock, Jackson County, North Carolina, USA"),
    "jeffers": (44.101111, -95.075556, "Jeffers Petroglyphs, Cottonwood County, Minnesota, USA"),
    "safe harbor": (39.922222, -76.385833, "Safe Harbor Petroglyphs, Lancaster County, Pennsylvania, USA"),
    "parowan gap": (37.908611, -112.987778, "Parowan Gap Petroglyphs, Utah, USA"),
    "grimes point": (39.403611, -118.645278, "Grimes Point Archeological Area, Nevada, USA"),
    "valley of fire": (36.456667, -114.532222, "Valley of Fire State Park, Nevada, USA"),
    "boca de potrerillos": (26.046667, -100.640000, "Boca de Potrerillos, Nuevo León, Mexico"),
    "las labradas": (23.621389, -106.774444, "Las Labradas Archaeological Zone, Sinaloa, Mexico"),
}

MOTIF_PATTERNS: List[Tuple[str, str]] = [
    ("bighorn_sheep", r"\b(bighorn|mountain\s*sheep|sheep|camelid|llama|guanaco|vicu[ñn]a|alpaca)\b"),
    ("deer_cervid", r"\b(deer|elk|moose|antelope|caribou|venado|ciervo)\b"),
    ("bison_buffalo", r"\b(bison|buffalo|cattle|cow)\b"),
    ("bear", r"\b(bear|oso|ursus|bear\s*track|bear\s*paw)\b"),
    ("feline_jaguar", r"\b(jaguar|puma|cougar|mountain\s*lion|feline|felino|ocelot)\b"),
    ("canid_coyote", r"\b(dog|wolf|coyote|fox|perro)\b"),
    ("bird", r"\b(bird|eagle|thunderbird|condor|owl|heron|crane|turkey|macaw|parrot|ave|p[áa]jaro|c[óo]ndor)\b"),
    ("snake_serpent", r"\b(snake|serpent|rattlesnake|plumed\s*serpent|horned\s*serpent|serpiente|culebra)\b"),
    ("lizard_amphibian", r"\b(lizard|frog|toad|turtle|tortoise|alligator|caiman|lagarto|rana|sapo|tortuga)\b"),
    ("fish_marine", r"\b(fish|whale|orca|killer\s*whale|salmon|dolphin|shark|pez|ballena)\b"),
    ("anthropomorph", r"\b(anthropomorph|human|figure|warrior|hunter|shaman|dancer|kokopelli|flute\s*player|mask|face|head|cara|rostro|persona|hombre)\b"),
    ("horse_rider", r"\b(horse|rider|mounted|equestrian|caballo|jinete)\b"),
    ("boat_canoe", r"\b(canoe|boat|ship|kayak|umiak|canoa|barco)\b"),
    ("handprint", r"\b(handprint|hand\s*print|hand\b|mano)\b"),
    ("footprint", r"\b(footprint|foot\s*print|sandal|moccasin|track|paw|huella|pie\b)\b"),
    ("sun_celestial", r"\b(sun|solar|star|moon|crescent|comet|sol\b|estrella|luna)\b"),
    ("geometric_spiral", r"\b(spiral|concentric|circle|labyrinth|maze|cross|grid|rake|meander|chevron|zigzag|espiral|c[íi]rculo|cruz|cup\s*mark|cupule)\b"),
    ("weapon_atlatl", r"\b(atlatl|bow|arrow|spear|shield|axe|tomahawk|lance|arco|flecha|escudo)\b"),
]

# Honest, bibliography-backed Americas chronology (NEVER fabricates dates, NEVER uses Nordic labels!)
AMERICAS_CHRONOLOGY_TABLE: Dict[str, Tuple[Optional[int], Optional[int], str, str, str]] = {
    "barrier_canyon_archaic": (
        -2000, 500, "typological_stylistic",
        "Late Archaic — Barrier Canyon Style (Schaafsma 1971; Pederson et al. 2014)",
        "Schaafsma 1971; Pederson et al. 2014",
    ),
    "fremont_puebloan": (
        200, 1350, "typological_stylistic",
        "Formative / Fremont & Ancestral Puebloan (Schaafsma 1980; Cole 2009)",
        "Schaafsma 1980; Cole 2009",
    ),
    "ancestral_puebloan_mogollon": (
        500, 1600, "typological_stylistic",
        "Ancestral Puebloan / Jornada Mogollon (Schaafsma 1980; Schaafsma 1992)",
        "Schaafsma 1980; Schaafsma 1992",
    ),
    "ancestral_puebloan_hohokam": (
        300, 1450, "typological_stylistic",
        "Hohokam / Ancestral Puebloan Tradition (Schaafsma 1980; Bostwick 2002)",
        "Schaafsma 1980; Bostwick 2002",
    ),
    "great_basin_coso": (
        -4000, 1500, "typological_stylistic",
        "Great Basin / Coso Rock Art Tradition (Grant 1968; Whitley 2000)",
        "Grant et al. 1968; Whitley 2000",
    ),
    "great_basin_archaic": (
        -5000, 1500, "typological_stylistic",
        "Great Basin Archaic–Late Prehistoric (Heizer & Baumhoff 1962; Whitley 2000)",
        "Heizer & Baumhoff 1962; Whitley 2000",
    ),
    "great_basin_california": (
        -3000, 1800, "typological_stylistic",
        "California & Great Basin Pre-Contact (Steward 1929; Whitley 2000)",
        "Steward 1929; Whitley 2000",
    ),
    "california_chumash": (
        500, 1800, "typological_stylistic",
        "Late Prehistoric–Ethnohistoric Chumash (Grant 1965; Whitley 2000)",
        "Grant 1965; Whitley 2000",
    ),
    "dinwoody_plains": (
        -2000, 1700, "typological_stylistic",
        "Dinwoody / Northwestern Plains Tradition (Francis & Loendorf 2002)",
        "Francis & Loendorf 2002",
    ),
    "plains_rock_art": (
        -1000, 1875, "typological_stylistic",
        "Northern Plains Rock Art — Writing-on-Stone (Keyser & Klassen 2001)",
        "Keyser & Klassen 2001",
    ),
    "pecos_southern_plains": (
        -3000, 1500, "typological_stylistic",
        "Lower Pecos / Southern Plains Archaic–Late Prehistoric (Boyd 2003)",
        "Boyd 2003; Turpin 2004",
    ),
    "woodland_algonquian": (
        -500, 1750, "typological_stylistic",
        "Woodland–Contact Algonquian Tradition (Vastokas & Vastokas 1973; Lenik 2002)",
        "Vastokas & Vastokas 1973; Lenik 2002",
    ),
    "pacific_northwest_coast": (
        -1500, 1800, "typological_stylistic",
        "Northwest Coast Pre-Contact Rock Art (Hill & Hill 1974; Keyser 1992)",
        "Hill & Hill 1974; Keyser 1992",
    ),
    "columbia_plateau": (
        -2000, 1800, "typological_stylistic",
        "Columbia Plateau Rock Art (Keyser 1992)",
        "Keyser 1992",
    ),
    "taino_ceramic_caribbean": (
        600, 1500, "typological_stylistic",
        "Ceramic Age / Ostionoid–Taíno Caribbean (Fewkes 1907; Hayward et al. 2009)",
        "Fewkes 1907; Hayward, Atkinson & Cinquino 2009",
    ),
    "pre_columbian_caribbean": (
        200, 1500, "typological_stylistic",
        "Pre-Columbian Lesser Antilles / Caribbean (Huckerby 1914/1921; Hayward et al. 2009)",
        "Huckerby 1914; Hayward, Atkinson & Cinquino 2009",
    ),
    "mesoamerican_precolumbian": (
        -1200, 1521, "typological_stylistic",
        "Pre-Columbian Mesoamerican & Northern Mexico Rock Art (Murray 2007)",
        "Murray 2007; Viramontes et al. 2008",
    ),
    "pre_columbian_central_america": (
        -500, 1520, "typological_stylistic",
        "Pre-Columbian Lower Central America (Bovallius 1886; Künne & Strecker 2003)",
        "Bovallius 1886; Künne & Strecker 2003",
    ),
    "pre_columbian_andean": (
        -1500, 1532, "typological_stylistic",
        "Pre-Columbian Andean Rock Art (Guffroy 1999; Jennings et al. 2019)",
        "Guffroy 1999; Jennings et al. 2019",
    ),
    "paleoindian_holocene_brazil": (
        -10000, -1000, "stratigraphic",
        "Pleistocene–Holocene Nordeste Tradition — Serra da Capivara (Guidon 1989; Pessis 2003)",
        "Guidon 1989; Pessis 2003",
    ),
    "patagonian_holocene": (
        -7300, 1300, "stratigraphic",
        "Holocene Patagonian Rock Art — Río Pinturas / Cueva de las Manos (Gradin et al. 1976; Podestá 2005)",
        "Gradin, Aschero & Aguerre 1976; Podestá et al. 2005",
    ),
    "pre_columbian_south_america": (
        -2000, 1550, "typological_stylistic",
        "Pre-Columbian South American / Amazonian-Guiana Petroglyph Tradition (Koch-Grünberg 1907; Pereira 2003)",
        "Koch-Grünberg 1907; Pereira 2003; Riris 2017",
    ),
}


def resolve_americas_chronology(period: str, site: str, desc: str) -> Dict[str, Any]:
    """Return structured chronology fields for Americas rock art without ever fabricating precision."""
    p = (period or "").strip().lower()
    if p in AMERICAS_CHRONOLOGY_TABLE:
        df, dt, meth, lbl, cite = AMERICAS_CHRONOLOGY_TABLE[p]
        mid = int(round((df + dt) / 2.0)) if (df is not None and dt is not None) else None
        prec = int(round(abs(dt - df) / 2.0)) if (df is not None and dt is not None) else None
        return {
            "date_from_year": df,
            "date_to_year": dt,
            "date_midpoint_year": mid,
            "dating_method": meth,
            "dating_precision_years": prec,
            "period_label": lbl,
            "radiocarbon_refs": [],
            "elevation_m_asl": None,
            "dating_citation": cite,
        }
    return {
        "date_from_year": None,
        "date_to_year": None,
        "date_midpoint_year": None,
        "dating_method": "unknown",
        "dating_precision_years": None,
        "period_label": "Unknown / Unverified Chronology",
        "radiocarbon_refs": [],
        "elevation_m_asl": None,
        "dating_citation": None,
    }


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
    mcount = 0
    for mp in sorted(SOURCES_DIR.glob("*/manifest.jsonl")):
        if mp.parent == SCRIPT_DIR:
            continue
        mcount += 1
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
    return ids, urls, shas, mcount


def is_valid_americas_coord(lat: Any, lon: Any) -> bool:
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    # Americas bounding box (excluding Hawaii / Polynesia & Old World)
    if not (-56.0 <= la <= 72.0 and -168.0 <= lo <= -34.0):
        return False
    # Exclude Hawaii box (lat 18..23, lon -161..-154)
    if 18.0 <= la <= 23.0 and -161.0 <= lo <= -154.0:
        return False
    return True


def match_americas_coords(text: str) -> Optional[Dict[str, Any]]:
    low = text.lower()
    for key in sorted(VERIFIED_AMERICAS_COORDS.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}\b", low):
            lat, lon, prov = VERIFIED_AMERICAS_COORDS[key]
            return {
                "crs": "EPSG:4326",
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "precision": "verified_site_gazetteer",
                "provenance": prov,
            }
    return None


def infer_americas_geo(text: str, default_country: str = "") -> Tuple[str, str, str, str]:
    low = text.lower()
    for pat, site, region, country, period in AMERICAS_SITE_RULES:
        if re.search(pat, low, flags=re.IGNORECASE):
            return site, region, country, period
    if default_country in ALLOWED_AMERICAS_COUNTRIES:
        return default_country, default_country, default_country, "unknown"
    return "", "", "", "unknown"


def infer_motif_hints(text: str) -> List[str]:
    low = text.lower()
    return [m for m, p in MOTIF_PATTERNS if re.search(p, low)]


def normalize_license(raw: str) -> Tuple[str, str, bool]:
    s = (raw or "").strip()
    low = s.lower()
    if not low or any(
        x in low
        for x in (
            "nc", "nd", "noncommercial", "non-commercial", "noderiv",
            "restricted", "in copyright", "unknown", "non-free", "all rights reserved",
        )
    ):
        return s or "Unknown", "", False
    if "zero" in low or "cc0" in low or low.endswith("#cc0"):
        return "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", True
    if (
        "public domain" in low
        or "public-domain" in low
        or "pdm" in low
        or low in ("pd", "mark/1.0")
        or low.startswith("pd-")
        or low.endswith("#pdm")
    ):
        return "Public Domain", "https://creativecommons.org/publicdomain/mark/1.0/", True
    if "by-sa" in low or "attribution-sharealike" in low or low.endswith("#by-sa"):
        ver = (re.search(r"(\d\.\d)", low) or [None, "4.0"])[1]
        return f"CC BY-SA {ver}", f"https://creativecommons.org/licenses/by-sa/{ver}/", True
    if (
        "cc-by" in low
        or "cc by" in low
        or "/by/" in low
        or low.endswith("#by")
        or ("attribution" in low and "creative commons" in low)
    ):
        ver = (re.search(r"(\d\.\d)", low) or [None, "4.0"])[1]
        return f"CC BY {ver}", f"https://creativecommons.org/licenses/by/{ver}/", True
    if "gfdl" in low or "gnu free documentation" in low:
        return "GFDL", "https://www.gnu.org/licenses/fdl-1.3.en.html", True
    if "fal" in low or "free art license" in low:
        return "FAL", "https://artlibre.org/licence/lal/en/", True
    return s, "", False


def compute_dhash(img: Image.Image) -> int:
    """64-bit perceptual difference hash for cross-edition woodcut deduplication."""
    g = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(b)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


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


def is_text_only_sheet(raw_bytes: bytes, strict_monograph: bool = False) -> Tuple[bool, str]:
    """Reject printed prose book pages or dense typed sheets lacking large figure geometry."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False, "ok"
    h, w = img.shape
    if w < 260 or h < 260:
        return False, "ok"
    crop = img[int(h * 0.08):int(h * 0.92), int(w * 0.08):int(w * 0.92)]
    if strict_monograph:
        # Use local/paper-relative threshold so yellowed scans don't hallucinate ink on blank paper
        med = float(np.median(crop))
        thr = max(90.0, min(185.0, med - 42.0))
        bw = (crop < thr).astype(np.uint8) * 255
    else:
        _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    ink_frac = float(np.mean(bw > 0))
    if strict_monograph:
        if ink_frac < 0.008 or ink_frac > 0.55:
            return True, f"monograph_ink_range:{ink_frac:.4f}"
    else:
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

    # Normalize run heights relative to 1500px reference height so scans of varying DPI behave uniformly
    scale = 1500.0 / max(1.0, float(crop.shape[0]))
    norm_runs = [r * scale for r in runs]

    thin_text_bands = sum(1 for r in norm_runs if 6.0 <= r <= 36.0)
    tall_figure_bands = sum(1 for r in norm_runs if r >= 70.0)

    if strict_monograph:
        if thin_text_bands >= 6:
            return True, f"prose_page:thin={thin_text_bands},tall={tall_figure_bands}"
        if tall_figure_bands == 0:
            return True, f"no_tall_figure:thin={thin_text_bands}"
        # Check large connected figure components
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        if num_labels <= 1:
            return True, "no_components"
        areas = stats[1:, cv2.CC_STAT_AREA]
        # Ignore giant solid page border frames (> 35% of crop area)
        crop_area = float(crop.shape[0] * crop.shape[1])
        fig_areas = areas[(areas >= max(400, int(crop_area * 0.00025))) & (areas <= crop_area * 0.35)]
        if len(fig_areas) == 0:
            return True, "no_large_figure_component"
        return False, "ok"

    if thin_text_bands >= 9 and tall_figure_bands == 0:
        return True, f"prose_text_sheet:thin={thin_text_bands}"
    return False, "ok"


def inspect_raster_bytes(
    raw_bytes: bytes,
    declared_mt: str,
    *,
    has_drawing_signal: bool = False,
    is_rock_painting: bool = False,
    allow_small_cropped_fig: bool = False,
    strict_monograph: bool = False,
) -> Tuple[bool, int, int, str, str]:
    """Strictly validate raster bytes: keep clean tracings/rubbings/3D reliefs, quarantine painted_photo, reject outdoor photos & prose."""
    min_bytes = 1200 if allow_small_cropped_fig else 1800
    if len(raw_bytes) < min_bytes:
        return False, 0, 0, declared_mt, "too_small_bytes"
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            if allow_small_cropped_fig:
                if min(w, h) < 120 or max(w, h) < 180:
                    return False, w, h, declared_mt, f"too_small_{w}x{h}"
            else:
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
    light_frac = float(np.mean((arr[..., 0] > 160) & (arr[..., 1] > 160) & (arr[..., 2] > 160)))
    dark_frac = float(np.mean((arr[..., 0] < 140) & (arr[..., 1] < 140) & (arr[..., 2] < 140) & (diff < 40)))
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

    # RTI / 3D shaded relief check
    if declared_mt == "rti_3d":
        if red_frac >= 0.025 and mean_sat > 0.14 and not is_rock_painting:
            return True, w, h, "painted_photo", "painted_rti"
        if mean_sat > 0.16 or green_frac > 0.015 or sky_frac > 0.15:
            return False, w, h, "photo_other", f"color_textured_3d_photo:sat={mean_sat:.2f}"
        if white_frac > 0.99 or dark_frac > 0.97:
            return False, w, h, declared_mt, "nearly_blank"
        return True, w, h, "rti_3d", "ok"

    # Pre-cropped Gutenberg woodcut / lithograph figures (Mallery 1893/1886, Quiroga 1901)
    if allow_small_cropped_fig:
        if sky_frac > 0.25 or green_frac > 0.12:
            return False, w, h, "photo_other", "outdoor_color"
        if white_frac > 0.999 or dark_frac > 0.96:
            return False, w, h, declared_mt, "nearly_blank"
        # Allow clean B&W or warm-tinted chromolithograph plates from Mallery
        if mean_sat <= 0.18 and (light_frac >= 0.30 or white_frac >= 0.25) and dark_frac >= 0.002:
            return True, w, h, "bw_tracing", "mallery_bw_figure"
        # Chromolithograph rock-art plates (e.g. Mallery Santa Barbara/Tule River painted pictographs on light paper)
        if is_rock_painting and border_med_g >= 180.0 and border_mad <= 16.0 and green_frac < 0.08:
            return True, w, h, "bw_tracing", "mallery_chromolithograph_plate"
        # High-contrast inverted white-on-black woodcuts
        if mean_sat <= 0.12 and dark_frac >= 0.55 and light_frac >= 0.03:
            return True, w, h, "bw_tracing", "inverted_woodcut"
        return False, w, h, "photo_other", f"not_clean_figure:sat={mean_sat:.2f},light={light_frac:.2f}"

    # Full-page scanned PD monograph plate gate (strictly rejects prose, blank, dark covers, photos)
    if strict_monograph:
        if sky_frac > 0.20 or green_frac > 0.08:
            return False, w, h, "photo_other", "monograph_color_photo"
        if mean_sat > 0.26 or light_frac < 0.35 or dark_frac < 0.003:
            return False, w, h, "photo_other", f"monograph_not_plate:sat={mean_sat:.2f},light={light_frac:.2f}"
        is_prose, prose_note = is_text_only_sheet(raw_bytes, strict_monograph=True)
        if is_prose:
            return False, w, h, "photo_other", prose_note
        return True, w, h, "bw_tracing", "monograph_plate_ok"

    # General archive (Wikimedia Commons) raster validation — matches neighbours_wave4
    is_clean_white_graphic = (
        has_alpha_bg
        or (white_frac >= 0.65 and border_med_g >= 225.0 and border_mad <= 8.0 and border_med_s <= 0.10 and green_frac < 0.05)
    )

    if sky_frac > 0.35 or green_frac > 0.18:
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
            return True, w, h, "painted_photo", "red_paint_rock"
        return False, w, h, "photo_other", f"rock_photo:white={white_frac:.2f},mad={border_mad:.1f}"

    if declared_mt == "rubbing_frottage":
        if (red_frac >= 0.012 or muted_red_frac >= 0.020) and not is_rock_painting:
            return True, w, h, "painted_photo", "painted_rubbing"
        if mean_sat < 0.14 and green_frac < 0.02:
            return True, w, h, "rubbing_frottage", "ok"
        return False, w, h, "photo_other", f"color_not_rubbing:sat={mean_sat:.2f}"

    if has_drawing_signal and mean_sat < 0.08 and dark_frac >= 0.60 and light_frac >= 0.015 and green_frac < 0.01:
        return True, w, h, "rubbing_frottage", "inverted_dark_plate"

    if has_drawing_signal and mean_sat < 0.14 and light_frac >= 0.38 and dark_frac >= 0.01 and green_frac < 0.015 and muted_red_frac < 0.015:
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

    return False, w, h, "photo_other", f"not_tracing:sat={mean_sat:.2f},light={light_frac:.2f},white={white_frac:.2f}"


# ---------------------------------------------------------------------------
# Helper: Cache / Download IA ZIP Archive
# ---------------------------------------------------------------------------

def get_or_download_ia_file(session: requests.Session, ident: str, filename: str) -> Optional[Path]:
    cache_name = f"{ident}__{filename.replace('/', '_')}"
    for d in CACHE_DIRS:
        p = d / cache_name
        if p.exists() and p.stat().st_size > 1000:
            return p
    target_dir = CACHE_DIRS[0] if CACHE_DIRS[0].exists() else CACHE_DIRS[1]
    target_dir.mkdir(parents=True, exist_ok=True)
    out = target_dir / cache_name
    url = f"https://archive.org/download/{ident}/{filename}"
    for attempt in range(3):
        try:
            r = session.get(url, timeout=180, stream=True)
            if r.status_code == 200:
                tmp = out.with_suffix(out.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        fh.write(chunk)
                os.replace(tmp, out)
                return out
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            return None
        except requests.RequestException:
            time.sleep(2.0)
    return None


def finalize_local_record(
    *,
    raw_bytes: bytes,
    ext: str,
    meta: Dict[str, Any],
    refined_mt: str,
    w: int,
    h: int,
    existing_shas: Set[str],
    stats: Counter,
    manifest_records: List[Dict[str, Any]],
) -> bool:
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if sha256 in existing_shas:
        stats["dedup_sha256"] += 1
        return False

    quarantined = refined_mt == "painted_photo"
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", meta["source_id"])[:110]
    fname = f"{safe}{ext}"
    target_dir = QUARANTINE_DIR if quarantined else RAW_DIR
    (target_dir / fname).write_bytes(raw_bytes)

    chron = resolve_americas_chronology(meta["period"], meta["site"], meta["description"])
    rel_path = f"sources/global_americas_wave5/{'quarantine_raw' if quarantined else 'raw'}/{fname}"
    out = {k: v for k, v in meta.items() if not k.startswith("_")}
    out.update({
        "media_type": refined_mt,
        "raw_path": rel_path,
        "sha256": sha256,
        "width_px": int(w),
        "height_px": int(h),
        "rights_holder": meta["creator"],
        "audit_sha256_verified": True,
        "quarantined": quarantined,
        "quarantine_reason": "painted_photo: modern paint — NEVER trace" if quarantined else None,
        "traceable": refined_mt in ("svg_vector", "bw_tracing", "rubbing_frottage", "rti_3d"),
        **chron,
    })
    existing_shas.add(sha256)
    manifest_records.append(out)
    return True


# ---------------------------------------------------------------------------
# 1. Garrick Mallery (1893) & (1886) + Adán Quiroga (1901) Pre-Cropped Corpora
# ---------------------------------------------------------------------------

def harvest_gutenberg_monograph(
    session: requests.Session,
    *,
    ident: str,
    zip_name: str,
    htm_member: str,
    archive_tag: str,
    creator: str,
    work_label: str,
    default_country: str,
    rock_only_filter: bool,
    existing_ids: Set[str],
    existing_urls: Set[str],
    existing_shas: Set[str],
    seen_dhashes: List[int],
    stats: Counter,
    manifest_records: List[Dict[str, Any]],
) -> int:
    print(f"  Harvesting {work_label} ({ident})...", flush=True)
    zp = get_or_download_ia_file(session, ident, zip_name)
    if zp is None or not zp.exists():
        print(f"    WARNING: could not fetch {ident}/{zip_name}", flush=True)
        return 0

    kept = 0
    with zipfile.ZipFile(zp) as zf:
        names_map = {n.lower(): n for n in zf.namelist()}
        htm_key = names_map.get(htm_member.lower())
        if not htm_key:
            htm_key = next((n for n in zf.namelist() if n.lower().endswith((".htm", ".html"))), None)
        if not htm_key:
            print(f"    WARNING: HTML index missing in {zip_name}", flush=True)
            return 0
        htm_dir = str(Path(htm_key).parent).replace("\\", "/")
        if htm_dir == ".":
            htm_dir = ""
        txt = zf.read(htm_key).decode("utf-8", errors="replace")

        heading_re = re.compile(r"<h([1-5])[^>]*>(.*?)</h\1>", re.I | re.S)
        headings = [(m.start(), int(m.group(1)), strip_html(m.group(2))) for m in heading_re.finditer(txt)]

        def get_sec_tuple(offset: int) -> List[str]:
            cur = {1: "", 2: "", 3: "", 4: "", 5: ""}
            for pos_h, lvl, title in headings:
                if pos_h > offset:
                    break
                cur[lvl] = title
                for k in range(lvl + 1, 6):
                    cur[k] = ""
            return [cur[k] for k in range(1, 6) if cur[k]]

        seen_img_rel: Set[str] = set()
        img_re = re.compile(r'<img\b[^>]*src=["\']([^"\']+)["\'][^>]*>', re.I)

        for idx, m in enumerate(img_re.finditer(txt), start=1):
            src = m.group(1).strip()
            if any(x in src.lower() for x in ("colophon", "cover", "title", "logo", "sig.png", "portrait")):
                stats[f"{archive_tag}_skip_frontmatter"] += 1
                continue

            before = txt[max(0, m.start() - 280):m.start()]
            after = txt[m.end():min(len(txt), m.end() + 550)]
            href_m = re.search(r'<a\b[^>]*href=["\'](images/[^"\']+)["\'][^>]*>\s*$', before, re.I)
            rel_img = href_m.group(1).strip() if href_m else src

            # Resolve inside zip (try hi-res first, fall back to src)
            full_member = f"{htm_dir}/{rel_img}" if htm_dir else rel_img
            actual_member = names_map.get(full_member.lower())
            if not actual_member:
                alt_member = f"{htm_dir}/{src}" if htm_dir else src
                actual_member = names_map.get(alt_member.lower())
            if not actual_member:
                stats[f"{archive_tag}_missing_zip_member"] += 1
                continue
            if actual_member in seen_img_rel:
                continue
            seen_img_rel.add(actual_member)

            secs = get_sec_tuple(m.start())
            sec_str = " > ".join(secs)
            sec_up = sec_str.upper()

            # STRICTLY exclude Chapter IV (Extra-Limital Petroglyphs) & Foreign Petroglyphs & Letter of Transmittal
            if any(
                b in sec_up
                for b in (
                    "CHAPTER IV", "EXTRA-LIMITAL", "FOREIGN PETROGLYPH",
                    "LETTER OF TRANSMITTAL", "REPORT OF THE DIRECTOR",
                    "CONTENTS", "LIST OF ILLUSTRATIONS",
                )
            ):
                stats[f"{archive_tag}_reject_extralimital_or_front"] += 1
                continue

            cap_m = re.search(r'class=["\'][^"\']*caption[^"\']*["\'][^>]*>(.*?)</(?:p|div|span)>', after, re.I | re.S)
            cap = strip_html(cap_m.group(1)) if cap_m else ""
            ctx_before = strip_html(txt[max(0, m.start() - 480):m.start()])
            ctx_after = strip_html(after[:380])
            fig_m = re.search(r"\b(?:Fig\.?|Plate|Pl\.?|L[áa]m\.?)\s*[0-9IVXLCDM]+[a-zA-Z]?\b", f"{cap} {ctx_after[:120]}", re.I)
            fig_label = fig_m.group(0) if fig_m else f"Fig. {idx}"

            # Combine section + caption + tight surrounding text for geo & non-Americas filtering
            tight_ctx = f"{sec_str} | {cap} | {ctx_before[-220:]} | {ctx_after[:240]}"

            # Strictly exclude Old World / Pacific / Australian / European / Asian / African comparative figures!
            if NON_AMERICAS_RE.search(f"{sec_str} {cap} {ctx_after[:180]} {ctx_before[-160:]}"):
                stats[f"{archive_tag}_reject_non_americas"] += 1
                continue
            if JUNK_ITEM_RE.search(f"{sec_str} {cap}"):
                stats[f"{archive_tag}_reject_junk"] += 1
                continue
            # Reject non-rock-art facial tattooing/body-painting/gesture-only chapters if rock_only_filter
            if rock_only_filter:
                if not re.search(
                    r"petroglif|pictograf|piedra\s*pintada|roca\s*grabada|pe[ñn]a|gruta|monolito|l[áa]mina\s*de\s*piedra",
                    tight_ctx,
                    re.I,
                ):
                    stats[f"{archive_tag}_reject_non_rock"] += 1
                    continue

            stem = Path(actual_member).stem
            sid = f"{archive_tag}_{stem}"
            dl_url = f"https://archive.org/download/{ident}/{actual_member}"
            src_url = f"https://archive.org/details/{ident}"
            if sid in existing_ids or dl_url in existing_urls:
                stats[f"{archive_tag}_dedup_existing"] += 1
                continue

            raw_bytes = zf.read(actual_member)
            is_paint = bool(re.search(r"\b(painted|pictograph|color|ochre|red|polychrome|santa\s*barbara|tule\s*river|chumash)\b", tight_ctx, re.I))
            ok, w, h, refined_mt, reason = inspect_raster_bytes(
                raw_bytes,
                "bw_tracing",
                has_drawing_signal=True,
                is_rock_painting=is_paint,
                allow_small_cropped_fig=True,
            )
            if not ok:
                stats[f"{archive_tag}_reject_{reason.split(':')[0]}"] += 1
                continue

            # Perceptual dHash dedup (crucial to avoid duplicating 1886 woodcuts re-published in 1893!)
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    dh = compute_dhash(im)
            except Exception:
                stats[f"{archive_tag}_reject_pil_err"] += 1
                continue
            if any(hamming_distance(dh, prev) <= 3 for prev in seen_dhashes):
                stats[f"{archive_tag}_dedup_perceptual"] += 1
                continue

            site, region, country, period = infer_americas_geo(tight_ctx, default_country)
            if country not in ALLOWED_AMERICAS_COUNTRIES:
                stats[f"{archive_tag}_reject_country"] += 1
                continue

            coords = match_americas_coords(tight_ctx)
            clean_cap = cap if cap else f"{fig_label} ({secs[-1] if secs else work_label})"
            title = f"{work_label} — {clean_cap}"[:220]
            desc = f"{work_label}. Section: {sec_str[:160]}. Context: {ctx_after[:260]}".strip()
            ext = Path(actual_member).suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg", ".gif", ".tif"):
                ext = ".png"

            meta = {
                "source_id": sid,
                "source_archive": archive_tag,
                "title": title,
                "description": desc[:550],
                "site": site,
                "region": region,
                "country": country,
                "period": period,
                "media_type": "bw_tracing",
                "motif_hints": infer_motif_hints(tight_ctx),
                "coordinates": coords,
                "source_url": src_url,
                "download_url": dl_url,
                "creator": creator,
                "license": "Public Domain",
                "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
                "commercial_ok": True,
            }
            if finalize_local_record(
                raw_bytes=raw_bytes,
                ext=ext,
                meta=meta,
                refined_mt=refined_mt,
                w=w,
                h=h,
                existing_shas=existing_shas,
                stats=stats,
                manifest_records=manifest_records,
            ):
                seen_dhashes.append(dh)
                existing_ids.add(sid)
                existing_urls.add(dl_url)
                kept += 1

    print(f"    -> Kept {kept} clean traceable figures from {work_label}", flush=True)
    return kept


# ---------------------------------------------------------------------------
# 2. Dedicated Public Domain Rock-Art Plate Monographs (JP2 / TIF ZIPs)
# ---------------------------------------------------------------------------

PD_ROCKART_MONOGRAPHS: List[Dict[str, Any]] = [
    {
        "ident": "sdamerikanische00kochgoog",
        "zip_name": "sdamerikanische00kochgoog_tif.zip",
        "archive_tag": "ia_koch_grunberg_1907",
        "creator": "Theodor Koch-Grünberg (1907)",
        "work_label": "Koch-Grünberg (1907) Südamerikanische Felszeichnungen",
        "default_country": "BR",
        "default_site": "Rio Negro / Uaupés / Orinoco",
        "default_region": "Amazonas / Guiana Shield",
        "default_period": "pre_columbian_south_america",
        "max_ocr_words": 55,
        "skip_first_leaves": 10,
        "skip_last_leaves": 4,
    },
    {
        "ident": "lospetroglifosde00oyar",
        "zip_name": "lospetroglifosde00oyar_jp2.zip",
        "archive_tag": "ia_oyarzun_1910",
        "creator": "Aureliano Oyarzún Navarro (1910)",
        "work_label": "Oyarzún (1910) Los petroglifos del Llaima",
        "default_country": "CL",
        "default_site": "Llaima",
        "default_region": "Araucanía",
        "default_period": "pre_columbian_andean",
        "max_ocr_words": 60,
        "skip_first_leaves": 6,
        "skip_last_leaves": 3,
    },
    {
        "ident": "petroglyphsofsai00huckiala",
        "zip_name": "petroglyphsofsai00huckiala_jp2.zip",
        "archive_tag": "ia_huckerby_1914",
        "creator": "Thomas Huckerby (1914)",
        "work_label": "Huckerby (1914) Petroglyphs of Saint Vincent",
        "default_country": "VC",
        "default_site": "Saint Vincent",
        "default_region": "Lesser Antilles",
        "default_period": "pre_columbian_caribbean",
        "max_ocr_words": 55,
        "skip_first_leaves": 4,
        "skip_last_leaves": 2,
    },
    {
        "ident": "petroglyphsofgre13huck",
        "zip_name": "petroglyphsofgre13huck_jp2.zip",
        "archive_tag": "ia_huckerby_1921",
        "creator": "Thomas Huckerby (1921)",
        "work_label": "Huckerby (1921) Petroglyphs of Grenada and St. Vincent",
        "default_country": "GD",
        "default_site": "Mount Rich / Grenada",
        "default_region": "Lesser Antilles",
        "default_period": "pre_columbian_caribbean",
        "max_ocr_words": 55,
        "skip_first_leaves": 4,
        "skip_last_leaves": 2,
    },
    {
        "ident": "petroglyphsinbri00newc",
        "zip_name": "petroglyphsinbri00newc_jp2.zip",
        "archive_tag": "ia_newcombe_1907",
        "creator": "Charles Frederic Newcombe (1907)",
        "work_label": "Newcombe (1907) Petroglyphs in British Columbia",
        "default_country": "CA",
        "default_site": "British Columbia",
        "default_region": "British Columbia",
        "default_period": "pacific_northwest_coast",
        "max_ocr_words": 55,
        "skip_first_leaves": 4,
        "skip_last_leaves": 2,
    },
    {
        "ident": "rockinscriptions00bran",
        "zip_name": "rockinscriptions00bran_jp2.zip",
        "archive_tag": "ia_branner_1884",
        "creator": "John Casper Branner (1884)",
        "work_label": "Branner (1884) Rock Inscriptions in Brazil",
        "default_country": "BR",
        "default_site": "Pedra do Ingá / Paraíba / Pernambuco",
        "default_region": "Northeast Brazil",
        "default_period": "pre_columbian_south_america",
        "max_ocr_words": 60,
        "skip_first_leaves": 3,
        "skip_last_leaves": 2,
    },
    {
        "ident": "cihm_33744",
        "zip_name": "cihm_33744_jp2.zip",
        "archive_tag": "ia_hartt_1871",
        "creator": "Charles Frederick Hartt (1871)",
        "work_label": "Hartt (1871) Brazilian Rock Inscriptions",
        "default_country": "BR",
        "default_site": "Amazon / Monte Alegre / Ererê",
        "default_region": "Pará / Amazon",
        "default_period": "pre_columbian_south_america",
        "max_ocr_words": 60,
        "skip_first_leaves": 4,
        "skip_last_leaves": 2,
    },
    {
        "ident": "BNADIGKOSTBARE0036",
        "zip_name": "BNA-DIG-KOSTBARE-0036_jp2.zip",
        "archive_tag": "ia_pinart_1890",
        "creator": "Alphonse Louis Pinart (1890)",
        "work_label": "Pinart (1890) Aperçu sur l'île d'Aruba — Pétroglyphes",
        "default_country": "AW",
        "default_site": "Aruba",
        "default_region": "ABC Islands",
        "default_period": "pre_columbian_caribbean",
        "max_ocr_words": 60,
        "skip_first_leaves": 4,
        "skip_last_leaves": 2,
    },
    {
        "ident": "jstor-497424",
        "zip_name": "497424_jp2.zip",
        "archive_tag": "ia_bendrat_1912",
        "creator": "T. A. Bendrat (1912)",
        "work_label": "Bendrat (1912) Petroglyphs near Caicara on the Orinoco",
        "default_country": "VE",
        "default_site": "Caicara / Orinoco",
        "default_region": "Bolívar / Orinoco",
        "default_period": "pre_columbian_south_america",
        "max_ocr_words": 85,
        "skip_first_leaves": 1,
        "skip_last_leaves": 0,
    },
    {
        "ident": "jstor-2452316",
        "zip_name": "2452316_jp2.zip",
        "archive_tag": "ia_fewkes_1890",
        "creator": "Jesse Walter Fewkes (1890)",
        "work_label": "Fewkes (1890) A Pictograph from Nova Scotia",
        "default_country": "CA",
        "default_site": "Kejimkujik / Nova Scotia",
        "default_region": "Nova Scotia",
        "default_period": "woodland_algonquian",
        "max_ocr_words": 85,
        "skip_first_leaves": 1,
        "skip_last_leaves": 0,
    },
]


def load_djvu_leaf_texts(session: requests.Session, ident: str) -> Dict[int, Tuple[int, str]]:
    """Fetch _djvu.xml for an IA item and return leaf_idx -> (word_count, text)."""
    out: Dict[int, Tuple[int, str]] = {}
    try:
        mr = session.get(f"https://archive.org/metadata/{ident}", timeout=20)
        if not mr.ok:
            return out
        files = mr.json().get("files", [])
        djvu = next((f["name"] for f in files if f["name"].endswith("_djvu.xml")), None)
        if not djvu:
            return out
        r = session.get(f"https://archive.org/download/{ident}/{djvu}", timeout=45)
        if not r.ok:
            return out
        objs = re.findall(r"<OBJECT\b[^>]*>(.*?)</OBJECT>", r.text, re.I | re.S)
        for idx, obj in enumerate(objs):
            words = [html.unescape(w) for w in re.findall(r"<WORD[^>]*>(.*?)</WORD>", obj)]
            # Count alphabetic words >= 3 chars to distinguish prose paragraphs from OCR noise on drawings
            real_words = [w for w in words if len(re.sub(r"[^A-Za-zÀ-ÿ]", "", w)) >= 3]
            out[idx] = (len(real_words), " ".join(words)[:400])
    except Exception:
        pass
    return out


def harvest_pd_plate_monographs(
    session: requests.Session,
    existing_ids: Set[str],
    existing_urls: Set[str],
    existing_shas: Set[str],
    seen_dhashes: List[int],
    stats: Counter,
    manifest_records: List[Dict[str, Any]],
) -> int:
    print("[2/4] Harvesting dedicated Public Domain Americas rock-art plate monographs...", flush=True)
    total_kept = 0

    for cfg in PD_ROCKART_MONOGRAPHS:
        ident = cfg["ident"]
        tag = cfg["archive_tag"]
        zp = get_or_download_ia_file(session, ident, cfg["zip_name"])
        if zp is None or not zp.exists():
            print(f"  SKIP {ident}: zip unavailable", flush=True)
            continue

        leaf_ocr = load_djvu_leaf_texts(session, ident)
        kept_book = 0

        with zipfile.ZipFile(zp) as zf:
            members = sorted(
                n for n in zf.namelist()
                if not n.endswith("/") and n.lower().endswith((".jp2", ".tif", ".tiff", ".png", ".jpg"))
            )
            n_pages = len(members)
            lo = cfg["skip_first_leaves"]
            hi = max(lo, n_pages - cfg["skip_last_leaves"])

            for leaf_idx, member in enumerate(members):
                if leaf_idx < lo or leaf_idx >= hi:
                    continue
                wc, ocr_txt = leaf_ocr.get(leaf_idx, (0, ""))
                # Strictly reject dense prose pages, title pages, tables of contents, bibliographies, and maps!
                if wc > cfg["max_ocr_words"]:
                    stats[f"{tag}_reject_ocr_prose"] += 1
                    continue
                if re.search(
                    r"\b(contents|inhaltsverzeichnis|verzeichnis|literatur|bibliograph|index\b|register|"
                    r"vorwort|preface|introduction|einleitung|karte\b|map\s*of|carte\b|errata|library\s*of|university\s*of\s*california|stanford\s*university|harvard\s*college)\b",
                    ocr_txt,
                    re.I,
                ):
                    stats[f"{tag}_reject_frontmatter_or_map"] += 1
                    continue

                sid = f"{tag}_leaf{leaf_idx:04d}"
                dl_url = f"https://iiif.archive.org/iiif/{ident}${leaf_idx}/full/max/0/default.jpg"
                if sid in existing_ids or dl_url in existing_urls:
                    continue

                # Decode JP2/TIF and re-encode as clean PNG (max 2200px long edge to keep disk sane & crisp)
                try:
                    raw_scan = zf.read(member)
                    with Image.open(io.BytesIO(raw_scan)) as im:
                        im_rgb = im.convert("RGB")
                        if max(im_rgb.size) > 2200:
                            im_rgb.thumbnail((2200, 2200), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        im_rgb.save(buf, format="PNG", optimize=True)
                        png_bytes = buf.getvalue()
                        dh = compute_dhash(im_rgb)
                except Exception:
                    stats[f"{tag}_reject_decode_err"] += 1
                    continue

                ok, w, h, refined_mt, reason = inspect_raster_bytes(
                    png_bytes,
                    "bw_tracing",
                    has_drawing_signal=True,
                    strict_monograph=True,
                )
                if not ok:
                    stats[f"{tag}_reject_{reason.split(':')[0]}"] += 1
                    continue

                if any(hamming_distance(dh, prev) <= 3 for prev in seen_dhashes):
                    stats[f"{tag}_dedup_perceptual"] += 1
                    continue

                combo = f"{cfg['work_label']} {ocr_txt}"
                site, region, country, period = infer_americas_geo(combo, cfg["default_country"])
                if country not in ALLOWED_AMERICAS_COUNTRIES:
                    country = cfg["default_country"]
                if site == country:
                    site = cfg["default_site"]
                    region = cfg["default_region"]
                if period == "unknown":
                    period = cfg["default_period"]
                coords = match_americas_coords(f"{site} {ocr_txt}")

                plate_m = re.search(r"\b(?:Tafel|Plate|Pl\.?|L[áa]m(?:ina)?\.?|Fig\.?)\s*[0-9IVXLCDM]+\b", ocr_txt, re.I)
                plate_lbl = plate_m.group(0) if plate_m else f"Leaf {leaf_idx}"
                meta = {
                    "source_id": sid,
                    "source_archive": tag,
                    "title": f"{cfg['work_label']} — {plate_lbl}"[:220],
                    "description": f"{cfg['work_label']} (leaf {leaf_idx}). OCR caption: {ocr_txt[:260]}".strip(),
                    "site": site,
                    "region": region,
                    "country": country,
                    "period": period,
                    "media_type": "bw_tracing",
                    "motif_hints": infer_motif_hints(combo),
                    "coordinates": coords,
                    "source_url": f"https://archive.org/details/{ident}/page/n{leaf_idx}/mode/1up",
                    "download_url": dl_url,
                    "creator": cfg["creator"],
                    "license": "Public Domain",
                    "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
                    "commercial_ok": True,
                }
                if finalize_local_record(
                    raw_bytes=png_bytes,
                    ext=".png",
                    meta=meta,
                    refined_mt=refined_mt,
                    w=w,
                    h=h,
                    existing_shas=existing_shas,
                    stats=stats,
                    manifest_records=manifest_records,
                ):
                    seen_dhashes.append(dh)
                    existing_ids.add(sid)
                    existing_urls.add(dl_url)
                    kept_book += 1
                    total_kept += 1

        print(f"  {cfg['work_label']}: kept {kept_book} clean plates", flush=True)

    # Targeted IIIF rock-art plates from multi-topic PD monographs (Delabarre 1928, Smith 1923, Kidder & Guernsey 1919, Bovallius 1886, Fewkes 1907)
    print("  Fetching targeted IIIF rock-art plates from Delabarre 1928, Smith 1923, Kidder 1919...", flush=True)
    targeted_iiif: List[Tuple[str, str, str, str, str, str, str, str, List[int]]] = [
        # (ident, tag, creator, work_label, site, region, country, period, leaf_list)
        (
            "albumofprehistor00smit", "ia_smith_1923", "Harlan I. Smith (1923)",
            "Smith (1923) An Album of Prehistoric Canadian Art",
            "Sproat Lake / British Columbia", "British Columbia", "CA", "pacific_northwest_coast",
            [92, 104],  # Plates XXXII & XXXVIII rock-art plates opposite caption pages 91 & 103
        ),
        (
            "archeologicalexp00kiddrich", "ia_kidder_1919", "A. V. Kidder & S. J. Guernsey (1919)",
            "Kidder & Guernsey (1919) Archeological Explorations in Northeastern Arizona (BAE Bull. 65)",
            "Kayenta / Northeastern Arizona", "Arizona", "US", "ancestral_puebloan_hohokam",
            [295, 296, 297, 298, 299, 300, 301],  # Pictograph plates near Plate 95 (leaf 297)
        ),
        (
            "dightonrockstudy00dela", "ia_delabarre_1928", "Edmund Burke Delabarre (1928)",
            "Delabarre (1928) Dighton Rock: A Study of the Written Rocks of New England",
            "Dighton Rock / New England", "Massachusetts / Rhode Island", "US", "woodland_algonquian",
            [],  # populated dynamically from djvu.xml low-word drawing/copy/tracing plates!
        ),
    ]

    # Populate Delabarre 1928 verified drawing/tracing plate leaves via djvu.xml
    dela_ocr = load_djvu_leaf_texts(session, "dightonrockstudy00dela")
    dela_leaves = [
        idx for idx, (wc, txt) in sorted(dela_ocr.items())
        if 25 <= idx <= 465 and wc <= 45
        and re.search(r"\b(fig\.|plate|drawing|copy|tracing|inscription|dighton|petroglyph|rock|assonet|tiverton|portsmouth|mount\s*hope)\b", txt, re.I)
        and not re.search(r"\b(map|survey|coast|portrait|photograph|flashlight|view\s*of\s*the|broadside|copyright|contents|index)\b", txt, re.I)
    ]
    targeted_iiif[2] = (*targeted_iiif[2][:8], dela_leaves[:40])

    for ident, tag, creator, work_label, site, region, country, period, leaves in targeted_iiif:
        kept_t = 0
        for leaf_idx in leaves:
            sid = f"{tag}_leaf{leaf_idx:04d}"
            dl_url = f"https://iiif.archive.org/iiif/{ident}${leaf_idx}/full/1800,/0/default.jpg"
            if sid in existing_ids or dl_url in existing_urls:
                continue
            try:
                time.sleep(0.25)
                r = session.get(dl_url, timeout=30)
                if not r.ok or len(r.content) < 5000:
                    continue
                raw_bytes = r.content
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    dh = compute_dhash(im)
            except Exception:
                continue
            ok, w, h, refined_mt, reason = inspect_raster_bytes(
                raw_bytes,
                "bw_tracing",
                has_drawing_signal=True,
                strict_monograph=True,
            )
            if not ok:
                stats[f"{tag}_reject_{reason.split(':')[0]}"] += 1
                continue
            if any(hamming_distance(dh, prev) <= 3 for prev in seen_dhashes):
                continue
            ocr_txt = dela_ocr.get(leaf_idx, (0, ""))[1] if ident == "dightonrockstudy00dela" else ""
            coords = match_americas_coords(f"{site} {ocr_txt}")
            meta = {
                "source_id": sid,
                "source_archive": tag,
                "title": f"{work_label} — Leaf {leaf_idx}"[:220],
                "description": f"{work_label} (leaf {leaf_idx}). {ocr_txt[:220]}".strip(),
                "site": site,
                "region": region,
                "country": country,
                "period": period,
                "media_type": "bw_tracing",
                "motif_hints": infer_motif_hints(f"{work_label} {ocr_txt}"),
                "coordinates": coords,
                "source_url": f"https://archive.org/details/{ident}/page/n{leaf_idx}/mode/1up",
                "download_url": dl_url,
                "creator": creator,
                "license": "Public Domain",
                "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
                "commercial_ok": True,
            }
            if finalize_local_record(
                raw_bytes=raw_bytes,
                ext=".jpg",
                meta=meta,
                refined_mt=refined_mt,
                w=w,
                h=h,
                existing_shas=existing_shas,
                stats=stats,
                manifest_records=manifest_records,
            ):
                seen_dhashes.append(dh)
                existing_ids.add(sid)
                existing_urls.add(dl_url)
                kept_t += 1
                total_kept += 1
        print(f"    IIIF {work_label}: kept {kept_t} plates", flush=True)

    return total_kept


# ---------------------------------------------------------------------------
# 3. Wikimedia Commons Deep Americas Collector
# ---------------------------------------------------------------------------

WM_AMERICAS_CATEGORIES: List[Tuple[str, str, int]] = [
    # Historical BAE / Mallery & general drawings
    ("Category:Annual report of the Bureau of Ethnology to the Secretary of the Smithsonian Institution 1888-1889 (1893)", "US", 0),
    ("Category:Annual report of the Bureau of Ethnology to the Secretary of the Smithsonian Institution 1882-1883 (1886)", "US", 0),
    ("Category:Garrick Mallery", "US", 0),
    ("Category:Drawings of petroglyphs", "", 0),
    # North America
    ("Category:Rock art in North America", "", 2),
    ("Category:Petroglyphs in the United States", "US", 2),
    ("Category:Petroglyphs in Canada", "CA", 2),
    ("Category:Petroglyphs in Mexico", "MX", 2),
    ("Category:Petroglyph National Monument", "US", 1),
    ("Category:Newspaper Rock State Historic Monument", "US", 1),
    ("Category:Coso Rock Art District", "US", 1),
    ("Category:Fremont rock art", "US", 1),
    ("Category:Barrier Canyon Style", "US", 1),
    ("Category:Chumash rock art", "US", 1),
    ("Category:Writing-on-Stone Provincial Park", "CA", 1),
    ("Category:Petroglyphs Provincial Park", "CA", 1),
    ("Category:Kejimkujik National Park", "CA", 1),
    # Caribbean & Mesoamerica
    ("Category:Petroglyphs in Puerto Rico", "PR", 2),
    ("Category:Rock art in Aruba", "AW", 1),
    ("Category:Rock art in Cuba", "CU", 1),
    ("Category:Rock art in the Dominican Republic", "DO", 1),
    ("Category:Rock art in Grenada", "GD", 1),
    ("Category:Rock art in Guadeloupe", "GP", 1),
    ("Category:Rock art in Nicaragua", "NI", 1),
    ("Category:Rock art in Costa Rica", "CR", 1),
    ("Category:Rock art in Panama", "PA", 1),
    ("Category:Rock art in Guatemala", "GT", 1),
    ("Category:Rock art in El Salvador", "SV", 1),
    # South America
    ("Category:Rock art in South America", "", 2),
    ("Category:Petroglyphs in Peru", "PE", 2),
    ("Category:Petroglyphs in Chile", "CL", 2),
    ("Category:Petroglyphs in Brazil", "BR", 2),
    ("Category:Petroglyphs in Argentina", "AR", 2),
    ("Category:Petroglyphs in Colombia", "CO", 2),
    ("Category:Petroglyphs in Venezuela", "VE", 2),
    ("Category:Rock art in Bolivia", "BO", 1),
    ("Category:Rock art in Ecuador", "EC", 1),
    ("Category:Rock art in Paraguay", "PY", 1),
    ("Category:Toro Muerto", "PE", 1),
    ("Category:Pedra do Ingá", "BR", 1),
    ("Category:Serra da Capivara National Park", "BR", 1),
]

WM_AMERICAS_SEARCHES: List[Tuple[str, str]] = [
    ("filetype:svg petroglyph Utah OR Arizona OR Mexico OR Peru OR Chile OR Brazil OR Taino OR Fremont OR Kokopelli OR Chumash OR Canada", ""),
    ("filetype:svg petroglifo", ""),
    ("filetype:svg pictograph Indian OR Anasazi OR Fremont OR Mallery OR Chumash OR Maya", ""),
    ("filetype:svg geoglyph Nazca OR Atacama", ""),
    ("filetype:png petroglyph drawing OR tracing OR sketch OR Mallery OR Steward OR Fewkes", ""),
    ("petroglyph Mallery", "US"),
    ("petroglyph Toro Muerto", "PE"),
    ("petroglyph Miculla OR Checta", "PE"),
    ("petroglyph Pedra do Inga OR Capivara", "BR"),
    ("petroglyph Atacama OR Valle del Encanto", "CL"),
    ("petroglyph Caguana OR Reef Bay OR Taino", "PR"),
    ("petroglyph Dighton Rock", "US"),
    ("petroglyph Kejimkujik OR Peterborough OR Writing-on-Stone", "CA"),
    ("petroglyph Coso OR Barrier Canyon OR Fremont OR Newspaper Rock OR Chumash OR Dinwoody OR Hohokam", "US"),
    ("petroglifo dibujo OR calco OR esquema", ""),
    ("arte rupestre dibujo OR calco OR esquema", ""),
    ("Koch-Grünberg Felszeichnungen", "BR"),
]

WIKIPEDIA_AMERICAS_ARTICLES: List[Tuple[str, str, str]] = [
    ("en", "Petroglyph", ""),
    ("en", "Toro_Muerto_Petroglyphs", "PE"),
    ("en", "Miculla", "PE"),
    ("en", "Ingá_Stone", "BR"),
    ("en", "Serra_da_Capivara_National_Park", "BR"),
    ("en", "Cueva_de_las_Manos", "AR"),
    ("en", "Newspaper_Rock_State_Historic_Monument", "US"),
    ("en", "Petroglyph_National_Monument", "US"),
    ("en", "Coso_Rock_Art_District", "US"),
    ("en", "Barrier_Canyon_Style", "US"),
    ("en", "Fremont_culture", "US"),
    ("en", "Chumash_rock_art", "US"),
    ("en", "Dighton_Rock", "US"),
    ("en", "Judaculla_Rock", "US"),
    ("en", "Jeffers_Petroglyphs", "US"),
    ("en", "Three_Rivers_Petroglyph_Site", "US"),
    ("en", "Peterborough_Petroglyphs", "CA"),
    ("en", "Writing-on-Stone_Provincial_Park", "CA"),
    ("en", "Kejimkujik_National_Park", "CA"),
    ("en", "Caguana_Ceremonial_Indigenous_Heritage_Center", "PR"),
    ("en", "Reef_Bay_Trail", "VI"),
    ("en", "Atacama_Giant", "CL"),
    ("en", "Valle_del_Encanto", "CL"),
    ("es", "Petroglifos_de_Toro_Muerto", "PE"),
    ("es", "Petroglifos_de_Miculla", "PE"),
    ("es", "Petroglifos_de_Checta", "PE"),
    ("es", "Valle_del_Encanto", "CL"),
    ("es", "Boca_de_Potrerillos", "MX"),
    ("es", "Las_Labradas_(Sinaloa)", "MX"),
    ("pt", "Pedra_do_Ingá", "BR"),
]


def collect_wikimedia_americas(
    session: requests.Session,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    print("[3/4] Deep-crawling Wikimedia Commons Americas rock-art categories, Wikipedia & searches...", flush=True)
    titles: Dict[str, str] = {}

    def add_title(t: str, chint: str) -> None:
        if not t.startswith("File:"):
            return
        low = t.lower()
        if any(
            x in low
            for x in (
                "commons-logo", "wikidata", "ambox", "edit-clear", "flag_of", "flag of",
                "location_map", "map_of", "coat_of_arms", "coat of arms", "escudo", "herald",
                ".pdf", ".djvu", ".ogg", ".ogv", ".webm", ".mp4", ".wav", ".stl",
            )
        ):
            return
        titles.setdefault(t, chint)

    visited_cats: Set[str] = set()
    queue: deque[Tuple[str, str, int]] = deque()
    for cat, chint, depth in WM_AMERICAS_CATEGORIES:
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
                    if any(
                        b in low
                        for b in (
                            "hawaii", "puʻu loa", "puu loa", "easter island", "visitor", "sign",
                            "map", "herald", "flag", "trail", "landscape", "fauna", "flora",
                            "museum building", "hotel", "road", "airport", "people",
                        )
                    ):
                        continue
                    # Inherit country hint from subcat name if obvious
                    sub_chint = chint
                    _, _, inf_c, _ = infer_americas_geo(sub, chint)
                    if inf_c in ALLOWED_AMERICAS_COUNTRIES:
                        sub_chint = inf_c
                    if sub not in visited_cats:
                        visited_cats.add(sub)
                        queue.append((sub, sub_chint, rem_d - 1))
            cmcont = data.get("continue", {}).get("cmcontinue")
            if not cmcont:
                break
            time.sleep(0.05)

    for lang, art, chint in WIKIPEDIA_AMERICAS_ARTICLES:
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

    for q, chint in WM_AMERICAS_SEARCHES:
        try:
            r = session.get(
                "https://commons.wikimedia.org/w/api.php",
                params={"action": "query", "list": "search", "srnamespace": 6, "srsearch": q, "srlimit": 50, "format": "json", "formatversion": 2},
                timeout=15,
            )
            if r.ok:
                for h in r.json().get("query", {}).get("search", []):
                    add_title(h["title"], chint)
            time.sleep(0.08)
        except Exception:
            pass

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

            if NON_AMERICAS_RE.search(combo) or JUNK_ITEM_RE.search(f"{title} {cats}"):
                continue
            if not re.search(
                r"(?i)(petroglyph|petroglifo|p[ée]troglyphe|pictograph|pictograf|rock\s*art|"
                r"arte\s*rupestre|art\s*rupestre|rock\s*carving|rock\s*painting|pintura\s*rupestre|"
                r"gravure\s*rupestre|felszeichnung|geoglyph|geoglifo|itacoatiara|pedra\s*do\s*ing[áa]|"
                r"toro\s*muerto|miculla|checta|cueva\s*de\s*las\s*manos|newspaper\s*rock|dighton\s*rock|"
                r"judaculla|jeffers|kejimkujik|writing-on-stone|barrier\s*canyon|fremont|coso\s*rock|"
                r"chumash|caguana|reef\s*bay|picture-writing|mallery|cup\s*mark|cupule)",
                combo,
            ):
                continue

            is_svg = mime == "image/svg+xml"
            has_rub = bool(RUBBING_SIGNAL_RE.search(combo))
            has_draw = bool(DRAWING_SIGNAL_RE.search(combo)) or ("drawings of petroglyphs" in cats.lower())
            is_non_jpg = mime in ("image/svg+xml", "image/png", "image/tiff", "image/gif")
            # Avoid fetching thousands of obvious outdoor scenic .jpgs with zero drawing/rubbing/tracing signal
            if not (is_svg or has_rub or has_draw or is_non_jpg):
                continue

            mt = "svg_vector" if is_svg else ("rubbing_frottage" if has_rub else "bw_tracing")
            chint = titles.get(title, "")
            site, region, country, period = infer_americas_geo(combo, chint)
            if country not in ALLOWED_AMERICAS_COUNTRIES:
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
            if coords is None:
                coords = match_americas_coords(combo)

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
                "_is_rock_painting": bool(re.search(r"rock\s*painting|pintura\s*rupestre|pictograph|capivara|cueva\s*de\s*las\s*manos|chumash", combo, re.I)),
            })
        time.sleep(0.05)

    print(f"  Wikimedia Americas candidates after metadata filter: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# 4. Zenodo Open Americas Rock-Art 3D / Tracing Collector
# ---------------------------------------------------------------------------

def collect_zenodo_americas(
    session: requests.Session,
    existing_ids: Set[str],
    existing_urls: Set[str],
) -> List[Dict[str, Any]]:
    print("[4/4] Querying Zenodo for open Americas 3D relief & rock-art tracing datasets...", flush=True)
    queries = [
        'creators.name:"mwillis" AND (petroglyph OR pictograph OR "rock art")',
        'creators.name:"rbischoff" AND (petroglyph OR pictograph OR "rock art")',
        'creators.name:"bencva" AND (petroglyph OR pictograph OR "rock art")',
        '("petroglyph" OR "pictograph" OR "rock art") AND ("Alibates" OR "Utah" OR "Arizona" OR "New Mexico" OR "California" OR "Nevada" OR "Texas" OR "Colorado" OR "Wyoming" OR "Canada" OR "Mexico" OR "Peru" OR "Chile" OR "Brazil" OR "Colombia" OR "Argentina" OR "Bolivia" OR "Puerto Rico" OR "Piedra Escrita" OR "Puebloan" OR "Mojave" OR "Fremont" OR "Chumash")',
        '("petroglifo" OR "arte rupestre") AND (Peru OR Chile OR Colombia OR Argentina OR Brazil OR Mexico OR Bolivia OR Venezuela OR Ecuador)',
    ]
    hits_by_id: Dict[int, Dict[str, Any]] = {}
    for q in queries:
        for page in (1, 2):
            try:
                r = session.get("https://zenodo.org/api/records", params={"q": q, "size": 25, "page": page}, timeout=20)
                if not r.ok:
                    break
                hits = r.json().get("hits", {}).get("hits", [])
                if not hits:
                    break
                for h in hits:
                    rid = h.get("id")
                    if rid and rid not in hits_by_id:
                        hits_by_id[rid] = h
                if len(hits) < 25:
                    break
                time.sleep(0.15)
            except Exception:
                break

    cands: List[Dict[str, Any]] = []
    for rid, h in hits_by_id.items():
        md = h.get("metadata") or {}
        lic_raw = (md.get("license") or {}).get("id") or ""
        lic_name, lic_url, comm_ok = normalize_license(lic_raw)
        if not comm_ok:
            continue

        title = str(md.get("title") or "").strip()
        desc = strip_html(str(md.get("description") or ""))[:500]
        creators = ", ".join(c.get("name", "") for c in (md.get("creators") or []) if c.get("name")) or "Zenodo Contributor"
        combo = f"{title} {desc}"

        if NON_AMERICAS_RE.search(combo) or JUNK_ITEM_RE.search(title):
            continue
        if not re.search(r"(?i)(petroglyph|petroglifo|pictograph|rock\s*art|arte\s*rupestre)", combo):
            continue

        site, region, country, period = infer_americas_geo(combo, "")
        if country not in ALLOWED_AMERICAS_COUNTRIES:
            continue

        coords = match_americas_coords(combo)
        files = h.get("files") or []
        img_files = [
            f for f in files
            if str(f.get("key") or "").lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".svg", ".webp"))
            and int(f.get("size") or 0) <= 20_000_000
        ]
        if not img_files:
            continue

        # For Objaverse / Sketchfab 3D model records with multiple thumb0..thumb4 views, prefer up to 2 best distinct views (highest byte size)
        is_objaverse = "objaverse" in desc.lower() or all(re.match(r"^thumb\d+\.jpe?g$", str(f.get("key", "")), re.I) for f in img_files)
        if is_objaverse:
            img_files.sort(key=lambda f: int(f.get("size") or 0), reverse=True)
            img_files = img_files[:2]

        for f in img_files:
            key = str(f.get("key") or "")
            dl_url = (f.get("links") or {}).get("self") or f"https://zenodo.org/api/records/{rid}/files/{quote(key)}/content"
            stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(key).stem)
            sid = f"zenodo_{rid}_{stem}"
            if sid in existing_ids or dl_url in existing_urls:
                continue
            is_svg = key.lower().endswith(".svg")
            is_draw = bool(re.search(r"drawing|tracing|line|vector|bw|b&w|sketch", key, re.I))
            mt = "svg_vector" if is_svg else ("bw_tracing" if is_draw else "rti_3d")

            cands.append({
                "source_id": sid,
                "source_archive": "zenodo",
                "title": f"{title} ({Path(key).stem})"[:220],
                "description": desc or title,
                "site": site,
                "region": region,
                "country": country,
                "period": period,
                "media_type": mt,
                "motif_hints": infer_motif_hints(combo),
                "coordinates": coords,
                "source_url": f"https://zenodo.org/records/{rid}",
                "download_url": dl_url,
                "creator": creators[:180],
                "license": lic_name,
                "license_url": lic_url,
                "commercial_ok": True,
                "_has_draw_signal": is_draw or is_svg,
                "_is_rock_painting": "pictograph" in combo.lower(),
            })

    print(f"  Zenodo Americas candidates after metadata filter: {len(cands)}", flush=True)
    return cands


# ---------------------------------------------------------------------------
# Main Orchestrator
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
    stats: Counter = Counter()
    manifest_records: List[Dict[str, Any]] = []
    seen_dhashes: List[int] = []

    # 1. Landmark Public Domain Pre-Cropped Corpora (Mallery 1893, Mallery 1886, Quiroga 1901)
    print("[1/4] Harvesting Mallery (1893), Mallery (1886) & Quiroga (1901) PD tracing corpora...", flush=True)
    harvest_gutenberg_monograph(
        session,
        ident="picturewritingof54653gut",
        zip_name="54653-h.zip",
        htm_member="54653-h/54653-h.htm",
        archive_tag="ia_mallery_1893",
        creator="Garrick Mallery (1893), Bureau of Ethnology, Smithsonian Institution",
        work_label="Mallery (1893) Picture-Writing of the American Indians",
        default_country="US",
        rock_only_filter=False,
        existing_ids=existing_ids,
        existing_urls=existing_urls,
        existing_shas=existing_shas,
        seen_dhashes=seen_dhashes,
        stats=stats,
        manifest_records=manifest_records,
    )
    harvest_gutenberg_monograph(
        session,
        ident="pictographsofthe54643gut",
        zip_name="54643-h.zip",
        htm_member="54643-h/54643-h.htm",
        archive_tag="ia_mallery_1886",
        creator="Garrick Mallery (1886), Bureau of Ethnology, Smithsonian Institution",
        work_label="Mallery (1886) Pictographs of the North American Indians",
        default_country="US",
        rock_only_filter=False,
        existing_ids=existing_ids,
        existing_urls=existing_urls,
        existing_shas=existing_shas,
        seen_dhashes=seen_dhashes,
        stats=stats,
        manifest_records=manifest_records,
    )
    harvest_gutenberg_monograph(
        session,
        ident="lacruzenamrica54064gut",
        zip_name="54064-h.zip",
        htm_member="54064-h/54064-h.htm",
        archive_tag="ia_quiroga_1901",
        creator="Adán Quiroga (1901)",
        work_label="Quiroga (1901) La cruz en América",
        default_country="AR",
        rock_only_filter=True,
        existing_ids=existing_ids,
        existing_urls=existing_urls,
        existing_shas=existing_shas,
        seen_dhashes=seen_dhashes,
        stats=stats,
        manifest_records=manifest_records,
    )

    # 2. Dedicated Public Domain Americas Rock-Art Plate Monographs (JP2/TIF/IIIF)
    harvest_pd_plate_monographs(
        session, existing_ids, existing_urls, existing_shas, seen_dhashes, stats, manifest_records
    )

    # 3 & 4. Wikimedia Commons + Zenodo remote candidates
    remote_cands: List[Dict[str, Any]] = []
    remote_cands.extend(collect_wikimedia_americas(session, existing_ids, existing_urls))
    remote_cands.extend(collect_zenodo_americas(session, existing_ids, existing_urls))

    uniq_remote: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    seen_urls: Set[str] = set()
    for c in remote_cands:
        sid = c["source_id"]
        dl = c["download_url"]
        ndl = normalize_url_key(dl)
        if not dl or sid in existing_ids or dl in existing_urls or ndl in existing_urls or sid in seen_ids or dl in seen_urls or ndl in seen_urls:
            stats["remote_pre_dedup"] += 1
            continue
        seen_ids.add(sid)
        seen_urls.add(dl)
        seen_urls.add(ndl)
        uniq_remote.append(c)

    print(f"Downloading & validating {len(uniq_remote)} Wikimedia/Zenodo Americas candidates...", flush=True)

    wm_consec_429 = 0

    def fetch_remote_one(c: Dict[str, Any]) -> Tuple[str, Optional[Tuple[bytes, str, int, int, str]], str]:
        is_svg = c["media_type"] == "svg_vector" or c["download_url"].split("?")[0].lower().endswith(".svg")
        is_wm = "wikimedia.org" in c["download_url"]
        sess = make_session()
        resp = None
        for attempt in range(4):
            try:
                time.sleep(0.45 if is_wm else 0.15)
                r = sess.get(c["download_url"], timeout=30)
                if r.status_code == 200:
                    resp = r
                    break
                if r.status_code == 429:
                    if attempt < 3:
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
        return "ok", (raw_bytes, ext, w, h, refined_mt), "ok"

    wm_cands = [c for c in uniq_remote if "wikimedia.org" in c["download_url"]]
    zen_cands = [c for c in uniq_remote if "wikimedia.org" not in c["download_url"]]

    for idx, c in enumerate(wm_cands, start=1):
        st, payload, reason = fetch_remote_one(c)
        if st == "rate_limit":
            wm_consec_429 += 1
            stats[f"wm_reject_{reason}"] += 1
            if wm_consec_429 >= 8:
                print("  Sustained Wikimedia 429/403 — aborting Wikimedia downloads politely.", flush=True)
                break
            continue
        wm_consec_429 = 0
        if st != "ok" or payload is None:
            stats[f"wm_reject_{reason}"] += 1
            continue
        raw_bytes, ext, w, h, refined_mt = payload
        finalize_local_record(
            raw_bytes=raw_bytes,
            ext=ext,
            meta=c,
            refined_mt=refined_mt,
            w=w,
            h=h,
            existing_shas=existing_shas,
            stats=stats,
            manifest_records=manifest_records,
        )
        if idx % 50 == 0 or idx == len(wm_cands):
            print(f"  Wikimedia progress: {idx}/{len(wm_cands)} | total_kept={len(manifest_records)} ({time.time()-t0:.1f}s)", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(fetch_remote_one, c): c for c in zen_cands}
        for fut in as_completed(futs):
            c = futs[fut]
            st, payload, reason = fut.result()
            if st != "ok" or payload is None:
                stats[f"zenodo_reject_{reason}"] += 1
                continue
            raw_bytes, ext, w, h, refined_mt = payload
            finalize_local_record(
                raw_bytes=raw_bytes,
                ext=ext,
                meta=c,
                refined_mt=refined_mt,
                w=w,
                h=h,
                existing_shas=existing_shas,
                stats=stats,
                manifest_records=manifest_records,
            )

    # Final concurrent-sibling dedup check before writing manifest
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

    # Macro-region rollup
    def americas_subregion(c: str) -> str:
        if c in ("US", "CA"):
            return "North America"
        if c in ("MX", "GT", "BZ", "HN", "SV", "NI", "CR", "PA"):
            return "Mesoamerica & Central America"
        if c in ("CU", "JM", "HT", "DO", "PR", "VI", "BS", "AW", "CW", "BQ", "GP", "MQ", "VC", "GD", "TT", "BB", "LC", "DM", "AG", "KN", "VG", "KY"):
            return "Caribbean"
        return "South America"

    summary = {
        "schema_version": "1.0.0",
        "elapsed_seconds": round(time.time() - t0, 2),
        "baseline_manifests_checked": fresh_mcount,
        "manifest_total": len(final_records),
        "traceable_total": sum(1 for r in final_records if r.get("traceable")),
        "quarantined_painted_photo": sum(1 for r in final_records if r.get("quarantined")),
        "geolocated_epsg4326": sum(1 for r in final_records if r.get("coordinates") is not None),
        "dated_total": sum(1 for r in final_records if r.get("date_from_year") is not None),
        "by_subregion": dict(Counter(americas_subregion(r["country"]) for r in final_records)),
        "by_country": dict(Counter(r["country"] for r in final_records).most_common()),
        "by_archive": dict(Counter(r["source_archive"] for r in final_records).most_common()),
        "by_media_type": dict(Counter(r["media_type"] for r in final_records)),
        "by_license": dict(Counter(r["license"] for r in final_records)),
        "sha256_integrity": {"verified_ok": sha_ok, "sha256_mismatch": sha_fail},
        "reject_and_dedup_stats": dict(sorted(stats.items())),
    }
    STATS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== FINAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if sha_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
