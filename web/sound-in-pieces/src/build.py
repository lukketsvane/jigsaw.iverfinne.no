"""Deterministically expand the Sound in Pieces static site.

The committed public assets are inputs; private rendering files are not needed.
Use --check to detect stale generated files without writing to the checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from melody import melody_chords

SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parent
SITE = PROJECT / "public"
FOSSILNET = PROJECT.parent / "fossilnet" / "index.html"
TEXT_SUFFIXES = {".html", ".js", ".css", ".json", ".svg", ".webmanifest", ".txt"}
CORE = [
    "./", "index.html", "manifest.webmanifest", "data/pieces.json",
    "fonts/plex-mono-400.woff2", "icons/favicon.svg",
    "icons/apple-touch-icon.png", "icons/icon-192.png",
    "img/hero-800.webp", "img/hero-1400.webp",
    "js/hero.js", "models/puzzle.js", "img/grain.png",
    "design.html", "js/designer.js", "js/home-cut.js",
    "js/pathnet-logo.js", "img/print-1600.webp",
]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1) + "\n"


def srcset(name, images):
    return ", ".join(f"img/{name}-{width}.webp {width}w" for width in images[name]["ws"])


def image_markup(args, images):
    name, sizes, alt, cls, mode = ([a.strip() for a in args.split("|")] + [""] * 5)[:5]
    m = images[name]
    mid = min(m["ws"], key=lambda w: abs(w - 1200))
    classes = cls.split()
    if "nofade" in classes:
        classes.remove("nofade")
    else:
        classes.insert(0, "f")
    load = 'loading="eager" fetchpriority="high"' if mode == "eager" else 'loading="lazy"'
    return (
        f'<img src="img/{name}-{mid}.webp" srcset="{srcset(name, images)}" sizes="{sizes}" '
        f'width="{m["w"]}" height="{m["h"]}" alt="{html.escape(alt, quote=True)}" '
        f'class="{" ".join(classes)}" {load} decoding="async">'
    )


def preload_markup(args, images):
    name, sizes = [a.strip() for a in args.split("|")]
    width = min(images[name]["ws"], key=lambda w: abs(w - 1400))
    return (
        f'<link rel="preload" as="image" href="img/{name}-{width}.webp" '
        f'imagesrcset="{srcset(name, images)}" imagesizes="{sizes}" fetchpriority="high">'
    )


def extract_segment(source, start, end):
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError(f"FossilNet integration marker missing or ambiguous: {start!r}, {end!r}")
    a, b = source.index(start), source.index(end)
    if a >= b:
        raise ValueError(f"FossilNet integration markers out of order: {start!r}, {end!r}")
    return source[a:b]


class AssetLinks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if not value:
                continue
            if key in {"src", "href", "poster", "data-src"}:
                self.links.add(value)
            elif key in {"srcset", "imagesrcset"}:
                if not value.startswith("data:"):
                    self.links.update(p.strip().split()[0] for p in value.split(",") if p.strip())

    handle_startendtag = handle_starttag


def local_asset(url):
    parsed = urlsplit(url)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None
    path = unquote(parsed.path).lstrip("/")
    if path == "":
        return "index.html"
    parts = Path(path).parts
    if "\\" in path or ".." in parts:
        raise ValueError(f"Unsafe static asset URL: {url}")
    return Path(path).as_posix().removeprefix("./")


def asset_bytes(path):
    if path.suffix.lower() in TEXT_SUFFIXES:
        return read(path).encode("utf-8")
    return path.read_bytes()


def asset_inventory(site, generated):
    """Return canonical bytes; ignore SW itself and incidental OS files."""
    assets = {}
    for p in sorted(site.rglob("*")):
        if not p.is_file():
            continue
        name = p.relative_to(site).as_posix()
        if name == "sw.js" or name in generated or any(
            x.startswith(".") or x.lower() == "thumbs.db" for x in Path(name).parts
        ):
            continue
        if p.suffix in {".tmp", ".bak"}:
            continue
        assets[name] = asset_bytes(p)
    assets.update({name: text.encode("utf-8") for name, text in generated.items()})
    return assets


def validate_assets(assets, manifest):
    required = {p for p in CORE if p != "./"}
    for entry in manifest["icons"]:
        required.add(entry["src"])
    # Only current page references are required. images.json also catalogs
    # private/retired render families not shipped with the public site.
    for page in ("index.html", "design.html"):
        parser = AssetLinks()
        parser.feed(assets[page].decode("utf-8"))
        source = assets[page].decode("utf-8")
        parser.links.update(re.findall(r"url\(\s*['\"]?([^)'\"\s]+)", source))
        for url in parser.links:
            path = local_asset(url)
            if path:
                required.add(path)
    missing = sorted(required.difference(assets))
    if missing:
        raise FileNotFoundError("Static site references missing assets: " + ", ".join(missing))


def content_version(assets, sw_template):
    h = hashlib.sha256()
    for name, data in sorted(assets.items()):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    h.update(sw_template.encode("utf-8"))
    return h.hexdigest()[:16]


def render_site(source=SOURCE, site=SITE, fossilnet=FOSSILNET):
    images = json.loads(read(source / "images.json"))
    t = read(source / "template.html")
    t = t.replace("{{melody}}", json.dumps(melody_chords(site / "media/melody.mid"), separators=(",", ":")))
    t = t.replace("{{splash}}", read(source / "splash-links.html"))
    t = re.sub(r"\{\{preload ([^}]+)\}\}", lambda m: preload_markup(m.group(1), images), t)
    t = re.sub(r"\{\{img ([^}]+)\}\}", lambda m: image_markup(m.group(1), images), t)
    if "{{" in t:
        tokens = re.findall(r"\{\{[^}]*\}\}", t)
        raise ValueError(f"Unexpanded template tokens: {tokens}")
    chunks = re.split(r"(<style>.*?</style>|<script(?:\s[^>]*)?>.*?</script>)", t, flags=re.S)
    index = "".join(c if c.startswith(("<style>", "<script")) else c.replace("~", "&nbsp;") for c in chunks)

    # Both boards share the FossilNet geometry, layout, partition and seams.
    f = read(fossilnet)
    cut = lambda a, b: extract_segment(f, a, b)
    geo = re.sub(
        r"function chaikin\(.*?\n}\n", "",
        cut("// ---------------------------------------------------------------- small geometry", "// ---------------------------------------------------------------- creatures"), flags=re.S,
    )
    script = lambda name: read(source / name)
    cut_model = (
        script("designer_head.js")
        + "// the geometry, layout, partition and seams below are web/fossilnet/index.html, unchanged\n"
        + geo + cut("// ---------------------------------------------------------------- creatures", "function thin(p)")
    )
    fabrication_check = cut("function thin(p)", "const NA = ANCH.length")
    packing = (
        cut("// ---------------------------------------------------------------- layout (field.pack", "// ---------------------------------------------------------------- engraving")
        + script("cut_logos.js")
    )
    cut_board = script("cut_board.js")

    manifest = {
        "name": "Sound in Pieces", "short_name": "In Pieces",
        "description": "SOUND IN PIECES / APHEX 398. A framed jigsaw concept: 183 logo-derived pieces. Unofficial design concept.",
        "id": "./", "start_url": "./", "scope": "./", "display": "standalone", "orientation": "any",
        "background_color": "#000000", "theme_color": "#000000", "categories": ["design", "art"],
        "icons": [
            {"src": "icons/icon-192.png", "sizes": "192x192", "type": "image/png"},
            {"src": "icons/icon-512.png", "sizes": "512x512", "type": "image/png"},
            {"src": "icons/icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
            {"src": "icons/favicon.svg", "sizes": "any", "type": "image/svg+xml"},
        ],
    }
    generated = {
        "index.html": index,
        "design.html": script("design.html"),
        "js/designer.js": "\n".join([cut_model + fabrication_check + packing, script("designer_sound.js"), cut_board, script("designer_tail.js")]),
        "js/home-cut.js": "\n".join([cut_model + script("home_make.js") + packing, cut_board, script("home_cut.js")]),
        "manifest.webmanifest": json_text(manifest),
    }
    assets = asset_inventory(site, generated)
    validate_assets(assets, manifest)
    template = read(source / "service-worker.js.in")
    version = content_version(assets, template)
    cacheable = sorted(name for name in assets if not name.startswith("media/"))
    generated["sw.js"] = (
        template.replace("__VERSION__", json.dumps(version))
        .replace("__CORE__", json.dumps(CORE))
        .replace("__ASSETS__", json.dumps(cacheable))
    )
    config = {
        "outputDirectory": "public",
        "headers": [
            {"source": "/sw.js", "headers": [{"key": "Cache-Control", "value": "no-cache"}]},
            {"source": "/manifest.webmanifest", "headers": [{"key": "Content-Type", "value": "application/manifest+json"}]},
            {"source": "/(js|data|models)/(.*)", "headers": [{"key": "Cache-Control", "value": "public, max-age=0, must-revalidate"}]},
            {"source": "/(img|fonts|media|icons|splash)/(.*)", "headers": [{"key": "Cache-Control", "value": "public, max-age=3600"}]},
        ],
    }
    return generated, json_text(config), version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify generated output without writing files")
    args = parser.parse_args()
    generated, config, version = render_site()
    outputs = {SITE / name: value for name, value in generated.items()}
    outputs[PROJECT / "vercel.json"] = config
    stale = [p for p, value in outputs.items() if not p.is_file() or read(p) != value]
    if args.check:
        if stale:
            print("Stale generated files:", *(p.relative_to(PROJECT) for p in stale), sep="\n  ")
            return 1
        print(f"Static build verified ({len(outputs)} generated files; version {version})")
        return 0
    for p in stale:
        p.parent.mkdir(parents=True, exist_ok=True)
        temp = p.with_suffix(p.suffix + ".tmp")
        temp.write_text(outputs[p], encoding="utf-8", newline="\n")
        temp.replace(p)
    print(f"Static build complete ({len(stale)} changed files; version {version})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
