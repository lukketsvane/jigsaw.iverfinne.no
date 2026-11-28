"""Data files for the Helleristningsatlas artifact.

    python -I build_atlas_data.py <countries-10m.json> <helleristninger dir> <out dir>

outline.json  Nordic land outline (Natural Earth 1:10 m via world-atlas, public domain), clipped and simplified
sites.json    every geolocated site/panel of the register, compact rows plus lookup tables
figures.json  every geolocated traced figure, compact rows plus lookup tables
thumbs.json   one simplified outline path (100 x 100 box) per figure row, loaded on demand
"""
import json, re, sys
from collections import Counter
from pathlib import Path

from shapely.geometry import MultiPolygon, Polygon, box, mapping
from shapely.ops import unary_union

topo_path, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- outline
NORDIC = {'578': 'NO', '752': 'SE', '208': 'DK', '246': 'FI'}
NEIGHBOURS = {'643': 'RU', '233': 'EE', '428': 'LV', '440': 'LT', '276': 'DE', '616': 'PL', '112': 'BY', '804': 'UA', '528': 'NL'}
topo = json.loads(topo_path.read_text(encoding='utf-8'))
(sx, sy), (tx, ty) = topo['transform']['scale'], topo['transform']['translate']
arcs = []
for arc in topo['arcs']:
    x = y = 0; pts = []
    for dx, dy in arc:
        x += dx; y += dy; pts.append((x * sx + tx, y * sy + ty))
    arcs.append(pts)


def ring(ids):
    pts = []
    for i in ids:
        a = arcs[i] if i >= 0 else arcs[~i][::-1]
        pts.extend(a[1:] if pts else a)
    return pts


def geom(g):
    polys = [g['arcs']] if g['type'] == 'Polygon' else g['arcs']
    out_ = []
    for p in polys:
        shell = ring(p[0]); holes = [ring(h) for h in p[1:]]
        if len(shell) >= 4: out_.append(Polygon(shell, [h for h in holes if len(h) >= 4]).buffer(0))
    return unary_union(out_)


clip = box(1.5, 53.3, 33.5, 71.6)
feats = []; before = after = 0
for g in topo['objects']['countries']['geometries']:
    code = NORDIC.get(str(g.get('id'))) or NEIGHBOURS.get(str(g.get('id')))
    if not code: continue
    shape = geom(g).intersection(clip)
    if shape.is_empty: continue
    before += sum(len(p.exterior.coords) for p in getattr(shape, 'geoms', [shape]))
    shape = shape.simplify(.0035 if code in NORDIC.values() else .01, preserve_topology=True)
    parts = [p for p in getattr(shape, 'geoms', [shape]) if p.area > 2e-5]          # drop specks under ~0.2 km2
    if not parts: continue
    shape = MultiPolygon(parts); after += sum(len(p.exterior.coords) for p in parts)
    gj = json.loads(json.dumps(mapping(shape)), parse_float=lambda v: round(float(v), 4))
    feats.append({'type': 'Feature', 'properties': {'c': code, 'n': int(code in NORDIC.values())}, 'geometry': gj})
(out / 'outline.json').write_text(json.dumps({'type': 'FeatureCollection', 'features': feats}, separators=(',', ':')), encoding='utf-8')
print(f'outline: {len(feats)} countries, {before} -> {after} vertices, {(out / "outline.json").stat().st_size / 1e3:.0f} kB')

# ---------------------------------------------------------------- sites and figures
data = json.loads((root / 'explorer' / 'explorer_data.json').read_text(encoding='utf-8'))
PER = ['stone_age_hunter', 'bronze_age_agrarian', 'mixed', 'unknown']; CTRY = ['NO', 'SE', 'DK', 'FI', 'NON_NORDIC']
GL = ['site_centroid', 'unverified', 'panel_exact']


class Table:
    def __init__(self): self.items, self.ix = [], {}
    def __call__(self, v):
        v = '' if v is None else str(v)
        if v not in self.ix: self.ix[v] = len(self.items); self.items.append(v)
        return self.ix[v]


def url_table():
    t = Table()
    def enc(u):
        u = u or ''; m = re.match(r'^(.*?[=/:])([^/=:]*)$', u)
        return [t(m.group(1)), m.group(2)] if m else [t(''), u]
    return t, enc


kom, reg, ms, dx, arch = Table(), Table(), Table(), Table(), Table(); ut, uenc = url_table()
rows = []
for s in data['sites']:
    if s.get('la') is None or s.get('lo') is None: continue
    u = uenc(s.get('ur'))
    rows.append([round(s['la'], 5), round(s['lo'], 5), PER.index(s['pe']) if s.get('pe') in PER else 3, CTRY.index(s['c']) if s.get('c') in CTRY else 4,
                 (s.get('n') or '')[:70], kom(s.get('k')), reg(s.get('r')), ms(s.get('ms')), u[0], u[1], s.get('fc') or 0,
                 s.get('df'), s.get('dt'), GL.index(s['gl']) if s.get('gl') in GL else 0, dx(s.get('dx')), arch(s.get('ar'))])
sites = {'fields': ['lat', 'lon', 'period', 'country', 'name', 'municipality', 'region', 'motifs', 'url_prefix', 'url_id', 'figures', 'date_from', 'date_to',
                    'geo_level', 'dating_text', 'archives'],
         'periods': PER, 'countries': CTRY, 'geo_levels': GL, 'municipalities': kom.items, 'regions': reg.items, 'motifs': ms.items,
         'dating_texts': dx.items, 'archives': arch.items, 'url_prefixes': ut.items, 'rows': rows}
(out / 'sites.json').write_text(json.dumps(sites, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
print(f'sites: {len(rows)} rows, {(out / "sites.json").stat().st_size / 1e6:.2f} MB')

# figures: rows + thumbnails from the explorer's svg chunks
chunks = {}


def chunk(name):
    if name not in chunks: chunks[name] = json.loads((root / 'explorer' / name).read_text(encoding='utf-8'))
    return chunks[name]


NUM = re.compile(r'-?\d+(?:\.\d+)?')


def thumb(rec, keep=36, max_pts=240):
    """the figure layer of a tracing, scaled into a 100 x 100 box, every subpath thinned to about `keep` points"""
    if not rec or not rec.get('figures_d'): return ''
    subs = []
    for part in re.split(r'(?=M)', rec['figures_d']):
        v = list(map(float, NUM.findall(part)))
        pts = list(zip(v[::2], v[1::2]))
        if len(pts) >= 3: subs.append(pts)
    if not subs: return ''
    xs = [x for s in subs for x, _ in s]; ys = [y for s in subs for _, y in s]
    x0, y0, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys); sc = 92 / max(w, h, 1e-9); ox = (100 - w * sc) / 2; oy = (100 - h * sc) / 2
    def area(p): return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(p, p[1:] + p[:1]))) / 2
    subs = sorted(subs, key=area, reverse=True); out_ = []; total = 0
    for s in subs:
        if area(s) * sc * sc < .6 and out_: continue                    # specks smaller than about 0.6 units
        step = max(1, len(s) // keep); s = s[::step]
        if total + len(s) > max_pts: break
        total += len(s)
        out_.append('M' + 'L'.join(f'{(x - x0) * sc + ox:.1f} {(y - y0) * sc + oy:.1f}' for x, y in s) + 'Z')
    return ''.join(out_)


fam, mc, freg, farch, lic, rh, mt = Table(), Table(), Table(), Table(), Table(), Table(), Table(); fut, fuenc = url_table()
frows, thumbs = [], []
for f in data['figures']:
    if f.get('la') is None or f.get('lo') is None: continue
    rec = chunk(f['ch']).get(f['id']) if f.get('ch') else None
    u = fuenc(f.get('ur'))
    frows.append([round(f['la'], 5), round(f['lo'], 5), PER.index(f['pe']) if f.get('pe') in PER else 3, CTRY.index(f['c']) if f.get('c') in CTRY else 4,
                  (f.get('s') or '')[:70], freg(f.get('r')), fam(f.get('mf')), mc(f.get('mc')), farch(f.get('ar')), lic(f.get('li')), rh(f.get('rh')),
                  u[0], u[1], f.get('df'), f.get('dt'), mt(f.get('mt')), f.get('gp'), f['id']])
    thumbs.append(thumb(rec))
figs = {'fields': ['lat', 'lon', 'period', 'country', 'site', 'region', 'family', 'motif_class', 'archive', 'licence', 'rights_holder', 'url_prefix', 'url_id',
                   'date_from', 'date_to', 'media_type', 'geo_precision_m', 'id'],
        'periods': PER, 'countries': CTRY, 'regions': freg.items, 'families': fam.items, 'motif_classes': mc.items, 'archives': farch.items,
        'licences': lic.items, 'rights_holders': rh.items, 'media_types': mt.items, 'url_prefixes': fut.items, 'rows': frows}
(out / 'figures.json').write_text(json.dumps(figs, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
for old_ in out.glob('thumbs*.json'): old_.unlink()
for i in range(0, len(thumbs), 1000):                                   # thumbs-0.json holds rows 0-999, thumbs-1.json 1000-1999, ...
    (out / f'thumbs-{i // 1000}.json').write_text(json.dumps(thumbs[i:i + 1000], separators=(',', ':')), encoding='utf-8')
tf = list(out.glob('thumbs-*.json')); fsize = (out / 'figures.json').stat().st_size / 1e6; tsize = sum(f.stat().st_size for f in tf) / 1e6
print(f'figures: {len(frows)} rows, {fsize:.2f} MB; thumbs {sum(1 for t in thumbs if t)} drawn, {tsize:.2f} MB in {len(tf)} files')
print('stats', json.dumps({k: data['stats'][k] for k in ('figures_count', 'figures_geolocated_count', 'sites_count', 'sites_geolocated_count', 'generated_at')}))
