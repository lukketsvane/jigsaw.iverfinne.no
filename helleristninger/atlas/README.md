# Helleristningsatlas

An interactive map of the corpus: every geolocated site or panel in the register (26,089) and every geolocated traced figure (7,312), published as a claude.ai artifact: <https://claude.ai/artifact/VVF5EQ4PwidUiWFu9Mr9Pq> (private until shared).

The artifact sandbox loads scripts only from approved CDNs and blocks map tiles. The page therefore draws its own basemap from a vector coastline, and all points on one canvas. Clicking a dot opens its record:

- **Site:** name, municipality, period, dating, registered motifs, positional precision and a link to Kulturminnesøk / Fornsök.
- **Figure:** traced outline, dating, motif, archive, licence and source link.

The page has search, layer and period filters, and light and dark themes.

## Rebuild

```powershell
# the coastline: Natural Earth 1:10 m (public domain) as TopoJSON, npm world-atlas 2.0.2
curl -o countries-10m.json https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/countries-10m.json
..\..\.venv\Scripts\python.exe -I build_atlas_data.py countries-10m.json .. site
```

`build_atlas_data.py` reads `explorer/explorer_data.json` and the explorer's SVG chunks, and writes these files to `site/`:

| File | Contents |
|---|---|
| `outline.json` | Nordic and neighbouring land, clipped to 53.3–71.6° N and 1.5–33.5° E, simplified |
| `sites.json` | Compact site rows with lookup tables |
| `figures.json` | Compact figure rows with lookup tables |
| `thumbs-N.json` | Figure outlines scaled to a 100 × 100 box, 1,000 per file, loaded on demand |

Copy `index.html` into `site/` and publish it with the JSON files beside it. The generated data (about 11 MB) is kept on Drive in `jigsaw-sound-in-pieces/hellerisninger-kart/atlas`, not in Git.
