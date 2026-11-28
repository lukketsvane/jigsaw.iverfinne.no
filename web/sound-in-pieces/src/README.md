# SOUND IN PIECES / site

`public/` is the site at jigsaw.iverfinne.no (Vercel root `web/sound-in-pieces`, output `public/`). `src/` rebuilds it.

The public site is committed, so the static rebuild requires no private renders or model weights. Use the committed npm lockfile (Node.js 22 or newer) for the 3D hero.

```
cd web/sound-in-pieces/src
npm ci                     # exact dependencies from package-lock.json
npm run hero               # hero3d.js -> public/js/hero.js
python build.py            # templates + shared FossilNet geometry -> public/, ../vercel.json
python build.py --check    # read-only verification of the committed outputs
```

If the PathNet decoder changes, run `python pathnet_export.py` (NumPy required) before the final `python build.py`. The service worker's content fingerprint includes all public assets and its own template. It updates whenever a shipped file changes, not merely when the homepage changes. The worker caches known static assets only, does not remove another app's caches, and preserves the exact offline page.

The renders, `scrollzip/05-cut-field.svg` and `puzzle.glb` come from the Figma files and the Drive working folder. They stay private in `runs/sound-in-pieces/` (or `SIP_SRC`); rebuild from them only when they change:

```
python images.py   # renders -> public/img, images.json; film grain tile
python pieces.py   # cut field -> public/data/pieces.json
python icons.py    # piece 093 -> public/icons, public/splash, splash-links.html
npm run model      # puzzle.glb -> public/models/puzzle.js, its print -> public/img/print-1600.webp
```

After regenerating any private-source assets, run `python build.py` again to refresh the service worker fingerprint. The historical image catalog includes retired render families; only assets referenced by the current public pages are required to rebuild the site.

## Validation

From this directory:

```
python -m unittest discover -s . -p 'test_*.py'
node --test test_service_worker.mjs
python build.py --check
```

The Python tests require NumPy 1.26.4 for decoder validation. Use `python pathnet_export.py --check` to verify the exact committed browser decoder and its actual float16 weights against the full source decoder on 67 deterministic latent samples. The repository's Studio validation workflow also installs locked npm dependencies and verifies that rebuilding the hero does not change its committed JavaScript bundle. These are offline static and simulated service-worker tests, not an end-to-end browser or deployment test.

The live cut follows the three-stage Seed 22 sequence on the homepage. It uses the designer's PathNet model to generate silhouettes, pack them and trace shared seams. Tap for a new layout or drag sideways to reshape the cut.

`build.py` reads the upper melody track from `public/media/melody.mid` and embeds its pitches and velocities in the page. Taps on the live cut, 3D board, featured piece, cut field, and atlas advance the same melody one chord at a time. It loops after the last chord.
