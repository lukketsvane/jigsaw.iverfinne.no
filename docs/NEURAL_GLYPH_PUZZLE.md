# Neural glyph puzzle maker

A private research prototype based on the corrected display SVG collection.
The default references are the two exact figures from the preceding archive
investigation: `hr_2807a9ef937b_011` (Cassikityn River, Guyana) and
`hr_c71c550ba977_007` (Hjemmeluft, Alta). The Guyana source is not Nordic,
and the archival shapes do not prove a genital or human identification.

## Run

From the repository root, with the project's Python/PyTorch environment:

```powershell
python scripts/neural_glyph_puzzle.py train --out runs/neural-glyphs-model-v1 --epochs 24
python scripts/neural_glyph_studio.py --model runs/neural-glyphs-model-v1
```

Open http://127.0.0.1:8765/ on the same computer. Choose reference IDs, original
archive figures or learned variants, piece count, and seed. Each build gets a
new run folder. The app binds only to localhost and does not upload data.

CLI alternative:

```powershell
python scripts/neural_glyph_puzzle.py build --model runs/neural-glyphs-model-v1 --out runs/my-archive-puzzle --pieces 16 --mode archive --seed 42
python scripts/neural_glyph_puzzle.py build --model runs/neural-glyphs-model-v1 --out runs/my-latent-puzzle --pieces 16 --mode latent --seed 43
```

Use repeated `--reference FIGURE_ID` flags to change the two default references.
Exit code 2 indicates the prototype was saved but some preflight checks failed.
No build claims manufacturing approval.

## Architecture and measured first run

- Manifest and SHA-256 checked display SVGs. Six entries marked for printed
  annotation review were excluded (3,999 used).
- A denoising autoencoder with a 32-dimensional bottleneck learns 48 x 48 masks.
  The training split keeps source IDs and exact/mirrored normalized masks
  together. 3,276 training and 723 validation examples; 24 epochs on a GTX
  1070. Best validation mean mask IoU 0.475, median 0.465. This is a preliminary
  model, not a high-fidelity free-generation network.
- Archive mode preserves the source masks as targets and combines neural
  similarity with spatial mask similarity; human-labelled neighbors are
  selected from distinct source documents. The default references are retained.
- Latent mode proposes a bounded neural displacement of the original high-
  resolution signed-distance field, rather than using a blurry free decoder
  output. It rejects topology changes, excessive deviations and identical
  proposals. Generated shapes are labeled synthetic and never added to the
  archaeological dataset.
- Existing GPU packing and Eikonal partition engine creates shared cut edges.
  Hole filling and disconnected-component removal are explicit cut-core
  transformations, not corrections to source art. Repair uses original geometry
  checks, 3 mm neck and 0.05 mm segment thresholds.
- Independent SVG re-import checks piece count, coverage and duplicate cuts.
  Thin-tip loss is also measured at 0.25 mm kerf against a 6 mm limit.

The two refined 16-piece prototypes independently re-imported as 16 faces
each, with no duplicate cuts and zero reported overlap. The archive board
passed all 13 standard geometry gates, but one tip measured 6.53 mm.
The latent board failed neck-thickness and thin-tip checks (worst tip
6.13 mm). Neither is production-approved. The original targets, assembly
preview, comparison, cut SVG, closed pieces, provenance and audit JSON stay in
the ignored run directories. Training weights and data are not committed.

Mixed rights apply, including non-commercial Alta material. This prototype
is private research only; do not distribute the weights or artwork as a
commercial release without rights review.

```powershell
python scripts/run_tests.py -q tests/test_neural_glyph_puzzle.py
```
