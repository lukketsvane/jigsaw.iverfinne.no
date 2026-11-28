# Nordic Helleristninger — Scientific Archive, Dual-Trace QA & 750-Piece Production Consolidation

Self-contained repository hub for the Nordic rock-art (*helleristninger* / *hällristningar*) archival foundation, multi-layer SVG scientific record, independent dual-trace quality assurance, reproducible statistical analysis, interactive explorer/atlas, Hugging Face dataset, and the 750-piece laser-cut birch wooden jigsaw edition (`v2026.W48`).

## Highlights (Wave 2 — Release `v2026.W48`)

- **Archival Sources (`sources/`):** `7,007` unique SHA-256-verified archival records across 18 manifests (`5,302` traceable non-paint plates accepted; `512` `painted_photo` quarantined; `1,193` `photo_other` excluded; `0` duplicate SHA-256).
- **Scientific Record (`scientific_record/`):** `26,260` traced rock-art figures & multi-layer SVGs (`#figures` closed path, `#cup_marks`, `#cracks`, `#uncertain` dashed), `25,078` (`95.5%`) verified `EPSG:4326` coordinates, `24,951` (`95.0%`) Askeladden / RAÄ FMIS IDs, `26,137` (`99.53%`) numerically dated (`9000 BCE – 500 CE`), `0` fabricated scale bars (`26,260` honestly flagged `scale_calibrated: false`).
- **Dual-Trace QA (`qa/`):** `1,314` (`5.00%`) stratified independent Method A vs. Method B traces (`mean IoU = 0.5599`, `median IoU = 0.5868`, `1,227` disagreements logged, `1,314` overlay PNGs).
- **Scientific Findings (`science/`):** Non-parametric morphometrics (`veideristninger` vs. `jordbruksristninger`), regional diversity (`Alta`, `Østfold`, `Bohuslän/Tanum`, `Nämforsen`, `Vingen`, `Trøndelag`), chronological & latitudinal gradients (`ρ = -0.723`), and 5 publication-grade PNG/SVG figures.
- **750-Piece Jigsaw & Commercial Pack (`puzzle_750/`, `commercial_pack/`, `docs/`):** `970.65 × 680.4 mm` organic board, `750` all-figurative pieces (`0` filler, `0` Alta NC-SA), `lock_margin_mm = 3.42 mm`, `worst_tip_loss_mm = 5.93 mm`, `mean IoU = 0.7209`, `6` full-scale `1:1 mm` seam samples, and `750`-row rights inventory (`639` Non-SA + `111` Unimus `CC BY-SA 4.0`, **NOT CLEARED FOR SALE**).

## Directory Layout

| Path | Role |
|---|---|
| `sources/` | 16 SHA-256-verified archival manifests (`shfa_full`, `raa_fornsok_ksamsok`, `askeladden_kulturminnesok`, `unimus_full`, `alta_full`, `wikimedia_full`, `nordic_neighbours`, etc.) with `painted_photo` quarantine |
| `metadata/` | `site_gazetteer.json`, `literature.json`, `chronology.py`, `chronology_bibliography.json`, crawl summaries |
| `taxonomy.json` | Hierarchical Nordic rock-art motif taxonomy (`v2.0.0`) with period & SVG layer metadata |
| `pipeline_science/` | Multi-layer SVG tracing pipeline, dual-trace QA harness, and unit tests |
| `scientific_record/` | `26,260` multi-layer SVGs (`svg/*.svg`), `figures.jsonl`, `figures.csv`, `schema.json` |
| `qa/` | Stratified `5.00%` dual-trace QA (`dual_trace_report.json`, `dual_trace_report.md`, `dual_trace_disagreements.jsonl`, `overlays/`) |
| `science/` | Reproducible analysis (`analyze_corpus.py`, `plots.py`), `findings_v2026.W48.md`, `findings_metrics.json`, `figures/fig1..fig5.png` |
| `dataset/` | Hugging Face & Frictionless Parquet/GeoJSON/JSONL open dataset & validation suite |
| `explorer/` & `atlas/` | Interactive web map + 9000 BCE–500 CE year-slider + SVG layer explorer & mobile atlas |
| `puzzle_750/` | 750-piece all-figurative jigsaw production run (`cut.svg`, audits, provenance, piece SVGs) |
| `commercial_pack/` | `1:1 mm` calibration coupon SVG + preview + 6 high-stress seam sample SVGs |
| `docs/` | `selected-750-catalog.json`, `rights-inventory.{csv,json,md}`, `archive-inquiry-drafts.md`, `packaging-alignment.md`, safety review |
| `jigsaw_corpus/` | Consolidated `256×256` masks, SDFs, normalized 100 mm SVGs, legacy jigsaw pipeline, and `sitemap.py` |
| `figma_sync/` | Idempotent Figma Plugin API scripts and rendered verification screenshots |
| `releases/v2026.W48/` | Frozen weekly release snapshot with `RELEASE_MANIFEST.json` (SHA-256), `CITATION.cff`, `datapackage.json`, `CHANGELOG.md` |

## Reproducing Findings, Release & Verification

```powershell
# Re-run scientific analysis (produces findings_v2026.W48.md, findings_metrics.json, figures/fig1..fig5.png)
.venv\Scripts\python.exe helleristninger/science/analyze_corpus.py

# Inventory canonical directories and verify the frozen v2026.W48 release (read-only by default)
.venv\Scripts\python.exe helleristninger/consolidate.py --stage all

# Run full pytest suite across 750-piece puzzle, commercial pack, jigsaw pipeline, science pipeline, and chronology
.venv\Scripts\python.exe -m pytest tests/test_heller_750.py tests/test_commercial_pack.py helleristninger/jigsaw_corpus/pipeline/test_pipeline.py helleristninger/pipeline_science/test_science_pipeline.py helleristninger/metadata/test_chronology.py
```

## GIF frame export

The Figma collection contains 4,005 distinct primary entries (1,446 original silhouettes plus 2,559 verified Wave A/B entries). The supplementary tier collections repeat 1,484 of those original source paths, giving 5,489 total placements. The exporter renders each primary silhouette once, preserving its SVG path and winding rule, aspect ratio, and provenance. Restore the private processed corpus first (see [Shadow migration](../SHADOW_PC.md)).

```powershell
.\.venv\Scripts\python.exe scripts/export_helleristninger_gif_frames.py --output runs/helleristninger-gif-frames --size 512 --ink '#111111'
```

Use `--ink '#FFFFFF'` for white silhouettes. The output contains flat transparent PNG frames, a matching `svg/` directory, `primary_order.txt`, `all_placements_order.txt`, and CSV/JSON manifests. There is no interpolation or synthetic transition generation. The command refuses to overwrite an existing export; it preserves partial output if interrupted. An optional `--live-inventory-dir` supplies a previously recorded Figma inventory for the original figures and tier placements. License metadata is retained; check rights before distributing any GIF.

## Legal & Ethical Hygiene

- **No Tracing of Modern Paint:** All `512` `painted_photo` records are quarantined and strictly excluded from `scientific_record/`.
- **No Fabricated Scale or Coordinates:** Uncalibrated archival plates retain `scale_calibrated: false`; unverified coordinates remain `null` with explicit reason.
- **Commercial Production Separation:** All 750 jigsaw pieces carry `commercial_ok: true` (`0` Alta `CC BY-NC-SA` pieces, `0` synthetic/VAE shapes, `0` unknown creators). Commercial sale remains `NOT CLEARED FOR SALE` pending institutional review of `111` Unimus `CC BY-SA 4.0` slots and 20th-century PD-term confirmation.
