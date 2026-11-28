# Changelog — Release v2026.W48

## [v2026.W48] — 2026-11-28

### Added & Updated (Waves 1 & 2)
- **Full Nordic Archival Crawl & Gazetteer (`helleristninger/sources/`, `metadata/`):**
  - Expanded to `4,882` unique SHA-256-verified archival records across 16 manifests covering Norway (Askeladden/Kulturminnesøk, Unimus, Alta, DigitaltMuseum), Sweden (SHFA, RAÄ/Fornsök/K-samsök, DigitaltMuseum SE), Denmark (KUAS, Nationalmuseet), Finland (Museovirasto/Europeana), and Wikimedia Commons (`3,177` traceable plates; `512` `painted_photo` quarantined; `1,193` `photo_other` excluded).
  - Chronology engine (`chronology.py` + `chronology_bibliography.json`, `5/5` pytest pass) distinguishing radiocarbon 14C (Vingen, Kivik) from shoreline displacement (Alta, Bohuslän, Østfold, Trøndelag, Nämforsen) and metalwork typology.
- **True-Scale Multi-Layer SVG Tracing (`helleristninger/scientific_record/`):**
  - `17,530` multi-layer SVGs (`#figures` closed path, `#cup_marks`, `#cracks`, `#uncertain` dashed), `16,428` (`93.7%`) verified `EPSG:4326` coordinates, `16,306` (`93.0%`) Askeladden / RAÄ FMIS IDs, `17,504` (`99.9%`) numerically dated, and `0` fabricated scale bars (`scale_calibrated: false`).
- **Independent Dual-Trace QA (`helleristninger/qa/`):**
  - `878` (`5.01%`) stratified independent Method A vs. Method B dual traces (`mean IoU = 0.5281`, `median IoU = 0.5276`), `852` disagreements logged in `dual_trace_disagreements.jsonl`, and `878` overlay PNGs.
- **Reproducible Scientific Findings (`helleristninger/science/`):**
  - Non-parametric morphometric comparison (`veideristninger` `n=5,821` vs. `jordbruksristninger` `n=11,466` with Mann-Whitney *U*, Cliff's $\delta$, 95% bootstrap CIs, BH-FDR correction), regional diversity (`Alta`, `Østfold`, `Bohuslän/Tanum`, `Nämforsen`, `Vingen`, `Trøndelag`), dual-trace reliability stratification, chronological/geospatial gradient analysis (`9000 BCE – 500 CE`, latitude vs. date Spearman $\rho = -0.723$), and 5 publication-grade PNG/SVG figures (`fig1..fig5`).
- **Single-Folder Consolidation & 750-Piece Jigsaw (`puzzle_750/`, `commercial_pack/`, `docs/`, `jigsaw_corpus/`):**
  - Physically consolidated `docs/helleristning-750/` -> `helleristninger/docs/` and `hellerisninger/` -> `helleristninger/jigsaw_corpus/` (with transparent path compatibility in `heller_jigsaw/data/corpus.py`), plus `puzzle_750/` (`970.65 × 680.4 mm`, `lock_margin_mm = 3.42 mm`, `worst_tip_loss_mm = 5.93 mm`, `mean IoU = 0.7209`) and `commercial_pack/` (`6` seam samples + calibration coupon).
