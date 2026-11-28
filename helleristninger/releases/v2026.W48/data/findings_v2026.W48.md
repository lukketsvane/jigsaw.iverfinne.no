# Nordic Helleristninger Corpus — Scientific Findings Report (v2026.W48)

**Generated:** 2026-11-28T16:55:30Z  
**Corpus Release:** `v2026.W48` (`N = 26260` verified carved figures; `painted_photo` strictly excluded)  
**Random Seed:** `42` (`n_boot = 2000`) · **Environment:** Python `3.11.9`, SciPy `1.17.0`, NumPy `1.26.4`

---

## 1. Corpus Overview & Archival Coverage

| Metric | Value | Notes |
|---|---:|---|
| Total traced figures | **26260** | Carved documentation only (`bw_tracing`, `svg_vector`, `rubbing_frottage`, `rti_3d`) |
| Scale-calibrated figures (mm) | **0** (0.0%) | Verified physical scale bar (`scale_calibrated: true`) |
| Uncalibrated figures (px space) | **26260** (100.0%) | Flagged `scale_calibrated: false`; no fabricated mm scale |
| Verified EPSG:4326 coordinates | **25078** (95.5%) | Site/panel-level geospatial linkage |
| Verified Askeladden / RAÄ FMIS ID | **24951** (95.0%) | Heritage register linkage |
| Commercial-eligible records | **24366** (92.8%) | Scientific corpus retains NC-SA (`CC BY-NC-SA`) for scholarship; puzzle excludes NC-SA |

### Regional & Chronological Distribution

| Region | Total | Stone Age (`veideristninger`) | Bronze Age (`jordbruksristninger`) | Mixed | Unknown |
|---|---:|---:|---:|---:|---:|
| Alta | **2252** | 2211 | 0 | 41 | 0 |
| Østfold | **1181** | 0 | 1181 | 0 | 0 |
| Bohuslän/Tanum | **14894** | 266 | 14628 | 0 | 0 |
| Nämforsen | **651** | 644 | 7 | 0 | 0 |
| Vingen | **2241** | 1794 | 0 | 325 | 122 |
| Trøndelag | **487** | 74 | 250 | 163 | 0 |
| Other Nordic | **4554** | 1189 | 3194 | 131 | 40 |

![Corpus Overview](figures/fig1_corpus_regions_periods.png)

---

## 2. Morphometric Comparison: Stone Age (*Veideristninger*) vs. Bronze Age (*Jordbruksristninger*)

Non-parametric two-sided Mann-Whitney *U* tests compare Stone Age hunter-gatherer carvings (`stone_age_hunter`) against Bronze Age agrarian carvings (`bronze_age_agrarian`). Effect sizes report both rank-biserial correlation ($r_{rb} = 2U/(n_1 n_2) - 1$) and exact Cliff's $\delta$ ($P(X_{\text{stone}} > X_{\text{bronze}}) - P(X_{\text{stone}} < X_{\text{bronze}})$) with 2000-replicate percentile 95% bootstrap confidence intervals (seed `42`). Multiplicity is controlled via Benjamini-Hochberg False Discovery Rate ($q$-value).

| Metric | Calibrated Only? | Stone Age $n$ / Median [IQR] | Bronze Age $n$ / Median [IQR] | Mann-Whitney $U$ | $p$-value | BH $q$-value | Cliff's $\delta$ [95% CI] | Magnitude | Med. Diff [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Calibrated Area (mm²) | Yes | 0 / n/a | 0 / n/a | n/a | n/a | n/a | n/a | insufficient n | n/a |
| Calibrated Width (mm) | Yes | 0 / n/a | 0 / n/a | n/a | n/a | n/a | n/a | insufficient n | n/a |
| Calibrated Height (mm) | Yes | 0 / n/a | 0 / n/a | n/a | n/a | n/a | n/a | insufficient n | n/a |
| Calibrated Perimeter (mm) | Yes | 0 / n/a | 0 / n/a | n/a | n/a | n/a | n/a | insufficient n | n/a |
| Aspect Ratio (L/W) | No | 6178 / 1.25 [0.80, 2.00] | 19260 / 1.40 [0.83, 2.38] | 55584462 | 7.00e-15 | **4.90e-14** | -0.066 [-0.082, -0.049] | negligible | -0.16 [-0.19, -0.13] |
| Compactness (4πA/P²) | No | 6178 / 0.05 [0.02, 0.09] | 19260 / 0.04 [0.02, 0.09] | 62675232 | 2.39e-10 | **5.58e-10** | +0.053 [+0.037, +0.070] | negligible | +0.00 [+0.00, +0.01] |
| Convex Solidity (A/A_hull) | No | 6178 / 0.28 [0.19, 0.41] | 19260 / 0.29 [0.19, 0.42] | 58870949 | 0.2147 | **0.2147** | -0.010 [-0.027, +0.005] | negligible | -0.01 [-0.01, -0.00] |
| Shape Complexity (P/√A) | No | 6178 / 16.48 [11.67, 23.86] | 19260 / 17.35 [11.71, 25.78] | 56312682 | 2.38e-10 | **5.58e-10** | -0.053 [-0.069, -0.038] | negligible | -0.87 [-1.26, -0.55] |
| Contour Vertex Count | No | 6178 / 99.00 [58.00, 196.00] | 19260 / 105.00 [59.00, 201.00] | 57674476 | 0.0003 | **0.0005** | -0.031 [-0.046, -0.014] | negligible | -6.00 [-9.00, -3.00] |
| Internal Hole Count | No | 6178 / 1.00 [0.00, 3.00] | 19260 / 1.00 [0.00, 3.00] | 58462890 | 0.0324 | **0.0454** | -0.017 [-0.034, -0.002] | negligible | +0.00 [+0.00, +0.00] |
| Associated Cup Marks | No | 6178 / 1.00 [0.00, 3.00] | 19260 / 0.00 [0.00, 3.00] | 60216354 | 0.1227 | **0.1431** | +0.012 [-0.003, +0.026] | negligible | +1.00 [+1.00, +1.00] |

![Morphometric Comparison](figures/fig2_morphometrics_veide_vs_jordbruk.png)

---

## 3. Regional Iconographic Diversity & Beta-Diversity

### Alpha Diversity Across Regions (Motif Class Level)

| Region | $n$ | Richness ($S$) | Shannon $H'$ (nats) | Effective Classes ($e^{H'}$) | Pielou Evenness ($J'$) | Simpson ($1 - D$) | Top Motif Classes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alta | 2252 | 6 | 0.482 | 1.62 | 0.269 | 0.208 | `unclassified_motif` (1997), `anthropomorph` (152), `bronze_age_ship` (42) |
| Østfold | 1181 | 6 | 0.529 | 1.70 | 0.295 | 0.232 | `unclassified_motif` (1031), `bronze_age_ship` (82), `anthropomorph` (35) |
| Bohuslän/Tanum | 14894 | 15 | 1.155 | 3.17 | 0.427 | 0.607 | `unclassified_motif` (7644), `bronze_age_ship` (5154), `anthropomorph` (1492) |
| Nämforsen | 651 | 8 | 1.488 | 4.43 | 0.716 | 0.687 | `unclassified_motif` (330), `elk_moose` (99), `bronze_age_ship` (85) |
| Vingen | 2241 | 6 | 0.772 | 2.16 | 0.431 | 0.457 | `quadruped_other` (1532), `unclassified_motif` (609), `anthropomorph` (89) |
| Trøndelag | 487 | 10 | 1.093 | 2.98 | 0.475 | 0.490 | `unclassified_motif` (338), `elk_moose` (72), `stone_age_boat` (29) |

**Region × Motif Family Contingency Test:** $\chi^2(20) = 14135.19$, $p = 0.00e+00$, Cramér's $V = 0.403$.

### Pairwise Jaccard Distance Matrix ($1 - J$, Presence-Absence)

| Region | Alta | Østfold | Bohuslän/Tanum | Nämforsen | Vingen | Trøndelag |
|---|---:|---:|---:|---:|---:|---:|
| Alta | 0.000 | 0.500 | 0.765 | 0.600 | 0.667 | 0.400 |
| Østfold | 0.500 | 0.000 | 0.688 | 0.727 | 0.667 | 0.667 |
| Bohuslän/Tanum | 0.765 | 0.688 | 0.000 | 0.722 | 0.688 | 0.750 |
| Nämforsen | 0.600 | 0.727 | 0.722 | 0.000 | 0.444 | 0.364 |
| Vingen | 0.667 | 0.667 | 0.688 | 0.444 | 0.000 | 0.545 |
| Trøndelag | 0.400 | 0.667 | 0.750 | 0.364 | 0.545 | 0.000 |

### Pairwise Bray-Curtis Dissimilarity Matrix (Relative Motif-Class Abundances)

| Region | Alta | Østfold | Bohuslän/Tanum | Nämforsen | Vingen | Trøndelag |
|---|---:|---:|---:|---:|---:|---:|
| Alta | 0.000 | 0.068 | 0.397 | 0.407 | 0.685 | 0.275 |
| Østfold | 0.068 | 0.000 | 0.383 | 0.394 | 0.695 | 0.292 |
| Bohuslän/Tanum | 0.397 | 0.383 | 0.000 | 0.294 | 0.679 | 0.463 |
| Nämforsen | 0.407 | 0.394 | 0.294 | 0.000 | 0.680 | 0.243 |
| Vingen | 0.685 | 0.695 | 0.679 | 0.680 | 0.000 | 0.719 |
| Trøndelag | 0.275 | 0.292 | 0.463 | 0.243 | 0.719 | 0.000 |

![Regional Iconography](figures/fig3_regional_iconography_heatmap.png)

---

## 4. Dual-Trace Measurement Reliability (QA Audit)

- **Stratified QA Sample:** `1314` figures (`5.00%` of corpus; target $\ge 5.0\%$)
- **Overall Polygon IoU:** mean = `0.5599`, median = `0.5868` (IQR `0.3514`–`0.7888`, min `0.0000`, max `0.9896`)
- **Logged Disagreements:** `1227` entries in `helleristninger/qa/dual_trace_disagreements.jsonl`

### By Source Archive

| Stratum | $n$ | Mean IoU | Median IoU | IQR (Q25–Q75) | Min IoU | Mean Boundary Dist |
|---|---:|---:|---:|---|---:|---:|
| shfa | 1037 | 0.5402 | 0.5501 | 0.316–0.785 | 0.0000 | 18.759 |
| unimus | 122 | 0.6343 | 0.6668 | 0.534–0.789 | 0.0000 | 10.631 |
| altarockart | 99 | 0.7019 | 0.7589 | 0.621–0.829 | 0.0000 | 5.679 |
| wikimedia | 26 | 0.5622 | 0.6316 | 0.481–0.664 | 0.1506 | 6.434 |
| digitaltmuseum | 20 | 0.5054 | 0.5477 | 0.362–0.631 | 0.0000 | 7.815 |
| ksamsok | 7 | 0.2621 | 0.1323 | 0.008–0.550 | 0.0011 | 191.116 |
| europeana | 2 | 0.5931 | 0.5931 | 0.521–0.665 | 0.4486 | 7.117 |
| museovirasto_europeana | 1 | 0.9466 | 0.9466 | 0.947–0.947 | 0.9466 | 2.728 |

### By Motif Family

| Stratum | $n$ | Mean IoU | Median IoU | IQR (Q25–Q75) | Min IoU | Mean Boundary Dist |
|---|---:|---:|---:|---|---:|---:|
| scene_or_unclassified | 729 | 0.5769 | 0.6079 | 0.379–0.796 | 0.0000 | 18.090 |
| vessel | 336 | 0.5223 | 0.5354 | 0.310–0.707 | 0.0000 | 19.239 |
| animal | 111 | 0.6191 | 0.6865 | 0.352–0.874 | 0.0012 | 13.899 |
| human | 100 | 0.5285 | 0.5719 | 0.296–0.806 | 0.0000 | 13.415 |
| symbol | 38 | 0.4765 | 0.4802 | 0.280–0.587 | 0.0123 | 11.970 |

### By Geometric Complexity ($P / \sqrt{A}$)

| Stratum | $n$ | Mean IoU | Median IoU | IQR (Q25–Q75) | Min IoU | Mean Boundary Dist |
|---|---:|---:|---:|---|---:|---:|
| high (P/√A > 22.80) | 438 | 0.4412 | 0.4318 | 0.266–0.625 | 0.0000 | 32.150 |
| low (P/√A ≤ 13.61) | 438 | 0.6930 | 0.7707 | 0.540–0.894 | 0.0000 | 7.568 |
| medium (13.61 < P/√A ≤ 22.80) | 438 | 0.5455 | 0.5767 | 0.344–0.757 | 0.0000 | 12.773 |

### By Chronological Period

| Stratum | $n$ | Mean IoU | Median IoU | IQR (Q25–Q75) | Min IoU | Mean Boundary Dist |
|---|---:|---:|---:|---|---:|---:|
| bronze_age_agrarian | 954 | 0.5457 | 0.5635 | 0.338–0.775 | 0.0000 | 19.683 |
| stone_age_hunter | 323 | 0.5904 | 0.6547 | 0.386–0.811 | 0.0000 | 11.390 |
| mixed | 33 | 0.6601 | 0.6377 | 0.493–0.936 | 0.1070 | 13.046 |
| unknown | 4 | 0.6525 | 0.5745 | 0.562–0.665 | 0.5608 | 25.938 |

**Kruskal-Wallis Tests Across Reliability Strata:**
- `archive` (6 strata with $n \ge 3$): $H = 51.193$, $p = 7.90e-10$
- `family` (5 strata with $n \ge 3$): $H = 24.461$, $p = 6.45e-05$
- `complexity` (3 strata with $n \ge 3$): $H = 218.211$, $p = 4.13e-48$
- `period` (4 strata with $n \ge 3$): $H = 13.932$, $p = 0.0030$

![Dual-Trace Reliability](figures/fig4_dual_trace_reliability.png)

---

## 5. Chronological Trajectories (9000 BCE – 500 CE) & Geospatial Gradients

- **Numerically Dated Figures:** `25813` / `26260` (`98.3%`)
- **Geolocated (EPSG:4326) Figures:** `25078` / `26260` (`95.5%`)
- **Spatial Extent:** Latitude `55.09°N`–`70.14°N` (median `58.68°N`), Longitude `5.27°E`–`23.49°E` (median `11.38°E`)
- **North–South Chronological Gradient (Latitude vs. Midpoint Year):** Spearman $\rho = -0.661$ ($n = 24704$, $p = 0.00e+00$)

| Chronological Bin | $n$ | Animal | Vessel | Human | Symbol | Scene/Uncl. | Med. $P/\sqrt{A}$ | Med. Elev. (m a.s.l.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 9000–5000 BCE | 25 | 0 | 0 | 0 | 0 | 25 | 49.97 | 70.0 |
| 5000–3500 BCE | 2602 | 1384 | 54 | 78 | 9 | 1077 | 16.07 | 15.0 |
| 3500–2000 BCE | 3094 | 425 | 208 | 186 | 35 | 2240 | 16.12 | 17.5 |
| 2000–1100 BCE | 1398 | 151 | 396 | 83 | 127 | 641 | 18.30 | 12.0 |
| 1100–500 BCE | 18694 | 109 | 6268 | 1834 | 532 | 9951 | 17.35 | 13.0 |

**Temporal Spearman Correlations (Date Midpoint Year vs. Morphology):**
- Aspect Ratio: $\rho = +0.041$ ($n = 25813$, $p = 5.46e-11$)
- Compactness: $\rho = -0.034$ ($n = 25813$, $p = 7.03e-08$)
- Convex Solidity: $\rho = +0.017$ ($n = 25813$, $p = 0.0077$)
- Shape Complexity (P/√A): $\rho = +0.034$ ($n = 25813$, $p = 7.03e-08$)
- Associated Cup Marks: $\rho = -0.031$ ($n = 25813$, $p = 6.97e-07$)

![Chronological and Geospatial](figures/fig5_chronology_geospatial.png)

---

## 6. Methodology, Reproducibility & Honest Limitations

### Reproducibility
```powershell
.venv\Scripts\python.exe helleristninger/science/analyze_corpus.py
```
- Reads `helleristninger/scientific_record/figures.jsonl`, `helleristninger/scientific_record/svg/*.svg`, `helleristninger/qa/dual_trace_report.json`, and `helleristninger/qa/dual_trace_disagreements.jsonl`.
- Deterministic seed (`42`) for bootstrap confidence intervals (`2000` resamples).

### Explicit Methodological Limitations
1. **Archive Sampling Bias:** Corpus density reflects open digital archive availability (e.g., high SHFA Bohuslän/Tanum representation relative to Nämforsen or Østfold), not true prehistoric carving density.
2. **Scale Calibration Coverage:** Only `0/26260` (`0.0%`) figures possess verified archival scale bars (`scale_calibrated: true`). Uncalibrated archival plates remain strictly in pixel space and are excluded from physical `mm` / `mm²` morphometrics.
3. **Chronological & Taxonomic Attribution:** Period tags inherit site/panel provenance and heuristic motif-class priors; undated or `mixed` panels are excluded from the strict Stone Age vs. Bronze Age hypothesis tests.
4. **Painted Documentation Quarantine:** All `painted_photo` records are excluded prior to scientific tracing because modern conservation paint reflects curatorial interpretation rather than primary pecked groove boundaries.
5. **Licensing Stratification:** Non-commercial records (`CC BY-NC-SA`, Alta Museum) are retained here solely for open scholarship and strictly excluded from all 750-piece commercial production artifacts (`commercial_ok: true`).
