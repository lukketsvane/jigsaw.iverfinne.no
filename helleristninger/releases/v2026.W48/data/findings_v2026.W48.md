# Nordic Helleristninger Corpus — Scientific Findings Report (v2026.W48)

**Generated:** 2026-11-28T14:45:57Z  
**Corpus Release:** `v2026.W48` (`N = 17530` verified carved figures; `painted_photo` strictly excluded)  
**Random Seed:** `42` (`n_boot = 2000`) · **Environment:** Python `3.11.9`, SciPy `1.17.0`, NumPy `1.26.4`

---

## 1. Corpus Overview & Archival Coverage

| Metric | Value | Notes |
|---|---:|---|
| Total traced figures | **17530** | Carved documentation only (`bw_tracing`, `svg_vector`, `rubbing_frottage`, `rti_3d`) |
| Scale-calibrated figures (mm) | **0** (0.0%) | Verified physical scale bar (`scale_calibrated: true`) |
| Uncalibrated figures (px space) | **17530** (100.0%) | Flagged `scale_calibrated: false`; no fabricated mm scale |
| Verified EPSG:4326 coordinates | **16428** (93.7%) | Site/panel-level geospatial linkage |
| Verified Askeladden / RAÄ FMIS ID | **16306** (93.0%) | Heritage register linkage |
| Commercial-eligible records | **15765** (89.9%) | Scientific corpus retains NC-SA (`CC BY-NC-SA`) for scholarship; puzzle excludes NC-SA |

### Regional & Chronological Distribution

| Region | Total | Stone Age (`veideristninger`) | Bronze Age (`jordbruksristninger`) | Mixed | Unknown |
|---|---:|---:|---:|---:|---:|
| Alta | **2111** | 2070 | 0 | 41 | 0 |
| Østfold | **1181** | 0 | 1181 | 0 | 0 |
| Bohuslän/Tanum | **7077** | 153 | 6924 | 0 | 0 |
| Nämforsen | **651** | 644 | 7 | 0 | 0 |
| Vingen | **1794** | 1794 | 0 | 0 | 0 |
| Trøndelag | **487** | 74 | 250 | 163 | 0 |
| Other Nordic | **4229** | 1086 | 3104 | 13 | 26 |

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
| Aspect Ratio (L/W) | No | 5821 / 1.23 [0.79, 1.96] | 11466 / 1.29 [0.81, 2.10] | 32445311 | 0.0028 | **0.0028** | -0.028 [-0.047, -0.010] | negligible | -0.06 [-0.09, -0.03] |
| Compactness (4πA/P²) | No | 5821 / 0.05 [0.02, 0.09] | 11466 / 0.04 [0.02, 0.09] | 35057672 | 5.43e-08 | **7.60e-08** | +0.051 [+0.033, +0.069] | negligible | +0.00 [+0.00, +0.01] |
| Convex Solidity (A/A_hull) | No | 5821 / 0.29 [0.19, 0.41] | 11466 / 0.29 [0.20, 0.41] | 32385132 | 0.0015 | **0.0017** | -0.030 [-0.048, -0.010] | negligible | -0.01 [-0.02, -0.00] |
| Shape Complexity (P/√A) | No | 5821 / 16.40 [11.65, 23.69] | 11466 / 17.13 [12.09, 25.14] | 31685820 | 5.42e-08 | **7.60e-08** | -0.051 [-0.069, -0.032] | negligible | -0.74 [-1.09, -0.38] |
| Contour Vertex Count | No | 5821 / 100.00 [59.00, 201.00] | 11466 / 115.00 [67.00, 223.00] | 30513630 | 3.05e-20 | **1.07e-19** | -0.086 [-0.104, -0.067] | negligible | -15.00 [-18.00, -11.00] |
| Internal Hole Count | No | 5821 / 1.00 [0.00, 3.00] | 11466 / 1.00 [0.00, 4.00] | 31504030 | 4.17e-10 | **9.73e-10** | -0.056 [-0.074, -0.039] | negligible | +0.00 [+0.00, +0.00] |
| Associated Cup Marks | No | 5821 / 1.00 [0.00, 3.00] | 11466 / 1.00 [0.00, 6.00] | 28295604 | 1.14e-64 | **7.97e-64** | -0.152 [-0.168, -0.135] | small | +0.00 [+0.00, +0.00] |

![Morphometric Comparison](figures/fig2_morphometrics_veide_vs_jordbruk.png)

---

## 3. Regional Iconographic Diversity & Beta-Diversity

### Alpha Diversity Across Regions (Motif Class Level)

| Region | $n$ | Richness ($S$) | Shannon $H'$ (nats) | Effective Classes ($e^{H'}$) | Pielou Evenness ($J'$) | Simpson ($1 - D$) | Top Motif Classes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alta | 2111 | 6 | 0.506 | 1.66 | 0.282 | 0.221 | `unclassified_motif` (1856), `anthropomorph` (152), `bronze_age_ship` (42) |
| Østfold | 1181 | 6 | 0.529 | 1.70 | 0.295 | 0.232 | `unclassified_motif` (1031), `bronze_age_ship` (82), `anthropomorph` (35) |
| Bohuslän/Tanum | 7077 | 13 | 1.184 | 3.27 | 0.461 | 0.609 | `unclassified_motif` (3858), `bronze_age_ship` (1940), `anthropomorph` (956) |
| Nämforsen | 651 | 8 | 1.488 | 4.43 | 0.716 | 0.687 | `unclassified_motif` (330), `elk_moose` (99), `bronze_age_ship` (85) |
| Vingen | 1794 | 6 | 0.751 | 2.12 | 0.419 | 0.448 | `quadruped_other` (1240), `unclassified_motif` (487), `anthropomorph` (58) |
| Trøndelag | 487 | 10 | 1.093 | 2.98 | 0.475 | 0.490 | `unclassified_motif` (338), `elk_moose` (72), `stone_age_boat` (29) |

**Region × Motif Family Contingency Test:** $\chi^2(20) = 8964.52$, $p = 0.00e+00$, Cramér's $V = 0.410$.

### Pairwise Jaccard Distance Matrix ($1 - J$, Presence-Absence)

| Region | Alta | Østfold | Bohuslän/Tanum | Nämforsen | Vingen | Trøndelag |
|---|---:|---:|---:|---:|---:|---:|
| Alta | 0.000 | 0.500 | 0.733 | 0.600 | 0.667 | 0.400 |
| Østfold | 0.500 | 0.000 | 0.643 | 0.727 | 0.667 | 0.667 |
| Bohuslän/Tanum | 0.733 | 0.643 | 0.000 | 0.688 | 0.643 | 0.722 |
| Nämforsen | 0.600 | 0.727 | 0.688 | 0.000 | 0.444 | 0.364 |
| Vingen | 0.667 | 0.667 | 0.643 | 0.444 | 0.000 | 0.545 |
| Trøndelag | 0.400 | 0.667 | 0.722 | 0.364 | 0.545 | 0.000 |

### Pairwise Bray-Curtis Dissimilarity Matrix (Relative Motif-Class Abundances)

| Region | Alta | Østfold | Bohuslän/Tanum | Nämforsen | Vingen | Trøndelag |
|---|---:|---:|---:|---:|---:|---:|
| Alta | 0.000 | 0.066 | 0.359 | 0.404 | 0.693 | 0.274 |
| Østfold | 0.066 | 0.000 | 0.350 | 0.394 | 0.696 | 0.292 |
| Bohuslän/Tanum | 0.359 | 0.350 | 0.000 | 0.294 | 0.690 | 0.426 |
| Nämforsen | 0.404 | 0.394 | 0.294 | 0.000 | 0.687 | 0.243 |
| Vingen | 0.693 | 0.696 | 0.690 | 0.687 | 0.000 | 0.719 |
| Trøndelag | 0.274 | 0.292 | 0.426 | 0.243 | 0.719 | 0.000 |

![Regional Iconography](figures/fig3_regional_iconography_heatmap.png)

---

## 4. Dual-Trace Measurement Reliability (QA Audit)

- **Stratified QA Sample:** `878` figures (`5.01%` of corpus; target $\ge 5.0\%$)
- **Overall Polygon IoU:** mean = `0.5281`, median = `0.5276` (IQR `0.3101`–`0.7703`, min `0.0000`, max `0.9874`)
- **Logged Disagreements:** `852` entries in `helleristninger/qa/dual_trace_disagreements.jsonl`

### By Source Archive

| Stratum | $n$ | Mean IoU | Median IoU | IQR (Q25–Q75) | Min IoU | Mean Boundary Dist |
|---|---:|---:|---:|---|---:|---:|
| shfa | 643 | 0.4883 | 0.4652 | 0.274–0.706 | 0.0000 | 18.929 |
| unimus | 106 | 0.6480 | 0.7015 | 0.511–0.841 | 0.0000 | 13.144 |
| altarockart | 89 | 0.6697 | 0.7725 | 0.632–0.809 | 0.0000 | 7.684 |
| wikimedia | 19 | 0.6218 | 0.6129 | 0.557–0.709 | 0.3505 | 5.156 |
| digitaltmuseum | 11 | 0.3291 | 0.3137 | 0.189–0.509 | 0.0001 | 6.588 |
| ksamsok | 6 | 0.5446 | 0.5876 | 0.536–0.626 | 0.1763 | 173.498 |
| europeana | 3 | 0.6375 | 0.6859 | 0.567–0.732 | 0.4486 | 5.483 |
| kuas_europeana | 1 | 0.7756 | 0.7756 | 0.776–0.776 | 0.7756 | 19.827 |

### By Motif Family

| Stratum | $n$ | Mean IoU | Median IoU | IQR (Q25–Q75) | Min IoU | Mean Boundary Dist |
|---|---:|---:|---:|---|---:|---:|
| scene_or_unclassified | 488 | 0.5527 | 0.5509 | 0.352–0.788 | 0.0000 | 16.925 |
| vessel | 185 | 0.4765 | 0.4785 | 0.305–0.639 | 0.0000 | 20.260 |
| animal | 103 | 0.5640 | 0.6009 | 0.265–0.871 | 0.0251 | 17.121 |
| human | 77 | 0.4543 | 0.3878 | 0.256–0.646 | 0.0000 | 18.433 |
| symbol | 25 | 0.5090 | 0.4838 | 0.294–0.796 | 0.1361 | 12.247 |

### By Geometric Complexity ($P / \sqrt{A}$)

| Stratum | $n$ | Mean IoU | Median IoU | IQR (Q25–Q75) | Min IoU | Mean Boundary Dist |
|---|---:|---:|---:|---|---:|---:|
| high (P/√A > 21.52) | 293 | 0.4391 | 0.4073 | 0.240–0.651 | 0.0000 | 31.653 |
| low (P/√A ≤ 13.51) | 293 | 0.6605 | 0.7299 | 0.498–0.858 | 0.0000 | 7.927 |
| medium (13.51 < P/√A ≤ 21.52) | 292 | 0.4846 | 0.4704 | 0.289–0.684 | 0.0000 | 13.355 |

### By Chronological Period

| Stratum | $n$ | Mean IoU | Median IoU | IQR (Q25–Q75) | Min IoU | Mean Boundary Dist |
|---|---:|---:|---:|---|---:|---:|
| bronze_age_agrarian | 581 | 0.5070 | 0.5010 | 0.310–0.717 | 0.0000 | 19.014 |
| stone_age_hunter | 286 | 0.5737 | 0.6488 | 0.315–0.809 | 0.0000 | 15.020 |
| mixed | 11 | 0.4574 | 0.4681 | 0.287–0.668 | 0.1564 | 13.965 |

**Kruskal-Wallis Tests Across Reliability Strata:**
- `archive` (7 strata with $n \ge 3$): $H = 74.604$, $p = 4.63e-14$
- `family` (5 strata with $n \ge 3$): $H = 20.246$, $p = 0.0004$
- `complexity` (3 strata with $n \ge 3$): $H = 119.089$, $p = 1.38e-26$
- `period` (3 strata with $n \ge 3$): $H = 14.973$, $p = 0.0006$

![Dual-Trace Reliability](figures/fig4_dual_trace_reliability.png)

---

## 5. Chronological Trajectories (9000 BCE – 500 CE) & Geospatial Gradients

- **Numerically Dated Figures:** `17504` / `17530` (`99.9%`)
- **Geolocated (EPSG:4326) Figures:** `16428` / `17530` (`93.7%`)
- **Spatial Extent:** Latitude `55.09°N`–`70.14°N` (median `58.97°N`), Longitude `5.27°E`–`23.49°E` (median `11.45°E`)
- **North–South Chronological Gradient (Latitude vs. Midpoint Year):** Spearman $\rho = -0.723$ ($n = 16428$, $p = 0.00e+00$)

| Chronological Bin | $n$ | Animal | Vessel | Human | Symbol | Scene/Uncl. | Med. $P/\sqrt{A}$ | Med. Elev. (m a.s.l.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 9000–5000 BCE | 25 | 0 | 0 | 0 | 0 | 25 | 49.97 | 70.0 |
| 5000–3500 BCE | 2398 | 1280 | 54 | 68 | 7 | 989 | 15.89 | 15.0 |
| 3500–2000 BCE | 3003 | 425 | 208 | 186 | 35 | 2149 | 16.05 | 17.5 |
| 2000–1100 BCE | 1310 | 110 | 381 | 79 | 127 | 613 | 18.07 | 12.0 |
| 1100–500 BCE | 10768 | 39 | 2964 | 1216 | 399 | 6150 | 17.17 | 13.0 |

**Temporal Spearman Correlations (Date Midpoint Year vs. Morphology):**
- Aspect Ratio: $\rho = +0.010$ ($n = 17504$, $p = 0.2066$)
- Compactness: $\rho = -0.044$ ($n = 17504$, $p = 7.78e-09$)
- Convex Solidity: $\rho = +0.031$ ($n = 17504$, $p = 4.78e-05$)
- Shape Complexity (P/√A): $\rho = +0.044$ ($n = 17504$, $p = 7.75e-09$)
- Associated Cup Marks: $\rho = +0.121$ ($n = 17504$, $p = 4.76e-58$)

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
2. **Scale Calibration Coverage:** Only `0/17530` (`0.0%`) figures possess verified archival scale bars (`scale_calibrated: true`). Uncalibrated archival plates remain strictly in pixel space and are excluded from physical `mm` / `mm²` morphometrics.
3. **Chronological & Taxonomic Attribution:** Period tags inherit site/panel provenance and heuristic motif-class priors; undated or `mixed` panels are excluded from the strict Stone Age vs. Bronze Age hypothesis tests.
4. **Painted Documentation Quarantine:** All `painted_photo` records are excluded prior to scientific tracing because modern conservation paint reflects curatorial interpretation rather than primary pecked groove boundaries.
5. **Licensing Stratification:** Non-commercial records (`CC BY-NC-SA`, Alta Museum) are retained here solely for open scholarship and strictly excluded from all 750-piece commercial production artifacts (`commercial_ok: true`).
