# Independent Dual-Trace QA Report

- **Corpus figures**: 26260
- **Dual-traced sample**: 1314 (5.00%, >=5% gate: PASS)
- **Method A**: `sauvola_local_gradient_contour`
- **Method B**: `otsu_multiscale_morph_marching_squares` (independent raw-crop re-trace, zero shared masks)
- **Mean Polygon IoU**: 0.5599 | **Median IoU**: 0.5868 | **Min IoU**: 0.0000
- **Mean Boundary Distance**: 17.497 px | **Mean Hausdorff**: 114.720 px
- **Mean |Area Δ|**: 79.79% | **Topology Agreement**: 239/1314 (18.2%)
- **Disagreements Logged**: 1227 (see `dual_trace_disagreements.jsonl`)

## Stratified Breakdown by Core Region

| Core Region | Dual-Traced | Mean IoU | Median IoU | Min IoU | Topo Agree | Disagreements |
|---|---:|---:|---:|---:|---:|---:|
| alta | 113 | 0.6635 | 0.7288 | 0.0000 | 18.6% | 109 |
| bohuslan_tanum | 745 | 0.5643 | 0.5823 | 0.0000 | 19.2% | 673 |
| namforsen | 33 | 0.3205 | 0.2862 | 0.0012 | 3.0% | 32 |
| ostfold | 59 | 0.6173 | 0.6543 | 0.0404 | 13.6% | 55 |
| other | 228 | 0.4578 | 0.4485 | 0.0000 | 10.5% | 227 |
| trondelag | 24 | 0.5478 | 0.5844 | 0.1717 | 8.3% | 24 |
| vingen | 112 | 0.6772 | 0.7156 | 0.0000 | 35.7% | 107 |

## Disagreement Breakdown

- Severity counts: `{'moderate': 380, 'major': 775, 'minor': 72}`
- Cause categories: `{'internal_hole_threshold_sensitivity': 134, 'component_split_or_crop_neighbor_fragment': 940, 'stroke_thickness_or_threshold_shift': 52, 'boundary_quantization_or_weathered_edge': 100, 'extraction_failure': 1}`
