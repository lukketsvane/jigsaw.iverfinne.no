# Independent Dual-Trace QA Report

- **Corpus figures**: 17530
- **Dual-traced sample**: 878 (5.01%, >=5% gate: PASS)
- **Method A**: `sauvola_local_gradient_contour`
- **Method B**: `otsu_multiscale_morph_marching_squares` (independent raw-crop re-trace, zero shared masks)
- **Mean Polygon IoU**: 0.5281 | **Median IoU**: 0.5276 | **Min IoU**: 0.0000
- **Mean Boundary Distance**: 17.650 px | **Mean Hausdorff**: 126.553 px
- **Mean |Area Δ|**: 122.94% | **Topology Agreement**: 126/878 (14.3%)
- **Disagreements Logged**: 852 (see `dual_trace_disagreements.jsonl`)

## Stratified Breakdown by Core Region

| Core Region | Dual-Traced | Mean IoU | Median IoU | Min IoU | Topo Agree | Disagreements |
|---|---:|---:|---:|---:|---:|---:|
| alta | 106 | 0.6118 | 0.7162 | 0.0000 | 17.9% | 101 |
| bohuslan_tanum | 354 | 0.5157 | 0.5012 | 0.0492 | 11.0% | 340 |
| namforsen | 33 | 0.2865 | 0.2654 | 0.0067 | 0.0% | 33 |
| ostfold | 59 | 0.6315 | 0.6429 | 0.0706 | 25.4% | 55 |
| other | 212 | 0.4539 | 0.4161 | 0.0000 | 8.0% | 211 |
| trondelag | 24 | 0.5265 | 0.5743 | 0.1564 | 12.5% | 24 |
| vingen | 90 | 0.6742 | 0.7808 | 0.0000 | 36.7% | 88 |

## Disagreement Breakdown

- Severity counts: `{'moderate': 245, 'major': 556, 'minor': 51}`
- Cause categories: `{'internal_hole_threshold_sensitivity': 89, 'component_split_or_crop_neighbor_fragment': 663, 'stroke_thickness_or_threshold_shift': 27, 'boundary_quantization_or_weathered_edge': 73}`
