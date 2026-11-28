# Dendrite / trilobite 750-piece snapshot repair

## Original failure and constraints

The saved private run at `runs/dendrite-trilobite-750/` is not a passed
production bundle. Its measured thin-tip losses on pieces 541 and 441
were 7.6048 mm and 7.4849 mm, over the 6 mm limit. Its area ratio (largest
piece divided by smallest) was 5.4277, over the existing 4.0 limit.
These are different failures: passing minimum segment length does not imply
passing the area ratio.

Do not edit the original audit, replace the original partition in place, or
relax the thresholds just to pass tests.

## Generate a separate candidate

```powershell
.\.venv\Scripts\python.exe scripts/repair_dendrite_snapshot.py --source runs/dendrite-trilobite-750 --output runs/dendrite-trilobite-750-repair-next
```

The repair searches local canonical shared-edge edits with pinned junctions.
The two incident polygons must retain their combined region without overlaps
or holes. It checks all four kerfs, 3 mm neck width, tip loss, original engraving
clearance and the global sampled directional lock margin. Small pieces are
grown by transferring area along an existing interior seam; the original
outline is preserved. The final candidate is independently reconstructed and
checked as a complete partition.

The new directory contains a candidate partition, a review-only assembly SVG,
and a preflight audit with source hashes, changed faces and before/after metrics.
Temporary cut, pieces, engraving and layered SVGs are independently re-imported
and then discarded. The candidate deliberately does not contain a production
cut file or a copied production approval. Changed faces
have stale aligned/direct IoU removed, because the old saved run did not retain
the original placed motif geometry.

The command returns 0 only for a successful geometric preflight, or 2 if the
preflight still fails. Neither return value is production clearance.

## Future builds

The full builder now preserves the source catalog SHA-256, local and placed
motif polygons, source engraving paths and poses in `audit-inputs.json`.
It runs the existing bounded area rebalancer after tip/neck repairs, then
recomputes all full audits. The new bundle must be written to a new directory.
A failed production gate returns exit code 2; partial research builds are not
labeled as a passed 750-piece release.

```powershell
.\.venv\Scripts\python.exe scripts/build_dendrite_trilobite_750.py --output runs/dendrite-trilobite-750-next
.\.venv\Scripts\python.exe scripts/run_tests.py -q tests/test_dendrite_snapshot_repair.py
```

## Verified Shadow candidate (2026-11-28)

The local candidate at `runs/dendrite-trilobite-750-repair-preflight/` was
created by ten shared-seam edits affecting 16 faces. The original source
partition, outline, engraving and production-audit hashes were verified after
repair. All 750 asset IDs, all 1,497 junction vertices and all 86 exterior
edges match the original.

| Metric | Original | Candidate | Limit |
| --- | ---: | ---: | ---: |
| Worst thin-tip loss (mm) | 7.6048 | 5.9631 | 6.0 max |
| Pieces with thin-tip loss above 6 mm | 2 | 0 | 0 |
| Max/min piece area ratio | 5.4277 | 3.9466 | 4.0 max |
| Smallest piece area (mm²) | 304.093 | 418.210 | — |
| Sampled directional lock margin (mm) | 3.46875 | 3.46875 | 3.0 min |
| Reported coverage symmetric difference (mm²) | 0 | 0 | 0 |
| Reported pairwise overlap (mm²) | 0 | 0 | 0 |
| Minimum segment (mm) | 0.06486 | 0.06486 | 0.05 min |

All geometric preflight gates and the four-kerf fabrication sweep passed.
The independently generated SVGs passed all 12 round-trip gates: 750 faces,
zero duplicate cuts, zero reported gaps/overlaps and 7,701 engraving paths
with no clearance violations (minimum 1.637 mm). Candidate partition SHA-256:
`b3f6847234a68f121137c6db8a789b19e4921ce753c14c3aacba83d9f495ec2f`.
The actual candidate files remain in the private ignored run directory.

## Remaining verification

Even when a candidate passes preflight, do not manufacture or distribute it
as a final release. Recompute the original motif fidelity, the full finite
translation and sampled rigid-motion screens, then independently re-import
the final exported cut, engraving and production SVGs. The temporary SVG
round-trip does not replace verification of the eventual final bundle. Physical material trials
and rights review remain separate requirements.
