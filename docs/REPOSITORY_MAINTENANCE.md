# Repository maintenance

## Source-of-truth and generated artifacts

Use `origin/main` as the integration baseline. Keep changes from experimental
checkouts on a separate branch until their source diff has been reviewed and
tested. Do not merge old branches solely because their commit IDs differ;
equivalent source may have been integrated under a different commit.

| Location | Role |
| --- | --- |
| `helleristninger/` | Canonical rock-art archive, science, curation, dataset and explorer |
| `heller_jigsaw/` | Figurative geometry, learning and fabrication pipeline |
| `animal_jigsaw/`, `pathnet/`, `dendrite_engine/` | Independent geometry and model implementations |
| `web/`, `local/technical/` | Studio interfaces and technical examples |
| `runs/`, raw source directories, checkpoints | Local generated artifacts; keep outside normal commits |

Do not force-add ignored research downloads or checkpoints. Preserve original
source manifests, provenance, reviewed silhouettes and intentional release
artifacts. An existing tracked model or release artifact is not automatically
obsolete simply because an ignore rule now covers its extension.

## Verification

Run the maintained suites from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pytest -q helleristninger/figma_sync/test_collection_batches.py helleristninger/dataset/test_hf_dataset.py helleristninger/figma_assets/test_curate_figma_collection.py helleristninger/metadata/test_chronology.py
```

The second command is an offline data/curation check, not a substitute for the
geometry and model tests. A native PyTorch DLL failure must be resolved in the
local Python/CUDA environment before claiming that the full suite passes.
Generated scripts under `runs/` are not collected by default; run them
explicitly when investigating an experiment.

Frozen releases preserve their original byte sequence through `.gitattributes`.
Do not normalize line endings or regenerate their manifest as part of routine
maintenance. Verify every release file's SHA-256, byte count and inventory with
`.\.venv\Scripts\python.exe -m pytest -q helleristninger/releases`.

## Figma collection handoff

The generated batch manifests in `helleristninger/figma_sync/collection_batches/`
describe Wave A (55 batches, 1,447 new figures) and Wave B (45 batches, 1,112 new
figures) as of 2026-11-28. The live import audit on 2026-11-28 confirmed all 2,559 curated figures and 4,005
components across the five primary sets. `collection_sync_progress.json` records
counts and `collection_sync_verified.json` records the verified Figma node IDs;
these are historical verification records, not a continuously updated API view.
Inspect the destination before resuming new imports.

The five local paint styles are recorded in `collection_palette.json`. The
collection batch generator now requires the existing Ink style, links each new
vector to it, and refuses an unexpected destination. For a new wave, choose a
new manifest name and starting batch number (e.g. 101); prior manifests are
automatically consulted for deduplication. Use an isolated output directory to
preview changes. `--reflow-only` does not replace an import manifest.

To refresh the existing JavaScript wrappers without changing any curated
payload, figure identity, or batch number:

```powershell
.\.venv\Scripts\python.exe helleristninger/figma_sync/build_collection_batches.py --refresh-manifests batch_manifest.json batch_manifest_wave_b.json
.\.venv\Scripts\python.exe -m pytest -q helleristninger/figma_sync
```

Respect the documented collection boundaries and preserve existing assets.

The dataset statistics are recorded in `helleristninger/dataset/dataset_stats.json`.
The commercial-safe split is a license-metadata filter, not institutional
clearance for commercial sale.

## Safe integration checklist

1. Fetch and check the divergence against `origin/main`.
2. Preserve uncommitted changes and staged work in their original checkout.
3. Review only source and intentional release artifacts in the candidate diff.
4. Test in an isolated worktree; resolve conflicts against the current canonical paths.
5. Check the staged diff and push normally (never force-push shared main).
