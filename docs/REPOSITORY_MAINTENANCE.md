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
.\.venv\Scripts\python.exe scripts/run_tests.py --archive-only -q
.\.venv\Scripts\python.exe scripts/run_tests.py -q
```

The archive-only suite uses `requirements-archive.txt` and does not require
PyTorch or private model checkpoints. The full environment uses
`requirements.txt`; the runner preloads PyTorch on Windows to avoid the DLL
initialization failure observed on Shadow. If native DLL loading still fails,
fix the local environment rather than skipping ML tests. Generated scripts
under `runs/` are not collected by default; run them explicitly when needed.

The original 750-piece dendrite/trilobite production bundle on Shadow remains
blocked: its recorded audit reports two tips above the 6 mm limit (pieces 541
and 441, 7.6048 and 7.4849 mm respectively), and a max/min area ratio of 5.4277
against a limit of 4.0. The independent geometry gate now distinguishes the
area ratio, area floor and minimum segment length rather than hiding them
behind a combined sliver gate. See [snapshot repair and audit](DENDRITE_REPAIR.md)
for the non-destructive candidate workflow. The production assertion stays
strict; a candidate preflight is not approval for manufacture.

Frozen releases preserve their original byte sequence through `.gitattributes`.
Do not normalize line endings or regenerate their manifest as part of routine
maintenance. The default `python helleristninger/consolidate.py` verifies every
release file's exact SHA-256, byte count and inventory without writing anything.
`--stage consolidate` inventories canonical directories; `--migrate-legacy`
only copies missing directories, never deleting either source or destination.
The original consolidation manifest is historical. New inventories should be
written to a separate local path with `--inventory-out`.

Old catalog paths are resolved at load time across different machines. Do not
rewrite catalog JSON or model checkpoint paths merely to relocate a checkout;
that would change the original hashes.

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

The editorial generator also requires the five existing palette styles. It
refuses to delete an existing named section, skips duplicate specimen cards,
and links newly created solid paints to the palette. Use a fresh `--output-dir`
for new scientific content. To refresh existing script wrappers without
changing their embedded data payloads, use
`python helleristninger/figma_sync/build_figma_sync.py --refresh-existing`.
The wrapper tests simulate the API and check JavaScript syntax; they are not
an instruction to rebuild the live Figma page.

The dataset statistics are recorded in `helleristninger/dataset/dataset_stats.json`.
The commercial-safe split is a license-metadata filter, not institutional
clearance for commercial sale.

## Read-only repository inventory

Run `python scripts/audit_repo.py --check` to check tracked Markdown links against the Git index, missing tracked paths, and unresolved merges. Use `--json` for file sizes, directory totals, and duplicate blob examples. Identical Git blobs are already deduplicated in object storage; do not delete frozen or intentional copies merely because their bytes match. The existing tracked PathNet checkpoint is an intentional exception to the general weight ignore rule.

The archive-only GitHub Actions workflow runs the portable checks, verifies the frozen release, and audits documentation paths. The Studio validation workflow checks deterministic static generation, the locked npm build, JavaScript syntax and simulated offline behavior. See the [studio build instructions](../web/sound-in-pieces/src/README.md). Private-data production and CUDA tests still run on the workstation.

## Safe integration checklist

1. Fetch and check the divergence against `origin/main`.
2. Preserve uncommitted changes and staged work in their original checkout.
3. Review only source and intentional release artifacts in the candidate diff.
4. Test in an isolated worktree; resolve conflicts against the current canonical paths.
5. Check the staged diff and push normally (never force-push shared main).
