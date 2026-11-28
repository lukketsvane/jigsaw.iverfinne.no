# Wave 5: Americas reviewed archival glyphs

This separate display corpus contains 249 reviewed historical drawings from 58 source files. The source captions, crop coordinates, content hashes, reported rights and Figma component IDs are retained in the manifest. Reported country/site metadata is not verified.

Reproduce the candidate batch from the repository root with the original local archival source files and baseline masks present:

\`\`\`powershell
.venv\Scripts\python.exe -m helleristninger.figma_assets.trace_archival_plates --sources helleristninger/figma_assets/wave5_americas_reviewed/selected_sources.json --output runs/wave5-americas-replay
\`\`\`

The tracer produces source-pixel and 80 px display SVGs, a trace report and comparison sheets. It preserves the whole cropped motif, including nested and detached details, using subpixel contours. The visual selection and near-duplicate decisions are recorded separately. Do not import candidates automatically without review. The frozen scientific record and commercial clearance remain separate.
