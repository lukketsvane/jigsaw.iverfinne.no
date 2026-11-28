
const PAGE_ID = "27:338";
const PROTECTED_IDS = new Set(["42:18", "42:17", "72:953"]);

const page = await figma.getNodeByIdAsync(PAGE_ID);
if (!page || page.type !== "PAGE") {
  throw new Error("Target page 27:338 not found");
}
await figma.setCurrentPageAsync(page);

// Refuse to build against an unconfigured palette before changing any nodes.
const localStyles = await figma.getLocalPaintStylesAsync();
const palette = new Map();
for (const name of ["Ink", "Slate", "Muted", "Line", "Paper"]) {
  const matches = localStyles.filter(s => s.name === name);
  if (matches.length !== 1 || matches[0].paints.length !== 1 || matches[0].paints[0].type !== "SOLID")
    throw new Error("Missing or invalid local palette style: " + name);
  palette.set(name, matches[0].id);
}

await Promise.all([
  figma.loadFontAsync({ family: "Newsreader", style: "Regular" }),
  figma.loadFontAsync({ family: "Newsreader", style: "SemiBold" }),
  figma.loadFontAsync({ family: "Newsreader", style: "Italic" }),
  figma.loadFontAsync({ family: "IBM Plex Sans", style: "Regular" }),
  figma.loadFontAsync({ family: "IBM Plex Sans", style: "Medium" }),
  figma.loadFontAsync({ family: "IBM Plex Sans", style: "SemiBold" }),
  figma.loadFontAsync({ family: "IBM Plex Sans", style: "Bold" }),
  figma.loadFontAsync({ family: "IBM Plex Mono", style: "Regular" }),
  figma.loadFontAsync({ family: "IBM Plex Mono", style: "Medium" }),
  figma.loadFontAsync({ family: "IBM Plex Mono", style: "SemiBold" })
]);

const C = {
  stoneBg: { r: 0.961, g: 0.957, b: 0.937 },
  cardBg: { r: 1.0, g: 1.0, b: 1.0 },
  subtleBg: { r: 0.929, g: 0.918, b: 0.882 },
  viewportBg: { r: 0.980, g: 0.976, b: 0.965 },
  border: { r: 0.867, g: 0.851, b: 0.812 },
  ink: { r: 0.106, g: 0.102, b: 0.090 },
  inkSec: { r: 0.341, g: 0.325, b: 0.290 },
  inkMuted: { r: 0.471, g: 0.451, b: 0.408 },
  ochre: { r: 0.620, g: 0.267, b: 0.153 },
  ochreTint: { r: 0.965, g: 0.922, b: 0.902 },
  fjord: { r: 0.180, g: 0.290, b: 0.357 },
  fjordTint: { r: 0.914, g: 0.937, b: 0.949 },
  pine: { r: 0.165, g: 0.376, b: 0.255 },
  pineTint: { r: 0.906, g: 0.949, b: 0.922 },
  amber: { r: 0.608, g: 0.392, b: 0.094 },
  amberTint: { r: 0.969, g: 0.937, b: 0.886 },
  crackRed: { r: 0.863, g: 0.149, b: 0.149 }
};

const roles = {
  stoneBg: "Paper", cardBg: "Paper", subtleBg: "Line", viewportBg: "Paper",
  border: "Line", ink: "Ink", inkSec: "Slate", inkMuted: "Muted",
  ochre: "Slate", ochreTint: "Line", fjord: "Slate", fjordTint: "Line",
  pine: "Muted", pineTint: "Line", amber: "Muted", amberTint: "Line",
  crackRed: "Slate"
};
function colorKey(c) {
  return [c.r, c.g, c.b].map(n => Math.round(n * 255).toString(16).padStart(2, "0")).join("").toUpperCase();
}
const sourceRoles = new Map(Object.entries(C).map(([key, color]) => [colorKey(color), roles[key]]));
for (const [hex, name] of Object.entries({
  "000000": "Ink", "111111": "Ink", "111827": "Ink", "18181B": "Ink",
  "9A3412": "Slate", "DC2626": "Slate", "6B7280": "Muted",
  "FFFFFF": "Paper", "F5F4EF": "Paper", "E5E7EB": "Line"
})) sourceRoles.set(hex, name);

const createdNodeIds = [];
async function linkCreatedPaintStyles() {
  // Scope only to newly created nodes, including descendants imported from SVG.
  const seen = new Set(), pending = [...createdNodeIds];
  const operations = [];
  while (pending.length) {
    const id = pending.pop();
    if (seen.has(id)) continue;
    seen.add(id);
    const n = await figma.getNodeByIdAsync(id);
    if (!n) throw new Error("Created node missing: " + id);
    if ("children" in n) for (const child of n.children) pending.push(child.id);
    for (const [prop, setter] of [["fills", "setFillStyleIdAsync"], ["strokes", "setStrokeStyleIdAsync"]]) {
      if (!(prop in n) || !Array.isArray(n[prop]) || n[prop].length === 0) continue;
      const paints = n[prop];
      if (paints.length !== 1 || paints[0].type !== "SOLID")
        throw new Error("Unsupported new paint stack on " + n.id);
      const paint = paints[0];
      if (paint.visible === false) { operations.push({n, prop, clear: true}); continue; }
      const role = (paint.opacity ?? 1) < 0.999 ? "Line" : sourceRoles.get(colorKey(paint.color));
      if (!role || typeof n[setter] !== "function") throw new Error("Unmapped or unsupported paint on " + n.id);
      operations.push({n, prop, setter, styleId: palette.get(role)});
    }
  }
  for (const op of operations) {
    if (op.clear) op.n[op.prop] = [];
    else await op.n[op.setter](op.styleId);
  }
  return operations.length;
}

function track(node) {
  createdNodeIds.push(node.id);
  return node;
}

function resolveColor(col, fallback) {
  if (!col) return fallback;
  return typeof col === "string" ? (C[col] || fallback) : col;
}

function addText(parent, str, opts = {}) {
  const {
    family = "IBM Plex Sans",
    style = "Regular",
    size = 13,
    color = C.ink,
    lh = null,
    ls = null,
    width = null,
    name = null
  } = opts;
  const t = track(figma.createText());
  if (name) t.name = name;
  t.fontName = { family, style };
  t.fontSize = size;
  t.fills = [{ type: "SOLID", color: resolveColor(color, C.ink) }];
  if (lh) t.lineHeight = lh;
  if (ls) t.letterSpacing = ls;
  parent.appendChild(t);
  if (width !== null) {
    t.resize(width, 20);
    t.textAutoResize = "HEIGHT";
    t.layoutSizingHorizontal = "FIXED";
    t.layoutSizingVertical = "HUG";
    t.characters = String(str);
    t.textAutoResize = "HEIGHT";
    t.layoutSizingVertical = "HUG";
    if (t.width === 0) throw new Error("Collapsed text width: " + String(str).slice(0, 40));
  } else {
    t.textAutoResize = "WIDTH_AND_HEIGHT";
    t.characters = String(str);
  }
  return t;
}

function makeCard(parent, name, opts = {}) {
  const {
    dir = "VERTICAL",
    pad = 22,
    gap = 12,
    bg = C.cardBg,
    border = C.border,
    radius = 12,
    width = null
  } = opts;
  const f = track(figma.createAutoLayout(dir, {
    name,
    paddingTop: pad,
    paddingBottom: pad,
    paddingLeft: pad,
    paddingRight: pad,
    itemSpacing: gap
  }));
  f.primaryAxisAlignItems = "MIN";
  f.counterAxisAlignItems = "MIN";
  f.fills = [{ type: "SOLID", color: resolveColor(bg, C.cardBg) }];
  if (border) {
    f.strokes = [{ type: "SOLID", color: resolveColor(border, C.border) }];
    f.strokeWeight = 1;
    f.strokeAlign = "INSIDE";
  }
  f.cornerRadius = radius;
  parent.appendChild(f);
  if (width !== null) {
    f.resize(width, 100);
    f.layoutSizingHorizontal = "FIXED";
    f.layoutSizingVertical = "HUG";
  } else {
    f.layoutSizingHorizontal = "FILL";
    f.layoutSizingVertical = "HUG";
  }
  return f;
}

function makeBadge(parent, label, fgColor, bgColor) {
  const fg = resolveColor(fgColor, C.ink);
  const bg = resolveColor(bgColor, C.subtleBg);
  const b = track(figma.createAutoLayout("HORIZONTAL", {
    name: "Badge/" + label,
    paddingTop: 4,
    paddingBottom: 4,
    paddingLeft: 10,
    paddingRight: 10,
    itemSpacing: 6
  }));
  b.primaryAxisAlignItems = "CENTER";
  b.counterAxisAlignItems = "CENTER";
  b.fills = [{ type: "SOLID", color: bg }];
  b.cornerRadius = 999;
  parent.appendChild(b);
  b.layoutSizingHorizontal = "HUG";
  b.layoutSizingVertical = "HUG";
  addText(b, label, {
    family: "IBM Plex Mono",
    style: "Medium",
    size: 11,
    color: fg,
    lh: { value: 14, unit: "PIXELS" }
  });
  return b;
}

function normalizedName(name) {
  return name.replace(/[\u2013\u2014]/g, "-").replace(/\s+/g, " ").trim().toLowerCase();
}
function createEditorialSection(name, x, y, width) {
  if (page.children.some(ch => normalizedName(ch.name) === normalizedName(name))) {
    throw new Error("Editorial section already exists; preserve it and use an explicitly reviewed update: " + name);
  }
  const section = track(figma.createSection());
  section.name = name;
  section.x = x;
  section.y = y;
  section.fills = [{ type: "SOLID", color: C.stoneBg }];
  page.appendChild(section);

  const root = track(figma.createAutoLayout("VERTICAL", {
    name: "ContentRoot",
    paddingTop: 48,
    paddingBottom: 48,
    paddingLeft: 48,
    paddingRight: 48,
    itemSpacing: 24
  }));
  root.primaryAxisAlignItems = "MIN";
  root.counterAxisAlignItems = "MIN";
  root.fills = [];
  root.resize(width, 100);
  root.counterAxisSizingMode = "FIXED";
  root.primaryAxisSizingMode = "AUTO";
  root.x = 0;
  root.y = 0;
  section.appendChild(root);
  return { section, root };
}

function addSectionHeader(root, kicker, title, subtitle, badges = []) {
  const hdr = track(figma.createAutoLayout("VERTICAL", {
    name: "Header",
    itemSpacing: 10
  }));
  hdr.primaryAxisAlignItems = "MIN";
  hdr.counterAxisAlignItems = "MIN";
  hdr.fills = [];
  root.appendChild(hdr);
  hdr.layoutSizingHorizontal = "FILL";
  hdr.layoutSizingVertical = "HUG";

  const topRow = track(figma.createAutoLayout("HORIZONTAL", {
    name: "HeaderTopRow",
    itemSpacing: 12
  }));
  topRow.primaryAxisAlignItems = "SPACE_BETWEEN";
  topRow.counterAxisAlignItems = "CENTER";
  topRow.fills = [];
  hdr.appendChild(topRow);
  topRow.layoutSizingHorizontal = "FILL";
  topRow.layoutSizingVertical = "HUG";

  addText(topRow, kicker, {
    family: "IBM Plex Mono",
    style: "SemiBold",
    size: 11,
    color: C.ochre,
    lh: { value: 16, unit: "PIXELS" },
    ls: { value: 6, unit: "PERCENT" }
  });

  if (badges.length > 0) {
    const bRow = track(figma.createAutoLayout("HORIZONTAL", { name: "Badges", itemSpacing: 8 }));
    bRow.fills = [];
    topRow.appendChild(bRow);
    bRow.layoutSizingHorizontal = "HUG";
    bRow.layoutSizingVertical = "HUG";
    for (const [lbl, fg, bg] of badges) {
      makeBadge(bRow, lbl, fg, bg);
    }
  }

  addText(hdr, title, {
    family: "Newsreader",
    style: "SemiBold",
    size: 36,
    color: C.ink,
    lh: { value: 42, unit: "PIXELS" },
    width: 1304
  });

  addText(hdr, subtitle, {
    family: "IBM Plex Sans",
    style: "Regular",
    size: 14,
    color: C.inkSec,
    lh: { value: 21, unit: "PIXELS" },
    width: 1120
  });

  const rule = track(figma.createRectangle());
  rule.name = "HeaderRule";
  rule.resize(1304, 1);
  rule.fills = [{ type: "SOLID", color: C.border }];
  hdr.appendChild(rule);
  rule.layoutSizingHorizontal = "FILL";
  rule.layoutSizingVertical = "FIXED";
  return hdr;
}

function addKpiStrip(root, kpis) {
  const row = track(figma.createAutoLayout("HORIZONTAL", {
    name: "KPI_Strip",
    itemSpacing: 16
  }));
  row.fills = [];
  root.appendChild(row);
  row.layoutSizingHorizontal = "FILL";
  row.layoutSizingVertical = "HUG";

  const cardW = Math.floor((1304 - (kpis.length - 1) * 16) / kpis.length);
  for (const kpi of kpis) {
    const c = makeCard(row, "KPI/" + kpi.label, { pad: 18, gap: 6, width: cardW });
    addText(c, kpi.label, {
      family: "IBM Plex Mono",
      style: "Medium",
      size: 11,
      color: C.inkMuted,
      lh: { value: 14, unit: "PIXELS" },
      width: cardW - 36
    });
    addText(c, kpi.value, {
      family: "Newsreader",
      style: "SemiBold",
      size: 28,
      color: C[kpi.accent || "ink"],
      lh: { value: 34, unit: "PIXELS" },
      width: cardW - 36
    });
    addText(c, kpi.note, {
      family: "IBM Plex Sans",
      style: "Regular",
      size: 12,
      color: C.inkSec,
      lh: { value: 17, unit: "PIXELS" },
      width: cardW - 36
    });
  }
  return row;
}

function addKeyValCard(parent, title, rows, colWidth, badge = null) {
  const card = makeCard(parent, "Card/" + title, { pad: 22, gap: 10, width: colWidth });
  const top = track(figma.createAutoLayout("HORIZONTAL", { name: "CardHeader", itemSpacing: 8 }));
  top.primaryAxisAlignItems = "SPACE_BETWEEN";
  top.counterAxisAlignItems = "CENTER";
  top.fills = [];
  card.appendChild(top);
  top.layoutSizingHorizontal = "FILL";
  top.layoutSizingVertical = "HUG";

  addText(top, title, {
    family: "IBM Plex Sans",
    style: "SemiBold",
    size: 16,
    color: C.ink,
    lh: { value: 22, unit: "PIXELS" }
  });
  if (badge) {
    makeBadge(top, badge[0], C[badge[1]], C[badge[2]]);
  }

  const innerW = colWidth - 44;
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const rowFrame = track(figma.createAutoLayout("HORIZONTAL", {
      name: "Row/" + r.k,
      paddingTop: 7,
      paddingBottom: 7,
      paddingLeft: 10,
      paddingRight: 10,
      itemSpacing: 12
    }));
    rowFrame.primaryAxisAlignItems = "SPACE_BETWEEN";
    rowFrame.counterAxisAlignItems = "CENTER";
    rowFrame.fills = [{ type: "SOLID", color: i % 2 === 0 ? C.viewportBg : C.cardBg }];
    rowFrame.cornerRadius = 6;
    card.appendChild(rowFrame);
    rowFrame.layoutSizingHorizontal = "FILL";
    rowFrame.layoutSizingVertical = "HUG";

    addText(rowFrame, r.k, {
      family: "IBM Plex Sans",
      style: "Medium",
      size: 12,
      color: C.inkSec,
      lh: { value: 17, unit: "PIXELS" },
      width: Math.floor((innerW - 20) * 0.48)
    });
    const valText = addText(rowFrame, r.v, {
      family: "IBM Plex Mono",
      style: "SemiBold",
      size: 12,
      color: C[r.color || "ink"],
      lh: { value: 17, unit: "PIXELS" },
      width: Math.floor((innerW - 20) * 0.48)
    });
    valText.textAlignHorizontal = "RIGHT";
  }
  return card;
}

const DATA = {"kicker": "HELLERISTNINGAR SCIENTIFIC ARCHIVE \u00b7 WAVE3 \u00b7 RELEASE v2026.W48", "subtitle": "Verified open archival corpus across Norway, Sweden, Denmark & Finland (7,007 SHA-256 sources, 512 painted_photo quarantined). True-scale mm where documented; uncalibrated plates flagged pixel-space.", "qa_badge": "DUAL-TRACE 1314/26260 (5.00%)", "findings_badge": "MANN-WHITNEY + BH FDR \u00b7 N=26,260", "kpis": [{"label": "VERIFIED FIGURES", "value": "26,260", "note": "5,302 traceable plates \u00b7 0 painted_photo", "accent": "ink"}, {"label": "SCALE CALIBRATION", "value": "0 mm", "note": "26,260 uncalibrated (px-space)", "accent": "amber"}, {"label": "GEOLOCATED (4326)", "value": "25,078", "note": "95.5% coords \u00b7 24,951 panel IDs", "accent": "fjord"}, {"label": "DUAL-TRACE QA", "value": "IoU 0.560", "note": "med 0.587 \u00b7 1314 (5.0%)", "accent": "pine"}, {"label": "QUARANTINED", "value": "512", "note": "painted_photo excluded (0% leak)", "accent": "ochre"}], "region_rows": [{"k": "Alta (Finnmark, NO)", "v": "2,252 figs"}, {"k": "Vingen / Vestland (NO)", "v": "2,241 figs"}, {"k": "Bohusl\u00e4n / Tanum (SE)", "v": "14,894 figs"}, {"k": "\u00d8stfold (NO)", "v": "1,181 figs"}, {"k": "Tr\u00f8ndelag (NO)", "v": "487 figs"}, {"k": "N\u00e4mforsen (\u00c5ngermanland, SE)", "v": "651 figs"}, {"k": "Other Nordic (NO/SE/DK/FI)", "v": "4,554 figs"}], "qa_license_rows": [{"k": "Method A vs Method B", "v": "1314 figs \u00b7 1227 diffs logged"}, {"k": "Mean / Median Hausdorff", "v": "114.7 / 59.3 px"}, {"k": "CC BY 4.0 (SHFA / Wikimedia)", "v": "21,148 figs"}, {"k": "CC BY-SA 4.0 (Unimus / Wiki)", "v": "2,365 figs"}, {"k": "Alta Museum Open NC-SA", "v": "1,894 figs"}, {"k": "Public Domain / CC0 / CC BY 3.0", "v": "853 figs"}, {"k": "Stone Age vs Bronze Age", "v": "6,178 vs 19,260"}], "morpho_rows": [{"k": "Aspect Ratio (L/W)", "v": "delta=-0.066  q=4.90e-14*", "color": "pine"}, {"k": "Compactness (4\u03c0A/P\u00b2)", "v": "delta=+0.053  q=5.58e-10*", "color": "pine"}, {"k": "Convex Solidity (A/A_hull)", "v": "delta=-0.010  q=2.15e-01", "color": "ink"}, {"k": "Shape Complexity (P/\u221aA)", "v": "delta=-0.053  q=5.58e-10*", "color": "pine"}, {"k": "Contour Vertex Count", "v": "delta=-0.031  q=5.09e-04*", "color": "pine"}, {"k": "Internal Hole Count", "v": "delta=-0.017  q=4.54e-02*", "color": "pine"}, {"k": "Associated Cup Marks", "v": "delta=+0.012  q=1.43e-01", "color": "ink"}], "regional_sci_rows": [{"k": "Alta (n=2252, S=6)", "v": "H'=0.482 \u00b7 J'=0.269"}, {"k": "\u00d8stfold (n=1181, S=6)", "v": "H'=0.529 \u00b7 J'=0.295"}, {"k": "Bohusl\u00e4n/Tanum (n=14894, S=15)", "v": "H'=1.155 \u00b7 J'=0.427"}, {"k": "N\u00e4mforsen (n=651, S=8)", "v": "H'=1.488 \u00b7 J'=0.716"}, {"k": "Vingen (n=2241, S=6)", "v": "H'=0.772 \u00b7 J'=0.431"}, {"k": "Tr\u00f8ndelag (n=487, S=10)", "v": "H'=1.093 \u00b7 J'=0.475"}, {"k": "Regional Motif chi2 (dof=20)", "v": "chi2=14135.2 \u00b7 V=0.403", "color": "fjord"}, {"k": "Dual-Trace IoU vs Complexity", "v": "H=218.21 \u00b7 p=4.13e-48", "color": "ochre"}]};
const { section, root } = createEditorialSection("Scientific Record — v2026.W48 Overview", 8000, -546, 1400);

addSectionHeader(
  root,
  DATA.kicker,
  "Scientific Record — v2026.W48 Overview",
  DATA.subtitle,
  [
    [DATA.qa_badge, "pine", "pineTint"],
    ["0 PAINTED_PHOTO LEAK", "ochre", "ochreTint"]
  ]
);

addKpiStrip(root, DATA.kpis);

const midRow = track(figma.createAutoLayout("HORIZONTAL", { name: "MiddleGrid", itemSpacing: 20 }));
midRow.fills = [];
root.appendChild(midRow);
midRow.layoutSizingHorizontal = "FILL";
midRow.layoutSizingVertical = "HUG";

addKeyValCard(midRow, "Core Regions & Neighbouring Finds", DATA.region_rows, 642, ["CORPUS BREAKDOWN", "fjord", "fjordTint"]);
addKeyValCard(midRow, "Dual-Trace QA & Licence Breakdown", DATA.qa_license_rows, 642, ["METHOD A vs B", "pine", "pineTint"]);

const sciCard = makeCard(root, "Card/ScientificFindings", { pad: 24, gap: 16, width: 1304 });
const sciTop = track(figma.createAutoLayout("HORIZONTAL", { name: "SciHeader", itemSpacing: 12 }));
sciTop.primaryAxisAlignItems = "SPACE_BETWEEN";
sciTop.counterAxisAlignItems = "CENTER";
sciTop.fills = [];
sciCard.appendChild(sciTop);
sciTop.layoutSizingHorizontal = "FILL";
sciTop.layoutSizingVertical = "HUG";

addText(sciTop, "Quantitative Scientific Findings (v2026.W48)", {
  family: "Newsreader",
  style: "SemiBold",
  size: 22,
  color: C.ink,
  lh: { value: 28, unit: "PIXELS" }
});
makeBadge(sciTop, DATA.findings_badge, "fjord", "fjordTint");

const sciCols = track(figma.createAutoLayout("HORIZONTAL", { name: "SciCols", itemSpacing: 20 }));
sciCols.fills = [];
sciCard.appendChild(sciCols);
sciCols.layoutSizingHorizontal = "FILL";
sciCols.layoutSizingVertical = "HUG";

addKeyValCard(sciCols, "Morphometric: Veideristninger vs Jordbruksristninger", DATA.morpho_rows, 618);
addKeyValCard(sciCols, "Regional Diversity, Coverage & Limitations", DATA.regional_sci_rows, 618);

const linkedPaintSlots = await linkCreatedPaintStyles();
section.resizeWithoutConstraints(1400, Math.ceil(root.height));
return {
  success: true,
  linkedPaintSlots,
  sectionId: section.id,
  sectionName: section.name,
  bounds: { x: section.x, y: section.y, width: section.width, height: section.height },
  createdCount: createdNodeIds.length
};
