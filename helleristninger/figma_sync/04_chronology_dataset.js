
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

const DATA = {"kicker": "NORDIC CHRONOLOGY, ATLAS & HUGGING FACE DATASET \u00b7 WAVE3", "subtitle": "Consolidated geolocated & chronologically structured rock-art dataset across Norway, Sweden, Denmark & Finland (27,136 sites \u00b7 26,260 traced figures \u00b7 7,007 sources).", "geo_badge": "SITES EPSG:4326 96.8%", "dated_badge": "DATED SITES 98.1% \u00b7 FIGS 99.5%", "kpis": [{"label": "NORDIC SITES", "value": "27,136", "note": "SE 21,658 \u00b7 NO 4,666 \u00b7 DK 495 \u00b7 FI 270", "accent": "fjord"}, {"label": "GEOLOCATED SITES", "value": "26,262", "note": "96.78% verified EPSG:4326", "accent": "pine"}, {"label": "DATED FIGURES", "value": "26,137", "note": "99.5% assigned 9000 BCE\u2013500 CE", "accent": "ochre"}, {"label": "HF DATASET SPLITS", "value": "24,366", "note": "commercial_safe \u00b7 1,894 research_only", "accent": "pine"}, {"label": "EXPLORER BUNDLE", "value": "263.1 MB", "note": "66 SVG chunks \u00b7 Leaflet + year slider", "accent": "ink"}], "dating_rows": [{"k": "Shoreline Displacement", "v": "19,213 figs \u00b7 6,619 sites"}, {"k": "Radiocarbon 14C (Vingen, Kivik\u2026)", "v": "2,002 figs \u00b7 373 sites", "color": "pine"}, {"k": "Typological-Stylistic (Montelius)", "v": "4,439 figs \u00b7 19,508 sites"}, {"k": "Stratigraphic / Composite / Unknown", "v": "606 figs \u00b7 636 sites"}, {"k": "Horizon \u00b7 9000\u20135000 BCE", "v": "25 figs (med 70.0 m asl)"}, {"k": "Horizon \u00b7 5000\u20133500 BCE", "v": "2,602 figs (med 15.0 m asl)"}, {"k": "Horizon \u00b7 3500\u20132000 BCE", "v": "3,094 figs (med 17.5 m asl)"}, {"k": "Horizon \u00b7 2000\u20131100 BCE", "v": "1,398 figs (med 12.0 m asl)"}, {"k": "Horizon \u00b7 1100\u2013500 BCE", "v": "18,694 figs (med 13.0 m asl)"}], "dataset_rows": [{"k": "Norway (Sites / Figures)", "v": "4,666 sites \u00b7 6,909 figs"}, {"k": "Sweden (Sites / Figures)", "v": "21,658 sites \u00b7 19,157 figs"}, {"k": "Denmark & Finland (Sites / Figures)", "v": "765 sites \u00b7 189 figs"}, {"k": "Geospatial Span (EPSG:4326)", "v": "55.09\u00b0\u201370.14\u00b0N, 5.27\u00b0\u201323.49\u00b0E", "color": "fjord"}, {"k": "North\u2013South Date Gradient", "v": "Spearman rho=-0.661 (p\u22480)", "color": "ochre"}, {"k": "Cup Marks Temporal Trend", "v": "rho=-0.031 (p=6.97e-07)", "color": "pine"}, {"k": "HF Parquet / GeoJSON Artifacts", "v": "figures.parquet \u00b7 sites.geojson \u00b7 sources.parquet", "color": "fjord"}, {"k": "Commercial-Safe vs Research-Only", "v": "24,366 vs 1,894 figs", "color": "pine"}]};
const { section, root } = createEditorialSection("Chronology (9000 BCE–500 CE), Atlas & Open Dataset", 12680, -546, 1400);

addSectionHeader(
  root,
  DATA.kicker,
  "Chronology (9000 BCE–500 CE), Atlas & Open Dataset",
  DATA.subtitle,
  [
    [DATA.geo_badge, "fjord", "fjordTint"],
    [DATA.dated_badge, "pine", "pineTint"]
  ]
);

addKpiStrip(root, DATA.kpis);

const midRow = track(figma.createAutoLayout("HORIZONTAL", { name: "ChronoGrid", itemSpacing: 20 }));
midRow.fills = [];
root.appendChild(midRow);
midRow.layoutSizingHorizontal = "FILL";
midRow.layoutSizingVertical = "HUG";

addKeyValCard(midRow, "Dating Methods (9000 BCE–500 CE)", DATA.dating_rows, 642, ["CHRONOLOGY ENGINE", "ochre", "ochreTint"]);
addKeyValCard(midRow, "Nordic Sites, Parquet & Explorer Splits", DATA.dataset_rows, 642, ["HUGGING FACE READY", "pine", "pineTint"]);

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
