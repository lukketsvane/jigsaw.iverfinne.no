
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

const SPECS = [{"figure_id": "hr_5ca2acf524e6_003", "region_label": "Alta \u00b7 NO", "site": "Amtmannsnes \u2014 Amtmannsnes 2B", "site_panel_id": "Askeladden:215875", "coordinates_str": "69.99031, 23.30089 (centroid)", "motif_str": "human / anthropomorph", "size_str": "80.0 x 213.33 px (uncalibrated)", "scale_calibrated": false, "period": "stone_age_hunter", "dating_str": "3000 BCE \u2013 2000 BCE (shoreline_displacement)", "licence": "Alta Museum Open Non-Commercial ShareAlike (CC BY-NC-SA-equivalent)", "rights_holder": "Verdensarvsenter for Bergkunst - Alta Museum", "confidence": "0.637", "iou": 0.8559, "hausdorff_px": 44.0, "layer_summary": "fig:1 \u00b7 cup:0 \u00b7 crk:0 \u00b7 unc:22", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 133.000 266.000\" width=\"133.000px\" height=\"266.000px\" data-figure-id=\"hr_5ca2acf524e6_003\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"Askeladden:215875\"><g id=\"figures\"><path id=\"path_hr_5ca2acf524e6_003\" d=\"M 29.333,69.333 L 26.667,69.333 L 25.333,73.333 L 25.333,81.333 L 28.000,82.667 L 28.000,80.000 L 32.000,77.333 L 32.000,73.333 Z M 57.333,41.333 L 52.000,44.000 L 50.667,52.000 L 53.333,54.667 L 54.667,88.000 L 56.000,89.333 L 57.333,108.000 L 58.667,109.333 L 57.333,121.333 L 60.000,126.667 L 61.333,148.000 L 64.000,154.667 L 64.000,165.333 L 62.667,168.000 L 64.000,169.333 L 65.333,188.000 L 66.667,189.333 L 66.667,236.000 L 69.333,238.667 L 76.000,238.667 L 78.667,236.000 L 80.000,230.667 L 78.667,229.333 L 80.000,218.667 L 77.333,210.667 L 78.667,186.667 L 77.333,185.333 L 76.000,168.000 L 81.333,165.333 L 77.333,164.000 L 77.333,158.667 L 74.667,150.667 L 76.000,144.000 L 73.333,141.333 L 74.667,129.333 L 72.000,125.333 L 69.333,114.667 L 69.333,94.667 L 68.000,93.333 L 69.333,77.333 L 66.667,72.000 L 68.000,62.667 L 65.333,52.000 L 62.667,48.000 L 62.667,42.667 Z M 89.333,25.333 L 90.667,30.667 L 93.333,33.333 L 100.000,33.333 L 101.333,37.333 L 105.333,37.333 L 105.333,32.000 L 101.333,32.000 L 98.667,28.000 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"1.197\" /><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"1.377\" stroke-linecap=\"round\" stroke-linejoin=\"round\" /><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"1.197\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 64.000,0.000 L 77.330,2.670 L 77.330,9.330 L 82.670,16.000 L 81.330,20.000 L 88.000,29.330 L 85.330,22.670 L 90.670,21.330 L 106.670,28.000 L 108.000,34.670 L 108.000,28.000 L 110.670,26.670 L 114.670,36.000 L 120.000,34.670 L 122.670,37.330 L 122.670,42.670 L 116.000,45.330 L 105.330,40.000 L 101.330,44.000 L 96.000,37.330 L 90.670,37.330 L 89.330,34.670 L 96.000,37.330 L 101.330,44.000 L 105.330,40.000 L 114.670,45.330 L 124.000,44.000 L 122.670,41.330 L 128.000,38.670 L 124.000,40.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_001\" d=\"M 14.670,0.000 L 14.670,6.670 L 10.670,6.670 L 9.330,20.000 L 14.670,24.000 L 17.330,18.670 L 21.330,18.670 L 10.670,21.330 L 9.330,16.000 L 13.330,12.000 L 24.000,12.000 L 36.000,21.330 L 28.000,32.000 L 37.330,49.330 L 25.330,57.330 L 28.000,61.330 L 25.330,57.330 L 28.000,56.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_002\" d=\"M 20.000,132.000 L 20.000,137.330 L 33.330,148.000 L 48.000,149.330 L 56.000,145.330 L 60.000,156.000 L 56.000,145.330\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_003\" d=\"M 52.000,0.000 L 50.670,5.330 L 57.330,4.000 L 58.670,10.670 L 46.670,10.670 L 53.330,12.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_004\" d=\"M 32.000,114.670 L 33.330,118.670 L 45.330,126.670 L 49.330,126.670 L 45.330,126.670 L 42.670,121.330 L 48.000,120.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_005\" d=\"M 13.330,32.000 L 13.330,37.330 L 16.000,36.000 L 17.330,41.330 L 8.000,49.330 L 12.000,54.670\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_006\" d=\"M 108.000,70.670 L 106.670,74.670 L 114.670,80.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_007\" d=\"M 1.330,220.000 L 8.000,221.330 L 18.670,230.670 L 24.000,229.330\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_008\" d=\"M 84.000,160.000 L 80.000,161.330 L 85.330,160.000 L 88.000,162.670 L 85.330,166.670\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_009\" d=\"M 48.000,26.670 L 46.670,30.670 L 54.670,33.330 L 54.670,38.670\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_010\" d=\"M 65.330,42.670 L 69.330,50.670 L 69.330,60.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_011\" d=\"M 4.000,96.000 L 0.000,98.670 L 6.670,102.670\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_012\" d=\"M 106.670,245.330 L 90.670,252.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_013\" d=\"M 0.000,8.000 L 1.330,21.330\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_014\" d=\"M 128.000,68.000 L 122.670,69.330 L 129.330,73.330\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_015\" d=\"M 125.330,82.670 L 126.670,89.330 L 120.000,89.330\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_016\" d=\"M 10.670,89.330 L 13.330,96.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_017\" d=\"M 10.670,110.670 L 10.670,114.670 L 20.000,110.670\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_018\" d=\"M 18.670,100.000 L 21.330,106.670 L 25.330,104.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_019\" d=\"M 44.000,220.000 L 53.330,224.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_020\" d=\"M 4.000,0.000 L 2.670,1.330\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_021\" d=\"M 2.670,185.330 L 5.330,194.670\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_3bffe160b261_023", "region_label": "\u00d8stfold \u00b7 NO", "site": "Hornes Mellom / Askeladden 21289", "site_panel_id": "Askeladden:21289", "coordinates_str": "59.20592, 11.15517 (manifest_record)", "motif_str": "vessel / bronze_age_ship", "size_str": "20.0 x 74.0 px (uncalibrated)", "scale_calibrated": false, "period": "bronze_age_agrarian", "dating_str": "1700 BCE \u2013 500 BCE (shoreline_displacement)", "licence": "CC BY 4.0", "rights_holder": "Larsen, S\u00f8ren / Tanums H\u00e4llristningsmuseum Undersl\u00f6s (via SHFA / University of Gothenburg)", "confidence": "0.785", "iou": 0.8037, "hausdorff_px": 14.4, "layer_summary": "fig:1 \u00b7 cup:4 \u00b7 crk:0 \u00b7 unc:6", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 49.000 103.000\" width=\"49.000px\" height=\"103.000px\" data-figure-id=\"hr_3bffe160b261_023\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"Askeladden:21289\"><g id=\"figures\"><path id=\"path_hr_3bffe160b261_023\" d=\"M 28.000,14.000 L 23.000,14.000 L 22.000,15.000 L 23.000,18.000 L 20.000,21.000 L 20.000,24.000 L 28.000,32.000 L 28.000,34.000 L 20.000,42.000 L 21.000,43.000 L 22.000,42.000 L 25.000,43.000 L 26.000,50.000 L 21.000,56.000 L 18.000,57.000 L 17.000,67.000 L 14.000,69.000 L 19.000,74.000 L 18.000,78.000 L 15.000,81.000 L 15.000,85.000 L 14.000,86.000 L 16.000,88.000 L 22.000,88.000 L 24.000,86.000 L 23.000,80.000 L 24.000,79.000 L 28.000,80.000 L 31.000,77.000 L 30.000,76.000 L 30.000,72.000 L 31.000,71.000 L 30.000,69.000 L 30.000,63.000 L 31.000,62.000 L 30.000,58.000 L 32.000,56.000 L 31.000,54.000 L 32.000,51.000 L 31.000,43.000 L 33.000,40.000 L 30.000,38.000 L 30.000,36.000 L 34.000,32.000 L 29.000,29.000 L 29.000,27.000 L 32.000,23.000 L 28.000,19.000 L 29.000,16.000 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"0.463\"><circle id=\"cupmark_000\" cx=\"31.530\" cy=\"3.180\" r=\"7.780\" /><circle id=\"cupmark_001\" cx=\"42.640\" cy=\"6.210\" r=\"2.110\" /><circle id=\"cupmark_002\" cx=\"38.680\" cy=\"21.560\" r=\"2.820\" /><circle id=\"cupmark_003\" cx=\"39.220\" cy=\"83.360\" r=\"3.780\" /></g><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"0.533\" stroke-linecap=\"round\" stroke-linejoin=\"round\" /><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"0.463\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 6.000,0.000 L 1.000,11.000 L 1.000,15.000 L 5.000,19.000 L 1.000,23.000 L 3.000,24.000 L 3.000,31.000 L 0.000,32.000 L 4.000,34.000 L 2.000,40.000 L 3.000,53.000 L 1.000,54.000 L 4.000,55.000 L 3.000,62.000 L 8.000,79.000 L 2.000,80.000 L 5.000,81.000 L 5.000,84.000 L 0.000,89.000 L 11.000,87.000 L 12.000,92.000 L 9.000,94.000 L 11.000,93.000 L 12.000,95.000 L 12.000,82.000 L 5.000,74.000 L 3.000,53.000 L 6.000,51.000 L 10.000,52.000 L 11.000,50.000 L 4.000,52.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_001\" d=\"M 43.000,22.000 L 33.000,27.000 L 37.000,31.000 L 36.000,34.000 L 38.000,36.000 L 34.000,44.000 L 39.000,44.000 L 38.000,52.000 L 34.000,51.000 L 34.000,47.000 L 34.000,51.000 L 38.000,53.000 L 38.000,59.000 L 34.000,61.000 L 33.000,59.000 L 36.000,75.000 L 33.000,80.000 L 27.000,83.000 L 24.000,95.000 L 27.000,86.000 L 32.000,91.000 L 33.000,87.000 L 36.000,87.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_002\" d=\"M 18.000,43.000 L 21.000,50.000 L 14.000,56.000 L 16.000,57.000 L 15.000,64.000 L 11.000,67.000 L 15.000,75.000 L 14.000,79.000 L 15.000,77.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_003\" d=\"M 46.000,5.000 L 44.000,10.000 L 35.000,11.000 L 43.000,10.000 L 43.000,13.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_004\" d=\"M 31.000,14.000 L 31.000,17.000 L 33.000,19.000 L 34.000,17.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_005\" d=\"M 41.000,0.000 L 39.000,3.000 L 46.000,1.000\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_b6a8b964c77a_014", "region_label": "Bohusl\u00e4n / Tanum \u00b7 SE", "site": "Tegneby Skattekl\u00e5van Tanum / Tanum 65:1", "site_panel_id": "L1968:7500 (Tanum 65:1)", "coordinates_str": "58.68532, 11.33043 (centroid)", "motif_str": "vessel / bronze_age_ship", "size_str": "389.32 x 164.04 px (uncalibrated)", "scale_calibrated": false, "period": "bronze_age_agrarian", "dating_str": "1700 BCE \u2013 500 BCE (shoreline_displacement)", "licence": "CC BY 4.0", "rights_holder": "RockCare / SHFA (via SHFA / University of Gothenburg)", "confidence": "0.544", "iou": 0.8038, "hausdorff_px": 95.8, "layer_summary": "fig:1 \u00b7 cup:2 \u00b7 crk:2 \u00b7 unc:1", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 484.000 259.000\" width=\"484.000px\" height=\"259.000px\" data-figure-id=\"hr_b6a8b964c77a_014\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"L1968:7500 (Tanum 65:1)\"><g id=\"figures\"><path id=\"path_hr_b6a8b964c77a_014\" d=\"M 45.931,144.353 L 50.305,157.476 L 56.866,164.038 L 56.866,168.412 L 61.241,170.599 L 63.428,177.161 L 83.112,192.471 L 98.423,199.032 L 104.984,199.032 L 111.546,203.407 L 137.792,205.594 L 148.728,209.968 L 170.599,209.968 L 199.032,203.407 L 216.530,203.407 L 223.091,199.032 L 244.963,194.658 L 255.899,188.097 L 269.022,185.909 L 279.958,179.348 L 288.706,179.348 L 308.391,172.786 L 321.514,172.786 L 352.134,164.038 L 363.070,164.038 L 380.567,157.476 L 389.316,157.476 L 402.439,150.915 L 409.001,150.915 L 430.872,137.792 L 435.247,129.043 L 435.247,120.294 L 406.813,76.551 L 409.001,67.802 L 422.124,65.615 L 426.498,59.054 L 419.937,50.305 L 404.626,52.492 L 391.503,65.615 L 391.503,80.925 L 398.065,91.861 L 404.626,96.235 L 404.626,100.610 L 409.001,102.797 L 413.375,113.733 L 417.749,115.920 L 415.562,124.669 L 406.813,129.043 L 387.129,126.856 L 380.567,139.979 L 360.883,137.792 L 356.509,142.166 L 314.952,153.102 L 299.642,153.102 L 297.455,155.289 L 290.894,155.289 L 284.332,150.915 L 275.583,155.289 L 273.396,164.038 L 260.273,164.038 L 238.401,172.786 L 229.653,172.786 L 196.845,183.722 L 168.412,188.097 L 161.851,183.722 L 166.225,166.225 L 166.225,139.979 L 164.038,133.417 L 166.225,131.230 L 166.225,111.546 L 168.412,109.358 L 164.038,98.423 L 164.038,78.738 L 161.851,76.551 L 159.663,54.679 L 155.289,45.931 L 153.102,50.305 L 139.979,50.305 L 137.792,48.118 L 118.107,50.305 L 115.920,56.866 L 124.669,69.989 L 139.979,67.802 L 144.353,80.925 L 144.353,98.423 L 146.540,100.610 L 146.540,118.107 L 148.728,120.294 L 148.728,146.540 L 146.540,148.728 L 146.540,159.663 L 139.979,170.599 L 139.979,179.348 L 137.792,181.535 L 109.358,179.348 L 89.674,170.599 L 65.615,142.166 L 67.802,133.417 L 59.054,122.481 L 54.679,122.481 L 45.931,129.043 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"2.000\"><circle id=\"cupmark_000\" cx=\"330.360\" cy=\"108.330\" r=\"15.460\" /><circle id=\"cupmark_001\" cx=\"195.270\" cy=\"125.280\" r=\"15.460\" /></g><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"2.300\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path id=\"crack_000\" d=\"M 310.580,0.000 L 244.960,24.060 L 236.210,24.060 L 234.030,17.500 L 234.030,28.430 L 201.220,41.560 L 135.600,43.740 L 113.730,50.300\" /><path id=\"crack_001\" d=\"M 45.930,59.050 L 0.000,67.800 L 13.120,67.800 L 10.940,72.180 L 30.620,69.990\" /></g><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"2.000\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 170.600,45.930 L 185.910,45.930\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_bf6bc9b776a6_013", "region_label": "N\u00e4mforsen \u00b7 SE", "site": "N\u00e4mforsen Lax\u00f6n A5a_b / \u00c5dals-Liden 193:1", "site_panel_id": "L1935:5803 (\u00c5dals-Liden 193:1)", "coordinates_str": "63.44038, 16.88654 (manifest_record)", "motif_str": "animal / elk_moose", "size_str": "39.0 x 34.0 px (uncalibrated)", "scale_calibrated": false, "period": "stone_age_hunter", "dating_str": "4200 BCE \u2013 2000 BCE (shoreline_displacement)", "licence": "CC BY 4.0", "rights_holder": "Bertilsson, Catarina / SHFA (via SHFA / University of Gothenburg)", "confidence": "0.692", "iou": 0.5941, "hausdorff_px": 21.5, "layer_summary": "fig:1 \u00b7 cup:1 \u00b7 crk:0 \u00b7 unc:6", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 68.000 63.000\" width=\"68.000px\" height=\"63.000px\" data-figure-id=\"hr_bf6bc9b776a6_013\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"L1935:5803 (\u00c5dals-Liden 193:1)\"><g id=\"figures\"><path id=\"path_hr_bf6bc9b776a6_013\" d=\"M 14.000,44.000 L 16.000,47.000 L 19.000,48.000 L 23.000,48.000 L 24.000,47.000 L 21.000,44.000 L 16.000,44.000 L 15.000,43.000 Z M 50.000,14.000 L 41.000,20.000 L 39.000,20.000 L 35.000,24.000 L 33.000,29.000 L 28.000,33.000 L 31.000,44.000 L 34.000,47.000 L 35.000,46.000 L 45.000,46.000 L 46.000,47.000 L 53.000,40.000 L 51.000,38.000 L 48.000,38.000 L 46.000,33.000 L 42.000,32.000 L 39.000,29.000 L 39.000,27.000 L 43.000,24.000 L 43.000,22.000 L 47.000,18.000 L 51.000,16.000 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"0.350\"><circle id=\"cupmark_000\" cx=\"13.920\" cy=\"13.680\" r=\"2.820\" /></g><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"0.402\" stroke-linecap=\"round\" stroke-linejoin=\"round\" /><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"0.350\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 27.000,0.000 L 25.000,3.000 L 27.000,11.000 L 32.000,12.000 L 32.000,16.000 L 28.000,17.000 L 23.000,12.000 L 20.000,18.000 L 15.000,19.000 L 9.000,13.000 L 14.000,20.000 L 26.000,16.000 L 29.000,20.000 L 27.000,26.000 L 22.000,24.000 L 14.000,30.000 L 9.000,24.000 L 2.000,23.000 L 5.000,19.000 L 8.000,19.000 L 6.000,18.000 L 7.000,15.000 L 2.000,16.000 L 5.000,19.000 L 1.000,24.000 L 6.000,25.000 L 6.000,29.000 L 3.000,31.000 L 6.000,29.000 L 9.000,31.000 L 10.000,27.000 L 14.000,30.000 L 9.000,34.000 L 11.000,35.000 L 10.000,39.000 L 7.000,39.000 L 4.000,36.000 L 5.000,34.000 L 1.000,37.000 L 4.000,36.000 L 7.000,39.000 L 4.000,44.000 L 0.000,42.000 L 6.000,45.000 L 2.000,48.000 L 0.000,47.000 L 7.000,47.000 L 5.000,43.000 L 8.000,39.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_001\" d=\"M 50.000,47.000 L 41.000,52.000 L 34.000,53.000 L 31.000,57.000 L 29.000,53.000 L 33.000,49.000 L 19.000,52.000 L 16.000,49.000 L 12.000,51.000 L 11.000,48.000 L 12.000,53.000 L 10.000,55.000 L 6.000,54.000 L 3.000,50.000 L 5.000,54.000 L 1.000,56.000 L 0.000,52.000 L 0.000,58.000 L 11.000,62.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_002\" d=\"M 1.000,0.000 L 3.000,6.000 L 0.000,8.000 L 4.000,7.000 L 6.000,9.000 L 12.000,6.000 L 18.000,7.000 L 21.000,3.000 L 20.000,0.000 L 21.000,2.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_003\" d=\"M 64.000,12.000 L 54.000,17.000 L 54.000,20.000 L 57.000,21.000 L 54.000,18.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_004\" d=\"M 63.000,37.000 L 62.000,43.000 L 59.000,41.000 L 55.000,42.000 L 53.000,45.000 L 55.000,49.000 L 51.000,52.000 L 51.000,55.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_005\" d=\"M 55.000,32.000 L 53.000,35.000 L 48.000,33.000 L 53.000,35.000\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_ec695caf7947_008", "region_label": "Vingen \u00b7 NO", "site": "Vingen, Bremanger", "site_panel_id": "Askeladden:117465", "coordinates_str": "61.82641, 5.31231 (centroid)", "motif_str": "animal / quadruped_other", "size_str": "53.0 x 47.0 px (uncalibrated)", "scale_calibrated": false, "period": "stone_age_hunter", "dating_str": "5000 BCE \u2013 4000 BCE (radiocarbon_14c)", "licence": "CC BY-SA 4.0", "rights_holder": "Universitetsmuseet i Bergen", "confidence": "0.595", "iou": 0.8508, "hausdorff_px": 13.7, "layer_summary": "fig:1 \u00b7 cup:0 \u00b7 crk:1 \u00b7 unc:2", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 82.000 76.000\" width=\"82.000px\" height=\"76.000px\" data-figure-id=\"hr_ec695caf7947_008\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"Askeladden:117465\"><g id=\"figures\"><path id=\"path_hr_ec695caf7947_008\" d=\"M 19.000,14.000 L 18.000,15.000 L 18.000,29.000 L 16.000,32.000 L 14.000,32.000 L 17.000,35.000 L 37.000,39.000 L 40.000,41.000 L 57.000,44.000 L 58.000,45.000 L 58.000,49.000 L 55.000,57.000 L 55.000,60.000 L 57.000,61.000 L 61.000,58.000 L 61.000,49.000 L 65.000,39.000 L 65.000,34.000 L 66.000,33.000 L 66.000,26.000 L 67.000,24.000 L 65.000,20.000 L 63.000,20.000 L 63.000,24.000 L 60.000,30.000 L 60.000,38.000 L 57.000,41.000 L 34.000,35.000 L 24.000,34.000 L 22.000,32.000 L 22.000,21.000 L 21.000,20.000 L 21.000,16.000 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"0.369\" /><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"0.424\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path id=\"crack_000\" d=\"M 0.000,72.000 L 22.000,72.000\" /></g><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"0.369\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 20.000,70.000 L 40.000,73.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_001\" d=\"M 8.000,70.000 L 0.000,71.000 L 7.000,71.000\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_47622b24f227_004", "region_label": "Tr\u00f8ndelag \u00b7 NO", "site": "Evenhus", "site_panel_id": "Askeladden:63778", "coordinates_str": "63.55450, 10.67789 (centroid)", "motif_str": "vessel / stone_age_boat", "size_str": "110.0 x 48.0 px (uncalibrated)", "scale_calibrated": false, "period": "stone_age_hunter", "dating_str": "5000 BCE \u2013 2000 BCE (shoreline_displacement)", "licence": "Public domain", "rights_holder": "Public Domain / Anonymous rock carving dating from Nordic Bronze Age ; tracing paper work in situ by Th. Petersen , final drawning by Gutorm Gjessing.", "confidence": "0.544", "iou": 0.6503, "hausdorff_px": 29.0, "layer_summary": "fig:1 \u00b7 cup:0 \u00b7 crk:1 \u00b7 unc:0", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 139.000 77.000\" width=\"139.000px\" height=\"77.000px\" data-figure-id=\"hr_47622b24f227_004\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"Askeladden:63778\"><g id=\"figures\"><path id=\"path_hr_47622b24f227_004\" d=\"M 121.000,16.000 L 119.000,14.000 L 116.000,14.000 L 109.000,22.000 L 103.000,24.000 L 95.000,24.000 L 87.000,26.000 L 49.000,26.000 L 48.000,25.000 L 39.000,26.000 L 35.000,25.000 L 34.000,26.000 L 27.000,26.000 L 21.000,28.000 L 15.000,28.000 L 14.000,29.000 L 15.000,30.000 L 20.000,30.000 L 33.000,27.000 L 43.000,27.000 L 46.000,36.000 L 48.000,55.000 L 49.000,56.000 L 50.000,55.000 L 49.000,42.000 L 48.000,41.000 L 48.000,36.000 L 46.000,32.000 L 46.000,28.000 L 47.000,27.000 L 55.000,27.000 L 57.000,29.000 L 57.000,34.000 L 58.000,35.000 L 58.000,43.000 L 59.000,44.000 L 58.000,56.000 L 60.000,57.000 L 59.000,60.000 L 19.000,59.000 L 19.000,61.000 L 50.000,62.000 L 51.000,61.000 L 82.000,61.000 L 89.000,59.000 L 114.000,59.000 L 118.000,60.000 L 121.000,58.000 L 124.000,58.000 L 124.000,52.000 L 121.000,44.000 L 121.000,28.000 L 120.000,27.000 L 120.000,18.000 Z M 118.000,20.000 L 119.000,36.000 L 121.000,37.000 L 120.000,40.000 L 121.000,55.000 L 119.000,57.000 L 106.000,57.000 L 105.000,56.000 L 104.000,57.000 L 85.000,57.000 L 84.000,58.000 L 72.000,59.000 L 71.000,60.000 L 64.000,60.000 L 60.000,58.000 L 60.000,29.000 L 61.000,28.000 L 88.000,28.000 L 89.000,27.000 L 105.000,26.000 L 111.000,24.000 L 115.000,19.000 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"0.625\" /><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"0.719\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path id=\"crack_000\" d=\"M 119.000,21.000 L 120.000,39.000\" /></g><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"0.625\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\" /></svg>"}];
const SECTION_NAME = "True-Scale Multi-Layer Specimens (mm)";
const candidates = page.children.filter(n => n.type === "SECTION" &&
  normalizedName(n.name) === normalizedName(SECTION_NAME) && !PROTECTED_IDS.has(n.id));
if (candidates.length !== 1) throw new Error("Expected one editable specimen section: " + SECTION_NAME);
const section = candidates[0];
const root = section.findOne(n => n.type === "FRAME" && n.name === "ContentRoot");
const grid = section.findOne(n => n.type === "FRAME" && n.name === "SpecimenGrid");
if (!root || !grid) throw new Error("SpecimenGrid or ContentRoot not found");

const importedSummary = [];
const existingCards = new Set(grid.children.map(n => n.name));
const skippedSpecimens = [];

for (const s of SPECS) {
  const name = "Specimen/" + s.figure_id;
  if (existingCards.has(name)) { skippedSpecimens.push(s.figure_id); continue; }
  existingCards.add(name);
  const card = makeCard(grid, name, { pad: 20, gap: 14, width: 640 });

  const badgeRow = track(figma.createAutoLayout("HORIZONTAL", { name: "Badges", itemSpacing: 8 }));
  badgeRow.fills = [];
  card.appendChild(badgeRow);
  badgeRow.layoutSizingHorizontal = "HUG";
  badgeRow.layoutSizingVertical = "HUG";
  makeBadge(badgeRow, s.region_label, "fjord", "fjordTint");
  makeBadge(badgeRow, s.period, "inkSec", "subtleBg");
  if (s.iou !== null) {
    const fg = s.iou >= 0.65 ? "pine" : "amber";
    const bg = s.iou >= 0.65 ? "pineTint" : "amberTint";
    makeBadge(badgeRow, "IoU " + s.iou.toFixed(3), fg, bg);
  }
  makeBadge(badgeRow, s.scale_calibrated ? "CALIBRATED mm" : "PIXEL SPACE", s.scale_calibrated ? "pine" : "amber", s.scale_calibrated ? "pineTint" : "amberTint");

  addText(card, s.figure_id, {
    family: "IBM Plex Mono",
    style: "SemiBold",
    size: 13,
    color: C.ochre,
    lh: { value: 18, unit: "PIXELS" },
    width: 600
  });
  addText(card, s.site, {
    family: "Newsreader",
    style: "SemiBold",
    size: 20,
    color: C.ink,
    lh: { value: 26, unit: "PIXELS" },
    width: 600
  });

  const viewport = track(figma.createFrame());
  viewport.name = "SVG_Viewport/" + s.figure_id;
  viewport.resize(600, 250);
  viewport.fills = [{ type: "SOLID", color: C.viewportBg }];
  viewport.strokes = [{ type: "SOLID", color: C.border }];
  viewport.strokeWeight = 1;
  viewport.strokeAlign = "INSIDE";
  viewport.cornerRadius = 8;
  viewport.clipsContent = true;
  card.appendChild(viewport);
  viewport.layoutSizingHorizontal = "FIXED";
  viewport.layoutSizingVertical = "FIXED";

  const svgNode = track(figma.createNodeFromSvg(s.svg));
  svgNode.name = s.figure_id + "_layers";
  const maxW = 552, maxH = 200;
  const sc = Math.min(maxW / Math.max(svgNode.width, 1), maxH / Math.max(svgNode.height, 1));
  svgNode.resize(Math.max(1, svgNode.width * sc), Math.max(1, svgNode.height * sc));
  viewport.appendChild(svgNode);
  svgNode.x = Math.round((600 - svgNode.width) / 2);
  svgNode.y = Math.round((250 - svgNode.height) / 2);

  // Ensure uncertain dashed vectors stay visually dashed in Figma
  const uncGroup = svgNode.findOne(n => n.name === "uncertain");
  if (uncGroup && "findAllWithCriteria" in uncGroup) {
    for (const v of uncGroup.findAllWithCriteria({ types: ["VECTOR"] })) {
      if (!v.dashPattern || v.dashPattern.length === 0) {
        v.dashPattern = [3, 3];
      }
    }
  }

  const metaRows = [
    { k: "Askeladden / FMIS ID", v: s.site_panel_id },
    { k: "EPSG:4326 Coords", v: s.coordinates_str },
    { k: "Period / Dating", v: s.dating_str || s.period },
    { k: "Motif (Taxonomy)", v: s.motif_str },
    { k: "Size / Calibration", v: s.size_str },
    { k: "Licence / Holder", v: s.licence + " · " + s.rights_holder.slice(0, 26) },
    { k: "Confidence & Layers", v: "conf=" + s.confidence + " · " + s.layer_summary },
    { k: "Dual-Trace QA", v: s.iou !== null ? ("IoU=" + s.iou.toFixed(4) + " · Hausdorff=" + s.hausdorff_px + " px") : "Single-trace verified" }
  ];

  for (let i = 0; i < metaRows.length; i++) {
    const mr = metaRows[i];
    const rFrame = track(figma.createAutoLayout("HORIZONTAL", {
      name: "Meta/" + mr.k,
      paddingTop: 5,
      paddingBottom: 5,
      paddingLeft: 8,
      paddingRight: 8,
      itemSpacing: 10
    }));
    rFrame.primaryAxisAlignItems = "SPACE_BETWEEN";
    rFrame.counterAxisAlignItems = "CENTER";
    rFrame.fills = [{ type: "SOLID", color: i % 2 === 0 ? C.viewportBg : C.cardBg }];
    rFrame.cornerRadius = 5;
    card.appendChild(rFrame);
    rFrame.layoutSizingHorizontal = "FILL";
    rFrame.layoutSizingVertical = "HUG";

    addText(rFrame, mr.k, {
      family: "IBM Plex Sans",
      style: "Medium",
      size: 11,
      color: C.inkMuted,
      lh: { value: 15, unit: "PIXELS" },
      width: 165
    });
    const mv = addText(rFrame, mr.v, {
      family: "IBM Plex Mono",
      style: "Regular",
      size: 11,
      color: C.ink,
      lh: { value: 15, unit: "PIXELS" },
      width: 395
    });
    mv.textAlignHorizontal = "RIGHT";
  }

  const layerNames = "children" in svgNode ? svgNode.children.map(c => c.name) : [];
  importedSummary.push({ figure_id: s.figure_id, svgNodeId: svgNode.id, layers: layerNames });
}

const linkedPaintSlots = await linkCreatedPaintStyles();
section.resizeWithoutConstraints(1400, Math.ceil(root.height));
return {
  success: true,
  linkedPaintSlots,
  imported: importedSummary,
  skipped: skippedSpecimens,
  sectionBounds: { x: section.x, y: section.y, width: section.width, height: section.height },
  createdCount: createdNodeIds.length
};
