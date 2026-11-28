
const PAGE_ID = "27:338";
const PROTECTED_IDS = new Set(["42:18", "42:17", "72:953"]);

const page = await figma.getNodeByIdAsync(PAGE_ID);
if (!page || page.type !== "PAGE") {
  throw new Error("Target page 27:338 not found");
}
await figma.setCurrentPageAsync(page);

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

const createdNodeIds = [];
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

function createEditorialSection(name, x, y, width) {
  for (const ch of [...page.children]) {
    if (!PROTECTED_IDS.has(ch.id) && ch.name === name) {
      ch.remove();
    }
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

const SPECS = [{"figure_id": "hr_886669ca830d_020", "region_label": "Alta \u00b7 NO", "site": "Hjemmeluft Bergheim / Askeladden 68067-1", "site_panel_id": "Askeladden:68067-1", "coordinates_str": "69.95357, 23.19839 (centroid)", "motif_str": "symbol / geometric_spiral", "size_str": "126.67 x 170.0 px (uncalibrated)", "scale_calibrated": false, "period": "stone_age_hunter", "dating_str": "5200 BCE \u2013 200 BCE (shoreline_displacement)", "licence": "CC BY 4.0", "rights_holder": "Evers, Dietrich / Tanums H\u00e4llristningsmuseum Undersl\u00f6s (via SHFA / University of Gothenburg)", "confidence": "0.663", "iou": 0.4838, "hausdorff_px": 34.7, "layer_summary": "fig:1 \u00b7 cup:7 \u00b7 crk:0 \u00b7 unc:10", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 176.000 219.000\" width=\"176.000px\" height=\"219.000px\" data-figure-id=\"hr_886669ca830d_020\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"Askeladden:68067-1\"><g id=\"figures\"><path id=\"path_hr_886669ca830d_020\" d=\"M 65.000,161.667 L 68.333,165.000 L 68.333,173.333 L 75.000,181.667 L 90.000,183.333 L 95.000,178.333 L 103.333,180.000 L 115.000,193.333 L 120.000,188.333 L 115.000,183.333 L 115.000,173.333 L 121.667,171.667 L 126.667,166.667 L 126.667,161.667 L 123.333,158.333 L 121.667,160.000 L 110.000,158.333 L 108.333,163.333 L 103.333,166.667 L 96.667,166.667 L 95.000,168.333 L 83.333,166.667 L 80.000,163.333 L 80.000,158.333 L 83.333,155.000 L 78.333,150.000 L 71.667,160.000 Z M 148.333,88.333 L 138.333,93.333 L 130.000,105.000 L 131.667,108.333 L 136.667,105.000 L 143.333,106.667 L 143.333,111.667 L 136.667,120.000 L 136.667,123.333 L 135.000,125.000 L 131.667,125.000 L 128.333,121.667 L 125.000,123.333 L 125.000,130.000 L 130.000,135.000 L 128.333,148.333 L 136.667,158.333 L 140.000,153.333 L 145.000,151.667 L 145.000,148.333 L 136.667,140.000 L 136.667,136.667 L 143.333,133.333 L 143.333,120.000 L 148.333,113.333 L 148.333,101.667 L 146.667,100.000 L 150.000,91.667 Z M 130.000,126.667 L 135.000,125.000 L 138.333,128.333 L 138.333,131.667 L 133.333,133.333 L 130.000,130.000 Z M 71.667,23.333 L 65.000,31.667 L 56.667,31.667 L 50.000,38.333 L 45.000,51.667 L 38.333,50.000 L 36.667,51.667 L 36.667,55.000 L 40.000,58.333 L 40.000,61.667 L 36.667,65.000 L 38.333,71.667 L 35.000,80.000 L 28.333,88.333 L 30.000,95.000 L 33.333,98.333 L 33.333,106.667 L 30.000,111.667 L 25.000,110.000 L 23.333,111.667 L 31.667,123.333 L 35.000,120.000 L 38.333,110.000 L 43.333,108.333 L 55.000,110.000 L 58.333,113.333 L 58.333,120.000 L 55.000,126.667 L 56.667,130.000 L 66.667,140.000 L 76.667,145.000 L 78.333,141.667 L 68.333,135.000 L 68.333,126.667 L 76.667,120.000 L 78.333,103.333 L 75.000,100.000 L 73.333,91.667 L 63.333,81.667 L 58.333,80.000 L 58.333,73.333 L 60.000,71.667 L 58.333,56.667 L 63.333,55.000 L 71.667,63.333 L 73.333,61.667 L 73.333,56.667 L 70.000,53.333 L 66.667,43.333 L 66.667,38.333 L 71.667,35.000 L 71.667,26.667 L 73.333,25.000 Z M 66.667,93.333 L 70.000,93.333 L 73.333,96.667 L 71.667,105.000 L 75.000,108.333 L 75.000,113.333 L 71.667,116.667 L 66.667,116.667 L 61.667,111.667 L 61.667,106.667 L 65.000,103.333 L 63.333,98.333 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"0.985\"><circle id=\"cupmark_000\" cx=\"68.550\" cy=\"8.210\" r=\"7.810\" /><circle id=\"cupmark_001\" cx=\"172.300\" cy=\"35.670\" r=\"6.450\" /><circle id=\"cupmark_002\" cx=\"45.210\" cy=\"121.880\" r=\"6.510\" /><circle id=\"cupmark_003\" cx=\"4.410\" cy=\"126.810\" r=\"6.510\" /><circle id=\"cupmark_004\" cx=\"31.630\" cy=\"133.880\" r=\"6.580\" /><circle id=\"cupmark_005\" cx=\"9.420\" cy=\"200.510\" r=\"12.440\" /><circle id=\"cupmark_006\" cx=\"127.440\" cy=\"203.890\" r=\"7.810\" /></g><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"1.133\" stroke-linecap=\"round\" stroke-linejoin=\"round\" /><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"0.985\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 163.330,0.000 L 160.000,3.330 L 161.670,41.670 L 153.330,50.000 L 150.000,70.000 L 153.330,65.000 L 165.000,66.670 L 165.000,76.670 L 161.670,80.000 L 138.330,81.670 L 120.000,108.330 L 108.330,110.000 L 105.000,106.670 L 108.330,110.000 L 120.000,110.000 L 118.330,131.670 L 115.000,133.330 L 123.330,136.670 L 125.000,148.330 L 116.670,123.330 L 123.330,101.670 L 138.330,81.670 L 160.000,80.000 L 163.330,83.330 L 160.000,93.330 L 151.670,100.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_001\" d=\"M 51.670,131.670 L 45.000,135.000 L 50.000,136.670 L 50.000,141.670 L 45.000,145.000 L 30.000,145.000 L 21.670,136.670 L 16.670,136.670 L 15.000,143.330 L 15.000,138.330 L 21.670,136.670 L 28.330,143.330 L 26.670,146.670 L 40.000,145.000 L 45.000,153.330 L 55.000,155.000 L 53.330,163.330 L 63.330,171.670 L 65.000,181.670 L 53.330,188.330 L 58.330,188.330 L 56.670,195.000 L 51.670,193.330 L 56.670,195.000 L 63.330,183.330 L 73.330,185.000 L 83.330,198.330 L 75.000,208.330\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_002\" d=\"M 153.330,135.000 L 161.670,141.670 L 153.330,158.330 L 161.670,146.670 L 165.000,148.330 L 168.330,161.670 L 156.670,161.670 L 166.670,165.000 L 166.670,175.000 L 163.330,180.000 L 138.330,175.000 L 140.000,188.330 L 145.000,188.330 L 138.330,186.670 L 140.000,173.330 L 163.330,181.670 L 153.330,200.000 L 136.670,203.330 L 141.670,205.000 L 141.670,210.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_003\" d=\"M 43.330,1.670 L 35.000,8.330 L 40.000,5.000 L 55.000,6.670 L 56.670,16.670 L 48.330,21.670 L 40.000,15.000 L 46.670,18.330 L 48.330,31.670 L 31.670,48.330 L 21.670,65.000 L 25.000,103.330 L 16.670,113.330 L 6.670,115.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_004\" d=\"M 0.000,173.330 L 3.330,178.330 L 13.330,178.330 L 15.000,186.670 L 28.330,195.000 L 21.670,203.330 L 23.330,216.670 L 21.670,210.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_005\" d=\"M 78.330,96.670 L 83.330,103.330 L 81.670,113.330 L 90.000,123.330 L 85.000,130.000 L 80.000,126.670 L 73.330,130.000 L 81.670,131.670\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_006\" d=\"M 95.000,0.000 L 90.000,1.670 L 93.330,5.000 L 91.670,10.000 L 86.670,6.670 L 86.670,16.670 L 93.330,23.330 L 83.330,26.670\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_007\" d=\"M 81.670,143.330 L 88.330,156.670 L 96.670,145.000 L 103.330,150.000 L 110.000,148.330\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_008\" d=\"M 75.000,40.000 L 83.330,46.670 L 76.670,55.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_009\" d=\"M 75.000,68.330 L 73.330,83.330\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_3bffe160b261_023", "region_label": "\u00d8stfold \u00b7 NO", "site": "Hornes Mellom / Askeladden 21289", "site_panel_id": "Askeladden:21289", "coordinates_str": "59.20592, 11.15517 (manifest_record)", "motif_str": "vessel / bronze_age_ship", "size_str": "20.0 x 74.0 px (uncalibrated)", "scale_calibrated": false, "period": "bronze_age_agrarian", "dating_str": "1700 BCE \u2013 500 BCE (shoreline_displacement)", "licence": "CC BY 4.0", "rights_holder": "Larsen, S\u00f8ren / Tanums H\u00e4llristningsmuseum Undersl\u00f6s (via SHFA / University of Gothenburg)", "confidence": "0.785", "iou": 0.8037, "hausdorff_px": 14.4, "layer_summary": "fig:1 \u00b7 cup:4 \u00b7 crk:0 \u00b7 unc:6", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 49.000 103.000\" width=\"49.000px\" height=\"103.000px\" data-figure-id=\"hr_3bffe160b261_023\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"Askeladden:21289\"><g id=\"figures\"><path id=\"path_hr_3bffe160b261_023\" d=\"M 28.000,14.000 L 23.000,14.000 L 22.000,15.000 L 23.000,18.000 L 20.000,21.000 L 20.000,24.000 L 28.000,32.000 L 28.000,34.000 L 20.000,42.000 L 21.000,43.000 L 22.000,42.000 L 25.000,43.000 L 26.000,50.000 L 21.000,56.000 L 18.000,57.000 L 17.000,67.000 L 14.000,69.000 L 19.000,74.000 L 18.000,78.000 L 15.000,81.000 L 15.000,85.000 L 14.000,86.000 L 16.000,88.000 L 22.000,88.000 L 24.000,86.000 L 23.000,80.000 L 24.000,79.000 L 28.000,80.000 L 31.000,77.000 L 30.000,76.000 L 30.000,72.000 L 31.000,71.000 L 30.000,69.000 L 30.000,63.000 L 31.000,62.000 L 30.000,58.000 L 32.000,56.000 L 31.000,54.000 L 32.000,51.000 L 31.000,43.000 L 33.000,40.000 L 30.000,38.000 L 30.000,36.000 L 34.000,32.000 L 29.000,29.000 L 29.000,27.000 L 32.000,23.000 L 28.000,19.000 L 29.000,16.000 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"0.463\"><circle id=\"cupmark_000\" cx=\"31.530\" cy=\"3.180\" r=\"7.780\" /><circle id=\"cupmark_001\" cx=\"42.640\" cy=\"6.210\" r=\"2.110\" /><circle id=\"cupmark_002\" cx=\"38.680\" cy=\"21.560\" r=\"2.820\" /><circle id=\"cupmark_003\" cx=\"39.220\" cy=\"83.360\" r=\"3.780\" /></g><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"0.533\" stroke-linecap=\"round\" stroke-linejoin=\"round\" /><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"0.463\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 6.000,0.000 L 1.000,11.000 L 1.000,15.000 L 5.000,19.000 L 1.000,23.000 L 3.000,24.000 L 3.000,31.000 L 0.000,32.000 L 4.000,34.000 L 2.000,40.000 L 3.000,53.000 L 1.000,54.000 L 4.000,55.000 L 3.000,62.000 L 8.000,79.000 L 2.000,80.000 L 5.000,81.000 L 5.000,84.000 L 0.000,89.000 L 11.000,87.000 L 12.000,92.000 L 9.000,94.000 L 11.000,93.000 L 12.000,95.000 L 12.000,82.000 L 5.000,74.000 L 3.000,53.000 L 6.000,51.000 L 10.000,52.000 L 11.000,50.000 L 4.000,52.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_001\" d=\"M 43.000,22.000 L 33.000,27.000 L 37.000,31.000 L 36.000,34.000 L 38.000,36.000 L 34.000,44.000 L 39.000,44.000 L 38.000,52.000 L 34.000,51.000 L 34.000,47.000 L 34.000,51.000 L 38.000,53.000 L 38.000,59.000 L 34.000,61.000 L 33.000,59.000 L 36.000,75.000 L 33.000,80.000 L 27.000,83.000 L 24.000,95.000 L 27.000,86.000 L 32.000,91.000 L 33.000,87.000 L 36.000,87.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_002\" d=\"M 18.000,43.000 L 21.000,50.000 L 14.000,56.000 L 16.000,57.000 L 15.000,64.000 L 11.000,67.000 L 15.000,75.000 L 14.000,79.000 L 15.000,77.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_003\" d=\"M 46.000,5.000 L 44.000,10.000 L 35.000,11.000 L 43.000,10.000 L 43.000,13.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_004\" d=\"M 31.000,14.000 L 31.000,17.000 L 33.000,19.000 L 34.000,17.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_005\" d=\"M 41.000,0.000 L 39.000,3.000 L 46.000,1.000\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_37e814ebc448_015", "region_label": "Bohusl\u00e4n / Tanum \u00b7 SE", "site": "\u00d6verby Tossene / Tossene 29:1", "site_panel_id": "L1967:6549 (Tossene 29:1)", "coordinates_str": "58.45614, 11.39044 (manifest_record)", "motif_str": "vessel / bronze_age_ship", "size_str": "182.75 x 65.07 px (uncalibrated)", "scale_calibrated": false, "period": "bronze_age_agrarian", "dating_str": "1700 BCE \u2013 500 BCE (shoreline_displacement)", "licence": "CC BY 4.0", "rights_holder": "Brostr\u00f6m, Sven-Gunnar och Ihrestam, Kenneth / Stiftelsen f\u00f6r dokumentation av Bohusl\u00e4ns h\u00e4llristningar (via SHFA / University of Gothenburg)", "confidence": "0.624", "iou": 0.6916, "hausdorff_px": 23.7, "layer_summary": "fig:1 \u00b7 cup:3 \u00b7 crk:1 \u00b7 unc:2", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 230.000 111.000\" width=\"230.000px\" height=\"111.000px\" data-figure-id=\"hr_37e814ebc448_015\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"L1967:6549 (Tossene 29:1)\"><g id=\"figures\"><path id=\"path_hr_37e814ebc448_015\" d=\"M 204.898,81.682 L 200.744,73.376 L 193.822,70.607 L 188.284,65.069 L 179.978,66.453 L 178.593,65.069 L 178.593,59.531 L 174.440,55.378 L 170.287,55.378 L 167.518,59.531 L 163.364,59.531 L 155.058,48.456 L 146.751,45.687 L 137.060,47.071 L 125.984,59.531 L 109.371,55.378 L 102.449,55.378 L 89.989,60.916 L 84.451,59.531 L 78.913,60.916 L 78.913,63.684 L 84.451,67.838 L 85.836,66.453 L 96.911,66.453 L 103.833,63.684 L 124.600,66.453 L 128.753,71.991 L 128.753,77.529 L 127.369,78.913 L 114.909,78.913 L 113.524,77.529 L 103.833,77.529 L 96.911,74.760 L 84.451,74.760 L 67.838,70.607 L 65.069,73.376 L 69.222,78.913 L 84.451,83.067 L 98.296,83.067 L 106.602,85.836 L 152.289,87.220 L 159.211,83.067 L 163.364,74.760 L 163.364,69.222 L 167.518,67.838 L 171.671,71.991 L 178.593,71.991 L 188.284,84.451 L 195.207,87.220 L 200.744,87.220 Z M 141.213,53.993 L 148.136,53.993 L 153.673,59.531 L 157.827,73.376 L 150.904,80.298 L 142.598,78.913 L 135.676,69.222 L 135.676,58.147 Z M 159.211,24.920 L 156.442,22.151 L 155.058,23.536 L 146.751,23.536 L 127.369,30.458 L 116.293,31.842 L 112.140,34.611 L 95.527,38.764 L 76.144,48.456 L 62.300,52.609 L 31.842,67.838 L 22.151,70.607 L 26.304,77.529 L 45.687,66.453 L 55.378,65.069 L 81.682,52.609 L 89.989,51.224 L 98.296,45.687 L 117.678,41.533 L 124.600,37.380 L 153.673,30.458 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"1.035\"><circle id=\"cupmark_000\" cx=\"151.510\" cy=\"8.180\" r=\"11.590\" /><circle id=\"cupmark_001\" cx=\"201.440\" cy=\"56.660\" r=\"12.470\" /><circle id=\"cupmark_002\" cx=\"172.930\" cy=\"102.640\" r=\"11.430\" /></g><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"1.190\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path id=\"crack_000\" d=\"M 1.380,0.000 L 8.310,27.690 L 8.310,42.920 L 12.460,51.220 L 12.460,63.680 L 26.300,84.450 L 30.460,109.370\" /></g><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"1.035\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 9.690,29.070 L 9.690,40.150\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_001\" d=\"M 6.920,31.840 L 6.920,41.530\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_bf6bc9b776a6_013", "region_label": "N\u00e4mforsen \u00b7 SE", "site": "N\u00e4mforsen Lax\u00f6n A5a_b / \u00c5dals-Liden 193:1", "site_panel_id": "L1935:5803 (\u00c5dals-Liden 193:1)", "coordinates_str": "63.44038, 16.88654 (manifest_record)", "motif_str": "animal / elk_moose", "size_str": "39.0 x 34.0 px (uncalibrated)", "scale_calibrated": false, "period": "stone_age_hunter", "dating_str": "4200 BCE \u2013 2000 BCE (shoreline_displacement)", "licence": "CC BY 4.0", "rights_holder": "Bertilsson, Catarina / SHFA (via SHFA / University of Gothenburg)", "confidence": "0.692", "iou": 0.5941, "hausdorff_px": 21.5, "layer_summary": "fig:1 \u00b7 cup:1 \u00b7 crk:0 \u00b7 unc:6", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 68.000 63.000\" width=\"68.000px\" height=\"63.000px\" data-figure-id=\"hr_bf6bc9b776a6_013\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"L1935:5803 (\u00c5dals-Liden 193:1)\"><g id=\"figures\"><path id=\"path_hr_bf6bc9b776a6_013\" d=\"M 14.000,44.000 L 16.000,47.000 L 19.000,48.000 L 23.000,48.000 L 24.000,47.000 L 21.000,44.000 L 16.000,44.000 L 15.000,43.000 Z M 50.000,14.000 L 41.000,20.000 L 39.000,20.000 L 35.000,24.000 L 33.000,29.000 L 28.000,33.000 L 31.000,44.000 L 34.000,47.000 L 35.000,46.000 L 45.000,46.000 L 46.000,47.000 L 53.000,40.000 L 51.000,38.000 L 48.000,38.000 L 46.000,33.000 L 42.000,32.000 L 39.000,29.000 L 39.000,27.000 L 43.000,24.000 L 43.000,22.000 L 47.000,18.000 L 51.000,16.000 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"0.350\"><circle id=\"cupmark_000\" cx=\"13.920\" cy=\"13.680\" r=\"2.820\" /></g><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"0.402\" stroke-linecap=\"round\" stroke-linejoin=\"round\" /><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"0.350\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 27.000,0.000 L 25.000,3.000 L 27.000,11.000 L 32.000,12.000 L 32.000,16.000 L 28.000,17.000 L 23.000,12.000 L 20.000,18.000 L 15.000,19.000 L 9.000,13.000 L 14.000,20.000 L 26.000,16.000 L 29.000,20.000 L 27.000,26.000 L 22.000,24.000 L 14.000,30.000 L 9.000,24.000 L 2.000,23.000 L 5.000,19.000 L 8.000,19.000 L 6.000,18.000 L 7.000,15.000 L 2.000,16.000 L 5.000,19.000 L 1.000,24.000 L 6.000,25.000 L 6.000,29.000 L 3.000,31.000 L 6.000,29.000 L 9.000,31.000 L 10.000,27.000 L 14.000,30.000 L 9.000,34.000 L 11.000,35.000 L 10.000,39.000 L 7.000,39.000 L 4.000,36.000 L 5.000,34.000 L 1.000,37.000 L 4.000,36.000 L 7.000,39.000 L 4.000,44.000 L 0.000,42.000 L 6.000,45.000 L 2.000,48.000 L 0.000,47.000 L 7.000,47.000 L 5.000,43.000 L 8.000,39.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_001\" d=\"M 50.000,47.000 L 41.000,52.000 L 34.000,53.000 L 31.000,57.000 L 29.000,53.000 L 33.000,49.000 L 19.000,52.000 L 16.000,49.000 L 12.000,51.000 L 11.000,48.000 L 12.000,53.000 L 10.000,55.000 L 6.000,54.000 L 3.000,50.000 L 5.000,54.000 L 1.000,56.000 L 0.000,52.000 L 0.000,58.000 L 11.000,62.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_002\" d=\"M 1.000,0.000 L 3.000,6.000 L 0.000,8.000 L 4.000,7.000 L 6.000,9.000 L 12.000,6.000 L 18.000,7.000 L 21.000,3.000 L 20.000,0.000 L 21.000,2.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_003\" d=\"M 64.000,12.000 L 54.000,17.000 L 54.000,20.000 L 57.000,21.000 L 54.000,18.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_004\" d=\"M 63.000,37.000 L 62.000,43.000 L 59.000,41.000 L 55.000,42.000 L 53.000,45.000 L 55.000,49.000 L 51.000,52.000 L 51.000,55.000\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_005\" d=\"M 55.000,32.000 L 53.000,35.000 L 48.000,33.000 L 53.000,35.000\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_88cfa6fae37c_013", "region_label": "Vingen \u00b7 NO", "site": "Vingen, Bremanger", "site_panel_id": "Askeladden:117465", "coordinates_str": "61.82641, 5.31231 (centroid)", "motif_str": "animal / quadruped_other", "size_str": "173.53 x 188.68 px (uncalibrated)", "scale_calibrated": false, "period": "stone_age_hunter", "dating_str": "5000 BCE \u2013 4000 BCE (radiocarbon_14c)", "licence": "CC BY-SA 4.0", "rights_holder": "Universitetsmuseet i Bergen", "confidence": "0.595", "iou": 0.847, "hausdorff_px": 15.3, "layer_summary": "fig:1 \u00b7 cup:1 \u00b7 crk:0 \u00b7 unc:3", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 223.000 238.000\" width=\"223.000px\" height=\"238.000px\" data-figure-id=\"hr_88cfa6fae37c_013\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"Askeladden:117465\"><g id=\"figures\"><path id=\"path_hr_88cfa6fae37c_013\" d=\"M 89.519,63.352 L 86.765,66.107 L 82.633,77.124 L 78.502,82.633 L 78.502,86.765 L 72.993,93.651 L 70.238,100.537 L 63.352,104.669 L 60.598,104.669 L 53.712,99.160 L 41.317,95.028 L 35.808,99.160 L 35.808,101.914 L 42.694,110.178 L 49.580,122.573 L 57.843,129.459 L 72.993,152.872 L 77.124,173.530 L 85.388,191.434 L 86.765,210.715 L 88.142,212.092 L 92.274,210.715 L 100.537,212.092 L 103.292,209.338 L 103.292,205.206 L 100.537,199.697 L 100.537,192.811 L 96.406,183.171 L 95.028,169.398 L 84.011,147.363 L 68.861,122.573 L 68.861,118.441 L 81.256,112.932 L 84.011,103.292 L 88.142,99.160 L 90.897,88.142 L 101.914,92.274 L 118.441,92.274 L 122.573,95.028 L 123.950,92.274 L 122.573,86.765 L 115.687,81.256 L 100.537,78.502 L 97.783,75.747 L 93.651,64.729 Z M 111.555,52.334 L 115.687,55.089 L 122.573,52.334 L 125.327,55.089 L 134.968,53.712 L 139.099,56.466 L 147.363,44.071 L 137.722,38.562 L 134.968,41.317 L 132.213,41.317 L 130.836,37.185 L 126.704,37.185 L 122.573,42.694 L 119.818,42.694 L 117.064,39.939 L 117.064,37.185 L 114.309,37.185 L 111.555,39.939 Z M 42.694,27.544 L 39.939,24.790 L 37.185,26.167 L 23.413,26.167 L 23.413,33.053 L 33.053,35.808 L 41.317,35.808 L 42.694,34.431 Z M 68.861,24.790 L 68.861,28.922 L 71.616,27.544 L 100.537,27.544 L 101.914,28.922 L 134.968,28.922 L 145.986,31.676 L 147.363,30.299 L 165.267,30.299 L 166.644,31.676 L 187.302,31.676 L 195.566,34.431 L 196.943,33.053 L 195.566,30.299 L 82.633,26.167 L 81.256,24.790 L 71.616,24.790 L 70.238,23.413 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"1.071\"><circle id=\"cupmark_000\" cx=\"52.990\" cy=\"32.340\" r=\"6.550\" /></g><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"1.232\" stroke-linecap=\"round\" stroke-linejoin=\"round\" /><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"1.071\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\"><path id=\"uncertain_000\" d=\"M 92.270,90.900 L 95.030,97.780 L 85.390,114.310 L 77.120,121.200 L 72.990,119.820 L 82.630,139.100\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_001\" d=\"M 115.690,57.840 L 99.160,66.110 L 101.910,74.370 L 111.560,77.120 L 104.670,74.370\" stroke-dasharray=\"2 2\" /><path id=\"uncertain_002\" d=\"M 148.740,84.010 L 145.990,96.410\" stroke-dasharray=\"2 2\" /></g></svg>"}, {"figure_id": "hr_b9d7eb0b8623_008", "region_label": "Tr\u00f8ndelag \u00b7 NO", "site": "Leirfall", "site_panel_id": "Askeladden:26665", "coordinates_str": "63.46863, 11.16519 (centroid)", "motif_str": "symbol / footprint", "size_str": "91.03 x 185.66 px (uncalibrated)", "scale_calibrated": false, "period": "bronze_age_agrarian", "dating_str": "1700 BCE \u2013 500 BCE (typological_stylistic)", "licence": "Public domain", "rights_holder": "Public Domain / no:Theodor Petersen from NTNU VItenskapsmuseet, Trondheim", "confidence": "0.705", "iou": 0.8358, "hausdorff_px": 9.5, "layer_summary": "fig:1 \u00b7 cup:0 \u00b7 crk:0 \u00b7 unc:0", "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" viewBox=\"0 0 138.000 234.000\" width=\"138.000px\" height=\"234.000px\" data-figure-id=\"hr_b9d7eb0b8623_008\" data-scale-calibrated=\"false\" data-units=\"px\" data-scale-source=\"uncalibrated_archival_plate_no_scale_bar\" data-site-panel-id=\"Askeladden:26665\"><g id=\"figures\"><path id=\"path_hr_b9d7eb0b8623_008\" d=\"M 46.713,22.758 L 37.131,26.351 L 26.351,38.329 L 22.758,47.911 L 22.758,64.680 L 23.956,65.878 L 23.956,74.262 L 27.549,80.251 L 28.747,94.624 L 29.944,95.822 L 29.944,105.404 L 33.538,118.580 L 35.933,153.316 L 37.131,154.513 L 37.131,159.304 L 40.724,166.491 L 41.922,176.073 L 46.713,183.260 L 46.713,188.051 L 55.098,200.029 L 59.889,204.820 L 67.076,208.413 L 82.647,207.216 L 86.240,203.622 L 93.427,200.029 L 94.624,195.238 L 99.416,188.051 L 100.613,180.864 L 104.207,174.876 L 105.404,154.513 L 106.602,153.316 L 106.602,147.327 L 108.998,143.733 L 108.998,135.349 L 111.393,129.360 L 111.393,123.371 L 113.789,114.987 L 113.789,71.867 L 112.591,70.669 L 112.591,58.691 L 105.404,40.724 L 94.624,29.944 L 83.844,26.351 L 76.658,26.351 L 69.471,23.956 L 59.889,23.956 L 58.691,22.758 L 51.504,23.956 Z M 56.296,28.747 L 73.064,29.944 L 79.053,32.340 L 85.042,32.340 L 93.427,35.933 L 101.811,44.318 L 105.404,51.504 L 106.602,61.087 L 107.800,62.284 L 107.800,112.591 L 106.602,113.789 L 105.404,125.767 L 103.009,130.558 L 103.009,147.327 L 101.811,148.524 L 103.009,153.316 L 101.811,154.513 L 100.613,165.293 L 91.031,188.051 L 81.449,196.436 L 75.460,196.436 L 74.262,197.633 L 67.076,197.633 L 61.087,195.238 L 56.296,186.853 L 49.109,178.469 L 46.713,173.678 L 46.713,167.689 L 40.724,153.316 L 40.724,146.129 L 38.329,138.942 L 37.131,112.591 L 34.736,104.207 L 34.736,81.449 L 33.538,80.251 L 34.736,49.109 L 37.131,45.516 L 38.329,39.527 L 44.318,33.538 Z\" fill=\"#18181B\" fill-rule=\"evenodd\" stroke=\"none\" /></g><g id=\"cup_marks\" fill=\"#9A3412\" fill-opacity=\"0.35\" stroke=\"#9A3412\" stroke-width=\"1.053\" /><g id=\"cracks\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"1.211\" stroke-linecap=\"round\" stroke-linejoin=\"round\" /><g id=\"uncertain\" fill=\"none\" stroke=\"#6B7280\" stroke-width=\"1.053\" stroke-dasharray=\"2 2\" stroke-linecap=\"round\" /></svg>"}];
const SECTION_NAME = "True-Scale Multi-Layer Specimens (mm)";
const section = page.children.find(n => n.type === "SECTION" && n.name === SECTION_NAME && !PROTECTED_IDS.has(n.id));
if (!section) throw new Error("Section not found: " + SECTION_NAME);
const root = section.findOne(n => n.type === "FRAME" && n.name === "ContentRoot");
const grid = section.findOne(n => n.type === "FRAME" && n.name === "SpecimenGrid");
if (!root || !grid) throw new Error("SpecimenGrid or ContentRoot not found");

const importedSummary = [];

for (const s of SPECS) {
  const card = makeCard(grid, "Specimen/" + s.figure_id, { pad: 20, gap: 14, width: 640 });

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

section.resizeWithoutConstraints(1400, Math.ceil(root.height));
return {
  success: true,
  imported: importedSummary,
  sectionBounds: { x: section.x, y: section.y, width: section.width, height: section.height },
  createdCount: createdNodeIds.length
};
