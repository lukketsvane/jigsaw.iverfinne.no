// Idempotent component-set batch append for 42:17 (collection)
// Category: animals | Set ID: 28:9945 | Batch: batch_035_animals

const SET_ID = "28:9945";
const SECTION_ID = "42:17";
const ITEMS = [{"figure_id": "hr_ada5c0526a5c_006", "variant_name": "Property 1=hr_ada5c0526a5c_006_quadruped_other_NO_Vingen_Bremanger", "description": "Vingen, Bremanger (NO) | quadruped_other | Late Mesolithic \u2014 Vingen Hunter-Gatherer (Excavation 14C) | unimus:unimus:UM:13120496 | 61.8264,5.3123 | CC BY-SA 4.0", "d": "M 73.1 26.1 L 71.9 19.2 L 64.2 14.0 L 60.8 10.8 L 54.4 6.9 L 45.8 0.0 L 40.9 1.0 L 31.5 5.7 L 18.7 10.1 L 5.2 12.8 L 1.2 12.8 L 0.0 13.5 L 1.2 14.8 L 3.4 14.8 L 19.2 12.3 L 34.5 6.6 L 40.9 3.4 L 45.3 2.7 L 67.7 18.7 L 69.7 20.9 L 70.4 23.9 L 69.7 37.7 L 70.6 38.6 L 72.4 36.9 Z M 77.3 25.8 L 76.3 38.4 L 77.0 40.4 L 78.3 40.4 L 79.3 39.6 L 80.0 27.3 L 80.0 26.1 Z"}, {"figure_id": "hr_c734ce9946fb_005", "variant_name": "Property 1=hr_c734ce9946fb_005_quadruped_other_NO_Lyngrabben_4_7f_Lyngrabben_4_7f_Vingen_Lyngrab", "description": "Lyngrabben 4:7f / Lyngrabben 4:7f (Vingen Lyngrabben 7) / Askeladden 145525-7 (NO) | quadruped_other | Late Mesolithic \u2014 Vingen Hunter-Gatherer (Excavation 14C) | shfa:shfa_134431 | 61.8269,5.3155 | CC BY 4.0", "d": "M 0.0 34.1 L 5.9 36.7 L 11.1 36.7 L 15.1 35.4 L 19.7 32.8 L 30.8 24.3 L 39.3 20.3 L 48.5 20.3 L 65.6 29.5 L 70.2 30.8 L 76.7 30.8 L 78.0 30.2 L 80.0 27.5 L 80.0 24.3 L 76.7 20.3 L 68.2 14.4 L 47.2 3.3 L 36.7 0.0 L 25.6 0.0 L 19.7 2.6 L 14.4 7.2 L 2.6 26.2 Z"}, {"figure_id": "hr_ecca9c9f48fc_008", "variant_name": "Property 1=hr_ecca9c9f48fc_008_quadruped_other_NO_Vingen_Bremanger", "description": "Vingen, Bremanger (NO) | quadruped_other | Late Mesolithic \u2014 Vingen Hunter-Gatherer (Excavation 14C) | unimus:unimus:UM:13120527 | 61.8264,5.3123 | CC BY-SA 4.0", "d": "M 57.7 2.8 L 58.4 3.5 L 58.4 8.3 L 59.8 11.8 L 59.8 15.3 L 61.2 19.5 L 63.3 20.2 L 62.6 12.5 L 61.2 9.0 L 61.2 4.2 L 60.5 1.4 L 59.1 0.0 L 57.7 0.7 Z M 49.4 4.9 L 54.3 20.9 L 54.3 27.1 L 45.2 45.2 L 41.0 50.8 L 21.6 69.6 L 13.9 74.4 L 5.6 77.2 L 0.7 77.9 L 0.0 78.6 L 0.7 80.0 L 10.4 77.9 L 20.2 73.7 L 26.4 68.9 L 41.0 55.0 L 48.7 44.5 L 57.0 25.0 L 57.0 22.3 L 53.6 13.2 L 52.2 7.7 L 52.2 4.2 L 50.8 1.4 L 49.4 2.1 Z"}, {"figure_id": "hr_92ebebbc0838_014", "variant_name": "Property 1=hr_92ebebbc0838_014_quadruped_other_NO_Vingen_Bremanger", "description": "Vingen, Bremanger (NO) | quadruped_other | Late Mesolithic \u2014 Vingen Hunter-Gatherer (Excavation 14C) | unimus:unimus:UM:13120531 | 61.8264,5.3123 | CC BY-SA 4.0", "d": "M 0.0 5.4 L 2.7 8.1 L 23.1 10.8 L 35.3 14.9 L 55.6 14.9 L 58.3 17.6 L 61.0 17.6 L 65.1 21.7 L 65.1 24.4 L 61.0 27.1 L 55.6 28.5 L 46.1 28.5 L 38.0 25.8 L 27.1 27.1 L 24.4 35.3 L 28.5 35.3 L 32.5 38.0 L 42.0 38.0 L 47.5 40.7 L 69.2 40.7 L 78.6 31.2 L 80.0 25.8 L 78.6 20.3 L 70.5 8.1 L 54.2 6.8 L 50.2 4.1 L 35.3 4.1 L 20.3 0.0 L 9.5 0.0 Z"}, {"figure_id": "hr_021510d7e5a0_004", "variant_name": "Property 1=hr_021510d7e5a0_004_quadruped_other_NO_Storakeren_5_4b_Storakeren_5_4b_Vingen_Storake", "description": "Stor\u00e5keren 5:4b / Stor\u00e5keren 5:4b (Vingen Stor\u00e5keren 4) / Askeladden 137171-4 (NO) | quadruped_other | Late Mesolithic \u2014 Vingen Hunter-Gatherer (Excavation 14C) | shfa:shfa_134416 | 61.8273,5.3146 | CC BY 4.0", "d": "M 7.7 0.0 L 7.7 6.6 L 3.3 17.5 L 0.0 20.8 L 0.0 23.0 L 6.6 34.0 L 11.0 47.1 L 11.0 52.6 L 12.1 53.7 L 12.1 72.3 L 11.0 74.5 L 19.7 78.9 L 27.4 80.0 L 30.7 78.9 L 35.1 74.5 L 39.5 65.8 L 43.8 49.3 L 43.8 42.7 L 40.5 35.1 L 29.6 21.9 L 27.4 17.5 L 27.4 12.1 L 15.3 1.1 Z"}, {"figure_id": "hr_b11f7e27d6bf_009", "variant_name": "Property 1=hr_b11f7e27d6bf_009_quadruped_other_SE_Ostra_Eneby_84_1", "description": "\u00d6stra Eneby 84:1 (SE) | quadruped_other | Nordic Bronze Age Agrarian Tradition (Jordbruksristninger) | shfa:shfa_136622 | 58.5973,16.1031 | CC BY 4.0", "d": "M 0.8 0.0 L 0.0 0.8 L 0.0 5.5 L 3.2 7.9 L 5.5 12.7 L 8.7 15.8 L 11.9 17.4 L 14.3 20.6 L 19.0 23.0 L 22.2 26.9 L 26.1 28.5 L 30.9 34.9 L 30.9 40.4 L 34.1 43.6 L 37.2 49.9 L 42.8 53.9 L 44.4 53.1 L 46.7 53.1 L 48.3 54.7 L 52.3 53.9 L 53.9 57.0 L 60.2 63.4 L 62.6 63.4 L 67.3 67.3 L 67.3 70.5 L 72.1 74.5 L 72.1 76.0 L 78.4 80.0 L 79.2 79.2 L 73.7 74.5 L 72.9 71.3 L 68.9 67.3 L 68.1 65.0 L 64.2 61.0 L 61.8 61.0 L 58.6 59.4 L 49.9 47.5 L 46.7 49.9 L 45.1 49.9 L 43.6 48.3 L 39.6 49.1 L 37.2 46.7 L 36.4 37.2 L 38.0 35.6 L 42.0 36.4 L 45.1 40.4 L 47.5 45.1 L 48.3 44.4 L 46.7 38.0 L 40.4 32.5 L 38.8 27.7 L 34.1 26.1 L 29.3 21.4 L 23.8 19.0 L 21.4 19.0 L 15.8 15.0 L 14.3 10.3 L 12.7 8.7 L 9.5 8.7 Z"}, {"figure_id": "hr_42134594c52d_014", "variant_name": "Property 1=hr_42134594c52d_014_fish_SE_Namforsen_Laxon_A6b_Adals_Liden_193_1", "description": "N\u00e4mforsen Lax\u00f6n A6b / \u00c5dals-Liden 193:1 (SE) | fish | Stone Age Hunter-Gatherer \u2014 N\u00e4mforsen (Gjerde 2010; Forsberg 1993) | shfa:shfa_120132 | 63.4404,16.8865 | CC BY 4.0", "d": "M 71.5 0.0 L 69.8 1.7 L 63.0 0.0 L 51.1 15.3 L 44.3 18.7 L 39.1 18.7 L 37.4 22.1 L 44.3 25.5 L 52.8 17.0 L 61.3 15.3 L 64.7 6.8 L 74.9 6.8 L 80.0 1.7 L 78.3 0.0 Z M 8.5 34.0 L 1.7 39.1 L 1.7 46.0 L 0.0 47.7 L 1.7 51.1 L 6.8 51.1 L 11.9 46.0 L 18.7 46.0 L 20.4 47.7 L 23.8 40.9 L 20.4 35.7 L 15.3 34.0 L 15.3 28.9 L 25.5 17.0 L 23.8 15.3 L 8.5 28.9 Z"}];

const page = await figma.getNodeByIdAsync("27:338");
if (!page || page.type !== "PAGE") throw new Error("Page 27:338 not found");
await figma.setCurrentPageAsync(page);

const [section, compSet] = await Promise.all([
  figma.getNodeByIdAsync(SECTION_ID),
  figma.getNodeByIdAsync(SET_ID)
]);
if (!section || section.type !== "SECTION") throw new Error("Section 42:17 not found");
if (!compSet || compSet.type !== "COMPONENT_SET" || compSet.parent.id !== section.id) throw new Error("Unexpected destination: " + SET_ID);
const inkStyles = (await figma.getLocalPaintStylesAsync()).filter(s => s.name === "Ink");
if (inkStyles.length !== 1) throw new Error("Expected one local Ink paint style; no components created");
const inkStyle = inkStyles[0];

// Detect existing count & deduplicate by variant name
const existingCount = compSet.children.length;
const existingNames = new Set(compSet.children.map(c => c.name));
const cols = 10;

const createdNodeIds = [];
const skippedNames = [];
let idx = existingCount;

for (const item of ITEMS) {
  if (existingNames.has(item.variant_name)) {
    skippedNames.push(item.variant_name);
    continue;
  }

  const vec = figma.createVector();
  vec.name = "path_" + item.figure_id;
  vec.vectorPaths = [{
    windingRule: "EVENODD",
    data: item.d
  }];
  await vec.setFillStyleIdAsync(inkStyle.id);
  vec.strokes = [];

  // Normalize to max 80px box preserving aspect ratio
  const maxDim = Math.max(vec.width, vec.height, 1);
  if (maxDim > 80.5 || maxDim < 79.5) {
    const sc = 80.0 / maxDim;
    vec.resize(Math.max(1, vec.width * sc), Math.max(1, vec.height * sc));
  }
  const vw = Math.max(1, Math.round(vec.width * 100) / 100);
  const vh = Math.max(1, Math.round(vec.height * 100) / 100);

  const comp = figma.createComponent();
  comp.name = item.variant_name;
  if (item.description) comp.description = item.description;
  comp.resize(vw, vh);
  comp.fills = [];
  comp.clipsContent = false;
  comp.appendChild(vec);
  vec.x = 0;
  vec.y = 0;

  const col = idx % cols;
  const row = Math.floor(idx / cols);
  compSet.appendChild(comp);
  comp.x = Math.round((20 + col * 118 + (80 - vw) / 2) * 100) / 100;
  comp.y = Math.round((20 + row * 134 + (80 - vh) / 2) * 100) / 100;

  existingNames.add(item.variant_name);
  createdNodeIds.push(comp.id);
  idx++;
}

// Resize COMPONENT_SET using exact verified grid formula
const totalChildren = compSet.children.length;
const rows = Math.max(1, Math.ceil(totalChildren / cols));
const setW = totalChildren < cols ? Math.max(compSet.width, 20 + Math.max(0, totalChildren - 1) * 118 + 80 + 20) : 1182;
const setH = 120 + Math.max(0, rows - 1) * 134;
compSet.resizeWithoutConstraints(setW, setH);

// Ensure 42:17 height accommodates expanded set without clipping
const neededSectionH = Math.ceil(compSet.y + compSet.height + 200);
if (neededSectionH > section.height || section.width < 7927) {
  section.resizeWithoutConstraints(Math.max(7927, section.width), Math.max(section.height, neededSectionH));
}

return {
  success: true,
  batch: "batch_035_animals",
  category: "animals",
  setId: compSet.id,
  addedCount: createdNodeIds.length,
  skippedCount: skippedNames.length,
  totalInSet: compSet.children.length,
  setBounds: { x: compSet.x, y: compSet.y, w: compSet.width, h: compSet.height },
  sectionBounds: { w: section.width, h: section.height },
  createdNodeIds
};
