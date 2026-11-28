// Reflow Figma section 42:17 (collection) into 6 clean 10-column lanes (w=7927)
// and shift Wave 1/2 editorial sections to x=8000, 9560, 11120, 12680 (y=-546).
// STRICTLY leaves 42:18 (helleristninger-tierB-thickened) untouched.

const page = await figma.getNodeByIdAsync("27:338");
if (!page || page.type !== "PAGE") throw new Error("Page 27:338 not found");
await figma.setCurrentPageAsync(page);

const section42_17 = await figma.getNodeByIdAsync("42:17");
if (!section42_17 || section42_17.type !== "SECTION") throw new Error("Section 42:17 not found");

const LANE_LAYOUT = [
  { key: "vessels",        id: "28:9582",  x: 100,  y: 100 },
  { key: "animals",        id: "28:9945",  x: 1409, y: 100 },
  { key: "human",          id: "28:10388", x: 2718, y: 100 },
  { key: "symbols",        id: "28:10537", x: 4027, y: 100 },
  { key: "unclassified",   id: "28:10554", x: 5336, y: 100 },
  { key: "tier_a_norway",  id: "28:12628", x: 6645, y: 100 },
  { key: "animals_tier_a", id: "28:12479", x: 6645, y: 722 }
];

const fetchedSets = await Promise.all(LANE_LAYOUT.map(l => figma.getNodeByIdAsync(l.id)));
const mutatedNodeIds = [];
const setsReport = [];
let maxLaneBottom = 0;

for (let i = 0; i < LANE_LAYOUT.length; i++) {
  const spec = LANE_LAYOUT[i];
  const node = fetchedSets[i];
  if (!node || node.type !== "COMPONENT_SET") {
    throw new Error(`Expected COMPONENT_SET for ${spec.key} (${spec.id}), got ${node?.type}`);
  }
  let targetY = spec.y;
  if (spec.key === "animals_tier_a") {
    const tierA = fetchedSets[i - 1];
    targetY = Math.max(722, Math.ceil(tierA.y + tierA.height + 100));
  }
  node.x = spec.x;
  node.y = targetY;
  mutatedNodeIds.push(node.id);
  maxLaneBottom = Math.max(maxLaneBottom, node.y + node.height);

  const sampleChild = node.children.length > 0 ? node.children[0] : null;
  const secondChild = node.children.length > 1 ? node.children[1] : null;
  let vectorSample = null;
  if (sampleChild && "children" in sampleChild && sampleChild.children.length > 0) {
    const v0 = sampleChild.children[0];
    vectorSample = { id: v0.id, name: v0.name, type: v0.type, x: v0.x, y: v0.y, w: v0.width, h: v0.height };
  }
  setsReport.push({
    key: spec.key,
    id: node.id,
    name: node.name,
    x: node.x,
    y: node.y,
    w: node.width,
    h: node.height,
    childCount: node.children.length,
    sampleChild: sampleChild ? {
      name: sampleChild.name,
      x: sampleChild.x,
      y: sampleChild.y,
      w: sampleChild.width,
      h: sampleChild.height,
      dx: secondChild ? Math.round((secondChild.x - sampleChild.x) * 10) / 10 : null,
      vectorSample
    } : null
  });
}

// Inspect any non-set direct children inside 42:17 (labels/headers) for awareness
const otherChildren = section42_17.children
  .filter(c => !LANE_LAYOUT.some(l => l.id === c.id))
  .map(c => ({ id: c.id, name: c.name, type: c.type, x: c.x, y: c.y, w: c.width, h: c.height }));

const newH = Math.max(13182, Math.ceil(maxLaneBottom + 200));
section42_17.resizeWithoutConstraints(7927, newH);
mutatedNodeIds.push(section42_17.id);

// Move any existing editorial sections cleanly to x >= 8000
const EDITORIAL_TARGETS = [
  { id: "124:2",   name: "Scientific Record — v2026.W48 Overview", x: 8000,  y: -546 },
  { id: "124:128", name: "True-Scale Multi-Layer Specimens (mm)",  x: 9560,  y: -546 },
  { id: "124:154", name: "Helleristning 750 — Production & Consolidation", x: 11120, y: -546 },
  { id: null,      name: "Chronology (9000 BCE–500 CE), Atlas & Open Dataset", x: 12680, y: -546 }
];

const movedEditorial = [];
for (const ed of EDITORIAL_TARGETS) {
  let n = ed.id ? await figma.getNodeByIdAsync(ed.id) : null;
  if (!n) {
    n = page.children.find(c => c.type === "SECTION" && c.name === ed.name && c.id !== "42:18" && c.id !== "42:17");
  }
  if (n && n.id !== "42:18" && n.id !== "42:17") {
    n.x = ed.x;
    n.y = ed.y;
    mutatedNodeIds.push(n.id);
    movedEditorial.push({ id: n.id, name: n.name, x: n.x, y: n.y, w: n.width, h: n.height });
  }
}

return {
  success: true,
  section42_17: {
    id: section42_17.id,
    x: section42_17.x,
    y: section42_17.y,
    w: section42_17.width,
    h: section42_17.height,
    right: section42_17.x + section42_17.width
  },
  setsReport,
  otherChildren,
  movedEditorial,
  mutatedCount: mutatedNodeIds.length
};
