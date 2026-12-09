// The anatomical facial region map, read from data/regions.json.
//
// That file is the single source of truth and is shared with the Python pipeline
// (pipeline/regions.py reads the same one), so the subregion a finding is assigned
// to on the server is the subregion it is drawn in here.
//
// Call loadRegionMap() once before anything else touches this module; the
// accessors throw until it has resolved, rather than quietly returning nothing.

let map = null;
let subregionIndex = new Map();
let regionIndex = new Map();

function ready() {
  if (!map) throw new Error('The region map has not been loaded yet — call loadRegionMap() first.');
  return map;
}

export async function loadRegionMap(url = 'data/regions.json') {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`The region map at ${url} could not be read.`);
  map = await response.json();
  subregionIndex = new Map();
  regionIndex = new Map();
  for (const r of map.regions) {
    regionIndex.set(r.id, r);
    for (const sub of r.subregions) {
      subregionIndex.set(sub.id, { ...sub, regionId: r.id, regionName: r.name });
    }
  }
  return map;
}

export const regionMapVersion = () => ready().region_map_version;
export const landmarkConvention = () => ready().landmark_convention;
export const regions = () => ready().regions;
export const subregions = () => [...subregionIndex.values()];
export const subregion = (id) => subregionIndex.get(id) || null;
export const region = (id) => regionIndex.get(id) || null;

/** "Left central cheek" plus its parent region, for display. */
export function locationLabel(regionId, subregionId) {
  const sub = subregion(subregionId);
  if (sub) return { region: sub.regionName, subregion: sub.name, known: true };
  const parent = region(regionId);
  if (parent) return { region: parent.name, subregion: null, known: true };
  return { region: regionId || 'Unknown region', subregion: subregionId || null, known: false };
}

/**
 * The face frame: u runs -1 (subject's right ear) to +1 (subject's left ear),
 * v runs 0 (chin) to 1 (top of the mesh forehead).
 */
export function faceFrame(points) {
  const right = points[234];
  const left = points[454];
  const top = points[10];
  const chin = points[152];
  const halfWidth = (left[0] - right[0]) / 2;
  const height = top[1] - chin[1];
  return {
    halfWidth,
    height,
    width: halfWidth * 2,
    toPlan(p) {
      return { u: p[0] / halfWidth, v: (p[1] - chin[1]) / height };
    },
  };
}

/** The averaged, nudged anchor position of one subregion, in landmark units. */
export function anchorPoint(sub, points, frame) {
  const sum = [0, 0, 0];
  for (const i of sub.anchors) {
    for (let k = 0; k < 3; k++) sum[k] += points[i][k];
  }
  const mean = sum.map((v) => v / sub.anchors.length);
  const nudge = sub.nudge || [0, 0];
  mean[0] += nudge[0] * frame.width;
  mean[1] += nudge[1] * frame.width;
  return mean;
}

/** Plan coordinates for every subregion, for the 2D fallback. */
export function planLayout(points) {
  const frame = faceFrame(points);
  const out = new Map();
  for (const sub of subregions()) {
    const plan = frame.toPlan(anchorPoint(sub, points, frame));
    out.set(sub.id, { ...plan, radius: (sub.radius * frame.width) / frame.halfWidth });
  }
  return out;
}
