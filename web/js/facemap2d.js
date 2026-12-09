// The 2D fallback.
//
// Shown instead of the 3D face when WebGL is unavailable or the head mesh cannot
// be loaded, and used for the printed report. It is a flat schematic drawn from
// the same landmark file and the same subregion anchors, so a finding sits in the
// same anatomical place in both views.
//
// It is a diagram, not a picture of anyone. Left and right are the subject's own:
// the diagram faces the reader, so the subject's left is on the reader's right.

import { planLayout, subregion } from './regions.js';

// Face-oval ring of the 468-point mesh, in order.
const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
  379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
  162, 21, 54, 103, 67, 109];
const LEFT_EYE = [362, 385, 387, 263, 373, 380];
const RIGHT_EYE = [33, 160, 158, 133, 153, 144];
const LEFT_BROW = [336, 296, 334, 293, 300];
const RIGHT_BROW = [107, 66, 105, 63, 70];
const MOUTH = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91];
const NOSE = [168, 6, 197, 195, 5, 4, 1, 2];

const SVG_NS = 'http://www.w3.org/2000/svg';
const W = 420;
const H = 520;

const el = (name, attrs) => {
  const node = document.createElementNS(SVG_NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
};

export async function createFaceMap2D(host, landmarkUrl = 'vendor/head/landmarks.json') {
  const landmarks = await fetch(landmarkUrl).then((r) => {
    if (!r.ok) throw new Error('The landmark file could not be read, so even the 2D map cannot be drawn.');
    return r.json();
  });
  const points = landmarks.points;
  const layout = planLayout(points);

  // Plan coordinates to SVG pixels. u in [-1, 1], v in [0, 1].
  const padX = 46;
  const padY = 34;
  const sx = (W - padX * 2) / 2.35;
  const toX = (u) => W / 2 + u * sx;
  const toY = (v) => H - padY - v * (H - padY * 2) / 1.08;
  const scale = (r) => r * sx;

  const svg = el('svg', {
    viewBox: `0 0 ${W} ${H}`, class: 'facemap2d', role: 'img',
    'aria-label': 'Flat diagram of a face with findings marked at their anatomical locations',
  });

  const halfWidth = (points[454][0] - points[234][0]) / 2;
  const height = points[10][1] - points[152][1];

  const path = (indices, attrs, close = true) => {
    const d = indices.map((i, n) => {
      const u = points[i][0] / halfWidth;
      const v = (points[i][1] - points[152][1]) / height;
      return `${n === 0 ? 'M' : 'L'}${toX(u).toFixed(1)} ${toY(v).toFixed(1)}`;
    }).join(' ');
    return el('path', { d: close ? `${d} Z` : d, ...attrs });
  };

  svg.appendChild(path(OVAL, { class: 'fm-skin' }));
  svg.appendChild(path(LEFT_EYE, { class: 'fm-line' }));
  svg.appendChild(path(RIGHT_EYE, { class: 'fm-line' }));
  svg.appendChild(path(LEFT_BROW, { class: 'fm-stroke' }, false));
  svg.appendChild(path(RIGHT_BROW, { class: 'fm-stroke' }, false));
  svg.appendChild(path(MOUTH, { class: 'fm-line' }));
  svg.appendChild(path(NOSE, { class: 'fm-stroke' }, false));

  const sideLabels = el('g', { class: 'fm-sides' });
  const rightLabel = el('text', { x: padX - 24, y: padY + 6, 'text-anchor': 'start' });
  rightLabel.textContent = "subject's right";
  const leftLabel = el('text', { x: W - padX + 24, y: padY + 6, 'text-anchor': 'end' });
  leftLabel.textContent = "subject's left";
  sideLabels.append(rightLabel, leftLabel);
  svg.appendChild(sideLabels);

  const boundaryLayer = el('g', { class: 'fm-boundaries' });
  const markerLayer = el('g', { class: 'fm-markers' });
  svg.append(boundaryLayer, markerLayer);
  host.replaceChildren(svg);

  const UNCERTAIN = new Set(['low_confidence', 'insufficient_evidence', 'unable_to_assess']);
  let drawn = [];
  let visibleFor = () => true;

  function setFindings(list) {
    markerLayer.replaceChildren();
    drawn = [];
    const unplaceable = [];
    const bySubregion = new Map();
    for (const finding of list) {
      const place = finding.subregionId && layout.get(finding.subregionId);
      if (!place) { unplaceable.push(finding.id); continue; }
      if (!bySubregion.has(finding.subregionId)) bySubregion.set(finding.subregionId, []);
      bySubregion.get(finding.subregionId).push(finding);
    }
    for (const [subId, group] of bySubregion) {
      const place = layout.get(subId);
      // place.radius is the subregion's full extent across, matching the decal box
      // the 3D view uses, so half of it is the drawn radius.
      const extent = scale(place.radius) / 2;
      group.forEach((finding, i) => {
        const shift = group.length > 1 ? (i - (group.length - 1) / 2) * extent * 0.7 : 0;
        const uncertain = UNCERTAIN.has(finding.status);
        const diffuse = finding.distribution === 'diffuse';
        const spread = typeof finding.spread === 'number' ? finding.spread : (diffuse ? 0.85 : 0.4);
        const r = Math.max(5, extent * (group.length > 1 ? 0.7 : 1) * Math.max(0.3, Math.min(1.2, spread * 1.3)));
        const node = el('circle', {
          cx: (toX(place.u) + shift).toFixed(1),
          cy: toY(place.v).toFixed(1),
          r: r.toFixed(1),
          fill: uncertain ? 'none' : finding.color,
          'fill-opacity': diffuse ? 0.3 : 0.75,
          stroke: finding.color,
          'stroke-width': uncertain ? 2.4 : 1.8,
          'stroke-dasharray': uncertain ? '5 5' : 'none',
          class: 'fm-marker',
          tabindex: '0',
          role: 'button',
        });
        const title = el('title', {});
        title.textContent = `${finding.label} — ${subregion(subId).name}`;
        node.appendChild(title);
        node.addEventListener('click', () => api.onSelect(finding));
        node.addEventListener('keydown', (event) => {
          if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); api.onSelect(finding); }
        });
        markerLayer.appendChild(node);
        drawn.push({ finding, node });
      });
    }
    applyFilter();
    return unplaceable;
  }

  function setBoundaries(on) {
    boundaryLayer.replaceChildren();
    if (!on) return;
    for (const [subId, place] of layout.entries()) {
      const sub = subregion(subId);
      boundaryLayer.appendChild(el('circle', {
        cx: toX(place.u).toFixed(1),
        cy: toY(place.v).toFixed(1),
        r: (scale(place.radius) / 2).toFixed(1),
        class: sub.assessable === false ? 'fm-bound fm-bound-off' : 'fm-bound',
      }));
    }
  }

  function applyFilter() {
    for (const entry of drawn) {
      entry.node.style.display = visibleFor(entry.finding) ? '' : 'none';
    }
  }

  const api = {
    onSelect: () => {},
    setFindings,
    setBoundaries,
    setFilter(predicate) { visibleFor = predicate || (() => true); applyFilter(); },
    highlight(id) {
      for (const entry of drawn) entry.node.classList.toggle('fm-on', entry.finding.id === id);
    },
    svgMarkup() { return svg.outerHTML; },
  };
  return api;
}
