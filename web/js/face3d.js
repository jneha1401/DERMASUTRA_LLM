// The interactive 3D face.
//
// A standardised, untextured head mesh with findings projected onto its surface
// at the anatomical point each finding was assigned to. This is NOT a
// reconstruction of the subject's face, and the page says so wherever it is
// shown: three photographs do not determine a personal face shape, and nothing
// here attempts to.
//
// How a finding reaches the surface:
//   1. regions.js gives the subregion its anchor landmark indices and a nudge.
//   2. vendor/head/landmarks.json gives where each of the 468 face-mesh points
//      sits on this particular head, in this head's own normalised scale.
//   3. The anchor point is averaged, nudged, lifted off the surface and cast back
//      down along the surface normal, so the marker lands on the skin even where
//      the anchor average falls slightly inside or outside the mesh.
//
// Markers never invent a position: a finding with no subregion is handed back to
// the caller as unplaceable, and the dashboard lists it instead of drawing it.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { DecalGeometry } from 'three/addons/geometries/DecalGeometry.js';
import { subregions, subregion, faceFrame, anchorPoint } from './regions.js';

const ASSETS = 'vendor/head/';
const HEAD_HEIGHT = 3.2;      // world units, crown to collarbone; fixes the scale the landmarks were recorded in
const SURFACE = '#d9d4cf';    // one flat neutral tone: the model has no skin of its own
const EYES = '#eae6e2';

function texture(draw) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  draw(canvas.getContext('2d'));
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  return map;
}

const MARKS = {
  // A localized finding: one place, a hard edge.
  localized: texture((g) => {
    g.fillStyle = 'rgba(255,255,255,0.80)';
    g.beginPath(); g.arc(64, 64, 46, 0, Math.PI * 2); g.fill();
    g.strokeStyle = 'rgba(255,255,255,1)'; g.lineWidth = 10;
    g.beginPath(); g.arc(64, 64, 46, 0, Math.PI * 2); g.stroke();
  }),
  // A diffuse finding: an area, no border to claim.
  diffuse: texture((g) => {
    const fade = g.createRadialGradient(64, 64, 6, 64, 64, 62);
    fade.addColorStop(0, 'rgba(255,255,255,0.72)');
    fade.addColorStop(0.55, 'rgba(255,255,255,0.46)');
    fade.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = fade; g.fillRect(0, 0, 128, 128);
  }),
  // Low confidence, or could not be assessed: hollow and dashed, so it reads as a
  // question rather than an observation.
  uncertain: texture((g) => {
    g.strokeStyle = 'rgba(255,255,255,1)'; g.lineWidth = 11; g.setLineDash([13, 13]);
    g.beginPath(); g.arc(64, 64, 44, 0, Math.PI * 2); g.stroke();
  }),
  // A subregion outline, drawn only when region boundaries are switched on.
  boundary: texture((g) => {
    g.strokeStyle = 'rgba(255,255,255,0.95)'; g.lineWidth = 5; g.setLineDash([7, 9]);
    g.beginPath(); g.arc(64, 64, 54, 0, Math.PI * 2); g.stroke();
  }),
};

const UNCERTAIN_STATUSES = new Set(['low_confidence', 'insufficient_evidence', 'unable_to_assess']);

export async function createFace3D(canvas, stage) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x39414f, 1.45));
  const key = new THREE.DirectionalLight(0xfff5ec, 2.0);
  key.position.set(2.5, 3, 6);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xdfe9ff, 0.7);
  fill.position.set(-5, 1, 3);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xb0c6ff, 1.0);
  rim.position.set(-3, 2.5, -5);
  scene.add(rim);

  const model = await new OBJLoader().loadAsync(`${ASSETS}neutral_head.obj`);
  const mesh = model.getObjectByName('head');
  const eyes = model.getObjectByName('eyes');
  if (!mesh) throw new Error('The head mesh is missing from the model file.');
  mesh.material = new THREE.MeshStandardMaterial({
    color: SURFACE, roughness: 0.6, metalness: 0, side: THREE.DoubleSide,
  });
  if (eyes) eyes.material = new THREE.MeshStandardMaterial({ color: EYES, roughness: 0.35, metalness: 0 });

  // The same normalisation the landmark file was recorded under. Changing it
  // would silently move every marker.
  const raw = new THREE.Box3().setFromObject(mesh);
  const rawSize = raw.getSize(new THREE.Vector3());
  const rawCentre = raw.getCenter(new THREE.Vector3());
  const k = HEAD_HEIGHT / rawSize.y;
  model.scale.multiplyScalar(k);
  model.position.sub(rawCentre.multiplyScalar(k));
  model.updateMatrixWorld(true);
  scene.add(model);

  const raycaster = new THREE.Raycaster();
  function onSurface(origin, direction) {
    raycaster.set(origin, direction.clone().normalize());
    const hit = raycaster.intersectObject(mesh, false)[0];
    if (!hit) return null;
    return {
      point: hit.point.clone(),
      normal: hit.face.normal.clone().transformDirection(mesh.matrixWorld),
    };
  }

  const landmarks = await fetch(`${ASSETS}landmarks.json`).then((r) => {
    if (!r.ok) throw new Error('vendor/head/landmarks.json could not be read.');
    return r.json();
  });
  const P = landmarks.points.map((p) => new THREE.Vector3().fromArray(p));
  const N = landmarks.normals.map((n) => new THREE.Vector3().fromArray(n));
  const frame = faceFrame(landmarks.points);
  const faceWidth = frame.width;
  const faceCentre = new THREE.Vector3().add(P[10]).add(P[152]).add(P[234]).add(P[454]).multiplyScalar(0.25);

  // One surface anchor per subregion, computed once.
  const anchors = new Map();
  for (const sub of subregions()) {
    const mean = new THREE.Vector3().fromArray(anchorPoint(sub, landmarks.points, frame));
    const normal = new THREE.Vector3();
    for (const i of sub.anchors) normal.add(N[i]);
    normal.normalize();
    const placed = onSurface(mean.clone().addScaledVector(normal, faceWidth * 0.6), normal.clone().negate());
    anchors.set(sub.id, placed || { point: mean, normal });
  }

  const camera = new THREE.PerspectiveCamera(26, 1, 0.1, 100);
  const target = new THREE.Vector3(0, faceCentre.y - 0.22, 0);
  camera.position.set(0, target.y, 8.2);
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enablePan = true;
  controls.screenSpacePanning = true;
  controls.enableZoom = true;
  controls.minDistance = 3.6;
  controls.maxDistance = 11;
  controls.minPolarAngle = 0.75;
  controls.maxPolarAngle = 2.25;

  let turn = null;
  let dragging = false;
  controls.addEventListener('start', () => { turn = null; dragging = true; api.onHover(null); });
  controls.addEventListener('end', () => { dragging = false; });

  function resize() {
    const w = stage.clientWidth;
    const h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.fov = w / h < 0.85 ? 26 / Math.max(0.5, (w / h) / 0.85) : 26;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(stage);
  resize();

  function setAzimuth(angle) {
    const spherical = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
    spherical.theta = angle;
    camera.position.copy(controls.target).add(new THREE.Vector3().setFromSpherical(spherical));
  }

  (function frameLoop(now) {
    if (turn) {
      const elapsed = (now - turn.start) / 1000;
      const u = Math.min(1, elapsed / turn.seconds);
      const eased = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      setAzimuth(turn.from + (turn.to - turn.from) * eased);
      if (u >= 1) turn = null;
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(frameLoop);
  }(performance.now()));

  // ---- markers ----
  const helper = new THREE.Object3D();
  let placed = [];        // { finding, object, centre }
  let boundaries = [];
  let hovered = null;
  let visibleFor = () => true;

  function decal(at, size, map, color, opacity, order) {
    helper.position.copy(at.point);
    helper.lookAt(at.point.clone().add(at.normal));
    const geometry = new DecalGeometry(mesh, at.point, helper.rotation, new THREE.Vector3(size, size, size));
    const object = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
      map, color, transparent: true, opacity,
      depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4 - order,
    }));
    object.renderOrder = order;
    scene.add(object);
    return object;
  }

  function dispose(list) {
    for (const entry of list) {
      scene.remove(entry.object);
      entry.object.geometry.dispose();
      entry.object.material.dispose();
    }
  }

  /**
   * findings: [{ id, color, subregionId, distribution, status, spread }]
   * `spread` (0..1) scales the marker inside its subregion; it is the finding's
   * own extent where the report gives one, not a guess.
   * Returns the ids that could not be placed.
   */
  function setFindings(list) {
    dispose(placed);
    placed = [];
    hovered = null;
    const unplaceable = [];

    // Group by subregion so several findings in one place sit side by side rather
    // than on top of each other.
    const bySubregion = new Map();
    for (const finding of list) {
      if (!finding.subregionId || !anchors.has(finding.subregionId)) {
        unplaceable.push(finding.id);
        continue;
      }
      if (!bySubregion.has(finding.subregionId)) bySubregion.set(finding.subregionId, []);
      bySubregion.get(finding.subregionId).push(finding);
    }

    for (const [subId, group] of bySubregion) {
      const anchor = anchors.get(subId);
      const sub = subregion(subId);
      const extent = sub.radius * faceWidth;
      const across = new THREE.Vector3(1, 0, 0).projectOnPlane(anchor.normal).normalize();
      const offsetStep = group.length > 1 ? extent * 0.62 : 0;

      group.forEach((finding, i) => {
        const shift = (i - (group.length - 1) / 2) * offsetStep;
        const wanted = anchor.point.clone().addScaledVector(across, shift);
        const at = onSurface(wanted.clone().addScaledVector(anchor.normal, faceWidth * 0.6), anchor.normal.clone().negate())
          || anchor;

        const uncertain = UNCERTAIN_STATUSES.has(finding.status);
        const diffuse = finding.distribution === 'diffuse';
        const map = uncertain ? MARKS.uncertain : (diffuse ? MARKS.diffuse : MARKS.localized);
        const spread = typeof finding.spread === 'number' ? finding.spread : (diffuse ? 0.85 : 0.4);
        const size = extent * (group.length > 1 ? 0.78 : 1) * Math.max(0.3, Math.min(1.25, spread * 1.35));
        const order = diffuse ? 3 : 4;
        const object = decal(at, size, map, finding.color, uncertain ? 0.95 : 0.9, order);
        placed.push({ finding, object, centre: at.point.clone() });
      });
    }

    applyFilter();
    return unplaceable;
  }

  function setBoundaries(on) {
    dispose(boundaries);
    boundaries = [];
    if (!on) return;
    for (const sub of subregions()) {
      const anchor = anchors.get(sub.id);
      if (!anchor) continue;
      const object = decal(anchor, sub.radius * faceWidth * 1.9, MARKS.boundary,
        sub.assessable === false ? '#7b8594' : '#2f3a4a', 0.5, 1);
      boundaries.push({ sub, object });
    }
  }

  function applyFilter() {
    for (const entry of placed) entry.object.visible = visibleFor(entry.finding);
  }

  /** predicate(finding) -> boolean */
  function setFilter(predicate) {
    visibleFor = predicate || (() => true);
    applyFilter();
  }

  function pick(event) {
    const rect = canvas.getBoundingClientRect();
    raycaster.setFromCamera(new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    ), camera);
    const skin = raycaster.intersectObject(mesh, false)[0];
    if (!skin) return null;
    const candidates = placed.filter((entry) => entry.object.visible);
    const hits = raycaster.intersectObjects(candidates.map((entry) => entry.object), false)
      .filter((hit) => hit.distance <= skin.distance + faceWidth * 0.06);   // not a marker on the far side
    if (!hits.length) return null;
    const rank = (entry) => (entry.finding.distribution === 'diffuse' ? 1 : 0);
    return hits
      .map((hit) => candidates.find((entry) => entry.object === hit.object))
      .sort((a, b) => rank(a) - rank(b) || a.centre.distanceTo(skin.point) - b.centre.distanceTo(skin.point))[0];
  }

  function emphasise(entry) {
    for (const other of placed) {
      other.object.material.opacity = !entry ? 0.9 : (other === entry ? 1 : 0.42);
    }
  }

  function onPointerMove(event) {
    if (dragging) return;
    const entry = pick(event);
    if (entry !== hovered) {
      hovered = entry;
      emphasise(entry);
      api.onHover(entry ? entry.finding : null, event);
    }
    canvas.style.cursor = entry ? 'pointer' : 'grab';
  }

  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerleave', () => {
    hovered = null;
    emphasise(null);
    api.onHover(null);
  });
  canvas.addEventListener('click', (event) => {
    const entry = pick(event);
    if (entry) api.onSelect(entry.finding);
  });

  const api = {
    onHover: () => {},
    onSelect: () => {},
    setFindings,
    setBoundaries,
    setFilter,
    resize,
    /** Highlight one finding from outside the canvas (list hover / selection). */
    highlight(id) {
      const entry = placed.find((e) => e.finding.id === id && e.object.visible) || null;
      hovered = entry;
      emphasise(entry);
    },
    view(degrees, seconds = 0.85) {
      turn = {
        start: performance.now(),
        from: controls.getAzimuthalAngle(),
        to: (degrees * Math.PI) / 180,
        seconds,
      };
    },
    reset() {
      controls.target.copy(target);
      camera.position.set(0, target.y, 8.2);
      turn = null;
    },
    /** A still of the current camera, for the printed report. */
    snapshot() {
      renderer.render(scene, camera);
      return canvas.toDataURL('image/png');
    },
  };
  return api;
}
