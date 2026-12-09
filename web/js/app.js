// The results dashboard.
//
// It reads one structured report (data/sample_report.json by default, or ?report=
// pointing at another file) and renders it. It computes nothing clinical of its
// own: every count, confidence and severity label on the page comes from the
// report, and anything the report leaves null is drawn as "not assessed" rather
// than filled in.

import { createFace3D } from './face3d.js';
import { createFaceMap2D } from './facemap2d.js';
import { loadRegionMap, regionMapVersion, regions, locationLabel, subregion, region } from './regions.js';

const $ = (sel) => document.querySelector(sel);
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
));

const SEVERITY_ORDER = ['not_assessed', 'minimal', 'mild', 'moderate', 'marked'];
const UNCERTAIN_STATUSES = new Set(['low_confidence', 'insufficient_evidence', 'unable_to_assess']);

const STATUS_TEXT = {
  tentative: 'Tentative',
  low_confidence: 'Low confidence',
  insufficient_evidence: 'Insufficient evidence',
  unable_to_assess: 'Could not assess reliably',
};

const CHECK_TEXT = { pass: 'OK', warn: 'Caution', fail: 'Unusable' };
const QUALITY_TEXT = {
  usable: 'Usable',
  degraded: 'Degraded',
  usable_with_limitations: 'Usable, with limitations',
  unusable: 'Unusable',
};

const state = {
  report: null,
  ontology: null,
  marks: [],
  categoriesOn: new Set(),
  minSeverity: 'any',
  showUncertain: true,
  selectedId: null,
  face: null,
  fallback: null,
  mode: '3d',
};

// ---------------------------------------------------------------- data helpers

const ontologyEntry = (id) => state.ontology.entries.find((e) => e.id === id) || null;
const categoryOf = (id) => state.ontology.categories.find((c) => c.id === id) || null;
const severityScale = (id) => (state.ontology.severity_scales || {})[id] || null;

const severityRank = (label) => {
  const index = SEVERITY_ORDER.indexOf(label);
  return index < 0 ? 0 : index;
};

const confidenceText = (value) => (typeof value === 'number' ? value.toFixed(2) : 'not assessed');

/** The widest extent the report gives for a finding, 0..1, or null. */
function spreadOf(finding) {
  if (typeof finding.area_fraction === 'number') return Math.max(0.15, Math.min(1, finding.area_fraction));
  if (finding.distribution === 'diffuse') return 0.8;
  if (typeof finding.count === 'number') return Math.max(0.3, Math.min(0.85, 0.28 + finding.count * 0.06));
  return null;
}

function markFor(finding) {
  const category = categoryOf(finding.category_id);
  return {
    id: finding.finding_id,
    label: finding.display_name,
    color: category ? category.color : '#6b7280',
    categoryId: finding.category_id,
    subregionId: finding.subregion_id,
    distribution: finding.distribution,
    status: finding.status,
    severity: finding.severity ? finding.severity.label : 'not_assessed',
    spread: spreadOf(finding),
  };
}

function passesFilter(mark) {
  if (!state.categoriesOn.has(mark.categoryId)) return false;
  if (!state.showUncertain && UNCERTAIN_STATUSES.has(mark.status)) return false;
  if (state.minSeverity !== 'any' && severityRank(mark.severity) < severityRank(state.minSeverity)) return false;
  return true;
}

const visibleFindings = () => state.report.findings.filter((f) => passesFilter(markFor(f)));

// ---------------------------------------------------------------- A. overview

function renderOverview() {
  const report = state.report;
  const findings = report.findings;
  const categories = new Set(findings.map((f) => f.category_id));
  const assessable = findings.filter((f) => f.status !== 'unable_to_assess' && f.status !== 'insufficient_evidence');

  const byRegion = new Map();
  for (const finding of assessable) {
    const key = finding.anatomical_region_id;
    byRegion.set(key, (byRegion.get(key) || 0) + 1);
  }
  const topRegions = [...byRegion.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map(([id, n]) => `${(region(id) || { name: id }).name} (${n})`);

  const prominent = [...assessable]
    .sort((a, b) => {
      const sev = severityRank(b.severity?.label) - severityRank(a.severity?.label);
      if (sev) return sev;
      const conf = (b.confidences.detection ?? b.confidences.classification ?? 0)
        - (a.confidences.detection ?? a.confidences.classification ?? 0);
      if (conf) return conf;
      return (b.count ?? 0) - (a.count ?? 0);
    })
    .slice(0, 3);

  const quality = report.image_quality_overall;
  const unassessedCount = (report.unassessed_subregions || []).length;
  const limitations = [
    ...quality.blocking_issues.map((m) => ({ level: 'blocking', text: m })),
    ...quality.warnings.map((m) => ({ level: 'warning', text: m })),
  ];
  if (unassessedCount) {
    limitations.push({ level: 'warning', text: `${unassessedCount} subregions were not assessed.` });
  }

  $('#overview').innerHTML = `
    <div class="tiles">
      <div class="tile">
        <span class="tile-n">${findings.length}</span>
        <span class="tile-k">individual findings</span>
        <span class="tile-note">${assessable.length} with an interpretation, ${findings.length - assessable.length} flagged as not assessable</span>
      </div>
      <div class="tile">
        <span class="tile-n">${categories.size}</span>
        <span class="tile-k">finding categories</span>
        <span class="tile-note">${[...categories].map((id) => esc((categoryOf(id) || { display_name: id }).display_name)).join(', ')}</span>
      </div>
      <div class="tile">
        <span class="tile-n">${byRegion.size}</span>
        <span class="tile-k">regions involved</span>
        <span class="tile-note">${topRegions.length ? esc(topRegions.join(' · ')) : 'none'}</span>
      </div>
      <div class="tile tile-quality q-${esc(quality.status)}">
        <span class="tile-n small">${esc(QUALITY_TEXT[quality.status] || quality.status)}</span>
        <span class="tile-k">photograph quality</span>
        <span class="tile-note">${report.views.filter((v) => v.present).length} of 3 required views present</span>
      </div>
    </div>

    <div class="overview-cols">
      <div class="panel">
        <h3>Most prominent visible findings</h3>
        <ol class="prominent">
          ${prominent.map((f) => {
            const where = locationLabel(f.anatomical_region_id, f.subregion_id);
            return `<li>
              <button class="linklike" data-finding="${esc(f.finding_id)}">${esc(f.display_name)}</button>
              <span class="muted">${esc(where.subregion || where.region)}</span>
              ${f.severity && f.severity.label !== 'not_assessed'
                ? `<span class="pill sev-${esc(f.severity.label)}">${esc(f.severity.label)}</span>` : ''}
            </li>`;
          }).join('') || '<li class="muted">No findings carried an interpretation.</li>'}
        </ol>
        <p class="fineprint">Ranked by this report's own severity labels and detection confidence. No overall
          "skin health score" is shown, because this prototype has no defensible way to define one.</p>
      </div>

      <div class="panel">
        <h3>Assessment limitations</h3>
        ${limitations.length ? `<ul class="limits">${limitations.map((l) => `
          <li class="limit-${esc(l.level)}">${esc(l.text)}</li>`).join('')}</ul>`
          : '<p class="muted">The report lists no limitations.</p>'}
        <h3 class="mt">Optional LLM interpretation</h3>
        <p class="${report.llm_interpretation.used ? '' : 'muted'}">
          ${report.llm_interpretation.used
            ? `Used — ${esc(report.llm_interpretation.model || 'model not recorded')}`
            : esc(report.llm_interpretation.note
                || 'Not used. Everything shown comes from the structured pipeline output.')}
        </p>
        ${report.llm_interpretation.summary ? `<p class="llm-summary">${esc(report.llm_interpretation.summary)}</p>` : ''}
        ${report.llm_interpretation.used && report.llm_interpretation.note
          ? `<p class="fineprint">${esc(report.llm_interpretation.note)}</p>` : ''}
      </div>
    </div>`;
}

// ------------------------------------------------------------ B. 3D controls

function renderControls() {
  const counts = new Map();
  for (const finding of state.report.findings) {
    counts.set(finding.category_id, (counts.get(finding.category_id) || 0) + 1);
  }
  const present = state.ontology.categories.filter((c) => counts.has(c.id));

  $('#legend').innerHTML = present.map((c) => `
    <label class="legend-row">
      <input type="checkbox" data-category="${esc(c.id)}" ${state.categoriesOn.has(c.id) ? 'checked' : ''}>
      <span class="swatch" style="background:${esc(c.color)}"></span>
      <span class="legend-name">${esc(c.display_name)}</span>
      <span class="legend-count">${counts.get(c.id)}</span>
    </label>`).join('');

  $('#legend').querySelectorAll('input[data-category]').forEach((input) => {
    input.addEventListener('change', () => {
      const id = input.dataset.category;
      if (input.checked) state.categoriesOn.add(id); else state.categoriesOn.delete(id);
      applyFilters();
    });
  });
}

function applyFilters() {
  const predicate = (mark) => passesFilter(mark);
  if (state.face) state.face.setFilter(predicate);
  if (state.fallback) state.fallback.setFilter(predicate);
  renderRegionTable();
  renderConditionSummaries();
  const visible = visibleFindings().length;
  $('#visibleCount').textContent = `${visible} of ${state.report.findings.length} findings shown`;
}

// ------------------------------------------------------- C. region breakdown

function renderRegionTable() {
  const findings = visibleFindings();
  const rows = [];
  for (const group of regions()) {
    const inRegion = findings.filter((f) => f.anatomical_region_id === group.id);
    if (!inRegion.length) continue;
    for (const finding of inRegion) {
      const where = locationLabel(finding.anatomical_region_id, finding.subregion_id);
      const extent = typeof finding.count === 'number'
        ? `${finding.count} lesion${finding.count === 1 ? '' : 's'}`
        : (typeof finding.area_fraction === 'number'
          ? `${Math.round(finding.area_fraction * 100)}% of subregion`
          : 'not quantified');
      const confidence = finding.confidences.detection ?? finding.confidences.classification;
      rows.push(`<tr data-finding="${esc(finding.finding_id)}" tabindex="0">
        <td>${esc(where.region)}</td>
        <td>${esc(where.subregion || '—')}</td>
        <td>
          <span class="dot" style="background:${esc((categoryOf(finding.category_id) || {}).color || '#888')}"></span>
          ${esc(finding.display_name)}
          ${UNCERTAIN_STATUSES.has(finding.status)
            ? `<span class="pill pill-warn">${esc(STATUS_TEXT[finding.status])}</span>` : ''}
        </td>
        <td>${esc(extent)}</td>
        <td class="num">${esc(confidenceText(confidence))}</td>
        <td>${finding.severity && finding.severity.label !== 'not_assessed'
          ? `<span class="pill sev-${esc(finding.severity.label)}">${esc(finding.severity.label)}</span>`
          : '<span class="muted">not assessed</span>'}</td>
      </tr>`);
    }
  }

  const unassessed = state.report.unassessed_subregions || [];
  $('#regionTable').innerHTML = rows.length ? `
    <table>
      <thead><tr>
        <th>Region</th><th>Subregion</th><th>Visible finding</th>
        <th>Count / area</th><th class="num">Confidence</th><th>Severity</th>
      </tr></thead>
      <tbody>${rows.join('')}</tbody>
    </table>
    <p class="fineprint">The confidence column shows detection confidence, or classification confidence where
      the finding has no detection step (pattern-level findings). Every confidence is reported separately in the
      finding detail. These are the pipeline's own raw scores. They are not calibrated
      probabilities and should not be read as "an x% chance". Severity labels come from condition-specific
      prototype scales, not from published clinical grades.</p>
    ${unassessed.length ? `<div class="unassessed">
      <h4>Not assessed (${unassessed.length})</h4>
      <ul>${unassessed.map((u) => {
        const sub = subregion(u.subregion_id);
        return `<li><strong>${esc(sub ? sub.name : u.subregion_id)}</strong> — ${esc(u.reason)}</li>`;
      }).join('')}</ul>
    </div>` : ''}`
    : '<p class="muted">No findings match the current filters.</p>';

  $('#regionTable').querySelectorAll('tr[data-finding]').forEach((row) => {
    row.addEventListener('click', () => selectFinding(row.dataset.finding));
    row.addEventListener('keydown', (event) => {
      if (event.key === 'Enter') selectFinding(row.dataset.finding);
    });
    row.addEventListener('mouseenter', () => highlight(row.dataset.finding));
    row.addEventListener('mouseleave', () => highlight(null));
  });
}

// ----------------------------------------------------- E. condition summaries

function renderConditionSummaries() {
  const findings = visibleFindings();
  const groups = state.ontology.categories
    .map((category) => ({ category, items: findings.filter((f) => f.category_id === category.id) }))
    .filter((g) => g.items.length);

  $('#summaries').innerHTML = groups.map(({ category, items }) => {
    const conditions = new Map();
    for (const finding of items) {
      const ids = finding.finding_type === 'possible_condition'
        ? [finding.ontology_id]
        : (finding.possible_condition_ids || []);
      for (const id of ids) {
        if (!conditions.has(id)) conditions.set(id, 0);
        conditions.set(id, conditions.get(id) + 1);
      }
    }
    const worst = items.reduce((acc, f) => Math.max(acc, severityRank(f.severity?.label)), 0);
    const regionsHit = new Set(items.map((f) => f.anatomical_region_id));
    return `<article class="summary-card">
      <header>
        <span class="swatch" style="background:${esc(category.color)}"></span>
        <h3>${esc(category.display_name)}</h3>
        <span class="pill">${items.length} finding${items.length === 1 ? '' : 's'}</span>
      </header>
      <dl>
        <dt>Highest severity label</dt>
        <dd>${worst ? `<span class="pill sev-${esc(SEVERITY_ORDER[worst])}">${esc(SEVERITY_ORDER[worst])}</span>`
          : '<span class="muted">not assessed</span>'}</dd>
        <dt>Regions involved</dt>
        <dd>${[...regionsHit].map((id) => esc((region(id) || { name: id }).name)).join(', ')}</dd>
        <dt>Possible associated conditions raised</dt>
        <dd>${conditions.size
          ? [...conditions.entries()].map(([id, n]) => {
            const entry = ontologyEntry(id);
            return `<span class="cond">${esc(entry ? entry.display_name : id)}
              <span class="muted">×${n}</span>${entry && entry.requires_specialist_confirmation
                ? '<span class="pill pill-warn">specialist confirmation</span>' : ''}</span>`;
          }).join('')
          : '<span class="muted">none raised</span>'}</dd>
      </dl>
      <ul class="summary-items">
        ${items.map((f) => `<li>
          <button class="linklike" data-finding="${esc(f.finding_id)}">${esc(f.display_name)}</button>
          <span class="muted">${esc(locationLabel(f.anatomical_region_id, f.subregion_id).subregion
            || locationLabel(f.anatomical_region_id, f.subregion_id).region)}</span>
        </li>`).join('')}
      </ul>
    </article>`;
  }).join('') || '<p class="muted">No findings match the current filters.</p>';
}

// -------------------------------------------------------- D. finding details

function renderDetail(finding) {
  const panel = $('#detail');
  if (!finding) {
    panel.innerHTML = `<p class="muted">Select a marker on the face, or a row in the table, to see one
      finding in full.</p>`;
    return;
  }
  const entry = ontologyEntry(finding.ontology_id);
  const where = locationLabel(finding.anatomical_region_id, finding.subregion_id);
  const sub = subregion(finding.subregion_id);
  const scale = finding.severity ? severityScale(finding.severity.scale_id) : null;
  const c = finding.confidences;

  const confidenceRows = [
    ['Detection', c.detection],
    ['Segmentation', c.segmentation],
    ['Classification', c.classification],
    ['Anatomical localization', c.localization],
    ['Cross-view correspondence', c.cross_view],
    ['3D surface projection', c.projection],
  ];

  panel.innerHTML = `
    <header class="detail-head">
      <div>
        <p class="eyebrow">${esc((categoryOf(finding.category_id) || {}).display_name || finding.category_id)}</p>
        <h3>${esc(finding.display_name)}</h3>
      </div>
      <span class="pill ${UNCERTAIN_STATUSES.has(finding.status) ? 'pill-warn' : ''}">
        ${esc(STATUS_TEXT[finding.status] || finding.status)}</span>
    </header>

    <dl class="detail-grid">
      <dt>Finding type</dt>
      <dd>${finding.finding_type === 'possible_condition' ? 'Possible associated condition' : 'Visible morphology'}</dd>

      <dt>Morphology</dt>
      <dd>${esc(finding.morphology_id || 'unspecified')}</dd>

      <dt>Possible associated conditions</dt>
      <dd>${(finding.possible_condition_ids || []).length
        ? (finding.possible_condition_ids).map((id) => {
          const e = ontologyEntry(id);
          return esc(e ? e.display_name : id);
        }).join('; ')
        : '<span class="muted">none raised</span>'}</dd>

      <dt>Anatomical location</dt>
      <dd>${esc(where.region)}${where.subregion ? ` → <strong>${esc(where.subregion)}</strong>` : ''}
        ${sub ? `<span class="muted">(subject's ${esc(sub.side)})</span>` : ''}
        ${sub && sub.assessable === false ? '<span class="pill pill-warn">usually not assessable</span>' : ''}</dd>

      <dt>Source view${(finding.source_views || []).length > 1 ? 's' : ''}</dt>
      <dd>${(finding.source_views || []).map((v) => esc(viewLabel(v))).join(', ') || '—'}
        ${(finding.source_views || []).length < 2
          ? '<span class="pill pill-warn">single view, no cross-view confirmation</span>' : ''}</dd>

      <dt>Extent</dt>
      <dd>${typeof finding.count === 'number' ? `${finding.count} lesion${finding.count === 1 ? '' : 's'}` : ''}
        ${typeof finding.area_fraction === 'number'
          ? `${typeof finding.count === 'number' ? ' · ' : ''}${Math.round(finding.area_fraction * 100)}% of the subregion`
          : ''}
        ${typeof finding.count !== 'number' && typeof finding.area_fraction !== 'number'
          ? '<span class="muted">not quantified</span>' : ''}</dd>

      <dt>Distribution</dt>
      <dd>${finding.distribution === 'diffuse' ? 'Diffuse (area)' : 'Localized (discrete)'}</dd>

      <dt>Evidence source</dt>
      <dd>${finding.evidence_source === 'image+questionnaire'
        ? 'Photographs, with questionnaire answers as supporting context'
        : 'Photographs only'}</dd>
    </dl>

    <h4>Confidence</h4>
    <table class="conf">
      <tbody>${confidenceRows.map(([label, value]) => `<tr>
        <th>${esc(label)}</th>
        <td>${typeof value === 'number'
          ? `<span class="bar"><i style="width:${(value * 100).toFixed(0)}%"></i></span>
             <span class="num">${value.toFixed(2)}</span>`
          : '<span class="muted">not assessed</span>'}</td>
      </tr>`).join('')}</tbody>
    </table>
    <p class="fineprint">Raw pipeline scores, reported separately on purpose and never combined into one
      number. They are not calibrated probabilities.</p>

    <h4>Severity</h4>
    ${finding.severity && finding.severity.label !== 'not_assessed' ? `
      <p><span class="pill sev-${esc(finding.severity.label)}">${esc(finding.severity.label)}</span>
        ${scale ? `<span class="muted">${esc(scale.display_name)}</span>` : ''}</p>
      ${(finding.severity.basis || []).length
        ? `<ul class="basis">${finding.severity.basis.map((b) => `<li>${esc(b)}</li>`).join('')}</ul>` : ''}
      ${scale ? `<p class="fineprint">${esc(scale.limitations)}</p>` : ''}`
      : `<p class="muted">No severity estimate. ${scale ? esc(scale.limitations) : ''}</p>`}

    ${(finding.questionnaire_support || []).length ? `
      <h4>Questionnaire context</h4>
      <ul class="qcontext">${finding.questionnaire_support.map((q) => `<li>${esc(q)}</li>`).join('')}</ul>
      <p class="fineprint">User-reported, from the existing questionnaire. Kept separate from what was seen
        in the photographs, and it did not drive the visual classification.</p>` : ''}

    <h4>Differential possibilities</h4>
    ${(finding.differentials || []).length
      ? `<ul class="diffs">${finding.differentials.map((d) => {
        const e = ontologyEntry(d.ontology_id);
        return `<li><strong>${esc(e ? e.display_name : d.ontology_id)}</strong> — ${esc(d.note)}</li>`;
      }).join('')}</ul>`
      : '<p class="muted">None recorded.</p>'}

    ${entry ? `
      <h4>What this label relies on</h4>
      <dl class="detail-grid">
        <dt>Expected visual cues</dt><dd>${entry.expected_visual_cues.map(esc).join('; ')}</dd>
        <dt>Common confounders</dt><dd>${entry.common_confounders.map(esc).join('; ')}</dd>
        <dt>Required evidence</dt><dd>${entry.required_evidence.map(esc).join('; ')}</dd>
        <dt>Photographs sufficient?</dt>
        <dd>${entry.photographs_sufficient === true ? 'Usually, for a tentative visual assessment'
          : entry.photographs_sufficient === 'limited' ? 'Only partly — read the limitations'
          : 'No'}</dd>
        <dt>Specialist confirmation</dt>
        <dd>${entry.requires_specialist_confirmation
          ? '<strong>Recommended.</strong> Professional evaluation recommended for this label.'
          : 'Not specifically indicated by this label alone.'}</dd>
      </dl>
      ${entry.safety_notes ? `<p class="escalate">${esc(entry.safety_notes)}</p>` : ''}` : ''}

    <h4>Limitations</h4>
    <ul class="limits">
      ${(finding.limitations || []).map((l) => `<li class="limit-warning">${esc(l)}</li>`).join('')}
      ${entry ? `<li class="limit-warning">${esc(entry.limitations)}</li>` : ''}
      ${sub && sub.note ? `<li class="limit-warning">${esc(sub.note)}</li>` : ''}
    </ul>

    <h4>Supporting visual evidence</h4>
    ${(finding.bounding_boxes || []).length ? `
      <ul class="boxes">${finding.bounding_boxes.map((b) => `<li>
        <strong>${esc(viewLabel(b.view_id))}</strong>
        <code>[${b.box.map((n) => n.toFixed(3)).join(', ')}]</code>
      </li>`).join('')}</ul>
      <p class="fineprint">Normalized coordinates in the cropped, aligned source view
        (${esc(state.report.coordinate_space)}). Crops are not shown here: this report carries no image
        references, so there is nothing to display without re-uploading the photographs.</p>`
      : '<p class="muted">No region of interest was recorded for this finding.</p>'}
    ${finding.segmentation_reference
      ? `<p class="muted">Mask reference: <code>${esc(finding.segmentation_reference)}</code></p>` : ''}`;
}

const viewLabel = (id) => {
  const view = (state.report.views || []).find((v) => v.view_id === id);
  return view ? view.label : id;
};

function selectFinding(id) {
  state.selectedId = id;
  const finding = state.report.findings.find((f) => f.finding_id === id) || null;
  renderDetail(finding);
  highlight(id);
  if (finding) {
    $('#detailSection').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

function highlight(id) {
  if (state.face) state.face.highlight(id);
  if (state.fallback) state.fallback.highlight(id);
}

// ------------------------------------------------- views, quality, questionnaire

function renderViews() {
  $('#views').innerHTML = state.report.views.map((view) => `
    <article class="view-card q-${esc(view.quality.status)}">
      <header>
        <h4>${esc(view.label)}</h4>
        <span class="pill ${view.quality.status === 'usable' ? '' : 'pill-warn'}">
          ${esc(QUALITY_TEXT[view.quality.status] || view.quality.status)}</span>
      </header>
      ${view.present ? '' : '<p class="limit-blocking">This required view is missing.</p>'}
      <p class="muted">Landmarks ${view.landmarks_found ? 'found' : 'not found'}${view.pose_estimate
        ? ` · yaw ${view.pose_estimate.yaw_deg}°, pitch ${view.pose_estimate.pitch_deg}°, roll ${view.pose_estimate.roll_deg}°`
        : ''}</p>
      <ul class="checks">
        ${Object.entries(view.quality.checks).map(([name, result]) => `
          <li class="check-${esc(result)}"><span>${esc(name.replace(/_/g, ' '))}</span>
            <span>${esc(CHECK_TEXT[result] || result)}</span></li>`).join('')}
      </ul>
      ${view.quality.messages.length ? `<ul class="limits">${view.quality.messages
        .map((m) => `<li class="limit-warning">${esc(m)}</li>`).join('')}</ul>` : ''}
    </article>`).join('');
}

function renderQuestionnaire() {
  const q = state.report.questionnaire_context;
  $('#questionnaire').innerHTML = `
    <p class="muted">${esc(q.source_note)}</p>
    ${q.completed ? '' : '<p class="limit-warning">The questionnaire was not completed.</p>'}
    <table class="qtable">
      <thead><tr><th>Existing field</th><th>Answer</th><th>How it is used here</th></tr></thead>
      <tbody>${q.mapped.map((row) => `<tr>
        <td><code>${esc(row.field)}</code></td>
        <td>${esc(Array.isArray(row.value) ? row.value.join(', ') : row.value)}</td>
        <td>${esc(row.relevance)}</td>
      </tr>`).join('')}</tbody>
    </table>
    ${(q.missing || []).length ? `
      <h4>Missing or unavailable</h4>
      <ul class="limits">${q.missing.map((m) => `
        <li class="limit-warning"><code>${esc(m.field)}</code> — ${esc(m.reason)}</li>`).join('')}</ul>` : ''}`;
}

function renderSafety() {
  const flags = state.report.escalation_flags || [];
  $('#safety').innerHTML = `
    ${flags.length ? `<div class="escalate">
      <h4>Flagged for professional evaluation</h4>
      <ul>${flags.map((f) => `<li>${esc(f.message || f)}</li>`).join('')}</ul>
    </div>` : ''}
    <h4>Seek in-person care, regardless of what this page shows, for</h4>
    <ul class="escalation-list">
      <li>A pigmented spot that is changing, irregular, asymmetric or multi-coloured.</li>
      <li>Any lesion that bleeds, ulcerates or will not heal.</li>
      <li>Significant swelling, spreading redness, warmth or other signs of infection.</li>
      <li>Burns to the face, or anything involving the eye.</li>
      <li>Severe pain, blistering, or a rash spreading quickly.</li>
      <li>Facial swelling with breathing or swallowing difficulty, or feeling unwell with a rash — treat as urgent.</li>
    </ul>
    <p class="disclaimer">${esc(state.report.disclaimer)}</p>`;
}

// --------------------------------------------------------------- F. export

function downloadJSON() {
  const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `skin-analysis-report-${state.report.assessment_date}.json`;
  link.click();
  URL.revokeObjectURL(url);
}

function prepareForPrint() {
  const holder = $('#printShot');
  if (state.mode === '3d' && state.face) {
    const image = new Image();
    image.src = state.face.snapshot();
    image.alt = 'The 3D face as currently displayed';
    holder.replaceChildren(image);
  } else if (state.fallback) {
    holder.innerHTML = state.fallback.svgMarkup();
  }
  $('#printStamp').textContent = `Printed ${new Date().toISOString().slice(0, 10)}`;
}

// ----------------------------------------------------------------- bootstrap

function wireStageControls() {
  $('#viewButtons').querySelectorAll('button[data-az]').forEach((button) => {
    button.addEventListener('click', () => {
      $('#viewButtons').querySelectorAll('button').forEach((b) => b.classList.remove('on'));
      button.classList.add('on');
      if (state.face) state.face.view(Number(button.dataset.az));
    });
  });
  $('#resetView').addEventListener('click', () => state.face && state.face.reset());
  $('#boundaryToggle').addEventListener('change', (event) => {
    const on = event.target.checked;
    if (state.face) state.face.setBoundaries(on);
    if (state.fallback) state.fallback.setBoundaries(on);
  });
  $('#severityFilter').addEventListener('change', (event) => {
    state.minSeverity = event.target.value;
    applyFilters();
  });
  $('#uncertainToggle').addEventListener('change', (event) => {
    state.showUncertain = event.target.checked;
    applyFilters();
  });
  $('#printBtn').addEventListener('click', () => { prepareForPrint(); window.print(); });
  $('#jsonBtn').addEventListener('click', downloadJSON);
  window.addEventListener('beforeprint', prepareForPrint);

  document.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-finding]');
    if (button) selectFinding(button.dataset.finding);
  });
}

function showFallback(reason) {
  state.mode = '2d';
  $('#stage').classList.add('is-fallback');
  $('#fallbackNote').hidden = false;
  $('#fallbackNote').textContent = `Showing the 2D annotated diagram instead of the 3D face. ${reason}`;
  $('#viewButtons').hidden = true;
  $('#resetView').hidden = true;
}

async function main() {
  const params = new URLSearchParams(location.search);
  const reportUrl = params.get('report') || 'data/sample_report.json';

  const [report, ontology] = await Promise.all([
    fetch(reportUrl).then((r) => {
      if (!r.ok) throw new Error(`The report at ${reportUrl} could not be read.`);
      return r.json();
    }),
    fetch('data/ontology.json').then((r) => {
      if (!r.ok) throw new Error('data/ontology.json could not be read.');
      return r.json();
    }),
    loadRegionMap(),
  ]);
  state.report = report;
  state.ontology = ontology;
  state.marks = report.findings.map(markFor);
  for (const category of ontology.categories) state.categoriesOn.add(category.id);

  if (report.ontology_version !== ontology.ontology_version) {
    $('#versionWarning').hidden = false;
    $('#versionWarning').textContent = `This report was produced against ontology ${report.ontology_version}; `
      + `the loaded ontology is ${ontology.ontology_version}. Labels may not line up.`;
  }
  if (report.region_map_version !== regionMapVersion()) {
    $('#regionWarning').hidden = false;
    $('#regionWarning').textContent = `This report targets region map ${report.region_map_version}; `
      + `this page uses ${regionMapVersion()}. Some findings may not be placeable.`;
  }
  if (report.data_status === 'sample') {
    $('#sampleBanner').hidden = false;
    $('#sampleBanner').innerHTML = `<strong>Sample data.</strong> ${esc(report.data_status_note)}`;
  }

  $('#meta').innerHTML = `
    <span>Assessed ${esc(report.assessment_date)}</span>
    <span>Report ${esc(report.report_version)}</span>
    <span>Ontology ${esc(report.ontology_version)}</span>
    <span>Region map ${esc(report.region_map_version)}</span>`;

  renderOverview();
  renderControls();
  renderViews();
  renderQuestionnaire();
  renderSafety();
  renderDetail(null);

  // The 2D map is always built: it is the fallback and the printed figure.
  try {
    state.fallback = await createFaceMap2D($('#fallback'));
    state.fallback.onSelect = (mark) => selectFinding(mark.id);
    state.fallback.setFindings(state.marks);
  } catch (error) {
    $('#fallback').innerHTML = `<p class="limit-blocking">${esc(error.message)}</p>`;
  }

  // ?map=2d forces the flat diagram, for printing, for low-power devices, and for
  // checking that the fallback itself still works.
  if (params.get('map') === '2d') {
    showFallback('Requested with ?map=2d.');
    wireStageControls();
    applyFilters();
    return;
  }

  try {
    state.face = await createFace3D($('#scene'), $('#stage'));
    state.face.onSelect = (mark) => selectFinding(mark.id);
    state.face.onHover = (mark, event) => {
      const tip = $('#tip');
      if (!mark) { tip.hidden = true; return; }
      const sub = subregion(mark.subregionId);
      tip.hidden = false;
      tip.innerHTML = `<strong>${esc(mark.label)}</strong><br>${esc(sub ? sub.name : '')}`;
      const rect = $('#stage').getBoundingClientRect();
      tip.style.left = `${event.clientX - rect.left}px`;
      tip.style.top = `${event.clientY - rect.top}px`;
    };
    const unplaceable = state.face.setFindings(state.marks);
    if (unplaceable.length) {
      $('#unplaceable').hidden = false;
      $('#unplaceable').textContent = `${unplaceable.length} finding(s) have no subregion and are not drawn `
        + `on the face: ${unplaceable.join(', ')}. They are listed in the tables below.`;
    }
    state.face.view(0, 0.01);
  } catch (error) {
    console.warn('3D face unavailable:', error);
    showFallback(error.message);
  }

  wireStageControls();
  applyFilters();
}

main().catch((error) => {
  document.body.insertAdjacentHTML('afterbegin',
    `<p class="fatal">This page could not load its data. ${esc(error.message)}</p>`);
  console.error(error);
});
