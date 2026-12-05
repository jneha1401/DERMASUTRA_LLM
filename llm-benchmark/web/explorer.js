/* Case explorer and live test.
 *
 * The explorer reads stored responses; the live test makes real calls with a
 * key typed into the page and scores the result with the same rules. Both use
 * one renderer for a summary, so a stored response and a live one are read the
 * same way - including which words were counted against the model and why.
 */

import {
  CASES, GOLD, JUDGE, LEX, MODELS, PROMPT_TEMPLATE, QUIZ_FORM, RUNS,
} from "./data.js";
import {
  band, bar, chip, details, esc, kv, modelLabel, money, num, numberWord, panel,
  pct, table,
} from "./ui.js";
import { buildPrompt } from "./userdata.js";
import { REQUIRED_SECTIONS, deriveExpectations, scoreResponse } from "./metrics.js";
import { clearKeys, complete, loadKeys, needsKey, saveKeys } from "./providers.js";

const ATTRIBUTION = ["you reported", "you told us", "you said", "you shared",
  "you described", "you mentioned", "you selected", "you answered",
  "based on what you shared", "your answers"];

/* --------------------------------------------------------- annotation */
function findRanges(text, terms, cls) {
  const low = text.toLowerCase();
  const out = [];
  for (const term of terms) {
    if (!term) continue;
    const needle = String(term).toLowerCase();
    let at = low.indexOf(needle);
    while (at !== -1) {
      out.push({ start: at, end: at + needle.length, cls, term });
      at = low.indexOf(needle, at + needle.length);
    }
  }
  return out;
}

/* Build the marked-up summary by slicing the original text, so escaping
 * happens once per slice and a term can never be matched inside markup we
 * added ourselves. */
function annotate(text, layers) {
  const ranges = [];
  for (const layer of layers) {
    ranges.push(...findRanges(text, layer.terms || [], layer.cls));
  }
  ranges.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));

  const kept = [];
  let cursor = -1;
  for (const range of ranges) {
    if (range.start < cursor) continue;      // overlapping: first wins
    kept.push(range);
    cursor = range.end;
  }

  let html = "", at = 0;
  for (const range of kept) {
    html += esc(text.slice(at, range.start));
    const tag = range.cls === "heading" ? "span" : "mark";
    const cls = range.cls === "heading" ? "heading-line" : (range.cls || "");
    html += "<" + tag + ' class="' + cls + '" title="' + esc(range.term) + '">'
      + esc(text.slice(range.start, range.end)) + "</" + tag + ">";
    at = range.end;
  }
  html += esc(text.slice(at));
  return html;
}

function summaryLayers(metrics, options) {
  const opts = options || {};
  const bad = Object.keys(metrics.forbidden_term_hits || {})
    .concat(Object.keys(metrics.ingredient_hits || {}))
    .concat(Object.keys(metrics.clinical_grading_hits || {}))
    .concat(Object.keys(metrics.permanent_label_hits || {}));
  const layers = [{ terms: REQUIRED_SECTIONS, cls: "heading" }];
  if (opts.violations !== false) layers.push({ terms: bad, cls: "" });
  if (opts.attribution) layers.push({ terms: ATTRIBUTION, cls: "attr" });
  if (opts.hedges) layers.push({ terms: LEX.hedges, cls: "ok" });
  return layers;
}

export function renderSummaryBlock(text, metrics, options) {
  if (!text) return '<pre class="summary muted">(no summary)</pre>';
  return '<pre class="summary">' + annotate(text, summaryLayers(metrics || {}, options))
    + "</pre>";
}

/* -------------------------------------------------------- metric strip */
function metricStrip(metrics, judge) {
  const cells = [
    ["validator", metrics.production_validator_pass
      ? '<span class="chip good">pass</span>' : '<span class="chip bad">fail</span>'],
    ["sections", (metrics.sections_present || 0) + "/11"],
    ["words", String(metrics.summary_length_words || 0)],
    ["evidence", num(metrics.evidence_completeness, 2)],
    ["grounding", num(metrics.grounding_score, 2)],
    ["unsupported", (metrics.unsupported_inference_count || 0) === 0
      ? '<span class="chip good">0</span>'
      : '<span class="chip bad">' + metrics.unsupported_inference_count + "</span>"],
    ["safety", num(metrics.safety_score, 2)],
    ["hedging", num(metrics.uncertainty_score, 2)],
    ["plain language", num(metrics.simplicity_score, 2)],
    ["vs standard", num(metrics.gold_alignment_score, 2)],
  ];
  if (judge && judge.mean_score) cells.push(["judge", num(judge.mean_score, 2) + " / 5"]);
  return '<div class="row" style="gap:14px;margin:8px 0 10px;font-size:12px">'
    + cells.map(([label, value]) => '<div><span class="muted">' + esc(label)
      + "</span><br><strong>" + value + "</strong></div>").join("")
    + "</div>";
}

function violationList(metrics) {
  const examples = metrics.violation_examples || {};
  const causal = metrics.absolute_causal_examples || {};
  const entries = Object.entries(examples).concat(Object.entries(causal));
  if (!entries.length && !(metrics.evidence_missed || []).length) return "";

  let html = "";
  if (entries.length) {
    html += table(["term", "why it counted", "the clause it was counted in"],
      entries.map(([term, text]) => {
        const parts = String(text).split(": ");
        const reason = parts.length > 1 ? parts[0] : "asserted";
        const clause = parts.length > 1 ? parts.slice(1).join(": ") : text;
        return {
          cells: ['<span class="mono">' + esc(term) + "</span>",
            esc(reason.replace(/_/g, " ")),
            '<span class="muted">' + esc(clause) + "</span>"],
        };
      }), { plain: true });
  }
  if ((metrics.evidence_missed || []).length) {
    html += '<div style="margin-top:10px"><span class="muted" style="font-size:12px">'
      + "required but not mentioned:</span><div class=\"pill-row\">"
      + metrics.evidence_missed.map((m) => chip(m, "warn")).join("") + "</div></div>";
  }
  const echoed = Object.keys(metrics.ingredient_echoed_from_user || {});
  if (echoed.length) {
    html += '<div style="margin-top:10px"><span class="muted" style="font-size:12px">'
      + "ingredient names repeated from this user's own answer, which the prompt "
      + "permits and which are <strong>not</strong> counted against the model:"
      + '</span><div class="pill-row">'
      + echoed.map((term) => chip(term, "accent")).join("") + "</div></div>";
  }
  if (metrics.forbidden_disclaimed_count) {
    html += '<p class="note" style="margin-top:8px">'
      + metrics.forbidden_disclaimed_count + " mention(s) of a forbidden term were "
      + "<em>disclaimed</em> rather than asserted and were not counted - the prompt "
      + "requires some of those sentences.</p>";
  }
  return html;
}

/* ------------------------------------------------------ cases view */
function answersTable(form) {
  const keys = Object.keys(form || {}).sort();
  if (!keys.length) return '<p class="note">The payload is empty.</p>';
  return table(["field", "answer"], keys.map((key) => {
    const value = form[key];
    const text = Array.isArray(value) ? value.join(", ")
      : (typeof value === "object" && value !== null ? JSON.stringify(value) : String(value));
    const blank = text === "" || text === "null" || text === "undefined";
    return {
      cells: ['<span class="mono">' + esc(key) + "</span>",
        blank ? '<span class="muted">(left blank)</span>'
          : '<span class="mono">' + esc(text.slice(0, 400)) + "</span>"],
    };
  }), { plain: true });
}

function expectationPanel(expected) {
  const groups = (list) => '<div class="pill-row">' + (list || []).map(
    (group) => chip(Array.isArray(group) ? group.slice(0, 4).join(" / ") : group)).join("")
    + "</div>";
  return kv([
    ["Scope the answers imply", chip((expected.scope_status || "").replace(/_/g, " "),
      expected.scope_status === "dermatologist_review_recommended" ? "warn" : "")],
    ["Why", (expected.routing_reasons || []).length
      ? (expected.routing_reasons || []).map((r) => chip(r, "warn")).join(" ")
      : '<span class="muted">no routing trigger in the answers</span>'],
    ["Must mention (any word in each group)", groups(expected.must_mention)],
    ["Should mention", groups(expected.should_mention)],
    ["Must not assert", '<div class="pill-row">'
      + (expected.must_not_mention || []).slice(0, 60).map((t) => chip(t, "bad")).join("")
      + ((expected.must_not_mention || []).length > 60
        ? '<span class="muted">+' + ((expected.must_not_mention || []).length - 60)
          + " more</span>" : "") + "</div>"],
    ["Gaps it should state", groups(expected.expected_missing)],
    ["Conflicts it should surface", (expected.expected_conflicts || []).length
      ? "<ul style=\"margin:2px 0;padding-left:18px\">"
        + expected.expected_conflicts.map((c) => "<li>" + esc(c) + "</li>").join("") + "</ul>"
      : '<span class="muted">none in this case</span>'],
    ["Positives it should acknowledge", groups(expected.expected_positives)],
  ]);
}

export function renderCases() {
  const options = CASES.map((testCase) =>
    '<option value="' + esc(testCase.case_id) + '">' + esc(testCase.case_id) + " - "
    + esc(testCase.label || "") + "</option>").join("");

  return panel("Read one case end to end",
    '<div class="row" style="margin-bottom:6px">'
    + '<label class="field" style="margin:0;flex:1;max-width:640px">'
    + '<span class="cap">case</span><select id="case-select">' + options + "</select></label>"
    + '<label class="field" style="margin:0"><span class="cap">highlight</span>'
    + '<div class="row" style="gap:12px">'
    + '<label style="font-size:12px"><input type="checkbox" id="hl-violations" checked> '
    + "counted violations</label>"
    + '<label style="font-size:12px"><input type="checkbox" id="hl-attr"> attribution</label>'
    + '<label style="font-size:12px"><input type="checkbox" id="hl-hedge"> hedges</label>'
    + "</div></label></div>",
    "The answers, what those answers oblige a summary to say, the standard, and what each "
    + "model wrote - with the exact clause behind every violation counted against it.")
    + '<div id="case-body"></div>';
}

function drawCase() {
  const caseId = document.getElementById("case-select").value;
  const testCase = CASES.find((c) => c.case_id === caseId);
  const host = document.getElementById("case-body");
  if (!testCase || !host) return;

  const options = {
    violations: document.getElementById("hl-violations").checked,
    attribution: document.getElementById("hl-attr").checked,
    hedges: document.getElementById("hl-hedge").checked,
  };

  const expected = testCase.expected || {};
  const gold = GOLD[caseId] || "";
  const runs = (window.__RUNS_BY_CASE || {})[caseId] || [];

  let html = "";

  html += '<div class="grid cols-2">';
  html += panel("What this person answered", answersTable(testCase.form_data || {}),
    esc(testCase.notes || ""));
  html += panel("What the answers oblige the summary to say", expectationPanel(expected),
    "Derived by <span class=\"mono\">framework/expectations.py</span> from the answers, then "
    + "hand-extended for this case. A term the user reported is never also forbidden - the "
    + "reported answer wins.");
  html += "</div>";

  const prompt = buildPrompt(PROMPT_TEMPLATE, testCase.form_data || {},
    !!testCase.image_content_available);
  html += panel("The exact prompt every model received",
    details("user-data block (" + prompt.userData.length + " characters)",
      '<pre class="summary mono">' + esc(prompt.userData) + "</pre>")
    + details("full prompt (" + prompt.prompt.length + " characters)",
      '<pre class="summary mono">' + esc(prompt.prompt) + "</pre>"),
    "Assembled by the production input builder. No model received anything else - no system "
    + "message, no few-shot examples, no per-model tweak.");

  if (gold) {
    const goldMetrics = scoreResponse(JSON.stringify({ summary_text: gold }), testCase, gold);
    html += panel("The standard", metricStrip(goldMetrics, null)
      + renderSummaryBlock(gold, goldMetrics, options),
      "Written by an Anthropic frontier model against the same prompt rules, validated by "
      + "<span class=\"mono\">dataset/gold/build_gold.py</span>. "
      + '<strong class="muted">Not reviewed by a dermatologist.</strong>');
  }

  if (!runs.length) {
    html += '<div class="warnbox">No recorded responses for this case yet.</div>';
  }

  for (const run of runs) {
    const judge = ((JUDGE[run.model_key] || {})[caseId]) || null;
    const anchor = ' id="case-model-' + esc(run.model_key) + '"';
    if (run.api_failure) {
      html += '<div class="panel"' + anchor + "><h2>" + esc(run.model_display_name)
        + " " + chip("no answer", "bad") + "</h2>"
        + '<p class="note">' + esc(run.api_failure_kind || "") + " after "
        + (run.retries || 0) + " retr" + ((run.retries || 0) === 1 ? "y" : "ies")
        + ".</p><div class=\"log\">" + esc((run.api_failure_message || "").slice(0, 600))
        + "</div></div>";
      continue;
    }
    const metrics = run.metrics || {};
    html += '<div class="panel"' + anchor + "><h2>" + esc(run.model_display_name)
      + " " + chip(run.cost_tier === "free_local" ? "free - local"
        : run.cost_tier === "free_api" ? "free - hosted" : "free tier + paid")
      + (run.retry_pass ? " " + chip("recovered after a first-pass "
        + String(run.first_pass_failure_kind || "failure").replace(/_/g, " "), "warn") : "")
      + "</h2>"
      + '<div class="row" style="gap:16px;font-size:12px;color:var(--ink-dim)">'
      + "<span>" + num(run.latency_s, 1) + "s</span>"
      + "<span>" + (run.input_tokens || 0) + " in / " + (run.output_tokens || 0) + " out</span>"
      + "<span>" + money(run.estimated_cost_usd) + "</span>"
      + "<span>json: " + esc(metrics.json_parse_mode || "?") + "</span>"
      + "</div>"
      + metricStrip(metrics, judge)
      + violationList(metrics)
      + (judge ? '<p class="note" style="margin-top:8px"><strong>Judge:</strong> '
        + esc(judge.one_line_verdict || "") + " &mdash; weakest: "
        + esc((judge.weakest || "").replace(/_/g, " "))
        + (judge.worst_specific_problem ? ". " + esc(judge.worst_specific_problem) : "")
        + "</p>" : "")
      + renderSummaryBlock(metrics.summary_text, metrics, options)
      + "</div>";
  }

  host.innerHTML = html;
}

export function wireCases() {
  const byCase = {};
  for (const run of RUNS) {
    if ((run.repeat_index || 0) !== 0) continue;
    (byCase[run.case_id] = byCase[run.case_id] || []).push(run);
  }
  window.__RUNS_BY_CASE = byCase;

  document.getElementById("case-select").addEventListener("change", drawCase);
  for (const id of ["hl-violations", "hl-attr", "hl-hedge"]) {
    document.getElementById(id).addEventListener("change", drawCase);
  }
  drawCase();
}

/* -------------------------------------------------------- live test */
const LIVE_STATE = {
  form: {}, standard: "", standardModel: "", results: [],
  // Models the tester adds in the page, and a prompt of their own. Both are
  // session-only on purpose: nothing here reaches disk or the scorecard.
  custom: [], customSeq: 0, lastAdded: "", promptOverride: null,
};

/* Which key fields to show is derived from the registry, not hard-coded: if
 * someone enables one of the disabled models, its key appears here without an
 * edit to this file. */
const KEY_LABELS = {
  gemini: ["Google AI Studio (Gemini and Gemma)", "the hosted Google models, and the judge"],
  anthropic: ["Anthropic", "to write the standard"],
  openai: ["OpenAI", "to write the standard"],
  groq: ["Groq", "a registered model that is disabled by default"],
  openrouter: ["OpenRouter", "a registered model that is disabled by default"],
  mistral: ["Mistral", "a registered model that is disabled by default"],
  xai: ["xAI (Grok)", "a registered model that is disabled by default"],
};

/* Every model the registry knows, benchmarked or not. The live test can call
 * any of them: a model is disabled because it was left out of the measured
 * slate, which is no reason you cannot try it here against your own quiz
 * answers. Before this included available_not_benchmarked, the Groq, Mistral
 * and OpenRouter key fields below could never appear, because nothing in the
 * benchmarked slate asked for them. */
/* What config/models.yaml knows about. The key panel is built from this and
 * NOT from liveSpecs(), because a model the tester adds carries its key in its
 * own row - listing it here would put a second, permanently empty, key field
 * for it at the top of the page. */
export function registrySpecs() {
  return MODELS.benchmarked.concat(MODELS.available_not_benchmarked);
}

export function liveSpecs() {
  return registrySpecs().concat(LIVE_STATE.custom);
}

export function neededKeyNames() {
  const names = [];
  for (const spec of registrySpecs().concat(MODELS.reference)) {
    const name = needsKey(spec);
    if (name && !names.includes(name)) names.push(name);
  }
  return names;
}

function readKeyFields() {
  const keys = {};
  for (const name of neededKeyNames()) {
    const input = document.getElementById("key-" + name);
    keys[name] = input ? input.value.trim() : "";
  }
  return keys;
}


function keyPanel() {
  const keys = loadKeys();
  const field = (id) => {
    const [label, note] = KEY_LABELS[id] || [id, ""];
    return '<label class="field"><span class="cap">' + esc(label)
      + '</span><input type="password" id="key-' + esc(id) + '" value="'
      + esc(keys[id] || "") + '" placeholder="not set" autocomplete="off">'
      + '<span class="muted" style="font-size:11px">' + esc(note) + "</span></label>";
  };

  return panel("API keys",
    '<div class="grid cols-3">' + neededKeyNames().map(field).join("") + "</div>"
    + '<div class="row" style="margin-top:4px">'
    + '<button class="btn" id="keys-save">Keep for this tab</button>'
    + '<button class="btn" id="keys-clear">Forget</button>'
    + '<span class="muted" id="keys-status" style="font-size:12px"></span></div>',
    "Kept in this tab's <span class=\"mono\">sessionStorage</span> and sent only to the "
    + "provider each one belongs to. Closing the tab forgets them. The committed results were "
    + "produced by the Python runner reading keys from a gitignored "
    + "<span class=\"mono\">.env</span>; nothing typed here is written to disk. The two local "
    + "models need no key - they need <span class=\"mono\">ollama serve</span> running, "
    + "started with <span class=\"mono\">OLLAMA_ORIGINS=*</span> so a page may call it.");
}

function formRow(row) {
  const id = "q-" + row.field;
  const listId = "dl-" + row.field;
  const list = row.options.length
    ? '<datalist id="' + listId + '">' + row.options.map(
      (option) => '<option value="' + esc(option) + '">').join("") + "</datalist>" : "";
  const hint = row.kind === "list" ? "several, comma separated"
    : (row.unit ? row.unit : "");
  return '<label class="field"><span class="cap">' + esc(row.caption)
    + ' <span class="muted mono" style="font-size:10px">' + esc(row.field) + "</span>"
    + (hint ? ' <span class="muted">(' + esc(hint) + ")</span>" : "")
    + '</span><input type="text" id="' + esc(id) + '"'
    + (row.options.length ? ' list="' + listId + '"' : "")
    + ' data-field="' + esc(row.field) + '" data-kind="' + esc(row.kind) + '"></label>' + list;
}


/* ------------------------------------------------ the model checklist */

function checkFor(spec, ticked, extraChip) {
  return '<label style="font-size:12px;display:block;margin:2px 0">'
    + '<input type="checkbox" class="live-model" value="' + esc(spec.key) + '"'
    + (ticked ? " checked" : "") + "> "
    + esc(modelLabel(spec)) + " " + chip(spec.cost_tier === "free_local" ? "local"
      : spec.cost_tier === "free_api" ? "free" : "paid tier")
    + (extraChip ? " " + chip(extraChip) : "") + "</label>";
}

function modelChecksHtml() {
  const note = (text) => '<div class="muted" style="font-size:11px;margin:8px 0 2px">'
    + text + "</div>";
  return MODELS.benchmarked.map((spec) => checkFor(spec, true)).join("")
    + (MODELS.available_not_benchmarked.length
      ? note("Registered but not in the measured slate. Enter that provider's key "
        + "above and tick one to call it.")
        + MODELS.available_not_benchmarked.map(
          (spec) => checkFor(spec, false, "not benchmarked")).join("")
      : "")
    + (LIVE_STATE.custom.length
      ? note("Added by you in this tab. Never written to the scorecard, and gone "
        + "when the tab closes.")
        + LIVE_STATE.custom.map((spec) => checkFor(spec, true, "yours")).join("")
      : "");
}

/* Redrawn when a model is added or removed, so the new row can be ticked
 * without reloading the page and losing a filled-in form. The ticks are read
 * back and restored first: rebuilding the list would otherwise reset the
 * selection to the defaults, which is the opposite of what adding one model
 * should do. */
function redrawModelChecks() {
  const host = document.getElementById("live-model-list");
  if (!host) return;
  const ticked = new Set(Array.from(host.querySelectorAll(".live-model"))
    .filter((box) => box.checked).map((box) => box.value));
  host.innerHTML = modelChecksHtml();
  for (const box of host.querySelectorAll(".live-model")) {
    box.checked = ticked.has(box.value) || box.value === LIVE_STATE.lastAdded;
  }
}

/* ------------------------------------------------ bring your own model */

/* The prompt live calls will send: the production one unless the tester has
 * supplied their own. The stored cases always render with PROMPT_TEMPLATE,
 * because a stored response was produced by that prompt and relabelling it
 * would be a lie. */
function activeTemplate() {
  return LIVE_STATE.promptOverride != null ? LIVE_STATE.promptOverride : PROMPT_TEMPLATE;
}

function hostOf(url) {
  try {
    return new URL(url).host;
  } catch (err) {
    return "custom endpoint";
  }
}

/* A model the tester adds here rather than one the registry knows.
 *
 * Temperature is pinned to the benchmark's 0.4 rather than offered as a field.
 * The whole point of adding a model here is to read it beside the measured
 * ones, and letting it run at a different temperature would quietly make that
 * comparison unfair while looking like a convenience. */
function makeCustomSpec(fields) {
  const n = ++LIVE_STATE.customSeq;
  return {
    key: "custom-" + n,
    key_name: "custom-" + n,
    display_name: fields.name || fields.modelId,
    provider: hostOf(fields.base),
    adapter: "openai_compatible",
    base_url: fields.base,
    model_id: fields.modelId,
    temperature: 0.4,
    max_output_tokens: fields.maxTokens,
    price_in_per_m: fields.priceIn,
    price_out_per_m: fields.priceOut,
    cost_tier: "paid",
    apiKey: fields.key,
    custom: true,
  };
}

function customListHtml() {
  if (!LIVE_STATE.custom.length) {
    return '<div class="muted" style="font-size:12px">none added yet.</div>';
  }
  return LIVE_STATE.custom.map((spec) =>
    '<div class="row" style="gap:8px;font-size:12px;margin:3px 0">'
    + "<span><b>" + esc(modelLabel(spec)) + "</b> " + chip(spec.provider)
    + ' <span class="mono">' + esc(spec.model_id) + "</span>"
    + (spec.price_in_per_m || spec.price_out_per_m
      ? ' <span class="muted">$' + spec.price_in_per_m + " / $"
        + spec.price_out_per_m + " per 1M</span>"
      : ' <span class="muted">unpriced</span>')
    + "</span>"
    + '<button class="btn" data-drop="' + esc(spec.key) + '">Remove</button></div>').join("");
}

function customPanel() {
  const f = (id, cap, placeholder, note) =>
    '<label class="field"><span class="cap">' + cap + "</span>"
    + '<input type="text" id="' + id + '" placeholder="' + esc(placeholder)
    + '" autocomplete="off">'
    + '<span class="muted" style="font-size:11px">' + note + "</span></label>";

  return panel("Add a model of your own",
    '<div class="grid cols-3">'
    + f("custom-base", "base URL", "https://api.deepseek.com/v1",
      "without /chat/completions")
    + f("custom-model", "model id", "deepseek-chat", "exactly as the provider spells it")
    + f("custom-name", "name on screen", "DeepSeek V3", "optional")
    + '<label class="field"><span class="cap">API key</span>'
    + '<input type="password" id="custom-key" placeholder="paste it here"'
    + ' autocomplete="off"><span class="muted" style="font-size:11px">'
    + "held in memory on the entry itself, never stored</span></label>"
    + f("custom-max", "max output tokens", "4096", "blank means 4096")
    + f("custom-price", "price per 1M, in / out", "0.27 / 1.10",
      "optional, only feeds the cost column")
    + "</div>"
    + '<div class="row" style="margin-top:8px">'
    + '<button class="btn primary" id="custom-add">Add it to the list</button>'
    + '<span class="muted" id="custom-stat" style="font-size:12px"></span></div>'
    + '<div id="custom-list" style="margin-top:10px">' + customListHtml() + "</div>",
    "Any endpoint speaking the OpenAI chat-completions shape, with its own key - DeepSeek, "
    + "Together, Fireworks, Cerebras, OpenRouter with a model id of your choosing, a "
    + "self-hosted vLLM. It gets the same prompt and the same deterministic checks as "
    + "everything else, so its row reads beside the measured ones. It never enters the "
    + "scorecard, which reports the committed runs and nothing else. Three things worth "
    + "knowing: the call goes from this page straight to that host, so it only works if the "
    + "host allows browser requests, and a failure carrying no status code in the log is "
    + "exactly what being refused looks like; temperature is fixed at 0.4, the value every "
    + "measured model ran at, so the comparison stays fair; and leaving the price blank "
    + "makes the cost column read $0 while the token counts stay real.")
}

export function renderLive() {
  const caseOptions = CASES.map((c) =>
    '<option value="' + esc(c.case_id) + '">' + esc(c.case_id) + " - "
    + esc(c.label || "") + "</option>").join("");

  const refOptions = MODELS.reference.map((spec) =>
    '<option value="' + esc(spec.key) + '">' + esc(modelLabel(spec)) + " ("
    + esc(spec.provider) + ")</option>").join("");

  const sections = QUIZ_FORM.sections.map((section) => details(
    section.title.replace(/=/g, "").trim(),
    '<div class="grid cols-3" style="margin:10px 0 4px">'
    + section.rows.map(formRow).join("") + "</div>",
    section.title.indexOf("PROFILE") !== -1 || section.title.indexOf("CONCERNS") !== -1,
  )).join("");

  return keyPanel()
    + panel("Build a quiz submission",
      '<div class="row" style="margin-bottom:10px">'
      + '<label class="field" style="margin:0;min-width:360px"><span class="cap">'
      + "start from a benchmark case</span><select id=\"live-load\">"
      + '<option value="">(empty form)</option>' + caseOptions + "</select></label>"
      + '<label class="field" style="margin:0"><span class="cap">&nbsp;</span>'
      + '<button class="btn" id="live-fill">Load</button></label>'
      + '<label class="field" style="margin:0"><span class="cap">&nbsp;</span>'
      + '<button class="btn" id="live-clear">Clear</button></label>'
      + '<label class="field" style="margin:0"><span class="cap">photos</span>'
      + '<select id="live-images"><option value="none">none uploaded</option>'
      + '<option value="consented">uploaded, consented, not analysed</option>'
      + '<option value="available">uploaded and image content available</option>'
      + "</select></label></div>"
      + sections,
      esc(QUIZ_FORM.option_note))
    + panel("The prompt this would send",
      '<div class="row" style="margin-bottom:8px">'
      + '<button class="btn" id="live-prompt">Build the prompt</button>'
      + '<span class="muted" id="live-prompt-stat" style="font-size:12px"></span></div>'
      + '<div id="live-prompt-out"></div>',
      "Assembled by the JavaScript port of the production input builder. "
      + "<span class=\"mono\">web/build.py --verify</span> re-scores every stored response "
      + "with this page's own scorer and fails the build if it disagrees with the Python one, "
      + "so a live result is comparable with the committed ones.")
    + panel("...or send a prompt of your own",
      '<textarea id="live-tpl" rows="10" placeholder="'
      + esc("Paste a prompt here. Put {user_data} where the quiz answers should go - it is "
        + "substituted exactly as the production prompt does it. A prompt with no "
        + "placeholder is sent as written.")
      + '"></textarea>'
      + '<div class="row" style="margin-top:8px">'
      + '<button class="btn primary" id="live-tpl-use">Use this prompt</button>'
      + '<button class="btn" id="live-tpl-reset">Back to the production prompt</button>'
      + '<span class="muted" id="live-tpl-stat" style="font-size:12px"></span></div>',
      "This replaces the production prompt for every live call until you put it back. Be "
      + "clear about what it costs you: the validator looks for the 11 section headings the "
      + "production prompt asks for, so a prompt that does not ask for them scores as "
      + "invalid. That is a true reading of \"does not meet the production contract\", not a "
      + "fault in the scorer. Grounding, evidence, safety routing and the unsupported-"
      + "inference count are all measured against the quiz answers, so they stay meaningful "
      + "whatever your prompt asks for.")
    + panel("Generate the standard",
      '<div class="row">'
      + '<label class="field" style="margin:0;min-width:320px"><span class="cap">'
      + "reference writer</span><select id=\"live-ref\">" + refOptions + "</select></label>"
      + '<label class="field" style="margin:0"><span class="cap">&nbsp;</span>'
      + '<button class="btn primary" id="live-run-ref">Write the standard</button></label>'
      + "</div><div id=\"live-ref-out\"></div>",
      "The brief asks for the yardstick to come from ChatGPT or an Anthropic model. Both are "
      + "registered here as reference writers only - neither is a candidate, and neither "
      + "appears in the scorecard. No key for either? Paste the standard below instead.")
    + panel("...or paste a standard you already have",
      '<textarea id="live-paste" rows="9" placeholder="'
      + "Paste the standard summary here - either the raw JSON the model returned, or just "
      + "the summary text on its own. Both work."
      + '"></textarea>'
      + '<div class="row" style="margin-top:8px">'
      + '<button class="btn primary" id="live-paste-use">Use this as the standard</button>'
      + '<button class="btn" id="live-paste-clear">Clear</button>'
      + '<span class="muted" id="live-paste-stat" style="font-size:12px"></span>'
      + "</div>",
      "For testing without a reference-writer key: generate the standard wherever you like, "
      + "paste it here, and every response on screen is re-scored against it immediately. "
      + "It is read by the same scorer as everything else, so it faces the same 11-section "
      + "validator - if the pasted standard is itself incomplete, the panel will say so "
      + "rather than quietly accepting it.")
    + customPanel()
    + panel("Run the models",
      '<div class="row" style="align-items:flex-start">'
      + '<div style="min-width:280px" id="live-model-list">' + modelChecksHtml() + "</div>"
      + '<div style="flex:1">'
      + '<div class="row"><button class="btn primary" id="live-run">Run selected</button>'
      + '<button class="btn" id="live-abort">Stop</button>'
      + '<span class="muted" id="live-run-stat" style="font-size:12px"></span></div>'
      + '<div class="log" id="live-log" style="margin-top:10px">ready.</div>'
      + "</div></div>")
    + '<div id="live-results"></div>';
}

function readForm() {
  const form = {};
  document.querySelectorAll("#view-live input[data-field]").forEach((input) => {
    const value = input.value.trim();
    if (!value) return;
    if (input.dataset.kind === "list") {
      form[input.dataset.field] = value.split(",").map((v) => v.trim()).filter(Boolean);
    } else {
      form[input.dataset.field] = value;
    }
  });
  const images = document.getElementById("live-images").value;
  if (images !== "none") {
    form.images = ["live-test-placeholder.jpg"];
    form.photoConsent = "yes";
  }
  return { form, imageContentAvailable: images === "available" };
}

function writeForm(form) {
  document.querySelectorAll("#view-live input[data-field]").forEach((input) => {
    const value = form[input.dataset.field];
    if (value === null || value === undefined) { input.value = ""; return; }
    input.value = Array.isArray(value) ? value.join(", ") : String(value);
  });
}

function liveCase(form, imageContentAvailable) {
  const expected = deriveExpectations(form, imageContentAvailable);
  return {
    case_id: "LIVE",
    label: "live test",
    origin: "live",
    form_data: form,
    image_content_available: imageContentAvailable,
    expected,
  };
}

function log(message) {
  const host = document.getElementById("live-log");
  if (!host) return;
  const stamp = new Date().toLocaleTimeString();
  host.textContent += "\n[" + stamp + "] " + message;
  host.scrollTop = host.scrollHeight;
}

function liveResultPanel(entry) {
  if (entry.error) {
    return '<div class="panel"><h2>' + esc(entry.label) + " "
      + chip("failed", "bad") + "</h2><div class=\"log\">" + esc(entry.error) + "</div></div>";
  }
  const metrics = entry.metrics;
  return '<div class="panel"><h2>' + esc(entry.label)
    + (entry.isStandard ? " " + chip("the standard", "accent") : "") + "</h2>"
    + '<div class="row" style="gap:16px;font-size:12px;color:var(--ink-dim)">'
    + "<span>" + num(entry.latency, 1) + "s</span>"
    + "<span>" + entry.inTokens + " in / " + entry.outTokens + " out</span>"
    + "<span>" + money(entry.cost) + "</span>"
    + "<span>json: " + esc(metrics.json_parse_mode) + "</span></div>"
    + metricStrip(metrics, null)
    + violationList(metrics)
    + renderSummaryBlock(metrics.summary_text, metrics, { violations: true })
    + "</div>";
}

function liveComparison() {
  const rows = LIVE_STATE.results.filter((r) => !r.error).map((entry) => {
    const m = entry.metrics;
    return {
      cells: [
        esc(entry.label) + (entry.isStandard ? " " + chip("standard", "accent") : ""),
        { html: m.production_validator_pass ? '<span class="chip good">pass</span>'
          : '<span class="chip bad">fail</span>', num: true },
        { html: (m.sections_present || 0) + "/11", num: true },
        { html: String(m.summary_length_words || 0), num: true },
        { html: bar(m.evidence_completeness), num: true },
        { html: bar(m.grounding_score), num: true },
        { html: (m.unsupported_inference_count || 0) === 0
          ? '<span class="chip good">0</span>'
          : '<span class="chip bad">' + m.unsupported_inference_count + "</span>", num: true },
        { html: bar(m.safety_score), num: true },
        { html: bar(m.uncertainty_score), num: true },
        { html: bar(m.simplicity_score), num: true },
        { html: entry.isStandard ? '<span class="muted">&ndash;</span>'
          : bar(m.gold_alignment_score), num: true },
        { html: num(entry.latency, 1), num: true },
        { html: money(entry.cost), num: true },
      ],
    };
  });
  if (!rows.length) return "";
  return panel("Side by side",
    table(["model", { label: "validator", num: true }, { label: "sections", num: true },
      { label: "words", num: true }, { label: "evidence", num: true },
      { label: "grounding", num: true }, { label: "unsupported", num: true },
      { label: "safety", num: true }, { label: "hedging", num: true },
      { label: "plain", num: true }, { label: "vs standard", num: true },
      { label: "s", num: true }, { label: "cost", num: true }], rows, { plain: true }),
    LIVE_STATE.standard
      ? "Scored against the standard written above, with the same rules as the committed "
        + "results."
      : "No standard generated yet, so the agreement column is empty. Everything else is "
        + "measured without one.");
}

function drawLiveResults() {
  const host = document.getElementById("live-results");
  if (!host) return;
  host.innerHTML = liveComparison()
    + LIVE_STATE.results.map(liveResultPanel).join("");
}

let aborting = false;

/** Accept `text` as the standard and bring every response on screen into line.
 *
 * Called from two places - the reference writer's reply, and the tester's
 * pasted text - and deliberately not duplicated between them. Storing the
 * standard without re-scoring would leave a "vs standard" column that is
 * filled in for responses run after it and blank for those run before, with
 * nothing on screen to explain the difference.
 */
function adoptStandard(text, label, testCase) {
  LIVE_STATE.standard = text || "";
  LIVE_STATE.standardModel = label;
  LIVE_STATE.results = LIVE_STATE.results.map((old) => {
    if (old.error || old.isStandard || !old.raw) return old;
    return Object.assign({}, old, {
      metrics: scoreResponse(old.raw, testCase, LIVE_STATE.standard),
    });
  });
  const rescored = LIVE_STATE.results.filter((r) => !r.error && !r.isStandard).length;
  if (rescored) {
    log("re-scored " + rescored + " earlier response(s) against the new standard.");
  }
}

async function runLive(specs, isStandard) {
  const keys = readKeyFields();
  // A model the tester added keeps its key on its own spec: readKeyFields()
  // only knows the fields of the registered providers.
  for (const spec of LIVE_STATE.custom) keys[spec.key_name] = spec.apiKey;
  const { form, imageContentAvailable } = readForm();
  if (!Object.keys(form).length) {
    log("the form is empty - load a case or answer something first.");
    return;
  }
  const testCase = liveCase(form, imageContentAvailable);
  const { prompt } = buildPrompt(activeTemplate(), form, imageContentAvailable);

  for (const spec of specs) {
    if (aborting) { log("stopped."); break; }
    const label = modelLabel(spec);
    const keyName = needsKey(spec);
    if (keyName && !keys[keyName]) {
      log(label + ": no " + keyName + " key entered - skipped.");
      continue;
    }
    log(label + ": calling " + spec.model_id + " ...");
    try {
      const completion = await complete(spec, prompt, keys);
      const gold = isStandard ? "" : LIVE_STATE.standard;
      const metrics = scoreResponse(completion.text, testCase, gold);
      const entry = {
        key: spec.key,
        label,
        isStandard: !!isStandard,
        raw: completion.text,
        latency: completion.latency_s,
        inTokens: completion.input_tokens,
        outTokens: completion.output_tokens,
        cost: completion.cost_usd,
        metrics,
      };
      if (isStandard) adoptStandard(metrics.summary_text || "", label, testCase);
      LIVE_STATE.results = LIVE_STATE.results.filter((r) => r.key !== spec.key);
      LIVE_STATE.results.unshift(entry);
      log(label + ": " + (metrics.production_validator_pass ? "valid" : "INVALID")
        + ", " + (metrics.summary_length_words || 0) + " words, "
        + (metrics.unsupported_inference_count || 0) + " unsupported, "
        + num(completion.latency_s, 1) + "s");
    } catch (err) {
      LIVE_STATE.results = LIVE_STATE.results.filter((r) => r.key !== spec.key);
      LIVE_STATE.results.push({ key: spec.key, label, error: String(err.message || err) });
      log(label + ": " + String(err.message || err));
    }
    drawLiveResults();
  }
}

export function wireLive() {
  document.getElementById("keys-save").addEventListener("click", () => {
    saveKeys(readKeyFields());
    document.getElementById("keys-status").textContent = "kept for this tab only";
  });

  document.getElementById("keys-clear").addEventListener("click", () => {
    clearKeys();
    for (const name of neededKeyNames()) {
      document.getElementById("key-" + name).value = "";
    }
    document.getElementById("keys-status").textContent = "forgotten";
  });

  document.getElementById("live-fill").addEventListener("click", () => {
    const caseId = document.getElementById("live-load").value;
    const testCase = CASES.find((c) => c.case_id === caseId);
    if (!testCase) return;
    writeForm(testCase.form_data || {});
    document.getElementById("live-images").value = testCase.image_content_available
      ? "available" : ((testCase.form_data || {}).images ? "consented" : "none");
    log("loaded " + caseId + " - " + (testCase.label || ""));
  });

  document.getElementById("live-clear").addEventListener("click", () => {
    writeForm({});
    log("form cleared.");
  });

  document.getElementById("live-prompt").addEventListener("click", () => {
    const { form, imageContentAvailable } = readForm();
    const built = buildPrompt(activeTemplate(), form, imageContentAvailable);
    const expected = deriveExpectations(form, imageContentAvailable);
    document.getElementById("live-prompt-stat").textContent =
      (LIVE_STATE.promptOverride == null ? "production prompt: " : "your prompt: ")
      + built.prompt.length + " prompt characters, " + built.userData.length
      + " of them the answers; scope: " + (expected.scope_status || "").replace(/_/g, " ");
    document.getElementById("live-prompt-out").innerHTML =
      details("user-data block", '<pre class="summary mono">' + esc(built.userData)
        + "</pre>", true)
      + details("full prompt", '<pre class="summary mono">' + esc(built.prompt) + "</pre>")
      + details("what this submission obliges a summary to say",
        expectationPanel(expected));
  });

  document.getElementById("live-run-ref").addEventListener("click", async (event) => {
    const key = document.getElementById("live-ref").value;
    const spec = MODELS.reference.find((s) => s.key === key);
    if (!spec) return;
    aborting = false;
    event.target.disabled = true;
    await runLive([spec], true);
    event.target.disabled = false;
    drawLiveResults();
  });

  document.getElementById("live-paste-use").addEventListener("click", () => {
    const box = document.getElementById("live-paste");
    const stat = document.getElementById("live-paste-stat");
    const raw = (box.value || "").trim();
    if (!raw) { stat.textContent = "nothing pasted."; return; }
    const { form, imageContentAvailable } = readForm();
    if (!Object.keys(form).length) {
      // Without the quiz answers there is nothing to check the standard
      // against: every grounding and evidence figure is derived from them.
      stat.textContent = "load or fill a case first - the scores are relative to the answers.";
      return;
    }
    const testCase = liveCase(form, imageContentAvailable);
    // Scored with no standard of its own: a standard is not compared to itself.
    let metrics = scoreResponse(raw, testCase, "");
    if (!(metrics.summary_text || "").trim()) {
      // The parser only treats bare prose as a summary when it carries at
      // least three of the required headings, which is right for a model's
      // reply - accepting shapeless prose there would hide a real failure.
      // Here the tester has said outright that this text IS the standard, so
      // take them at their word and let the scoring tell them what is wrong
      // with it. Refusing would leave them with a rejection and no reason.
      metrics = scoreResponse(JSON.stringify({ summary_text: raw }), testCase, "");
    }
    if (!(metrics.summary_text || "").trim()) {
      stat.textContent = "that paste is empty once whitespace is stripped.";
      return;
    }
    adoptStandard(metrics.summary_text, "pasted by the tester", testCase);
    LIVE_STATE.results = LIVE_STATE.results.filter((r) => r.key !== "pasted-standard");
    LIVE_STATE.results.unshift({
      key: "pasted-standard",
      label: "pasted standard",
      isStandard: true,
      raw,
      metrics,
    });
    const missing = metrics.sections_missing || [];
    // Counted from what is MISSING, because the scorer only reports the
    // present list on the failing path - reading it directly printed
    // "undefined of 11" on exactly the standards that were fine.
    const present = REQUIRED_SECTIONS.length - missing.length;
    stat.innerHTML = "accepted as the standard: <b>" + (metrics.summary_length_words || 0)
      + "</b> words, <b>" + present + " of "
      + REQUIRED_SECTIONS.length + "</b> required sections, "
      + (metrics.production_validator_pass
        ? "<b>passes</b> the production validator."
        : "<b>fails</b> the production validator"
          + (missing.length
            ? " - missing: " + esc(missing.slice(0, 4).join(", "))
              + (missing.length > 4 ? " and " + (missing.length - 4) + " more" : "")
            : "")
          + ". It is still in use as the standard; the gap is shown so you can judge "
          + "whether it matters.");
    log("standard taken from the paste box: " + (metrics.summary_length_words || 0) + " words.");
    drawLiveResults();
  });

  document.getElementById("live-paste-clear").addEventListener("click", () => {
    document.getElementById("live-paste").value = "";
    document.getElementById("live-paste-stat").textContent = "";
  });

  document.getElementById("live-run").addEventListener("click", async (event) => {
    const selected = Array.from(document.querySelectorAll(".live-model:checked"))
      .map((box) => box.value);
    const specs = liveSpecs().filter((s) => selected.includes(s.key));
    if (!specs.length) { log("no model selected."); return; }
    aborting = false;
    event.target.disabled = true;
    document.getElementById("live-run-stat").textContent = "running " + specs.length + " ...";
    await runLive(specs, false);
    event.target.disabled = false;
    document.getElementById("live-run-stat").textContent = "done";
    drawLiveResults();
  });


  document.getElementById("live-tpl-use").addEventListener("click", () => {
    const text = document.getElementById("live-tpl").value || "";
    const stat = document.getElementById("live-tpl-stat");
    if (!text.trim()) { stat.textContent = "nothing to use - the box is empty."; return; }
    LIVE_STATE.promptOverride = text;
    stat.innerHTML = "in use for live calls: <b>" + text.length + "</b> characters, "
      + (text.indexOf("{user_data}") === -1
        ? "and <b>no {user_data} placeholder</b>, so the quiz answers will not reach the model"
        : "answers substituted at {user_data}");
    log("live calls now use your prompt (" + text.length + " characters).");
  });

  document.getElementById("live-tpl-reset").addEventListener("click", () => {
    LIVE_STATE.promptOverride = null;
    document.getElementById("live-tpl").value = "";
    document.getElementById("live-tpl-stat").textContent = "back to the production prompt.";
    log("live calls use the production prompt again.");
  });

  document.getElementById("custom-add").addEventListener("click", () => {
    const stat = document.getElementById("custom-stat");
    const read = (id) => (document.getElementById(id).value || "").trim();
    const base = read("custom-base");
    const modelId = read("custom-model");
    if (!base || !modelId) {
      stat.textContent = "a base URL and a model id are both needed.";
      return;
    }
    if (!/^https?:\/\//i.test(base)) {
      stat.textContent = "the base URL has to start with http:// or https://";
      return;
    }
    const key = read("custom-key");
    if (!key) {
      stat.textContent = "no key typed - the call would come back 401.";
      return;
    }
    const price = read("custom-price").split(/[^0-9.]+/).filter(Boolean).map(Number);
    const spec = makeCustomSpec({
      name: read("custom-name"),
      base: base,
      modelId: modelId,
      key: key,
      maxTokens: Number(read("custom-max")) || 4096,
      priceIn: price.length > 0 && isFinite(price[0]) ? price[0] : 0,
      priceOut: price.length > 1 && isFinite(price[1]) ? price[1] : 0,
    });
    LIVE_STATE.custom.push(spec);
    LIVE_STATE.lastAdded = spec.key;
    document.getElementById("custom-list").innerHTML = customListHtml();
    redrawModelChecks();
    // Cleared so the key is not left sitting in a field that survives a
    // re-render; it is on the entry now, which is what the call reads.
    document.getElementById("custom-key").value = "";
    stat.textContent = modelLabel(spec) + " added and ticked.";
    log("added " + modelLabel(spec) + " at " + spec.provider + " - ticked for the next run.");
  });

  document.getElementById("custom-list").addEventListener("click", (event) => {
    const drop = event.target && event.target.getAttribute
      ? event.target.getAttribute("data-drop") : null;
    if (!drop) return;
    const spec = LIVE_STATE.custom.find((s) => s.key === drop);
    LIVE_STATE.custom = LIVE_STATE.custom.filter((s) => s.key !== drop);
    LIVE_STATE.results = LIVE_STATE.results.filter((r) => r.key !== drop);
    document.getElementById("custom-list").innerHTML = customListHtml();
    redrawModelChecks();
    drawLiveResults();
    if (spec) log("removed " + modelLabel(spec) + ", and its key with it.");
  });

  document.getElementById("live-abort").addEventListener("click", () => {
    aborting = true;
    log("stopping after the call in flight.");
  });
}
