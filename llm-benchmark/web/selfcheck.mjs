/* Render every view of the page under node, against a stub DOM.
 *
 * The page has no test suite and no build step that would catch a typo, and
 * the only other way to find out whether a view throws on the real data is to
 * open it in a browser and look. This loads the actual modules with the actual
 * generated data, runs each view's renderer and each view's wiring, and fails
 * loudly on an exception, an empty render, or markup that still contains an
 * "undefined" or "NaN" where a number belongs.
 *
 * It is not a browser: layout, CSS and event behaviour are out of scope. What
 * it proves is that every view builds its HTML from this dataset without
 * throwing, which is the failure that actually happens.
 *
 *     node web/selfcheck.mjs
 */

/* ------------------------------------------------------------ stub DOM */
const DEFAULT_VALUES = {
  "matrix-metric": "schema_score",
  "case-select": "R01",
  "live-load": "R01",
  "live-images": "none",
  "live-ref": "ref-anthropic",
  "key-gemini": "",
  "key-anthropic": "",
  "key-openai": "",
};

const CHECKED_IDS = new Set(["hl-violations"]);

function makeElement(id) {
  const element = {
    id,
    innerHTML: "",
    textContent: "",
    value: DEFAULT_VALUES[id] !== undefined ? DEFAULT_VALUES[id] : "",
    checked: CHECKED_IDS.has(id),
    disabled: false,
    style: {},
    dataset: {},
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
    addEventListener() {},
    removeEventListener() {},
    dispatchEvent() {},
    scrollIntoView() {},
    querySelectorAll: () => [],
    querySelector: () => null,
    appendChild() {},
    get scrollTop() { return 0; },
    set scrollTop(_) { /* ignored */ },
    get scrollHeight() { return 0; },
  };
  return element;
}

const elements = new Map();

globalThis.document = {
  readyState: "complete",
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, makeElement(id));
    return elements.get(id);
  },
  querySelectorAll: () => [],
  querySelector: () => null,
  addEventListener() {},
  createElement: (tag) => makeElement("created-" + tag),
};

globalThis.window = globalThis;
globalThis.location = { hash: "" };
globalThis.history = { replaceState() {} };
// node defines navigator as a getter-only property, so it is patched rather
// than replaced.
Object.defineProperty(globalThis, "navigator", {
  value: { clipboard: { writeText: async () => {} } },
  configurable: true,
  writable: true,
});
globalThis.performance = globalThis.performance || { now: () => 0 };
globalThis.sessionStorage = {
  store: {},
  getItem(key) { return this.store[key] === undefined ? null : this.store[key]; },
  setItem(key, value) { this.store[key] = String(value); },
  removeItem(key) { delete this.store[key]; },
};
globalThis.Event = class StubEvent { constructor(type) { this.type = type; } };

/* ------------------------------------------------------------- the run */
const problems = [];
const report = [];

function check(name, html) {
  if (typeof html !== "string") {
    problems.push(name + ": renderer returned " + typeof html + ", not a string");
    return;
  }
  if (html.trim().length < 200) {
    problems.push(name + ": rendered only " + html.trim().length + " characters");
  }
  for (const token of ["undefined", "NaN", "[object Object]"]) {
    // "undefined" can legitimately appear inside a summary a model wrote, so
    // only flag it where the page is building its own markup. The token is
    // escaped because "[object Object]" is a character class otherwise, which
    // matched a single letter and reported 89 non-existent problems.
    const escaped = token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const pattern = new RegExp(">\\s*" + escaped + "\\s*<", "g");
    const hits = (html.match(pattern) || []).length;
    if (hits) problems.push(name + ": " + hits + " cell(s) rendered as " + token);
  }
  report.push([name, html.length]);
}

const { RENDERERS, WIRERS } = await import("./app.js");
const { wireCases, wireLive } = await import("./explorer.js");
const { CASES, GOLD, META, MODELS, RUNS } = await import("./data.js");

for (const [name, render] of Object.entries(RENDERERS)) {
  try {
    check(name, render());
  } catch (error) {
    problems.push(name + ": threw " + (error && error.stack ? error.stack.split("\n")[0] : error));
  }
}

/* The wiring functions are what actually populate the matrix and the case
 * explorer, so they are exercised too, and their output inspected. */
try {
  wireCases();
  check("cases (drawn)", document.getElementById("case-body").innerHTML);
} catch (error) {
  problems.push("wireCases: threw " + (error && error.stack ? error.stack.split("\n")[0] : error));
}

try {
  wireLive();
} catch (error) {
  problems.push("wireLive: threw " + (error && error.stack ? error.stack.split("\n")[0] : error));
}

/* Every view that has wiring. The matrix grid is drawn by its wiring rather
 * than by its renderer, so skipping this left the grid untested. */
for (const [name, wire] of Object.entries(WIRERS)) {
  try {
    wire();
  } catch (error) {
    problems.push("wiring " + name + ": threw "
      + (error && error.stack ? error.stack.split("\n")[0] : error));
  }
}

/* Every case the explorer can be pointed at, not just the first. */
let casesDrawn = 0;
for (const testCase of CASES) {
  document.getElementById("case-select").value = testCase.case_id;
  try {
    wireCases();
    const html = document.getElementById("case-body").innerHTML;
    if (html.length < 500) {
      problems.push("case " + testCase.case_id + ": rendered only " + html.length + " characters");
    }
    casesDrawn += 1;
  } catch (error) {
    problems.push("case " + testCase.case_id + ": threw "
      + (error && error.stack ? error.stack.split("\n")[0] : error));
  }
}

const matrixHost = document.getElementById("matrix-host").innerHTML;
if (RUNS.length && matrixHost.length < 500) {
  problems.push("matrix: the grid did not draw (" + matrixHost.length + " characters)");
}

/* Count the views, not the checks. report[] also holds entries for content
 * that is not a view - "cases (drawn)" is the wired case table - so
 * report.length said "5 views rendered" for a page with four tabs. A
 * self-check that miscounts what it checked is the exact failure it exists
 * to catch. */
const viewCount = Object.keys(RENDERERS).length;
process.stdout.write("selfcheck: " + viewCount + " views + "
  + (report.length - viewCount) + " wired region(s) rendered, "
  + casesDrawn + "/" + CASES.length + " cases drawn, "
  + RUNS.length + " runs, " + Object.keys(GOLD).length + " standards, "
  + MODELS.benchmarked.length + " models\n");
for (const [name, size] of report) {
  process.stdout.write("  " + name.padEnd(18) + String(size).padStart(8) + " characters\n");
}
if (problems.length) {
  process.stdout.write("\n" + problems.length + " PROBLEM(S):\n");
  for (const problem of problems) process.stdout.write("  - " + problem + "\n");
  process.exit(1);
}
process.stdout.write("no problems.\n");
