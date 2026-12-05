/* Small shared helpers. No framework: the page is read, not interacted with,
 * except on the live-test tab, and hand-written DOM is less code here than a
 * bundled library would be. */

export function esc(value) {
  return String(value === null || value === undefined ? "" : value)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function num(value, places) {
  if (value === null || value === undefined || value === "" || Number.isNaN(value)) return "&ndash;";
  const n = Number(value);
  if (Number.isNaN(n)) return esc(value);
  return n.toFixed(places === undefined ? 2 : places);
}

export function pct(value, places) {
  if (value === null || value === undefined || Number.isNaN(value)) return "&ndash;";
  return (Number(value) * 100).toFixed(places === undefined ? 0 : places) + "%";
}

export function money(value) {
  if (value === null || value === undefined) return "&ndash;";
  const n = Number(value);
  if (!n) return "0";
  if (n < 0.0001) return n.toExponential(2);
  return "$" + n.toFixed(n < 0.01 ? 5 : 4);
}

export function chip(text, kind) {
  return '<span class="chip' + (kind ? " " + kind : "") + '">' + esc(text) + "</span>";
}

/* Heat colour for a 0..1 score. Deliberately three bands rather than a
 * gradient: a gradient invites reading precision into a number that does not
 * have it. */
export function band(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "";
  const n = Number(value);
  if (n >= 0.85) return "good";
  if (n >= 0.6) return "warn";
  return "bad";
}

export function bar(value, places) {
  const b = band(value);
  const width = Math.max(0, Math.min(100, (Number(value) || 0) * 100));
  return '<div class="row" style="gap:7px"><div class="bar" style="flex:1">'
    + '<i class="' + b + '" style="width:' + width.toFixed(1) + '%"></i></div>'
    + '<span class="mono" style="min-width:34px;text-align:right">'
    + num(value, places === undefined ? 2 : places) + "</span></div>";
}

export function yesno(value, invert) {
  if (value === null || value === undefined) return '<span class="muted">&ndash;</span>';
  const good = invert ? !value : !!value;
  return chip(value ? "yes" : "no", good ? "good" : "bad");
}

export function table(headers, rows, options) {
  const opts = options || {};
  const head = headers.map((h) => {
    const label = typeof h === "string" ? h : h.label;
    const cls = typeof h === "string" ? "" : (h.num ? " class=\"num\"" : "");
    const title = typeof h === "string" ? "" : (h.title ? ' title="' + esc(h.title) + '"' : "");
    return "<th" + cls + title + ">" + label + "</th>";
  }).join("");
  const body = rows.map((row) => {
    const cells = row.cells.map((cell) => {
      const value = typeof cell === "object" && cell !== null ? cell.html : cell;
      const cls = typeof cell === "object" && cell !== null && cell.num ? ' class="num"' : "";
      const title = typeof cell === "object" && cell !== null && cell.title
        ? ' title="' + esc(cell.title) + '"' : "";
      return "<td" + cls + title + ">" + (value === undefined ? "" : value) + "</td>";
    }).join("");
    return "<tr" + (row.cls ? ' class="' + row.cls + '"' : "") + ">" + cells + "</tr>";
  }).join("");
  const inner = "<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>";
  if (opts.plain) return inner;
  return '<div class="scroll' + (opts.short ? " short" : "") + '">' + inner + "</div>";
}

export function kv(pairs) {
  return '<dl class="kv">' + pairs.map(
    ([key, value]) => "<dt>" + esc(key) + "</dt><dd>" + value + "</dd>").join("") + "</dl>";
}

export function panel(title, bodyHtml, noteHtml) {
  return '<div class="panel">'
    + (title ? "<h2>" + esc(title) + "</h2>" : "")
    + (noteHtml ? '<p class="note">' + noteHtml + "</p>" : "")
    + bodyHtml + "</div>";
}

export function details(label, bodyHtml, open) {
  return "<details" + (open ? " open" : "") + "><summary>" + esc(label)
    + "</summary>" + bodyHtml + "</details>";
}

export function tierChip(tier) {
  const labels = {
    free_local: "free - local",
    free_api: "free - hosted",
    limited_free: "free tier + paid",
    paid: "paid",
  };
  const kinds = { free_local: "good", free_api: "free", limited_free: "accent", paid: "warn" };
  return chip(labels[tier] || tier || "?", kinds[tier] || "");
}

export function mean(values) {
  const data = (values || []).filter((v) => v !== null && v !== undefined && !Number.isNaN(v));
  if (!data.length) return null;
  return data.reduce((a, b) => a + Number(b), 0) / data.length;
}

export function quantile(values, q) {
  const data = (values || []).filter((v) => v !== null && v !== undefined && !Number.isNaN(v))
    .map(Number).sort((a, b) => a - b);
  if (!data.length) return null;
  const pos = (data.length - 1) * q;
  const low = Math.floor(pos), high = Math.ceil(pos);
  if (low === high) return data[low];
  return data[low] + (data[high] - data[low]) * (pos - low);
}

/* The one place that decides what a model is called in a heading, so a model
 * key never leaks into prose as if it were a product name. */
export function modelLabel(spec) {
  if (!spec) return "unknown model";
  return spec.display_name || spec.model_id || spec.key;
}

export function nl2br(text) {
  return esc(text).split("\n").join("<br>");
}

// Spelled-out counts for prose. Lives here because app.js and explorer.js both
// write sentences with a count in them, and a per-module copy is precisely how
// "the five models" survived the slate growing to eight.
export function numberWord(n) {
  return ["zero", "one", "two", "three", "four", "five", "six", "seven",
          "eight", "nine", "ten", "eleven", "twelve"][n] || String(n);
}

/** A row of big numbers. Each entry: {big, lbl, sub, tone}.
 *
 * Exists because the headline figures were previously only reachable by
 * reading a 13-column table, which is the correct place for them and the
 * wrong place to START. The tiles do not hold any number the tables do not;
 * they are a way in, not a second source.
 */
export function tiles(items) {
  return '<div class="tiles">' + items.filter(Boolean).map((t) =>
    '<div class="tile"><div class="big' + (t.tone ? " " + t.tone : "")
    + '">' + t.big + "</div>"
    + '<div class="lbl">' + t.lbl + "</div>"
    + (t.sub ? '<div class="sub">' + t.sub + "</div>" : "")
    + "</div>").join("") + "</div>";
}

/** The conclusion, stated before the method. */
export function verdict(lede, pick, qualifier, because) {
  return '<div class="verdict"><div class="lede">' + lede + "</div>"
    + '<p class="pick">' + pick
    + (qualifier ? ' <span class="mono">' + qualifier + "</span>" : "") + "</p>"
    + (because ? '<p class="because">' + because + "</p>" : "")
    + "</div>";
}

