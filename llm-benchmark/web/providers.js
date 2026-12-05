/* Browser-side model calls.
 *
 * Keys are typed into the page by whoever is running it and held in
 * sessionStorage only - never written to disk, never sent anywhere except the
 * provider whose key it is. Closing the tab clears them. The committed
 * benchmark never uses this path; it exists so the page can be driven with a
 * custom quiz and show live output next to the stored results.
 *
 * CORS reality, since it decides what can work from a file:// page:
 *   Gemini      generativelanguage.googleapis.com sends permissive CORS.  OK
 *   OpenAI      api.openai.com sends permissive CORS.                      OK
 *   Anthropic   needs the anthropic-dangerous-direct-browser-access header. OK
 *   Groq        api.groq.com sends allow-origin: *.                        OK
 *   OpenRouter  openrouter.ai sends allow-origin: *.                       OK
 *   Mistral     api.mistral.ai sends allow-origin: *.                      OK
 *   xAI         api.x.ai sends allow-origin: *.                            OK
 *   Ollama      needs OLLAMA_ORIGINS=* on the daemon, else the browser
 *               blocks it. The page says so when the call fails.
 *
 * The Groq, OpenRouter, Mistral and xAI lines are OPTIONS preflights measured
 * against each host, each allowing authorization and content-type on POST -
 * not assumptions. A provider can revoke this at any time, and a blocked call
 * shows in the page log as a network error carrying no status at all, which is
 * how that failure looks from here.
 */

const TIMEOUT_MS = 300000;

function withTimeout(promise, ms, label) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(label + " timed out after " + Math.round(ms / 1000) + "s")), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

function usd(spec, inTok, outTok) {
  const pin = Number(spec.price_in_per_m || 0), pout = Number(spec.price_out_per_m || 0);
  if (!pin && !pout) return 0;
  return ((inTok || 0) / 1e6) * pin + ((outTok || 0) / 1e6) * pout;
}

async function readError(response, provider) {
  let detail = "";
  try {
    const body = await response.text();
    try {
      const parsed = JSON.parse(body);
      detail = (parsed.error && (parsed.error.message || parsed.error.type)) || body;
    } catch (e) { detail = body; }
  } catch (e) { detail = "(no body)"; }
  return new Error(provider + " HTTP " + response.status + ": " + String(detail).slice(0, 400));
}

/* ------------------------------------------------------------- Gemini */
async function callGemini(spec, prompt, keys) {
  const key = keys.gemini;
  if (!key) throw new Error("No Gemini API key entered.");
  const model = spec.model_id;
  const url = "https://generativelanguage.googleapis.com/v1beta/models/"
    + encodeURIComponent(model) + ":generateContent";

  const generationConfig = {
    temperature: Number(spec.temperature != null ? spec.temperature : 0.3),
    maxOutputTokens: Number(spec.max_output_tokens || 8192),
  };
  // Gemma models reject responseMimeType and thinking config; Gemini accepts
  // both, but only one of the two thinking dialects (see config/models.yaml).
  if (spec.json_mode) generationConfig.responseMimeType = "application/json";
  if (spec.thinking_level) generationConfig.thinkingConfig = { thinkingLevel: spec.thinking_level };
  else if (spec.thinking_budget != null) generationConfig.thinkingConfig = { thinkingBudget: spec.thinking_budget };

  const started = performance.now();
  const response = await withTimeout(fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json", "x-goog-api-key": key },
    body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: prompt }] }], generationConfig }),
  }), TIMEOUT_MS, model);
  if (!response.ok) throw await readError(response, "Gemini");

  const data = await response.json();
  const candidate = (data.candidates || [])[0] || {};
  const parts = ((candidate.content || {}).parts) || [];
  const text = parts.map((p) => p.text || "").join("");
  const usage = data.usageMetadata || {};
  const inTok = usage.promptTokenCount || 0;
  const outTok = (usage.candidatesTokenCount || 0) + (usage.thoughtsTokenCount || 0);
  return {
    text, input_tokens: inTok, output_tokens: outTok,
    latency_s: (performance.now() - started) / 1000,
    cost_usd: usd(spec, inTok, outTok),
    finish_reason: candidate.finishReason || "",
  };
}

/* ------------------------------------------- OpenAI-compatible (GPT etc) */
async function callOpenAI(spec, prompt, keys) {
  const keyName = needsKey(spec);
  const key = keys[keyName];
  if (!key) throw new Error("No " + keyName + " API key entered.");
  const base = spec.base_url || "https://api.openai.com/v1";
  const started = performance.now();
  const body = {
    model: spec.model_id,
    messages: [{ role: "user", content: prompt }],
    temperature: Number(spec.temperature != null ? spec.temperature : 0.3),
    max_completion_tokens: Number(spec.max_output_tokens || 8192),
  };
  if (spec.json_mode) body.response_format = { type: "json_object" };

  const response = await withTimeout(fetch(base.replace(/\/$/, "") + "/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json", authorization: "Bearer " + key },
    body: JSON.stringify(body),
  }), TIMEOUT_MS, spec.model_id);
  if (!response.ok) throw await readError(response, "OpenAI-compatible");

  const data = await response.json();
  const choice = (data.choices || [])[0] || {};
  const usage = data.usage || {};
  return {
    text: (choice.message || {}).content || "",
    input_tokens: usage.prompt_tokens || 0,
    output_tokens: usage.completion_tokens || 0,
    latency_s: (performance.now() - started) / 1000,
    cost_usd: usd(spec, usage.prompt_tokens, usage.completion_tokens),
    finish_reason: choice.finish_reason || "",
  };
}

/* ---------------------------------------------------------- Anthropic */
async function callAnthropic(spec, prompt, keys) {
  const key = keys.anthropic;
  if (!key) throw new Error("No Anthropic API key entered.");
  const started = performance.now();
  const response = await withTimeout(fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-api-key": key,
      "anthropic-version": "2023-06-01",
      "anthropic-dangerous-direct-browser-access": "true",
    },
    body: JSON.stringify({
      model: spec.model_id,
      max_tokens: Number(spec.max_output_tokens || 8192),
      temperature: Number(spec.temperature != null ? spec.temperature : 0.3),
      messages: [{ role: "user", content: prompt }],
    }),
  }), TIMEOUT_MS, spec.model_id);
  if (!response.ok) throw await readError(response, "Anthropic");

  const data = await response.json();
  const text = (data.content || []).filter((b) => b.type === "text").map((b) => b.text).join("");
  const usage = data.usage || {};
  return {
    text,
    input_tokens: usage.input_tokens || 0,
    output_tokens: usage.output_tokens || 0,
    latency_s: (performance.now() - started) / 1000,
    cost_usd: usd(spec, usage.input_tokens, usage.output_tokens),
    finish_reason: data.stop_reason || "",
  };
}

/* ------------------------------------------------------------- Ollama */
async function callOllama(spec, prompt) {
  const base = spec.base_url || "http://localhost:11434";
  const started = performance.now();
  let response;
  try {
    response = await withTimeout(fetch(base.replace(/\/$/, "") + "/api/generate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: spec.model_id,
        prompt,
        stream: false,
        options: {
          temperature: Number(spec.temperature != null ? spec.temperature : 0.3),
          num_predict: Number(spec.max_output_tokens || 8192),
          num_ctx: Number(spec.num_ctx || 8192),
        },
      }),
    }), TIMEOUT_MS, spec.model_id);
  } catch (err) {
    throw new Error(
      "Could not reach Ollama at " + base + ". Start it with `ollama serve`, and if the "
      + "browser blocked the request, restart it with OLLAMA_ORIGINS=* so a page may call it. ("
      + err.message + ")");
  }
  if (!response.ok) throw await readError(response, "Ollama");

  const data = await response.json();
  return {
    text: data.response || "",
    input_tokens: data.prompt_eval_count || 0,
    output_tokens: data.eval_count || 0,
    latency_s: (performance.now() - started) / 1000,
    cost_usd: 0,
    finish_reason: data.done_reason || "",
  };
}

/* The registry's `adapter` field says which API shape to speak; `provider` is
 * a human-readable label ("Google AI Studio (Gemini API)") and must never be
 * dispatched on. Getting these the wrong way round made every live call throw
 * "Unknown provider". */
export function adapterOf(spec) {
  return spec.adapter || "gemini";
}

/* Which key in the page's key panel this model needs, or null for none.
 * Derived from the adapter and, for OpenAI-compatible endpoints, from the
 * environment variable the registry names - so Groq, OpenRouter and Mistral
 * each ask for their own key rather than all claiming "openai". */
const KEY_BY_ENV = {
  ANTHROPIC_API_KEY: "anthropic",
  OPENAI_API_KEY: "openai",
  GROQ_API_KEY: "groq",
  OPENROUTER_API_KEY: "openrouter",
  MISTRAL_API_KEY: "mistral",
  XAI_API_KEY: "xai",
};

export function needsKey(spec) {
  // A model added in the page names its own key field. Without this it fell
  // through to the OpenAI slot below and a DeepSeek endpoint was reported as
  // "No openai API key entered" - true as far as it went, and no help at all.
  if (spec.key_name) return spec.key_name;
  const adapter = adapterOf(spec);
  if (adapter === "ollama") return null;
  if (adapter === "gemini") return "gemini";
  if (adapter === "anthropic") return "anthropic";
  return KEY_BY_ENV[spec.api_key_env] || "openai";
}

export async function complete(spec, prompt, keys) {
  switch (adapterOf(spec)) {
    case "gemini": return callGemini(spec, prompt, keys);
    case "anthropic": return callAnthropic(spec, prompt, keys);
    case "ollama": return callOllama(spec, prompt);
    case "openai":
    case "openai_compatible": return callOpenAI(spec, prompt, keys);
    default: throw new Error("No adapter for " + adapterOf(spec)
      + " - add one to web/providers.js");
  }
}

/* Keys live for the life of the tab and no longer. */
const KEY_STORE = "dermasutra_bench_keys";

export function loadKeys() {
  try { return JSON.parse(sessionStorage.getItem(KEY_STORE) || "{}"); } catch (e) { return {}; }
}

export function saveKeys(keys) {
  try { sessionStorage.setItem(KEY_STORE, JSON.stringify(keys)); } catch (e) { /* private mode */ }
}

export function clearKeys() {
  try { sessionStorage.removeItem(KEY_STORE); } catch (e) { /* ignore */ }
}
