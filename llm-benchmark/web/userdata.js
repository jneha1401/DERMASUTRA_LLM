/* Port of utils/skin_summary_input.build_user_context from the Dermasutra
 * backend, plus the form layout from utils/skin_summary_form.
 *
 * It exists so the page's live test sends byte-for-byte the same prompt the
 * Python benchmark sends. A page that assembled the input its own way would
 * produce numbers that cannot be compared with the committed results, which
 * would make the whole live panel decorative.
 *
 * Kept in step by web/build.py, which fails the build when the Python builder
 * and this one disagree on any committed case. Edit both or neither.
 */

const MISSING = "Not provided";

const PII_FIELDS = [
  "clinicalPreviewConsent", "created_at", "email", "form_id", "phoneNumber",
  "phone_number", "updated_at", "user_id",
];

const EXTRA_KNOWN_FIELDS = ["photoConsent", "images"];

const EXPLICIT_ANSWERS = {
  none: "none (explicitly reported by the user)",
  no: "no (explicitly answered)",
  yes: "yes (explicitly answered)",
  unsure: "unsure (the user is uncertain - this must stay uncertain in the summary)",
  not_sure: "unsure (the user is uncertain - this must stay uncertain in the summary)",
  dont_know: "unsure (the user is uncertain - this must stay uncertain in the summary)",
  prefer_not_to_say: "the user preferred not to answer",
};

const LABEL_OVERRIDES = {
  hot_humid: "hot and humid",
  hot_dry: "hot and dry",
  cold_dry: "cold and dry",
  cold_humid: "cold and humid",
  acne_breakouts: "acne / breakouts",
  post_acne_marks: "post-acne marks",
  pigmentation_dark_spots: "pigmentation / dark spots",
  air_conditioned: "air-conditioned indoor environments",
  jawline_chin: "jawline and chin",
  t_zone: "T-zone",
  oily_t_zone: "oily in the T-zone",
  oily_and_dry: "oily in some areas and dry in others",
  several_frequent: "several pimples, occurring frequently",
  yes_often: "yes, often",
  yes_sometimes: "yes, sometimes",
  daily_once: "daily, once a day",
  daily_twice: "daily, twice a day",
  serum_treatment: "serum / treatment",
  not_sure_what_skin_needs: "not sure what their skin needs",
  unsure_current_routine_suits_skin: "unsure whether their current routine suits their skin",
  more_dry: "skin becomes more dry",
  more_oily: "skin becomes more oily",
  spf: "SPF",
  pcos: "PCOS",
  pih: "PIH",
};

const SECTION_NOTES = {
  products_no_ingredients:
    "- Ingredient information: NONE was supplied. No product above has been identified " +
    "or verified, so its formulation is unknown.",
};

const SECTIONS = [
  { title: "=== USER PROFILE ===", rows: [
    { kind: "user_name", caption: "Name", field: "name" },
    { kind: "scalar", caption: "Age group", field: "ageGroup" },
    { kind: "scalar", caption: "Gender", field: "gender" },
    { kind: "scalar", caption: "Market", field: "market" },
    { kind: "scalar", caption: "Location", field: "location" },
    { kind: "scalar", caption: "Custom location", field: "customLocation" },
    { kind: "scalar", caption: "Climate", field: "climate" },
    { kind: "list", caption: "Environmental factors", field: "environment" },
  ]},
  { title: "=== SKIN CONCERNS (as reported by the user) ===", rows: [
    { kind: "list", caption: "All reported concerns", field: "currentConcerns" },
    { kind: "scalar", caption: "Custom concern", field: "customConcern" },
    { kind: "scalar", caption: "PRIMARY CONCERN", field: "primaryConcern" },
  ]},
  { title: "=== ACNE DETAILS (user-reported) ===", rows: [
    { kind: "list", caption: "Acne types", field: "acneTypes" },
    { kind: "list", caption: "Acne locations", field: "acneLocation" },
    { kind: "scalar", caption: "Acne severity as reported", field: "acneSeverity" },
  ]},
  { title: "=== PIGMENTATION DETAILS (user-reported) ===", rows: [
    { kind: "list", caption: "Pigmentation types", field: "pigmentationTypes" },
    { kind: "list", caption: "Pigmentation locations", field: "pigmentationLocation" },
    { kind: "scalar", caption: "How long present", field: "pigmentationDuration" },
    { kind: "scalar", caption: "Marks persist", field: "pigmentationPersistence" },
  ]},
  { title: "=== SKIN BEHAVIOUR (the only basis for discussing skin type) ===", rows: [
    { kind: "scalar", caption: "How skin feels after cleansing", field: "feelAfterCleansing" },
    { kind: "scalar", caption: "How skin feels as the day progresses", field: "skinFeelAsDayProgresses" },
  ]},
  { title: "=== CURRENT SYMPTOMS (reported, not diagnosed) ===", rows: [
    { kind: "list", caption: "Current symptoms", field: "currentSymptoms" },
    { kind: "scalar", caption: "Other symptoms described", field: "customCurrentSymptoms" },
  ]},
  { title: "=== REACTIVITY ===", rows: [
    { kind: "scalar", caption: "How often skin reacts", field: "skinReactivity" },
    { kind: "list", caption: "Known triggers", field: "skincareTriggers" },
    { kind: "scalar", caption: "Products reacted to (user's own words)", field: "productsReactedTo" },
  ]},
  { title: "=== ENVIRONMENT AND LIFESTYLE ===", rows: [
    { kind: "scalar", caption: "Outdoor exposure", field: "outdoorExposure" },
    { kind: "scalar", caption: "Sunscreen usage", field: "sunscreenUsage" },
    { kind: "scalar_unit", caption: "Sleep", field: "sleepHours", unit: "hours per night" },
    { kind: "scalar", caption: "Stress level", field: "stressLevel" },
    { kind: "scalar", caption: "Skin changes when travelling", field: "travelSkinChanges" },
  ]},
  { title: "=== PRODUCTS (formulations are UNKNOWN) ===", rows: [
    { kind: "list", caption: "Product categories in use", field: "productCategories" },
    { kind: "scalar", caption: "Other product category", field: "customProductCategory" },
    { kind: "scalar", caption: "Products named by the user", field: "currentProductNames" },
    { kind: "scalar", caption: "Budget range", field: "productBudgetRange" },
    { kind: "note", id: "products_no_ingredients" },
  ]},
  { title: "=== SKINCARE BARRIERS ===", rows: [
    { kind: "list", caption: "Barriers the user reported", field: "skincareBarriers" },
  ]},
  { title: "=== MEDICAL AND SAFETY ===", rows: [
    { kind: "scalar", caption: "Pregnancy status", field: "pregnancyStatus" },
    { kind: "list", caption: "Existing skin conditions", field: "existingSkinConditions" },
    { kind: "scalar", caption: "Other skin conditions", field: "customSkinConditions" },
    { kind: "list", caption: "Health conditions", field: "healthConditions" },
    { kind: "scalar", caption: "Other health conditions", field: "customHealthConditions" },
    { kind: "list", caption: "Medications", field: "medications" },
    { kind: "scalar", caption: "Other medications", field: "customMedications" },
  ]},
];

const KNOWN_FIELDS = new Set(
  SECTIONS.flatMap((s) => s.rows.filter((r) => r.field).map((r) => r.field))
    .concat(EXTRA_KNOWN_FIELDS)
);

function detokenize(token) {
  let text = String(token == null ? "" : token).trim();
  if (!text) return "";
  const lowered = text.toLowerCase();
  if (Object.prototype.hasOwnProperty.call(LABEL_OVERRIDES, lowered)) {
    return LABEL_OVERRIDES[lowered];
  }
  text = text.replace(/(?<=\d)_to_(?=\d)/g, "-");
  text = text.replace(/(?<=\d)_(?=\d)/g, "-");
  text = text.replace(/_plus/g, "+");
  if (!text.includes("_")) return text;
  return text.replace(/_/g, " ");
}

function label(value) {
  if (value === null || value === undefined) return MISSING;
  if (typeof value === "boolean") return value ? "yes" : "no";
  const text = String(value).trim();
  if (!text) return MISSING;
  const lowered = text.toLowerCase();
  if (Object.prototype.hasOwnProperty.call(EXPLICIT_ANSWERS, lowered)) {
    return EXPLICIT_ANSWERS[lowered];
  }
  return detokenize(text);
}

function labelList(values) {
  if (values === null || values === undefined) return MISSING;
  if (!Array.isArray(values)) return label(values);
  const items = values.filter((v) => v !== null && v !== undefined && String(v).trim() !== "");
  if (!items.length) return MISSING;
  const lowered = items.map((v) => String(v).trim().toLowerCase());
  if (lowered.length === 1 && lowered[0] === "none") return EXPLICIT_ANSWERS.none;
  return items.map((v) => detokenize(v)).join("; ");
}

function get(form, key) {
  return form && typeof form === "object" ? form[key] : undefined;
}

function isSupplied(form, key) {
  const value = get(form, key);
  if (value === null || value === undefined) return false;
  if (typeof value === "string") return value.trim() !== "";
  if (Array.isArray(value)) return value.length > 0;
  if (typeof value === "object") return Object.keys(value).length > 0;
  return true;
}

function line(caption, value) {
  return "- " + caption + ": " + value;
}

export function getUserName(form) {
  const name = get(form, "name");
  if (typeof name === "string" && name.trim()) return name.trim();
  return "there";
}

function renderRow(form, row) {
  if (row.kind === "scalar") return line(row.caption, label(get(form, row.field)));
  if (row.kind === "list") return line(row.caption, labelList(get(form, row.field)));
  if (row.kind === "scalar_unit") {
    const rendered = label(get(form, row.field));
    const explicit = Object.values(EXPLICIT_ANSWERS);
    if (rendered === MISSING || explicit.includes(rendered)) {
      return line(row.caption, rendered);
    }
    return line(row.caption, rendered + " " + row.unit);
  }
  if (row.kind === "user_name") return line(row.caption, getUserName(form));
  if (row.kind === "note") return SECTION_NOTES[row.id];
  throw new Error("unknown row kind: " + row.kind);
}

function imageBlock(form, imageContentAvailable) {
  const images = get(form, "images");
  const consent = get(form, "photoConsent");
  const lines = ["=== PHOTOS ==="];
  lines.push(line("Photo consent given", label(consent)));

  if (!Array.isArray(images) || images.length === 0) {
    lines.push("- Photos uploaded: none");
    lines.push(
      "- IMAGE CONTENT AVAILABLE TO YOU: NO. The user uploaded no photos. " +
      "Do not refer to photos, and do not describe anything visual."
    );
    return lines;
  }

  lines.push(line("Photos uploaded", images.length + " file(s)"));
  for (const image of images) {
    if (!image || typeof image !== "object" || Array.isArray(image)) continue;
    lines.push("  - category: " + label(image.category) + " (file metadata only)");
  }

  if (imageContentAvailable) {
    lines.push(
      "- IMAGE CONTENT AVAILABLE TO YOU: YES. Visual observations are permitted, " +
      "but they must stay conservative. Do not state lesion counts, an acne grade, " +
      "pigmentation intensity, pore size, scarring, texture or wrinkle findings."
    );
  } else {
    lines.push(
      "- IMAGE CONTENT AVAILABLE TO YOU: NO. Only file names and metadata were passed " +
      "to you - the actual photo content was NOT provided. You have not seen these " +
      "photos. Never write that anything is visible in them, and never describe, " +
      "count or grade anything from them."
    );
  }
  return lines;
}

function availabilityNotes(form) {
  const notes = [];
  const anySupplied = (keys) => keys.some((k) => isSupplied(form, k));

  if (!anySupplied(["acneTypes", "acneLocation", "acneSeverity"])) {
    notes.push(
      "- NO acne detail was supplied. Do not state, imply or describe any acne type, " +
      "location, count or severity."
    );
  }
  if (!anySupplied(["pigmentationTypes", "pigmentationLocation",
                    "pigmentationDuration", "pigmentationPersistence"])) {
    notes.push(
      "- NO pigmentation detail was supplied. Do not state or imply that pigmentation, " +
      "dark spots or marks exist."
    );
  }
  if (!isSupplied(form, "currentProductNames")) {
    notes.push(
      "- NO product names were supplied. Do not name a product and do not discuss any " +
      "ingredient."
    );
  }
  if (!anySupplied(["feelAfterCleansing", "skinFeelAsDayProgresses"])) {
    notes.push(
      "- NO skin-behaviour answers were supplied. Do not assign or imply a skin type."
    );
  }
  if (!isSupplied(form, "currentSymptoms")) {
    notes.push(
      "- NO current symptoms were supplied. Do not state that the user has redness, " +
      "flaking, itching or any other symptom."
    );
  }
  if (!notes.length) return [];
  return ["=== TOPICS WITH NO DATA (do not fill these gaps) ==="].concat(notes);
}

function extraFieldsBlock(form) {
  if (!form || typeof form !== "object") return [];
  const excluded = new Set(PII_FIELDS);
  const extras = [];
  for (const key of Object.keys(form)) {
    if (excluded.has(key) || KNOWN_FIELDS.has(key)) continue;
    const value = form[key];
    if (value && typeof value === "object" && !Array.isArray(value)) continue;
    const rendered = Array.isArray(value) ? labelList(value) : label(value);
    if (rendered === MISSING) continue;
    extras.push(line(detokenize(key), rendered));
  }
  if (!extras.length) return [];
  return ["=== OTHER REPORTED INFORMATION ==="].concat(extras);
}

export function buildUserContext(formData, imageContentAvailable) {
  const form = formData && typeof formData === "object" && !Array.isArray(formData)
    ? formData : {};
  const lines = [];

  lines.push("=== HOW TO READ THIS DATA ===");
  lines.push(
    '- "' + MISSING + '" means the user did not answer that question. It is UNKNOWN. ' +
    'It never means "no" and never means "none".'
  );
  lines.push('- "none (explicitly reported by the user)" means the user actively answered none.');
  lines.push('- "unsure" means the user is uncertain, and the summary must stay uncertain too.');
  lines.push("- Everything below is user-reported, not measured or clinically confirmed.");
  lines.push("");

  for (const section of SECTIONS) {
    lines.push(section.title);
    for (const row of section.rows) lines.push(renderRow(form, row));
    lines.push("");
  }

  lines.push(...imageBlock(form, !!imageContentAvailable));
  lines.push("");

  const extras = extraFieldsBlock(form);
  if (extras.length) { lines.push(...extras); lines.push(""); }

  const notes = availabilityNotes(form);
  if (notes.length) { lines.push(...notes); lines.push(""); }

  lines.push("=== CONTACT DETAILS ===");
  lines.push(
    "- Deliberately withheld. The user's email address and phone number must never " +
    "appear in the summary."
  );

  return lines.join("\n").trim();
}

export function buildPrompt(promptTemplate, formData, imageContentAvailable) {
  const userData = buildUserContext(formData, imageContentAvailable);
  // The prompt file is consumed by Python str.format, so every literal brace in
  // it is doubled. Undouble the template FIRST and substitute after, which is
  // what str.format does: the substituted value is never re-scanned. Doing it
  // the other way round would undouble braces that came from the user's own
  // free text, so a quiz answer containing "{{" would alter the prompt.
  const template = promptTemplate.replace(/\{\{/g, "{").replace(/\}\}/g, "}");
  return { prompt: template.split("{user_data}").join(userData), userData };
}
