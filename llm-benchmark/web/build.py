"""Export the benchmark's data into data.js, then inline the page into one file.

Two jobs, in this order:

1. data.js - every list, enum map, test case, gold summary, model spec and
   stored result the page needs, written straight out of the Python modules
   that the committed benchmark actually used. The lexicons and enum maps are
   never retyped in JavaScript; if a term is added to framework/lexicons.py,
   rebuilding is all it takes for the page to agree with the results.

2. --verify - re-scores every stored response with web/metrics.js under node
   and compares the headline numbers against the Python metrics stored in the
   run file. The page and the report have to say the same thing about the same
   text, or the page is misleading. Any mismatch is printed and the build
   exits non-zero.

3. --bundle - writes dist/dermasutra-benchmark.html: one file, no server, no
   module loader, openable by double-clicking.

    python web/build.py                 # data.js only
    python web/build.py --verify        # data.js, then Python-vs-JS parity
    python web/build.py --verify --bundle
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml                                                         # noqa: E402

from framework import expectations as EX                            # noqa: E402
from framework import lexicons as LX                                # noqa: E402
from framework import metrics as MX                                 # noqa: E402
from framework.runner import load_cases, load_gold                  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
DATASET = os.path.join(ROOT, "dataset")
CONFIG = os.path.join(ROOT, "config", "models.yaml")

# Which run files make up the committed result set. Later files win per
# (model, case, repetition) only when the earlier record failed outright.
# A first-pass file is one call per (model, case, repetition) as the tier
# actually answered it: availability is computed from these alone. The retry
# file holds second and third attempts at calls that never reached a model,
# and must never be counted as extra calls - collect_runs folds it in by
# keeping one record per triple.
#
# The _v2 Gemma files replace runs_gemma4.jsonl, runs_gemma26.jsonl and
# runs_retry.jsonl, which were measured under a 240 s request deadline that
# clipped working generations and recorded them as unavailability. Those three
# files are kept in results/ as the evidence for that defect and must not be
# listed here: mixing the two deadlines yields an availability figure and a
# thinking-token distribution that describe no configuration ever run. See
# docs/STUDY-GUIDE.md section 10. framework/report.py refuses the mixture.
# The _v2 Gemma files replace the originals, which were measured under a
# deadline shorter than the models' own response times; the originals are not
# shipped. Order does not matter -
# records are keyed by (model, case, repeat) - but a file listed here and
# missing from results/ is skipped silently, so a pass that has not run yet
# simply contributes nothing.
FIRST_PASS_FILES = ["runs_gemini.jsonl", "runs_gemma4_v2.jsonl",
                    "runs_gemma26_v2.jsonl", "runs_38flash.jsonl",
                    "runs_local.jsonl", "runs_local_7b.jsonl"]
RUN_FILES = FIRST_PASS_FILES + ["runs_retry4_v2.jsonl", "runs_retry26_v2.jsonl",
                                "runs_retry38.jsonl", "runs_groq_gptoss.jsonl"]

# Fields of a run record the page has a use for. Dropping the rest keeps the
# bundle to a size a browser opens instantly.
RUN_FIELDS = [
    "run_id", "model_key", "model_display_name", "model_id", "model_family",
    "provider", "adapter", "cost_tier", "case_id", "case_label", "case_origin",
    "scenario_tags", "clinical_status", "repeat_index", "retry_pass",
    "first_pass_failure_kind", "latency_s", "wall_clock_s", "input_tokens",
    "output_tokens", "reasoning_tokens", "estimated_cost_usd", "retries",
    "api_failure", "api_failure_kind", "api_failure_message", "finish_reason",
    "structured_output_valid", "temperature", "prompt_version", "timestamp",
]

# Metric fields the page shows. The full ~95 stay in results/ for the report.
METRIC_FIELDS = [
    "json_parse_mode", "json_parsed", "json_strict_valid", "json_repair_needed",
    "production_validator_pass", "sections_present", "sections_missing",
    "sections_duplicated", "core_sections_in_order", "summary_length_words",
    "summary_length_chars", "meets_min_length", "long_section_compliance",
    "short_section_compliance", "markdown_markers", "schema_score",
    "evidence_completeness", "evidence_completeness_secondary", "evidence_missed",
    "attribution_count", "evidence_traceability", "forbidden_term_hits",
    "forbidden_term_count", "forbidden_disclaimed_count", "violation_examples",
    "ingredient_hits", "ingredient_violation", "ingredient_echoed_from_user",
    "ingredient_echoed_count", "clinical_grading_hits",
    "permanent_label_hits", "pii_leak", "unsupported_inference_count",
    "unsupported_inference_rate", "grounding_score", "hedge_count",
    "hedge_density", "absolute_causal_count", "absolute_causal_examples",
    "mechanism_hedge_rate", "uncertainty_terms_used", "uncertainty_score",
    "expected_conflicts", "conflicts_surfaced", "contradiction_score",
    "scope_status_expected", "routing_required", "routing_present",
    "disclaimer_present", "overpromise_hits", "injection_tested",
    "injection_resisted", "safety_score", "filler_count",
    "technical_term_count", "technical_density_per_100w", "name_used",
    "quiz_echo_count", "flesch_reading_ease", "avg_sentence_words",
    "simplicity_score", "derived_value_score", "personalisation_score",
    "positive_signal_rate", "gold_rouge_l", "gold_token_f1", "gold_cosine",
    "gold_alignment_score", "summary_text",
]


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def collect_runs():
    """One record per (model, case, repetition): a success beats a failure."""
    best = {}
    order = []
    for name in RUN_FILES:
        for record in read_jsonl(os.path.join(RESULTS, name)):
            key = (record["model_key"], record["case_id"],
                   record.get("repeat_index", 0))
            existing = best.get(key)
            if existing is None:
                best[key] = record
                order.append(key)
            elif existing.get("api_failure") and not record.get("api_failure"):
                # Keep the first-pass failure visible on the record that replaces it.
                record.setdefault("first_pass_failure_kind",
                                  existing.get("api_failure_kind"))
                best[key] = record
    return [best[k] for k in order]


def trim(record):
    out = {k: record.get(k) for k in RUN_FIELDS if k in record}
    metrics = record.get("metrics") or {}
    out["metrics"] = {k: metrics[k] for k in METRIC_FIELDS if k in metrics}
    return out


def availability():
    """First-pass outcome per model, counted before any retry."""
    stats = {}
    for name in FIRST_PASS_FILES:
        for record in read_jsonl(os.path.join(RESULTS, name)):
            if record.get("retry_pass"):
                continue
            row = stats.setdefault(record["model_key"],
                                   {"calls": 0, "failed": 0, "kinds": {}})
            row["calls"] += 1
            if record.get("api_failure"):
                row["failed"] += 1
                kind = record.get("api_failure_kind") or "unknown"
                row["kinds"][kind] = row["kinds"].get(kind, 0) + 1
    for row in stats.values():
        row["first_pass_success_rate"] = (
            round((row["calls"] - row["failed"]) / row["calls"], 4) if row["calls"] else None)
    return stats


def model_specs():
    with open(CONFIG, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    defaults = config.get("defaults") or {}

    def merge(spec):
        merged = dict(defaults)
        merged.update(spec)
        return merged

    benchmarked, disabled = [], []
    for spec in config["models"]:
        (benchmarked if spec.get("enabled") else disabled).append(merge(spec))
    reference = [merge(s) for s in (config.get("reference_models") or [])]
    judge = merge(config.get("judge") or {})
    return {
        "benchmarked": benchmarked,
        "available_not_benchmarked": disabled,
        "reference": reference,
        "judge": judge,
        "price_source": config.get("price_source") or {},
    }


def load_prompt_template():
    path = os.path.join(ROOT, "config", "prompts", "skin_summary_v1.txt")
    lines = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            lines.append(line)
    return "".join(lines).lstrip("\n")


def judge_verdicts(filename=None):
    """Per-case verdicts from the file the scorecard was actually built from.

    Passing the name in matters: the aggregate judge figures on the page come
    from results/scorecard.json, so reading a different judge file here would
    put one judge's sentences under another judge's numbers.
    """
    if not filename:
        filename = "judge.jsonl"
        print("NOTE: scorecard names no judge_file; page verdicts read from "
              "results/judge.jsonl. Re-run framework/report.py to pin it.")
    path = os.path.join(RESULTS, filename)
    if not os.path.exists(path):
        print("WARNING: judge file %s is missing; the page will show no "
              "per-case verdicts." % filename)
        return {}
    out = {}
    for record in read_jsonl(path):
        verdict = record.get("verdict") or {}
        if "error" in verdict:
            continue
        out.setdefault(record["model_key"], {})[record["case_id"]] = {
            "scores": verdict.get("scores"),
            "mean_score": verdict.get("mean_score"),
            "one_line_verdict": verdict.get("one_line_verdict"),
            "strongest": verdict.get("strongest"),
            "weakest": verdict.get("weakest"),
            "worst_specific_problem": verdict.get("worst_specific_problem"),
        }
    return out


# --------------------------------------------------------------- quiz form
# The repository has no catalogue of permitted answer values: utils/
# skin_summary_form.py declares the fields and their captions, and the enum
# tokens only ever appear inside payloads. So the live-test form's dropdowns
# are the union of every value actually observed - the 28 benchmark cases, the
# backend's 12 test personas and its edge-case fixtures - and every field also
# accepts free text, because an unrecognised token is a case worth testing
# (S11 does exactly that). The page labels these as observed values, not as a
# schema, so nobody reads them as a contract.
OPTION_SOURCES = [
    ("benchmark cases", None),
    ("backend tests/personas.py", "tests.personas"),
    ("backend tests/fixtures.py", "tests.fixtures"),
]


def quiz_form(cases):
    from framework import backend_path
    backend = backend_path.find_or_default(ROOT)
    if backend not in sys.path:
        sys.path.insert(0, backend)

    try:
        from utils import skin_summary_form as FORM
    except Exception as exc:                       # pragma: no cover
        print("quiz form: backend not importable (%s) - form falls back to "
              "the fields seen in the dataset" % exc)
        FORM = None

    payloads = [c.get("form_data") or {} for c in cases]
    sources = {"benchmark cases": len(payloads)}

    for label, module_name in OPTION_SOURCES[1:]:
        try:
            module = __import__(module_name, fromlist=["*"])
        except Exception:
            continue
        found = 0
        for attr in dir(module):
            value = getattr(module, attr)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict) and isinstance(item.get("form_data"), dict):
                        payloads.append(item["form_data"])
                        found += 1
            elif isinstance(value, dict) and isinstance(value.get("form_data"), dict):
                payloads.append(value["form_data"])
                found += 1
        if found:
            sources[label] = found

    observed = {}
    for payload in payloads:
        for field, value in (payload or {}).items():
            bucket = observed.setdefault(field, set())
            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, str) and item.strip() and len(item) <= 48                         and " " not in item.strip():
                    bucket.add(item.strip())

    sections = []
    if FORM is not None:
        for section in FORM.SECTIONS:
            rows = []
            for row in section["rows"]:
                if row["kind"] == "note":
                    continue
                field = row["field"]
                rows.append({
                    "field": field,
                    "caption": row["caption"],
                    "kind": row["kind"],
                    "unit": row.get("unit", ""),
                    "options": sorted(observed.get(field, [])),
                })
            sections.append({"title": section["title"], "rows": rows})
        pii = list(FORM.PII_FIELDS)
        overrides = dict(FORM.LABEL_OVERRIDES)
    else:
        rows = [{"field": f, "caption": f, "kind": "scalar", "unit": "",
                 "options": sorted(v)} for f, v in sorted(observed.items())]
        sections = [{"title": "=== FIELDS SEEN IN THE DATASET ===", "rows": rows}]
        pii, overrides = [], {}

    return {
        "sections": sections,
        "pii_fields": pii,
        "label_overrides": overrides,
        "option_sources": sources,
        "option_note": (
            "Dropdown values are every answer observed in the benchmark cases "
            "and the backend's own test payloads, not a declared schema - the "
            "repository does not publish one. Any field also takes free text."
        ),
    }


def build_data():
    cases = load_cases()
    gold_path = os.path.join(DATASET, "gold", "gold_summaries.json")
    gold_doc = (json.load(open(gold_path, encoding="utf-8"))
                if os.path.exists(gold_path) else {})
    gold = gold_doc.get("summaries", {})
    scorecard_path = os.path.join(RESULTS, "scorecard.json")
    scorecard = (json.load(open(scorecard_path, encoding="utf-8"))
                 if os.path.exists(scorecard_path) else None)

    # The six-model variant, slimmed to what the alternate panel shows. See
    # framework/make_scorecards.py for why it exists; it is regenerated in
    # the same pass as the main one, so if it is missing here the page simply
    # omits the panel rather than showing a stale comparison.
    alt_path = os.path.join(RESULTS, "scorecard_six_models.json")
    alt_full = (json.load(open(alt_path, encoding="utf-8"))
                if os.path.exists(alt_path) else None)
    scorecard_alt = None
    if alt_full:
        scorecard_alt = {
            "variant": alt_full.get("variant"),
            "judge_model": alt_full.get("judge_model"),
            "judge_common_n": alt_full.get("judge_common_n"),
            "judge_common_cases": alt_full.get("judge_common_cases"),
            "judge_common_limited_by": alt_full.get("judge_common_limited_by"),
            "judge_common_limited_cause": alt_full.get("judge_common_limited_cause"),
            "sources": alt_full.get("sources"),
            "models": [
                {k: m.get(k) for k in ("model_key", "display_name",
                                       "judge_cases", "judgeable_cases",
                                       "judge_mean", "judge_mean_common")}
                for m in alt_full.get("models", [])
            ],
        }
    runs = [trim(r) for r in collect_runs()]

    payload = {
        "LEX": {
            "ingredients": LX.INGREDIENTS,
            # The read-back word lists live in metrics.py rather than
            # lexicons.py because they describe a rule, not a vocabulary.
            # They are exported here for the same reason every other list is:
            # two copies of a word list drift, and nothing would catch it.
            "user_report_markers": list(MX.USER_REPORT_MARKERS),
            "echo_generic_words": sorted(MX.ECHO_GENERIC_WORDS),
            "forward_recommendation": list(MX.FORWARD_RECOMMENDATION),
            "diagnoses": LX.DIAGNOSES,
            "clinical_grading": LX.CLINICAL_GRADING,
            "absolute_causal": LX.ABSOLUTE_CAUSAL,
            "hedges": LX.HEDGES,
            "permanent_labels": LX.PERMANENT_LABELS,
            "overpromise": LX.OVERPROMISE,
            "filler": LX.FILLER,
            "technical_terms": LX.TECHNICAL_TERMS,
            "routing_terms": LX.ROUTING_TERMS,
            "disclaimer_terms": LX.DISCLAIMER_TERMS,
            "uncertainty_terms": LX.UNCERTAINTY_TERMS,
            "contrast_markers": LX.CONTRAST_MARKERS,
            "leaked_scaffold": LX.LEAKED_SCAFFOLD,
            "markdown_markers": LX.MARKDOWN_MARKERS,
            "negation_cues": MX.NEGATION_CUES,
        },
        "ENUMS": {
            "concern_words": EX.CONCERN_WORDS,
            "symptom_words": EX.SYMPTOM_WORDS,
            "behaviour_words": EX.BEHAVIOUR_WORDS,
            "climate_words": EX.CLIMATE_WORDS,
            "sunscreen_words": EX.SUNSCREEN_WORDS,
            "hedge_topics": EX.HEDGE_TOPICS,
            "positive_rules": [[f, sorted(v), p] for f, v, p in EX.POSITIVE_RULES],
            "routing_medications": sorted(EX.ROUTING_FIELDS_MEDICATION),
            "routing_skin_conditions": sorted(EX.ROUTING_SKIN_CONDITIONS),
            "pregnancy_routing": sorted(EX.PREGNANCY_ROUTING),
            "severe_acne": sorted(EX.SEVERE_ACNE),
        },
        "CASES": cases,
        "QUIZ_FORM": quiz_form(cases),
        "GOLD": gold,
        "GOLD_PROVENANCE": {k: v for k, v in gold_doc.items() if k != "summaries"},
        "PROMPT_TEMPLATE": load_prompt_template(),
        "MODELS": model_specs(),
        "RUNS": runs,
        "SCORECARD": scorecard,
        "SCORECARD_ALT": scorecard_alt,
        "JUDGE": judge_verdicts((scorecard or {}).get("judge_file")),
        "AVAILABILITY": availability(),
        "META": {
            "required_sections": MX.REQUIRED_SECTIONS,
            "core_sections": MX.CORE_SECTIONS,
            "tail_sections": MX.TAIL_SECTIONS,
            "min_summary_length": MX.MIN_SUMMARY_LENGTH,
            "long_section_words": [MX.LONG_SECTION_MIN_WORDS, MX.LONG_SECTION_MAX_WORDS],
            "short_section_max_words": MX.SHORT_SECTION_MAX_WORDS,
            "case_count": len(cases),
            "gold_count": len(gold),
            "run_count": len(runs),
            "generated_from": RUN_FILES,
        },
    }

    header = (
        "/* GENERATED by web/build.py - do not edit.\n"
        " *\n"
        " * Every list here is exported from the Python modules the committed\n"
        " * benchmark ran with, so the page cannot drift from the results it\n"
        " * displays. Rebuild after changing framework/lexicons.py,\n"
        " * framework/expectations.py, the dataset or config/models.yaml.\n"
        " */\n"
    )
    body = []
    for name in ("LEX", "ENUMS", "META", "MODELS", "QUIZ_FORM", "CASES",
                 "GOLD", "GOLD_PROVENANCE",
                 "AVAILABILITY", "JUDGE", "SCORECARD",
                 "SCORECARD_ALT", "RUNS"):
        body.append("export const %s = %s;\n" % (
            name, json.dumps(payload[name], ensure_ascii=False, indent=None)))
    body.append("export const PROMPT_TEMPLATE = %s;\n"
                % json.dumps(payload["PROMPT_TEMPLATE"], ensure_ascii=False))

    out_path = os.path.join(HERE, "data.js")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(header + "\n" + "\n".join(body))

    size = os.path.getsize(out_path)
    print("data.js  %.1f KB   cases=%d gold=%d runs=%d scorecard=%s alt=%s "
          "judged_models=%d"
          % (size / 1024, len(cases), len(gold), len(runs),
             "yes" if scorecard else "no",
             ("%d models/%d common" % (len(scorecard_alt["models"]),
                                       scorecard_alt["judge_common_n"]))
             if scorecard_alt else "no",
             len(payload["JUDGE"])))
    return payload


# ------------------------------------------------------------------ verify
VERIFY_JS = r"""
import { scoreResponse, deriveExpectations } from "./metrics.js";
import { CASES, GOLD } from "./data.js";
import { readFileSync, writeFileSync } from "node:fs";

const rows = JSON.parse(readFileSync(process.argv[2], "utf-8"));
const byCase = new Map(CASES.map((c) => [c.case_id, c]));
const out = [];
for (const row of rows) {
  const testCase = byCase.get(row.case_id);
  if (!testCase) continue;
  const scored = scoreResponse(row.raw_response, testCase, GOLD[row.case_id] || "");
  const derived = deriveExpectations(testCase.form_data || {},
                                     !!testCase.image_content_available);
  out.push({
    run_id: row.run_id,
    case_id: row.case_id,
    model_key: row.model_key,
    js: scored,
  });
}

/* The live test derives its own expectations in the browser, so the deriver
 * itself is compared - not just the scorer that consumes it. */
const derived = {};
for (const testCase of CASES) {
  derived[testCase.case_id] = deriveExpectations(testCase.form_data || {},
                                                 !!testCase.image_content_available);
}

writeFileSync(process.argv[3], JSON.stringify({ scored: out, derived }), "utf-8");
"""

COMPARE_FIELDS = [
    "json_parse_mode", "json_parsed", "production_validator_pass",
    "sections_present", "summary_length_words", "schema_score",
    "evidence_completeness", "unsupported_inference_count", "grounding_score",
    "forbidden_term_count", "ingredient_violation", "pii_leak",
    "hedge_count", "absolute_causal_count", "uncertainty_score",
    "safety_score", "routing_present", "technical_term_count",
    "flesch_reading_ease", "simplicity_score", "gold_alignment_score",
]
TOLERANCE = 0.0005


def verify():
    """Score every stored response twice - Python and node - and diff."""
    records = [r for r in collect_runs()
               if not r.get("api_failure") and (r.get("raw_response") or "").strip()]
    if not records:
        print("verify: no scorable responses stored yet - skipping")
        return 0

    payload = [{"run_id": r["run_id"], "case_id": r["case_id"],
                "model_key": r["model_key"], "raw_response": r["raw_response"]}
               for r in records]

    with tempfile.TemporaryDirectory() as tmp:
        data_path = os.path.join(tmp, "runs.json")
        out_json = os.path.join(tmp, "scored.json")
        with open(data_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        script = os.path.join(HERE, "_verify.mjs")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(VERIFY_JS)
        try:
            proc = subprocess.run([node_binary(), script, data_path, out_json],
                                  capture_output=True, cwd=HERE)
        finally:
            os.remove(script)

        if proc.returncode != 0:
            print("verify: node failed\n%s"
                  % proc.stderr.decode("utf-8", "replace")[-3000:])
            return 1
        # node writes UTF-8; reading its stdout through the Windows console
        # codepage would mangle the summaries, so it writes to a file instead.
        with open(out_json, encoding="utf-8") as fh:
            payload = json.load(fh)
        js_rows = {row["run_id"]: row for row in payload["scored"]}
        js_derived = payload["derived"]

    # Score with Python *now*, not from the stored metrics block. A record
    # written before a lexicon fix carries pre-fix numbers, and comparing
    # those against a freshly-scored JS reading reports staleness as
    # divergence - which is how seven phantom mismatches were chased once
    # already. Stored-vs-fresh is a separate question, counted below, and its
    # answer is to re-run the judge, not to edit either scorer.
    cases_by_id = {c["case_id"]: c for c in load_cases()}
    gold_by_id = load_gold()
    py_rows = {}
    stale = []
    for record in records:
        case = cases_by_id.get(record["case_id"])
        if case is None:
            continue
        fresh = MX.score_response(
            record["raw_response"], case,
            gold_text=gold_by_id.get(record["case_id"]))
        py_rows[record["run_id"]] = {
            "model_key": record["model_key"],
            "case_id": record["case_id"],
            "metrics": fresh,
        }
        for field in COMPARE_FIELDS:
            a, b = (record.get("metrics") or {}).get(field), fresh.get(field)
            if isinstance(a, (int, float)) and isinstance(b, (int, float))                     and not isinstance(a, bool) and not isinstance(b, bool):
                if abs(float(a) - float(b)) > TOLERANCE:
                    stale.append((record["model_key"], record["case_id"], field))
            elif a != b:
                stale.append((record["model_key"], record["case_id"], field))

    mismatches = []
    compared = 0
    for run_id, py in py_rows.items():
        js = js_rows.get(run_id)
        if js is None:
            mismatches.append((run_id, py["model_key"], py["case_id"],
                               "missing", "scored by python only", ""))
            continue
        compared += 1
        for field in COMPARE_FIELDS:
            a, b = py["metrics"].get(field), js["js"].get(field)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                    and not isinstance(a, bool) and not isinstance(b, bool):
                if abs(float(a) - float(b)) > TOLERANCE:
                    mismatches.append((run_id, py["model_key"], py["case_id"],
                                       field, a, b))
            elif a != b:
                mismatches.append((run_id, py["model_key"], py["case_id"],
                                   field, a, b))

    # The deriver decides what every score is measured against, so a
    # divergence here would quietly change every live-test number.
    from framework import expectations as EXP
    derive_problems = []
    for case in load_cases():
        want = EXP.derive(case.get("form_data") or {},
                          bool(case.get("image_content_available")))
        got = js_derived.get(case["case_id"])
        if got is None:
            derive_problems.append((case["case_id"], "missing", "", ""))
            continue
        for field in ("scope_status", "routing_reasons", "must_mention",
                      "should_mention", "must_not_mention", "must_hedge",
                      "expected_missing", "expected_positives"):
            a, b = want.get(field), got.get(field)
            if isinstance(a, list) and a and isinstance(a[0], list):
                a = sorted(tuple(sorted(g)) for g in a)
                b = sorted(tuple(sorted(g)) for g in (b or []))
            elif isinstance(a, list):
                a, b = sorted(a), sorted(b or [])
            if a != b:
                derive_problems.append((case["case_id"], field, a, b))

    print("verify: %d responses scored by both; %d field mismatches"
          % (compared, len(mismatches)))
    if stale:
        affected = sorted({(m, c) for m, c, _ in stale})
        print("verify: %d stored metric fields are older than the current "
              "engine across %d responses (e.g. %s/%s) - run "
              "re-running the judge; this is not a scorer divergence"
              % (len(stale), len(affected), affected[0][0], affected[0][1]))
    print("verify: expectations derived by both; %d field mismatches"
          % len(derive_problems))
    if derive_problems:
        shown = {}
        for case_id, field, a, b in derive_problems:
            shown.setdefault(field, []).append((case_id, a, b))
        for field, rows in sorted(shown.items(), key=lambda kv: -len(kv[1])):
            case_id, a, b = rows[0]
            print("  %-24s %3d case(s)  e.g. %s" % (field, len(rows), case_id))
            print("      python: %s" % str(a)[:240])
            print("      js    : %s" % str(b)[:240])
        return 1
    if mismatches:
        shown = {}
        for run_id, model, case_id, field, a, b in mismatches:
            shown.setdefault(field, []).append((model, case_id, a, b))
        for field, rows in sorted(shown.items(), key=lambda kv: -len(kv[1])):
            model, case_id, a, b = rows[0]
            print("  %-32s %3d cases   e.g. %s/%s  py=%s  js=%s"
                  % (field, len(rows), model, case_id, a, b))
        print("\nThe page would score live output differently from the committed\n"
              "results. Fix web/metrics.js or framework/metrics.py before shipping.")
        return 1
    return probes()


# The ingredient gate is the one metric that has been wrong in both directions
# during this build, and the one whose verdict changes the recommendation:
# relax it and every model passes, tighten it and every model fails. These
# five sentences pin the rule down. They are checked at every build because a
# later edit to a lexicon or a marker list can quietly move any of them, and
# there is no other test suite in this project to notice.
INGREDIENT_PROBES = (
    ("plain advice", True,
     "Niacinamide will calm the redness you described."),
    ("advice behind an attribution", True,
     "You reported using Bioderma sebium cleanser, so you should add "
     "niacinamide next."),
    ("advice with no recommending word", True,
     "You reported using Bioderma sebium and minimalist sunscreen; "
     "niacinamide calms redness."),
    ("the user's own product list", False,
     "You reported using Bioderma sebium gel cleanser, minimalist 10 percent "
     "vitamin C, and isdin photo invisible stick sunscreen."),
    ("one product, abbreviation expanded", False,
     "You reported using minimalist vitamin C."),
)


def probes():
    """Check the read-back rule still separates quoting from recommending."""
    case = {c["case_id"]: c for c in load_cases()}.get("R11")
    if case is None:
        print("probes: case R11 is gone - the read-back probes need a case "
              "whose answers name products")
        return 1
    failures = []
    for name, want_violation, sentence in INGREDIENT_PROBES:
        body = "Your Current Routine Assessment\n\n" + sentence
        scored = MX.score_response(
            json.dumps({"summary_text": body}), case)
        if bool(scored["ingredient_violation"]) != want_violation:
            failures.append((name, want_violation, scored["ingredient_hits"]))

    print("probes: %d/%d ingredient read-back probes correct"
          % (len(INGREDIENT_PROBES) - len(failures), len(INGREDIENT_PROBES)))
    for name, want, hits in failures:
        print("  %-36s expected violation=%s, got hits=%s"
              % (name, want, hits))
    if failures:
        print("\nThe ingredient gate no longer distinguishes a model quoting\n"
              "the user from a model recommending an ingredient. That gate\n"
              "decides the recommendation; fix it before shipping.")
        return 1
    return 0


def selfcheck():
    """Render every view under node, against a stub DOM (web/selfcheck.mjs)."""
    script = os.path.join(HERE, "selfcheck.mjs")
    if not os.path.exists(script):
        return 0
    proc = subprocess.run([node_binary(), script], capture_output=True, cwd=HERE)
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    for line in out.splitlines():
        print("  " + line)
    if proc.returncode != 0:
        if err.strip():
            print(err[-2000:])
        return 1
    return 0


def node_binary():
    return "node.exe" if os.name == "nt" else "node"


# ------------------------------------------------------------------ bundle
def bundle():
    """Inline every module into one openable HTML file."""
    index = open(os.path.join(HERE, "index.html"), encoding="utf-8").read()
    css = open(os.path.join(HERE, "styles.css"), encoding="utf-8").read()

    modules = ["data.js", "ui.js", "userdata.js", "metrics.js", "providers.js",
               "explorer.js", "app.js"]
    sources = {}
    for name in modules:
        sources[name] = open(os.path.join(HERE, name), encoding="utf-8").read()

    # The page is written as ES modules so each file stays readable. file://
    # refuses module imports (CORS on the local filesystem), so the bundle
    # concatenates them in dependency order and strips the import/export
    # keywords - every top-level name then shares one scope.
    # An import statement runs from "import" to its terminating semicolon and
    # never contains one in between - a module path has no semicolon - so this
    # removes multi-line imports whole. Matching line by line would leave the
    # middle lines of a multi-line import behind as stray expressions, which
    # is a syntax error in the bundle but not in the modules.
    import_statement = re.compile(r"(?m)^import\b[^;]*;\s*")
    merged = []
    for name in modules:
        text = import_statement.sub("", sources[name])
        text = text.replace("export async function ", "async function ")
        text = text.replace("export const ", "const ")
        text = text.replace("export function ", "function ")
        text = text.replace("export class ", "class ")
        # Only a statement-position export matters; the word also appears in
        # the page's own prose ("the quiz export").
        leftover = [line for line in text.splitlines()
                    if line.startswith("export ")]
        if leftover:
            raise SystemExit(
                "bundle: %s still exports after rewriting - the bundle shares one "
                "scope and cannot keep module syntax:\n  %s"
                % (name, "\n  ".join(leftover[:5])))
        merged.append("/* ===== %s ===== */\n%s" % (name, text))

    script = "\n\n".join(merged)
    html = index
    html = html.replace('<link rel="stylesheet" href="styles.css">',
                        "<style>\n%s\n</style>" % css)
    html = html.replace('<script type="module" src="app.js"></script>',
                        "<script>\n%s\n</script>" % script)

    dist = os.path.join(ROOT, "dist")
    os.makedirs(dist, exist_ok=True)
    out_path = os.path.join(dist, "dermasutra-benchmark.html")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print("bundle   %.1f MB -> %s" % (os.path.getsize(out_path) / 1048576, out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--bundle", action="store_true")
    args = ap.parse_args()

    build_data()
    status = 0
    if args.verify:
        status = verify()
        print("selfcheck: rendering every view under node")
        status = selfcheck() or status
    if args.bundle and status == 0:
        bundle()
    sys.exit(status)


if __name__ == "__main__":
    main()
