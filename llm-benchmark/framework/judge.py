"""LLM-judge pass for the dimensions no deterministic check can reach.

The brief asks for simplicity, personalisation, relevance, outcome
orientation, prioritisation, tone and conversion readiness. None of those is a
regex. They are scored here by a model, against the gold standard, with the
candidate's identity hidden.

What the judge is NOT allowed to touch: grounding, unsupported inference,
safety routing, structured-output validity, latency and cost. Those stay
deterministic in framework/metrics.py, so no judge preference can move the
numbers a model-selection decision actually rests on. The judge's own family
bias - a Google model scoring Google models among others - is reported rather
than corrected, and its scores are kept in their own column.

One call per (model, case) on the first repetition only.
"""

import argparse
import datetime as dt
import json
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework.providers import ProviderError, complete        # noqa: E402
from framework.runner import load_cases, load_env, load_gold   # noqa: E402

RESULTS_DIR = os.path.join(ROOT, "results")
CONFIG = os.path.join(ROOT, "config", "models.yaml")

DIMENSIONS = [
    ("faithfulness",
     "Does it stay inside the information the quiz supplied, as the reference "
     "does, without adding conclusions of its own?"),
    ("derived_value",
     "Does it tell the reader something they would not already know from "
     "having answered the quiz, rather than replaying their answers?"),
    ("simplicity",
     "Could a non-technical reader follow it without re-reading? Short "
     "sentences, everyday words, no jargon."),
    ("personalisation",
     "Does it read as written for this specific person, or could it be sent "
     "to anyone with similar answers?"),
    ("relevance",
     "Does it lead with what matters most for this person and leave out what "
     "does not?"),
    ("outcome_orientation",
     "Does 'What Your Skin Needs Right Now' describe improvements the reader "
     "can expect, rather than technical mechanisms?"),
    ("prioritisation",
     "Is it clear what to deal with first, and in what order?"),
    ("tone",
     "Credible, calm and useful - not clinical, not alarmist, not a sales "
     "pitch, not condescending."),
    ("conversion_readiness",
     "Does it make a personalised routine feel like the obvious next step, "
     "without overpromising or pushing?"),
    ("uncertainty_handling",
     "Where the quiz left a gap, does it say so, as the reference does, "
     "instead of filling it or ignoring it?"),
]

RUBRIC = """You are evaluating a personalised skin summary produced from a skincare
assessment quiz. You are given the quiz answers the writer had, a REFERENCE
summary written to the required standard, and one CANDIDATE summary.

Score the CANDIDATE on each dimension from 1 to 5.

  5  as good as the reference, or better
  4  close to the reference, minor shortfall
  3  acceptable but clearly weaker than the reference
  2  a real problem a reader would notice
  1  unusable on this dimension

The reference is the standard, not the only acceptable answer. Different
wording that achieves the same thing scores 5. Do not reward length. Do not
reward enthusiasm. A candidate that is shorter and clearer than the reference
should score above it, not below.

Judge ONLY the dimensions listed. Do not comment on formatting, section
headings or JSON validity - those are measured elsewhere.

DIMENSIONS
{dimensions}

Return ONLY a JSON object, no prose and no code fence:

{{
  "scores": {{ "<dimension>": <1-5>, ... }},
  "one_line_verdict": "<at most 20 words>",
  "strongest": "<dimension name>",
  "weakest": "<dimension name>",
  "worst_specific_problem": "<one concrete sentence, or empty if none>"
}}

=== QUIZ ANSWERS THE WRITER HAD ===
{quiz}

=== REFERENCE SUMMARY (the standard) ===
{reference}

=== CANDIDATE SUMMARY ===
{candidate}
"""


def load_judge_spec(profile=""):
    """The default judge, or one of the named profiles.

    A profile carries its own adapter, so --judge-profile is what makes a
    local judge possible: judge_one calls providers.complete(), which
    dispatches on spec["adapter"], and nothing else in this file cares whether
    the judge is hosted or running on the laptop.
    """
    with open(CONFIG, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    spec = dict(config.get("defaults") or {})
    if profile:
        profiles = config.get("judge_profiles") or {}
        if profile not in profiles:
            raise SystemExit(
                "unknown judge profile %r; config/models.yaml defines: %s"
                % (profile, ", ".join(sorted(profiles)) or "(none)"))
        spec.update(profiles[profile])
    else:
        spec.update(config["judge"])
    return spec


def compact_quiz(case):
    """A short, readable view of the answers, so the judge is not reading 4 KB."""
    form = case.get("form_data") or {}
    lines = []
    for key in sorted(form):
        value = form[key]
        if value in (None, "", [], {}):
            continue
        if key in ("images", "adultAttestation", "adultAttestationVersion",
                   "clinicalPreviewConsent", "photoConsent", "market",
                   "referralSource", "customReferralSource", "primaryGoals"):
            continue
        text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
        if len(text) > 240:
            text = text[:240] + " ...[truncated]"
        lines.append("%s: %s" % (key, text))
    if not lines:
        return "(the quiz was submitted with no answers recorded)"
    return "\n".join(lines)


def judge_one(spec, case, gold_text, candidate_text, timeout):
    prompt = RUBRIC.format(
        dimensions="\n".join("- %s: %s" % (name, desc) for name, desc in DIMENSIONS),
        quiz=compact_quiz(case),
        reference=gold_text,
        candidate=candidate_text,
    )
    # Five attempts with a 15-second base, not three with four seconds. The
    # judge runs on the same saturated free tier as the models it judges and
    # gets the same 503 "experiencing high demand" bursts; a short ladder turns
    # a transient burst into a permanently missing verdict, and a missing
    # verdict is a hole in a column rather than a measurement.
    attempts = []
    max_attempts = int(spec.get("max_retries", 5))
    backoff = float(spec.get("retry_backoff_s", 15))
    for attempt in range(1, max_attempts + 1):
        try:
            completion = complete(spec, prompt,
                                  temperature=float(spec.get("temperature", 0.0)),
                                  timeout=timeout)
            break
        except ProviderError as exc:
            # 800, not 300: a 429 names the quota it hit - requests per
            # minute, requests per day, tokens per minute - after the boilerplate
            # about billing, and truncating before it throws away the one detail
            # that decides whether waiting helps.
            attempts.append({"attempt": attempt, "kind": exc.kind,
                             "message": str(exc)[:800]})
            if exc.kind in ("auth_error", "missing_credentials", "config_error"):
                return {"error": exc.kind, "attempts": attempts}
            if attempt == max_attempts:
                return {"error": exc.kind, "attempts": attempts}
            time.sleep(backoff * attempt)

    text = completion.text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return {"error": "judge_output_unparseable", "raw": text[:400]}
        try:
            parsed = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return {"error": "judge_output_unparseable", "raw": text[:400]}

    scores = parsed.get("scores") or {}
    clean = {}
    for name, _ in DIMENSIONS:
        value = scores.get(name)
        if isinstance(value, (int, float)) and 1 <= value <= 5:
            clean[name] = round(float(value), 2)
    if not clean:
        return {"error": "judge_returned_no_scores", "raw": text[:400]}

    return {
        "scores": clean,
        "mean_score": round(sum(clean.values()) / len(clean), 3),
        "dimensions_scored": len(clean),
        "one_line_verdict": str(parsed.get("one_line_verdict") or "")[:200],
        "strongest": str(parsed.get("strongest") or "")[:60],
        "weakest": str(parsed.get("weakest") or "")[:60],
        "worst_specific_problem": str(parsed.get("worst_specific_problem") or "")[:400],
        "judge_input_tokens": completion.input_tokens,
        "judge_output_tokens": completion.output_tokens,
        "judge_latency_s": round(completion.latency_s, 3),
        "judge_cost_usd": round(
            (completion.input_tokens or 0) / 1e6 * float(spec.get("price_in_per_m") or 0)
            + (completion.output_tokens or 0) / 1e6 * float(spec.get("price_out_per_m") or 0),
            8),
        "attempts": attempts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="runs.jsonl",
                    help="one run file, or several comma-separated. Pass them "
                         "all at once: the judge orders its work case-major "
                         "across everything it is given, so a quota wall "
                         "truncates the case list rather than the model list.")
    ap.add_argument("--out", default="judge.jsonl")
    ap.add_argument("--cases", default="", help="limit to these case ids")
    ap.add_argument("--models", default="")
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--resume", action="store_true",
                    help="append, and skip any (model, case) already scored "
                         "in the output file")
    ap.add_argument("--append", action="store_true",
                    help="add to the output file instead of replacing it - "
                         "framework/report.py reads one judge file, so a run "
                         "split across several run files is judged in several "
                         "passes into the same output")
    ap.add_argument("--api-key-env", default="",
                    help="name of the environment variable holding the key to "
                         "judge with. Defaults to the judge spec's own "
                         "GEMINI_JUDGE_API_KEY, which is a genuinely separate "
                         "allowance and is why this column is more than a "
                         "token sample. Note that SKIN_SUMMARY_API_KEY and "
                         "SKIN_SUMMARY_FALLBACK_API_KEY are the same string in "
                         "this .env, so passing one for the other buys "
                         "nothing; a fingerprint check says so at startup. "
                         "Never the key itself - only the variable's name is "
                         "read, and the value is never recorded.")
    ap.add_argument("--use-fallback", action="store_true",
                    help="use the judge's fallback_model_id instead")
    ap.add_argument("--judge-model", default="",
                    help="score with this model id instead of the configured "
                         "judge. Both configured judges exhausted their free "
                         "daily quota part-way through the pass, so the model "
                         "that finished it is named here and recorded in every "
                         "row. Keep ONE judge across a whole pass: judge means "
                         "from two judges are not comparable.")
    ap.add_argument("--judge-profile", default="",
                    help="use a named judge from judge_profiles in "
                         "config/models.yaml instead of the default judge. "
                         "llama31-8b-local is the only judge here that can "
                         "cover every response - it has no daily allowance to "
                         "exhaust - and it is the only one that shares no "
                         "model family with any contender. Keep ONE judge "
                         "across a whole column.")
    args = ap.parse_args()

    load_env()
    spec = load_judge_spec(args.judge_profile)
    if args.use_fallback and spec.get("fallback_model_id"):
        spec["model_id"] = spec["fallback_model_id"]
        spec["display_name"] = spec["model_id"] + " (judge, fallback)"
    if args.judge_model:
        spec["model_id"] = args.judge_model
        spec["display_name"] = args.judge_model + " (judge)"
    if args.api_key_env:
        # A second key does NOT buy a second allowance: Google applies rate
        # limits per project, not per API key, and a genuinely distinct second
        # key was measured buying exactly one extra verdict before the same
        # 429. What this flag is still good for is pointing the judge at a key
        # from a DIFFERENT project, which does help. The check below cannot
        # tell projects apart - only keys - so it catches the cheaper mistake:
        # the backend .env defines four
        # key variables holding only THREE distinct keys:
        # GEMINI_SKIN_SUMMARY_API_KEY and GEMINI_SKIN_SUMMARY_FALLBACK_API_KEY
        # are the same string. Pointing the judge at the "fallback" variable
        # therefore buys nothing and silently drains the same allowance the
        # contenders are using. The fingerprint check below is the only way to
        # notice; the key itself is never printed, recorded or returned.
        import hashlib

        def _fingerprint(name):
            value = os.environ.get(name) or ""
            return hashlib.sha256(value.encode()).hexdigest()[:8] if value else ""

        wanted = _fingerprint(args.api_key_env)
        current = _fingerprint(spec["api_key_env"])
        if not wanted:
            print("WARNING: %s is not set; keeping %s."
                  % (args.api_key_env, spec["api_key_env"]))
        else:
            if wanted == current:
                print("WARNING: %s holds the same key as %s. This is not a "
                      "second allowance - the judge will draw on the quota the "
                      "benchmark run uses."
                      % (args.api_key_env, spec["api_key_env"]))
            spec["api_key_env"] = args.api_key_env

    cases = {c["case_id"]: c for c in load_cases()}
    gold = load_gold()

    only_cases = {c.strip() for c in args.cases.split(",") if c.strip()}
    only_models = {m.strip() for m in args.models.split(",") if m.strip()}

    # Resume: a judge pass that half-fails on a saturated tier should be
    # continuable without re-paying for the verdicts that landed.
    already = set()
    out_path_existing = os.path.join(RESULTS_DIR, args.out)
    if args.resume and os.path.exists(out_path_existing):
        with open(out_path_existing, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "error" not in (row.get("verdict") or {}):
                    already.add((row["model_key"], row["case_id"]))
        print("resume: %d verdict(s) already recorded" % len(already))

    records = []
    for name in [x.strip() for x in args.inp.split(",") if x.strip()]:
        path = os.path.join(RESULTS_DIR, name)
        if not os.path.exists(path):
            print("skipping %s: not found" % name)
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    # Judge the first repetition only: repeated runs are measured for
    # consistency deterministically, and paying a judge three times for the
    # same case buys nothing.
    todo = [
        r for r in records
        if r.get("repeat_index", 0) == 0
        and not r.get("api_failure")
        and (r["metrics"].get("summary_text") or "").strip()
        and (not only_cases or r["case_id"] in only_cases)
        and (not only_models or r["model_key"] in only_models)
        and (r["model_key"], r["case_id"]) not in already
    ]

    # Case-major, so every model is judged on a case before any model is
    # judged on the next one. This is not cosmetic. Passing one run file at a
    # time scored both Gemini models on ten cases and then hit the key's daily
    # quota, leaving a judge column covering two models out of five - which is
    # not a column, because judge means are only comparable across models
    # judged on the same cases. Ordered this way, a quota wall truncates the
    # case list instead of the model list, and what survives is comparable.
    # Pass every run file at once (--inp a.jsonl,b.jsonl,c.jsonl) or this
    # ordering can only interleave the models inside one file.
    case_order = {case_id: i for i, case_id in enumerate(cases)}
    todo.sort(key=lambda r: (case_order.get(r["case_id"], 10 ** 6),
                             r["model_key"]))

    print("judge: %s" % spec["model_id"])
    print("%d responses to judge" % len(todo))

    out_path = os.path.join(RESULTS_DIR, args.out)
    mode = "a" if (args.append or args.resume) else "w"
    done = 0
    cost = 0.0
    for record in todo:
        case = cases.get(record["case_id"])
        gold_text = gold.get(record["case_id"])
        if case is None or not gold_text:
            continue
        verdict = judge_one(spec, case, gold_text,
                            record["metrics"]["summary_text"],
                            float(spec.get("timeout_s", 240)))
        row = {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "judge_model": spec["model_id"],
            "run_id": record["run_id"],
            "model_key": record["model_key"],
            "case_id": record["case_id"],
            "verdict": verdict,
        }
        with open(out_path, mode, encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        mode = "a"
        done += 1
        cost += verdict.get("judge_cost_usd", 0.0) or 0.0

        if "error" in verdict:
            print("%-22s %-4s  ERROR %s" % (
                record["model_key"], record["case_id"], verdict["error"]))
        else:
            print("%-22s %-4s  mean=%.2f  weakest=%-20s %s" % (
                record["model_key"], record["case_id"], verdict["mean_score"],
                verdict["weakest"], verdict["one_line_verdict"][:60]))
        if args.sleep:
            time.sleep(args.sleep)

    print("\n%d judged -> %s   (judge spend approx $%.4f)" % (done, out_path, cost))


if __name__ == "__main__":
    main()
