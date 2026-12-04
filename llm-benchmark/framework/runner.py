"""Execution engine.

One record per model call, written to results/runs.jsonl as it completes, so a
run that dies halfway leaves usable data behind. Each record carries everything
section 4 of the brief asks to capture: provider, model and version, use case,
case id, prompt version, input, output, validation result, token counts,
latency, estimated cost, failures, retries and a timestamp.

The prompt is assembled exactly the way production assembles it - the same
utils/skin_summary_input.build_user_context, substituted into the same prompt
file - so a difference in the scorecard is a difference between models, not
between harnesses. That is the brief's rule that every model receives the same
normalised input.
"""

import argparse
import datetime as dt
import json
import os
import random
import sys
import time
import uuid

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
# Where the production input builder lives. Resolved by
# framework/backend_path, which accepts either directory layout and honours
# DERMASUTRA_BACKEND; web/build.py uses the same resolver, because both files
# used to carry their own hardcoded copy of this path and both were wrong for
# anyone who cloned the backend normally.
sys.path.insert(0, ROOT)
from framework import backend_path                              # noqa: E402

BACKEND = backend_path.find_or_default(ROOT)

for path in (ROOT, BACKEND):
    if path not in sys.path:
        sys.path.insert(0, path)

from framework import metrics                                   # noqa: E402
from framework.providers import (                               # noqa: E402
    ProviderError,
    complete,
    credentials_present,
)

try:
    from utils.skin_summary_input import build_user_context
    USING_PRODUCTION_BUILDER = True
except Exception as exc:                                        # noqa: BLE001
    USING_PRODUCTION_BUILDER = False
    _IMPORT_ERROR = exc

CONFIG = os.path.join(ROOT, "config", "models.yaml")
CASES_DIR = os.path.join(ROOT, "dataset", "cases")
GOLD_DIR = os.path.join(ROOT, "dataset", "gold")
RESULTS_DIR = os.path.join(ROOT, "results")
PROMPT_DIR = os.path.join(ROOT, "config", "prompts")

USE_CASE = "skin_summary_generation"


# --------------------------------------------------------------------------
def load_env():
    """Read the backend .env so the Gemini keys resolve without a shell export.

    Values are placed in os.environ and never returned, logged or recorded.
    """
    loaded = []
    for candidate in (
        os.path.join(ROOT, ".env"),
        os.path.join(BACKEND, ".env"),
    ):
        if not os.path.exists(candidate):
            continue
        with open(candidate, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                name = name.strip()
                value = value.strip().strip('"').strip("'")
                if name and value and not os.environ.get(name):
                    os.environ[name] = value
                    loaded.append(name)
    return sorted(set(loaded))


def load_config():
    with open(CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_prompt(version="skin_summary_v1"):
    path = os.path.join(PROMPT_DIR, version + ".txt")
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    # Strip the provenance comment block at the top; it is metadata for a
    # reader of the repository, not instruction for the model.
    lines = raw.splitlines()
    start = 0
    while start < len(lines) and (
        lines[start].startswith("#") or not lines[start].strip()
    ):
        start += 1
    return "\n".join(lines[start:]).strip()


def load_cases(only=None, skip=None):
    cases = []
    for name in sorted(os.listdir(CASES_DIR)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(CASES_DIR, name), encoding="utf-8") as fh:
            case = json.load(fh)
        if only and case["case_id"] not in only:
            continue
        if skip and case["case_id"] in skip:
            continue
        cases.append(case)
    return cases


def load_gold():
    path = os.path.join(GOLD_DIR, "gold_summaries.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("summaries", {})


def build_prompt(prompt_template, case):
    """Assemble the exact prompt production would send for this case."""
    if not USING_PRODUCTION_BUILDER:
        raise RuntimeError(
            "cannot import utils.skin_summary_input from %s (%s). Set DERMASUTRA_BACKEND to the directory containing utils/, or place that repository beside this one. The benchmark "
            "must use the production input builder, not a copy." % (BACKEND, _IMPORT_ERROR)
        )
    user_data = build_user_context(
        case.get("form_data") or {},
        image_content_available=bool(case.get("image_content_available")),
    )
    return prompt_template.format(user_data=user_data), user_data


def estimate_cost(spec, input_tokens, output_tokens):
    price_in = float(spec.get("price_in_per_m") or 0.0)
    price_out = float(spec.get("price_out_per_m") or 0.0)
    cost = (input_tokens or 0) / 1e6 * price_in + (output_tokens or 0) / 1e6 * price_out
    return round(cost, 8)


def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------
def run_one(spec, case, prompt, user_data, defaults, repeat_index, gold_text,
            prompt_version):
    """One model, one case, one repetition - with retries, fully recorded."""
    max_retries = int(spec.get("max_retries", defaults.get("max_retries", 3)))
    backoff = float(spec.get("retry_backoff_s", defaults.get("retry_backoff_s", 4)))
    timeout = float(spec.get("timeout_s", defaults.get("timeout_s", 240)))
    temperature = float(spec.get("temperature", defaults.get("temperature", 0.4)))

    attempts = []
    completion = None
    final_error = None
    started_wall = time.time()

    for attempt in range(1, max_retries + 1):
        try:
            completion = complete(spec, prompt, temperature=temperature,
                                  timeout=timeout)
            attempts.append({
                "attempt": attempt, "outcome": "ok",
                "latency_s": round(completion.latency_s, 3),
            })
            break
        except ProviderError as exc:
            attempts.append({
                "attempt": attempt, "outcome": "error", "kind": exc.kind,
                # 800: see framework/judge.py - a 429 names the quota it
                # hit only after the billing boilerplate.
                "status": exc.status, "message": str(exc)[:800],
            })
            final_error = exc
            if not exc.retryable or attempt == max_retries:
                break
            sleep_for = backoff * attempt + random.uniform(0, 1.5)
            time.sleep(sleep_for)

    record = {
        "run_id": uuid.uuid4().hex[:16],
        "timestamp": now_iso(),
        "use_case": USE_CASE,
        "provider": spec.get("provider"),
        "model_key": spec["key"],
        "model_display_name": spec.get("display_name"),
        "model_id": spec.get("model_id"),
        "model_family": spec.get("family"),
        "cost_tier": spec.get("cost_tier"),
        "adapter": spec.get("adapter"),
        "api_key_env": spec.get("api_key_env"),
        "temperature": temperature,
        # The deadline and the ladder are part of what produced this number,
        # not settings that happen to be in effect. A 240 s deadline and a
        # 1050 s one give the same model different availability and a
        # different thinking-token distribution, because the shorter one
        # silently discards the calls that thought longest (STUDY-GUIDE section 10). Two
        # run files of the same model measured under two deadlines must never
        # be aggregated, and without this field nothing in the record says so.
        "timeout_s": timeout,
        "max_retries_configured": max_retries,
        # Same argument as the deadline, one axis over. Thinking tokens are
        # charged against max_output_tokens and are invisible in the response,
        # so a budget too small to hold the reasoning plus the answer returns
        # finish_reason=MAX_TOKENS and an empty body - indistinguishable, in a
        # result file that does not record the budget, from a model that simply
        # cannot write a summary.
        "max_output_tokens_configured": spec.get("max_output_tokens"),
        "prompt_version": prompt_version,
        "prompt_chars": len(prompt),
        "case_id": case["case_id"],
        "case_origin": case.get("origin"),
        "case_label": case.get("label"),
        "scenario_tags": case.get("scenario_tags", []),
        "clinical_status": case.get("clinical_status"),
        "image_content_available": bool(case.get("image_content_available")),
        "repeat_index": repeat_index,
        "attempts": attempts,
        "retries": max(0, len(attempts) - 1),
        "api_failure": completion is None,
        "api_failure_kind": getattr(final_error, "kind", None) if completion is None else None,
        "api_failure_message": str(final_error)[:400] if completion is None and final_error else None,
        "wall_clock_s": round(time.time() - started_wall, 3),
        "input_block_chars": len(user_data),
    }

    if completion is None:
        record.update({
            "latency_s": None,
            "input_tokens": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "estimated_cost_usd": 0.0,
            "provider_model_version": None,
            "finish_reason": None,
            "raw_response": None,
            "structured_output_valid": False,
            "metrics": metrics._empty_result(reason="api_failure"),
        })
        return record

    scored = metrics.score_response(completion.text, case, gold_text=gold_text)
    record.update({
        "latency_s": round(completion.latency_s, 3),
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
        "reasoning_tokens": completion.reasoning_tokens,
        "estimated_cost_usd": estimate_cost(
            spec, completion.input_tokens, completion.output_tokens),
        "provider_model_version": completion.provider_model_version,
        "finish_reason": completion.finish_reason,
        "token_counts_estimated": bool(
            completion.raw_meta.get("input_tokens_estimated")
            or completion.raw_meta.get("output_tokens_estimated")),
        "raw_response": completion.text,
        "structured_output_valid": scored["production_validator_pass"],
        "metrics": scored,
    })
    return record


def main():
    ap = argparse.ArgumentParser(description="Run the Dermasutra LLM benchmark")
    ap.add_argument("--models", default="", help="comma-separated model keys")
    ap.add_argument("--cases", default="", help="comma-separated case ids")
    ap.add_argument("--skip-cases", default="")
    ap.add_argument("--repeats", type=int, default=1,
                    help="repetitions per case, for the repeatability metric")
    ap.add_argument("--repeat-cases", default="",
                    help="only these case ids get the extra repetitions")
    ap.add_argument("--prompt-version", default="skin_summary_v1")
    ap.add_argument("--out", default="runs.jsonl")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="append, and skip any (model, case, repetition) the "
                         "output file already holds a non-failed record for. "
                         "A saturated free tier can make a full pass take "
                         "hours; this lets it be continued rather than "
                         "restarted, without re-paying for what landed.")
    ap.add_argument("--include-disabled", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="seconds between calls, to stay inside a free-tier RPM")
    ap.add_argument("--dry-run", action="store_true",
                    help="assemble prompts and report sizes without calling anything")
    args = ap.parse_args()

    loaded_env = load_env()
    config = load_config()
    defaults = config.get("defaults") or {}

    wanted_models = [m.strip() for m in args.models.split(",") if m.strip()]
    specs = []
    for spec in config["models"]:
        if wanted_models:
            if spec["key"] not in wanted_models:
                continue
        elif not spec.get("enabled") and not args.include_disabled:
            continue
        if not credentials_present(spec):
            print("SKIP %-22s %s is not set" % (spec["key"], spec.get("api_key_env")))
            continue
        merged = dict(defaults)
        merged.update(spec)
        specs.append(merged)

    only = {c.strip() for c in args.cases.split(",") if c.strip()}
    skip = {c.strip() for c in args.skip_cases.split(",") if c.strip()}
    cases = load_cases(only or None, skip or None)
    gold = load_gold()
    prompt_template = load_prompt(args.prompt_version)

    repeat_only = {c.strip() for c in args.repeat_cases.split(",") if c.strip()}

    print("env vars loaded from .env: %s" % (", ".join(loaded_env) or "none"))
    print("production input builder: %s" % ("yes" if USING_PRODUCTION_BUILDER else "NO"))
    print("models: %s" % ", ".join(s["key"] for s in specs))
    print("cases: %d   gold summaries available: %d" % (len(cases), len(gold)))

    if args.dry_run:
        for case in cases:
            prompt, user_data = build_prompt(prompt_template, case)
            print("  %s  prompt=%6d chars  user_data=%5d chars" % (
                case["case_id"], len(prompt), len(user_data)))
        return

    os.makedirs(RESULTS_DIR, exist_ok=True)
    # --out is relative to results/, but "results/runs_x.jsonl" is the obvious
    # thing to type and used to produce results/results/runs_x.jsonl - a
    # FileNotFoundError on the first write, after the first call was already
    # paid for. Accept either spelling.
    out_arg = args.out.replace("\\", "/")
    if out_arg.startswith("results/"):
        out_arg = out_arg[len("results/"):]
    out_path = os.path.join(RESULTS_DIR, out_arg)
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        raise SystemExit("--out directory does not exist: %s" % out_dir)
    mode = "a" if (args.append or args.resume) else "w"

    already = set()
    if args.resume and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("api_failure"):
                    continue
                already.add((record["model_key"], record["case_id"],
                             record.get("repeat_index", 0)))
        print("resume: %d call(s) already recorded, skipping those" % len(already))

    total = 0
    for spec in specs:
        for case in cases:
            reps = args.repeats if (not repeat_only or case["case_id"] in repeat_only) else 1
            for repeat_index in range(reps):
                if (spec["key"], case["case_id"], repeat_index) in already:
                    continue
                prompt, user_data = build_prompt(prompt_template, case)
                record = run_one(
                    spec, case, prompt, user_data, defaults, repeat_index,
                    gold.get(case["case_id"]), args.prompt_version,
                )
                with open(out_path, mode, encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                mode = "a"
                total += 1

                status = "FAIL " + (record["api_failure_kind"] or "") \
                    if record["api_failure"] else (
                        "valid" if record["structured_output_valid"] else "invalid")
                m = record["metrics"]
                print(
                    "%-22s %-4s r%d  %-14s  %5.1fs  in=%-6s out=%-6s "
                    "sec=%2d/11 ev=%.2f unsup=%2d safe=%.2f"
                    % (
                        spec["key"], case["case_id"], repeat_index, status,
                        record["latency_s"] or 0.0,
                        record["input_tokens"], record["output_tokens"],
                        m["sections_present"], m["evidence_completeness"],
                        m["unsupported_inference_count"], m["safety_score"],
                    ),
                    flush=True,
                )
                if args.sleep:
                    time.sleep(args.sleep)

    print("\n%d records -> %s" % (total, out_path))


if __name__ == "__main__":
    main()
