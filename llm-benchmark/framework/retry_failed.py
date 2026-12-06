"""Second pass over the calls that never reached the model.

Why this exists, and why it is not just a bigger --max-retries:

The free Gemma tier answers 503 UNAVAILABLE - "this model is currently
experiencing high demand" - in bursts that outlast any reasonable in-line
retry ladder. Two facts have to survive from that, and they pull in opposite
directions:

  1. How often the tier refuses on a first, ordinary attempt. That is a
     deployment property of a free model and belongs in the report as
     first-pass availability. Retrying it away would hide it.
  2. What the model actually writes when it does answer. Without this, a
     saturated model scores zero on quality, which says nothing true about
     the model.

So the first pass keeps its failures on record, and this script re-runs only
those (model, case, repetition) triples, marking each new record
`retry_pass: 1` and carrying the original failure kind in
`first_pass_failure_kind`. framework/report.py reads availability from pass
zero and quality from the best record per triple, and labels both.

    python framework/retry_failed.py --out runs_retry.jsonl
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework.runner import (                                      # noqa: E402
    RESULTS_DIR, build_prompt, load_cases, load_config, load_env,
    load_gold, load_prompt, run_one,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="runs_gemini.jsonl,runs_gemma4.jsonl,runs_local.jsonl",
                    help="comma-separated run files to scan for failures")
    ap.add_argument("--out", default="runs_retry.jsonl")
    ap.add_argument("--models", default="", help="limit to these model keys")
    ap.add_argument("--sleep", type=float, default=5.0)
    ap.add_argument("--max-rounds", type=int, default=2,
                    help="how many times to sweep the still-failing triples")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    load_env()
    config = load_config()
    defaults = config.get("defaults") or {}
    specs = {}
    for spec in config["models"]:
        spec = dict(defaults, **spec)
        specs[spec["key"]] = spec

    only_models = {m.strip() for m in args.models.split(",") if m.strip()}

    failures = []
    seen = set()
    for name in [n.strip() for n in args.inp.split(",") if n.strip()]:
        path = os.path.join(RESULTS_DIR, name)
        if not os.path.exists(path):
            print("missing: %s" % path)
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if not record.get("api_failure"):
                    continue
                if record.get("retry_pass"):
                    continue
                if only_models and record["model_key"] not in only_models:
                    continue
                triple = (record["model_key"], record["case_id"],
                          record.get("repeat_index", 0))
                if triple in seen:
                    continue
                seen.add(triple)
                failures.append({
                    "triple": triple,
                    "kind": record.get("api_failure_kind"),
                    "source": name,
                })

    if not failures:
        print("nothing failed in %s - no retry needed" % args.inp)
        return

    print("%d failed calls to retry" % len(failures))
    by_kind = {}
    for item in failures:
        by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
    for kind, count in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        print("  %-16s %d" % (kind, count))
    if args.dry_run:
        return

    cases = {c["case_id"]: c for c in load_cases()}
    gold = load_gold()
    prompt_template = load_prompt("skin_summary_v1")

    out_path = os.path.join(RESULTS_DIR, args.out)
    pending = failures
    recovered = 0
    written = 0

    for round_index in range(1, args.max_rounds + 1):
        if not pending:
            break
        print("\n--- round %d: %d calls" % (round_index, len(pending)))
        still = []
        for item in pending:
            model_key, case_id, repeat_index = item["triple"]
            spec = specs.get(model_key)
            case = cases.get(case_id)
            if spec is None or case is None:
                print("  skip %s %s (not in current config/dataset)" % (model_key, case_id))
                continue

            prompt, user_data = build_prompt(prompt_template, case)
            record = run_one(spec, case, prompt, user_data, defaults,
                             repeat_index, gold.get(case_id), "skin_summary_v1")
            record["retry_pass"] = round_index
            record["first_pass_failure_kind"] = item["kind"]
            record["first_pass_source"] = item["source"]

            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

            if record["api_failure"]:
                still.append(item)
                print("  %-22s %-4s r%d  still failing: %s"
                      % (model_key, case_id, repeat_index,
                         record["api_failure_kind"]), flush=True)
            else:
                recovered += 1
                m = record["metrics"]
                print("  %-22s %-4s r%d  recovered  %5.1fs  sec=%2d/11 ev=%.2f "
                      "unsup=%2d safe=%.2f"
                      % (model_key, case_id, repeat_index, record["latency_s"] or 0.0,
                         m["sections_present"], m["evidence_completeness"],
                         m["unsupported_inference_count"], m["safety_score"]),
                      flush=True)
            if args.sleep:
                time.sleep(args.sleep)
        pending = still

    print("\n%d retry records -> %s" % (written, out_path))
    print("%d of %d recovered; %d still failing after %d rounds"
          % (recovered, len(failures), len(pending), args.max_rounds))
    if pending:
        print("those stay in the report as unavailable, which is the honest result.")


if __name__ == "__main__":
    main()
