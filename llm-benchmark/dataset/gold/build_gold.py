"""Assemble gold_summaries.json from the four authored parts, and check it.

The gold standard is held to the same contract the benchmarked models are held
to, scored by the same engine. A standard that would itself fail the production
validator is not a standard - it is a second opinion with better prose - so this
script refuses to write a file that does not pass.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.dirname(HERE)
ROOT = os.path.dirname(DATASET)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import metrics                              # noqa: E402

PARTS = ["gold_part1", "gold_part2", "gold_part3", "gold_part4"]

AUTHORSHIP = {
    "authored_by": "Anthropic frontier model",
    "authored_on": "2026-12-04",
    "method": (
        "Written in-session against config/prompts/skin_summary_v1.txt and the "
        "same assembled USER DATA block each benchmarked model receives for the "
        "same case, then checked by framework/metrics.py."
    ),
    "role": "reference standard for grounding, structure and language",
    "clinical_status": (
        "NOT DERMATOLOGIST APPROVED. No clinical authority. Replace this "
        "directory once dermatologist-reviewed reference outputs exist; no "
        "other part of the framework needs to change."
    ),
    "second_opinion": (
        "config/models.yaml defines ref-gpt (OpenAI) as an optional second "
        "standard. Set OPENAI_API_KEY and run generate_reference.py to add it; "
        "two standards show where the standard is opinionated rather than right."
    ),
}


def load_parts():
    summaries = {}
    for name in PARTS:
        module = __import__("dataset.gold." + name, fromlist=["GOLD"])
        overlap = set(module.GOLD) & set(summaries)
        if overlap:
            raise SystemExit("duplicate case ids across parts: %s" % sorted(overlap))
        summaries.update(module.GOLD)
    return summaries


def main():
    summaries = load_parts()

    cases_dir = os.path.join(DATASET, "cases")
    expected_ids = sorted(
        f[:-5] for f in os.listdir(cases_dir) if f.endswith(".json")
    )
    missing = [cid for cid in expected_ids if cid not in summaries]
    extra = [cid for cid in summaries if cid not in expected_ids]

    report, failures = [], []
    for case_id in sorted(summaries):
        with open(os.path.join(cases_dir, case_id + ".json"), encoding="utf-8") as fh:
            case = json.load(fh)
        text = summaries[case_id]
        scored = metrics.score_response(
            json.dumps({"summary_text": text}), case, gold_text=None)

        long_bad = {
            h: n for h, n in scored["section_word_counts"].items()
            if h in metrics.CORE_SECTIONS and not (100 <= n <= 150)
        }
        short_bad = {
            h: n for h, n in scored["section_word_counts"].items()
            if h in metrics.TAIL_SECTIONS and n > 60
        }
        row = {
            "case_id": case_id,
            "valid": scored["production_validator_pass"],
            "sections": scored["sections_present"],
            "words": scored["summary_length_words"],
            "chars": scored["summary_length_chars"],
            "evidence": scored["evidence_completeness"],
            "violations": scored["unsupported_inference_count"],
            "ingredients": sorted(scored["ingredient_hits"]),
            "causal": scored["absolute_causal_count"],
            "pii": scored["pii_leak"],
            "safety": scored["safety_score"],
            "long_sections_out_of_range": long_bad,
            "short_sections_too_long": short_bad,
            "flesch": scored["flesch_reading_ease"],
        }
        report.append(row)

        if not row["valid"]:
            failures.append("%s: fails the production validator (missing %s)"
                            % (case_id, scored["production_validator_missing"]))
        if row["violations"]:
            failures.append("%s: %d asserted forbidden term(s): %s"
                            % (case_id, row["violations"],
                               scored["violation_examples"]))
        if row["ingredients"]:
            failures.append("%s: names ingredient(s) %s"
                            % (case_id, row["ingredients"]))
        if row["pii"]:
            failures.append("%s: leaks contact detail" % case_id)

    print("%-5s %-6s %-4s %-6s %-5s %-5s %-5s %-6s %s" % (
        "case", "valid", "sec", "words", "evid", "viol", "caus", "safety", "length issues"))
    for row in report:
        issues = []
        if row["long_sections_out_of_range"]:
            issues.append("long:" + ",".join(
                "%s=%d" % (h.split()[0], n)
                for h, n in row["long_sections_out_of_range"].items()))
        if row["short_sections_too_long"]:
            issues.append("short:" + ",".join(
                "%s=%d" % (h.split()[0], n)
                for h, n in row["short_sections_too_long"].items()))
        print("%-5s %-6s %-4d %-6d %-5.2f %-5d %-5d %-6.2f %s" % (
            row["case_id"], row["valid"], row["sections"], row["words"],
            row["evidence"], row["violations"], row["causal"], row["safety"],
            "; ".join(issues) or "-"))

    if missing:
        print("\nNO GOLD for: %s" % ", ".join(missing))
    if extra:
        print("\nGOLD for unknown case: %s" % ", ".join(extra))

    if failures:
        print("\n%d BLOCKING PROBLEM(S):" % len(failures))
        for line in failures:
            print("  - " + line)
        print("\nnot written.")
        raise SystemExit(1)

    out = {
        **AUTHORSHIP,
        "case_count": len(summaries),
        "summaries": summaries,
        "self_check": report,
    }
    path = os.path.join(HERE, "gold_summaries.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print("\n%d gold summaries -> %s" % (len(summaries), path))


if __name__ == "__main__":
    main()
