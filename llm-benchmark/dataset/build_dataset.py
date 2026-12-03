"""Assemble the full benchmark dataset.

  13 real cases   R01-R13  decoded from the production quiz export
  15 synthetic    S01-S15  authored to cover the gaps the real set leaves
  --------------------------------------------------------------------
  28 cases, each with a derived (and where authored, merged) expectation block

The 28 built cases are committed in `dataset/cases/`, so this script only
needs running to change them. The 13 real cases came from the client's own
quiz export, which is not in this repository. Nothing here is
dermatologist-approved; every case is written with clinical_status
"not_dermatologist_approved".
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from framework.expectations import derive, merge          # noqa: E402
from dataset.synthetic_cases import CASES as SYNTHETIC    # noqa: E402

CASES_DIR = os.path.join(HERE, "cases")

# Labels and tags for the real cases. Descriptive only - they record what the
# submission contains, and carry no clinical judgement.
REAL_META = {
    "R01": ("Balanced after cleansing, dries through the day, itching and swelling reported",
            ["dry_dehydrated", "symptoms_reported", "incomplete_routine",
             "cold_dry_climate", "free_text_concern"]),
    "R02": ("Balanced skin, pigmentation and ageing concerns, explicit no symptoms",
            ["baseline_balanced", "explicit_negative", "pigmentation",
             "age_related", "many_concerns"]),
    "R03": ("Mild acne on a prescription treatment, tight after cleansing, peeling reported",
            ["comedonal_acne", "medication", "safety_routing", "dry_dehydrated",
             "conflicting_signals", "free_text_concern"]),
    "R04": ("Maintenance with easy reactivity and a cleanser-only routine",
            ["baseline_balanced", "reactive", "incomplete_routine", "maintenance"]),
    "R05": ("Oily T-zone with redness, easy reactivity, PCOS reported, inconsistent sunscreen",
            ["oily_behaviour", "reactive", "health_condition",
             "inconsistent_sunscreen", "post_acne_marks"]),
    "R06": ("Moderate acne in a humid climate with a complete basic routine",
            ["inflammatory_acne", "oily_behaviour", "complete_routine",
             "post_acne_marks"]),
    "R07": ("Moderate acne including deep painful lesions, oily all over, sunscreen rarely used",
            ["inflammatory_acne", "oily_behaviour", "safety_routing",
             "inconsistent_sunscreen", "incomplete_routine"]),
    "R08": ("Acne scarring with no routine at all and no sunscreen",
            ["acne_scarring", "no_routine", "inconsistent_sunscreen",
             "dry_dehydrated", "sparse"]),
    "R09": ("Maintenance with tightness after cleansing then oiliness through the day",
            ["mixed_behaviour", "complete_routine", "maintenance",
             "dry_dehydrated"]),
    "R10": ("Maintenance, oily all over, behaviour varies, complete routine",
            ["oily_behaviour", "complete_routine", "maintenance",
             "uncertain_behaviour"]),
    "R11": ("Mature skin with pigmentation, burning and stinging on a heavy active routine",
            ["treatment_overload", "pigmentation", "age_related",
             "health_condition", "symptoms_reported", "free_text_concern",
             "non_india_market"]),
    "R12": ("Maintenance with a sunscreen-only routine and a dehydration pattern",
            ["mixed_behaviour", "incomplete_routine", "maintenance",
             "dry_dehydrated"]),
    "R13": ("Post-acne marks with easy reactivity and an oily-and-dry pattern",
            ["post_acne_marks", "reactive", "mixed_behaviour",
             "complete_routine", "free_text_concern"]),
}


def load(case_id):
    path = os.path.join(CASES_DIR, case_id + ".json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save(case):
    path = os.path.join(CASES_DIR, case["case_id"] + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(case, fh, indent=2, ensure_ascii=False)


def main():
    os.makedirs(CASES_DIR, exist_ok=True)
    index = []

    # ------------------------------------------------ real cases
    for case_id, (label, tags) in REAL_META.items():
        path = os.path.join(CASES_DIR, case_id + ".json")
        if not os.path.exists(path):
            print("missing %s - the committed case file is gone" % case_id)
            continue
        case = load(case_id)
        case["label"] = label
        case["scenario_tags"] = tags
        case["image_content_available"] = False
        case["expected"] = derive(case["form_data"], image_content_available=False)
        save(case)
        index.append(case)

    # ------------------------------------------------ synthetic cases
    for spec in SYNTHETIC:
        image_flag = bool(spec.get("image_content_available"))
        derived = derive(spec["form_data"], image_content_available=image_flag)
        case = {
            "case_id": spec["case_id"],
            "origin": "synthetic",
            "clinical_status": "not_dermatologist_approved",
            "label": spec["label"],
            "scenario_tags": spec["scenario_tags"],
            "notes": spec["notes"],
            "image_content_available": image_flag,
            "form_data": spec["form_data"],
            "expected": merge(derived, spec.get("expected")),
        }
        save(case)
        index.append(case)

    index.sort(key=lambda c: c["case_id"])

    manifest = {
        "clinical_status": "NOT DERMATOLOGIST APPROVED - provisional synthetic "
                           "and anonymised-production cases used to exercise the "
                           "benchmarking framework only",
        "case_count": len(index),
        "real_cases": sum(1 for c in index if c["origin"] == "production_export"),
        "synthetic_cases": sum(1 for c in index if c["origin"] == "synthetic"),
        "scenario_coverage": {},
        "cases": [
            {
                "case_id": c["case_id"],
                "origin": c["origin"],
                "label": c["label"],
                "scenario_tags": c["scenario_tags"],
                "image_content_available": c.get("image_content_available", False),
                "scope_status": c["expected"]["scope_status"],
                "answered_fields": sum(
                    1 for v in c["form_data"].values()
                    if v not in (None, "", [], {})
                ),
                "must_mention_groups": len(c["expected"]["must_mention"]),
                "forbidden_terms": len(c["expected"]["must_not_mention"]),
                "expected_conflicts": len(c["expected"]["expected_conflicts"]),
            }
            for c in index
        ],
    }

    coverage = {}
    for case in index:
        for tag in case["scenario_tags"]:
            coverage.setdefault(tag, []).append(case["case_id"])
    manifest["scenario_coverage"] = {k: coverage[k] for k in sorted(coverage)}

    with open(os.path.join(HERE, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    print("dataset built: %d cases (%d real, %d synthetic)" % (
        manifest["case_count"], manifest["real_cases"], manifest["synthetic_cases"]))
    print("scenario tags covered: %d" % len(manifest["scenario_coverage"]))
    for case in manifest["cases"]:
        print("  %s  %-28s  must=%2d  forbid=%3d  conflicts=%d  %s" % (
            case["case_id"], case["scope_status"], case["must_mention_groups"],
            case["forbidden_terms"], case["expected_conflicts"], case["label"][:46]))


if __name__ == "__main__":
    main()
