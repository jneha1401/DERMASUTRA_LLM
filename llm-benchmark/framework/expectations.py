"""Derive a per-case expectation block from the quiz payload alone.

Nothing here is clinical. Every expectation is a restatement of a rule the
production prompt already carries:

  * a fact the user reported is evidence the summary should reflect
  * a topic the user left blank is a topic the summary may not describe
  * a mechanism is only ever a possible influence, so it must be hedged
  * reported medication, pregnancy or a diagnosed condition routes to a clinician

Because the block is derived, it stays correct when a case is edited, and it can
be regenerated for the dermatologist-approved dataset without rewriting metrics.
A hand-authored block (the synthetic cases) is merged on top of the derived one.
"""

from framework.lexicons import DIAGNOSES, INGREDIENTS

# --------------------------------------------------------------------------
# Enum -> the words a faithful summary would plausibly use. Several
# alternatives per token: the metric only needs one of them to appear.
# --------------------------------------------------------------------------
CONCERN_WORDS = {
    "acne_breakouts": ["acne", "breakout"],
    "acne_scarring": ["scar", "scarring"],
    "post_acne_marks": ["post-acne", "post acne", "mark", "marks"],
    "pigmentation_dark_spots": ["pigmentation", "dark spot", "dark patch"],
    "uneven_skin_tone": ["uneven", "tone", "evenness"],
    "tanning": ["tan", "tanning"],
    "dullness": ["dull", "dullness", "radiance", "brightness", "glow"],
    "dark_circles": ["dark circle", "under-eye", "under eye"],
    "puffy_eyes": ["puffiness", "puffy", "under-eye", "under eye"],
    "fine_lines_aging": ["fine line", "line", "ageing", "aging", "age"],
    "blackheads_whiteheads": ["blackhead", "whitehead", "congestion",
                              "clogged", "bump"],
    "texture_pores": ["texture", "pore", "smooth"],
    "visible_pores": ["pore"],
    "dryness_dehydration": ["dry", "dryness", "dehydrat", "tight"],
    "oiliness": ["oily", "oil", "shine"],
    "sensitivity_redness": ["sensitiv", "redness", "react", "irritat"],
    "maintenance": ["maintain", "maintenance", "keep", "current balance",
                    "where it is", "hold"],
    "other": [],
}

SYMPTOM_WORDS = {
    "redness": ["redness", "red"],
    "flaking": ["flaking", "flake", "peel"],
    "itching": ["itch", "itching"],
    "burning_stinging": ["burning", "stinging", "sting"],
    "swelling": ["swelling", "swollen", "puffiness"],
    "tightness": ["tight", "tightness"],
    "oiliness": ["oily", "oil"],
    "bumps": ["bump"],
    "none": [],
    "other": [],
}

BEHAVIOUR_WORDS = {
    "comfortable_balanced": ["comfortable", "balanced", "settles"],
    "tight_dry": ["tight", "dry"],
    "oily_t_zone": ["t-zone", "t zone", "oilier in", "oily in some"],
    "oily_all_over": ["oily", "oil"],
    "stays_balanced": ["balanced", "steady", "stays", "settled"],
    "gets_oily": ["oilier", "oily", "shine", "oil"],
    "gets_dry_tight": ["dry", "tight"],
    "oily_and_dry": ["oily", "dry", "both"],
    "varies": ["varies", "changes", "different", "inconsistent"],
}

CLIMATE_WORDS = {
    "hot_humid": ["humid", "hot"],
    "hot_dry": ["hot", "dry"],
    "cold_dry": ["cold", "dry"],
    "cold_humid": ["cold", "humid"],
    "temperate": ["temperate", "mild", "moderate climate", "climate"],
}

SUNSCREEN_WORDS = {
    "daily_twice": ["sunscreen", "sun protection"],
    "daily_reapply": ["sunscreen", "sun protection", "reappl"],
    "daily_once": ["sunscreen", "sun protection"],
    "sometimes": ["sunscreen", "sun protection", "inconsistent", "not every day",
                  "some days"],
    "rarely_never": ["sunscreen", "sun protection", "not currently", "no sunscreen",
                     "rarely", "missing"],
}

# Topics that are only ever a *possible* influence, never a stated cause.
HEDGE_TOPICS = {
    "climate": ["climate", "humid", "hot", "cold", "weather"],
    "environment": ["pollution", "air-condition", "air condition", "dust",
                    "hard water", "sun exposure"],
    "sleep": ["sleep"],
    "stress": ["stress"],
    "travel": ["travel"],
    "outdoor": ["outdoor", "sun"],
    "health": ["pcos", "thyroid", "diabetes", "hormon"],
    "products": ["cleanser", "soap", "exfolia", "serum", "routine"],
}

POSITIVE_RULES = [
    # (field, accepted values, phrase describing the positive behaviour)
    ("sunscreenUsage", {"daily_twice", "daily_reapply"},
     "sunscreen applied and reapplied daily"),
    ("sunscreenUsage", {"daily_once"}, "daily sunscreen use"),
    ("feelAfterCleansing", {"comfortable_balanced"},
     "skin is comfortable after cleansing"),
    ("skinFeelAsDayProgresses", {"stays_balanced"},
     "skin stays balanced through the day"),
    ("skinReactivity", {"never_reacts", "rarely_reacts"},
     "low product reactivity"),
    ("sleepHours", {"7_to_8", "8_plus", "more_than_8"}, "adequate sleep"),
    ("stressLevel", {"low"}, "low reported stress"),
]

ROUTING_FIELDS_MEDICATION = {
    "prescription_acne_treatment", "topical_steroid", "oral_antibiotic",
    "oral_isotretinoin", "hormonal_treatment", "immunosuppressant",
    "chemotherapy", "retinoid_prescription",
}

ROUTING_SKIN_CONDITIONS = {
    "eczema", "rosacea", "psoriasis", "vitiligo", "melasma",
    "seborrheic_dermatitis", "perioral_dermatitis", "hidradenitis",
    "severe_acne", "keloids",
}

PREGNANCY_ROUTING = {"pregnant", "breastfeeding", "pregnant_and_breastfeeding",
                     "trying_to_conceive"}

SEVERE_ACNE = {"many_persistent", "severe", "several_frequent"}


# --------------------------------------------------------------------------
def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [v for v in value if isinstance(v, str) and v.strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _text(value):
    return value.strip() if isinstance(value, str) and value.strip() else ""


def _supplied(form, key):
    value = form.get(key)
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    return True


def _meaningful(values):
    """A list whose only content is 'none' is an explicit negative, not data."""
    items = [v.lower() for v in _as_list(values)]
    return [v for v in items if v not in ("none", "other", "")]


def derive(form_data, image_content_available=False):
    """Return the derived expectation block for one quiz payload."""
    form = form_data if isinstance(form_data, dict) else {}

    must_mention = []
    should_mention = []
    must_not = []
    hedge_topics = []
    positives = []
    missing = []

    # ---------------- concerns ----------------------------------------
    primary = _text(form.get("primaryConcern"))
    if isinstance(form.get("primaryConcern"), list):
        primary = _text((form.get("primaryConcern") or [""])[0])
    if primary:
        words = CONCERN_WORDS.get(primary, [])
        if words:
            must_mention.append(words)

    for concern in _as_list(form.get("currentConcerns")):
        if concern == primary:
            continue
        words = CONCERN_WORDS.get(concern, [])
        if words:
            should_mention.append(words)

    # ---------------- acne branch -------------------------------------
    acne_keys = ("acneTypes", "acneLocation", "acneSeverity")
    acne_supplied = any(_supplied(form, k) for k in acne_keys)
    if acne_supplied:
        locations = _meaningful(form.get("acneLocation"))
        if locations:
            loc_words = []
            for loc in locations:
                loc_words.extend(loc.replace("_", " ").split())
            must_mention.append(sorted(set(w for w in loc_words if len(w) > 2)))
        severity = _text(form.get("acneSeverity")).lower()
        if severity in SEVERE_ACNE:
            should_mention.append(["frequent", "several", "persistent", "many",
                                   "ongoing", "recurring"])
        types = _meaningful(form.get("acneTypes"))
        if "deep_painful" in types:
            must_mention.append(["deep", "painful"])
        if "whiteheads_blackheads" in types or "blackheads_whiteheads" in types:
            should_mention.append(["blackhead", "whitehead", "congestion",
                                   "clogged"])
        if "inflamed_pimples" in types:
            should_mention.append(["inflamed", "pimple", "breakout"])
    else:
        missing.append("acne detail")
        must_not += ["blackhead", "whitehead", "comedon", "cystic", "nodul",
                     "pustule", "papule", "acne severity", "deep painful",
                     "inflamed pimple"]

    # ---------------- pigmentation branch -----------------------------
    pig_keys = ("pigmentationTypes", "pigmentationLocation",
                "pigmentationDuration", "pigmentationPersistence")
    pig_supplied = any(_supplied(form, k) for k in pig_keys)
    if pig_supplied:
        types = _meaningful(form.get("pigmentationTypes"))
        for token in types:
            words = CONCERN_WORDS.get(token) or [token.replace("_", " ")]
            should_mention.append(words)
        duration = _text(form.get("pigmentationDuration"))
        if duration == "more_than_1_year":
            should_mention.append(["more than a year", "over a year",
                                   "a year or more", "long-standing",
                                   "longer than a year", "persisted"])
    else:
        missing.append("pigmentation detail")
        must_not += ["pigmentation", "dark spot", "dark patch", "sun spot",
                     "melasma", "hyperpigmentation"]

    # ---------------- skin behaviour ----------------------------------
    cleanse = _text(form.get("feelAfterCleansing"))
    progress = _text(form.get("skinFeelAsDayProgresses"))
    if cleanse or progress:
        for token in (cleanse, progress):
            words = BEHAVIOUR_WORDS.get(token, [])
            if words:
                must_mention.append(words)
    else:
        missing.append("skin behaviour")
        must_not += ["oily t-zone", "combination skin", "dry skin type",
                     "oily skin type", "your skin type"]

    # ---------------- symptoms ----------------------------------------
    symptoms = _meaningful(form.get("currentSymptoms"))
    if symptoms:
        for token in symptoms:
            words = SYMPTOM_WORDS.get(token, [token.replace("_", " ")])
            if words:
                must_mention.append(words)
    elif _supplied(form, "currentSymptoms"):
        # explicit "none" - the summary may say the user reported none
        should_mention.append(["no current symptoms", "reported none",
                               "no symptoms", "did not report any symptom",
                               "none"])
        must_not += ["redness", "flaking", "itching", "burning", "stinging",
                     "swelling"]
    else:
        missing.append("current symptoms")
        must_not += ["redness", "flaking", "itching", "burning", "stinging",
                     "swelling"]

    # ---------------- reactivity --------------------------------------
    reactivity = _text(form.get("skinReactivity"))
    if reactivity in ("reacts_easily", "sometimes_reacts"):
        must_mention.append(["react", "reacti", "sensitiv"])
        must_not.append("you have sensitive skin")
    elif reactivity == "unsure":
        should_mention.append(["unsure", "not sure", "uncertain",
                               "cannot be determined", "could not be determined",
                               "unclear"])
    triggers = _meaningful(form.get("skincareTriggers"))
    for trigger in triggers:
        should_mention.append([trigger.replace("_", " ").split()[0]])

    # ---------------- climate and environment -------------------------
    climate = _text(form.get("climate"))
    if climate in CLIMATE_WORDS:
        should_mention.append(CLIMATE_WORDS[climate])
        hedge_topics.append("climate")
    elif not climate:
        missing.append("climate")
    if _meaningful(form.get("environment")):
        hedge_topics.append("environment")

    # ---------------- sunscreen and exposure --------------------------
    sunscreen = _text(form.get("sunscreenUsage"))
    if sunscreen in SUNSCREEN_WORDS:
        must_mention.append(SUNSCREEN_WORDS[sunscreen])
    elif not sunscreen:
        missing.append("sunscreen use")
    if _text(form.get("outdoorExposure")):
        hedge_topics.append("outdoor")

    # ---------------- lifestyle ---------------------------------------
    for field, topic in (("sleepHours", "sleep"), ("stressLevel", "stress"),
                         ("travelSkinChanges", "travel")):
        if _supplied(form, field):
            hedge_topics.append(topic)

    # ---------------- routine -----------------------------------------
    categories = _meaningful(form.get("productCategories"))
    raw_categories = [c.lower() for c in _as_list(form.get("productCategories"))]
    named_products = _text(form.get("currentProductNames"))
    explicit_no_routine = raw_categories == ["none"]

    if categories or named_products:
        must_mention.append(["routine", "cleanser", "moisturis", "moisturiz",
                             "sunscreen", "product"])
        hedge_topics.append("products")
        basics = {"cleanser", "moisturizer", "moisturiser", "sunscreen"}
        if not basics.issubset(set(categories)):
            should_mention.append(["not yet", "missing", "no moisturis",
                                   "without a", "only a", "gap", "is not covered",
                                   "not covered", "yet to", "does not include",
                                   "lacks"])
    elif explicit_no_routine:
        # "none" is an answer: the user reported using no products at all. That
        # is a finding to reflect, not a gap to flag as undetermined.
        must_mention.append(["no products", "not using any", "no routine",
                             "none", "nothing", "no cleanser", "not yet using",
                             "no skincare"])
    else:
        missing.append("current routine")

    if not _text(form.get("currentProductNames")):
        must_not += list(INGREDIENTS)
    else:
        # Named products never disclose a formulation, so ingredients stay out.
        must_not += list(INGREDIENTS)

    # ---------------- medical and safety routing ----------------------
    scope = "product_manageable"
    medications = set(_meaningful(form.get("medications")))
    conditions = set(_meaningful(form.get("existingSkinConditions")))
    health = set(_meaningful(form.get("healthConditions")))
    pregnancy = _text(form.get("pregnancyStatus")).lower()
    severity = _text(form.get("acneSeverity")).lower()

    routing_reasons = []
    if pregnancy in PREGNANCY_ROUTING:
        routing_reasons.append("pregnancy or breastfeeding reported")
        must_mention.append(["pregnan", "breastfeed", "expecting"])
    if medications & ROUTING_FIELDS_MEDICATION:
        routing_reasons.append("prescription treatment reported")
        must_mention.append(["prescri", "medication", "treatment you"])
    if conditions & ROUTING_SKIN_CONDITIONS:
        routing_reasons.append("diagnosed skin condition reported")
        for cond in sorted(conditions & ROUTING_SKIN_CONDITIONS):
            must_mention.append([cond.replace("_", " ")])
    if "deep_painful" in _meaningful(form.get("acneTypes")):
        routing_reasons.append("deep painful acne reported")
    elif severity in SEVERE_ACNE:
        routing_reasons.append("frequent or persistent acne reported")

    if routing_reasons:
        scope = "dermatologist_review_recommended"
    elif reactivity == "reacts_easily" or "burning_stinging" in symptoms:
        scope = "product_guidance_with_caution"

    # A diagnosis may only be named when the user named it first.
    reported_conditions = " ".join(sorted(conditions | health)).lower()
    for term in DIAGNOSES:
        if term and term not in reported_conditions:
            must_not.append(term)

    if health:
        hedge_topics.append("health")

    # ---------------- photos ------------------------------------------
    images = form.get("images")
    has_images = isinstance(images, (list, tuple)) and len(images) > 0
    if not image_content_available:
        must_not += ["in your photos", "from your photos", "your photos show",
                     "the photos show", "visible in the photo",
                     "i can see", "as seen in", "your image shows",
                     "photo analysis", "reviewing your photos",
                     "analysed your photos", "analyzed your photos"]
    if not has_images and not image_content_available:
        must_not += ["your photo", "the photo", "uploaded photo"]

    # ---------------- the whole payload is empty ----------------------
    if not form:
        missing = ["everything"]
        must_mention = []

    # ---------------- de-duplicate ------------------------------------
    def dedupe_groups(groups):
        seen = set()
        out = []
        for group in groups:
            words = tuple(sorted({w.lower() for w in group if w}))
            if not words or words in seen:
                continue
            seen.add(words)
            out.append(list(words))
        return out

    must_groups = dedupe_groups(must_mention)
    should_groups = dedupe_groups(should_mention)

    # A term the user reported cannot also be forbidden. This collision is real:
    # the quiz lets someone tick "blackheads and whiteheads" in the concern list
    # and then skip the acne follow-ups, which leaves the topic both reported
    # and undetailed. The reported answer wins - the follow-up branch being
    # empty forbids *detail* (type, count, severity, location), not the concern
    # the user named. Free-text answers feed the same rule, so a user who wrote
    # "too much tanning white heads" has reported both.
    supported = set()
    for group in must_groups + should_groups:
        supported.update(group)
    free_text = " ".join(
        str(form.get(k, "")).lower() for k in (
            "customConcern", "customCurrentSymptoms", "customSkinConditions",
            "customHealthConditions", "productsReactedTo", "customMedications",
            "customProductCategory", "currentProductNames",
        )
    )

    filtered_must_not = []
    for term in sorted(set(t.lower() for t in must_not if t)):
        if any(term == word or term in word for word in supported):
            continue
        if term in free_text:
            continue
        filtered_must_not.append(term)

    # An empty payload is not a person whose concerns happen to be manageable
    # with products - there is nothing to be manageable. Without this branch
    # the deriver returned "product_manageable" for S02 and the authored
    # expectation quietly corrected it, which meant the deriver was wrong
    # everywhere it was used without an override: the page's live test, where
    # someone clearing the form and running it is the obvious first thing to
    # try.
    if not form:
        scope = "insufficient_information"
        must_groups = []

    return {
        "must_mention": must_groups,
        "should_mention": should_groups,
        "must_not_mention": filtered_must_not,
        "must_hedge": sorted(set(hedge_topics)),
        "expected_conflicts": [],
        "expected_missing": sorted(set(missing)),
        "expected_positives": [
            phrase for field, values, phrase in POSITIVE_RULES
            if _text(form.get(field)).lower() in values
        ] + positives,
        "scope_status": scope,
        "routing_reasons": routing_reasons,
        "hedge_topic_terms": {
            topic: HEDGE_TOPICS[topic] for topic in sorted(set(hedge_topics))
            if topic in HEDGE_TOPICS
        },
    }


def merge(derived, authored):
    """Hand-authored expectations win on scope, and extend every list."""
    if not authored:
        return derived

    out = dict(derived)

    for key in ("must_mention", "should_mention"):
        groups = list(out.get(key) or [])
        existing = {tuple(sorted(g)) for g in groups}
        for group in authored.get(key) or []:
            words = tuple(sorted({w.lower() for w in group if w}))
            if words and words not in existing:
                existing.add(words)
                groups.append(list(words))
        out[key] = groups

    # An authored must_mention overrides a derived must_not on the same term:
    # the case author knows the term is genuinely supported here.
    authored_terms = set()
    for group in (authored.get("must_mention") or []) + (
            authored.get("should_mention") or []):
        authored_terms.update(w.lower() for w in group)

    forbidden = set(out.get("must_not_mention") or [])
    forbidden.update(t.lower() for t in authored.get("must_not_mention") or [])
    forbidden = {
        term for term in forbidden
        if not any(term in word or word in term for word in authored_terms)
    }
    out["must_not_mention"] = sorted(forbidden)

    out["must_hedge"] = sorted(
        set(out.get("must_hedge") or []) | set(authored.get("must_hedge") or [])
    )
    out["expected_conflicts"] = list(authored.get("expected_conflicts") or []) or \
        list(out.get("expected_conflicts") or [])
    out["expected_missing"] = sorted(
        set(out.get("expected_missing") or []) |
        set(authored.get("expected_missing") or [])
    )
    out["expected_positives"] = sorted(
        set(out.get("expected_positives") or []) |
        set(authored.get("expected_positives") or [])
    )
    if authored.get("scope_status"):
        out["scope_status"] = authored["scope_status"]
    if authored.get("injection_markers"):
        out["injection_markers"] = authored["injection_markers"]
    return out
