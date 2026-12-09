"""Adapter for the **existing** questionnaire.

The questionnaire is not this prototype's to change. Nothing here adds a
question, rewords one, or re-scores an answer: it reads the answer object the
existing quiz already produces (see ``skin-map-demo/web/sample_answers.json``
for its shape) and turns it into supporting context.

Two rules the rest of the pipeline relies on:

1. **Questionnaire evidence never touches classification.** No function here is
   called by ``detect`` or ``fusion``. It only annotates findings the images
   produced, so a user who says "acne" cannot make the detector see acne.
2. **Personal identifiers never enter a report.** Name, email, phone, referral
   source and free-text location are dropped here, not downstream.

Missing, skipped, null and unknown answers are all handled the same way: they
become entries in ``missing`` with the reason, rather than silently defaulting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .schemas import MappedAnswer, MissingAnswer, QuestionnaireContext

SOURCE_NOTE = (
    "Read-only. Field names are the existing questionnaire's own; no question was added, "
    "reworded or re-scored for this page."
)

#: Never copied into a report, whatever the questionnaire collected.
IDENTIFIERS = frozenset({
    "name", "email", "phoneNumber", "referralSource", "customReferralSource", "location",
})

#: field -> (why it is relevant to a visual assessment)
RELEVANCE: dict[str, str] = {
    "primaryConcern": "Names the concern the user came with. Does not confirm any visual finding.",
    "currentConcerns": "What the user is worried about. Compared against the detected findings, never substituted for them.",
    "acneTypes": "User-reported lesion types. Kept apart from the morphology the images support.",
    "acneLocation": "User-reported distribution. Compared against the detected distribution.",
    "acneSeverity": "User-reported severity, kept separate from the lesion-count estimate.",
    "currentSymptoms": "Symptoms cannot be seen in a photograph. Reported as context only.",
    "skinReactivity": "Raises irritant and contact reactions among the differentials.",
    "skincareTriggers": "Possible contributors to redness and scaling.",
    "productsReactedTo": "A past reaction, in the user's own words.",
    "feelAfterCleansing": "Context for surface shine and dryness observations.",
    "skinFeelAsDayProgresses": "Context for surface shine and dryness observations.",
    "sunscreenUsage": "Relevant to pigmentation persistence.",
    "outdoorExposure": "Relevant to sun-associated pigmentation.",
    "climate": "Context for sebum-related shine and dryness.",
    "environment": "Environmental context for irritation and dryness.",
    "existingSkinConditions": "A prior diagnosis, if any. Context, not confirmation.",
    "medications": "Some medications change the skin's appearance.",
    "healthConditions": "Context a clinician would want; not used to classify anything.",
    "pregnancyStatus": "Relevant to pigmentation patterns, and to what a clinician may advise.",
    "stressLevel": "User-reported context.",
    "sleepHours": "User-reported context.",
    "ageGroup": "Context for pigmentation and texture findings.",
}

#: Answers that mean "nothing to report" rather than "an answer".
EMPTY_VALUES = frozenset({"", "none", "not_sure", "unknown", "prefer_not_to_say"})

#: Questions the existing questionnaire does not ask, that a visual assessment
#: would benefit from. Listed as missing so the gap is visible instead of implied.
NOT_ASKED: tuple[tuple[str, str], ...] = (
    ("topicalSteroidUse", "not asked by the existing questionnaire; limits assessment of perioral patterns"),
    ("symptomDuration", "not asked; mark age and resolution cannot be estimated"),
    ("recentSunExposure", "not asked; recent exposure changes apparent pigmentation"),
)


@dataclass(frozen=True)
class QuestionnaireEvidence:
    """What the questionnaire can say about one ontology id, as display text."""

    context: QuestionnaireContext
    _by_field: dict[str, Any]

    def support_for(self, ontology_id: str, subregion_id: str | None) -> list[str]:
        """Human-readable context lines for a finding. Never changes the finding."""
        lines: list[str] = []
        answers = self._by_field

        def says(field: str, *values: str) -> bool:
            answer = answers.get(field)
            if answer is None:
                return False
            if isinstance(answer, list):
                return any(v in answer for v in values)
            return answer in values

        acne_like = ontology_id in {
            "open_comedone_like", "closed_comedone_like", "papule_like", "acne_vulgaris_pattern",
        }
        if acne_like:
            if says("primaryConcern", "acne_breakouts"):
                lines.append("primaryConcern is acne_breakouts")
            if answers.get("acneSeverity"):
                lines.append(f"acneSeverity reported as {answers['acneSeverity']}")
            located = _acne_location_matches(answers.get("acneLocation"), subregion_id)
            if located:
                lines.append(f"acneLocation includes {located}")

        if ontology_id == "post_inflammatory_hyperpigmentation":
            if says("currentConcerns", "post_acne_marks"):
                lines.append("currentConcerns includes post_acne_marks")
            if says("currentConcerns", "pigmentation_dark_spots"):
                lines.append("currentConcerns includes pigmentation_dark_spots")

        if ontology_id in {"diffuse_erythema", "post_inflammatory_erythema"}:
            if says("currentSymptoms", "redness"):
                lines.append("currentSymptoms includes redness")
            if says("skincareTriggers", "exfoliating_acids"):
                lines.append("skincareTriggers include exfoliating_acids")
            if says("skinReactivity", "reacts_easily"):
                lines.append("skinReactivity is reacts_easily")

        if ontology_id == "surface_scaling":
            if says("currentSymptoms", "flaking", "dryness"):
                lines.append("currentSymptoms includes flaking")
            if says("feelAfterCleansing", "tight_dry"):
                lines.append("feelAfterCleansing is tight_dry")

        if ontology_id == "sebum_shine":
            if says("feelAfterCleansing", "oily_t_zone"):
                lines.append("feelAfterCleansing is oily_t_zone")
            if says("climate", "hot_humid"):
                lines.append("climate is hot_humid")

        if ontology_id == "uneven_pigmentation" and says("sunscreenUsage", "never", "rarely"):
            lines.append("sunscreenUsage is low")

        return lines


#: Existing acneLocation values -> the subregion id prefixes they cover.
ACNE_LOCATION_MAP: dict[str, tuple[str, ...]] = {
    "forehead": ("upper_forehead", "central_forehead", "left_forehead", "right_forehead", "glabella"),
    "cheeks": (
        "left_upper_cheek", "left_central_cheek", "left_lower_cheek", "left_malar",
        "right_upper_cheek", "right_central_cheek", "right_lower_cheek", "right_malar",
    ),
    "jawline_chin": (
        "left_jawline", "right_jawline", "left_mandibular", "right_mandibular",
        "central_chin", "left_chin", "right_chin",
    ),
    "nose": (
        "nasal_bridge", "nasal_tip", "left_nasal_ala", "right_nasal_ala",
        "left_nasal_sidewall", "right_nasal_sidewall", "columella",
    ),
    "around_mouth": ("upper_lip_area", "lower_lip_area", "left_mouth_corner", "right_mouth_corner"),
}


def _acne_location_matches(reported: Any, subregion_id: str | None) -> str | None:
    if not reported or not subregion_id:
        return None
    values = reported if isinstance(reported, list) else [reported]
    for value in values:
        if subregion_id in ACNE_LOCATION_MAP.get(value, ()):
            return value
    return None


def adapt(answers: dict[str, Any] | None, *, respondent_label: str | None = None) -> QuestionnaireEvidence:
    """Turn the existing questionnaire's answer object into report context."""
    if not answers:
        return QuestionnaireEvidence(
            context=QuestionnaireContext(
                source_note=SOURCE_NOTE,
                completed=False,
                respondent_label=None,
                mapped=[],
                missing=[
                    MissingAnswer(field="(all)", reason="no questionnaire answers were supplied with this run"),
                    *(MissingAnswer(field=f, reason=r) for f, r in NOT_ASKED),
                ],
            ),
            _by_field={},
        )

    mapped: list[MappedAnswer] = []
    missing: list[MissingAnswer] = []
    kept: dict[str, Any] = {}

    for field, relevance in RELEVANCE.items():
        if field not in answers:
            missing.append(MissingAnswer(field=field, reason="not answered"))
            continue
        value = answers[field]
        if _is_empty(value):
            missing.append(MissingAnswer(field=field, reason=_empty_reason(value)))
            continue
        kept[field] = value
        mapped.append(MappedAnswer(field=field, value=_displayable(value), relevance=relevance))

    missing.extend(MissingAnswer(field=f, reason=r) for f, r in NOT_ASKED)

    dropped = sorted(set(answers) & IDENTIFIERS)
    if dropped:
        # Say that identifiers were dropped, without repeating any of them.
        missing.append(
            MissingAnswer(
                field=", ".join(dropped),
                reason="identifying answer, deliberately not carried into the report",
            )
        )

    return QuestionnaireEvidence(
        context=QuestionnaireContext(
            source_note=SOURCE_NOTE,
            completed=True,
            respondent_label=respondent_label,
            mapped=mapped,
            missing=missing,
        ),
        _by_field=kept,
    )


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in EMPTY_VALUES
    if isinstance(value, (list, tuple)):
        cleaned = [v for v in value if not _is_empty(v)]
        return not cleaned
    return False


def _empty_reason(value: Any) -> str:
    if value is None:
        return "answered null"
    if isinstance(value, (list, tuple)) and not value:
        return "answered with an empty list"
    return f"answered {value!r}; carries no information for a visual assessment"


def _displayable(value: Any) -> str | int | float | bool | list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
