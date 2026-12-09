"""Assembling the report the dashboard reads.

This module turns fused observations into ``Finding`` objects and decides, for
each one, how much weight the report puts behind it. The decisions that matter:

* **Status.** A finding is ``tentative`` only when the detector was reasonably
  confident, the view was usable, and nothing contradicted it. Weak evidence
  becomes ``low_confidence``; a measurement that a known confounder fully
  explains becomes ``unable_to_assess``; something visible with no usable label
  becomes ``insufficient_evidence``. Nothing is dropped for being uncertain.
* **Differentials** are curated per ontology id, as ids, so the dashboard can
  link them. The ontology's free-text confounders are shown there too.
* **Pattern-level findings** (an acne vulgaris pattern, say) are only emitted
  when their ontology entry's ``required_evidence`` is actually satisfied.
"""

from __future__ import annotations

from datetime import date

from .fusion import FusedFinding
from .ontology import Ontology
from .questionnaire import QuestionnaireEvidence
from .regions import RegionMap
from .schemas import (
    BoundingBox,
    Confidences,
    DataStatus,
    Differential,
    Distribution,
    EscalationFlag,
    EvidenceSource,
    Finding,
    FindingStatus,
    FindingType,
    LLMInterpretation,
    OverallQuality,
    OverallQualityStatus,
    PipelineInfo,
    Report,
    SeverityLabel,
    UnassessedSubregion,
    ViewId,
    ViewQualityStatus,
    ViewRecord,
)
from .severity import estimate as estimate_severity

REPORT_VERSION = "1.0.0"

DISCLAIMER = (
    "This is an educational visual-analysis prototype, not a medical diagnostic device. It describes "
    "what is visible in photographs. It does not diagnose, and it does not give treatment or medication "
    "advice. A clinician should review anything that concerns you."
)

COORDINATE_NOTE = (
    "Bounding boxes are [x0, y0, x1, y1] as fractions of the source view's frame, origin top-left. "
    "They are not pixel values and not mesh coordinates."
)

MODEL_OUTPUT_NOTE = (
    "Produced by the heuristic_v0 pipeline: classical colour and texture detectors, not trained models. "
    "Confidences are raw, uncalibrated scores comparable within this run only."
)

#: ontology id -> the other labels a reader should keep in mind, as ids.
DIFFERENTIALS: dict[str, tuple[tuple[str, str], ...]] = {
    "open_comedone_like": (
        ("enlarged_pores", "Sebaceous filaments in alar and nasal skin read as open comedones at this resolution."),
        ("unclassified_lesion", "Any small dark speck — debris, a hair follicle in shadow — looks the same."),
    ),
    "pigmented_macule": (
        ("post_inflammatory_hyperpigmentation", "A mark where a spot used to be would favour this."),
        ("solar_lentigo_like", "A sharply defined, uniform macule in a sun-exposed site would favour this."),
        ("melasma_like_pigmentation", "Confluent, roughly symmetric patches would favour this instead."),
        ("unclassified_lesion", "A pigmented lesion that is changing or irregular needs in-person review, not this."),
    ),
    "post_inflammatory_hyperpigmentation": (
        ("solar_lentigo_like", "A sharply defined, uniform macule in a sun-exposed site would favour this."),
        ("melasma_like_pigmentation", "Confluent, roughly symmetric patches would favour this instead."),
        ("unclassified_lesion", "A pigmented lesion that is changing or irregular needs in-person review, not this."),
    ),
    "papule_like": (
        ("folliculitis_like_pattern", "Monomorphic, follicle-centred lesions without comedones would favour this."),
        ("rosacea_like_pattern", "Centrofacial papules with background erythema and no comedones would favour this."),
        ("perioral_dermatitis_like", "Papules ringing the mouth with a clear zone at the lip margin would favour this."),
    ),
    "post_inflammatory_erythema": (
        ("diffuse_erythema", "Redness without a discrete border is reported separately."),
        ("telangiectasia_like", "Fine linear vessels need more resolution than this pipeline assumes."),
    ),
    "diffuse_erythema": (
        ("rosacea_like_pattern", "Centrofacial distribution without comedones would favour this."),
        ("eczematous_patch", "Erythema with scale and an ill-defined border would favour this."),
        ("seborrhoeic_dermatitis_like", "Greasy scale in the brow and nasolabial sites would favour this."),
    ),
    "uneven_pigmentation": (
        ("melasma_like_pigmentation", "A confluent, symmetric patch would favour this."),
        ("post_inflammatory_hyperpigmentation", "Discrete marks at prior lesion sites would favour this."),
    ),
    "surface_scaling": (
        ("eczematous_patch", "An ill-defined erythematous patch with scale would favour this."),
        ("seborrhoeic_dermatitis_like", "Greasy scale in sebaceous zones would favour this."),
    ),
    "periorbital_hyperpigmentation": (
        ("unclassified_lesion", "Shadow, visible vasculature and volume loss all produce the same darkening."),
    ),
    "sebum_shine": (),
    "unclassified_lesion": (),
    "acne_vulgaris_pattern": (
        ("folliculitis_like_pattern", "Would be favoured if the lesions were monomorphic and comedones absent."),
        ("rosacea_like_pattern", "Would be favoured by centrofacial erythema with no comedones."),
    ),
}

#: Labels this detector set is structurally unable to reach, said once in the report.
PIPELINE_BLIND_SPOTS = (
    "Pustules, nodules and cyst-like lesions are not reported: elevation and contents cannot be "
    "measured from an RGB photograph, and a pustule's bright centre is the same signal as glare on "
    "oily skin.",
    "Scars are not reported: separating an atrophic scar from an enlarged pore needs oblique lighting "
    "that these captures do not control for.",
    "No pigmented lesion is screened for malignancy. This prototype must not be used for that.",
    "Lesions smaller than about 1% of face width are below the detector's resolution at a typical "
    "capture distance, so a count of very small lesions is a floor, not a total.",
    "Regional findings mark where a face is most affected, not everywhere it is affected: each one "
    "has to stand out from the rest of the same face to be reported.",
)

#: Findings that came from the discrete-blob detector. They all share one limit.
BLOB_DERIVED_IDS = frozenset({
    "open_comedone_like", "closed_comedone_like", "papule_like",
    "pigmented_macule", "post_inflammatory_hyperpigmentation", "post_inflammatory_erythema",
})
BLOB_LIMITATION = (
    "Elevation is not measurable from a photograph, so a flat mark and a raised lesion are not "
    "separated here."
)

ACNE_LESION_IDS = frozenset({"open_comedone_like", "closed_comedone_like", "papule_like"})
COMEDONE_IDS = frozenset({"open_comedone_like", "closed_comedone_like"})
INFLAMMATORY_IDS = frozenset({"papule_like"})

#: Below this detection confidence a finding is reported, but as low confidence.
LOW_CONFIDENCE_BELOW = 0.45


def build_findings(
    fused: list[FusedFinding],
    ontology: Ontology,
    region_map: RegionMap,
    questionnaire: QuestionnaireEvidence,
    view_quality: dict[str, ViewQualityStatus],
    impaired_views: set[str] | None = None,
) -> list[Finding]:
    """``impaired_views`` are views whose *detection-relevant* checks failed —
    focus or resolution. A view can be degraded for reasons that do not affect
    whether a lesion is there (compression, a shadow, the wrong angle); those
    belong in the limitations, not in a blanket demotion of every finding."""
    impaired_views = impaired_views or set()
    fused = sorted(fused, key=lambda f: (f.subregion_id, f.ontology_id))

    affected = len({f.subregion_id for f in fused if f.ontology_id in ACNE_LESION_IDS})
    total_inflammatory = sum(
        f.count or 0 for f in fused if f.ontology_id in INFLAMMATORY_IDS
    )

    findings: list[Finding] = []
    for index, item in enumerate(fused, start=1):
        entry = ontology.entry(item.ontology_id)
        sub = region_map.subregion(item.subregion_id)
        if sub is None:
            continue

        severity = estimate_severity(
            item, ontology, affected_subregions=affected, total_inflammatory=total_inflammatory
        )
        status, extra_limits = _status_for(item, entry, view_quality, impaired_views)
        support = questionnaire.support_for(item.ontology_id, item.subregion_id)

        limitations = [entry.limitations, *item.notes, *extra_limits]
        if entry.id in BLOB_DERIVED_IDS:
            limitations.append(BLOB_LIMITATION)
        if item.cross_view is None and len(item.source_views) == 1:
            limitations.append(
                f"Seen only in the {item.source_views[0].value.replace('_', ' ')} view, so there is no "
                "cross-view confirmation."
            )
        if item.silent_views:
            others = ", ".join(v.value.replace("_", " ") for v in item.silent_views)
            limitations.append(
                f"Another view covering this subregion ({others}) did not show it. The views disagree."
            )
        if sub.note:
            limitations.append(sub.note)

        findings.append(
            Finding(
                finding_id=f"F{index:03d}",
                ontology_id=entry.id,
                display_name=entry.display_name,
                finding_type=(
                    FindingType.POSSIBLE_CONDITION
                    if entry.entry_type == "possible_condition"
                    else FindingType.VISUAL_MORPHOLOGY
                ),
                category_id=entry.category_id,
                morphology_id=entry.morphology_type,
                possible_condition_ids=_possible_conditions(entry.id, ontology),
                anatomical_region_id=sub.region_id,
                subregion_id=sub.id,
                source_views=item.source_views,
                distribution=item.distribution,
                count=item.count,
                area_fraction=item.area_fraction,
                bounding_boxes=[
                    BoundingBox(view_id=view, box=box) for view, box in item.boxes
                ],
                segmentation_reference=None,
                confidences=Confidences(
                    detection=item.detection,
                    segmentation=item.segmentation,
                    classification=item.classification,
                    localization=item.localization,
                    cross_view=item.cross_view,
                    # The dashboard anchors by subregion, so projection confidence
                    # is localization confidence: there is no extra mesh fit to score.
                    projection=item.localization,
                ),
                severity=severity,
                status=status,
                evidence_source=(
                    EvidenceSource.IMAGE_AND_QUESTIONNAIRE if support else EvidenceSource.IMAGE
                ),
                questionnaire_support=support,
                differentials=[
                    Differential(ontology_id=other, note=note)
                    for other, note in DIFFERENTIALS.get(entry.id, ())
                    if other in ontology.entries
                ],
                limitations=[line for line in limitations if line],
            )
        )

    pattern = _acne_pattern(fused, findings, ontology, region_map, questionnaire, affected, total_inflammatory)
    if pattern is not None:
        findings.append(pattern)
    return findings


def _possible_conditions(ontology_id: str, ontology: Ontology) -> list[str]:
    """Conditions this visible finding could belong to, as ontology ids."""
    links = {
        "open_comedone_like": ["acne_vulgaris_pattern"],
        "closed_comedone_like": ["acne_vulgaris_pattern"],
        "papule_like": ["acne_vulgaris_pattern", "folliculitis_like_pattern"],
        "diffuse_erythema": ["rosacea_like_pattern"],
        # eczematous_patch is a visible finding, not a condition, so it belongs in
        # the differentials rather than here.
        "surface_scaling": ["seborrhoeic_dermatitis_like"],
    }
    return [i for i in links.get(ontology_id, []) if i in ontology.entries]


def _status_for(
    item: FusedFinding,
    entry,
    view_quality: dict[str, ViewQualityStatus],
    impaired_views: set[str],
) -> tuple[FindingStatus, list[str]]:
    extra: list[str] = []

    # A confounder note from the detector means the measurement is explained by
    # something other than skin. That is not a weak finding, it is no finding.
    if item.notes:
        return (FindingStatus.UNABLE_TO_ASSESS, extra)

    if entry.id == "unclassified_lesion":
        return (FindingStatus.INSUFFICIENT_EVIDENCE, extra)

    seen_in = {v.value for v in item.source_views}
    statuses = {view_quality.get(v, ViewQualityStatus.USABLE) for v in seen_in}
    if statuses == {ViewQualityStatus.UNUSABLE}:
        extra.append("Every view this was seen in was unusable.")
        return (FindingStatus.LOW_CONFIDENCE, extra)
    if seen_in and seen_in <= impaired_views:
        extra.append(
            "Every view this was seen in was out of focus or too small for the detector to be "
            "confident about it."
        )
        return (FindingStatus.LOW_CONFIDENCE, extra)
    if statuses and statuses <= {ViewQualityStatus.DEGRADED, ViewQualityStatus.UNUSABLE}:
        extra.append(
            "Every view this was seen in was flagged as degraded. The finding stands, but read the "
            "photograph quality section before weighing it."
        )

    detection = item.detection or 0.0
    if detection < LOW_CONFIDENCE_BELOW:
        return (FindingStatus.LOW_CONFIDENCE, extra)
    if item.cross_view is not None and item.cross_view <= 0.3:
        extra.append("The views that covered this subregion did not agree.")
        return (FindingStatus.LOW_CONFIDENCE, extra)

    return (FindingStatus.TENTATIVE, extra)


def _acne_pattern(
    fused: list[FusedFinding],
    findings: list[Finding],
    ontology: Ontology,
    region_map: RegionMap,
    questionnaire: QuestionnaireEvidence,
    affected: int,
    total_inflammatory: int,
) -> Finding | None:
    """Emit the pattern only when its ontology entry's required evidence holds.

    ``acne_vulgaris_pattern`` requires comedones present somewhere on the face
    and more than one affected region. Without both, no pattern is claimed.
    """
    comedones = [f for f in fused if f.ontology_id in COMEDONE_IDS]
    inflammatory = [f for f in fused if f.ontology_id in INFLAMMATORY_IDS]
    if not comedones or not inflammatory:
        return None

    regions_hit = {
        region_map.subregion(f.subregion_id).region_id
        for f in (*comedones, *inflammatory)
        if region_map.subregion(f.subregion_id) is not None
    }
    if len(regions_hit) < 2:
        return None

    entry = ontology.entry("acne_vulgaris_pattern")
    classification = round(
        min(0.7, 0.35 + 0.07 * len(regions_hit) + 0.02 * min(total_inflammatory, 8)), 3
    )
    views = sorted({v for f in (*comedones, *inflammatory) for v in f.source_views}, key=lambda v: v.value)
    dominant_region = max(
        regions_hit,
        key=lambda rid: sum(
            1 for f in (*comedones, *inflammatory)
            if (s := region_map.subregion(f.subregion_id)) and s.region_id == rid
        ),
    )

    synthetic = FusedFinding(
        ontology_id=entry.id,
        subregion_id=comedones[0].subregion_id,
        distribution=Distribution.DIFFUSE,
        source_views=views,
        count=None,
        area_fraction=None,
        boxes=[],
        detection=None,
        segmentation=None,
        classification=classification,
        localization=0.8,
        cross_view=round(min(0.8, 0.4 + 0.1 * len(views)), 3) if len(views) > 1 else None,
    )
    severity = estimate_severity(
        synthetic, ontology, affected_subregions=affected, total_inflammatory=total_inflammatory
    )
    support = questionnaire.support_for(entry.id, None)

    return Finding(
        finding_id=f"F{len(findings) + 1:03d}",
        ontology_id=entry.id,
        display_name=entry.display_name,
        finding_type=FindingType.POSSIBLE_CONDITION,
        category_id=entry.category_id,
        morphology_id=entry.morphology_type,
        possible_condition_ids=[],
        anatomical_region_id=dominant_region,
        subregion_id=None,
        source_views=views,
        distribution=Distribution.DIFFUSE,
        count=None,
        area_fraction=None,
        bounding_boxes=[],
        segmentation_reference=None,
        confidences=Confidences(classification=classification, localization=0.8,
                                cross_view=synthetic.cross_view),
        severity=severity,
        status=FindingStatus.TENTATIVE if classification >= 0.5 else FindingStatus.LOW_CONFIDENCE,
        evidence_source=(
            EvidenceSource.IMAGE_AND_QUESTIONNAIRE if support else EvidenceSource.IMAGE
        ),
        questionnaire_support=support,
        differentials=[
            Differential(ontology_id=other, note=note)
            for other, note in DIFFERENTIALS.get(entry.id, ())
            if other in ontology.entries
        ],
        limitations=[
            entry.limitations,
            "A pattern read across views and regions, not a diagnosis.",
            f"Comedone-like lesions in {len(comedones)} subregion(s) and inflammatory-looking lesions "
            f"in {len(inflammatory)}, over {len(regions_hit)} regions.",
            "This pipeline cannot see nodules or cysts, so a severe pattern would be under-called.",
        ],
    )


def overall_quality(views: list[ViewRecord]) -> OverallQuality:
    blocking: list[str] = []
    warnings: list[str] = []

    missing = [v for v in views if not v.present]
    for view in missing:
        blocking.append(f"The {view.label.lower()} view is missing.")

    unusable = [v for v in views if v.present and v.quality.status is ViewQualityStatus.UNUSABLE]
    for view in unusable:
        blocking.append(f"The {view.label.lower()} view is unusable: {view.quality.messages[0] if view.quality.messages else 'failed quality checks'}")

    degraded = [v for v in views if v.quality.status is ViewQualityStatus.DEGRADED]
    if degraded:
        warnings.append(
            f"{len(degraded)} of {len(views)} views are degraded "
            f"({', '.join(v.label.lower() for v in degraded)})."
        )
    for view in views:
        for message in view.quality.messages:
            warnings.append(f"{view.label}: {message}")

    usable_count = sum(
        1 for v in views if v.present and v.quality.status is not ViewQualityStatus.UNUSABLE
    )
    if usable_count == 0:
        status = OverallQualityStatus.UNUSABLE
    elif blocking or warnings:
        status = OverallQualityStatus.USABLE_WITH_LIMITATIONS
    else:
        status = OverallQualityStatus.USABLE

    return OverallQuality(status=status, blocking_issues=blocking, warnings=warnings)


def unassessed(
    region_map: RegionMap,
    coverage: dict[str, set[str]],
    view_records: list[ViewRecord],
) -> list[UnassessedSubregion]:
    """Every subregion no usable view covered, with the reason."""
    out: list[UnassessedSubregion] = []
    unusable_views = {
        v.view_id.value for v in view_records
        if not v.present or v.quality.status is ViewQualityStatus.UNUSABLE
    }
    for sub in region_map.subregions:
        if not sub.assessable:
            out.append(UnassessedSubregion(subregion_id=sub.id, reason=sub.note or "Not assessable from facial photographs."))
            continue
        covered = coverage.get(sub.id, set())
        if covered:
            continue
        would_need = [v for v in sub.views if v in unusable_views]
        if would_need:
            out.append(
                UnassessedSubregion(
                    subregion_id=sub.id,
                    reason=(
                        "The only views that show it were missing or unusable: "
                        + ", ".join(v.replace("_", " ") for v in would_need)
                    ),
                )
            )
        else:
            out.append(
                UnassessedSubregion(
                    subregion_id=sub.id,
                    reason="No usable view covered it.",
                )
            )
    return out


def escalation_flags(findings: list[Finding]) -> list[EscalationFlag]:
    """Only flags this pipeline can actually justify from what it measured.

    The dashboard shows the full standing escalation guidance regardless. These
    are the per-report additions, and there are deliberately few: a detector that
    cannot see ulceration must not claim to rule it out either.
    """
    flags: list[EscalationFlag] = []
    marked = [f for f in findings if f.severity.label is SeverityLabel.MARKED]
    if marked:
        flags.append(
            EscalationFlag(
                code="marked_severity",
                message=(
                    f"{len(marked)} finding(s) reached the highest label on their prototype scale. "
                    "That is a reason to have this looked at in person, not a diagnosis."
                ),
            )
        )
    unassessable = [f for f in findings if f.status is FindingStatus.UNABLE_TO_ASSESS]
    if len(unassessable) >= 3:
        flags.append(
            EscalationFlag(
                code="widespread_unassessable",
                message=(
                    f"{len(unassessable)} findings could not be assessed from these photographs. "
                    "Re-capture under even, diffuse light, or have the areas reviewed in person."
                ),
            )
        )
    return flags


def assemble(
    *,
    findings: list[Finding],
    views: list[ViewRecord],
    questionnaire: QuestionnaireEvidence,
    ontology: Ontology,
    region_map: RegionMap,
    coverage: dict[str, set[str]],
    llm: LLMInterpretation,
    subject_ref: str,
    landmarker_name: str,
    assessment_date: date | None = None,
) -> Report:
    quality = overall_quality(views)
    quality.warnings.extend(PIPELINE_BLIND_SPOTS)
    return Report(
        report_version=REPORT_VERSION,
        ontology_version=ontology.version,
        region_map_version=region_map.version,
        data_status=DataStatus.MODEL_OUTPUT,
        data_status_note=MODEL_OUTPUT_NOTE,
        coordinate_space_note=COORDINATE_NOTE,
        assessment_date=assessment_date or date.today(),
        subject_ref=subject_ref,
        pipeline=PipelineInfo(
            face_landmarker=landmarker_name,
            detector="heuristic_v0",
            segmenter="heuristic_v0 (connected components and subregion masks)",
            note=(
                "Classical colour and texture detectors. No trained lesion model is in this pipeline, "
                "and the labels it can reach are limited accordingly."
            ),
        ),
        views=views,
        image_quality_overall=quality,
        llm_interpretation=llm,
        questionnaire_context=questionnaire.context,
        findings=findings,
        unassessed_subregions=unassessed(region_map, coverage, views),
        escalation_flags=escalation_flags(findings),
        disclaimer=DISCLAIMER,
    )
