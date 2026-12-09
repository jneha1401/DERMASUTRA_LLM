"""Severity, finding status, and the assembled report."""

from __future__ import annotations

from pipeline.fusion import FusedFinding
from pipeline.ontology import load_ontology
from pipeline.questionnaire import adapt
from pipeline.regions import load_region_map
from pipeline.report import build_findings, escalation_flags, overall_quality, unassessed
from pipeline.schemas import (
    CheckResult,
    Distribution,
    EvidenceSource,
    FindingStatus,
    SeverityLabel,
    ViewId,
    ViewQuality,
    ViewQualityStatus,
    ViewRecord,
)
from pipeline.severity import estimate


def fused(**overrides) -> FusedFinding:
    base = dict(
        ontology_id="papule_like",
        subregion_id="left_central_cheek",
        distribution=Distribution.LOCALIZED,
        source_views=[ViewId.FRONT, ViewId.LEFT_PROFILE],
        count=4,
        area_fraction=None,
        boxes=[],
        detection=0.7,
        segmentation=0.6,
        classification=0.5,
        localization=0.9,
        cross_view=0.8,
    )
    return FusedFinding(**(base | overrides))


def view(view_id: str, status: ViewQualityStatus, present: bool = True, messages=()) -> ViewRecord:
    return ViewRecord(
        view_id=ViewId(view_id),
        label=view_id.replace("_", " ").title(),
        present=present,
        quality=ViewQuality(
            status=status, checks={"sharpness": CheckResult.PASS}, messages=list(messages)
        ),
    )


# --------------------------------------------------------------------- severity


def test_acne_severity_rises_with_lesion_count():
    ontology = load_ontology()
    labels = [
        estimate(fused(count=n), ontology, affected_subregions=1, total_inflammatory=n).label
        for n in (1, 4, 8, 20)
    ]
    assert labels == [
        SeverityLabel.MINIMAL, SeverityLabel.MILD, SeverityLabel.MODERATE, SeverityLabel.MARKED,
    ]


def test_wide_distribution_lifts_a_mild_count():
    ontology = load_ontology()
    narrow = estimate(fused(count=4), ontology, affected_subregions=1, total_inflammatory=4)
    wide = estimate(fused(count=4), ontology, affected_subregions=5, total_inflammatory=20)
    assert narrow.label is SeverityLabel.MILD
    assert wide.label is SeverityLabel.MODERATE


def test_low_contrast_pigmentation_is_stepped_down_with_the_reason_recorded():
    ontology = load_ontology()
    strong = fused(
        ontology_id="post_inflammatory_hyperpigmentation",
        distribution=Distribution.DIFFUSE, count=None, area_fraction=0.4,
    )
    strong.measures = {"mean_contrast": 9.0}
    weak = fused(
        ontology_id="post_inflammatory_hyperpigmentation",
        distribution=Distribution.DIFFUSE, count=None, area_fraction=0.4,
    )
    weak.measures = {"mean_contrast": 2.0}

    high = estimate(strong, ontology, affected_subregions=1, total_inflammatory=0)
    low = estimate(weak, ontology, affected_subregions=1, total_inflammatory=0)
    assert high.label is SeverityLabel.MODERATE
    assert low.label is SeverityLabel.MILD
    assert any("stepped down" in line for line in low.basis)


def test_every_severity_estimate_states_what_it_rests_on():
    ontology = load_ontology()
    result = estimate(fused(count=6), ontology, affected_subregions=2, total_inflammatory=6)
    assert result.basis
    assert result.scale_id == "acne_lesion_count_v0"


def test_findings_with_no_defensible_scale_say_not_assessed():
    ontology = load_ontology()
    shine = fused(
        ontology_id="sebum_shine", distribution=Distribution.DIFFUSE, count=None, area_fraction=0.5
    )
    result = estimate(shine, ontology, affected_subregions=0, total_inflammatory=0)
    assert result.label is SeverityLabel.NOT_ASSESSED
    assert result.scale_id == "not_applicable"


# ----------------------------------------------------------------------- status


def build(items, quality=None, answers=None, impaired=None):
    return build_findings(
        items,
        load_ontology(),
        load_region_map(),
        adapt(answers),
        quality or {"front": ViewQualityStatus.USABLE, "left_profile": ViewQualityStatus.USABLE},
        impaired or set(),
    )


def test_a_solid_two_view_finding_is_tentative_not_certain():
    findings = build([fused()])
    assert findings[0].status is FindingStatus.TENTATIVE


def test_weak_detection_is_reported_as_low_confidence_not_dropped():
    findings = build([fused(detection=0.2)])
    assert len(findings) == 1
    assert findings[0].status is FindingStatus.LOW_CONFIDENCE


def test_a_confounder_note_makes_a_finding_unassessable():
    item = fused()
    item.notes = ["Strong shadows were flagged in this view."]
    findings = build([item])
    assert findings[0].status is FindingStatus.UNABLE_TO_ASSESS


def test_disagreeing_views_are_recorded_in_the_limitations():
    item = fused(source_views=[ViewId.FRONT], cross_view=0.25)
    item.silent_views = [ViewId.LEFT_PROFILE]
    findings = build([item])
    assert findings[0].status is FindingStatus.LOW_CONFIDENCE
    assert any("did not show it" in line for line in findings[0].limitations)


def test_a_single_view_finding_says_it_has_no_confirmation():
    findings = build([fused(source_views=[ViewId.FRONT], cross_view=None)])
    assert any("no cross-view confirmation" in line for line in findings[0].limitations)


def test_every_finding_carries_its_ontology_limitations():
    findings = build([fused()])
    entry = load_ontology().entry("papule_like")
    assert entry.limitations in findings[0].limitations


def test_a_degraded_view_adds_a_caveat_but_does_not_demote_on_its_own():
    """Compression, a shadow or a wrong angle degrade a view without making the
    lesion any less there. Demoting every finding for those would make the whole
    report low-confidence on ordinary phone photographs, which says nothing."""
    findings = build(
        [fused(source_views=[ViewId.FRONT])],
        quality={"front": ViewQualityStatus.DEGRADED},
    )
    assert findings[0].status is FindingStatus.TENTATIVE
    assert any("degraded" in line.lower() for line in findings[0].limitations)


def test_an_out_of_focus_view_does_demote_the_findings_it_produced():
    findings = build(
        [fused(source_views=[ViewId.FRONT])],
        quality={"front": ViewQualityStatus.DEGRADED},
        impaired={"front"},
    )
    assert findings[0].status is FindingStatus.LOW_CONFIDENCE
    assert any("out of focus" in line for line in findings[0].limitations)


# ---------------------------------------------------------------- the pattern


def test_the_acne_pattern_needs_comedones_and_more_than_one_region():
    only_inflammatory = build([fused(subregion_id="left_central_cheek")])
    assert not any(f.ontology_id == "acne_vulgaris_pattern" for f in only_inflammatory)

    one_region = build([
        fused(subregion_id="left_central_cheek"),
        fused(ontology_id="open_comedone_like", subregion_id="left_upper_cheek"),
    ])
    assert not any(f.ontology_id == "acne_vulgaris_pattern" for f in one_region)

    two_regions = build([
        fused(subregion_id="left_central_cheek"),
        fused(ontology_id="open_comedone_like", subregion_id="central_forehead"),
    ])
    pattern = [f for f in two_regions if f.ontology_id == "acne_vulgaris_pattern"]
    assert len(pattern) == 1
    assert pattern[0].subregion_id is None          # a pattern has no single location
    assert pattern[0].confidences.detection is None  # it was never "detected"
    assert pattern[0].confidences.classification is not None


def test_questionnaire_context_marks_the_evidence_source(answers):
    plain = build([fused()])
    with_answers = build([fused()], answers=answers)
    assert plain[0].evidence_source is EvidenceSource.IMAGE
    assert with_answers[0].evidence_source is EvidenceSource.IMAGE_AND_QUESTIONNAIRE
    assert with_answers[0].questionnaire_support


# ------------------------------------------------------------------- the report


def test_a_missing_view_is_a_blocking_issue():
    quality = overall_quality([
        view("front", ViewQualityStatus.USABLE),
        view("left_profile", ViewQualityStatus.USABLE, present=False),
    ])
    assert quality.blocking_issues
    assert quality.status.value == "usable_with_limitations"


def test_all_views_unusable_makes_the_whole_report_unusable():
    quality = overall_quality([view("front", ViewQualityStatus.UNUSABLE, messages=["No face."])])
    assert quality.status.value == "unusable"


def test_subregions_no_usable_view_covered_are_listed_with_a_reason():
    records = [view("front", ViewQualityStatus.USABLE)]
    missing = unassessed(load_region_map(), {"central_forehead": {"front"}}, records)
    ids = {u.subregion_id for u in missing}
    assert "central_forehead" not in ids
    assert "left_facial_side" in ids
    assert all(u.reason for u in missing)
    assert any(u.subregion_id == "neck" for u in missing)


def test_escalation_flags_are_only_raised_from_what_was_measured():
    assert escalation_flags([]) == []
    findings = build([fused(count=30)])
    flags = escalation_flags(findings)
    assert [f.code for f in flags] == ["marked_severity"]
    assert "not a diagnosis" in flags[0].message
