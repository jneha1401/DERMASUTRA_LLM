"""The report contract, and the ontology it has to agree with.

These tests exist because the dashboard trusts the report completely. A label
the ontology does not define, or a field the page does not read, shows up here
rather than as an empty panel in the browser.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from pipeline.detect import _label_blob
from pipeline.ontology import load_ontology
from pipeline.paths import ONTOLOGY_JSON, REGIONS_JSON
from pipeline.regions import load_region_map
from pipeline.report import DIFFERENTIALS, _possible_conditions
from pipeline.schemas import (
    Confidences,
    Distribution,
    EvidenceSource,
    Finding,
    FindingStatus,
    FindingType,
    Report,
    SeverityEstimate,
    SeverityLabel,
)


def test_every_label_a_detector_can_emit_is_in_the_ontology():
    ontology = load_ontology()
    emitted = {
        _label_blob(kind, diameter, contrast, subregion)[0]
        for kind in ("dark", "red")
        for diameter in (0.005, 0.03)
        for contrast in (4.0, 12.0)
        for subregion in ("nasal_tip", "left_central_cheek")
    }
    emitted |= {
        "diffuse_erythema", "uneven_pigmentation", "surface_scaling",
        "sebum_shine", "periorbital_hyperpigmentation", "acne_vulgaris_pattern",
    }
    for ontology_id in emitted:
        assert ontology_id in ontology.entries, f"{ontology_id} is emitted but not defined"


def test_every_differential_and_linked_condition_resolves():
    ontology = load_ontology()
    for source, pairs in DIFFERENTIALS.items():
        assert source in ontology.entries, f"{source} has differentials but is not an entry"
        for target, note in pairs:
            assert target in ontology.entries, f"{source} points at unknown {target}"
            assert note.strip()
    for ontology_id in ontology.entries:
        for linked in _possible_conditions(ontology_id, ontology):
            assert ontology.entries[linked].entry_type == "possible_condition"


def test_every_severity_scale_an_entry_names_exists_and_is_unvalidated():
    ontology = load_ontology()
    for entry in ontology.entries.values():
        scale = ontology.scale(entry.severity_scale_id)
        # Nothing in this prototype may claim to be a validated clinical grade.
        assert scale.validated is False
        assert scale.limitations.strip(), f"{scale.id} has no stated limitations"


def test_the_pipeline_never_claims_elevation_based_labels():
    """Pustules and nodules need elevation, which RGB photographs do not carry."""
    forbidden = {"pustule_like", "nodule_like", "atrophic_scar_like", "hypertrophic_scar_like"}
    emitted = {
        _label_blob(kind, diameter, contrast, subregion)[0]
        for kind in ("dark", "red")
        for diameter in (0.004, 0.01, 0.02, 0.04)
        for contrast in (3.5, 6.0, 20.0)
        for subregion in ("nasal_tip", "left_central_cheek", "central_forehead", "left_jawline")
    }
    assert not (emitted & forbidden)


def test_region_map_and_ontology_regions_agree():
    region_map = load_region_map()
    known = {r[0] for r in region_map.regions}
    ontology_raw = json.loads(ONTOLOGY_JSON.read_text(encoding="utf-8"))
    for entry in ontology_raw["entries"]:
        for region_id in entry.get("relevant_regions", []):
            assert region_id in known, f"{entry['id']} names unknown region {region_id}"


def test_shared_files_are_the_ones_the_dashboard_reads():
    """Both sides must load the same two files, or the versions will drift."""
    assert REGIONS_JSON.parent.name == "data"
    assert REGIONS_JSON.parent.parent.name == "web"
    assert ONTOLOGY_JSON.parent == REGIONS_JSON.parent


def _finding(**overrides) -> Finding:
    base = dict(
        finding_id="F001",
        ontology_id="papule_like",
        display_name="Papule-like lesion",
        finding_type=FindingType.VISUAL_MORPHOLOGY,
        category_id="acne",
        anatomical_region_id="cheeks",
        subregion_id="left_central_cheek",
        distribution=Distribution.LOCALIZED,
        confidences=Confidences(detection=0.7),
        severity=SeverityEstimate(scale_id="acne_lesion_count_v0", label=SeverityLabel.MILD),
        status=FindingStatus.TENTATIVE,
        evidence_source=EvidenceSource.IMAGE,
    )
    return Finding(**(base | overrides))


def test_confidences_stay_separate_and_optional():
    confidences = Confidences(detection=0.8, cross_view=None)
    dumped = confidences.model_dump()
    assert dumped["cross_view"] is None
    assert set(dumped) == {
        "detection", "segmentation", "classification", "localization", "cross_view", "projection",
    }


def test_a_confidence_outside_zero_to_one_is_rejected():
    with pytest.raises(ValidationError):
        Confidences(detection=1.4)


def test_unknown_fields_are_rejected_rather_than_ignored():
    with pytest.raises(ValidationError):
        _finding(overall_score=0.9)


def test_report_serializes_with_the_key_the_dashboard_reads():
    from datetime import date

    from pipeline.schemas import (
        CheckResult,
        DataStatus,
        LLMInterpretation,
        OverallQuality,
        OverallQualityStatus,
        PipelineInfo,
        QuestionnaireContext,
        ViewId,
        ViewQuality,
        ViewQualityStatus,
        ViewRecord,
    )

    report = Report(
        report_version="1.0.0",
        ontology_version="0.1.0",
        region_map_version="0.1.0",
        data_status=DataStatus.MODEL_OUTPUT,
        data_status_note="note",
        coordinate_space_note="note",
        assessment_date=date(2026, 11, 29),
        subject_ref="anonymous",
        pipeline=PipelineInfo(note="note"),
        views=[
            ViewRecord(
                view_id=ViewId.FRONT, label="Frontal", present=True,
                quality=ViewQuality(
                    status=ViewQualityStatus.USABLE, checks={"sharpness": CheckResult.PASS}
                ),
            )
        ],
        image_quality_overall=OverallQuality(status=OverallQualityStatus.USABLE),
        llm_interpretation=LLMInterpretation(note="not used"),
        questionnaire_context=QuestionnaireContext(source_note="note", completed=False),
        findings=[_finding()],
        disclaimer="not a diagnosis",
    )
    payload = json.loads(report.to_json())
    assert payload["schema"] == "dermasutra.skin_analysis_report"
    assert payload["coordinate_space"] == "normalized_view"
    assert payload["findings"][0]["confidences"]["segmentation"] is None
    assert payload["assessment_date"] == "2026-11-29"
    # Round-trips: what the page reads, the pipeline can read back.
    assert Report.model_validate(payload).findings[0].finding_id == "F001"


def test_no_report_field_leaks_a_filesystem_path():
    from pipeline.schemas import ViewRecord

    fields = ViewRecord.model_fields
    assert "image_ref" in fields
    assert fields["image_ref"].default is None
