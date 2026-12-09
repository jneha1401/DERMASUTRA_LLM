"""Typed contracts for everything the pipeline passes around and emits.

These are the schemas section 15 of the master prompt asks for. The report model
is the contract the dashboard reads, so changing a field name here changes the
page: keep `web/js/app.js` in step.

Coordinate conventions, stated once and enforced by the field names:

* ``NormalizedPoint`` / ``BoundingBox`` are fractions of the **source view's own
  frame**, origin top-left, x to the right, y down. They are not pixels and not
  mesh coordinates.
* Landmark arrays are the 468-point face mesh in the same normalized space.
* Nothing in a report carries a filesystem path. ``image_ref`` is an opaque
  handle or ``None``.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
Fraction = Annotated[float, Field(ge=0.0, le=1.0)]


class Strict(BaseModel):
    """Reject unknown fields, so a renamed field fails loudly instead of vanishing."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------- enums


class ViewId(str, Enum):
    FRONT = "front"
    LEFT_PROFILE = "left_profile"
    RIGHT_PROFILE = "right_profile"


class CheckResult(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class ViewQualityStatus(str, Enum):
    USABLE = "usable"
    DEGRADED = "degraded"
    UNUSABLE = "unusable"


class OverallQualityStatus(str, Enum):
    USABLE = "usable"
    USABLE_WITH_LIMITATIONS = "usable_with_limitations"
    UNUSABLE = "unusable"


class FindingType(str, Enum):
    VISUAL_MORPHOLOGY = "visual_morphology"
    POSSIBLE_CONDITION = "possible_condition"


class Distribution(str, Enum):
    LOCALIZED = "localized"
    DIFFUSE = "diffuse"


class FindingStatus(str, Enum):
    """How much weight the report puts behind a finding."""

    TENTATIVE = "tentative"
    LOW_CONFIDENCE = "low_confidence"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNABLE_TO_ASSESS = "unable_to_assess"


class EvidenceSource(str, Enum):
    IMAGE = "image"
    IMAGE_AND_QUESTIONNAIRE = "image+questionnaire"


class SeverityLabel(str, Enum):
    NOT_ASSESSED = "not_assessed"
    MINIMAL = "minimal"
    MILD = "mild"
    MODERATE = "moderate"
    MARKED = "marked"


class DataStatus(str, Enum):
    SAMPLE = "sample"
    MODEL_OUTPUT = "model_output"


# ------------------------------------------------------------------ geometry


class BoundingBox(Strict):
    """[x0, y0, x1, y1] as fractions of the source view's frame."""

    view_id: ViewId
    box: tuple[Fraction, Fraction, Fraction, Fraction]


class PoseEstimate(Strict):
    """Approximate head pose from landmark geometry. Degrees, not a calibrated solve."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float


# ------------------------------------------------------------------- quality


class ViewQuality(Strict):
    status: ViewQualityStatus
    checks: dict[str, CheckResult]
    messages: list[str] = Field(default_factory=list)
    #: Raw measurements behind the checks, for debugging and for tuning thresholds.
    measurements: dict[str, float] = Field(default_factory=dict)


class ViewRecord(Strict):
    view_id: ViewId
    label: str
    present: bool
    image_ref: str | None = None
    landmarks_found: bool = False
    pose_estimate: PoseEstimate | None = None
    quality: ViewQuality


class OverallQuality(Strict):
    status: OverallQualityStatus
    blocking_issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------ findings


class Confidences(Strict):
    """Reported separately on purpose. Never averaged into one number.

    These are raw pipeline scores. Nothing here is a calibrated probability, and
    the dashboard says so wherever it shows them.
    """

    detection: Confidence | None = None
    segmentation: Confidence | None = None
    classification: Confidence | None = None
    localization: Confidence | None = None
    cross_view: Confidence | None = None
    projection: Confidence | None = None


class SeverityEstimate(Strict):
    scale_id: str
    label: SeverityLabel
    basis: list[str] = Field(default_factory=list)


class Differential(Strict):
    ontology_id: str
    note: str


class Finding(Strict):
    finding_id: str
    ontology_id: str
    display_name: str
    finding_type: FindingType
    category_id: str
    morphology_id: str | None = None
    possible_condition_ids: list[str] = Field(default_factory=list)
    anatomical_region_id: str
    subregion_id: str | None = None
    source_views: list[ViewId] = Field(default_factory=list)
    distribution: Distribution
    count: int | None = None
    area_fraction: Fraction | None = None
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    segmentation_reference: str | None = None
    confidences: Confidences
    severity: SeverityEstimate
    status: FindingStatus
    evidence_source: EvidenceSource
    questionnaire_support: list[str] = Field(default_factory=list)
    differentials: list[Differential] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


# ------------------------------------------------------- questionnaire context


class MappedAnswer(Strict):
    field: str
    value: str | int | float | bool | list[str]
    relevance: str


class MissingAnswer(Strict):
    field: str
    reason: str


class QuestionnaireContext(Strict):
    source: str = "existing_questionnaire"
    source_note: str
    completed: bool
    respondent_label: str | None = None
    mapped: list[MappedAnswer] = Field(default_factory=list)
    missing: list[MissingAnswer] = Field(default_factory=list)


# ------------------------------------------------------------------- the rest


class LLMInterpretation(Strict):
    used: bool = False
    model: str | None = None
    summary: str | None = None
    note: str


class PipelineInfo(Strict):
    face_landmarker: str | None = None
    detector: str | None = None
    segmenter: str | None = None
    note: str


class UnassessedSubregion(Strict):
    subregion_id: str
    reason: str


class EscalationFlag(Strict):
    code: str
    message: str


class Report(Strict):
    schema_: Literal["dermasutra.skin_analysis_report"] = Field(
        default="dermasutra.skin_analysis_report", alias="schema"
    )
    report_version: str
    ontology_version: str
    region_map_version: str
    data_status: DataStatus
    data_status_note: str
    coordinate_space: Literal["normalized_view"] = "normalized_view"
    coordinate_space_note: str
    assessment_date: date
    subject_ref: str
    pipeline: PipelineInfo
    views: list[ViewRecord]
    image_quality_overall: OverallQuality
    llm_interpretation: LLMInterpretation
    questionnaire_context: QuestionnaireContext
    findings: list[Finding]
    unassessed_subregions: list[UnassessedSubregion] = Field(default_factory=list)
    escalation_flags: list[EscalationFlag] = Field(default_factory=list)
    disclaimer: str

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize with the field names the dashboard reads."""
        return self.model_dump_json(indent=indent, by_alias=True)


# ---------------------------------------------- intermediate, not in the report


class Observation(Strict):
    """One thing one detector saw in one view, before cross-view fusion.

    Findings are built from these. Kept separate so fusion has something to merge
    and so a single-view observation can never silently become a confirmed one.
    """

    view_id: ViewId
    ontology_id: str
    subregion_id: str
    distribution: Distribution
    count: int | None = None
    area_fraction: Fraction | None = None
    boxes: list[tuple[Fraction, Fraction, Fraction, Fraction]] = Field(default_factory=list)
    detection_confidence: Confidence | None = None
    segmentation_confidence: Confidence | None = None
    classification_confidence: Confidence | None = None
    localization_confidence: Confidence | None = None
    #: Detector-specific numbers that feed the severity scale and the basis strings.
    measures: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
