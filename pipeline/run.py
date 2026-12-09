"""The pipeline, end to end.

    python -m pipeline.run --front f.jpg --left l.jpg --right r.jpg --out report.json

Order of work, which is also the order the master prompt's sections run in:

    load and validate  ->  landmarks and pose  ->  image quality
                       ->  per-view detection  ->  cross-view fusion
                       ->  severity            ->  questionnaire context
                       ->  optional summary    ->  report

A view that fails quality outright contributes no findings but still appears in
the report with its reasons, so the person is told what to re-take.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .detect import DETECTOR_VERSION, build_context, detect_all
from .fusion import fuse
from .imaging import ImageRejected, load_view
from .landmarks import FaceLandmarker, LandmarkerUnavailable, LandmarkResult
from .llm import DEFAULT_PROVIDER, PROVIDERS
from .ontology import load_ontology
from .paths import face_landmarker_task
from .questionnaire import adapt
from .quality import assess_view
from .regions import load_region_map
from .report import assemble, build_findings
from .schemas import (
    CheckResult,
    LLMInterpretation,
    Observation,
    PoseEstimate,
    ViewId,
    ViewQuality,
    ViewQualityStatus,
    ViewRecord,
)

VIEW_LABELS = {
    "front": "Frontal",
    "left_profile": "Left profile",
    "right_profile": "Right profile",
}


@dataclass
class ViewInput:
    view_id: str
    path: Path | None


def _missing_view(view_id: str, reason: str) -> ViewRecord:
    return ViewRecord(
        view_id=ViewId(view_id),
        label=VIEW_LABELS[view_id],
        present=False,
        landmarks_found=False,
        quality=ViewQuality(
            status=ViewQualityStatus.UNUSABLE,
            checks={"face_visibility": CheckResult.FAIL},
            messages=[reason],
        ),
    )


def analyse(
    views: list[ViewInput],
    *,
    answers: dict | None = None,
    respondent_label: str | None = None,
    subject_ref: str = "anonymous",
    use_llm: bool = False,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    assessment_date: date | None = None,
):
    region_map = load_region_map()
    ontology = load_ontology()
    questionnaire = adapt(answers, respondent_label=respondent_label)

    records: list[ViewRecord] = []
    observations: list[Observation] = []
    view_weights: dict[str, float] = {}
    coverage: dict[str, set[str]] = {}
    impaired: set[str] = set()

    landmarker: FaceLandmarker | None = None
    landmarker_name = f"mediapipe face_landmarker ({face_landmarker_task().name})"
    try:
        landmarker = FaceLandmarker()
    except LandmarkerUnavailable as error:
        print(str(error), file=sys.stderr)
        raise

    try:
        for view in views:
            if view.path is None:
                records.append(_missing_view(view.view_id, "No photograph was supplied for this view."))
                continue
            try:
                image = load_view(view.view_id, view.path)
            except ImageRejected as error:
                records.append(_missing_view(view.view_id, str(error)))
                continue

            found: LandmarkResult = landmarker.detect(image)
            outcome = assess_view(image, found)
            pose = (
                PoseEstimate(
                    yaw_deg=found.pose.yaw_deg,
                    pitch_deg=found.pose.pitch_deg,
                    roll_deg=found.pose.roll_deg,
                )
                if found.pose
                else None
            )
            records.append(
                ViewRecord(
                    view_id=ViewId(view.view_id),
                    label=VIEW_LABELS[view.view_id],
                    present=True,
                    image_ref=None,                 # never a filesystem path
                    landmarks_found=found.found,
                    pose_estimate=pose,
                    quality=outcome.quality,
                )
            )

            if not outcome.usable or not found.found:
                continue

            # A degraded view still contributes, with its confidences damped.
            quality_factor = 1.0 if outcome.quality.status is ViewQualityStatus.USABLE else 0.75
            view_weights[view.view_id] = quality_factor
            if any(
                outcome.quality.checks.get(name) is not CheckResult.PASS
                for name in ("sharpness", "resolution")
            ):
                impaired.add(view.view_id)
            for sub in region_map.for_view(view.view_id):
                coverage.setdefault(sub.id, set()).add(view.view_id)

            context = build_context(
                image,
                found.points,
                region_map,
                quality_factor=quality_factor,
                shadowed=outcome.quality.checks.get("strong_shadows") is not CheckResult.PASS,
            )
            observations.extend(detect_all(context))
    finally:
        if landmarker is not None:
            landmarker.close()

    fused = fuse(observations, view_weights, coverage)
    findings = build_findings(
        fused,
        ontology,
        region_map,
        questionnaire,
        {record.view_id.value: record.quality.status for record in records},
        impaired,
    )

    report = assemble(
        findings=findings,
        views=records,
        questionnaire=questionnaire,
        ontology=ontology,
        region_map=region_map,
        coverage=coverage,
        llm=LLMInterpretation(
            used=False, model=None, summary=None,
            note="Optional summarisation was not requested.",
        ),
        subject_ref=subject_ref,
        landmarker_name=landmarker_name,
        assessment_date=assessment_date,
    )

    if use_llm:
        from .llm import summarise

        report.llm_interpretation = summarise(
            report,
            provider=llm_provider or DEFAULT_PROVIDER,
            model=llm_model,
        )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pipeline.run",
        description="Analyse three facial photographs and write a skin-analysis report.",
    )
    parser.add_argument("--front", type=Path, help="Frontal photograph")
    parser.add_argument("--left", type=Path, help="Left profile photograph")
    parser.add_argument("--right", type=Path, help="Right profile photograph")
    parser.add_argument(
        "--answers", type=Path,
        help="JSON file holding the existing questionnaire's answer object (read-only)",
    )
    parser.add_argument("--subject-ref", default="anonymous", help="Opaque handle for this assessment")
    parser.add_argument("--out", type=Path, required=True, help="Where to write the report JSON")
    parser.add_argument("--llm", action="store_true", help="Also run the optional summary")
    parser.add_argument(
        "--llm-provider", choices=PROVIDERS, default=None,
        help=(
            "Where the optional summary runs. 'ollama' is local and sends nothing off the "
            "machine; 'gemini' sends the structured findings - never a photograph - to "
            "Google's hosted API, using GEMINI_SKIN_SUMMARY_MODEL and "
            f"GEMINI_SKIN_SUMMARY_API_KEY from .env. Default {DEFAULT_PROVIDER}."
        ),
    )
    parser.add_argument(
        "--llm-model", default=None,
        help="Model id. Defaults to gemma3:4b for ollama, GEMINI_SKIN_SUMMARY_MODEL for gemini.",
    )
    args = parser.parse_args(argv)

    if (args.llm_provider or args.llm_model) and not args.llm:
        parser.error("--llm-provider and --llm-model only apply with --llm.")

    if not any((args.front, args.left, args.right)):
        parser.error("Give at least one of --front, --left, --right.")

    answers = None
    respondent = None
    if args.answers:
        raw = json.loads(args.answers.read_text(encoding="utf-8"))
        # Accept either the answer object itself or one entry of sample_answers.json.
        if isinstance(raw, list):
            raw = raw[0]
        if isinstance(raw, dict) and "answers" in raw:
            # The label in the sample file is a persona name. A report should not
            # carry a person's name, so it is deliberately not copied across; a
            # caller that wants a label can pass a non-identifying one to analyse().
            raw = raw["answers"]
        answers = raw

    try:
        report = analyse(
            [
                ViewInput("front", args.front),
                ViewInput("left_profile", args.left),
                ViewInput("right_profile", args.right),
            ],
            answers=answers,
            respondent_label=respondent,
            subject_ref=args.subject_ref,
            use_llm=args.llm,
            llm_provider=args.llm_provider,
            llm_model=args.llm_model,
        )
    except LandmarkerUnavailable:
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report.to_json(), encoding="utf-8")

    usable = sum(1 for v in report.views if v.present and v.quality.status is not ViewQualityStatus.UNUSABLE)
    print(
        f"{DETECTOR_VERSION}: {len(report.findings)} findings from {usable} usable view(s) "
        f"-> {args.out}"
    )
    for view in report.views:
        print(f"  {view.label:<14} {view.quality.status.value}")
    if args.llm:
        interpretation = report.llm_interpretation
        print(f"  {'summary':<14} {interpretation.note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
