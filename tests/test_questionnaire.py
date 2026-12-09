"""The questionnaire adapter: read-only, identifier-free, never a classifier."""

from __future__ import annotations

from pipeline.questionnaire import IDENTIFIERS, adapt


def test_identifiers_never_reach_the_report(answers):
    evidence = adapt(answers, respondent_label="Sample")
    mapped_fields = {m.field for m in evidence.context.mapped}
    assert not (mapped_fields & IDENTIFIERS)

    serialized = evidence.context.model_dump_json()
    for secret in ("demo@example.com", "9876543210", "mumbai"):
        assert secret.lower() not in serialized.lower()


def test_dropping_identifiers_is_recorded_without_repeating_them(answers):
    evidence = adapt(answers)
    reasons = " ".join(m.reason for m in evidence.context.missing)
    assert "identifying answer" in reasons
    assert "demo@example.com" not in evidence.context.model_dump_json()


def test_real_answers_map_without_inventing_anything(answers):
    evidence = adapt(answers)
    assert evidence.context.completed is True
    fields = {m.field for m in evidence.context.mapped}
    assert "primaryConcern" in fields
    assert "acneLocation" in fields
    # Every mapped answer carries the value the questionnaire actually holds.
    by_field = {m.field: m.value for m in evidence.context.mapped}
    assert by_field["primaryConcern"] == answers["primaryConcern"]


def test_questions_the_questionnaire_does_not_ask_are_listed_as_missing(answers):
    evidence = adapt(answers)
    missing = {m.field for m in evidence.context.missing}
    assert "topicalSteroidUse" in missing
    assert "symptomDuration" in missing


def test_none_and_empty_answers_become_missing_not_defaults():
    evidence = adapt(
        {
            "primaryConcern": None,
            "currentSymptoms": [],
            "existingSkinConditions": ["none"],
            "skinReactivity": "sometimes_reacts",
        }
    )
    missing = {m.field for m in evidence.context.missing}
    assert {"primaryConcern", "currentSymptoms", "existingSkinConditions"} <= missing
    assert {m.field for m in evidence.context.mapped} == {"skinReactivity"}


def test_no_questionnaire_at_all_is_handled():
    evidence = adapt(None)
    assert evidence.context.completed is False
    assert evidence.context.mapped == []
    assert evidence.support_for("papule_like", "left_central_cheek") == []


def test_support_matches_the_reported_location(answers):
    evidence = adapt(answers)
    on_cheek = evidence.support_for("papule_like", "left_central_cheek")
    on_eyelid = evidence.support_for("papule_like", "left_upper_eyelid")
    assert any("acneLocation includes cheeks" in line for line in on_cheek)
    assert not any("acneLocation" in line for line in on_eyelid)


def test_support_is_text_only_and_cannot_change_a_label(answers):
    evidence = adapt(answers)
    lines = evidence.support_for("diffuse_erythema", "left_malar")
    assert all(isinstance(line, str) for line in lines)
    # The adapter exposes nothing that could alter a finding.
    public = {name for name in dir(evidence) if not name.startswith("_")}
    assert public == {"context", "support_for"}
