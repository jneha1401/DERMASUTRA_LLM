"""The optional summary layer: what it may send, and what it refuses to keep.

Nothing here touches a network. ``llm._post_json`` is the single transport seam
and every test replaces it, so these tests also prove that the module has no
second path out.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from pipeline import llm
from pipeline.schemas import (
    CheckResult,
    Confidences,
    DataStatus,
    Distribution,
    EvidenceSource,
    Finding,
    FindingStatus,
    FindingType,
    LLMInterpretation,
    MappedAnswer,
    OverallQuality,
    OverallQualityStatus,
    PipelineInfo,
    QuestionnaireContext,
    Report,
    SeverityEstimate,
    SeverityLabel,
    ViewId,
    ViewQuality,
    ViewQualityStatus,
    ViewRecord,
)

PARAGRAPH = (
    "Across the photographs there are a few visible findings on the cheeks. "
    "Some areas could not be assessed, and the counts below are what the images support."
)


def _report(findings=None) -> Report:
    return Report(
        report_version="1.0.0",
        ontology_version="0.1.0",
        region_map_version="0.1.0",
        data_status=DataStatus.MODEL_OUTPUT,
        data_status_note="note",
        coordinate_space_note="note",
        assessment_date=date(2026, 11, 30),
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
        questionnaire_context=QuestionnaireContext(
            source_note="note",
            completed=True,
            mapped=[
                MappedAnswer(
                    field="skinType", value="Oily", relevance="Affects shine measurement."
                )
            ],
        ),
        findings=findings if findings is not None else [_finding()],
        disclaimer="not a diagnosis",
    )


def _finding() -> Finding:
    return Finding(
        finding_id="F001",
        ontology_id="pigmented_macule",
        display_name="Pigmented macule",
        category_id="pigmentation",
        finding_type=FindingType.VISUAL_MORPHOLOGY,
        anatomical_region_id="left_cheek",
        subregion_id="left_medial_cheek",
        distribution=Distribution.LOCALIZED,
        count=3,
        severity=SeverityEstimate(scale_id="pigmentation_extent_v0", label=SeverityLabel.MILD),
        status=FindingStatus.TENTATIVE,
        confidences=Confidences(detection=0.42),
        evidence_source=EvidenceSource.IMAGE,
    )


# ------------------------------------------------------------ what it may send


def test_the_payload_carries_no_image_and_no_identifier():
    payload = json.dumps(llm.structured_input(_report())).lower()
    for banned in (
        "photo", "jpeg", "jpg", "base64", "inline_data", "file_uri", "image_ref",
        "@", "email", "phone", "referral", "subject_ref", ".png", "c:\\\\",
    ):
        assert banned not in payload, banned


def test_the_payload_is_findings_quality_and_questionnaire_only():
    assert set(llm.structured_input(_report())) == {
        "image_quality", "quality_warnings", "findings", "not_assessed", "questionnaire_context",
    }


# --------------------------------------------------------------- the guardrail


@pytest.mark.parametrize(
    "text",
    [
        "You have acne on both cheeks.",
        "This is a diagnosis of rosacea.",
        "Apply a gentle cleanser twice daily.",
        "I recommend using a 0.025% retinoid.",
    ],
)
def test_a_summary_that_diagnoses_or_advises_is_dropped(text, monkeypatch):
    monkeypatch.setattr(llm, "_post_json", lambda *a, **k: {"response": text})
    result = llm.summarise(_report(), provider="ollama", model="gemma3:4b")
    assert result.used is False
    assert result.summary is None
    assert "rejected" in result.note


def test_an_acceptable_summary_is_kept(monkeypatch):
    monkeypatch.setattr(llm, "_post_json", lambda *a, **k: {"response": PARAGRAPH})
    result = llm.summarise(_report(), provider="ollama", model="gemma3:4b")
    assert result.used is True
    assert result.summary == PARAGRAPH
    assert "left this machine" in result.note


def test_an_unreachable_provider_leaves_the_report_complete(monkeypatch):
    def boom(*_args, **_kwargs):
        raise llm._Unreachable("connection refused")

    monkeypatch.setattr(llm, "_post_json", boom)
    result = llm.summarise(_report(), provider="ollama")
    assert result.used is False
    assert "complete without it" in result.note


def test_an_unknown_provider_is_refused_rather_than_guessed():
    result = llm.summarise(_report(), provider="openai")
    assert result.used is False
    assert "unknown provider" in result.note


# ----------------------------------------------------------- the hosted option


def _gemini_reply(text: str) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}


@pytest.fixture
def hosted(monkeypatch, tmp_path):
    """A configured hosted provider, with no real .env and no real key."""
    monkeypatch.setenv(llm.GEMINI_MODEL_VAR, "gemini-test-model")
    monkeypatch.setenv(llm.GEMINI_KEY_VAR, "test-key-not-a-real-credential")
    monkeypatch.setenv("DERMASUTRA_ENV_FILE", str(tmp_path / "absent.env"))
    return None


def test_the_hosted_call_sends_the_key_in_a_header_not_the_url(hosted, monkeypatch):
    seen = {}

    def capture(url, payload, headers, timeout=None):
        seen.update(url=url, payload=payload, headers=headers)
        return _gemini_reply(PARAGRAPH)

    monkeypatch.setattr(llm, "_post_json", capture)
    result = llm.summarise(_report(), provider="gemini")

    assert result.used is True
    assert seen["headers"]["x-goog-api-key"] == "test-key-not-a-real-credential"
    assert "test-key-not-a-real-credential" not in seen["url"]
    assert "?" not in seen["url"]
    assert "gemini-test-model" in seen["url"]


def test_the_hosted_payload_still_carries_no_photograph(hosted, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        llm, "_post_json",
        lambda url, payload, headers, timeout=None: (
            seen.update(payload=payload), _gemini_reply(PARAGRAPH)
        )[1],
    )
    llm.summarise(_report(), provider="gemini")

    parts = seen["payload"]["contents"][0]["parts"]
    assert set(parts[0]) == {"text"}          # text only: no inline_data, no file_uri
    assert len(parts) == 1
    sent = json.loads(parts[0]["text"])
    assert set(sent) == set(llm.structured_input(_report()))


def test_the_hosted_note_says_the_findings_left_the_device(hosted, monkeypatch):
    monkeypatch.setattr(llm, "_post_json", lambda *a, **k: _gemini_reply(PARAGRAPH))
    result = llm.summarise(_report(), provider="gemini")
    assert result.used is True
    assert result.model == "gemini-test-model"
    assert "left this device" in result.note
    assert "no photographs" in result.note


def test_a_missing_hosted_key_names_the_variable_and_nothing_else(monkeypatch, tmp_path):
    monkeypatch.setenv(llm.GEMINI_MODEL_VAR, "gemini-test-model")
    monkeypatch.delenv(llm.GEMINI_KEY_VAR, raising=False)
    monkeypatch.setenv("DERMASUTRA_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setattr(llm, "_env_file_loaded", False)

    result = llm.summarise(_report(), provider="gemini")
    assert result.used is False
    assert llm.GEMINI_KEY_VAR in result.note


def test_a_missing_hosted_model_is_not_invented(monkeypatch, tmp_path):
    monkeypatch.delenv(llm.GEMINI_MODEL_VAR, raising=False)
    monkeypatch.setenv("DERMASUTRA_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setattr(llm, "_env_file_loaded", False)

    result = llm.summarise(_report(), provider="gemini")
    assert result.used is False
    assert result.model is None
    assert llm.GEMINI_MODEL_VAR in result.note


def test_a_provider_error_never_carries_the_key_into_the_report(hosted, monkeypatch):
    def leaky(*_args, **_kwargs):
        raise llm._Unreachable("HTTP 400 bad key test-key-not-a-real-credential")

    monkeypatch.setattr(llm, "_post_json", leaky)
    result = llm.summarise(_report(), provider="gemini")
    assert result.used is False
    assert "test-key-not-a-real-credential" not in result.note
    assert "<redacted>" in result.note


def test_a_blocked_hosted_response_is_reported_not_faked(hosted, monkeypatch):
    monkeypatch.setattr(
        llm, "_post_json",
        lambda *a, **k: {"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []},
    )
    result = llm.summarise(_report(), provider="gemini")
    assert result.used is False
    assert result.summary is None
    assert "SAFETY" in result.note


def test_a_truncated_hosted_response_is_reported(hosted, monkeypatch):
    monkeypatch.setattr(
        llm, "_post_json",
        lambda *a, **k: {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]},
    )
    result = llm.summarise(_report(), provider="gemini")
    assert result.used is False
    assert "MAX_TOKENS" in result.note


def test_the_hosted_guardrail_is_the_same_guardrail(hosted, monkeypatch):
    monkeypatch.setattr(
        llm, "_post_json", lambda *a, **k: _gemini_reply("You have moderate acne; apply benzoyl peroxide.")
    )
    result = llm.summarise(_report(), provider="gemini")
    assert result.used is False
    assert "rejected" in result.note


def test_an_empty_report_cannot_be_written_up_at_length(hosted, monkeypatch):
    monkeypatch.setattr(llm, "_post_json", lambda *a, **k: _gemini_reply("Your skin looks lovely. " * 40))
    result = llm.summarise(_report(findings=[]), provider="gemini")
    assert result.used is False
    assert "no findings" in result.note


# ------------------------------------------------------------- the env reader


def test_the_env_file_never_overrides_the_process_environment(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_SKIN_SUMMARY_MODEL=from-file\n", encoding="utf-8")
    monkeypatch.setenv("DERMASUTRA_ENV_FILE", str(env_file))
    monkeypatch.setenv(llm.GEMINI_MODEL_VAR, "from-process")
    monkeypatch.setattr(llm, "_env_file_loaded", False)

    assert llm._env(llm.GEMINI_MODEL_VAR) == "from-process"


def test_the_env_file_fills_in_what_the_environment_lacks(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# a comment\n\nGEMINI_SKIN_SUMMARY_MODEL=\"from-file\"\nnot-a-pair\n", encoding="utf-8"
    )
    monkeypatch.setenv("DERMASUTRA_ENV_FILE", str(env_file))
    monkeypatch.delenv(llm.GEMINI_MODEL_VAR, raising=False)
    monkeypatch.setattr(llm, "_env_file_loaded", False)

    assert llm._env(llm.GEMINI_MODEL_VAR) == "from-file"


# ------------------------------------------------- waiting out a busy provider


def test_a_busy_hosted_provider_is_retried(hosted, monkeypatch):
    monkeypatch.setattr(llm, "RETRY_PAUSE_SECONDS", 0)
    attempts = []

    def busy_then_ready(*_args, **_kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise llm._Unreachable("HTTP 503 high demand", status=503)
        return _gemini_reply(PARAGRAPH)

    monkeypatch.setattr(llm, "_post_json", busy_then_ready)
    result = llm.summarise(_report(), provider="gemini")
    assert result.used is True
    assert len(attempts) == 3


def test_a_rejected_request_is_not_retried(hosted, monkeypatch):
    monkeypatch.setattr(llm, "RETRY_PAUSE_SECONDS", 0)
    attempts = []

    def refused(*_args, **_kwargs):
        attempts.append(1)
        raise llm._Unreachable("HTTP 400 invalid argument", status=400)

    monkeypatch.setattr(llm, "_post_json", refused)
    result = llm.summarise(_report(), provider="gemini")
    assert result.used is False
    assert attempts == [1]
    assert "could not be reached" in result.note


def test_a_provider_busy_to_the_end_says_so(hosted, monkeypatch):
    monkeypatch.setattr(llm, "RETRY_PAUSE_SECONDS", 0)

    def always_busy(*_args, **_kwargs):
        raise llm._Unreachable("HTTP 429 over quota", status=429)

    monkeypatch.setattr(llm, "_post_json", always_busy)
    result = llm.summarise(_report(), provider="gemini")
    assert result.used is False
    assert "stayed busy" in result.note


def test_the_hosted_call_allows_minutes_not_seconds(hosted, monkeypatch):
    """A thinking model on the free tier answers slowly; 90 seconds is not enough."""
    seen = {}

    def capture(url, payload, headers, timeout=None):
        seen["timeout"] = timeout
        return _gemini_reply(PARAGRAPH)

    monkeypatch.setattr(llm, "_post_json", capture)
    llm.summarise(_report(), provider="gemini")
    assert seen["timeout"] == llm.GEMINI_TIMEOUT_SECONDS >= 240


def test_a_response_that_is_json_but_not_an_object_is_refused(hosted, monkeypatch):
    """A 200 carrying a bare ``null`` is what the hosted free tier actually returned."""
    import json as _json

    class _Body:
        @staticmethod
        def read():
            return b"null"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: _Body())
    monkeypatch.setattr(_Body, "read", staticmethod(lambda: _json.dumps(None).encode()))
    result = llm.summarise(_report(), provider="gemini")
    assert result.used is False
    assert "not valid JSON" in result.note
