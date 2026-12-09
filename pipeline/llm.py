"""Optional summarisation, section 8.

Off by default, and the pipeline is complete without it. What it may and may not
do is enforced here rather than asked for in the prompt:

* It receives **structured findings only** — labels, counts, confidences, region
  names. No photograph is ever read by this module, and no image is encoded into
  the request.
* It receives no identifiers: the questionnaire adapter has already dropped name,
  email, phone, referral source and free-text location before a report exists.
* Its output lands in ``llm_interpretation.summary`` and nowhere else. It cannot
  add, remove, relabel or re-score a finding, because the findings are built
  before it runs and are not passed back through it.
* If it is unreachable, slow or returns nothing usable, the report is emitted
  without it and says so.

Two providers:

``ollama``
    Local inference, the default. Nothing leaves the machine. No key.

``gemini``
    Google's hosted Generative Language API, using the same two variables the
    rest of this repository already reads — ``GEMINI_SKIN_SUMMARY_MODEL`` and
    ``GEMINI_SKIN_SUMMARY_API_KEY`` — so one ``.env`` serves the Lambda, the
    skin-map demo and this pipeline. The key is read from the environment, never
    taken as an argument, never logged, and scrubbed out of any error text that
    reaches the report.

Section 16 says process locally where practical, so ``gemini`` is opt-in per run
and the report's note records that the structured findings left the device. The
request body is text: the findings, their counts and confidences, the quality
status and the mapped questionnaire fields. Still a hosted service, still the
provider's data handling — which is why the page says so rather than hiding it.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .paths import backend_env_file
from .schemas import Finding, LLMInterpretation, Report

#: Provider ids accepted by :func:`summarise`.
PROVIDERS = ("ollama", "gemini")

DEFAULT_PROVIDER = os.environ.get("DERMASUTRA_LLM_PROVIDER", "ollama")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("DERMASUTRA_LLM_MODEL", "gemma3:4b")
TIMEOUT_SECONDS = 90
#: The hosted free tier needs minutes, not seconds: a thinking model spends most
#: of its token budget invisibly before the first byte of the answer. The
#: backend's own demo allows four minutes per attempt for the same reason.
GEMINI_TIMEOUT_SECONDS = 240

#: "Busy, ask again" rather than "wrong request": over quota, and the hosted
#: free tier's high-demand and gateway errors. A read timeout is retried too.
TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRIES = 3
RETRY_PAUSE_SECONDS = 20

GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_MODEL_VAR = "GEMINI_SKIN_SUMMARY_MODEL"
GEMINI_KEY_VAR = "GEMINI_SKIN_SUMMARY_API_KEY"
GEMINI_MAX_TOKENS_VAR = "GEMINI_SKIN_SUMMARY_MAX_TOKENS"
#: The backend's own default. The budget also pays for invisible thinking
#: tokens, so a small ceiling makes a thinking model return an empty response.
#: It is a ceiling, not a reservation: unused budget is not generated or billed.
GEMINI_MAX_TOKENS = 24576

NOT_USED = LLMInterpretation(
    used=False,
    model=None,
    summary=None,
    note="Optional summarisation was not run. Everything shown comes from the structured pipeline output.",
)

SYSTEM_RULES = """You are summarising the output of a visual skin-analysis pipeline for the person
whose photographs were assessed.

Rules you must follow:
- Describe only the findings given to you. Do not add findings, conditions or body areas.
- Never diagnose. Write "visible finding", "appearance consistent with", "possible association".
- Never give treatment, product or medication advice.
- Keep every uncertainty that is in the data: say when something could not be assessed.
- Do not invent numbers. Use the counts and labels exactly as given.
- Four short paragraphs at most. Plain language, second person, no headings, no lists.
"""


def structured_input(report: Report) -> dict:
    """Exactly what the model is allowed to see."""
    return {
        "image_quality": report.image_quality_overall.status.value,
        "quality_warnings": report.image_quality_overall.warnings[:6],
        "findings": [
            {
                "name": f.display_name,
                "region": f.anatomical_region_id,
                "subregion": f.subregion_id,
                "distribution": f.distribution.value,
                "count": f.count,
                "area_fraction": f.area_fraction,
                "severity": f.severity.label.value,
                "status": f.status.value,
                "detection_confidence": f.confidences.detection,
                "limitations": f.limitations[:2],
            }
            for f in report.findings
        ],
        "not_assessed": [u.subregion_id for u in report.unassessed_subregions][:12],
        "questionnaire_context": [
            {"field": m.field, "value": m.value} for m in report.questionnaire_context.mapped
        ],
    }


def default_model(provider: str) -> str | None:
    """The model id a provider uses when the caller names none."""
    if provider == "gemini":
        return _env(GEMINI_MODEL_VAR)
    return DEFAULT_MODEL


def summarise(
    report: Report,
    *,
    provider: str = DEFAULT_PROVIDER,
    model: str | None = None,
    host: str = DEFAULT_HOST,
) -> LLMInterpretation:
    """Summarise the structured findings, or explain why there is no summary."""
    if provider not in PROVIDERS:
        return LLMInterpretation(
            used=False, model=model, summary=None,
            note=(
                f"Summarisation was requested with an unknown provider {provider!r}. "
                f"Known providers: {', '.join(PROVIDERS)}. The report is complete without it."
            ),
        )
    if provider == "gemini":
        return _summarise_gemini(report, model=model)
    return _summarise_ollama(report, model=model or DEFAULT_MODEL, host=host)


# --------------------------------------------------------------- local: Ollama


def _summarise_ollama(report: Report, *, model: str, host: str) -> LLMInterpretation:
    payload = {
        "model": model,
        "system": SYSTEM_RULES,
        "prompt": json.dumps(structured_input(report), indent=2),
        "stream": False,
        "options": {"temperature": 0.2},
    }
    try:
        body = _post_json(
            f"{host.rstrip('/')}/api/generate",
            payload,
            {"Content-Type": "application/json"},
        )
    except _Unreachable as error:
        return _failed(
            model,
            f"{host} could not be reached ({error}).",
        )
    except _NotJSON:
        return _failed(model, "the response was not valid JSON.")

    text = (body.get("response") or "").strip()
    return _accept(
        text, report, model=model,
        used_note=(
            "A local model summarised the structured findings. It received no photographs and no "
            "identifiers, and it could not add, remove or re-score any finding. Nothing left this machine."
        ),
    )


# -------------------------------------------------------------- hosted: Gemini


def _summarise_gemini(report: Report, *, model: str | None) -> LLMInterpretation:
    model = model or _env(GEMINI_MODEL_VAR)
    key = _env(GEMINI_KEY_VAR)
    if not model:
        return _failed(
            None,
            f"no hosted model is configured. Set {GEMINI_MODEL_VAR} in the gitignored .env, "
            "or pass --llm-model.",
        )
    if not key:
        return _failed(
            model,
            f"no API key is configured. Set {GEMINI_KEY_VAR} in the gitignored .env. "
            "The key is read from the environment only; it is never written into a report.",
        )

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_RULES}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": json.dumps(structured_input(report), indent=2)}],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": _gemini_max_tokens(),
        },
    }
    url = GEMINI_ENDPOINT.format(model=model.removeprefix("models/"))
    try:
        # The key travels in a header, never in the URL or the query string.
        body = _post_json_patiently(
            url,
            payload,
            {"Content-Type": "application/json", "x-goog-api-key": key},
            timeout=GEMINI_TIMEOUT_SECONDS,
        )
    except _Unreachable as error:
        detail = _scrub(str(error), key)
        if error.transient:
            return _failed(
                model,
                f"the hosted model stayed busy across {RETRIES} attempts ({detail}).",
            )
        return _failed(model, f"the hosted model could not be reached ({detail}).")
    except _NotJSON:
        return _failed(model, "the hosted response was not valid JSON.")

    text = _gemini_text(body)
    if not text:
        reason = (
            (body.get("promptFeedback") or {}).get("blockReason")
            or _first_candidate(body).get("finishReason")
            or "no reason given"
        )
        return _failed(model, f"the hosted model returned no text ({reason}).")

    return _accept(
        text, report, model=model,
        used_note=(
            "A hosted Google model summarised the structured findings. It received no photographs "
            "and no identifiers, and it could not add, remove or re-score any finding. The findings, "
            "their counts and the mapped questionnaire fields were sent to Google's Generative "
            "Language API, so they left this device and are subject to that provider's data handling."
        ),
    )


def _gemini_max_tokens() -> int:
    try:
        return int(_env(GEMINI_MAX_TOKENS_VAR) or GEMINI_MAX_TOKENS)
    except ValueError:
        return GEMINI_MAX_TOKENS


def _first_candidate(body: dict) -> dict:
    candidates = body.get("candidates") or []
    return candidates[0] if isinstance(candidates, list) and candidates else {}


def _gemini_text(body: dict) -> str:
    parts = ((_first_candidate(body).get("content") or {}).get("parts")) or []
    return "".join(part.get("text") or "" for part in parts if isinstance(part, dict)).strip()


# ------------------------------------------------------------------- transport


class _Unreachable(Exception):
    """The provider could not be reached, or refused the request."""

    def __init__(self, message: str, status: int | None = None, transient: bool | None = None):
        super().__init__(message)
        self.status = status
        #: True when it means "busy, ask again" rather than "wrong request".
        self.transient = bool(
            status in TRANSIENT_STATUSES if transient is None else transient
        )


class _NotJSON(Exception):
    """The provider answered with something that is not JSON."""


def _post_json(
    url: str, payload: dict, headers: dict[str, str], timeout: int = TIMEOUT_SECONDS
) -> dict:
    """One POST, one JSON object back. The seam the tests replace."""
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = (error.read().decode("utf-8", "replace") or "")[:300]
        except Exception:                       # noqa: BLE001 - detail is a nicety
            detail = ""
        raise _Unreachable(f"HTTP {error.code} {detail}".strip(), status=error.code) from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        # A read timeout is the hosted free tier being slow, not a bad request.
        timed_out = isinstance(error, TimeoutError) or "timed out" in str(error).lower()
        raise _Unreachable(str(error), transient=timed_out) from None
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        raise _NotJSON() from None
    # A provider can answer 200 with a bare ``null`` or a list. Everything
    # downstream reads a mapping, so that is not a response we can use.
    if not isinstance(body, dict):
        raise _NotJSON()
    return body


def _post_json_patiently(
    url: str, payload: dict, headers: dict[str, str], timeout: int = TIMEOUT_SECONDS
) -> dict:
    """``_post_json``, but waiting out a provider that says it is busy.

    The free tier for these models returns 429 (over quota) and 503 (high
    demand) often enough, and answers slowly enough, that one attempt is not a
    fair test of whether a summary can be produced. Only those statuses and a
    read timeout are retried: a 400 or a 403 is a wrong request or a bad key,
    and asking again will not fix it.
    """
    last: _Unreachable | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            return _post_json(url, payload, headers, timeout)
        except _Unreachable as error:
            if not error.transient:
                raise
            last = error
            if attempt < RETRIES:
                time.sleep(RETRY_PAUSE_SECONDS)
    raise last if last else _Unreachable("the provider stayed busy")


# ------------------------------------------------------- shared decision logic


def _failed(model: str | None, reason: str) -> LLMInterpretation:
    return LLMInterpretation(
        used=False, model=model, summary=None,
        note=f"Summarisation was requested but {reason} The report is complete without it.",
    )


def _accept(
    text: str, report: Report, *, model: str, used_note: str
) -> LLMInterpretation:
    if not text:
        return _failed(model, "the model returned nothing.")
    refusal = _check_output(text, report.findings)
    if refusal:
        return LLMInterpretation(
            used=False, model=model, summary=None,
            note=f"A summary was produced but rejected: {refusal} The report is complete without it.",
        )
    return LLMInterpretation(used=True, model=model, summary=text, note=used_note)


#: Words that would make the summary a diagnosis or a treatment plan.
FORBIDDEN = (
    "you have ", "diagnosis of", "diagnosed with", "prescribe", "you should take",
    "i recommend using", "apply ", "mg ", "retinoid", "antibiotic",
)


def _check_output(text: str, findings: list[Finding]) -> str | None:
    """A guard, not a filter: a summary that breaks the rules is dropped, not edited."""
    lowered = text.lower()
    for phrase in FORBIDDEN:
        if phrase in lowered:
            return f"it contains {phrase.strip()!r}, which reads as a diagnosis or treatment advice."
    if len(text) > 4000:
        return "it is far longer than the four short paragraphs asked for."
    if not findings and len(text) > 600:
        return "there were no findings to summarise, but it wrote at length anyway."
    return None


# ----------------------------------------------------------------- environment


def _scrub(text: str, secret: str | None) -> str:
    """No provider error text reaches a report with a key still in it."""
    if secret and len(secret) >= 8 and secret in text:
        return text.replace(secret, "<redacted>")
    return text


_env_file_loaded = False


def _env(name: str) -> str | None:
    """A variable from the process environment, or from the backend's ``.env``.

    The process environment always wins. The ``.env`` is read once, only for
    names that are not already set, and its values are never printed. It is the
    same gitignored file the Lambda and the skin-map demo read, so a key is
    configured in one place.
    """
    value = os.environ.get(name)
    if value:
        return value.strip() or None

    global _env_file_loaded
    if not _env_file_loaded:
        _env_file_loaded = True
        _load_env_file(backend_env_file())
    value = os.environ.get(name)
    return (value.strip() or None) if value else None


def _load_env_file(path) -> None:
    """Minimal ``KEY=value`` reader. Sets only names that are absent."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and value and name not in os.environ:
            os.environ[name] = value
