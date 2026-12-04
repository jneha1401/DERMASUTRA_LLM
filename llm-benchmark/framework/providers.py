"""Provider adapters.

Four adapters cover every model this benchmark can reach:

  gemini      Google AI Studio / Gemini API  (google-genai SDK)
  openai      any OpenAI-compatible /chat/completions endpoint - Groq,
              OpenRouter, Mistral, Cerebras, Together, DeepSeek, Fireworks,
              NVIDIA NIM, OpenAI itself
  ollama      a local Ollama daemon - no key, no quota, no network cost
  anthropic   Anthropic Messages API, used only for the reference standard

Every adapter returns the same Completion record, so the runner, the validator
and the metric engine never learn which provider produced a response. That is
the "model-agnostic framework" the brief asks for: a new model is a new entry in
config/models.yaml, not new code.

Keys are read from the environment at call time and are never written to any
result file or log line.
"""

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Optional


class ProviderError(RuntimeError):
    """A call that reached the provider and came back unusable."""

    def __init__(self, message, kind="api_error", status=None, retryable=True):
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retryable = retryable


@dataclass
class Completion:
    text: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    latency_s: float = 0.0
    finish_reason: str = ""
    provider_model_version: str = ""
    raw_meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
# small shared helpers
# --------------------------------------------------------------------------
def _require_key(env_var):
    key = os.environ.get(env_var, "").strip()
    if not key:
        raise ProviderError(
            "environment variable %s is not set" % env_var,
            kind="missing_credentials",
            retryable=False,
        )
    return key


def _estimate_tokens(text):
    """Fallback when a provider reports no usage. ~4 characters per token."""
    if not text:
        return 0
    return max(1, int(len(text) / 4))


# Sent on every request. Without an explicit User-Agent, urllib sends
# "Python-urllib/3.x", which Cloudflare rejects in front of api.groq.com with
# HTTP 403 and the body "error code: 1010" - a client-fingerprint block, not an
# auth failure, though 403 makes it look like a bad key. It cost an afternoon
# once; a plain client name is all it takes. Deliberately generic: no user,
# machine or project identity goes to a provider.
USER_AGENT = "dermasutra-benchmark/1.0"


def _post_json(url, payload, headers, timeout):
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    request.add_header("User-Agent", USER_AGENT)
    for name, value in headers.items():
        request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8")[:600]
        except Exception:                                     # noqa: BLE001
            pass
        kind = "rate_limited" if exc.code in (429,) else "http_error"
        if exc.code in (401, 403):
            kind = "auth_error"
            if "1010" in detail:
                # Cloudflare, not the provider: the key was never checked.
                detail += ("  [Cloudflare client block, not an auth failure - "
                           "the key was not even read. Check USER_AGENT.]")
        retryable = exc.code in (408, 409, 425, 429, 500, 502, 503, 504)
        raise ProviderError(
            "HTTP %s from %s: %s" % (exc.code, url.split("/")[2], detail),
            kind=kind,
            status=exc.code,
            retryable=retryable,
        ) from exc
    except urllib.error.URLError as exc:
        raise ProviderError(
            "cannot reach %s: %s" % (url.split("/")[2], exc.reason),
            kind="network_error",
        ) from exc
    except TimeoutError as exc:
        raise ProviderError("request timed out", kind="timeout") from exc


# --------------------------------------------------------------------------
# Gemini / Google AI Studio
# --------------------------------------------------------------------------
def call_gemini(spec, prompt, temperature, timeout):
    from google import genai
    from google.genai import types as genai_types
    from google.genai import errors as genai_errors

    key = _require_key(spec["api_key_env"])

    # Three separate things have to be said about time here, and the SDK's
    # defaults get two of them wrong for a benchmark.
    #
    # 1. HttpOptions.timeout becomes the X-Server-Timeout header. The server
    #    honours it to the tenth of a second - a 10 s budget on a model that
    #    needs 175 s returns 504 DEADLINE_EXCEEDED at 10.2 s, measured. So
    #    this is the real generation deadline and it must clear the model's
    #    generation time with room to spare, or the benchmark records its own
    #    impatience as provider unavailability. See docs/STUDY-GUIDE.md section 10.
    #
    # 2. That timeout does NOT bound the client. google-genai 2.20 builds its
    #    httpx client with `if 'timeout' not in args: args['timeout'] = None`,
    #    so a connection that stops delivering bytes is waited on forever. One
    #    call in results/runs_gemma26.jsonl held the runner for 42,389 s -
    #    11.8 hours - on a model whose median response is 222 s. client_args
    #    is passed straight to httpx, and setting a timeout there is the only
    #    way to put a ceiling on a stall.
    #
    # 3. The SDK retries 408/429/500/502/503/504 five times by default with
    #    exponential backoff. Underneath this benchmark's own ladder that is a
    #    ladder inside a ladder: "attempt 1 of 4" could be twenty requests
    #    against the quota, and the recorded latency would cover all of them.
    #    attempts=1 makes the recorded attempt count the true request count.
    client = genai.Client(
        api_key=key,
        http_options=genai_types.HttpOptions(
            timeout=int(timeout * 1000),
            client_args={"timeout": timeout + 30.0},
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )

    config = genai_types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=spec.get("max_output_tokens") or 8192,
    )
    if spec.get("json_mode"):
        config.response_mime_type = "application/json"
    # Two generations of thinking control coexist on this API: the 3.1-and-
    # earlier models take a token budget, the 3.5-and-later ones reject it with
    # 400 INVALID_ARGUMENT and take a level instead. The config says which.
    if spec.get("thinking_level"):
        config.thinking_config = genai_types.ThinkingConfig(
            thinking_level=spec["thinking_level"]
        )
    elif spec.get("thinking_budget") is not None:
        config.thinking_config = genai_types.ThinkingConfig(
            thinking_budget=spec["thinking_budget"]
        )

    # 4. None of the three clocks above bounds the call by wall clock, and
    #    that is not a configuration mistake - it is what httpx's timeout
    #    means. It is a per-socket-operation inactivity timeout, so it bounds
    #    each read and not the call: a connection that delivers one byte
    #    inside every window is never late.
    #
    #    Note what this guard is NOT evidence of. The 25-hour records that
    #    first prompted it turned out to be the laptop suspending, not an
    #    httpx stall - docs/STUDY-GUIDE.md section 10, "A timeout is not a timeout
    #    were the laptop asleep" - and no timeout catches a frozen process.
    #    The guard is kept because the httpx semantics are real, because a
    #    call resumed into a dead socket should fail fast and labelled rather
    #    than inherit the wait, and because an unbounded call in a loop is
    #    worth one thread to prevent. framework/selftest_providers.py holds it
    #    to firing at timeout + 60 and not before.
    #
    #    The ceiling has to come from outside the SDK: run the call on a
    #    thread and stop waiting when the clock says to. The thread is
    #    abandoned rather than killed, because Python cannot interrupt a thread
    #    blocked in a socket read - hence daemon=True, so a stranded worker
    #    cannot hold up interpreter exit. ThreadPoolExecutor is deliberately
    #    not used here: it registers an atexit hook that joins its workers,
    #    which would reintroduce the hang at shutdown instead of during the
    #    run. The ceiling clears the server budget by a minute so that a
    #    working generation always dies of a diagnosable server 504 first and
    #    this path only ever catches a genuine stall.
    hard_deadline = timeout + 60.0
    box = {}

    def _invoke():
        try:
            box["response"] = client.models.generate_content(
                model=spec["model_id"], contents=prompt, config=config
            )
        except BaseException as exc:                          # noqa: BLE001
            box["error"] = exc

    worker = threading.Thread(target=_invoke, name="gemini-call", daemon=True)
    started = time.perf_counter()
    worker.start()
    worker.join(hard_deadline)

    if worker.is_alive():
        raise ProviderError(
            "abandoned after %.0f s with no response; the server budget was "
            "%.0f s, so the connection stalled rather than the model being "
            "slow" % (hard_deadline, timeout),
            kind="client_stall", status=None, retryable=True,
        )

    exc = box.get("error")
    if exc is not None:
        if isinstance(exc, genai_errors.ClientError):
            status = getattr(exc, "code", None)
            kind = "rate_limited" if status == 429 else "http_error"
            if status in (401, 403):
                kind = "auth_error"
            raise ProviderError(str(exc)[:600], kind=kind, status=status,
                                retryable=status in (429, 500, 503)) from exc
        if isinstance(exc, genai_errors.ServerError):
            raise ProviderError(str(exc)[:600], kind="server_error",
                                status=getattr(exc, "code", None)) from exc
        raise ProviderError(str(exc)[:600], kind="sdk_error") from exc

    response = box["response"]
    latency = time.perf_counter() - started

    text = response.text or ""
    usage = getattr(response, "usage_metadata", None)
    finish = ""
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish = str(getattr(candidates[0], "finish_reason", "") or "")

    if not text.strip():
        raise ProviderError(
            "empty response (finish_reason=%s)" % finish, kind="empty_response"
        )

    return Completion(
        text=text,
        input_tokens=getattr(usage, "prompt_token_count", None) if usage else None,
        output_tokens=getattr(usage, "candidates_token_count", None) if usage else None,
        reasoning_tokens=getattr(usage, "thoughts_token_count", None) if usage else None,
        latency_s=latency,
        finish_reason=finish,
        provider_model_version=getattr(response, "model_version", "") or spec["model_id"],
        raw_meta={"total_tokens": getattr(usage, "total_token_count", None)
                  if usage else None},
    )


# --------------------------------------------------------------------------
# OpenAI-compatible /chat/completions
# --------------------------------------------------------------------------
def call_openai_compatible(spec, prompt, temperature, timeout):
    key = _require_key(spec["api_key_env"])
    url = spec["base_url"].rstrip("/") + "/chat/completions"

    payload = {
        "model": spec["model_id"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    token_param = spec.get("max_tokens_param", "max_tokens")
    payload[token_param] = spec.get("max_output_tokens") or 8192
    if spec.get("json_mode"):
        payload["response_format"] = {"type": "json_object"}
    payload.update(spec.get("extra_body") or {})

    headers = {"Authorization": "Bearer " + key}
    headers.update(spec.get("extra_headers") or {})

    started = time.perf_counter()
    data = _post_json(url, payload, headers, timeout)
    latency = time.perf_counter() - started

    choices = data.get("choices") or []
    if not choices:
        raise ProviderError("no choices in response", kind="empty_response")
    message = choices[0].get("message") or {}
    text = message.get("content") or ""
    if isinstance(text, list):                       # some gateways chunk content
        text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
    if not text.strip():
        text = message.get("reasoning_content") or ""
    if not text.strip():
        raise ProviderError(
            "empty content (finish_reason=%s)" % choices[0].get("finish_reason"),
            kind="empty_response",
        )

    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return Completion(
        text=text,
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        reasoning_tokens=details.get("reasoning_tokens"),
        latency_s=latency,
        finish_reason=str(choices[0].get("finish_reason") or ""),
        provider_model_version=data.get("model") or spec["model_id"],
        raw_meta={"id": data.get("id")},
    )


# --------------------------------------------------------------------------
# Ollama (local, free)
# --------------------------------------------------------------------------
def call_ollama(spec, prompt, temperature, timeout):
    host = spec.get("base_url") or os.environ.get(
        "OLLAMA_HOST", "http://127.0.0.1:11434"
    )
    url = host.rstrip("/") + "/api/generate"

    options = {"temperature": temperature}
    if spec.get("max_output_tokens"):
        options["num_predict"] = spec["max_output_tokens"]
    if spec.get("num_ctx"):
        options["num_ctx"] = spec["num_ctx"]
    options.update(spec.get("options") or {})

    payload = {
        "model": spec["model_id"],
        "prompt": prompt,
        "stream": False,
        "options": options,
        "keep_alive": spec.get("keep_alive", "10m"),
    }
    if spec.get("json_mode"):
        payload["format"] = "json"

    started = time.perf_counter()
    data = _post_json(url, payload, {}, timeout)
    latency = time.perf_counter() - started

    text = data.get("response") or ""
    if not text.strip():
        raise ProviderError("empty response from ollama", kind="empty_response")

    return Completion(
        text=text,
        input_tokens=data.get("prompt_eval_count"),
        output_tokens=data.get("eval_count"),
        latency_s=latency,
        finish_reason=str(data.get("done_reason") or ""),
        provider_model_version=spec["model_id"],
        raw_meta={
            "eval_duration_ns": data.get("eval_duration"),
            "load_duration_ns": data.get("load_duration"),
        },
    )


# --------------------------------------------------------------------------
# Anthropic Messages API - reference standard only
# --------------------------------------------------------------------------
def call_anthropic(spec, prompt, temperature, timeout):
    key = _require_key(spec["api_key_env"])
    url = (spec.get("base_url") or "https://api.anthropic.com/v1").rstrip("/") \
        + "/messages"

    payload = {
        "model": spec["model_id"],
        "max_tokens": spec.get("max_output_tokens") or 8192,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {
        "x-api-key": key,
        "anthropic-version": spec.get("api_version", "2023-06-01"),
    }

    started = time.perf_counter()
    data = _post_json(url, payload, headers, timeout)
    latency = time.perf_counter() - started

    blocks = data.get("content") or []
    text = "".join(
        block.get("text", "") for block in blocks
        if isinstance(block, dict) and block.get("type") == "text"
    )
    if not text.strip():
        raise ProviderError("empty content from anthropic", kind="empty_response")

    usage = data.get("usage") or {}
    return Completion(
        text=text,
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        latency_s=latency,
        finish_reason=str(data.get("stop_reason") or ""),
        provider_model_version=data.get("model") or spec["model_id"],
        raw_meta={"id": data.get("id")},
    )


ADAPTERS = {
    "gemini": call_gemini,
    "openai": call_openai_compatible,
    "ollama": call_ollama,
    "anthropic": call_anthropic,
}


def complete(spec, prompt, temperature=0.4, timeout=180.0):
    """Dispatch one call. Raises ProviderError; never swallows a failure."""
    adapter = ADAPTERS.get(spec.get("adapter"))
    if adapter is None:
        raise ProviderError(
            "unknown adapter %r for model %s" % (spec.get("adapter"), spec.get("key")),
            kind="config_error",
            retryable=False,
        )
    # A spec may name its model through the environment instead of pinning one
    # in the config. Used by the reference writer, which exists to regenerate
    # the gold standard and should therefore use whichever frontier model is
    # current rather than one frozen into this repository. An unset variable
    # is a config_error and not a call with an empty model id, because the
    # latter fails later and less clearly.
    if not spec.get("model_id") and spec.get("model_id_env"):
        resolved = os.environ.get(spec["model_id_env"], "").strip()
        if not resolved:
            raise ProviderError(
                "%s has no model_id and %s is unset" % (
                    spec.get("key"), spec["model_id_env"]),
                kind="config_error", retryable=False)
        spec = dict(spec, model_id=resolved)
    completion = adapter(spec, prompt, temperature, timeout)
    if completion.input_tokens is None:
        completion.input_tokens = _estimate_tokens(prompt)
        completion.raw_meta["input_tokens_estimated"] = True
    if completion.output_tokens is None:
        completion.output_tokens = _estimate_tokens(completion.text)
        completion.raw_meta["output_tokens_estimated"] = True
    return completion


def credentials_present(spec):
    """True when the model can be called without prompting for anything."""
    if spec.get("adapter") == "ollama":
        return True
    env_var = spec.get("api_key_env")
    return bool(env_var and os.environ.get(env_var, "").strip())
