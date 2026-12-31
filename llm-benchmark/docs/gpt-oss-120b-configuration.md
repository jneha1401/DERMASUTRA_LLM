# GPT-OSS 120B - configuration used in the skin summary benchmark

The configuration behind the GPT-OSS 120B row of the skin summary benchmark.

Every value below is confirmed from two places that agree: `config/models.yaml`,
and the 36 call records in `results/runs_groq_gptoss.jsonl`, which store the
parameters each call actually used rather than the ones it was meant to use.

No key or secret appears here or in the configuration file. `api_key_env` names
an environment variable; the runner reads it at call time and never writes its
value to any record.

## Configuration

| Item | Value |
| --- | --- |
| API provider | Groq, OpenAI-compatible endpoint |
| Endpoint | `https://api.groq.com/openai/v1/chat/completions` |
| Model identifier | `openai/gpt-oss-120b` |
| Served version reported back | `openai/gpt-oss-120b`, on all 36 calls |
| Reasoning effort | `low` |
| Temperature | `0.4` |
| Response format | JSON object mode |
| Other generation parameters | none - no top_p, top_k, penalties, stop sequences or seed |
| Maximum output tokens | `4096` |
| Timeout | 240 seconds per attempt |
| Retries | up to 3 attempts; backoff 4s x attempt plus 0-1.5s jitter; retryable errors only |
| Adapter | `call_openai_compatible()`, `framework/providers.py:280` |
| Authentication | `Authorization: Bearer $GROQ_API_KEY` |

Temperature, timeout and retry count are not set on this model. They come from
the shared `defaults:` block at the top of `config/models.yaml` and are the same
for all eight models, which is what keeps the comparison like-for-like. The
adapter is shared with every OpenAI-compatible provider; nothing in it is
specific to Groq.

## The models.yaml entry

In full, exactly as it stands in the file - every field, nothing removed,
nothing reworded. The free-text fields are the project's own notes and are
part of the record. See note 2 below on `disabled_reason`.

```yaml
defaults:
  temperature: 0.4
  timeout_s: 240
  max_retries: 3
  retry_backoff_s: 4

models:
  - key: groq-gpt-oss-120b
    disabled_reason: >-
      Added to the registry but not yet measured: enable it and run a pass. It
      is the most useful addition available, because the measured slate is five
      Google models out of seven and this is a different lineage entirely -
      OpenAI's open-weight release, on Groq's hardware. It is also vendor-
      disjoint from the llama3.1:8b judge, so its language scores need no
      discount - which the retired Llama entry on this key could not claim.
    display_name: "GPT-OSS 120B"
    provider: Groq
    family: gpt-oss
    adapter: openai
    base_url: "https://api.groq.com/openai/v1"
    model_id: "openai/gpt-oss-120b"
    api_key_env: GROQ_API_KEY
    enabled: true
    cost_tier: limited_free
    price_in_per_m: 0.15
    price_out_per_m: 0.75
    price_basis: "https://groq.com/pricing"
    context_window: 131072
    # Not the model's ceiling (32768) but the free tier's: Groq charges the
    # reserved max_tokens against an 8,000 TPM budget that the ~3,435-token
    # prompt already eats into. 4096 leaves room and still exceeds the longest
    # valid summary any model in this slate produced.
    max_output_tokens: 4096
    json_mode: true
    reasoning: "configurable - held at low, see known_constraints"
    extra_body:
      reasoning_effort: "low"
    structured_output_support: "native JSON object mode"
    api_availability: >-
      Measured on a real free-tier key, 2026-12-11: the binding limit is tokens
      per minute, not requests per day. Groq's free tier allows 8,000 TPM and
      counts input plus generated output against it. This prompt is ~3,435
      input tokens and this model answered in ~5,220 output tokens, most of it
      reasoning, so ONE call costs ~8,650 and a single call per minute already
      exceeds the ceiling. A first 36-call pass returned 2 successes and 34
      HTTP 413s for that reason. Running it on the free tier needs the output
      held down (reasoning_effort) and roughly a call a minute; the Dev tier
      removes the limit and costs money.
    known_constraints: >-
      An open-weight model served by a third party, so the result describes
      Groq's deployment of it - quantisation and hardware included - not the
      model in the abstract. Its reasoning is held at reasoning_effort "low",
      which is a measurement compromise and is recorded here because it makes
      this row not quite like-for-like: at the default effort the model spends
      ~5,220 output tokens, which cannot fit the free tier's 8,000 TPM ceiling
      alongside a 3,435-token prompt. Unlike the Gemma and 3.8 Flash rows,
      which reject thinking control outright, this model accepts it - so where
      those models' latency includes reasoning nobody can turn off, this one's
      reflects reasoning deliberately turned down.
    rationale: >-
      A new vendor lineage for one free key, and the cheapest way to test
      whether the Google-heavy slate is flattering Google. Set GROQ_API_KEY.
```

## The request body sent

Built by the adapter from the entry above. `max_output_tokens` is sent as
`max_tokens`, `json_mode` becomes `response_format`, and everything under
`extra_body` is merged in last.

```json
{
  "model": "openai/gpt-oss-120b",
  "messages": [{ "role": "user", "content": "<the skin summary prompt>" }],
  "temperature": 0.4,
  "max_tokens": 4096,
  "response_format": { "type": "json_object" },
  "reasoning_effort": "low"
}
```

The prompt is the production skin summary prompt, recorded in every run as
`prompt_version: skin_summary_v1`. One user message, no system message.

## What the run recorded

| | |
| --- | --- |
| Calls | 36 - 28 cases plus 8 repetitions |
| Failures | 0 |
| Retries used | 0 |
| Finish reason | `stop` on every call |
| Output tokens | 855 mean, 984 maximum |
| Reasoning tokens | 46 mean, 136 maximum |
| Token counts | reported by the provider, not estimated |

## Two notes that should travel with this configuration

### 1. The reasoning setting was forced by the free tier

**The `reasoning_effort: "low"` setting is a measurement compromise, and it
affects how the latency figure should be read.**

Groq's free tier allows 8,000 tokens per minute and counts input plus generated
output against that ceiling. At the model's default reasoning effort it spends
roughly 5,220 output tokens, which does not fit alongside this prompt's roughly
3,435 input tokens. A first attempt at a full pass returned 2 successes and 34
HTTP 413 responses for that reason. Holding reasoning at `low` is what made the
run possible on a free key.

The consequence is that this model's 5.5 second 95th-percentile latency reflects
reasoning deliberately turned down, while the Gemma and Gemini 3.8 Flash rows
include reasoning that those models give no way to disable. The rows are not
strictly like-for-like on speed, and this row is the one that was favoured.

Two things follow. If the model goes to production on a paid tier, the reasoning
setting should be chosen on its merits rather than inherited from this
constraint, and the latency re-measured once it is. And if the benchmark is
re-run for publication, the fair version holds every model that accepts the
control at the same setting.

This is also recorded in `config/models.yaml` under `known_constraints` for
this model.

### 2. One field in the entry is out of date

**`disabled_reason` still reads "Added to the registry but not yet measured".
It no longer applies.** It was written when the model was registered and not
yet run, and it was never cleared once the run happened. `enabled: true` is
the field that governs, and the 36 call records above are the evidence that
the model was measured.

It is left in place here rather than quietly edited, because this document is
a record of the configuration as it stood during the benchmark and removing a
field from it would make the copy less faithful, not more. It is worth
clearing in the repository separately.
