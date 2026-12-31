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

Configuration fields only. The entry also carries free-text commentary fields,
which are left out here because they are notes rather than settings.

```yaml
defaults:
  temperature: 0.4
  timeout_s: 240
  max_retries: 3
  retry_backoff_s: 4

models:
  - key: groq-gpt-oss-120b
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
    max_output_tokens: 4096
    json_mode: true
    extra_body:
      reasoning_effort: "low"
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

## One caveat that should travel with this configuration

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

This caveat is also recorded in `config/models.yaml` under `known_constraints`
for this model.
