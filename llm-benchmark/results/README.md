# What is in here, and which files count

Every file is the raw output of a real API call. Nothing is edited after the fact; a
mistake in how a run was configured is corrected by running again, not by changing a
record.

## The committed result set

| file | what it is |
|---|---|
| `runs_gemini.jsonl` | first pass, both limited-free Gemini Flash-Lite models |
| `runs_local.jsonl` | first pass, both local Ollama models |
| `runs_gemma4_v2.jsonl` | first pass, `gemma4-31b`, 1050 s deadline |
| `runs_retry4_v2.jsonl` | retry sweep over the above |
| `runs_gemma26_v2.jsonl` | first pass, `gemma4-26b-a4b`, 975 s deadline, 32768-token budget |
| `runs_retry26_v2.jsonl` | retry sweep over the above |
| `runs_38flash.jsonl` | first pass, `gemini-38-flash` |
| `runs_retry38.jsonl` | retry sweep over the above |
| `runs_local_7b.jsonl` | first pass, `qwen25-7b-local` |
| `judge_local.jsonl` | **the judge column.** `llama3.1:8b`, local, every response; no quota, so it is the only complete and comparable judge column here |
| `judge_hydrogen.jsonl` | attempted calibration sample. `gemini-4-hydrogen` on 3 cases across 6 models: **1 scored verdict of 18 attempts**, the rest `429` at `limit: 20`. Kept because the failed attempts are the evidence that hydrogen is in the same daily tier as the rest, not a usable second judge |
| `judge.jsonl` | the older hosted column, `gemini-3.5-flash`, 34 verdicts over 1-13 cases per model. Kept as a second calibration reference - it was paid for and it is a valid single-judge column, just not a complete one |
| `judge_agreement.json` | how far the judges agree, per pair: shared pairs, score gap, correlation, model ordering, and the gap grouped by contender vendor |
| `scorecard.json` | everything above, aggregated by `framework/report.py` |

Each judge file is one judge. They are never merged: a mean over two judges measures
nothing, and `report.py` warns if it finds two `judge_model` values in one file. `--judge`
selects which column the scorecard reports; the others are compared against it by
`framework/judge_agreement.py`.

## Runs that a later pass replaced

Some earlier passes were replaced and are **not** shipped: they were measured
under a request deadline shorter than the models' own median response times, and
one later pass was measured under an output-token budget small enough that the
model spent its whole allowance reasoning and returned nothing. Both defects, and
what they cost, are written up in `docs/STUDY-GUIDE.md` section 10. Only the
corrected runs are here, and every published figure comes from them.

Old records cannot be mixed with current ones by accident: every record now carries
both the `timeout_s` and the `max_output_tokens_configured` it was produced under, and
`framework/report.py` refuses to aggregate one model's records across two deadlines.

Two partial judge passes, abandoned to quota limits, are not shipped. They were the
judge passes, kept for the same reason - they are what a free-tier quota wall looks like
in the record.
