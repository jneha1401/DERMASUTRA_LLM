# DERMASUTRA_LLM

Two pieces of work on the same product, kept in one repository. They do not
depend on each other and can be read in either order.

## `llm-benchmark/` — which model should write the skin summary

The Dermasutra skin summary is written by a language model from a quiz the user
fills in. This measures eight models on that exact job, using the production
prompt byte for byte and 288 real API calls over 28 quiz cases, and says which
one to use.

**The answer: GPT-OSS 120B on Groq**, with Gemini 3.1 Flash-Lite as the
fallback. They are the two models that pass all seven pass/fail checks.

| | |
|---|---|
| Results in a browser | <https://jneha1401.github.io/DERMASUTRA_LLM/llm-benchmark/> |
| Three-page report | [`llm-benchmark/docs/project-report.pdf`](llm-benchmark/docs/project-report.pdf) |
| How it was built | [`llm-benchmark/README.md`](llm-benchmark/README.md) |
| How to read it | [`llm-benchmark/docs/STUDY-GUIDE.md`](llm-benchmark/docs/STUDY-GUIDE.md) |

The page runs offline too: open `llm-benchmark/dist/dermasutra-benchmark.html`
by double-clicking it. One file, every number, every response, no server. It
also has a live test, where you can supply a key and compare models on your own
quiz answers — including a model and a prompt of your own.

## `pipeline/`, `web/`, `prompts/`, `tests/` — 3D facial condition mapping

A prototype that reads three photographs, identifies visible skin findings,
estimates the regions they affect and places them on an interactive 3D face.
`pipeline/` does the analysis and writes a structured report; `web/` renders
one.

| | |
|---|---|
| The analysis | [`pipeline/README.md`](pipeline/README.md) |
| The dashboard | [`web/README.md`](web/README.md) |
| What it was built to do | [`prompts/skin_analysis_3d_master_prompt.md`](prompts/skin_analysis_3d_master_prompt.md) |

```bash
pip install -r requirements.txt
python -m pytest            # 96 pass, 7 skipped
```

## Neither half is dermatologist-approved

Both carry the same limit, and it is stated in the artifacts themselves rather
than buried here. Severity scales are condition-specific prototypes, not IGA,
GAGS, EASI or any published clinical grade. Confidences are raw scores, never
combined into one number. The benchmark's reference summaries were written by a
language model, not a clinician, and its latency figures come from one machine
on a domestic connection — read them as a ranking, not as service levels.
