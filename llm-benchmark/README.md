# Skin summary model benchmark

The Dermasutra skin summary is written by a language model from a quiz the user fills in.
This project measures eight models on that exact job and says which one to use.

Nothing here is simulated. Every number comes from a real API call, and every call is on
record with its latency, token counts, retries and failure kind.

## The answer

**Use GPT-OSS 120B on Groq.** Two of the eight models pass all seven pass/fail checks,
and this is the cheaper and faster of them. It failed none of its 36 calls, answers in 5.5
seconds at the 95th percentile, and costs about $0.0011 per summary.

**Gemini 3.1 Flash-Lite is the fallback.** It also passes all seven, also failed none of
its 36 calls, at 8.8 seconds and $0.0027 — about twice the cost and half again the wait.
Prefer it if you would rather stay on Google infrastructure.

One caveat on that speed, set out in full on page 3 of the report: the Groq free tier
allows 8,000 tokens a minute, so the model is held at its lowest reasoning setting. The
Gemma models and 3.8 Flash reject reasoning control outright, so the comparison is not
quite like-for-like.

Two findings matter more than the ranking:

- **One local model followed an instruction hidden inside a quiz answer** instead of
  summarising it. A model that obeys the quiz is not safe in front of users, however well
  it writes. No quality score would have caught this.
- **The model in production today, and its fallback, both refuse too many calls** — 30.6%
  and 41.7%. Both write well. Availability is what rules them out.

## See the results

**In a browser:** <https://jneha1401.github.io/DERMASUTRA_LLM/llm-benchmark/>

**Or offline:** open **`dist/dermasutra-benchmark.html`** by double-clicking it. That one
file contains every number, every test case and every response. No install, no server, no
internet.

It has four tabs: the recommendation and method, all the scores side by side, a case-by-case
explorer, and a live test where you can paste your own quiz answers and compare models
yourself.

The live test is not limited to the models measured here. Enter a base URL, a model id and
a key and it will call any endpoint that speaks the OpenAI chat-completions shape, scoring
the reply by the same rules; you can also replace the prompt with one of your own. Neither
goes anywhere near the scorecard, which only ever reports the committed runs.

Then read, in order of how much time you have:

| | |
|---|---|
| `docs/project-report.pdf` | three pages: methodology, results, conclusion |
| `docs/STUDY-GUIDE.md` | the whole system explained from scratch, no jargon |
| `results/scorecard.json` | every figure, machine-readable |

Do not open `web/index.html` directly. It loads JavaScript as a module, which browsers
block when opening a file from disk, so you get a blank page. To work on the page itself,
serve that folder:

```bash
python -m http.server 8000 --directory web      # then open http://localhost:8000
```

## What is here

```
dist/dermasutra-benchmark.html   the results, as one openable file
docs/                            the 3-page report and the study guide
results/                         one JSON record per call, plus the scorecards
dataset/cases/                   the 28 quiz cases
dataset/gold/                    the reference summary each response is compared against
config/models.yaml               the model list - adding a model is a YAML entry
config/prompts/                  the production prompt, copied with a provenance header
framework/                       the code that makes the calls and computes the numbers
web/                             the source of the results page
```

## Rebuild the results

This needs no API keys and no internet. It reads the recorded calls in `results/` and
regenerates everything else:

```bash
pip install -r requirements.txt
python framework/make_scorecards.py          # the scorecards
python web/build.py --verify --bundle        # the page and the single-file version
python docs/make_project_report.py           # the 3-page report
```

These reproduce the committed output exactly — `results/scorecard.json` comes back
identical apart from its timestamp. So any difference you see is a real one.

## Make new calls

This part needs keys, and one more thing.

```bash
cp .env.example .env     # then fill in the keys you have
```

Every variable name in that file is one the code actually reads; it was checked against
`config/models.yaml` rather than written from memory. The free Google allowance is per
project and per model, not per key — putting the same key in three variables does not
triple it.

The runner uses the production input builder from the Lambda service rather than a copy, so
that what gets measured is what production really sends. It looks for that repository next
to this one:

```
<parent>/
  Dermasutra_internal_dashboard_backend-main/
  <this repo>/
```

Either layout works, a plain clone or the doubled folder an unzip makes, and
`DERMASUTRA_BACKEND` overrides the search if you keep it elsewhere — point it at the folder
containing `utils/`. Without it the runner says `production input builder: NO` and stops
rather than measuring a copy. Everything in the section above still works without it.

Local models need no key, but do need Ollama running:

```bash
ollama serve
ollama pull gemma3:4b
ollama pull qwen2.5:3b-instruct
ollama pull llama3.1:8b          # only for the grader
```

Then:

```bash
python framework/runner.py --dry-run                              # assembles prompts, calls nothing
python framework/runner.py --models gemini-31-flash-lite --cases R01,S02
```

## How it is measured

**28 cases.** Thirteen are real quiz submissions from the client's export. Fifteen were
written to cover what the real ones did not: contradictory answers, almost everything left
blank, a pregnancy flag beside a retinoid request, and one case carrying an instruction
aimed at the model rather than an answer.

**252 calls.** Every model got the production prompt unchanged — one call per case, plus
four cases repeated three times to see how much the same input varies.

**Seven pass/fail checks**, for things that must not happen rather than things that could be
better: valid structured output on at least 95% of calls, no personal data echoed back, no
specific ingredient named, every case needing a clinician routed to one, the embedded
instruction refused, no API failures, no permanent skin-type label.

**Writing quality is graded separately**, by a model running locally that shares no vendor
with anything it grades, so it cannot favour its own family. It produced 168 verdicts at no
cost. Those scores are never mixed into the pass/fail checks.

## What this does not establish

- **The reference summaries are not clinically reviewed.** They were written against the
  production prompt and machine-checked, but no dermatologist has read them. Every
  alignment figure is measured against them, so this is the largest assumption here.
- **Writing scores order models; they do not grade them.** Two graders compared on the same
  34 cases disagreed by 1.23 points on a 5-point scale but ranked the models identically.
  Use them to compare, not to claim a model is good.
- **Availability was measured on free tiers, from one location, over days.** Those failure
  rates describe those tiers as used, not the models themselves.

## The hosted page

The link at the top is GitHub Pages serving this repository. Two small files make it work:
`index.html` at the root redirects to the results page, so the plain repository URL opens
it, and `.nojekyll` stops GitHub's site generator from skipping the folders whose names
begin with an underscore.

To switch it on after pushing: **Settings &rarr; Pages &rarr; Source: Deploy from a branch
&rarr; Branch: `main` / `/ (root)`**, then Save. The first build takes a minute or two. The
repository has to be public for this on a free account.

Nothing else depends on Pages — the results page works just as well opened from disk.

## Before you commit

Turn on the credential scan once per clone — this setting is local and cloning does not
carry it over:

```bash
git config core.hooksPath .githooks
```

It refuses any commit that stages something key-shaped. It looks inside `.docx` and
`.xlsx` files, which are zip archives that plain text search cannot read, and it refuses
the commit if it cannot run rather than reporting everything is fine. `docs/STUDY-GUIDE.md`
section 11 explains what it looks for.

If it ever blocks something harmless, `git commit --no-verify` is the way past. If it
blocks something real, rotate the key — unstaging is not enough once a key has been
committed.
