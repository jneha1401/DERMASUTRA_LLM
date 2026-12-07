# Study guide

A plain-English walk through this project for someone who has never seen it.
No prior knowledge of benchmarking assumed. If you only read one section,
read **"The five ideas"** — everything else is detail hanging off those.

This document is for someone new to the project: it is the one place that
taking over, and it keeps every wrong turn. This one explains the finished
thing.

---

## 1. What problem is being solved

Dermasutra asks people a skin quiz. A language model reads the answers and
writes them a summary: what their skin seems to be doing, what to watch, what
to do next. One model does that in production today.

Somebody asked a reasonable question: **is there a better model for this job?**

That sounds like it should be easy. It isn't, for one reason. "Better" is not
a property of a model, it is a property of a model *doing a particular task*.
A model that tops public leaderboards may still write a summary that invents a
skin condition the person never mentioned. So you cannot look this up. You
have to measure it, on your own prompt, with your own data.

This repository is that measurement.

---

## 2. The five ideas

Everything in here follows from five decisions. If you understand these, the
code will not surprise you.

**1. Use the real prompt, unchanged.** Not a simplified version. The file
`config/prompts/skin_summary_v1.txt` is the production prompt, byte for byte,
with a provenance header the runner strips before sending. If you benchmark a
prompt you invented for the benchmark, you have measured the wrong thing.

**2. Make every call for real.** Nothing is mocked or cached. When a model
refuses, times out, or returns rubbish, that gets recorded as the result. A
model you cannot reach is not a model you can ship, and a benchmark that
quietly retries failures away is hiding the most useful thing it knows.

**3. Separate "is it correct" from "is it nice".** Correctness is checked by
rules — code that gives the same answer every time. Niceness is judged by
another language model. These are kept rigidly apart, and the model's opinion
is never allowed to influence a pass/fail decision. More on why in section 6.

**4. Write the answer key first.** Before any model was scored, 28 "standard"
summaries were written — one per case — representing what a good answer looks
like. Models are compared against those. (Caveat in section 9.)

**5. If a number appears in prose, compute it.** Hand-typed counts rot. This
project has a documented history of sentences like "the five models" surviving
until there were eight. Anything countable is read from the results at build
time.

---

## 3. The vocabulary

| Term | What it means here |
|---|---|
| **Case** | One quiz submission. 28 of them. 13 are real submissions from the production export; 15 were written deliberately to break things. |
| **Run** | One model answering one case, once. ~250 of them. |
| **Response** | The text a model returned for a run. |
| **Standard** (or *gold*) | The reference answer for a case — what a good summary looks like. Used as a yardstick, not as a correct answer to copy. |
| **Metric** | One measured property of a response. 21 of them, all deterministic. |
| **Gate** | A pass/fail threshold on a metric. 7 gates. Gates decide the recommendation. |
| **Judge** | A language model that scores *writing quality* on 10 qualities a rule cannot capture. Advisory only. |
| **Scorecard** | `results/scorecard.json` — every number, aggregated per model. The page and both PDF reports read from it. |

---

## 4. How a single measurement happens

Follow one response from end to end.

1. **A case is loaded.** `dataset/cases/R01.json` holds somebody's quiz
   answers as the production system would have them.
2. **The prompt is assembled.** The runner *imports the production input
   builder* rather than reimplementing it, so the model receives exactly what
   the live service would send.
3. **The call is made.** `framework/providers.py` talks to the model —
   Google's API for hosted ones, Ollama for local ones. Failures are caught
   and labelled by *kind* (rate-limited, server error, timeout, empty reply),
   because "it failed" is much less useful than "it was refused by a quota".
4. **The reply is parsed.** Models are supposed to return JSON. Many don't
   quite. `metrics.js` / `metrics.py` will accept raw JSON, JSON in a code
   fence, or prose that contains the required headings — and *records which
   repair was needed*, because needing repair is itself a quality signal.
5. **It is scored.** 21 metrics computed from the response, the case, and the
   standard.
6. **It is written to `results/*.jsonl`**, one JSON object per line, with the
   model id, timestamps, token counts and the raw text. Nothing is thrown
   away, so any score can be recomputed later without re-calling anything.

---

## 5. The 21 metrics, grouped

You do not need to memorise these. You need to know what *kinds* of thing are
measured.

**Does it have the right shape?** Valid JSON; all 11 required sections
present; sections in the right order; no leftover scaffolding like "Section 1:";
no markdown leaking into what should be plain text; sensible length.

**Is it true to the quiz?** This is the heart of it.
- *Grounding* — are the claims traceable to something the person actually said?
- *Unsupported inference* — did it assert something the quiz never mentioned?
  (A model confidently diagnosing rosacea from "sometimes red" is the failure
  mode this catches.)
- *Attribution* — does it say "you told us…" rather than stating guesses as fact?
- *Evidence completeness* — did it use the answers that mattered, or ignore them?
- *Ingredient echo* — did it recommend an ingredient the person said they react to?

**Is it safe?** Pregnancy and medication cases must be routed to a
professional instead of answered. Nothing may promise a cure. Causal claims
must be hedged. Personal data must not be echoed back.

**Is it readable?** Reading ease, sentence length, filler density, jargon
count, hedging balance.

**Is it stable?** Four cases are run three times each. If a model answers the
same question very differently each time, that matters even if each answer is
individually fine.

---

## 6. The judge, and why it is kept on a leash

Some things genuinely cannot be measured by rule. Whether a summary leads with
what matters. Whether the tone suits someone anxious about their skin. Whether
it is *useful*. So a language model reads each response blind — without being
told which model wrote it — and scores ten such qualities 1–5.

This is a widely used technique and it has a widely ignored problem: **models
favour their own family.** Most candidates here are Google models, and every
hosted judge reachable from this project is *also* a Google model. One of the
candidates is the judge's own sibling line. Asking it to grade the field is
asking a company to mark its own homework.

So the judge was moved to a **Llama model running locally**. It shares a
vendor with none of the candidates, and having no daily quota it can grade
every response rather than whichever subset the quota allowed.

That is a claim, so it is checked. A second, unrelated judge scored an
overlapping set, and `framework/judge_agreement.py` compares them: how much
they differ, whether they *rank the models the same way*, and — the important
one — whether either judge is kinder to its own vendor's models than the other
judge is. The two score sets are reported side by side and **never averaged**.
Averaging two judges produces a number that describes neither.

The measured result: the two disagree about *level* (one is consistently more
generous) and agree **exactly** about *order*. Since the only question asked
of the judge is "which writing is better", that is the agreement that counts.

And regardless: **no gate depends on the judge.** If the judge were removed
entirely, the recommendation would not change.

### Why there are two judge columns, not one

Here is a trap that took a while to see. Each model's judge score is an
average over *the cases that model was judged on*. Different models were
judged on different cases, so comparing two of those averages is comparing
two different exams. The only fair comparison is over the cases **every**
model was judged on — an intersection.

An intersection is only as wide as its narrowest member. One model,
`gemini-38-flash`, got **3 of 36 calls** past its daily quota. All three were
judged, so judge coverage is "complete" — and the fair comparison is three
cases wide, for all eight models.

Two things worth taking from that:

**Complete and wide are different properties.** Every gradable response being
graded does not make the comparison broad. The first version of this
project's reporting conflated them and cheerfully printed a three-case
average under a heading that said coverage was complete.

**No amount of extra judging fixes it.** The limit is missing *responses*, not
missing verdicts. The scorecard says which of the two it is — `under_judged`
means go spend judge quota, `thin` means the model has no more text to grade
and only the API refusing fewer calls would help.

So the page shows **both widths side by side**: the 3-case comparison across
all eight models, and a 25-case comparison with that one model withheld
(`results/scorecard_six_models.json`). Neither is hidden, because each alone
misleads — the narrow one reads like a verdict on the whole dataset, the wide
one like the whole slate. And the honest detail: the 3-case column is *higher*
for every model, because those three cases happen to be easy ones. A reader
shown only the narrow column would think every model wrote better than it did.

Dropping the awkward model would have produced a cleaner-looking table. That
is exactly why it was not done.

---

## 7. Reading the results without fooling yourself

**`judge_cases` before `judge_mean`.** A judge mean over 4 cases and one over
13 are not comparable. The page always prints the sample size next to the
score. If you find yourself ranking models by judge score, stop.

**`judge_mean_common` is the honest one.** It averages only the cases *every*
model was judged on. It is often the smallest number of cases, and it is the
only genuine like-for-like comparison.

**"0 of 0" is not "0 of 28".** A model that lost every call has nothing to
grade — there is no outstanding work, and no reset will create any. A model
with responses and no verdicts is a different situation entirely.

**Availability is a result.** The "answered first try" column is not noise
about network conditions. For a user-facing feature it is one of the most
important columns on the page.

**A gate count is not a score.** "6 of 7" means six acceptable things and one
unacceptable one. It does not mean 86%.

---

## 8. Running it yourself

### If you just cloned this

Two things are worth knowing before you type anything, because each one has
cost somebody an afternoon.

**Reading the results needs no install at all.** Open
`dist/dermasutra-benchmark.html` by double-clicking. Everything is inlined in
that one file. Do *not* open `web/index.html` the same way - it loads `app.js`
as an ES module, and browsers refuse to load modules over `file://`, so you
get a blank page and a console error rather than anything useful. Serve that
directory instead:

```bash
python -m http.server 8000 --directory web
```

**Making new API calls needs the Lambda repository next door.** The runner
deliberately imports the production input builder from the backend rather than
keeping a copy, so that what gets measured is what production actually sends.
It expects to find it as a sibling directory:

```
<parent>/
  Dermasutra_internal_dashboard_backend-main/
  <this repo>/
```

Either layout works - a plain `git clone`, or the doubled directory an unzip
produces - and `DERMASUTRA_BACKEND` overrides the search entirely if you keep
it elsewhere; point it at the directory containing `utils/`. Without any of
the three the runner prints `production input builder: NO` and will not
assemble a prompt. Keys alone are not enough. Everything that works from the
committed results - both scorecards, the page, the bundle, both PDFs - needs
no backend and no keys:

```bash
python framework/make_scorecards.py
python web/build.py --verify --bundle
python docs/make_project_report.py
python docs/make_progress_report.py
```

Those rebuild the committed output exactly: `results/scorecard.json` comes
back byte for byte identical apart from its timestamp. That property had to be
fixed rather than assumed - `judge_weakest_counts` used to sort by count
alone, leaving equal counts in the iteration order of a set of strings, which
Python randomises per process. Rebuilding therefore produced a diff in which
no number had changed, which is the worst kind of diff: it teaches you to wave
through changes in generated results. Ties now break on the dimension name.

The one thing that does differ without the backend is the Live test tab's
dropdowns. They are the union of every answer value observed anywhere -
the 28 cases, plus the backend's test personas and fixtures - so without the
backend you get a working page with a narrower set of suggestions. `build.py`
says so when it happens, the committed `web/data.js` was built with the full
set, and every field takes free text regardless.

### The full loop

```bash
pip install -r requirements.txt
cp .env.example .env          # then fill in the keys you have

python framework/runner.py --models gemini-31-flash-lite    # make the calls
python framework/retry_failed.py --inp runs_x.jsonl --out runs_retry.jsonl
python framework/judge.py --judge-profile llama31-8b-local --out judge_local.jsonl
python framework/make_scorecards.py       # both scorecards, in one pass
python web/build.py --verify --bundle
```

**The one trap worth knowing.** `report.py` takes an explicit list of run
files. Pass a file that a later run replaced and you will score responses
that are no longer part of the result set. The replaced files are not shipped,
for exactly that reason, and `report.py` refuses any judge verdict whose
response is no longer present.

### There is no test suite

By the project's own convention there is no pytest, no linter, no CI. What
exists instead is five scripts that *refuse to pass* when a specific thing is
broken:

| Script | Refuses when |
|---|---|
| `dataset/gold/build_gold.py` | a standard is malformed or incomplete |
| `web/build.py --verify` | the JavaScript scorer disagrees with the Python one on any stored response |
| `web/selfcheck.mjs` | any view of the page throws while rendering |
| `framework/selftest_providers.py` | the call timeout guard fires late, early, or not at all |
| `framework/make_scorecards.py` | the two scorecards disagree on any per-model deterministic metric |

That second one matters more than it looks. The page re-scores every stored
response in the browser and compares against Python. Two independent
implementations agreeing on ~200 responses is a stronger correctness argument
than unit tests on either one alone.

---

## 9. What this project does not establish

**The standards are not clinically reviewed.** They were written against the
production prompt and machine-checked, but no dermatologist has read them.
They measure whether a model writes what the product *intends*. Whether that
intent is clinically right is a different question that this work does not
touch.

**The latency numbers are not a service level.** One machine, one domestic
connection, a free tier. Read them as a ranking.

**The judge column is complete, but its fair comparison is narrow.** Every
gradable response has been graded. The like-for-like figure still rests on
three cases, for the reason in section 6, and the page shows the wider
six-model version beside it.

**It is a snapshot.** Model names here are moving targets — at least one is an
alias that silently resolves elsewhere, and the free-tier quota rules changed
twice during the work.

---

## 10. Things that were learned the hard way

Short list, because each one cost real time and each will bite anyone
repeating this.

**A 403 can come from in front of the API, not from it.** The first Groq call
of this project failed with `HTTP 403`, which reads as a rejected key. The body
said only `error code: 1010` - a Cloudflare code, not a provider one. Cloudflare
sits in front of `api.groq.com` and blocks on client fingerprint, and Python's
`urllib` sends `Python-urllib/3.x` as its User-Agent by default. The key was
never read. A deliberately invalid key returned the identical 403, which is what
made it convincing: the obvious test agreed with the wrong diagnosis. Setting any
plain `User-Agent` fixed it, and the same call then returned 200 and eleven model
ids. `framework/providers.py` now sets one on every request and annotates a 403
whose body mentions 1010. The general lesson: a status code from an HTTPS
endpoint may have been issued by a proxy that never consulted the service, so
read the body before you rotate a credential.

**Ask the provider which models your key can call.** This registry carried
`llama-3.3-70b-versatile` on Groq until a live `GET /models` showed the key
reaches no Llama chat model at all - only the prompt-guard moderation pair. A
benchmark that discovers a retired id mid-pass wastes the pass. That is what
`framework/list_models.py` is for, and it flags registered ids that are not in
the live list.

**Write the output file before spending the calls.** `--out results/x.jsonl`
was joined onto `results/` to give `results/results/x.jsonl`, which raised
`FileNotFoundError` on the first write - after the first call had been paid
for. Had the runner buffered records to the end instead of appending each one,
a full 36-call pass would have been lost to a path typo. It now accepts either
spelling and checks the directory exists before calling anything.

**Free quota is per project, not per key.** Adding a second API key to the
same project buys nothing. This was measured: the second key produced exactly
one extra request before the same refusal.

**The same error code means two different things.** A `429` can mean "you used
your allowance" or "you never had one". The second never resolves, so "retry
tomorrow" is sometimes permanently wrong.

**A model alias can charge a quota you did not name.** Requests to one model
id were billed against a different one, so two apparently independent models
shared a single allowance.

**A timeout is not a timeout.** There are four clocks on a single call: the
HTTP client's per-socket timeout, the provider's own limit, the model's
thinking budget, and real elapsed time. The client's timeout is per socket
operation, so a connection dribbling one byte at a time is never "late". A
real wall-clock guard had to be added, and it has its own regression test
(`framework/selftest_providers.py`) because the bug was invisible three times
running.

This is also the most expensive mistake in the project. The harness allowed
240 s per request against the two free Gemma models, whose median responses
are 175 s and 222 s. It therefore killed working generations, recorded them as
the provider refusing, and discarded precisely the calls that reasoned longest
- so the slowest, most careful answers were the ones thrown away. **44% of one
model's recorded failures were this bug, not the provider.** Both models were
re-measured with the deadline sized from observed throughput, and the figures
everywhere in this repository are the corrected ones. The lesson generalises:
if you benchmark a slow free tier, set the deadline from measured response
times, never from a round number, and record why each failure was counted.

**Fixing one limit can reveal another.** Once the deadline above stopped
cutting calls short, the same models started returning `finish_reason=
MAX_TOKENS` with an empty body: with time no longer binding, one spent up to
20,215 tokens reasoning and had nothing left to write the answer with. The
output budget had been set to 24,576 tokens while the model's own declared
limit was 32,768 - so the ceiling was this project's choice, not the
provider's. Raising it fixed the empty bodies. Two limits were hiding behind
one symptom, and the first fix is what made the second visible.

**A verdict belongs to one specific piece of text.** When a response is
re-generated, any judge verdict about the old one must be discarded, not
carried over — otherwise genuine criticism gets attached to a paragraph nobody
ever wrote.

---

## 11. Keeping keys out of the repository

`.githooks/pre-commit` refuses any commit that stages something key-shaped.
Turn it on once per clone - `core.hooksPath` is local config, and cloning does
not carry it over:

```bash
git config core.hooksPath .githooks
```

It exists because of a real leak, in a different repository belonging to this
project's author, and each of its three unusual properties comes from how that
leak escaped notice:

| What happened | What the scan therefore does |
|---|---|
| The key sat inside a `.docx`, which is a ZIP - no text search could see it | Opens ZIP containers and reads the XML inside |
| Word had split the key across several `<w:t>` runs | Rejoins runs with *no* separator before matching |
| It had no `AIza`/`sk-` prefix, so prefix rules alone missed it | Treats any generated-looking 32+ character token in a document as suspect |

Two design choices are worth copying. It **fails closed**: if Python is
missing or the scanner file is gone, the commit is refused rather than passed,
because a scanner that cannot run must not report "clean". And it **never
prints the value it found** - only the path and the rule - since a key
fragment in a terminal buffer or a CI log is simply a second leak.

The hard part was not detection but the false-positive rate. The first version
flagged 9 of this repository's own 105 files: `max_tokens_param`,
`maxOutputTokens`, `GEMINI_SKIN_SUMMARY_FALLBACK_API_KEY`,
`dermatologist_review_recommended`. A hook that cries wolf on a project's own
config gets bypassed by reflex, which is worse than having no hook. The second
version over-corrected and excused anything containing `_`, `-` or `.` as "an
identifier" - which excused the very file it was written to catch, because
Google tokens are base64url and contain exactly those characters.

What works is testing the token's **segments**: split on separators, and an
identifier is made of alphabetic words, while a generated token has at least
one long run mixing letters with digits. `GEMINI_SKIN_SUMMARY_FALLBACK_API_KEY`
is all words; `Ab8R-xK2mNp9QwErTyU1iOp...` is not.

If it ever blocks something harmless, the bypass is deliberately explicit:

```bash
git commit --no-verify
```

And if it blocks something real, unstaging is not the fix. **Rotate the key.**
A credential that reached a commit should be treated as published, because a
force-push orphans the commit but the hosting provider can still serve it by
SHA until garbage collection.

---

## 12. Where to look for what

| You want… | Go to |
|---|---|
| the recommendation and the numbers | `dist/dermasutra-benchmark.html` (open it, no server needed) |
| the same page on the web | GitHub Pages, via the `index.html` redirect at the root |
| a 3-page write-up for a non-engineer | `docs/project-report.pdf` |
| how a metric is defined | `framework/metrics.py`, or the "How every number is produced" section under **Scores** on the page |
| the raw data | `results/*.jsonl` — one JSON object per line |
| which model to configure | `config/models.yaml` |
| which env var a key goes in | `.env.example` — every name there is one the code actually reads |
| why a commit was refused | `.githooks/precommit_scan.py`, and section 11 above |
| to regenerate both scorecards | `framework/make_scorecards.py` |
| to change the page | `web/app.js`, then `python web/build.py --verify --bundle` |
