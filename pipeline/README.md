# The analysis pipeline (`cv_prototype/pipeline`)

Takes three facial photographs and the existing questionnaire's answers, and
writes the structured report the dashboard in `../web` reads.

```
load and validate  ->  landmarks and pose  ->  image quality
                   ->  per-view detection  ->  cross-view fusion
                   ->  severity            ->  questionnaire context
                   ->  optional summary    ->  report
```

## Setup

```powershell
python -m venv cv_prototype\.venv
cv_prototype\.venv\Scripts\python.exe -m pip install -r cv_prototype\requirements.txt
cv_prototype\.venv\Scripts\python.exe -m pipeline.fetch_model
```

`fetch_model` downloads MediaPipe's `face_landmarker.task` (3.8 MB) into
`models/`, which is gitignored. It is the same file the browser side already
loads at runtime (`skin-map-demo/web/photo.js`).

## Run

```powershell
cv_prototype\.venv\Scripts\python.exe -m pipeline.run --front front.jpg --left left.jpg --right right.jpg --answers answers.json --out web\data\run.json
```

Then open the dashboard at `?report=data/run.json`. Tests:

```powershell
cv_prototype\.venv\Scripts\python.exe -m pytest
```

## The optional summary

Off unless `--llm` is passed, and the report is complete without it. Two
providers:

```powershell
# local, nothing leaves the machine, no key
... --llm --llm-provider ollama --llm-model gemma3:4b

# hosted, reads GEMINI_SKIN_SUMMARY_MODEL and GEMINI_SKIN_SUMMARY_API_KEY from .env
... --llm --llm-provider gemini
```

`ollama` is the default; `DERMASUTRA_LLM_PROVIDER` changes that. The hosted
provider reuses the two variables the Lambda and the skin-map demo already read,
from the same gitignored
`Dermasutra_internal_dashboard_backend-main/.../.env` (override the file with
`DERMASUTRA_ENV_FILE`), so a key is configured in exactly one place. It is read
from the environment only, never taken as an argument, never logged, and
scrubbed out of any provider error text that reaches the report.

Either way the model gets **structured findings only** — labels, counts,
confidences, region names, the quality status and the mapped questionnaire
fields, as one JSON text part. No photograph is read by `llm.py` at all, and the
questionnaire adapter has already dropped name, email, phone, referral source
and location. The summary lands in `llm_interpretation.summary` and nowhere
else: it cannot add, remove, relabel or re-score a finding, because the findings
are built before it runs and are not passed back through it. A summary that
diagnoses or advises is **dropped, not edited** (`llm.FORBIDDEN`).

Section 16 says process locally where practical, which is why `ollama` is the
default and `gemini` is per-run. Hosted inference means those findings left the
device, so the report's note says so and the dashboard prints the note under the
summary rather than hiding it.

**The hosted free tier is slow and often busy.** A thinking model spends most of
its token budget invisibly before the first byte, so one attempt is allowed four
minutes (`GEMINI_TIMEOUT_SECONDS`) and 429, 503 and read timeouts are retried
three times, twenty seconds apart. A 400 or a 403 is not retried: a wrong
request or a bad key will not fix itself. There is no automatic fallback to a
second model — when the configured one stays busy, the report says exactly that
and `--llm-model` names another by hand.

## What it can and cannot claim

The detectors are **classical colour and texture measurements**, versioned
`heuristic_v0`. There is no trained lesion model in this pipeline, and the
labels it is allowed to reach are limited to match:

| It measures | So it can report |
| --- | --- |
| Where skin is darker than the skin around it | A pigmented macule — darker, flat, discrete. Not *why* it is dark. |
| Where skin is redder than the skin around it | A papule-like lesion or post-inflammatory erythema, as a weak split on contrast. |
| Very small dark specks in sebaceous sites | Open-comedone-like lesions. |
| Regional redness, lightness variation, high-frequency texture, specular area | Diffuse erythema, uneven pigmentation, scaling, surface shine. |
| Under-eye lightness against the same side's cheek | Periorbital darkening. |

**It never reports pustules, nodules, cysts or scars.** Those need elevation,
firmness or surface relief, none of which an RGB photograph carries — and a
pustule's bright centre is the same pixels as glare on oily skin, which the
ontology lists as the confounder. `tests/test_contracts.py` enforces that those
labels cannot be emitted. A trained detector may add them later; a colour
threshold may not.

Other limits, all carried into the report rather than left here:

- Lesions under about 1% of face width are not resolved at a typical capture.
- Regional findings mark where a face is **most** affected, not everywhere it is
  affected: each has to stand out from the rest of the same face.
- No pigmented lesion is screened for malignancy.
- Confidences are raw scores, comparable within one run, never calibrated.
- Severity labels come from the ontology's own prototype scales, every one of
  them `validated: false`.

## Modules

| Module | What it does |
| --- | --- |
| `schemas.py` | Pydantic contracts for the report and the intermediate observation. Extra fields are rejected. |
| `paths.py` | Where the shared ontology, region map and model live. |
| `regions.py` | Loads `web/data/regions.json`, builds the face frame, places a point into a subregion. |
| `ontology.py` | Loads `web/data/ontology.json`. An unknown label raises rather than passing through. |
| `imaging.py` | Decode, validate, drop EXIF, cap size, build the skin mask. |
| `landmarks.py` | MediaPipe wrapper, pose estimate, view/pose agreement. |
| `quality.py` | The nine quality checks, their thresholds and their messages. |
| `detect.py` | The `heuristic_v0` detectors. |
| `fusion.py` | Cross-view merge. Counts are maxed, never summed. |
| `severity.py` | Per-condition scales. No universal score. |
| `questionnaire.py` | Read-only adapter for the existing questionnaire. |
| `report.py` | Status decisions, differentials, the acne pattern, assembly. |
| `llm.py` | Optional summary of the structured findings — local Ollama or hosted Gemini. |
| `run.py` | CLI. |

## Design decisions worth knowing

**The subregion is the correspondence unit.** Nothing here claims lesion-level
correspondence between views. Two views of one cheek see the same spots, so a
merged count is the **maximum** across views, never the sum. A finding seen in
one view says so and carries no cross-view confidence; a finding one view saw
and another looked at and missed is marked as a disagreement.

**Questionnaire answers never touch classification.** No function in
`questionnaire.py` is called by `detect.py` or `fusion.py`. It annotates findings
the images already produced, so a user who reports acne cannot make the detector
see acne. It also drops name, email, phone, referral source and free-text
location before anything else sees them.

**Blurring is mask-aware.** A plain Gaussian drags the background across the
face outline, and the blurred step then reads as a large colour difference
*inside* the face — which is how a jawline lesion gets lost in a false ring of
"findings" at the silhouette. Every blur here is a normalized convolution over
the skin mask.

**Eyes, brows and lips are cut out.** They are not skin. Left in, they are dark
"lesions" and red "erythema" in every single photograph. Eyelid and brow
subregions are also skipped by the texture detector, because lashes and brow
hair dominate the high-frequency signal there.

**A degraded view is not a disqualified view.** Only focus, exposure, resolution
and face visibility can make a view unusable. Compression, shadow and a wrong
angle degrade it: the findings stand with a caveat, because those faults do not
make a lesion less present. Only focus and resolution — the faults that affect
whether something was *seen* — demote findings to low confidence.

**Thresholds are stated, not hidden.** Every cut-off is a module constant with
the reasoning next to it, and the numbers behind each decision are kept on the
observation and in `quality.measurements`, so a later calibration pass has data
to work from. They were set by measuring the sample photo sets, not by eye on
one image — but they are engineering defaults, not validated cut-offs.

## What is not built

Phases 6 and 7 of the master prompt beyond what is here: no training or
evaluation scripts, no datasets, no model cards, no HTTP API (the CLI writes a
file the dashboard reads). `llm.py` has been run live against the hosted
provider (the summary in `web/data/run_sample.json` is real output from
`gemma-4-26b-a4b-it`), but **not** against a local Ollama instance; that path is
unit-tested against canned responses only.
