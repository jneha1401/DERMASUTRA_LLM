# Results dashboard (cv_prototype/web)

The webpage from the master prompt in `cv_prototype/prompts/`: sections **7 (3D facial
mapping)** and **10 (results dashboard)**, plus the parts of 4, 5B, 9, 15 and 16 the page
has to honour to display a report honestly.

The page reads one structured report and renders it; it computes nothing clinical of its
own. Reports come from [`../pipeline`](../pipeline/README.md), which analyses three
photographs and writes one. `data/run_sample.json` is real output from that pipeline, summary included;
`data/sample_report.json` is a hand-written fixture, and the page labels it as such.

## Run it

```bash
python -m http.server 8791 --directory cv_prototype/web
```

Then open <http://localhost:8791>. It must be served over HTTP — ES modules and `fetch`
do not work from `file://`. There is also a `cv-prototype-dashboard` entry in
`.claude/launch.json`.

Query parameters:

| Parameter | Effect |
| --- | --- |
| `?report=<url>` | Render a different report file instead of `data/sample_report.json`. Try `?report=data/run_sample.json` for real pipeline output. |
| `?map=2d` | Force the flat diagram instead of the 3D face. |

## What is on the page

- **Overview** — finding count, category count, regions involved, photograph-quality
  status, most prominent findings, assessment limitations, and whether the optional LLM
  layer was used — with its note, which names the provider and says whether anything left
  the device. Deliberately **no single "skin health score"**: there is no defensible
  definition for one here.
- **Finding map** — the 3D face. Rotate, zoom, pan, preset front / three-quarter / profile
  views, per-category toggles, a severity filter, a switch for low-confidence findings,
  and an overlay of the anatomical subregion boundaries. Click a marker for detail.
- **Finding detail** — everything section 10D asks for, including all six confidences
  reported separately, the severity scale and its stated limits, questionnaire context
  kept visibly apart from image evidence, differentials, and what the label relies on.
- **Anatomical breakdown** — one row per finding, computed from the report, plus the
  subregions that were not assessed and why.
- **Category summaries** — findings grouped into acne, pigmentation, inflammatory,
  texture, scarring, vascular and other.
- **Photographs and quality** — per-view quality checks, pose, and actionable messages.
- **Questionnaire context** — the adapter's output, read-only, using the existing
  questionnaire's own field names.
- **Safety and limitations** — escalation guidance and the disclaimer.
- **Export** — "Export report (PDF)" prints through a print stylesheet that drops the
  controls and adds a still of the map as currently displayed; "Download JSON" saves the
  report as rendered.

## Files

| File | What it is |
| --- | --- |
| `index.html` | Page shell. |
| `styles.css` | All styling, including the print stylesheet. |
| `js/app.js` | Loads the report, renders every section, owns filters and selection. |
| `js/regions.js` | Loads the region map and places findings in the face frame. |
| `data/regions.json` | The anatomical region map, v0.1.0 — 9 regions, 48 subregions, anchored to face-mesh landmark indices. **Shared with the Python pipeline**, which reads this same file. |
| `js/face3d.js` | The 3D face: mesh, landmark-anchored projection, markers, picking. |
| `js/facemap2d.js` | The 2D fallback diagram, from the same anchors. |
| `data/ontology.json` | Skin-finding ontology v0.1.0 — categories, entries, severity scales. |
| `data/sample_report.json` | Illustrative report fixture. Hand-written, clearly labelled as sample in the UI. |
| `vendor/head/` | Standardised head mesh and its 468 landmark positions, copied from `skin-map-demo`. MakeHuman base mesh, CC0 — see `ATTRIBUTION.md`. |

## How a finding reaches the face

1. The report assigns the finding an `anatomical_region_id` and a `subregion_id`.
2. `regions.js` gives that subregion its anchor landmark indices, an optional nudge inside
   the face frame, and a nominal extent.
3. `vendor/head/landmarks.json` says where each of the 468 face-mesh points sits on this
   particular head, in the head's own normalised scale.
4. The anchor positions are averaged, nudged, lifted off the surface and cast back down
   along the surface normal, so the marker lands on skin.

A finding with no `subregion_id` is **not** drawn at a guessed position. The page says how
many such findings exist and lists them in the tables instead.

Marker vocabulary: solid dot = localized finding; soft patch = diffuse finding; dashed
outline = low confidence, insufficient evidence, or could not be assessed.

### Left and right

Anatomical, always — the subject's own left and right. In this landmark set the subject's
right is negative x (index 33, the right eye's outer corner, sits at x < 0). The viewer
faces the model, so the subject's left appears on the right of the screen, and both the 3D
stage and the 2D diagram label the sides.

## Stated limitations

- The head is a **standardised stock mesh**, not a reconstruction of anyone's face. Three
  photographs do not determine a personal face shape and nothing here attempts it. Markers
  are anatomically anchored overlays on a generic surface, which is what section 7 permits
  for a first implementation — the design keeps personalised reconstruction addable later.
- The ear and neck subregions sit outside the 468-point face mesh. They are anchored
  approximately, marked `assessable: false`, and drawn in a muted colour when boundaries
  are shown.
- Confidences are raw pipeline scores shown to two decimals, never combined into one
  number and never presented as calibrated probabilities.
- Severity labels come from condition-specific prototype scales defined in the ontology,
  each carrying its own `validated: false` and a limitations string. They are not IGA,
  GAGS, EASI, SCORAD or any other published clinical grade.
- `data/sample_report.json` is a hand-written fixture. The page shows a banner whenever
  `data_status` is `"sample"`, so demo data can never be mistaken for model output.

## Wiring a pipeline to it

Produce a report matching `data/sample_report.json`'s shape with
`data_status: "model_output"` and point the page at it with `?report=`. The page checks
`ontology_version` and `region_map_version` against what it has loaded and shows a banner
when they disagree, rather than silently mismatching labels.

`../pipeline` does exactly this; `pipeline/schemas.py` holds the typed contract. Nothing
else is needed: the page does no analysis, loads no photographs, and sends nothing
anywhere.
