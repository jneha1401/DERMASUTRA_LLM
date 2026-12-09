# Master Prompt: Multimodal AI Skin Analysis and 3D Facial Condition Mapping

## Instructions to Claude Code

Act as a senior computer-vision engineer, ML researcher, full-stack
architect, 3D graphics engineer, and careful dermatology-AI researcher.

Build a comprehensive, modular prototype of a multimodal facial skin
analysis system. The goal is to identify **visible skin findings**,
classify their likely morphology and possible associated conditions,
estimate their affected regions, and map them onto an interactive 3D
facial model.

This is not a basic acne classifier. It must support multiple
simultaneous findings, localized lesions, diffuse skin changes, multiple
facial views, uncertainty, and an extensible condition ontology.

Work incrementally. First inspect the existing repository and report its
structure, existing components, available datasets, and current
implementation. Do not overwrite existing working functionality. Then
propose an implementation plan and execute it in coherent phases. Create
working code, tests, documentation, and setup instructions---not merely
pseudocode or a design document.

------------------------------------------------------------------------

# 1. Existing Questionnaire Integration --- Do Not Rebuild

The user questionnaire and quiz are already predefined and implemented
separately.

**Do not create, recreate, redesign, extend, or duplicate the
questionnaire.**

Do not: - Add new quiz questions. - Add lifestyle questions or
medical-history questions. - Modify existing question wording, answer
options, scoring, or UI. - Create another questionnaire or form. -
Duplicate questionnaire functionality in the new application.

Instead:

1.  Inspect the repository and locate the existing questionnaire
    implementation and its integration point.
2.  Identify its existing answer schema, field names, response formats,
    IDs, and data structure.
3.  Preserve the existing questionnaire UI and behavior exactly.
4.  Consume the existing questionnaire responses as structured JSON.
5.  Create an adapter/mapping layer that maps existing answer fields to
    relevant skin-analysis context.
6.  Handle missing, skipped, unknown, and null answers safely.
7.  Pass the mapped responses to the analysis pipeline as supporting
    context.
8.  Keep questionnaire evidence distinct from image-derived evidence.

The computer-vision pipeline must analyze the photographs independently.
Questionnaire answers must not force a visual classification or override
image evidence.

If the questionnaire is in another repository or is not accessible, ask
me for its location. Do not invent a replacement.

The main development focus is computer vision, skin-finding detection,
segmentation, multi-view analysis, anatomical localization, 3D facial
mapping, and optional Gemma integration.

------------------------------------------------------------------------

# 2. Core User Workflow

Implement the following workflow around the existing questionnaire:

1.  The user completes the already-existing questionnaire in its
    existing interface.
2.  The user uploads:
    -   One front-facing facial photograph.
    -   One left-side facial profile.
    -   One right-side facial profile.
    -   Optional additional photographs, if supported.
3.  The application validates image quality and face visibility.
4.  Each image is processed independently by the computer-vision
    pipeline.
5.  Facial landmarks and anatomical regions are identified.
6.  Visible skin findings are detected, classified, and segmented.
7.  Findings from the different views are reconciled without
    double-counting the same lesion.
8.  The existing questionnaire responses are incorporated as contextual
    evidence.
9.  An optional LLM layer may summarize structured evidence and explain
    possible interpretations.
10. Findings are mapped to an interactive 3D facial surface.
11. The user explores a dashboard containing the 3D face, condition
    overlays, anatomical breakdown, and a detailed report.

The system must clearly distinguish: - Directly observed visual
findings. - User-reported symptoms or history from the existing
questionnaire. - Model-generated classifications. - Possible associated
conditions. - Uncertain or unobservable information.

------------------------------------------------------------------------

# 3. Image Input, Validation, and Preprocessing

## Required views

Support: - Frontal view. - Left profile. - Right profile.

Allow optional additional views where useful.

## Capture guidance

Provide concise capture guidance without creating a new medical
questionnaire: - Neutral expression. - Face visible and unobstructed. -
Even, diffuse lighting. - No beauty filters. - Avoid heavy makeup where
possible. - Avoid strong shadows and glare. - Camera approximately at
face level. - Sufficient resolution and focus.

## Image quality checks

Build an image-quality module that checks: - Blur and sharpness. -
Exposure and underexposure. - Lighting uniformity. - Strong shadows. -
Face visibility. - Occlusion. - Resolution. - Face orientation and
pose. - Excessive compression. - Whether the requested view is actually
represented.

Return actionable validation messages. Do not silently proceed with an
unusable image.

## Preprocessing

Implement: - Face detection. - Face crop and alignment. - Landmark
normalization. - Color-space conversion. - Optional illumination
correction. - Image resizing while preserving aspect ratio. - Metadata
handling and removal of unnecessary EXIF data.

Avoid preprocessing that removes clinically relevant color or texture
information. Preserve the original image and record every transformation
applied.

Do not use fixed RGB thresholds as universal disease rules.

------------------------------------------------------------------------

# 4. Comprehensive Skin-Finding Ontology

Create a versioned, hierarchical ontology in machine-readable JSON or
YAML. The ontology must distinguish **morphology**, **visible finding**,
**possible condition**, and **severity**. These are not interchangeable.

For example: - A pustule is a lesion morphology. - Acne vulgaris is a
possible underlying condition. - Post-inflammatory hyperpigmentation is
a possible explanation for a dark mark after inflammation.

Support multiple simultaneous labels and uncertain classifications.
Include synonyms, parent categories, anatomical applicability, expected
visual characteristics, and limitations.

The following list is a coverage target, not a claim that every item can
be diagnosed from ordinary photographs.

## A. Acne and acne-related findings

### Non-inflammatory lesions

-   Open comedones (blackheads).
-   Closed comedones (whiteheads).
-   Microcomedone-like findings.
-   Comedonal congestion.

### Inflammatory lesions

-   Papules.
-   Pustules.
-   Nodules.
-   Cyst-like lesions.
-   Deep inflammatory lesions.

### Acne patterns and severity categories

-   Comedonal acne pattern.
-   Inflammatory acne pattern.
-   Mild acne pattern.
-   Moderate acne pattern.
-   Severe acne pattern.
-   Nodulocystic acne pattern.
-   Acne conglobata-like pattern.

### Sequelae and associated findings

-   Post-inflammatory erythema.
-   Post-inflammatory hyperpigmentation.
-   Atrophic acne scars.
-   Ice-pick scars.
-   Boxcar scars.
-   Rolling scars.
-   Hypertrophic scars.
-   Keloid scars.
-   Acne-associated textural irregularities.

### Acne-like differential patterns

-   Folliculitis-like lesions.
-   Rosacea-like papules and pustules.
-   Perioral dermatitis-like eruptions.
-   Pseudofolliculitis-like lesions.
-   Fungal folliculitis-like patterns.

Do not assume that every papule or pustule is acne.

## B. Pigmentation and color changes

-   Melasma-like pigmentation.
-   Centrofacial melasma-like pattern.
-   Malar pigmentation pattern.
-   Mandibular pigmentation pattern.
-   Post-inflammatory hyperpigmentation.
-   Post-inflammatory erythema.
-   Solar lentigines.
-   Freckles (ephelides).
-   Uneven pigmentation.
-   Diffuse hyperpigmentation.
-   Localized hyperpigmentation.
-   Hypopigmented patches.
-   Depigmented patches.
-   Vitiligo-like patches.
-   Periorbital hyperpigmentation.
-   Perioral hyperpigmentation.
-   Acne-associated dark marks.
-   Sun-associated pigmentation.
-   Mottled pigmentation.

Do not claim to identify epidermal versus dermal melasma from ordinary
RGB photographs. Such subtype distinctions generally require additional
clinical assessment or specialized imaging.

## C. Eczema and dermatitis patterns

-   Atopic dermatitis-like findings.
-   Allergic contact dermatitis-like findings.
-   Irritant contact dermatitis-like findings.
-   Seborrheic dermatitis-like findings.
-   Perioral dermatitis-like findings.
-   Nummular eczema-like patches.
-   Asteatotic eczema-like changes.
-   Lichen simplex chronicus-like thickening.
-   Eczematous patches.
-   Erythematous inflammatory patches.
-   Dry, scaly patches.
-   Lichenification.
-   Crusting and excoriation.

Some listed conditions commonly affect body regions beyond the face.
Only analyze regions actually visible in supplied images.

## D. Rashes and inflammatory eruptions

-   Macular rash.
-   Papular rash.
-   Maculopapular rash.
-   Erythematous rash.
-   Urticaria-like wheals.
-   Allergic-rash-like pattern.
-   Irritant-rash-like pattern.
-   Heat-rash-like appearance.
-   Follicular rash.
-   Vesicular eruption.
-   Pustular eruption.
-   Crusted eruption.
-   Scaling eruption.
-   Localized inflammatory patches.

Do not infer a viral, systemic, or allergic cause from appearance alone.

## E. Rosacea and facial redness

-   Persistent facial erythema.
-   Flushing-like redness.
-   Telangiectasia.
-   Papulopustular rosacea-like findings.
-   Rhinophyma-like textural changes.
-   Central facial redness.
-   Cheek redness.
-   Nasal redness.
-   Diffuse redness.

## F. Scars and skin damage

-   Atrophic scars.
-   Hypertrophic scars.
-   Keloid-like scars.
-   Ice-pick scars.
-   Boxcar scars.
-   Rolling scars.
-   Traumatic scars.
-   Surgical scars.
-   Post-acne scars.
-   Depressed scars.
-   Raised scars.
-   Irregular scar pigmentation.
-   Post-injury textural changes.

## G. Burns and post-burn changes

Potential visible patterns: - Superficial burn-like changes. -
Partial-thickness burn-like changes. - Deep-injury-like changes. -
Post-burn pigmentation. - Post-burn scarring. - Post-burn erythema. -
Post-burn texture changes.

Never determine burn depth or severity conclusively from an ordinary
photograph. Concerning burns require professional assessment; urgent
escalation is appropriate for severe pain, blistering over a large area,
facial or eye involvement, infection signs, or other concerning
symptoms.

## H. Skin texture and surface abnormalities

-   Enlarged pores.
-   Uneven skin texture.
-   Rough skin.
-   Dryness.
-   Flaking.
-   Scaling.
-   Peeling.
-   Visible oiliness or shine.
-   Congestion-like texture.
-   Fine lines.
-   Wrinkles.
-   Crepey texture.
-   Thickened skin.
-   Surface irregularities.
-   Pitted texture.
-   Follicular roughness.
-   Keratosis-pilaris-like texture where anatomically applicable.

## I. Vascular and redness-related findings

-   Telangiectasia.
-   Visible superficial vessels.
-   Localized redness.
-   Diffuse erythema.
-   Persistent redness.
-   Vascular-looking spots.
-   Cherry-angioma-like lesions.
-   Spider-angioma-like patterns.

Do not confirm vascular diagnoses solely from a standard photograph.

## J. Infection-like and other visible findings

-   Impetigo-like lesions.
-   Folliculitis-like lesions.
-   Herpes-like vesicular eruptions.
-   Fungal-infection-like patches.
-   Tinea-like patches.
-   Molluscum-like papules.
-   Viral-wart-like lesions.
-   Milia.
-   Sebaceous-hyperplasia-like papules.
-   Skin-tag-like growths.
-   Epidermoid-cyst-like lesions.
-   Actinic-keratosis-like lesions.
-   Suspicious pigmented lesions.
-   Non-healing or ulcerated lesions.

Never claim to rule out skin cancer. A changing, bleeding, ulcerated,
irregular, or non-healing lesion must be flagged for professional
assessment. Do not provide a definitive benign/malignant diagnosis.

## K. Periorbital and perioral findings

-   Periorbital pigmentation.
-   Under-eye puffiness.
-   Under-eye textural irregularities.
-   Fine lines.
-   Perioral pigmentation.
-   Lip-area dryness.
-   Lip-area dermatitis-like findings.
-   Angular-cheilitis-like findings.

Only analyze what is visible. Do not infer internal causes from
appearance.

## Ontology implementation requirements

For every ontology entry include, where applicable: - Stable ID. -
Display name. - Parent category. - Synonyms. - Morphology type. -
Whether it is a visual finding or possible condition. - Relevant
anatomical regions. - Expected visual cues. - Common confounders. -
Required evidence. - Whether questionnaire context may help. - Whether
it requires specialist confirmation. - Safety or escalation notes. -
Whether standard photographs are sufficient even for a tentative visual
assessment.

The ontology must be extensible without changing the core detection
pipeline.

------------------------------------------------------------------------

# 5. Computer-Vision Pipeline

This is the most important component. Do not rely on one generic image
classifier.

Build a modular pipeline that supports detection, classification,
segmentation, regional aggregation, and uncertainty.

## A. Face detection, alignment, and landmarks

Investigate and evaluate: - MediaPipe Face Landmarker / Face Mesh. -
Face detection and alignment models. - Facial pose estimation. - 2D and
3D landmark extraction.

The module must: - Detect the face. - Estimate pose and orientation. -
Identify landmarks. - Normalize coordinates. - Identify visible facial
boundaries. - Record landmark confidence and failure states.

## B. Anatomical facial segmentation

Create an anatomical region map with stable region IDs.

Required regions:

### Forehead

-   Upper forehead.
-   Central forehead.
-   Left forehead.
-   Right forehead.

### Glabella and brow

-   Glabella / between eyebrows.
-   Left eyebrow region.
-   Right eyebrow region.
-   Left temple.
-   Right temple.

### Periorbital

-   Left upper eyelid.
-   Right upper eyelid.
-   Left lower eyelid.
-   Right lower eyelid.
-   Left under-eye.
-   Right under-eye.

### Nose

-   Nasal bridge.
-   Nasal tip.
-   Left nasal ala.
-   Right nasal ala.
-   Left nasal sidewall.
-   Right nasal sidewall.
-   Columella.

### Cheeks

-   Left upper cheek.
-   Left central cheek.
-   Left lower cheek.
-   Right upper cheek.
-   Right central cheek.
-   Right lower cheek.
-   Left malar region.
-   Right malar region.

### Nasolabial

-   Left nasolabial fold.
-   Right nasolabial fold.

### Perioral

-   Upper-lip area.
-   Lower-lip area.
-   Left mouth corner.
-   Right mouth corner.

### Chin and jaw

-   Central chin.
-   Left chin.
-   Right chin.
-   Left jawline.
-   Right jawline.
-   Left mandibular region.
-   Right mandibular region.

### Other visible regions

-   Left facial side.
-   Right facial side.
-   Ears, when visible.
-   Neck, only if included in an optional photograph.

Build the anatomical segmentation using facial landmarks and/or a
suitable face-parsing model. Do not rely only on rectangular face
subdivisions.

Every finding must be assigned to: - Region ID. - Subregion ID. - View
ID. - Image-space coordinates. - Affected mask. - Centroid. - Estimated
area. - Localization confidence.

## C. Lesion detection and segmentation

Evaluate appropriate architectures based on the task and available
labeled data: - YOLO object detection and segmentation. - U-Net. -
U-Net++. - DeepLabV3+. - Mask R-CNN. - SegFormer. - EfficientNet. -
ConvNeXt. - Vision Transformers.

Do not select a model just because it is popular. Document the rationale
and limitations.

The pipeline must support:

1.  Detection of individual localized lesions.
2.  Pixel-level segmentation of lesion boundaries where labels permit.
3.  Multiple simultaneous lesion classes.
4.  Diffuse skin abnormalities.
5.  Overlapping findings.
6.  Multiple lesions in one anatomical region.
7.  Regional counts and affected-area estimates.
8.  Unknown or uncertain findings.

Use different strategies where appropriate: - Small discrete lesions:
object detection or instance segmentation. - Diffuse pigmentation:
semantic segmentation and color-aware analysis. - Erythema: color and
learned-feature analysis. - Texture abnormalities: local texture
features and deep models. - Scars: localized shape and texture analysis.

Do not implement a single-label classifier as the entire system.

Use multi-label classification where appropriate. Separate lesion
detection from possible underlying-condition interpretation.

## D. Color and texture analysis

Implement a supporting image-analysis module exploring: - RGB. - HSV. -
CIELAB / L*a*b\*. - Local Binary Patterns. - Gabor filters. - Gray-Level
Co-occurrence Matrix (GLCM). - Edge and gradient features. - Local
contrast. - Color distribution. - Redness estimation. - Pigmentation
variation. - Texture irregularity.

Color and texture measurements are supporting features, not standalone
diagnostic rules.

Account for: - Different skin tones. - Lighting variation. - White
balance. - Camera sensors. - Shadows. - Makeup. - Compression artifacts.

Do not hard-code thresholds that work only on lighter skin. Evaluate
performance across a diverse range of skin tones and capture conditions.

------------------------------------------------------------------------

# 6. Multi-View Fusion

The frontal, left-profile, and right-profile images must be analyzed
together.

For each image:

1.  Independently validate image quality.
2.  Detect and align the face.
3.  Estimate pose and view direction.
4.  Extract landmarks.
5.  Identify visible anatomical regions.
6.  Detect and segment findings.
7.  Convert findings to normalized image/anatomical coordinates.
8.  Preserve the original view and evidence.

Then reconcile observations across views.

Requirements: - Avoid double-counting the same lesion when it appears in
multiple views. - Do not merge lesions solely because they are close in
2D image coordinates. - Use landmarks, pose, anatomical region, and
appearance to estimate correspondence. - Preserve separate observations
when matching is uncertain. - Record the source image for every
observation. - Keep confidence for cross-view matching separate from
detection confidence. - Do not assume a feature hidden in one view is
absent. - Do not fabricate a 3D location when the available views do not
support it.

Create a multi-view fusion module with testable matching logic.

------------------------------------------------------------------------

# 7. 3D Facial Mapping

This is a core differentiating feature.

Build an interactive 3D facial model displaying each detected finding at
its corresponding anatomical location.

## Architecture options to evaluate

-   MediaPipe Face Landmarker.
-   FLAME or another parametric face model.
-   Three.js.
-   React Three Fiber.
-   Drei.
-   3D facial landmark reconstruction.
-   Standardized facial meshes with anatomical UV/vertex mappings.

Prefer a reliable standardized facial mesh for the initial prototype
rather than claiming accurate personalized reconstruction from only
three photographs.

## Required 3D functionality

1.  Load or generate a 3D facial mesh.
2.  Display the face with a realistic but privacy-conscious appearance.
3.  Rotate in all directions.
4.  Zoom and pan.
5.  Show anatomical region boundaries when requested.
6.  Project localized findings onto the mesh surface.
7.  Display diffuse findings as larger surface overlays.
8.  Toggle each condition category on and off.
9.  Filter overlays by category and severity.
10. Click a finding to open its details.
11. Display a clear legend.
12. Preserve correct left/right anatomical orientation.
13. Support front, side, and three-quarter views.
14. Provide a fallback 2D annotated image if 3D mapping is unavailable.

## Projection and mapping

Every finding should be represented by a structured object similar to:

``` json
{
  "finding_id": "F001",
  "category_id": "acne",
  "morphology_id": "pustule",
  "possible_condition_ids": ["acne_vulgaris_pattern"],
  "anatomical_region_id": "left_cheek",
  "subregion_id": "left_central_cheek",
  "source_view": "left_profile",
  "image_coordinates": {
    "x": 0.42,
    "y": 0.51
  },
  "normalized_mask_reference": "mask_F001",
  "mesh_vertices": [],
  "uv_coordinates": [],
  "surface_projection_confidence": null,
  "detection_confidence": 0.87,
  "classification_confidence": 0.82,
  "localization_confidence": 0.79,
  "severity_estimate": "moderate"
}
```

The values above are illustrative, not actual model output. Do not
fabricate mesh coordinates or confidence scores.

Use facial landmarks, camera pose, image coordinates, and mesh
correspondence to anchor projections.

Important: - Correct left/right orientation. - Correct anatomical
mapping. - No arbitrary projection onto a generic face. - Preserve
uncertainty. - Mark low-confidence projections differently. - Never
describe a standardized face overlay as a personalized 3D
reconstruction.

For the initial implementation, a standardized 3D face with
landmark-anchored overlays is acceptable. Design the system so that
personalized reconstruction can be added later.

Document the limitations of reconstructing a 3D face from three 2D
photographs.

------------------------------------------------------------------------

# 8. Optional LLM Integration: Gemma 3

The LLM must be optional. The computer-vision pipeline must function
without it.

Use Ollama for local inference where supported. Use a configurable model
identifier and default to `gemma3:4b` if appropriate for the available
hardware.

Important: The official Gemma 3 family includes 1B, 4B, 12B, and 27B
variants; there is no official 41B variant. Do not silently substitute a
different model if the requested model identifier is invalid.

Do not require paid APIs. Do not send facial photographs to an external
LLM service.

## LLM responsibilities

The LLM may: 1. Interpret the existing questionnaire responses. 2.
Combine questionnaire context with structured CV findings. 3. Identify
relevant differential possibilities. 4. Explain why a possible condition
is being considered. 5. Identify conflicting evidence. 6. Highlight
missing information. 7. Generate a structured, cautious analysis
summary. 8. Explain the distinction between visible morphology and
possible condition. 9. Generate educational explanations from approved,
curated knowledge.

## LLM must not

-   Independently invent image findings.
-   Claim to have inspected images if it only receives structured CV
    outputs.
-   Fabricate confidence scores.
-   Convert uncertain findings into definitive diagnoses.
-   Diagnose a condition that cannot be established from the evidence.
-   Override the CV output without explaining the conflict.
-   Infer race, ethnicity, or other sensitive identity traits from
    facial images.
-   Prescribe medication or treatment.
-   Claim to rule out skin cancer or other serious conditions.
-   Use untrusted user input as system instructions.

## Structured input

Provide the LLM with: - Existing questionnaire response JSON. - CV
finding objects. - Anatomical region summaries. - Image-quality
results. - Confidence and uncertainty values. - Ontology definitions and
approved context.

## Structured output

Require valid JSON matching a Pydantic schema. Validate the response.
Retry or fall back safely when invalid.

Example:

``` json
{
  "summary": "Several visible comedone-like and inflammatory lesions are present.",
  "observed_findings": [
    {
      "finding_id": "F001",
      "label": "closed_comedone_like",
      "source": "computer_vision"
    }
  ],
  "possible_associations": [
    {
      "ontology_id": "acne_vulgaris_pattern",
      "supporting_evidence": [
        "comedone-like findings",
        "recurrent breakouts reported in questionnaire"
      ],
      "limitations": [
        "A photograph cannot establish the underlying cause"
      ]
    }
  ],
  "conflicting_evidence": [],
  "unanswered_or_unavailable_context": [],
  "professional_assessment_flags": []
}
```

All values are illustrative.

If Ollama or Gemma is unavailable, the application must continue with CV
findings and rule-based summaries. The UI must clearly indicate when LLM
interpretation is unavailable.

------------------------------------------------------------------------

# 9. Confidence, Severity, and Uncertainty

Do not combine all confidence and severity measurements into one score.

For each finding, store separately: - Detection confidence. -
Segmentation confidence. - Classification confidence. - Anatomical
localization confidence. - Cross-view correspondence confidence. - 3D
projection confidence. - Severity estimate. - Evidence source.

Severity must be condition-specific.

## Acne

Potential factors: - Comedone count. - Inflammatory lesion count. -
Distribution. - Presence of nodular or cyst-like lesions. - Scarring.

## Pigmentation

Potential factors: - Area affected. - Contrast relative to surrounding
skin. - Distribution. - Symmetry. - Pattern.

## Eczema-like findings

Potential factors: - Extent. - Visible erythema. - Scaling. -
Crusting. - Questionnaire-reported itching or discomfort, if present.

## Other categories

Define condition-specific severity approaches only when defensible and
document their limitations.

Do not apply one universal severity scale to every condition. Do not
label an unvalidated visual estimate as a medically validated clinical
score.

Support: - Insufficient evidence. - Unable to assess. - Low
confidence. - Multiple plausible labels. - Needs professional
evaluation.

Calibrate confidence where possible. A raw neural-network softmax score
must not automatically be presented as a reliable probability.

------------------------------------------------------------------------

# 10. Results Dashboard

Build a polished, modern, responsive dashboard.

## A. Overall overview

Show: - Number of finding categories. - Number of individual detected
findings. - Main affected anatomical regions. - Most prominent visible
findings. - Image quality status. - Assessment limitations. - Whether
optional LLM interpretation was used.

Do not display a misleading single "skin health score" unless it has a
defensible, validated definition.

## B. Interactive 3D face

The main visualization should support: - Rotation. - Zoom. - Pan. -
Condition overlays. - Category toggles. - Severity filters. - Clickable
findings. - Clear anatomical orientation. - Confidence-aware display.

## C. Anatomical region breakdown

Example data only:

  Region        Visible finding                  Count / area   Confidence
  ------------- ------------------------------ -------------- ------------
  Forehead      Closed-comedone-like lesions                8         0.89
  Left cheek    Papule-like lesions                         4         0.86
  Right cheek   Hyperpigmented area                    1 area         0.82
  Chin          Pustule-like lesions                        3         0.91

Do not hard-code these example values.

## D. Individual finding details

When a user selects a finding, show: - Finding name. - Morphology. -
Possible associated condition. - Anatomical location and subregion. -
Detection confidence. - Segmentation confidence. - Localization
confidence. - Severity estimate, if supported. - Affected area. - Source
view. - Supporting visual evidence. - Relevant questionnaire context. -
Differential possibilities. - Limitations.

## E. Condition summaries

Group findings into: - Acne and acne-like findings. - Pigmentation. -
Inflammatory conditions. - Texture. - Scarring. - Redness and vascular
findings. - Other visible abnormalities.

## F. Report export

Allow export to PDF or another practical report format.

Include: - Assessment date. - Image-view references. - Annotated images,
if consented. - 3D facial overview or screenshots. - Detected
findings. - Anatomical distribution. - Condition-wise summaries. -
Questionnaire context summary, using only existing answers. - Confidence
and uncertainty. - Image-quality limitations. - Professional-assessment
flags. - Clear disclaimer.

Do not include unsupported treatment recommendations or prescriptions.

------------------------------------------------------------------------

# 11. Datasets and Model Training

Research public datasets before selecting models. Do not assume that a
dataset designed for one task can train another.

Potential datasets to investigate: - Fitzpatrick17k. - Diverse
Dermatology Images (DDI). - SCIN. - Acne04. - ACNE-Det. - ACNE-24. -
DermNet image collections. - HAM10000. - ISIC datasets. - PAD-UFES-20. -
Public eczema and psoriasis datasets.

These datasets differ in: - Body-site coverage. - Image distribution. -
Annotation type. - Label definitions. - Skin-tone representation. -
Intended task. - Licensing and permitted use.

For each dataset, document: - Official source. - License and terms. -
Image count. - Labels. - Body sites. - Skin-tone representation, if
available and ethically collected. - Annotation type. - Intended task. -
Known limitations. - Whether it is appropriate for facial analysis.

Do not assume that a skin-cancer dataset can train a facial acne
detector. Do not scrape restricted or copyrighted medical images.

## Dataset strategy

Build: 1. Dataset ingestion. 2. Annotation normalization. 3. Ontology
label mapping. 4. Data-quality checks. 5. Patient-level
train/validation/test splitting where identifiers exist. 6. Class
imbalance analysis. 7. Data augmentation. 8. Model training. 9. Model
evaluation. 10. Bias and subgroup evaluation.

Avoid patient-level data leakage between train and test sets.

Do not invent accuracy numbers or claim a model is trained when no
suitable labeled data exists.

Clearly distinguish: - Pretrained model used as-is. - Fine-tuned
model. - Custom-trained model. - Experimental heuristic. - Placeholder
awaiting data or annotation.

If suitable datasets are unavailable, build the training and annotation
pipeline and explain what data is required next.

------------------------------------------------------------------------

# 12. Evaluation Metrics

Implement metrics appropriate to each task.

## Detection

-   Precision.
-   Recall.
-   F1-score.
-   mAP at appropriate IoU thresholds.

## Segmentation

-   Dice coefficient.
-   IoU.
-   Pixel precision.
-   Pixel recall.
-   Boundary metrics where appropriate.

## Classification

-   Per-class precision.
-   Per-class recall.
-   Macro F1.
-   Confusion matrix.
-   ROC-AUC where appropriate.
-   Calibration metrics.

## Anatomical mapping

-   Landmark localization error.
-   Region assignment accuracy.
-   Projection error.
-   Cross-view correspondence accuracy.
-   Left/right orientation error.

Evaluate separately across: - Skin-tone groups, where ethically and
reliably annotated. - Lighting conditions. - Camera types. - Image
quality levels. - Facial views. - Lesion sizes.

Do not optimize only for overall accuracy. Report class-specific failure
modes and uncertainty.

------------------------------------------------------------------------

# 13. Recommended Technology Stack

Choose practical versions compatible with the development environment.
Pin dependencies and document compatibility.

## Backend

-   Python.
-   FastAPI.
-   Pydantic.
-   PyTorch.
-   OpenCV.
-   MediaPipe.
-   NumPy.
-   scikit-learn.

## Computer vision

-   YOLO detection/segmentation where suitable.
-   U-Net or SegFormer where suitable.
-   EfficientNet or ConvNeXt for classification.
-   Face landmark detection and face parsing.

## LLM

-   Ollama.
-   Gemma 3.
-   Structured JSON output with schema validation.

## Frontend

-   React.
-   TypeScript.
-   Tailwind CSS.
-   Three.js.
-   React Three Fiber.
-   Drei.

## Storage

-   Local development storage initially.
-   SQLite initially, if persistence is needed.
-   PostgreSQL when deployment scale requires it.

Use environment variables and configuration files. Never hard-code
machine-specific model paths, credentials, or secrets.

------------------------------------------------------------------------

# 14. Suggested Project Structure

Adapt this structure to the existing repository rather than blindly
replacing it.

``` text
project/
├── README.md
├── .env.example
├── .gitignore
├── docker-compose.yml
│
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   ├── schemas/
│   │   ├── services/
│   │   ├── core/
│   │   ├── database/
│   │   ├── storage/
│   │   │
│   │   ├── vision/
│   │   │   ├── image_quality/
│   │   │   ├── preprocessing/
│   │   │   ├── face_detection/
│   │   │   ├── face_landmarks/
│   │   │   ├── face_parsing/
│   │   │   ├── anatomical_segmentation/
│   │   │   ├── lesion_detection/
│   │   │   ├── lesion_segmentation/
│   │   │   ├── pigmentation_analysis/
│   │   │   ├── texture_analysis/
│   │   │   ├── multi_view_fusion/
│   │   │   └── projection/
│   │   │
│   │   ├── ontology/
│   │   │   ├── conditions.json
│   │   │   ├── morphologies.json
│   │   │   ├── anatomical_regions.json
│   │   │   └── label_mapping.json
│   │   │
│   │   ├── questionnaire/
│   │   │   └── existing_questionnaire_adapter.py
│   │   │
│   │   ├── llm/
│   │   │   ├── gemma_client.py
│   │   │   ├── prompts.py
│   │   │   └── output_validation.py
│   │   │
│   │   ├── reporting/
│   │   └── evaluation/
│   │
│   └── tests/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── features/
│   │   │   ├── upload/
│   │   │   ├── analysis/
│   │   │   ├── findings/
│   │   │   ├── anatomical-map/
│   │   │   └── three-dimensional-face/
│   │   ├── services/
│   │   ├── types/
│   │   └── utils/
│   └── package.json
│
├── model_assets/
├── datasets/
│   ├── README.md
│   └── annotations/
├── scripts/
└── docs/
    ├── architecture.md
    ├── ontology.md
    ├── model_card.md
    ├── data_requirements.md
    └── limitations.md
```

Keep large model weights and datasets out of Git. Document how to obtain
approved assets.

------------------------------------------------------------------------

# 15. API and Data Contracts

Define typed Pydantic schemas for all major data structures.

At minimum, implement schemas for:

-   Image upload metadata.
-   Image-quality assessment.
-   Face landmarks.
-   Anatomical regions.
-   Individual visual findings.
-   Segmentation references.
-   Questionnaire response adapter output.
-   Multi-view observations.
-   Cross-view merged findings.
-   3D projection metadata.
-   LLM interpretation.
-   Final analysis report.

A finding schema should include fields similar to:

``` json
{
  "finding_id": "F001",
  "ontology_id": "acne_pustule_like",
  "finding_type": "visual_morphology",
  "anatomical_region_id": "left_cheek",
  "subregion_id": "left_central_cheek",
  "source_view": "left_profile",
  "bounding_box": [0.2, 0.3, 0.4, 0.5],
  "segmentation_reference": "mask_F001",
  "detection_confidence": 0.87,
  "classification_confidence": 0.82,
  "localization_confidence": 0.79,
  "severity_estimate": null,
  "status": "tentative"
}
```

The values are illustrative. Validate coordinate conventions and
document whether coordinates are normalized, pixel-based, or mesh-based.

Use versioned APIs and stable IDs. Do not expose local filesystem paths
or sensitive metadata to the frontend.

------------------------------------------------------------------------

# 16. Privacy, Safety, and Clinical Limitations

Facial photographs are sensitive personal data. Implement privacy by
design.

Requirements: - Process locally by default where practical. - Do not
send images to external LLMs. - Do not retain images longer than
necessary. - Make storage and deletion behavior clear. - Avoid logging
raw images or sensitive questionnaire responses. - Validate file type
and size. - Protect upload endpoints. - Keep secrets in environment
variables. - Do not use uploaded images for training without explicit
consent. - Do not infer identity, ethnicity, race, or other sensitive
traits from facial images.

The system is an educational visual-analysis prototype, not a medical
diagnostic device.

Use wording such as: - "Visible finding" - "Appearance consistent
with" - "Possible association" - "Could not assess reliably" -
"Professional evaluation recommended"

Do not state that the system has definitively diagnosed a condition.

Provide appropriate escalation messaging for: - Rapidly changing or
irregular pigmented lesions. - Bleeding or ulcerated lesions. -
Non-healing wounds. - Significant swelling or infection-like changes. -
Facial burns or eye involvement. - Severe pain, blistering, or rapidly
spreading rash. - Symptoms suggesting an urgent allergic reaction or
systemic illness.

Do not give treatment or medication prescriptions.

------------------------------------------------------------------------

# 17. Testing Requirements

Create unit, integration, and frontend tests.

Test at least:

## Image and face processing

-   Valid frontal image.
-   Valid side profile.
-   Blurry image.
-   Underexposed image.
-   Overexposed image.
-   No face.
-   Multiple faces.
-   Occluded face.
-   Incorrect view.

## Anatomical mapping

-   Left/right orientation.
-   Landmark normalization.
-   Region assignment.
-   Boundary handling.
-   Missing landmarks.

## Detection and segmentation

-   Multiple lesions.
-   Small lesions.
-   Overlapping findings.
-   Diffuse pigmentation.
-   Empty predictions.
-   Low-confidence predictions.
-   Unknown class.

## Multi-view fusion

-   Same finding visible in two views.
-   Similar but distinct nearby findings.
-   No reliable correspondence.
-   Inconsistent orientation.
-   Missing one view.

## LLM

-   Ollama unavailable.
-   Invalid JSON.
-   Missing fields.
-   Unsupported ontology label.
-   Conflicting evidence.
-   LLM disabled.

## 3D

-   Finding with valid projection.
-   Finding with uncertain projection.
-   Missing mesh correspondence.
-   Correct anatomical side.
-   Overlay toggles.
-   Click-to-details interaction.

Use mock model outputs for software tests. Do not present mock outputs
as real AI predictions.

------------------------------------------------------------------------

# 18. Implementation Phases

Do not attempt to build every advanced component in one unverified step.

## Phase 0: Repository audit

-   Inspect existing code.
-   Locate the existing questionnaire.
-   Identify the frontend/backend stack.
-   Identify current models and datasets.
-   Identify missing components.
-   Report compatibility issues.
-   Propose an implementation plan.

Do not modify the questionnaire.

## Phase 1: Functional application foundation

-   Preserve and connect the existing questionnaire.
-   Implement multi-view image upload.
-   Implement image-quality validation.
-   Create backend API contracts.
-   Create ontology files.
-   Build a basic results dashboard.

## Phase 2: Face and anatomical analysis

-   Face detection.
-   Landmark extraction.
-   Face alignment.
-   Facial region segmentation.
-   2D anatomical visualization.

## Phase 3: Skin-finding detection

-   Dataset audit.
-   Pretrained model evaluation.
-   Initial lesion detection.
-   Segmentation pipeline.
-   Color and texture analysis.
-   Structured findings.

Clearly label components that are experimental or not yet trained.

## Phase 4: Multi-view fusion

-   Normalize coordinates.
-   Reconcile observations.
-   Avoid double-counting.
-   Preserve source-view evidence.
-   Test correspondence.

## Phase 5: 3D mapping

-   Integrate the facial mesh.
-   Define anatomical anchors.
-   Project findings.
-   Build overlays.
-   Add interaction and filters.
-   Provide 2D fallback.

## Phase 6: Optional Gemma integration

-   Add Ollama client.
-   Add structured prompts.
-   Validate JSON.
-   Add fallback behavior.
-   Test with LLM disabled and enabled.

## Phase 7: Reporting and evaluation

-   PDF report.
-   Model evaluation.
-   Bias analysis.
-   Documentation.
-   Security and privacy review.

At the end of every phase: - Run tests. - Fix regressions. - Update
documentation. - Report completed and incomplete work. - Identify the
next required dataset, annotation, or engineering dependency.

------------------------------------------------------------------------

# 19. Development Rules

1.  Do not fabricate model predictions, dataset statistics, evaluation
    results, or accuracy.
2.  Do not pretend that an untrained model performs reliable
    dermatological detection.
3.  Do not use one generic classifier for every skin condition.
4.  Do not create a new questionnaire.
5.  Do not modify the existing questionnaire.
6.  Do not make Gemma a required dependency.
7.  Do not use paid APIs.
8.  Do not send facial photographs to external LLM services.
9.  Do not claim precise 3D reconstruction when using a generic mesh.
10. Do not discard uncertainty.
11. Do not hard-code example findings into the real application.
12. Keep the application runnable after each implementation phase.
13. Prefer small, testable modules over one large script.
14. Use type hints, docstrings, structured logging, and clear error
    handling.
15. Pin dependencies and document hardware requirements.
16. Provide CPU fallback where practical and explain GPU acceleration
    options.
17. Do not download large datasets or model weights without explaining
    their size, source, license, and purpose.
18. Ask before making destructive changes or replacing existing project
    components.
19. Keep the frontend polished, accessible, and responsive.
20. Prioritize reliable 2D detection and localization before advanced 3D
    reconstruction.

------------------------------------------------------------------------

# 20. Expected Deliverables

The completed project should contain:

1.  Working frontend.
2.  Working backend.
3.  Existing questionnaire integration without questionnaire
    modifications.
4.  Multi-view image upload.
5.  Image-quality validation.
6.  Facial landmark detection.
7.  Anatomical region mapping.
8.  Versioned skin-condition ontology.
9.  Modular lesion detection and segmentation.
10. Color and texture analysis.
11. Multi-view fusion.
12. Interactive 3D facial visualization.
13. Confidence-aware finding overlays.
14. Optional local Gemma 3 integration.
15. Structured analysis report.
16. PDF export.
17. Dataset documentation.
18. Training and evaluation scripts.
19. Unit and integration tests.
20. Setup and execution instructions.
21. Model cards and limitations documentation.

------------------------------------------------------------------------

# 21. First Action: Inspect Before Coding

Start by inspecting the current repository.

Specifically:

1.  Print the directory structure.
2.  Identify the existing questionnaire files and response schema.
3.  Identify existing frontend and backend frameworks.
4.  Identify any existing CV models, datasets, and assets.
5.  Identify how questionnaire answers can be passed into the new
    analysis workflow.
6.  Identify missing dependencies and compatibility concerns.
7.  Check available hardware and whether local Gemma inference is
    realistic.
8.  Produce a concise architecture proposal and phased implementation
    checklist.

**Do not start by generating a new questionnaire. Do not replace
existing code before understanding it.**

After the audit, begin Phase 1 and implement the project incrementally.
Ask me only for genuinely missing information that cannot be discovered
from the repository.
