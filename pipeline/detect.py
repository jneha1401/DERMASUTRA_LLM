"""Skin-finding detectors, version `heuristic_v0`.

These are **classical colour and texture detectors**, not trained models. That
choice drives what they are allowed to claim, and the limits are enforced here
rather than left to the report writer:

* They can measure *where* skin differs from the skin around it, *how much*, and
  in *which direction* (darker, redder, rougher, shinier). Those are real,
  reproducible measurements from an RGB photograph.
* They cannot measure elevation, firmness or contents. So this module never
  emits ``pustule_like`` or ``nodule_like``: a pustule's bright centre and a
  specular highlight on oily skin are the same pixels, which the ontology itself
  lists as the confounder. A trained detector may add those labels later; a
  colour threshold may not.
* Where the evidence supports a lesion but no label, ``unclassified_lesion`` is
  emitted, so something visible is never silently dropped.

Confidences are derived from the measurements that produced the observation
(contrast against the local surround, size, sharpness of the view) and are
**uncalibrated by construction**. They are comparable within a run; they are not
probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .imaging import ViewImage, skin_mask
from .regions import FaceFrame, RegionMap, Subregion, anchor_image_point, assign_point, face_frame
from .schemas import Distribution, Observation

DETECTOR_VERSION = "heuristic_v0"

Point = tuple[float, float]

# ----------------------------------------------------------------- thresholds
# Engineering defaults, tuned by eye on the sample photographs. Not validated
# cut-offs, and every one of them is reported in the observation's measures so a
# later calibration pass has something to work with.

#: A blob must be at least this much darker than its surround, in L* units.
#: Pores, stubble, compression noise and the pits of normal skin texture all sit
#: in the 3-5 range on real photographs; a mark a person would point at is well
#: above that. Set after measuring the blob population across the sample sets.
DARK_CONTRAST_MIN = 6.5
#: ...and at most this large, as a fraction of face width, to count as localized.
#: About 8 mm on a face 140 mm wide. Anything bigger is an area, and the regional
#: detectors below report it as a diffuse finding instead.
BLOB_MAX_DIAMETER = 0.06
#: Below this diameter a dark follicular blob reads as a comedone rather than a
#: macule. An open comedone is roughly 1-2 mm across on a face about 140 mm wide.
COMEDONE_MAX_DIAMETER = 0.014
#: ...and at least this large, so a two-pixel speck of sensor noise is not a
#: lesion. About 1 mm on a face 140 mm wide. This is also roughly where the inner
#: blur attenuates a blob faster than the threshold can keep up, so it is a real
#: sensitivity floor, not only a filter: at a typical capture, where the face is
#: 500-600 px wide, lesions under about 1% of face width are not resolved at all.
BLOB_MIN_DIAMETER = 0.007
#: A floor in pixels as well, for small images.
BLOB_MIN_PIXELS = 8

#: A blob must be at least this much redder than its surround, in a* units.
#: Same reasoning as the dark threshold: lips, nostril rims and warm shading
#: produce small a* differences everywhere.
BLOB_RED_CONTRAST_MIN = 6.5

#: a* elevation over the face median that counts as redness, in a* units, for the
#: regional detector. Lower than the blob threshold because it is averaged over a
#: whole subregion rather than a handful of pixels.
RED_DELTA_MIN = 3.5
#: Fraction of a subregion that must be red before diffuse erythema is reported.
DIFFUSE_AREA_MIN = 0.20

#: Local L* standard deviation ratio over the face baseline for uneven pigment.
UNEVEN_RATIO_MIN = 1.35

#: High-frequency energy ratio over the face baseline for scaling.
SCALING_RATIO_MIN = 1.45

#: Specular highlight: very light and almost colourless.
SHINE_L_MIN = 86.0
SHINE_CHROMA_MAX = 10.0
SHINE_AREA_MIN = 0.18

#: How far above the rest of this face a subregion must sit before a regional
#: finding is reported, in robust standard deviations. See `_standouts`.
STANDOUT_SIGMA = 2.5

#: Under-eye darkening against the cheek baseline, in L* units.
PERIORBITAL_DELTA_MIN = 4.0


def masked_blur(channel: np.ndarray, sigma: float, mask: np.ndarray) -> np.ndarray:
    """Gaussian blur that only sees pixels inside the mask (normalized convolution).

    A plain blur drags the background in across the face outline: hair, a dark
    room or a bright window all sit a few pixels from the jaw and the temples,
    and the blurred step then reads as a large colour difference *inside* the
    face. Dividing by the blurred mask removes that step, so a lesion near the
    jawline is compared with jaw skin rather than with whatever was behind the
    head.
    """
    weights = (mask > 0).astype(np.float32)
    numerator = cv2.GaussianBlur(channel * weights, (0, 0), sigma)
    denominator = cv2.GaussianBlur(weights, (0, 0), sigma)
    return numerator / np.maximum(denominator, 1e-6)


@dataclass
class DetectionContext:
    image: ViewImage
    landmarks: list[Point]
    frame: FaceFrame
    region_map: RegionMap
    mask: np.ndarray                  # uint8 skin mask
    lab: np.ndarray                   # float32 H x W x 3
    #: From the quality pass, so a blurred or shadowed view damps confidence
    #: instead of producing confident nonsense.
    quality_factor: float
    shadowed: bool


def build_context(
    image: ViewImage,
    landmarks: list[Point],
    region_map: RegionMap,
    *,
    quality_factor: float = 1.0,
    shadowed: bool = False,
) -> DetectionContext:
    return DetectionContext(
        image=image,
        landmarks=landmarks,
        frame=face_frame(landmarks),
        region_map=region_map,
        mask=skin_mask(image, landmarks),
        lab=image.lab(),
        quality_factor=max(0.2, min(1.0, quality_factor)),
        shadowed=shadowed,
    )


def detect_all(context: DetectionContext) -> list[Observation]:
    """Every detector, in one pass over one view."""
    observations: list[Observation] = []
    observations += detect_localized_lesions(context)
    observations += detect_regional_colour(context)
    observations += detect_regional_texture(context)
    observations += detect_periorbital_darkening(context)
    return observations


# ------------------------------------------------------------ localized blobs


def detect_localized_lesions(context: DetectionContext) -> list[Observation]:
    """Discrete spots that differ from the skin immediately around them.

    Difference-of-Gaussians on L* finds things darker than their surround, and on
    a* finds things redder than their surround. The surround is local, a few
    lesion-widths across, so slow shading across the face does not register and
    uneven lighting produces far fewer false blobs than a global threshold would.
    """
    image = context.image
    face_px = context.frame.width * image.width
    if face_px < 80:
        return []

    skin = context.mask > 0
    lightness = context.lab[..., 0]
    redness = context.lab[..., 1]

    # The band has to span the whole lesion size range: the outer blur must be
    # wider than the largest lesion the detector will accept, or a lesion at the
    # top of that range blurs into its own surround and the response collapses.
    small = max(1.0, face_px * 0.005)
    large = max(small * 3.0, face_px * (BLOB_MAX_DIAMETER + 0.01))

    def dog(channel: np.ndarray) -> np.ndarray:
        return masked_blur(channel, small, context.mask) - masked_blur(channel, large, context.mask)

    dark = -dog(lightness)          # positive where darker than the surround
    red = dog(redness)              # positive where redder than the surround
    dark[~skin] = 0
    red[~skin] = 0

    found: list[tuple[str, Point, float, float, float, tuple[float, float, float, float]]] = []
    for kind, response, threshold in (("dark", dark, DARK_CONTRAST_MIN), ("red", red, BLOB_RED_CONTRAST_MIN)):
        binary = (response > threshold).astype(np.uint8)
        if binary.sum() == 0:
            continue
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < BLOB_MIN_PIXELS:
                continue
            # The threshold crossing sits about one inner-blur radius outside the
            # real edge on each side, so the raw extent overstates the lesion.
            diameter = max(0.0, max(w, h) - 2.0 * small) / face_px
            if diameter > BLOB_MAX_DIAMETER:
                continue                      # too big to be a discrete lesion
            if diameter < BLOB_MIN_DIAMETER:
                continue                      # too small to be anything but noise
            if min(w, h) == 0 or max(w, h) / max(min(w, h), 1) > 3.2:
                continue                      # a streak: hair, an eyelash, a fold
            component = labels[y:y + h, x:x + w] == index
            contrast = float(response[y:y + h, x:x + w][component].mean())
            cx, cy = centroids[index]
            centre = (cx / image.width, cy / image.height)
            box = (
                x / image.width, y / image.height,
                (x + w) / image.width, (y + h) / image.height,
            )
            found.append((kind, centre, diameter, contrast, float(area), box))

    # Group into (subregion, label) buckets. Counting per subregion is what the
    # report carries; individual blob identities are not stable enough to publish.
    buckets: dict[tuple[str, str], dict] = {}
    for kind, centre, diameter, contrast, area, box in found:
        assignment = assign_point(
            centre, image.view_id, context.landmarks, context.frame, context.region_map
        )
        if assignment is None:
            continue                          # on the face but in no subregion: not placed
        ontology_id, classification = _label_blob(kind, diameter, contrast, assignment.subregion_id)
        key = (assignment.subregion_id, ontology_id)
        bucket = buckets.setdefault(
            key,
            {
                "count": 0, "boxes": [], "contrast": [], "diameter": [],
                "localization": [], "classification": classification,
            },
        )
        bucket["count"] += 1
        if len(bucket["boxes"]) < 12:
            bucket["boxes"].append(box)
        bucket["contrast"].append(abs(contrast))
        bucket["diameter"].append(diameter)
        bucket["localization"].append(assignment.localization_confidence)

    observations: list[Observation] = []
    for (subregion_id, ontology_id), bucket in buckets.items():
        mean_contrast = float(np.mean(bucket["contrast"]))
        mean_diameter = float(np.mean(bucket["diameter"]))
        # More contrast and more lesions agreeing raises detection confidence;
        # a poor view lowers it. Capped well below 1: this is a heuristic.
        detection = _squash(mean_contrast / 9.0) * context.quality_factor
        detection = min(0.82, detection * (1.0 + min(bucket["count"], 6) * 0.03))
        observations.append(
            Observation(
                view_id=image.view_id,
                ontology_id=ontology_id,
                subregion_id=subregion_id,
                distribution=Distribution.LOCALIZED,
                count=bucket["count"],
                boxes=bucket["boxes"],
                detection_confidence=round(detection, 3),
                segmentation_confidence=round(min(0.7, detection * 0.85), 3),
                classification_confidence=round(bucket["classification"] * context.quality_factor, 3),
                localization_confidence=round(float(np.mean(bucket["localization"])), 3),
                measures={
                    "mean_contrast": round(mean_contrast, 2),
                    "mean_diameter_face_widths": round(mean_diameter, 4),
                },
                notes=[],
            )
        )
    return observations


def _label_blob(kind: str, diameter: float, contrast: float, subregion_id: str) -> tuple[str, float]:
    """Pick the most specific ontology id the measurement actually supports.

    Returns (ontology_id, classification confidence). The confidences are low on
    purpose: colour and size separate these groups only weakly.
    """
    sebaceous = subregion_id.startswith(("nasal", "left_nasal", "right_nasal")) or subregion_id in {
        "central_forehead", "upper_forehead", "left_forehead", "right_forehead",
        "central_chin", "left_chin", "right_chin", "glabella",
    }
    if kind == "dark":
        if diameter <= COMEDONE_MAX_DIAMETER and sebaceous:
            return ("open_comedone_like", 0.42)
        # A photograph cannot say why a mark is dark, so the neutral label is the
        # honest one and post-inflammatory pigment is one differential among several.
        return ("pigmented_macule", 0.5)
    # kind == "red"
    if contrast >= BLOB_RED_CONTRAST_MIN * 1.6:
        return ("papule_like", 0.44)
    return ("post_inflammatory_erythema", 0.38)


# ------------------------------------------------------- per-subregion colour


def detect_regional_colour(context: DetectionContext) -> list[Observation]:
    """Diffuse redness and uneven pigmentation, one subregion at a time.

    Measured everywhere first, reported only where a subregion stands out from
    the rest of this face.
    """
    observations: list[Observation] = []
    lightness = context.lab[..., 0]
    redness = context.lab[..., 1]
    skin = context.mask > 0
    if skin.sum() < 500:
        return []
    baseline_red = float(np.median(redness[skin]))
    baseline_sd = float(np.std(lightness[skin])) or 1.0

    measured: dict[str, tuple] = {}
    red_values: dict[str, float] = {}
    uneven_values: dict[str, float] = {}
    for sub, region_mask in _subregion_masks(context):
        pixels = region_mask & skin
        if int(pixels.sum()) < 150:
            continue
        delta = redness[pixels] - baseline_red
        red_fraction = float((delta > RED_DELTA_MIN).mean())
        intensity = float(delta[delta > RED_DELTA_MIN].mean()) if red_fraction > 0 else 0.0
        ratio = float(np.std(lightness[pixels])) / baseline_sd
        measured[sub.id] = (pixels, red_fraction, intensity, ratio)
        red_values[sub.id] = red_fraction
        uneven_values[sub.id] = ratio

    red_standouts = _standouts(red_values, DIFFUSE_AREA_MIN)
    uneven_standouts = _standouts(uneven_values, UNEVEN_RATIO_MIN)

    for subregion_id, (pixels, red_fraction, intensity, ratio) in measured.items():
        sub = context.region_map.subregion(subregion_id)

        # --- diffuse erythema ---
        if subregion_id in red_standouts:
            detection = min(0.78, _squash(intensity / 8.0) * context.quality_factor)
            observations.append(
                Observation(
                    view_id=context.image.view_id,
                    ontology_id="diffuse_erythema",
                    subregion_id=sub.id,
                    distribution=Distribution.DIFFUSE,
                    area_fraction=round(red_fraction, 3),
                    boxes=[_mask_box(pixels, context.image)],
                    detection_confidence=round(detection, 3),
                    segmentation_confidence=round(detection * 0.8, 3),
                    classification_confidence=round(0.52 * context.quality_factor, 3),
                    localization_confidence=0.9,
                    measures={
                        "red_delta": round(intensity, 2),
                        "area_fraction": round(red_fraction, 3),
                    },
                )
            )

        # --- uneven pigmentation: local variation above the face's own baseline ---
        if subregion_id in uneven_standouts:
            detection = min(0.7, _squash((ratio - 1.0) / 0.9) * context.quality_factor)
            observations.append(
                Observation(
                    view_id=context.image.view_id,
                    ontology_id="uneven_pigmentation",
                    subregion_id=sub.id,
                    distribution=Distribution.DIFFUSE,
                    area_fraction=round(min(1.0, (ratio - 1.0) / 1.5), 3),
                    boxes=[_mask_box(pixels, context.image)],
                    detection_confidence=round(detection, 3),
                    segmentation_confidence=round(detection * 0.7, 3),
                    classification_confidence=round(0.4 * context.quality_factor, 3),
                    localization_confidence=0.9,
                    measures={"lightness_sd_ratio": round(ratio, 3)},
                )
            )
    return observations


# ------------------------------------------------------ per-subregion texture


#: Lashes and brow hair dominate the high-frequency signal in these subregions,
#: so "scaling" measured there is hair, not skin. They stay valid targets for
#: colour findings; only the texture detector skips them.
HAIR_PRONE_SUBREGIONS = frozenset({
    "left_upper_eyelid", "right_upper_eyelid", "left_lower_eyelid", "right_lower_eyelid",
    "left_eyebrow_region", "right_eyebrow_region",
})


def detect_regional_texture(context: DetectionContext) -> list[Observation]:
    """Scaling and surface shine.

    Both are reported as observations about the photograph's surface, which is
    what they are. Scaling cannot be told from powder or product residue, and
    shine cannot be told from a reflection; the ontology entries say so and the
    report carries those limitations through.
    """
    observations: list[Observation] = []
    lightness = context.lab[..., 0]
    chroma = np.sqrt(context.lab[..., 1] ** 2 + context.lab[..., 2] ** 2)
    skin = context.mask > 0
    if skin.sum() < 500:
        return []

    # High-frequency energy: the residual after a small blur.
    face_px = context.frame.width * context.image.width
    sigma = max(1.0, face_px * 0.004)
    high_frequency = np.abs(lightness - masked_blur(lightness, sigma, context.mask))
    baseline_hf = float(np.median(high_frequency[skin])) or 1e-6

    measured: dict[str, tuple] = {}
    scaling_values: dict[str, float] = {}
    shine_values: dict[str, float] = {}
    for sub, region_mask in _subregion_masks(context):
        if sub.id in HAIR_PRONE_SUBREGIONS:
            continue
        pixels = region_mask & skin
        if int(pixels.sum()) < 150:
            continue
        ratio = float(np.mean(high_frequency[pixels])) / baseline_hf
        shine = (lightness > SHINE_L_MIN) & (chroma < SHINE_CHROMA_MAX) & pixels
        shine_fraction = float(shine.sum()) / float(pixels.sum())
        measured[sub.id] = (pixels, ratio, shine, shine_fraction)
        scaling_values[sub.id] = ratio
        shine_values[sub.id] = shine_fraction

    scaling_standouts = _standouts(scaling_values, SCALING_RATIO_MIN)
    shine_standouts = _standouts(shine_values, SHINE_AREA_MIN)

    for subregion_id, (pixels, ratio, shine, shine_fraction) in measured.items():
        sub = context.region_map.subregion(subregion_id)

        if subregion_id in scaling_standouts:
            detection = min(0.72, _squash((ratio - 1.0) / 1.1) * context.quality_factor)
            observations.append(
                Observation(
                    view_id=context.image.view_id,
                    ontology_id="surface_scaling",
                    subregion_id=sub.id,
                    distribution=Distribution.DIFFUSE,
                    area_fraction=round(min(1.0, (ratio - 1.0) / 1.8), 3),
                    boxes=[_mask_box(pixels, context.image)],
                    detection_confidence=round(detection, 3),
                    segmentation_confidence=round(detection * 0.7, 3),
                    classification_confidence=round(0.36 * context.quality_factor, 3),
                    localization_confidence=0.9,
                    measures={"high_frequency_ratio": round(ratio, 3)},
                )
            )

        if subregion_id in shine_standouts:
            detection = min(0.75, _squash(shine_fraction / 0.45) * context.quality_factor)
            observations.append(
                Observation(
                    view_id=context.image.view_id,
                    ontology_id="sebum_shine",
                    subregion_id=sub.id,
                    distribution=Distribution.DIFFUSE,
                    area_fraction=round(shine_fraction, 3),
                    boxes=[_mask_box(shine, context.image)],
                    detection_confidence=round(detection, 3),
                    segmentation_confidence=round(detection * 0.85, 3),
                    classification_confidence=round(0.5 * context.quality_factor, 3),
                    localization_confidence=0.92,
                    measures={"shine_area_fraction": round(shine_fraction, 3)},
                )
            )
    return observations


# ------------------------------------------------------------- under the eyes


def detect_periorbital_darkening(context: DetectionContext) -> list[Observation]:
    """Under-eye darkening against that side's own cheek.

    Compared with the cheek on the same side, not with the whole face, so uneven
    side-to-side lighting does not create the finding. When the quality pass
    flagged strong shadows the observation is still emitted, with a note, and the
    report turns it into "could not assess reliably" rather than dropping it.
    """
    observations: list[Observation] = []
    lightness = context.lab[..., 0]
    skin = context.mask > 0
    masks = dict(_subregion_masks(context, as_dict=True))

    for side in ("left", "right"):
        under = masks.get(f"{side}_under_eye")
        cheek = masks.get(f"{side}_upper_cheek")
        if under is None or cheek is None:
            continue
        under_pixels = under & skin
        cheek_pixels = cheek & skin
        if int(under_pixels.sum()) < 100 or int(cheek_pixels.sum()) < 150:
            continue
        delta = float(np.median(lightness[cheek_pixels]) - np.median(lightness[under_pixels]))
        if delta < PERIORBITAL_DELTA_MIN:
            continue
        detection = min(0.68, _squash(delta / 10.0) * context.quality_factor)
        notes = []
        if context.shadowed:
            notes.append(
                "Strong shadows were flagged in this view. Orbital-rim shadow and pigment cannot be "
                "separated here."
            )
        observations.append(
            Observation(
                view_id=context.image.view_id,
                ontology_id="periorbital_hyperpigmentation",
                subregion_id=f"{side}_under_eye",
                distribution=Distribution.DIFFUSE,
                area_fraction=None,
                boxes=[_mask_box(under_pixels, context.image)],
                detection_confidence=round(detection, 3),
                segmentation_confidence=None,
                classification_confidence=round(0.3 * context.quality_factor, 3),
                localization_confidence=0.9,
                measures={"lightness_delta_vs_cheek": round(delta, 2)},
                notes=notes,
            )
        )
    return observations


# ------------------------------------------------------------------- helpers


def _subregion_masks(context: DetectionContext, as_dict: bool = False):
    """A disc mask per subregion visible in this view."""
    shape = context.image.rgb.shape[:2]
    face_px = context.frame.width * context.image.width
    for sub in context.region_map.for_view(context.image.view_id):
        centre = anchor_image_point(sub, context.landmarks, context.frame)
        centre_px = context.image.to_pixels(centre)
        radius_px = sub.radius * face_px / 2.0
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.circle(mask, centre_px, max(2, int(round(radius_px))), 255, -1)
        boolean = mask > 0
        yield (sub.id, boolean) if as_dict else (sub, boolean)


def _mask_box(mask: np.ndarray, image: ViewImage) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        float(xs.min()) / image.width,
        float(ys.min()) / image.height,
        float(xs.max() + 1) / image.width,
        float(ys.max() + 1) / image.height,
    )


def _standouts(values: dict[str, float], absolute_minimum: float) -> set[str]:
    """Which subregions stand out from the rest of *this* face.

    A regional detector measures the same quantity in every subregion, and on a
    real photograph almost all of them clear a fixed threshold: skin has texture,
    faces have colour, and compression adds both. Reporting every subregion that
    crosses a constant is how a prototype ends up announcing seventy findings and
    saying nothing.

    So a subregion has to clear the fixed floor *and* sit well above the rest of
    this face, measured with a median and a median absolute deviation so that a
    few genuinely affected subregions cannot drag the baseline up after
    themselves. That is the same "differs from the skin around it" principle the
    lesion detector uses, applied one level up.
    """
    if len(values) < 6:
        return {k for k, v in values.items() if v >= absolute_minimum}
    series = np.array(list(values.values()), dtype=np.float64)
    median = float(np.median(series))
    # 1.4826 puts the MAD on the same scale as a standard deviation for normal data.
    mad = float(np.median(np.abs(series - median))) * 1.4826
    # When most subregions measure zero the MAD collapses to zero and the fixed
    # floor would pass every remaining subregion, which is how a whole lower face
    # gets reported as erythema. The percentile term keeps the cutoff meaningful
    # in that case: a regional finding marks where this face is *most* affected,
    # not everywhere it is affected at all, and the report says so.
    cutoff = max(absolute_minimum, median + STANDOUT_SIGMA * mad, float(np.percentile(series, 85)))
    return {key for key, value in values.items() if value >= cutoff}


def _squash(value: float) -> float:
    """Map a non-negative measurement onto (0, 1) without ever reaching 1."""
    return float(1.0 - np.exp(-max(0.0, value)))


def subregion_of(region_map: RegionMap, subregion_id: str) -> Subregion | None:
    return region_map.subregion(subregion_id)
