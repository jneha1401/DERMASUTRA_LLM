"""Image-quality assessment.

Section 3 of the master prompt: never silently proceed with an unusable image.
Every check returns pass / warn / fail together with the number behind it, and a
message written for the person who took the photograph, saying what to change.

Thresholds are stated as module constants rather than buried in the code, because
they are the part of this module most likely to need tuning against real captures.
They are engineering defaults, not validated cut-offs.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .imaging import ViewImage, skin_mask
from .landmarks import LandmarkResult, view_matches_pose
from .schemas import CheckResult, ViewQuality, ViewQualityStatus

# Variance of the Laplacian inside the face, normalized by face size.
SHARPNESS_FAIL = 12.0
SHARPNESS_WARN = 45.0

# Mean L* of facial skin, 0..100.
EXPOSURE_DARK_FAIL, EXPOSURE_DARK_WARN = 22.0, 33.0
EXPOSURE_BRIGHT_WARN, EXPOSURE_BRIGHT_FAIL = 82.0, 90.0
# Fraction of facial skin clipped at either end.
CLIPPING_WARN, CLIPPING_FAIL = 0.02, 0.08

# Ratio of mean brightness between the darker and lighter half of the face.
UNIFORMITY_WARN, UNIFORMITY_FAIL = 0.82, 0.62

# A cast shadow: facial skin well below the face's own median lightness. Ordinary
# modelling shadow on a lit face runs to about 15% of the skin at this ratio, so
# the warn level sits above that rather than firing on every three-dimensional
# face. Measured across the sample sets before being set.
SHADOW_RATIO = 0.55
SHADOW_WARN, SHADOW_FAIL = 0.18, 0.40

# Face bounding box as a fraction of the frame.
FACE_AREA_FAIL, FACE_AREA_WARN = 0.04, 0.10
# Face width in pixels.
FACE_PIXELS_FAIL, FACE_PIXELS_WARN = 180, 320

# Fraction of the face oval whose colour is far from the face's own skin colour.
OCCLUSION_WARN, OCCLUSION_FAIL = 0.14, 0.32

# 8x8 blockiness, relative to overall edge energy. Ordinary web-quality JPEGs of
# a face measure 0.25-0.5 here and are perfectly usable, so the warn level sits
# above that. Also measured across the sample sets first.
COMPRESSION_WARN, COMPRESSION_FAIL = 0.55, 1.1

#: Only these checks can make a view unusable. The rest describe what the view is
#: bad at, which belongs in the report as a limitation on the findings, not as a
#: refusal to look: a heavily compressed photograph still shows where the lesions
#: are, it just cannot be trusted on fine texture.
BLOCKING_CHECKS = frozenset({"face_visibility", "sharpness", "exposure", "resolution"})


@dataclass
class QualityOutcome:
    quality: ViewQuality
    #: True when detectors may run on this view at all.
    usable: bool


def _worst(*results: CheckResult) -> CheckResult:
    if CheckResult.FAIL in results:
        return CheckResult.FAIL
    if CheckResult.WARN in results:
        return CheckResult.WARN
    return CheckResult.PASS


def _band(value: float, warn: float, fail: float, *, higher_is_worse: bool) -> CheckResult:
    if higher_is_worse:
        if value >= fail:
            return CheckResult.FAIL
        return CheckResult.WARN if value >= warn else CheckResult.PASS
    if value <= fail:
        return CheckResult.FAIL
    return CheckResult.WARN if value <= warn else CheckResult.PASS


def assess_view(
    image: ViewImage,
    landmarks: LandmarkResult,
) -> QualityOutcome:
    """Run every check for one view."""
    checks: dict[str, CheckResult] = {}
    messages: list[str] = []
    measurements: dict[str, float] = {}

    # --- face visibility first: without a face nothing else is meaningful ---
    if not landmarks.found:
        checks["face_visibility"] = CheckResult.FAIL
        messages.append(
            landmarks.message or "No face was found. Retake with the whole face in frame, unobstructed."
        )
        for name in (
            "sharpness", "exposure", "lighting_uniformity", "strong_shadows",
            "occlusion", "resolution", "orientation_matches_requested_view", "compression",
        ):
            checks[name] = CheckResult.FAIL
        return QualityOutcome(
            quality=ViewQuality(
                status=ViewQualityStatus.UNUSABLE, checks=checks,
                messages=messages, measurements=measurements,
            ),
            usable=False,
        )

    points = landmarks.points
    mask = skin_mask(image, points)
    skin = mask > 0
    skin_pixels = int(skin.sum())
    measurements["skin_pixels"] = float(skin_pixels)

    if skin_pixels < 500:
        checks["face_visibility"] = CheckResult.FAIL
        messages.append("Too little facial skin is visible to assess anything.")
        return QualityOutcome(
            quality=ViewQuality(
                status=ViewQualityStatus.UNUSABLE, checks=checks,
                messages=messages, measurements=measurements,
            ),
            usable=False,
        )
    checks["face_visibility"] = CheckResult.PASS

    lab = image.lab()
    lightness = lab[..., 0]
    gray = image.gray()

    face_width_px = (max(p[0] for p in points) - min(p[0] for p in points)) * image.width
    measurements["face_width_px"] = round(face_width_px, 1)
    measurements["face_area_fraction"] = round(landmarks.face_area_fraction, 4)

    # --- resolution ---
    area_check = _band(landmarks.face_area_fraction, FACE_AREA_WARN, FACE_AREA_FAIL, higher_is_worse=False)
    pixel_check = _band(face_width_px, FACE_PIXELS_WARN, FACE_PIXELS_FAIL, higher_is_worse=False)
    checks["resolution"] = _worst(area_check, pixel_check)
    if checks["resolution"] is not CheckResult.PASS:
        messages.append(
            f"The face is only about {face_width_px:.0f} pixels wide. Move closer, or send the "
            "full-resolution photograph; small lesions and fine vessels cannot be resolved at this size."
        )

    # --- sharpness, measured inside the face only ---
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(laplacian[skin].var())
    # Normalize out face size: a face twice as wide has roughly four times the
    # Laplacian energy for the same perceived sharpness.
    sharpness_norm = sharpness * (320.0 / max(face_width_px, 1.0)) ** 2
    measurements["sharpness"] = round(sharpness_norm, 2)
    checks["sharpness"] = _band(sharpness_norm, SHARPNESS_WARN, SHARPNESS_FAIL, higher_is_worse=False)
    if checks["sharpness"] is CheckResult.FAIL:
        messages.append("The face is out of focus. Retake it; nothing fine-grained can be assessed.")
    elif checks["sharpness"] is CheckResult.WARN:
        messages.append("Mild blur. Small lesions and fine vessels may have been missed.")

    # --- exposure ---
    mean_l = float(lightness[skin].mean())
    clipped_low = float((lightness[skin] < 3.0).mean())
    clipped_high = float((lightness[skin] > 98.0).mean())
    measurements |= {
        "mean_lightness": round(mean_l, 2),
        "clipped_shadows": round(clipped_low, 4),
        "clipped_highlights": round(clipped_high, 4),
    }
    exposure = CheckResult.PASS
    if mean_l <= EXPOSURE_DARK_FAIL or mean_l >= EXPOSURE_BRIGHT_FAIL:
        exposure = CheckResult.FAIL
    elif mean_l <= EXPOSURE_DARK_WARN or mean_l >= EXPOSURE_BRIGHT_WARN:
        exposure = CheckResult.WARN
    clipping = _band(max(clipped_low, clipped_high), CLIPPING_WARN, CLIPPING_FAIL, higher_is_worse=True)
    checks["exposure"] = _worst(exposure, clipping)
    if exposure is not CheckResult.PASS:
        messages.append(
            "The face is underexposed." if mean_l < 50 else "The face is overexposed."
        )
    if clipping is not CheckResult.PASS:
        where = "highlights" if clipped_high >= clipped_low else "shadows"
        messages.append(
            f"About {max(clipped_low, clipped_high) * 100:.0f}% of facial skin is clipped in the {where}, "
            "so colour there carries no information."
        )

    # --- lighting uniformity, left half against right half of the face ---
    centre_x_px = int(round(((max(p[0] for p in points) + min(p[0] for p in points)) / 2) * image.width))
    columns = np.arange(image.width)[None, :].repeat(image.height, axis=0)
    left_half = skin & (columns < centre_x_px)
    right_half = skin & (columns >= centre_x_px)
    # Image-left is the subject's right, because the photograph is not mirrored.
    subject_right_l = subject_left_l = 0.0
    ratio = 1.0
    if left_half.sum() > 100 and right_half.sum() > 100:
        subject_right_l = float(lightness[left_half].mean())
        subject_left_l = float(lightness[right_half].mean())
        ratio = min(subject_right_l, subject_left_l) / max(subject_right_l, subject_left_l, 1e-6)
    measurements["lighting_ratio"] = round(ratio, 3)
    checks["lighting_uniformity"] = _band(ratio, UNIFORMITY_WARN, UNIFORMITY_FAIL, higher_is_worse=False)
    if checks["lighting_uniformity"] is not CheckResult.PASS:
        darker = "subject's right" if subject_right_l < subject_left_l else "subject's left"
        messages.append(
            f"Lighting falls off towards the {darker} side. Redness and pigmentation readings on that "
            "side carry lower confidence. Face an even, diffuse light source."
        )

    # --- strong shadows ---
    median_l = float(np.median(lightness[skin]))
    shadow_fraction = float((lightness[skin] < median_l * SHADOW_RATIO).mean())
    measurements["shadow_fraction"] = round(shadow_fraction, 4)
    checks["strong_shadows"] = _band(shadow_fraction, SHADOW_WARN, SHADOW_FAIL, higher_is_worse=True)
    if checks["strong_shadows"] is not CheckResult.PASS:
        messages.append(
            f"About {shadow_fraction * 100:.0f}% of the face is in shadow. Shadow and pigment cannot be "
            "told apart where that happens, so some areas may be reported as not assessable."
        )

    # --- occlusion: how much of the face oval is not the face's own skin colour ---
    occlusion = _occlusion_fraction(lab, mask)
    measurements["occlusion_fraction"] = round(occlusion, 4)
    checks["occlusion"] = _band(occlusion, OCCLUSION_WARN, OCCLUSION_FAIL, higher_is_worse=True)
    if checks["occlusion"] is not CheckResult.PASS:
        messages.append(
            f"About {occlusion * 100:.0f}% of the face area does not look like skin — hair, a hand, "
            "glasses or heavy makeup. Those areas were not assessed."
        )

    # --- is this the view that was asked for ---
    matches, mismatch = view_matches_pose(image.view_id, landmarks.pose)
    checks["orientation_matches_requested_view"] = CheckResult.PASS if matches else CheckResult.WARN
    if mismatch:
        messages.append(mismatch)
    if landmarks.pose is not None:
        measurements |= {
            "yaw_deg": landmarks.pose.yaw_deg,
            "pitch_deg": landmarks.pose.pitch_deg,
            "roll_deg": landmarks.pose.roll_deg,
        }
        if abs(landmarks.pose.pitch_deg) > 12:
            messages.append(
                f"The head is tilted {'up' if landmarks.pose.pitch_deg > 0 else 'down'} by about "
                f"{abs(landmarks.pose.pitch_deg):.0f} degrees, so area estimates near the "
                f"{'forehead' if landmarks.pose.pitch_deg > 0 else 'jawline'} are foreshortened."
            )

    # --- compression ---
    blockiness = _blockiness(gray)
    measurements["blockiness"] = round(blockiness, 4)
    checks["compression"] = _band(blockiness, COMPRESSION_WARN, COMPRESSION_FAIL, higher_is_worse=True)
    if checks["compression"] is not CheckResult.PASS:
        messages.append(
            "Heavy JPEG compression. Fine texture, scaling and vessels are unreliable in this photograph."
        )

    blocking = _worst(*(result for name, result in checks.items() if name in BLOCKING_CHECKS))
    overall = _worst(*checks.values())
    if blocking is CheckResult.FAIL:
        status, usable = ViewQualityStatus.UNUSABLE, False
    elif overall is not CheckResult.PASS:
        status, usable = ViewQualityStatus.DEGRADED, True
    else:
        status, usable = ViewQualityStatus.USABLE, True

    return QualityOutcome(
        quality=ViewQuality(status=status, checks=checks, messages=messages, measurements=measurements),
        usable=usable,
    )


def _occlusion_fraction(lab: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of the masked area whose colour is far from that area's own median.

    Deliberately relative: it asks "is this the same surface as the rest of the
    face?", which is a question about this photograph, rather than comparing
    against any fixed skin-tone range. Nothing here infers ethnicity or any other
    trait, and no absolute skin-colour thresholds are used anywhere.
    """
    inside = mask > 0
    if inside.sum() < 100:
        return 1.0
    values = lab[inside]
    median = np.median(values, axis=0)
    # Weight lightness less than hue: shading varies a lot, hue much less.
    weights = np.array([0.45, 1.0, 1.0], dtype=np.float32)
    distance = np.sqrt((((values - median) * weights) ** 2).sum(axis=1))
    spread = float(np.percentile(distance, 75)) or 1.0
    return float((distance > max(4.0 * spread, 18.0)).mean())


def _blockiness(gray: np.ndarray) -> float:
    """Energy on the JPEG 8x8 grid relative to energy everywhere else."""
    column_diff = np.abs(np.diff(gray.astype(np.float32), axis=1))
    if column_diff.shape[1] < 16:
        return 0.0
    on_grid = column_diff[:, 7::8]
    overall = float(column_diff.mean()) or 1e-6
    return float(max(0.0, on_grid.mean() / overall - 1.0))
