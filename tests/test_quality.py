"""Image quality: never proceed silently with an unusable photograph."""

from __future__ import annotations

import cv2
import numpy as np

from pipeline.landmarks import LandmarkResult, Pose, estimate_pose, view_matches_pose
from pipeline.quality import assess_view
from pipeline.schemas import CheckResult, ViewQualityStatus


def result_for(landmarks, pose: Pose | None = None) -> LandmarkResult:
    xs = [p[0] for p in landmarks]
    ys = [p[1] for p in landmarks]
    return LandmarkResult(
        found=True,
        points=landmarks,
        points_3d=[(x, y, 0.0) for x, y in landmarks],
        pose=pose or Pose(0.0, 0.0, 0.0),
        face_area_fraction=(max(xs) - min(xs)) * (max(ys) - min(ys)),
    )


def test_no_face_means_unusable_and_nothing_else_is_claimed(synthetic_face, frontal_landmarks):
    image = synthetic_face()
    outcome = assess_view(image, LandmarkResult(False, [], [], None, 0.0, "No face was found."))
    assert outcome.usable is False
    assert outcome.quality.status is ViewQualityStatus.UNUSABLE
    assert outcome.quality.checks["face_visibility"] is CheckResult.FAIL
    assert outcome.quality.messages


def test_a_clean_synthetic_face_passes_the_structural_checks(synthetic_face, frontal_landmarks):
    outcome = assess_view(synthetic_face(), result_for(frontal_landmarks))
    assert outcome.usable is True
    for name in ("face_visibility", "resolution", "exposure", "lighting_uniformity", "occlusion"):
        assert outcome.quality.checks[name] is CheckResult.PASS, name


def test_blur_is_detected_and_explained(synthetic_face, frontal_landmarks):
    image = synthetic_face()
    sharp = assess_view(image, result_for(frontal_landmarks))

    blurred = synthetic_face()
    blurred.rgb = cv2.GaussianBlur(blurred.rgb, (0, 0), 6.0)
    soft = assess_view(blurred, result_for(frontal_landmarks))

    assert soft.quality.measurements["sharpness"] < sharp.quality.measurements["sharpness"]
    assert soft.quality.checks["sharpness"] is not CheckResult.PASS
    assert any("focus" in m or "blur" in m.lower() for m in soft.quality.messages)


def test_uneven_side_lighting_is_detected_on_the_correct_side(synthetic_face, frontal_landmarks):
    image = synthetic_face()
    # Darken the image's right half, which is the SUBJECT'S LEFT.
    image.rgb[:, image.width // 2:] = (image.rgb[:, image.width // 2:] * 0.5).astype(np.uint8)

    outcome = assess_view(image, result_for(frontal_landmarks))
    assert outcome.quality.checks["lighting_uniformity"] is not CheckResult.PASS
    assert any("subject's left" in m for m in outcome.quality.messages)


def test_underexposure_is_detected(synthetic_face, frontal_landmarks):
    image = synthetic_face()
    image.rgb = (image.rgb * 0.18).astype(np.uint8)
    outcome = assess_view(image, result_for(frontal_landmarks))
    assert outcome.quality.checks["exposure"] is not CheckResult.PASS
    assert any("underexposed" in m for m in outcome.quality.messages)


def test_an_occluding_object_is_detected(synthetic_face, frontal_landmarks):
    image = synthetic_face()
    # A dark band across the face, as hair or a hand would be.
    top = int(image.height * 0.34)
    image.rgb[top:top + int(image.height * 0.12), :] = (18, 20, 26)
    outcome = assess_view(image, result_for(frontal_landmarks))
    assert outcome.quality.checks["occlusion"] is not CheckResult.PASS
    assert any("skin" in m for m in outcome.quality.messages)


def test_a_face_that_fills_too_little_of_the_frame_fails_resolution(synthetic_face, frontal_landmarks):
    tiny = [(0.5 + (x - 0.5) * 0.12, 0.5 + (y - 0.5) * 0.12) for x, y in frontal_landmarks]
    outcome = assess_view(synthetic_face(), result_for(tiny))
    assert outcome.quality.checks["resolution"] is CheckResult.FAIL
    assert any("pixels wide" in m for m in outcome.quality.messages)


def test_a_front_photo_submitted_as_a_profile_is_called_out(synthetic_face, frontal_landmarks):
    image = synthetic_face()
    image.view_id = "left_profile"
    outcome = assess_view(image, result_for(frontal_landmarks, pose=Pose(0.0, 0.0, 0.0)))
    assert outcome.quality.checks["orientation_matches_requested_view"] is CheckResult.WARN
    assert any("left profile" in m for m in outcome.quality.messages)


# ------------------------------------------------------------------ pose signs


def shifted_nose(landmarks, dx: float):
    """Move the nose tip sideways, which is what turning the head does to it."""
    points = [(x, y, 0.0) for x, y in landmarks]
    x, y, z = points[1]
    points[1] = (x + dx, y, z)
    return points


def test_yaw_is_positive_when_the_subjects_left_faces_the_camera(frontal_landmarks):
    """Turning the left cheek to the camera moves the nose towards the image
    left. The sign convention has to survive that, or every profile is mirrored."""
    neutral = estimate_pose([(x, y, 0.0) for x, y in frontal_landmarks])
    assert abs(neutral.yaw_deg) < 2.0

    left_profile = estimate_pose(shifted_nose(frontal_landmarks, -0.18))
    right_profile = estimate_pose(shifted_nose(frontal_landmarks, +0.18))
    assert left_profile.yaw_deg > 20
    assert right_profile.yaw_deg < -20

    assert view_matches_pose("left_profile", left_profile)[0]
    assert view_matches_pose("right_profile", right_profile)[0]
    assert not view_matches_pose("right_profile", left_profile)[0]


def test_roll_follows_the_eye_line(frontal_landmarks):
    points = [(x, y, 0.0) for x, y in frontal_landmarks]
    x, y, z = points[263]                       # the subject's left eye, outer corner
    points[263] = (x, y + 0.05, z)              # pushed down the frame
    assert estimate_pose(points).roll_deg > 2.0
