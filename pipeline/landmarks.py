"""Face detection, landmarks and pose.

Wraps MediaPipe Face Landmarker. The wrapper exists so the rest of the pipeline
depends on a list of 468 normalized points and nothing else: tests feed synthetic
landmarks through the same interface, and a different landmarker could be
substituted without touching anatomy, detection or fusion.

Pose is estimated from landmark geometry, not from a calibrated PnP solve. It is
accurate enough to answer "is this actually the profile that was asked for?" and
is labelled as approximate wherever it is reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .imaging import ViewImage
from .paths import FACE_LANDMARKER_URL, face_landmarker_task
from .regions import CHIN, LEFT_EDGE, RIGHT_EDGE, TOP

#: The face mesh without the iris refinement, which is what the region map indexes.
FACE_MESH_POINTS = 468

Point = tuple[float, float]


class LandmarkerUnavailable(RuntimeError):
    """The model file is missing, with the one command that fixes it."""


@dataclass(frozen=True)
class Pose:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


@dataclass(frozen=True)
class LandmarkResult:
    found: bool
    #: 468 (x, y) pairs in normalized image coordinates, or empty when not found.
    points: list[Point]
    #: The same points with z, for the few places depth helps (pose sanity).
    points_3d: list[tuple[float, float, float]]
    pose: Pose | None
    #: Fraction of the frame the face bounding box covers.
    face_area_fraction: float
    message: str | None = None


def _require_model() -> Path:
    path = face_landmarker_task()
    if not path.is_file():
        raise LandmarkerUnavailable(
            f"The face landmarker model is not at {path}.\n"
            f"Fetch it once with:  python -m pipeline.fetch_model\n"
            f"(it is {FACE_LANDMARKER_URL})"
        )
    return path


class FaceLandmarker:
    """Lazily-built MediaPipe landmarker. Build once, reuse across views."""

    def __init__(self, model_path: Path | None = None) -> None:
        self._model_path = model_path or _require_model()
        self._landmarker = None

    def _ensure(self):
        if self._landmarker is None:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                FaceLandmarker as MPFaceLandmarker,
                FaceLandmarkerOptions,
                RunningMode,
            )

            self._mp = mp
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = MPFaceLandmarker.create_from_options(options)
        return self._landmarker

    def detect(self, image: ViewImage) -> LandmarkResult:
        landmarker = self._ensure()
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image.rgb),
        )
        result = landmarker.detect(mp_image)
        if not result.face_landmarks:
            return LandmarkResult(
                found=False, points=[], points_3d=[], pose=None, face_area_fraction=0.0,
                message="No face was found in this photograph.",
            )

        raw = result.face_landmarks[0]
        if len(raw) < FACE_MESH_POINTS:
            return LandmarkResult(
                found=False, points=[], points_3d=[], pose=None, face_area_fraction=0.0,
                message=(
                    f"The landmarker returned {len(raw)} points; the region map needs "
                    f"{FACE_MESH_POINTS}."
                ),
            )

        points_3d = [(p.x, p.y, p.z) for p in raw[:FACE_MESH_POINTS]]
        points = [(x, y) for x, y, _ in points_3d]
        return LandmarkResult(
            found=True,
            points=points,
            points_3d=points_3d,
            pose=estimate_pose(points_3d),
            face_area_fraction=_area_fraction(points),
            message=None,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> FaceLandmarker:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _area_fraction(points: list[Point]) -> float:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return max(0.0, min(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys))))


def estimate_pose(points_3d: list[tuple[float, float, float]]) -> Pose:
    """Approximate head pose from landmark geometry.

    Signs, fixed here and used everywhere:

    * **Yaw** is positive when the subject's **left** cheek turns towards the
      camera (the left-profile direction) and negative for the right profile.
      It comes from how far the nose tip sits from the midpoint of the two
      tragions, as a fraction of half the face width; at +-1 the nose is over an
      ear, about 90 degrees, so the mapping is asin-shaped. Turning the left
      cheek to the camera moves the nose towards the image left, hence the
      negation.
    * **Pitch** is positive with the chin raised. It comes from where the nose
      tip sits between the brow line and the chin compared with a neutral face.
    * **Roll** is positive when the subject's left eye sits lower in the frame.
      It is the angle of the line between the outer eye corners, and is the only
      one of the three that is close to exact.

    All three are approximations from a single view and are reported as such.
    """
    right = np.array(points_3d[RIGHT_EDGE][:2])
    left = np.array(points_3d[LEFT_EDGE][:2])
    nose = np.array(points_3d[1][:2])
    chin = np.array(points_3d[CHIN][:2])
    top = np.array(points_3d[TOP][:2])
    right_eye = np.array(points_3d[33][:2])
    left_eye = np.array(points_3d[263][:2])

    roll = math.degrees(math.atan2(left_eye[1] - right_eye[1], left_eye[0] - right_eye[0]))

    centre_x = (left[0] + right[0]) / 2.0
    half_width = max((left[0] - right[0]) / 2.0, 1e-6)
    offset = (nose[0] - centre_x) / half_width
    yaw = -math.degrees(math.asin(max(-1.0, min(1.0, offset))))

    height = max(chin[1] - top[1], 1e-6)
    nose_v = (nose[1] - top[1]) / height
    # A neutral face puts the nose tip at about 0.62 of the way down this span.
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, (nose_v - 0.62) * 2.4))))

    return Pose(yaw_deg=round(yaw, 1), pitch_deg=round(pitch, 1), roll_deg=round(roll, 1))


#: What each requested view's yaw should look like, in degrees, and how far off
#: is still acceptable before the view is called mismatched.
EXPECTED_YAW = {"front": (0.0, 18.0), "left_profile": (55.0, 35.0), "right_profile": (-55.0, 35.0)}


def view_matches_pose(view_id: str, pose: Pose | None) -> tuple[bool, str | None]:
    """Is this photograph actually the view that was asked for?"""
    if pose is None:
        return (False, "Pose could not be estimated.")
    expected, tolerance = EXPECTED_YAW[view_id]
    delta = abs(pose.yaw_deg - expected)
    if delta <= tolerance:
        return (True, None)
    return (
        False,
        f"This was submitted as the {view_id.replace('_', ' ')} but the head is turned "
        f"{pose.yaw_deg:.0f} degrees, not about {expected:.0f}.",
    )
