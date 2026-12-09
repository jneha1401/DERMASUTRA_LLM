"""Shared fixtures.

The landmark fixture is real 468-point face geometry, not random numbers: it is
the registration of the face mesh onto the standardised head in
``web/vendor/head/landmarks.json``, flattened to a frontal view. That makes the
anatomy tests meaningful — a point placed at the left cheek anchor really does
have to land in the left cheek — without needing MediaPipe or a photograph of a
person.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROTOTYPE_ROOT = Path(__file__).resolve().parent.parent
if str(PROTOTYPE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTOTYPE_ROOT))

HEAD_LANDMARKS = PROTOTYPE_ROOT / "web" / "vendor" / "head" / "landmarks.json"


@pytest.fixture(scope="session")
def frontal_landmarks() -> list[tuple[float, float]]:
    """468 (x, y) points in normalized image coordinates, facing the camera.

    World space is x right, y up. Image space is x right, y **down**, so y flips.
    The face is scaled to fill a comfortable share of the frame, the way a real
    frontal capture would.
    """
    world = json.loads(HEAD_LANDMARKS.read_text(encoding="utf-8"))["points"]
    xs = np.array([p[0] for p in world])
    ys = np.array([p[1] for p in world])
    half_width = (xs.max() - xs.min()) / 2.0
    scale = 0.62 / (half_width * 2.0)          # face spans ~62% of the frame width
    centre_x = (xs.max() + xs.min()) / 2.0
    centre_y = (ys.max() + ys.min()) / 2.0
    return [
        (0.5 + (x - centre_x) * scale, 0.5 - (y - centre_y) * scale)
        for x, y in zip(xs, ys)
    ]


@pytest.fixture
def synthetic_face(frontal_landmarks):
    """A factory for plain synthetic faces, for testing the detectors.

    A flat skin fill with fine grain inside the real face-oval geometry. It is a
    test pattern, not a picture of anybody: the point is that the detectors are
    exercised against something whose ground truth is known exactly, so "it found
    a dark spot on the left cheek" can be asserted rather than eyeballed.
    """
    import cv2

    from pipeline.imaging import ViewImage
    from pipeline.regions import FACE_OVAL

    def build(
        size: int = 900,
        skin=(206, 168, 146),
        background=(40, 44, 52),
        grain: float = 2.0,
        seed: int = 7,
    ) -> ViewImage:
        rng = np.random.default_rng(seed)
        rgb = np.zeros((size, size, 3), dtype=np.uint8)
        rgb[:, :] = background
        oval = np.array(
            [[int(x * (size - 1)), int(y * (size - 1))] for x, y in
             (frontal_landmarks[i] for i in FACE_OVAL)],
            dtype=np.int32,
        )
        cv2.fillPoly(rgb, [oval], skin)
        if grain:
            noise = rng.normal(0.0, grain, rgb.shape)
            rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return ViewImage(
            view_id="front", rgb=rgb, source_format="PNG",
            original_size=(size, size), transformations=["synthetic"],
        )

    return build


@pytest.fixture
def paint():
    """Paint a filled disc into a ViewImage at a normalized point."""
    import cv2

    def _paint(image, point, radius_fraction, colour):
        centre = image.to_pixels(point)
        radius = max(2, int(round(radius_fraction * image.width)))
        cv2.circle(image.rgb, centre, radius, colour, -1)
        return image

    return _paint


@pytest.fixture(scope="session")
def answers() -> dict:
    """One entry from the existing questionnaire's own sample answers."""
    path = PROTOTYPE_ROOT.parent / "skin-map-demo" / "web" / "sample_answers.json"
    if not path.is_file():
        pytest.skip("the existing questionnaire's sample answers are not in this checkout")
    return json.loads(path.read_text(encoding="utf-8"))[0]["answers"]
