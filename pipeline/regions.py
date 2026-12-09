"""The anatomical region map, and placing a point in the face into a subregion.

Reads ``web/data/regions.json`` — the same file the dashboard reads — so a
finding assigned to ``left_central_cheek`` here is drawn on the left central
cheek there.

Everything in this module works in the **face frame**: u runs -1 (subject's right
ear) to +1 (subject's left ear), v runs 0 (chin) to 1 (top of the forehead). The
frame is built from four landmarks, so it follows the face regardless of where
the face sits in the photograph or how large it is. Left and right are always the
subject's own.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .paths import REGIONS_JSON

#: Face-frame landmarks: right tragion, left tragion, forehead top, chin bottom.
RIGHT_EDGE, LEFT_EDGE, TOP, CHIN = 234, 454, 10, 152

#: The face-oval ring, used to test whether a point is on the face at all.
FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
)

#: Rings that are not skin and must be excluded from every detector.
LEFT_EYE_RING = (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)
RIGHT_EYE_RING = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
LIPS_RING = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
LEFT_BROW_RING = (336, 296, 334, 293, 300, 276, 283, 282, 295, 285)
RIGHT_BROW_RING = (107, 66, 105, 63, 70, 46, 53, 52, 65, 55)

EXCLUDED_RINGS: tuple[tuple[int, ...], ...] = (
    LEFT_EYE_RING, RIGHT_EYE_RING, LIPS_RING, LEFT_BROW_RING, RIGHT_BROW_RING,
)


@dataclass(frozen=True)
class Subregion:
    id: str
    name: str
    region_id: str
    region_name: str
    side: str
    anchors: tuple[int, ...]
    nudge: tuple[float, float]
    radius: float
    views: tuple[str, ...]
    assessable: bool
    note: str | None

    def visible_in(self, view_id: str) -> bool:
        return view_id in self.views


@dataclass(frozen=True)
class RegionMap:
    version: str
    landmark_convention: str
    regions: tuple[tuple[str, str], ...]          # (id, name)
    subregions: tuple[Subregion, ...]

    def subregion(self, subregion_id: str) -> Subregion | None:
        return self._by_id.get(subregion_id)

    def for_view(self, view_id: str) -> tuple[Subregion, ...]:
        return tuple(s for s in self.subregions if s.visible_in(view_id) and s.assessable)

    @property
    def _by_id(self) -> dict[str, Subregion]:
        return {s.id: s for s in self.subregions}


@lru_cache(maxsize=4)
def load_region_map(path: Path | str = REGIONS_JSON) -> RegionMap:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    subregions: list[Subregion] = []
    regions: list[tuple[str, str]] = []
    for region in raw["regions"]:
        regions.append((region["id"], region["name"]))
        for sub in region["subregions"]:
            nudge = sub.get("nudge") or [0.0, 0.0]
            subregions.append(
                Subregion(
                    id=sub["id"],
                    name=sub["name"],
                    region_id=region["id"],
                    region_name=region["name"],
                    side=sub["side"],
                    anchors=tuple(sub["anchors"]),
                    nudge=(float(nudge[0]), float(nudge[1])),
                    radius=float(sub["radius"]),
                    views=tuple(sub.get("views") or ()),
                    assessable=bool(sub.get("assessable", True)),
                    note=sub.get("note"),
                )
            )
    return RegionMap(
        version=raw["region_map_version"],
        landmark_convention=raw["landmark_convention"],
        regions=tuple(regions),
        subregions=tuple(subregions),
    )


# ------------------------------------------------------------------ the frame

Point = tuple[float, float]


@dataclass(frozen=True)
class FaceFrame:
    """Maps between a view's normalized image coordinates and the face frame.

    Image coordinates are x right, y **down** (the image convention). The face
    frame is u right, v **up** (the anatomical convention), so v flips sign.
    """

    centre_x: float
    chin_y: float
    half_width: float
    height: float

    @property
    def width(self) -> float:
        return self.half_width * 2.0

    def to_face(self, point: Point) -> Point:
        x, y = point
        return ((x - self.centre_x) / self.half_width, (self.chin_y - y) / self.height)

    def to_image(self, uv: Point) -> Point:
        u, v = uv
        return (self.centre_x + u * self.half_width, self.chin_y - v * self.height)

    def image_distance_to_face_widths(self, distance: float) -> float:
        return distance / self.width


def face_frame(landmarks: list[Point]) -> FaceFrame:
    """Build the frame from the four edge landmarks of one view."""
    right_x = landmarks[RIGHT_EDGE][0]
    left_x = landmarks[LEFT_EDGE][0]
    half_width = (left_x - right_x) / 2.0
    if half_width <= 0:
        # A profile view can collapse or invert the width; fall back to the eye
        # span so the frame stays usable rather than dividing by zero.
        half_width = max(abs(landmarks[263][0] - landmarks[33][0]), 1e-6)
    chin_y = landmarks[CHIN][1]
    height = chin_y - landmarks[TOP][1]
    if height <= 0:
        height = 1e-6
    return FaceFrame(
        centre_x=(left_x + right_x) / 2.0,
        chin_y=chin_y,
        half_width=half_width,
        height=height,
    )


def anchor_image_point(sub: Subregion, landmarks: list[Point], frame: FaceFrame) -> Point:
    """Where this subregion's centre falls in the view, in normalized image units."""
    xs = [landmarks[i][0] for i in sub.anchors]
    ys = [landmarks[i][1] for i in sub.anchors]
    x = sum(xs) / len(xs) + sub.nudge[0] * frame.width
    y = sum(ys) / len(ys) - sub.nudge[1] * frame.width      # nudge v is up, image y is down
    return (x, y)


@dataclass(frozen=True)
class Assignment:
    subregion_id: str
    region_id: str
    #: Distance from the subregion centre, as a fraction of its own radius.
    normalized_distance: float
    #: 1.0 at the centre, falling to 0 at the edge of the search radius.
    localization_confidence: float


#: A point this much further out than the subregion's own radius is not assigned.
SEARCH_SLACK = 1.4


def assign_point(
    point: Point,
    view_id: str,
    landmarks: list[Point],
    frame: FaceFrame,
    region_map: RegionMap | None = None,
) -> Assignment | None:
    """Place a point in the view into the subregion whose extent best contains it.

    Only subregions that this view can actually show are considered, so a lesion
    found in the right profile is never assigned to a left-side subregion.
    Returns ``None`` when nothing is near enough — the caller reports that as an
    unlocalized observation rather than inventing a location.
    """
    region_map = region_map or load_region_map()
    best: Assignment | None = None
    for sub in region_map.for_view(view_id):
        centre = anchor_image_point(sub, landmarks, frame)
        distance = math.dist(point, centre)
        extent = sub.radius * frame.width          # radius is the extent across
        if extent <= 0:
            continue
        normalized = distance / (extent / 2.0)
        if normalized > SEARCH_SLACK:
            continue
        confidence = max(0.0, min(1.0, 1.0 - normalized / SEARCH_SLACK))
        if best is None or normalized < best.normalized_distance:
            best = Assignment(
                subregion_id=sub.id,
                region_id=sub.region_id,
                normalized_distance=normalized,
                localization_confidence=round(confidence, 3),
            )
    return best


def polygon(indices: tuple[int, ...], landmarks: list[Point]) -> list[Point]:
    return [landmarks[i] for i in indices]
