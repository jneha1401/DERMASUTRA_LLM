"""The region map, and placing points into it."""

from __future__ import annotations

import pytest

from pipeline.regions import (
    SEARCH_SLACK,
    anchor_image_point,
    assign_point,
    face_frame,
    load_region_map,
)

EXPECTED_SUBREGION_COUNT = 48      # section 5B of the master prompt, counted


def test_map_covers_every_region_the_prompt_asks_for():
    region_map = load_region_map()
    assert len(region_map.subregions) == EXPECTED_SUBREGION_COUNT
    assert {r[0] for r in region_map.regions} == {
        "forehead", "glabella_brow", "periorbital", "nose", "cheeks",
        "nasolabial", "perioral", "chin_jaw", "other",
    }


def test_ids_are_unique_and_anchors_are_in_range():
    region_map = load_region_map()
    ids = [s.id for s in region_map.subregions]
    assert len(ids) == len(set(ids))
    for sub in region_map.subregions:
        assert sub.anchors, f"{sub.id} has no anchors"
        assert all(0 <= i < 468 for i in sub.anchors), f"{sub.id} indexes outside the face mesh"
        assert 0 < sub.radius < 0.5


def test_every_anchor_point_lands_in_its_own_subregion(frontal_landmarks):
    """The core guarantee: the anchor the dashboard draws at is the subregion
    the pipeline would assign a lesion at that spot to."""
    region_map = load_region_map()
    frame = face_frame(frontal_landmarks)
    checked = 0
    for sub in region_map.for_view("front"):
        point = anchor_image_point(sub, frontal_landmarks, frame)
        assignment = assign_point(point, "front", frontal_landmarks, frame, region_map)
        assert assignment is not None, f"{sub.id} anchor was assigned to nothing"
        assert assignment.subregion_id == sub.id, (
            f"a point at the {sub.id} anchor was assigned to {assignment.subregion_id}"
        )
        assert assignment.localization_confidence == pytest.approx(1.0)
        checked += 1
    assert checked > 20


def test_anatomical_sides_are_the_subjects_own(frontal_landmarks):
    """The subject's left must sit on the image right, because the photograph is
    not mirrored. Getting this backwards would mirror every finding."""
    frame = face_frame(frontal_landmarks)
    region_map = load_region_map()
    left = anchor_image_point(region_map.subregion("left_central_cheek"), frontal_landmarks, frame)
    right = anchor_image_point(region_map.subregion("right_central_cheek"), frontal_landmarks, frame)
    assert left[0] > right[0]
    # And in the face frame, the subject's left is positive u.
    assert frame.to_face(left)[0] > 0 > frame.to_face(right)[0]


def test_face_frame_puts_chin_at_zero_and_forehead_at_one(frontal_landmarks):
    frame = face_frame(frontal_landmarks)
    assert frame.to_face(frontal_landmarks[152])[1] == pytest.approx(0.0, abs=1e-9)
    assert frame.to_face(frontal_landmarks[10])[1] == pytest.approx(1.0, abs=1e-9)


def test_a_point_far_off_the_face_is_not_assigned(frontal_landmarks):
    frame = face_frame(frontal_landmarks)
    assert assign_point((0.02, 0.02), "front", frontal_landmarks, frame) is None


def test_profile_views_only_offer_their_own_side():
    region_map = load_region_map()
    left_ids = {s.id for s in region_map.for_view("left_profile")}
    assert "left_facial_side" in left_ids
    assert "right_facial_side" not in left_ids
    assert "right_central_cheek" not in left_ids


def test_unassessable_subregions_are_never_detection_targets():
    region_map = load_region_map()
    for view in ("front", "left_profile", "right_profile"):
        assert all(s.assessable for s in region_map.for_view(view))
    assert region_map.subregion("neck").assessable is False
    assert region_map.subregion("left_ear").assessable is False


def test_localization_confidence_falls_off_with_distance(frontal_landmarks):
    region_map = load_region_map()
    frame = face_frame(frontal_landmarks)
    sub = region_map.subregion("central_forehead")
    centre = anchor_image_point(sub, frontal_landmarks, frame)
    extent = sub.radius * frame.width
    offset = (centre[0], centre[1] + extent * 0.35)

    near = assign_point(centre, "front", frontal_landmarks, frame, region_map)
    far = assign_point(offset, "front", frontal_landmarks, frame, region_map)
    assert far is not None
    assert far.localization_confidence < near.localization_confidence

    # Beyond the search slack nothing is assigned to it at all.
    way_out = (centre[0], centre[1] - extent * SEARCH_SLACK * 3)
    result = assign_point(way_out, "front", frontal_landmarks, frame, region_map)
    assert result is None or result.subregion_id != sub.id
