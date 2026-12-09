"""Multi-view fusion: the double-counting rules."""

from __future__ import annotations

import pytest

from pipeline.fusion import fuse
from pipeline.schemas import Distribution, Observation, ViewId


def localized(view: str, subregion: str, count: int, ontology_id: str = "papule_like") -> Observation:
    return Observation(
        view_id=ViewId(view),
        ontology_id=ontology_id,
        subregion_id=subregion,
        distribution=Distribution.LOCALIZED,
        count=count,
        detection_confidence=0.7,
        localization_confidence=0.9,
    )


def diffuse(view: str, subregion: str, area: float, ontology_id: str = "diffuse_erythema") -> Observation:
    return Observation(
        view_id=ViewId(view),
        ontology_id=ontology_id,
        subregion_id=subregion,
        distribution=Distribution.DIFFUSE,
        area_fraction=area,
        detection_confidence=0.6,
        localization_confidence=0.9,
    )


WEIGHTS = {"front": 1.0, "left_profile": 1.0, "right_profile": 0.75}


def test_the_same_lesions_seen_twice_are_not_counted_twice():
    """The whole point of fusion. Four spots on one cheek seen from two angles
    are four spots, not seven."""
    fused = fuse(
        [localized("front", "left_central_cheek", 4), localized("left_profile", "left_central_cheek", 3)],
        WEIGHTS,
        {"left_central_cheek": {"front", "left_profile"}},
    )
    assert len(fused) == 1
    assert fused[0].count == 4
    assert fused[0].source_views == [ViewId.FRONT, ViewId.LEFT_PROFILE]


def test_views_that_agree_raise_cross_view_confidence():
    close = fuse(
        [localized("front", "left_central_cheek", 4), localized("left_profile", "left_central_cheek", 4)],
        WEIGHTS, {"left_central_cheek": {"front", "left_profile"}},
    )[0]
    apart = fuse(
        [localized("front", "left_central_cheek", 8), localized("left_profile", "left_central_cheek", 2)],
        WEIGHTS, {"left_central_cheek": {"front", "left_profile"}},
    )[0]
    assert close.cross_view > apart.cross_view


def test_a_finding_from_one_view_has_no_cross_view_confidence():
    fused = fuse(
        [localized("front", "central_forehead", 5)],
        WEIGHTS,
        {"central_forehead": {"front"}},
    )[0]
    assert fused.cross_view is None
    assert fused.silent_views == []


def test_a_view_that_looked_and_saw_nothing_lowers_confidence():
    fused = fuse(
        [localized("front", "left_central_cheek", 5)],
        WEIGHTS,
        {"left_central_cheek": {"front", "left_profile"}},
    )[0]
    assert fused.silent_views == [ViewId.LEFT_PROFILE]
    assert fused.cross_view == 0.25


def test_diffuse_areas_are_averaged_by_view_quality():
    fused = fuse(
        [diffuse("front", "left_malar", 0.4), diffuse("right_profile", "left_malar", 0.8)],
        {"front": 1.0, "right_profile": 0.5},
        {"left_malar": {"front", "right_profile"}},
    )[0]
    assert fused.count is None
    # Weighted towards the better view, so below the plain mean of 0.6.
    assert 0.5 < fused.area_fraction < 0.6


def test_different_labels_in_one_subregion_stay_separate():
    fused = fuse(
        [
            localized("front", "left_central_cheek", 3, "papule_like"),
            localized("front", "left_central_cheek", 2, "post_inflammatory_hyperpigmentation"),
        ],
        WEIGHTS,
        {"left_central_cheek": {"front"}},
    )
    assert {f.ontology_id for f in fused} == {"papule_like", "post_inflammatory_hyperpigmentation"}


def test_the_strongest_view_sets_the_confidences():
    weak = localized("right_profile", "right_jawline", 2)
    weak.detection_confidence = 0.3
    strong = localized("front", "right_jawline", 2)
    strong.detection_confidence = 0.8
    fused = fuse([weak, strong], WEIGHTS, {"right_jawline": {"front", "right_profile"}})[0]
    assert fused.detection == pytest.approx(0.8)


def test_notes_from_any_view_survive_fusion():
    observation = localized("front", "left_under_eye", 1)
    observation.notes = ["Strong shadows were flagged in this view."]
    fused = fuse([observation], WEIGHTS, {"left_under_eye": {"front"}})[0]
    assert fused.notes == ["Strong shadows were flagged in this view."]
