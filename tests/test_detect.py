"""The detectors, against synthetic faces whose ground truth is known."""

from __future__ import annotations

import numpy as np

from pipeline.detect import build_context, detect_all, detect_localized_lesions, detect_regional_colour
from pipeline.regions import anchor_image_point, face_frame, load_region_map
from pipeline.schemas import Distribution


def context_for(image, landmarks, **kwargs):
    return build_context(image, landmarks, load_region_map(), **kwargs)


def anchor_of(subregion_id: str, landmarks):
    region_map = load_region_map()
    frame = face_frame(landmarks)
    return anchor_image_point(region_map.subregion(subregion_id), landmarks, frame)


def test_plain_skin_produces_no_lesions(synthetic_face, frontal_landmarks):
    """The most important negative: an even face must not invent findings."""
    image = synthetic_face()
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert observations == []


def test_a_dark_spot_is_found_in_the_subregion_it_was_painted_in(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_central_cheek", frontal_landmarks), 0.006, (120, 86, 74))

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert len(observations) == 1
    found = observations[0]
    assert found.subregion_id == "left_central_cheek"
    assert found.distribution is Distribution.LOCALIZED
    assert found.count == 1
    assert 0.0 < found.detection_confidence < 1.0


def test_sides_are_not_mirrored(synthetic_face, frontal_landmarks, paint):
    """A spot painted on the subject's right must not be reported on their left."""
    image = synthetic_face()
    paint(image, anchor_of("right_central_cheek", frontal_landmarks), 0.006, (120, 86, 74))
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    assert [o.subregion_id for o in observations] == ["right_central_cheek"]


def test_several_spots_in_one_subregion_are_counted(synthetic_face, frontal_landmarks, paint):
    image = synthetic_face()
    centre = anchor_of("central_forehead", frontal_landmarks)
    for offset in (-0.025, 0.0, 0.025):
        paint(image, (centre[0] + offset, centre[1]), 0.005, (120, 86, 74))
    observations = [
        o for o in detect_localized_lesions(context_for(image, frontal_landmarks))
        if o.subregion_id == "central_forehead"
    ]
    assert len(observations) == 1
    assert observations[0].count == 3


def test_a_tiny_dark_speck_in_a_sebaceous_site_reads_as_a_comedone(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    # 0.005 of the frame is about 1 mm of face, which is the detector's floor at
    # a capture where the face is ~550 px wide. Smaller than that is unresolvable.
    paint(image, anchor_of("nasal_tip", frontal_landmarks), 0.005, (96, 70, 60))
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    here = [o for o in observations if o.subregion_id == "nasal_tip"]
    assert here
    assert here[0].ontology_id == "open_comedone_like"


def test_a_larger_flat_dark_mark_reads_as_pigmentation_not_a_comedone(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_lower_cheek", frontal_landmarks), 0.012, (150, 110, 95))
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    here = [o for o in observations if o.subregion_id == "left_lower_cheek"]
    assert here
    # Neutral by design: a photograph cannot say why a mark is dark.
    assert "pigmented_macule" in {o.ontology_id for o in here}
    assert "open_comedone_like" not in {o.ontology_id for o in here}


def test_a_red_spot_is_labelled_from_the_red_channel(synthetic_face, frontal_landmarks, paint):
    image = synthetic_face()
    paint(image, anchor_of("left_jawline", frontal_landmarks), 0.007, (214, 108, 96))
    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    here = [o for o in observations if o.subregion_id == "left_jawline"]
    assert here
    assert {"papule_like", "post_inflammatory_erythema"} & {o.ontology_id for o in here}


def test_eyes_and_lips_are_not_reported_as_lesions(synthetic_face, frontal_landmarks):
    """Dark eyes and red lips are in every face. Left in, they are "findings" in
    every single photograph, so the skin mask must cut them out."""
    import cv2

    from pipeline.regions import LEFT_EYE_RING, LIPS_RING, polygon

    image = synthetic_face()
    for ring, colour in ((LEFT_EYE_RING, (30, 26, 24)), (LIPS_RING, (190, 70, 80))):
        points = np.array(
            [image.to_pixels(p) for p in polygon(ring, frontal_landmarks)], dtype=np.int32
        )
        cv2.fillPoly(image.rgb, [points], colour)

    observations = detect_localized_lesions(context_for(image, frontal_landmarks))
    reported = {o.subregion_id for o in observations}
    assert not (reported & {"left_upper_eyelid", "left_lower_eyelid", "upper_lip_area", "lower_lip_area"})


def test_a_red_patch_becomes_diffuse_erythema_not_a_lesion(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_malar", frontal_landmarks), 0.055, (224, 150, 140))

    colour = detect_regional_colour(context_for(image, frontal_landmarks))
    erythema = [o for o in colour if o.ontology_id == "diffuse_erythema"]
    assert erythema
    # Subregions overlap by design, so a patch can register in more than one.
    # What matters is that it is on the correct side and reported as an area.
    hit = {o.subregion_id for o in erythema}
    assert "left_malar" in hit or hit <= {"left_malar", "left_upper_cheek", "left_central_cheek"}
    assert all(not s.startswith("right_") for s in hit)
    assert all(o.distribution is Distribution.DIFFUSE for o in erythema)
    assert max(o.area_fraction for o in erythema) > 0.1


def test_a_poor_view_lowers_confidence_without_hiding_the_finding(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_central_cheek", frontal_landmarks), 0.006, (120, 86, 74))

    pick = lambda obs: next(o for o in obs if o.subregion_id == "left_central_cheek")
    good = pick(detect_localized_lesions(context_for(image, frontal_landmarks, quality_factor=1.0)))
    poor = pick(detect_localized_lesions(context_for(image, frontal_landmarks, quality_factor=0.4)))
    assert poor.count == good.count
    assert poor.detection_confidence < good.detection_confidence


def test_shadow_flag_attaches_a_note_to_under_eye_darkening(
    synthetic_face, frontal_landmarks, paint
):
    image = synthetic_face()
    paint(image, anchor_of("left_under_eye", frontal_landmarks), 0.035, (150, 118, 104))

    flagged = detect_all(context_for(image, frontal_landmarks, shadowed=True))
    periorbital = [o for o in flagged if o.ontology_id == "periorbital_hyperpigmentation"]
    assert periorbital
    assert any("shadow" in note.lower() for note in periorbital[0].notes)


def test_no_confidence_ever_reaches_one(synthetic_face, frontal_landmarks, paint):
    """These are heuristics. Certainty is not available to them."""
    image = synthetic_face()
    paint(image, anchor_of("left_central_cheek", frontal_landmarks), 0.008, (20, 14, 12))
    for observation in detect_all(context_for(image, frontal_landmarks)):
        for value in (
            observation.detection_confidence,
            observation.classification_confidence,
            observation.segmentation_confidence,
        ):
            assert value is None or value < 1.0
