"""Multi-view fusion.

Section 6: reconcile what each view saw without counting the same lesion twice.

The rule, stated plainly because it is the whole of the design:

* Observations are merged when they share a **subregion** and an **ontology id**.
  A subregion is the correspondence unit. This prototype does not claim
  lesion-level correspondence between views — nothing here can tell whether the
  third papule in the frontal view is the first one in the profile — so it does
  not pretend to.
* For a **localized** finding the merged count is the **maximum** across views,
  never the sum. Two views of the same cheek see the same spots; adding them
  would double-count, and the most complete view is the best estimate available.
* For a **diffuse** finding the merged area fraction is a **quality-weighted
  mean**, because each view measures the same surface and the better view should
  weigh more.
* ``cross_view`` confidence is how well the views agreed, and is ``None`` when
  only one view covered the subregion. A finding seen once is marked as such and
  the report says it has no cross-view confirmation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .schemas import Confidence, Distribution, Observation, ViewId


@dataclass
class FusedFinding:
    ontology_id: str
    subregion_id: str
    distribution: Distribution
    source_views: list[ViewId]
    count: int | None
    area_fraction: float | None
    boxes: list[tuple[ViewId, tuple[float, float, float, float]]]
    detection: Confidence | None
    segmentation: Confidence | None
    classification: Confidence | None
    localization: Confidence | None
    cross_view: Confidence | None
    measures: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    #: Views that could have shown this subregion but reported nothing.
    silent_views: list[ViewId] = field(default_factory=list)


def fuse(
    observations: list[Observation],
    view_weights: dict[str, float],
    coverage: dict[str, set[str]],
) -> list[FusedFinding]:
    """Merge per-view observations into findings.

    ``view_weights`` is a usable-quality weight per view id, 0..1.
    ``coverage`` maps a subregion id to the set of view ids that assessed it, so
    agreement can be told apart from "the other view never looked".
    """
    grouped: dict[tuple[str, str], list[Observation]] = defaultdict(list)
    for observation in observations:
        grouped[(observation.subregion_id, observation.ontology_id)].append(observation)

    fused: list[FusedFinding] = []
    for (subregion_id, ontology_id), group in grouped.items():
        seen_in = [o.view_id for o in group]
        could_see = coverage.get(subregion_id, set())
        silent = sorted(v for v in could_see if v not in {s.value for s in seen_in})

        distribution = group[0].distribution
        weights = [max(0.05, view_weights.get(o.view_id.value, 0.5)) for o in group]

        if distribution is Distribution.LOCALIZED:
            counts = [o.count or 0 for o in group]
            count = max(counts) if counts else None
            area = None
            agreement = _agreement(counts)
        else:
            count = None
            areas = [o.area_fraction for o in group if o.area_fraction is not None]
            area = _weighted_mean(areas, weights[: len(areas)]) if areas else None
            agreement = _agreement(areas)

        cross_view: Confidence | None = None
        if len(group) > 1:
            cross_view = round(min(0.9, 0.45 + 0.5 * agreement), 3)
        elif silent:
            # One view saw it, another looked at the same subregion and did not.
            cross_view = 0.25

        fused.append(
            FusedFinding(
                ontology_id=ontology_id,
                subregion_id=subregion_id,
                distribution=distribution,
                source_views=sorted({o.view_id for o in group}, key=lambda v: v.value),
                count=count,
                area_fraction=round(area, 3) if area is not None else None,
                boxes=[(o.view_id, box) for o in group for box in o.boxes][:8],
                detection=_weighted_best(o.detection_confidence for o in group),
                segmentation=_weighted_best(o.segmentation_confidence for o in group),
                classification=_weighted_best(o.classification_confidence for o in group),
                localization=_weighted_best(o.localization_confidence for o in group),
                cross_view=cross_view,
                measures=_merge_measures(group),
                notes=sorted({note for o in group for note in o.notes}),
                silent_views=[ViewId(v) for v in silent],
            )
        )
    return fused


def _agreement(values: list) -> float:
    """1.0 when the views measured the same thing, falling to 0 as they diverge."""
    numbers = [float(v) for v in values if v is not None]
    if len(numbers) < 2:
        return 0.0
    low, high = min(numbers), max(numbers)
    if high <= 0:
        return 1.0
    return max(0.0, min(1.0, low / high))


def _weighted_mean(values: list[float], weights: list[float]) -> float:
    total = sum(weights) or 1.0
    return sum(v * w for v, w in zip(values, weights)) / total


def _weighted_best(values) -> Confidence | None:
    """The strongest view's score, which is the evidence actually available.

    Averaging would let a view that barely saw the subregion drag down a clear
    observation from the view that saw it well.
    """
    present = [v for v in values if v is not None]
    return round(max(present), 3) if present else None


def _merge_measures(group: list[Observation]) -> dict[str, float]:
    merged: dict[str, list[float]] = defaultdict(list)
    for observation in group:
        for key, value in observation.measures.items():
            merged[key].append(value)
    return {key: round(sum(values) / len(values), 4) for key, values in merged.items()}
