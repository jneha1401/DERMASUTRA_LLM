"""Condition-specific severity, section 9.

There is deliberately **no universal severity scale**. Each scale in the ontology
takes its own inputs and carries its own ``validated: false`` and limitations
string, which the dashboard prints next to every label it shows.

Nothing here produces a clinical grade. These are ordered descriptive labels
over measurements this pipeline actually made, and ``not_assessed`` is a normal
outcome, not a failure.
"""

from __future__ import annotations

from .fusion import FusedFinding
from .ontology import Ontology
from .schemas import SeverityEstimate, SeverityLabel


def _band(value: float, cuts: tuple[float, float, float]) -> SeverityLabel:
    low, mid, high = cuts
    if value >= high:
        return SeverityLabel.MARKED
    if value >= mid:
        return SeverityLabel.MODERATE
    if value >= low:
        return SeverityLabel.MILD
    return SeverityLabel.MINIMAL


def estimate(
    finding: FusedFinding,
    ontology: Ontology,
    *,
    affected_subregions: int,
    total_inflammatory: int,
) -> SeverityEstimate:
    entry = ontology.entry(finding.ontology_id)
    scale_id = entry.severity_scale_id

    if scale_id == "not_applicable":
        return SeverityEstimate(scale_id=scale_id, label=SeverityLabel.NOT_ASSESSED, basis=[])

    if scale_id == "acne_lesion_count_v0":
        return _acne(finding, scale_id, affected_subregions, total_inflammatory)
    if scale_id == "pigment_area_contrast_v0":
        return _pigment(finding, scale_id)
    if scale_id == "erythema_extent_v0":
        return _erythema(finding, scale_id)
    if scale_id == "eczema_extent_v0":
        return _eczema(finding, scale_id, affected_subregions)

    return SeverityEstimate(scale_id=scale_id, label=SeverityLabel.NOT_ASSESSED, basis=[])


def _acne(
    finding: FusedFinding, scale_id: str, affected_subregions: int, total_inflammatory: int
) -> SeverityEstimate:
    """Lesion count in this subregion, nudged by how widely acne is distributed."""
    count = finding.count
    if count is None:
        # A pattern-level finding: judge it on the whole face instead.
        label = _band(float(total_inflammatory), (3.0, 8.0, 20.0))
        return SeverityEstimate(
            scale_id=scale_id,
            label=label,
            basis=[
                f"{total_inflammatory} inflammatory-looking lesions across the face",
                f"{affected_subregions} affected subregions",
                "no nodular or cyst-like lesions were looked for: elevation is not "
                "measurable from these photographs",
            ],
        )

    label = _band(float(count), (3.0, 6.0, 14.0))
    if affected_subregions >= 4 and label is SeverityLabel.MILD:
        label = SeverityLabel.MODERATE          # widely spread, not just one patch
    basis = [f"{count} lesions in this subregion", f"{affected_subregions} affected subregions in total"]
    if finding.cross_view is None:
        basis.append("seen in one view only")
    return SeverityEstimate(scale_id=scale_id, label=label, basis=basis)


def _pigment(finding: FusedFinding, scale_id: str) -> SeverityEstimate:
    area = finding.area_fraction
    contrast = finding.measures.get("mean_contrast") or finding.measures.get("lightness_delta_vs_cheek")

    if area is None and finding.count is not None:
        label = _band(float(finding.count), (3.0, 8.0, 18.0))
        basis = [f"{finding.count} discrete marks in this subregion"]
    elif area is not None:
        label = _band(area, (0.12, 0.3, 0.6))
        basis = [f"about {area * 100:.0f}% of the subregion affected"]
    else:
        return SeverityEstimate(
            scale_id=scale_id,
            label=SeverityLabel.NOT_ASSESSED,
            basis=["neither an area nor a count was measurable"],
        )

    if contrast is not None:
        basis.append(f"lightness contrast against surrounding skin: {contrast:.1f}")
        if contrast < 4.0 and label is not SeverityLabel.MINIMAL:
            label = SeverityLabel(_one_step_down(label))
            basis.append("stepped down: the contrast is low enough to be a lighting effect")
    basis.append("symmetry was not assessed; it needs both sides measured in the same light")
    return SeverityEstimate(scale_id=scale_id, label=label, basis=basis)


def _erythema(finding: FusedFinding, scale_id: str) -> SeverityEstimate:
    area = finding.area_fraction
    delta = finding.measures.get("red_delta")
    if area is None:
        return SeverityEstimate(
            scale_id=scale_id, label=SeverityLabel.NOT_ASSESSED, basis=["no area was measurable"]
        )
    label = _band(area, (0.15, 0.35, 0.65))
    basis = [f"about {area * 100:.0f}% of the subregion affected"]
    if delta is not None:
        basis.append(f"redness {delta:.1f} a* units above the face median")
        if delta < 5.0 and label is not SeverityLabel.MINIMAL:
            label = SeverityLabel(_one_step_down(label))
            basis.append("stepped down: the elevation is small enough to be white balance")
    basis.append("no visible vessels were resolved")
    basis.append("a single photograph cannot separate fixed redness from a transient flush")
    return SeverityEstimate(scale_id=scale_id, label=label, basis=basis)


def _eczema(finding: FusedFinding, scale_id: str, affected_subregions: int) -> SeverityEstimate:
    area = finding.area_fraction
    if area is None:
        return SeverityEstimate(
            scale_id=scale_id, label=SeverityLabel.NOT_ASSESSED, basis=["no extent was measurable"]
        )
    label = _band(area, (0.15, 0.4, 0.7))
    return SeverityEstimate(
        scale_id=scale_id,
        label=label,
        basis=[
            f"about {area * 100:.0f}% of the subregion involved",
            f"{affected_subregions} affected subregions in total",
            "no crusting was looked for: it is not separable from scale at this resolution",
            "itch and discomfort are user-reported, never observed",
        ],
    )


_ORDER = [
    SeverityLabel.MINIMAL, SeverityLabel.MILD, SeverityLabel.MODERATE, SeverityLabel.MARKED,
]


def _one_step_down(label: SeverityLabel) -> SeverityLabel:
    index = _ORDER.index(label)
    return _ORDER[max(0, index - 1)]
