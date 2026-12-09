"""The skin-finding ontology, read from the same file the dashboard reads.

The pipeline never invents a label. A detector emits an ontology id; if that id
is not in ``web/data/ontology.json`` the run fails loudly, because a report with
a label the dashboard cannot explain is worse than no report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .paths import ONTOLOGY_JSON


@dataclass(frozen=True)
class SeverityScale:
    id: str
    display_name: str
    factors: tuple[str, ...]
    labels: tuple[str, ...]
    validated: bool
    limitations: str


@dataclass(frozen=True)
class Entry:
    id: str
    display_name: str
    category_id: str
    entry_type: str
    morphology_type: str
    expected_visual_cues: tuple[str, ...]
    common_confounders: tuple[str, ...]
    required_evidence: tuple[str, ...]
    questionnaire_context_helps: bool
    requires_specialist_confirmation: bool
    photographs_sufficient: bool | str
    severity_scale_id: str
    limitations: str
    safety_notes: str | None


@dataclass(frozen=True)
class Ontology:
    version: str
    entries: dict[str, Entry]
    severity_scales: dict[str, SeverityScale]
    categories: dict[str, str]          # id -> display name

    def entry(self, ontology_id: str) -> Entry:
        try:
            return self.entries[ontology_id]
        except KeyError:
            raise KeyError(
                f"{ontology_id!r} is not in ontology {self.version}. "
                "Add it to web/data/ontology.json before a detector emits it."
            ) from None

    def scale(self, scale_id: str) -> SeverityScale:
        return self.severity_scales[scale_id]


@lru_cache(maxsize=4)
def load_ontology(path: Path | str = ONTOLOGY_JSON) -> Ontology:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = {
        e["id"]: Entry(
            id=e["id"],
            display_name=e["display_name"],
            category_id=e["category_id"],
            entry_type=e["entry_type"],
            morphology_type=e["morphology_type"],
            expected_visual_cues=tuple(e.get("expected_visual_cues", ())),
            common_confounders=tuple(e.get("common_confounders", ())),
            required_evidence=tuple(e.get("required_evidence", ())),
            questionnaire_context_helps=bool(e.get("questionnaire_context_helps", False)),
            requires_specialist_confirmation=bool(e.get("requires_specialist_confirmation", False)),
            photographs_sufficient=e.get("photographs_sufficient", False),
            severity_scale_id=e.get("severity_scale_id", "not_applicable"),
            limitations=e.get("limitations", ""),
            safety_notes=e.get("safety_notes"),
        )
        for e in raw["entries"]
    }
    scales = {
        sid: SeverityScale(
            id=sid,
            display_name=s["display_name"],
            factors=tuple(s.get("factors", ())),
            labels=tuple(s.get("labels", ())),
            validated=bool(s.get("validated", False)),
            limitations=s.get("limitations", ""),
        )
        for sid, s in raw.get("severity_scales", {}).items()
    }
    categories = {c["id"]: c["display_name"] for c in raw.get("categories", [])}
    return Ontology(
        version=raw["ontology_version"],
        entries=entries,
        severity_scales=scales,
        categories=categories,
    )
