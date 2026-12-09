"""Where the shared data files live.

The ontology and the region map are shared with the dashboard, so they are read
from ``web/data/`` rather than duplicated here. One source of truth: if the two
ever disagree, the report's version fields make the page say so out loud.
"""

from __future__ import annotations

import os
from pathlib import Path

PROTOTYPE_ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = PROTOTYPE_ROOT / "web"
DATA_ROOT = WEB_ROOT / "data"

REGIONS_JSON = DATA_ROOT / "regions.json"
ONTOLOGY_JSON = DATA_ROOT / "ontology.json"

MODELS_ROOT = PROTOTYPE_ROOT / "models"
FACE_LANDMARKER_TASK = MODELS_ROOT / "face_landmarker.task"

#: The Lambda service's gitignored ``.env``, which already holds the hosted
#: model id and key the optional summary can use. Read, never written; the
#: doubled directory name is how the repository was unzipped.
BACKEND_ENV = (
    PROTOTYPE_ROOT.parent
    / "Dermasutra_internal_dashboard_backend-main"
    / "Dermasutra_internal_dashboard_backend-main"
    / ".env"
)

#: Where fetch_model.py gets the landmarker from. The browser side already loads
#: this exact file (see skin-map-demo/web/photo.js).
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def face_landmarker_task() -> Path:
    """The landmarker model file, overridable with DERMASUTRA_FACE_LANDMARKER."""
    override = os.environ.get("DERMASUTRA_FACE_LANDMARKER")
    return Path(override) if override else FACE_LANDMARKER_TASK


def backend_env_file() -> Path:
    """The ``.env`` to read provider settings from, overridable with DERMASUTRA_ENV_FILE."""
    override = os.environ.get("DERMASUTRA_ENV_FILE")
    return Path(override) if override else BACKEND_ENV
