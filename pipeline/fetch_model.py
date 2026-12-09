"""Fetch the MediaPipe face landmarker model, once.

    python -m pipeline.fetch_model

It is the same file the browser side already loads at runtime (see
``skin-map-demo/web/photo.js``). It is not committed: ``models/`` is ignored.
"""

from __future__ import annotations

import sys
import urllib.request

from .paths import FACE_LANDMARKER_TASK, FACE_LANDMARKER_URL, MODELS_ROOT

EXPECTED_MIN_BYTES = 1_000_000


def main() -> int:
    if FACE_LANDMARKER_TASK.is_file():
        print(f"Already present: {FACE_LANDMARKER_TASK} ({FACE_LANDMARKER_TASK.stat().st_size / 1e6:.1f} MB)")
        return 0

    MODELS_ROOT.mkdir(parents=True, exist_ok=True)
    temporary = FACE_LANDMARKER_TASK.with_suffix(".partial")
    print(f"Downloading {FACE_LANDMARKER_URL}")
    try:
        with urllib.request.urlopen(FACE_LANDMARKER_URL, timeout=120) as response:
            temporary.write_bytes(response.read())
    except Exception as error:                       # noqa: BLE001
        print(f"Download failed: {error}", file=sys.stderr)
        temporary.unlink(missing_ok=True)
        return 1

    size = temporary.stat().st_size
    if size < EXPECTED_MIN_BYTES:
        print(f"The downloaded file is only {size} bytes; that is not the model.", file=sys.stderr)
        temporary.unlink(missing_ok=True)
        return 1

    temporary.replace(FACE_LANDMARKER_TASK)
    print(f"Saved {FACE_LANDMARKER_TASK} ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
