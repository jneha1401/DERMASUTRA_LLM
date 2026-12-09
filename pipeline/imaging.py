"""Loading and preprocessing photographs.

Privacy by design (section 16): the file is decoded, EXIF is dropped, and only
pixels travel onward. Nothing here writes an image to disk, logs pixel data, or
puts a filesystem path into anything the report carries.

Preprocessing is deliberately conservative. Illumination is *measured*, never
"corrected" away, because the correction would remove the colour evidence the
detectors depend on and would hide a bad capture instead of reporting it. Every
transformation that is applied is recorded on the ``ViewImage``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

#: Anything larger is rejected rather than decoded.
MAX_FILE_BYTES = 25 * 1024 * 1024
#: Decoding is capped so a 48-megapixel phone photo cannot stall the run.
MAX_SIDE = 1600
#: Below this the face is too small for any of the detectors to mean anything.
MIN_SIDE = 320

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageRejected(ValueError):
    """The file cannot be used, with a message meant for the person who sent it."""


@dataclass
class ViewImage:
    """One decoded photograph, plus everything done to it."""

    view_id: str
    rgb: np.ndarray                     # uint8, H x W x 3
    source_format: str
    original_size: tuple[int, int]      # width, height as decoded
    transformations: list[str] = field(default_factory=list)

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def to_pixels(self, point: tuple[float, float]) -> tuple[int, int]:
        """Normalized (0..1) to pixel coordinates, clamped inside the frame."""
        x = int(round(point[0] * (self.width - 1)))
        y = int(round(point[1] * (self.height - 1)))
        return (max(0, min(self.width - 1, x)), max(0, min(self.height - 1, y)))

    def lab(self) -> np.ndarray:
        """CIELAB as float32: L in 0..100, a and b roughly -128..127."""
        lab = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] *= 100.0 / 255.0
        lab[..., 1] -= 128.0
        lab[..., 2] -= 128.0
        return lab

    def gray(self) -> np.ndarray:
        return cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)


def load_view(view_id: str, path: str | Path) -> ViewImage:
    """Decode one photograph for one view, or raise ImageRejected."""
    path = Path(path)
    if not path.is_file():
        raise ImageRejected(f"No file at {path.name}.")
    size_bytes = path.stat().st_size
    if size_bytes > MAX_FILE_BYTES:
        raise ImageRejected(
            f"{path.name} is {size_bytes / 1e6:.1f} MB; the limit is "
            f"{MAX_FILE_BYTES / 1e6:.0f} MB. Send a smaller photograph."
        )
    if size_bytes == 0:
        raise ImageRejected(f"{path.name} is empty.")

    try:
        with Image.open(path) as probe:
            source_format = (probe.format or "").upper()
            probe.verify()                      # catches a truncated or mislabelled file
    except Exception as error:                  # noqa: BLE001 - any decode failure is a rejection
        raise ImageRejected(f"{path.name} could not be read as an image ({error}).") from None

    if source_format not in ALLOWED_FORMATS:
        raise ImageRejected(
            f"{path.name} is {source_format or 'an unknown format'}. "
            f"Send one of: {', '.join(sorted(ALLOWED_FORMATS))}."
        )

    with Image.open(path) as handle:
        # .convert() builds a new image from the pixels alone, so EXIF - including
        # any GPS tag - does not come with it.
        image = handle.convert("RGB")
        original_size = image.size
        rgb = np.asarray(image, dtype=np.uint8)

    transformations = [f"decoded {source_format} at {original_size[0]}x{original_size[1]}", "EXIF dropped"]

    if min(original_size) < MIN_SIDE:
        raise ImageRejected(
            f"{path.name} is {original_size[0]}x{original_size[1]}. The shorter side must be at "
            f"least {MIN_SIDE} pixels for anything to be assessable."
        )

    longest = max(rgb.shape[:2])
    if longest > MAX_SIDE:
        scale = MAX_SIDE / longest
        new_size = (int(round(rgb.shape[1] * scale)), int(round(rgb.shape[0] * scale)))
        # INTER_AREA keeps texture statistics honest when shrinking.
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
        transformations.append(f"resized to {new_size[0]}x{new_size[1]} (aspect preserved)")

    return ViewImage(
        view_id=view_id,
        rgb=rgb,
        source_format=source_format,
        original_size=original_size,
        transformations=transformations,
    )


# -------------------------------------------------------------------- masks


def polygon_mask(
    shape: tuple[int, int],
    polygon_points: list[tuple[float, float]],
    image: ViewImage,
) -> np.ndarray:
    """A filled uint8 mask for a polygon given in normalized coordinates."""
    mask = np.zeros(shape, dtype=np.uint8)
    pixels = np.array([image.to_pixels(p) for p in polygon_points], dtype=np.int32)
    cv2.fillPoly(mask, [pixels], 255)
    return mask


def disc_mask(shape: tuple[int, int], centre_px: tuple[int, int], radius_px: float) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.circle(mask, centre_px, max(1, int(round(radius_px))), 255, -1)
    return mask


def skin_mask(image: ViewImage, landmarks: list[tuple[float, float]]) -> np.ndarray:
    """The face oval with eyes, brows and lips cut out.

    Everything downstream runs inside this mask. Eyes, brows and lips are not
    skin: left in, they produce dark "lesions" and red "erythema" in every single
    photograph.
    """
    from .regions import EXCLUDED_RINGS, FACE_OVAL, polygon

    shape = image.rgb.shape[:2]
    mask = polygon_mask(shape, polygon(FACE_OVAL, landmarks), image)

    # Pull the outline inwards. The oval boundary is where skin meets hair, ear,
    # neck or background, and a difference-of-Gaussians sees that step as a long
    # line of dark "lesions" in every photograph. The cost is a thin rim of real
    # skin at the hairline and jaw edge, which is the right trade: a rim that is
    # not assessed beats a rim of invented findings.
    face_px = abs(landmarks[454][0] - landmarks[234][0]) * image.width
    inset = max(3, min(12, int(round(face_px * 0.015))))
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inset * 2 + 1,) * 2))

    for ring in EXCLUDED_RINGS:
        hole = polygon_mask(shape, polygon(ring, landmarks), image)
        # Grow the hole a little: the rings sit on the boundary, and eyelashes and
        # lip edges bleed outwards.
        hole = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(9, inset),) * 2))
        mask[hole > 0] = 0
    return mask
