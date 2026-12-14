"""Image reading and model preprocessing shared by training, evaluation and inference.

Keeping this in one module guarantees that the Raspberry Pi sees exactly the same
preprocessing as the training pipeline:

    BGR (OpenCV) -> RGB -> resize to IMAGE_SIZE x IMAGE_SIZE (INTER_AREA, aspect ratio
    not preserved, as in training) -> float32 in [0, 255]

MobileNetV2's own scaling to [-1, 1] lives *inside* the model graph (a Rescaling layer),
so the TFLite model also takes raw 0-255 RGB input.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ImageReadError(ValueError):
    """Raised when an image cannot be read or decoded."""


def read_image(source: str | Path | bytes | np.ndarray) -> np.ndarray:
    """Return a BGR uint8 image from a path, raw encoded bytes or an array.

    Uses ``np.fromfile`` + ``cv2.imdecode`` so that non-ASCII Windows paths work.
    """
    if isinstance(source, np.ndarray):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        if not source:
            raise ImageReadError("Empty image data.")
        img = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ImageReadError("Uploaded data is not a decodable image (supported: JPG, PNG, BMP, WEBP).")
    else:
        p = Path(source)
        if not p.is_file():
            raise ImageReadError(f"Image file not found: {p}")
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ImageReadError(f"Unsupported image format '{p.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if img is None:
            raise ImageReadError(f"Image could not be decoded (corrupt or unsupported): {p.name}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim != 3 or img.shape[2] != 3 or img.shape[0] < 8 or img.shape[1] < 8:
        raise ImageReadError(f"Image has an invalid shape {img.shape}.")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def preprocess_for_model(bgr: np.ndarray, image_size: int) -> np.ndarray:
    """BGR uint8 -> RGB float32 (image_size, image_size, 3) in [0, 255]."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def encode_jpeg(bgr: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ImageReadError("JPEG encoding failed.")
    return buf.tobytes()


def write_image(path: str | Path, bgr: np.ndarray, quality: int = 90) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise ImageReadError(f"Could not encode image for {p}")
    buf.tofile(str(p))


def crop_roi(bgr: np.ndarray, roi: list[float] | tuple[float, ...] | None) -> np.ndarray:
    """Crop a fractional (x, y, w, h) region of interest."""
    if not roi:
        return bgr
    h, w = bgr.shape[:2]
    x0, y0, rw, rh = roi
    x1, y1 = int(round(x0 * w)), int(round(y0 * h))
    x2, y2 = int(round((x0 + rw) * w)), int(round((y0 + rh) * h))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return bgr
    return bgr[y1:y2, x1:x2].copy()
