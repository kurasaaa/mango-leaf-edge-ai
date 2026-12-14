"""Heuristic image-quality checks (configurable in config.yaml -> quality).

These are simple engineering gates, NOT validated detectors. They warn the user (and, if
quality.block_on_failure is true, refuse the analysis) when a capture is obviously unsuitable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .segmentation import SegmentationResult

MESSAGES = {
    "too_dark": "Image too dark - increase the lighting.",
    "too_bright": "Image too bright / overexposed - reduce the lighting or move the lamp.",
    "glare": "Strong glare detected - use diffuse light and avoid direct reflections.",
    "blurry": "Image appears blurry - keep the camera and leaf still and check focus.",
    "severe_blur": "Image is severely blurred - the result is not reliable. Refocus and recapture.",
    "no_leaf": "No leaf detected - place one leaf inside the guide frame on a plain light background.",
    "multiple_leaves": "More than one leaf/object detected - place a single leaf in the frame.",
}


@dataclass
class QualityReport:
    ok: bool
    warnings: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def codes(self) -> list[str]:
        return [w["code"] for w in self.warnings]

    def to_dict(self) -> dict:
        return {"ok": self.ok, "warnings": self.warnings, "metrics": self.metrics}


def check_quality(bgr: np.ndarray, seg: SegmentationResult | None, qcfg: dict | None = None) -> QualityReport:
    qcfg = qcfg or config.get_config()["quality"]
    small = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    v = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 2]
    m = {
        "mean_brightness": round(float(gray.mean()), 1),
        "saturated_fraction": round(float(np.mean(v >= 250)), 4),
        "blur_variance": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
    }
    warnings = []

    def warn(code, detail=None):
        warnings.append({"code": code, "message": detail or MESSAGES[code]})

    if m["mean_brightness"] < qcfg["min_mean_brightness"]:
        warn("too_dark")
    if m["mean_brightness"] > qcfg["max_mean_brightness"]:
        warn("too_bright")
    if m["saturated_fraction"] > qcfg["max_saturated_fraction"]:
        warn("glare")
    if m["blur_variance"] < qcfg.get("severe_blur_variance", 0):
        warn("severe_blur")
    elif m["blur_variance"] < qcfg["min_blur_variance"]:
        warn("blurry")
    if seg is not None:
        m["leaf_fraction"] = round(seg.leaf_fraction, 4)
        m["significant_components"] = seg.n_significant_components
        if not seg.ok:
            warn("no_leaf", seg.reason)
        elif seg.n_significant_components > qcfg["max_significant_components"]:
            warn("multiple_leaves")
    return QualityReport(ok=not warnings, warnings=warnings, metrics=m)
