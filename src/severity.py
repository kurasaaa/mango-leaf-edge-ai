"""Visible affected-area estimation and prototype severity grading.

    affected_area_percent = affected_pixels / leaf_pixels x 100

* leaf_pixels      - leaf mask from src/segmentation.py (minus a thin rim and specular glare)
* affected_pixels  - leaf pixels that are NOT "healthy green" under the HSV rule in
                     config/severity_thresholds.yaml

This is an image-processing estimate of *visible discolouration*. It is independent of the CNN
and of Grad-CAM (Grad-CAM shows what the CNN used; it is not a lesion segmentation). Grades
are prototype operational bands and are labelled as not validated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from . import config
from .segmentation import SegmentationResult


@dataclass
class SeverityResult:
    available: bool
    affected_area_percent: float | None
    grade: str | None
    grade_validated: bool
    applicability: str
    note: str
    leaf_pixels: int = 0
    affected_pixels: int = 0
    glare_pixels: int = 0
    affected_mask: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("affected_mask")
        return d


def affected_mask(work_bgr: np.ndarray, leaf_mask: np.ndarray, rule: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (usable_leaf_mask, affected_mask, glare_mask) as bool arrays."""
    if leaf_mask is None or leaf_mask.shape[:2] != work_bgr.shape[:2]:
        raise ValueError("leaf mask missing or has a different size than the image")
    leaf = leaf_mask > 0
    e = int(rule.get("edge_erosion_px", 0))
    if e > 0:
        leaf = cv2.erode(leaf.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1))) > 0
    hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    hch, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    glare = leaf & (v >= rule["glare_val_min"]) & (s <= rule["glare_sat_max"])
    healthy = ((hch >= rule["healthy_hue_min"]) & (hch <= rule["healthy_hue_max"])
               & (s >= rule["healthy_sat_min"]) & (v >= rule["healthy_val_min"]))
    usable = leaf & ~glare
    affected = usable & ~healthy
    return usable, affected, glare


def grade_for(percent: float, grades: list[dict]) -> str:
    for g in grades:
        if percent <= g["max_percent"]:
            return g["name"]
    return grades[-1]["name"]


def estimate(seg: SegmentationResult, predicted_class: str | None, uncertain: bool,
             scfg: dict | None = None) -> SeverityResult:
    scfg = scfg or config.get_config()["severity"]
    rule = scfg["affected_area_rule"]
    validated = bool(scfg.get("validated", False))
    appl = scfg.get("class_applicability", {}).get(predicted_class, scfg.get("default_applicability", "experimental"))

    def unavailable(note, appl_=appl):
        return SeverityResult(False, None, None, validated, appl_, note)

    if not seg.ok or seg.mask is None:
        return unavailable(f"Severity unavailable: {seg.reason or 'leaf segmentation failed'}")
    if seg.n_significant_components > config.get_config()["quality"]["max_significant_components"]:
        # the mask covers ONE of several objects, while the CNN saw all of them: a number would describe an
        # arbitrary leaf, possibly not the diseased one (seen with a healthy + a sooty-mould leaf, 2026-10-01)
        return unavailable("Severity unavailable: more than one leaf/object in the capture area, so the affected "
                           "area cannot be attributed to the diagnosed leaf. Capture a single leaf.")
    if appl == "not_supported" and not uncertain:
        return unavailable(f"Affected-area estimation is not supported for '{predicted_class}': the damage is not a "
                           "colour change the image-processing rule can measure.")
    usable, aff, glare = affected_mask(seg.work_image, seg.mask, rule)
    leaf_px, aff_px = int(usable.sum()), int(aff.sum())
    if leaf_px < rule["min_leaf_pixels"]:
        return unavailable(f"Severity unavailable: usable leaf area too small ({leaf_px} px).")
    pct = 100.0 * aff_px / leaf_px  # leaf_px > 0 guaranteed above
    res = SeverityResult(True, round(pct, 2), None, validated, appl, "", leaf_px, aff_px, int(glare.sum()),
                         affected_mask=aff.astype(np.uint8) * 255)
    tag = "" if validated else " (prototype, not validated)"
    if uncertain:
        res.note = "Visible discolouration estimate only; no grade because the diagnosis is uncertain."
    elif appl == "baseline":
        res.grade = "None"
        res.note = ("Leaf classified healthy. The percentage reflects estimator noise (veins, shadows, natural "
                    "colour variation), not disease.")
    elif appl == "experimental":
        res.note = (f"Experimental for '{predicted_class}': this damage type is only partly visible as discolouration; "
                    "not graded.")
    else:
        res.grade = grade_for(pct, scfg["grades"])
        res.note = f"Grade from prototype operational thresholds{tag}."
    return res
