"""End-to-end analysis of one leaf image.

    image -> (ROI crop for camera captures) -> segmentation + quality checks -> TFLite CNN
          -> confidence/uncertainty decision -> affected-area estimate + prototype grade
          -> Grad-CAM overlay -> saved images + SQLite record -> optional notification

Used identically by the dashboard (src/app.py), simulation (tools/simulate.py), the smoke
test and the benchmark.
"""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import config
from .database import Database, DatabaseError
from .explainability import EXPLANATION_TEXT, METHOD_NAME, CamWeights, gradcam_from_features, overlay_heatmap
from .imaging import crop_roi, read_image, write_image
from .inference import LeafClassifier
from .notifications import NotificationManager
from .quality import check_quality
from .segmentation import overlay as seg_overlay
from .segmentation import leaf_crop, segment_leaf
from .severity import estimate

log = logging.getLogger(__name__)

UNCERTAIN_MESSAGE = "Diagnosis uncertain. Please recapture the leaf under the imaging guide."


def decide(confidence: float, threshold: float, quality_codes: list[str], qcfg: dict) -> tuple[bool, str | None]:
    """Return (uncertain, reason). Pure function - unit tested."""
    forcing = [c for c in qcfg.get("force_uncertain_codes", ["no_leaf", "severe_blur"]) if c in quality_codes]
    if forcing:
        return True, {"no_leaf": "no leaf detected", "severe_blur": "image severely blurred",
                            "multiple_leaves": "more than one leaf/object in the capture area"}.get(forcing[0], forcing[0])
    if qcfg.get("block_on_failure") and quality_codes:
        return True, "image quality check failed: " + ", ".join(quality_codes)
    if confidence < threshold:
        return True, f"confidence {confidence:.1%} below threshold {threshold:.1%}"
    return False, None


class Analyzer:
    def __init__(self, classifier: LeafClassifier | None = None, db: Database | None = None,
                 notifications: NotificationManager | None = None, scans_dir: str | Path | None = None,
                 save_images: bool = True, cam_weights_path: str | Path | None = None):
        cfg = config.get_config()
        self.cfg = cfg
        self.classifier = classifier or LeafClassifier()
        self.threshold = cfg["inference"].get("confidence_threshold")
        # "manual" = an operating point chosen by the user, not selected on validation data -> shown as not calibrated
        self.threshold_source = cfg["inference"].get("confidence_threshold_source", "validation")
        self.threshold_calibrated = self.threshold is not None and self.threshold_source == "validation"
        if self.threshold is None:
            self.threshold = 0.5
            log.warning("confidence_threshold is not set (not yet selected from validation data); "
                        "falling back to 0.5 - run: python -m src.evaluate --select-threshold")
        try:
            self.cam = CamWeights(cam_weights_path)
            if self.cam.kernel.shape[1] != len(self.classifier.classes):
                raise ValueError("Grad-CAM weights do not match the number of classes")
        except (FileNotFoundError, ValueError, KeyError) as e:
            log.warning("Explanation disabled: %s", e)
            self.cam = None
        self.db = db
        self.notifications = notifications
        self.scans_dir = Path(scans_dir) if scans_dir else config.path("scan_images_dir")
        self.save_images = save_images

    def analyze(self, image, source: str = "upload", apply_roi: bool | None = None,
                true_label: str | None = None) -> dict:
        t_total = time.perf_counter()
        timings = {}
        now = datetime.now()
        bgr = read_image(image)  # raises ImageReadError with a readable message
        if apply_roi if apply_roi is not None else source == "camera":
            bgr = crop_roi(bgr, self.cfg["inference"].get("roi"))

        t = time.perf_counter()
        seg = segment_leaf(bgr)
        timings["segmentation_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        quality = check_quality(bgr, seg)
        timings["quality_ms"] = (time.perf_counter() - t) * 1000

        # What the CNN classifies: by default camera captures use a square crop around the segmented leaf
        # (inference.classify_leaf_crop); uploads/dataset images are classified whole, as in training/evaluation.
        mode = self.cfg["inference"].get("classify_leaf_crop", "camera")
        cls_img, classified_region = bgr, "whole image"
        if mode == "always" or (mode == "camera" and source == "camera"):
            crop = leaf_crop(bgr, seg, self.cfg["inference"].get("leaf_crop_margin", 0.12))
            if crop is not None:
                cls_img, classified_region = crop, "square crop around the detected leaf"
            else:
                classified_region = "whole capture area (no leaf mask for cropping)"
        pred = self.classifier.predict(cls_img)
        timings["preprocess_ms"] = pred.preprocess_ms
        timings["inference_ms"] = pred.inference_ms

        uncertain, reason = decide(pred.confidence, self.threshold, quality.codes(), self.cfg["quality"])
        t = time.perf_counter()
        sev = estimate(seg, pred.predicted_class, uncertain)
        timings["severity_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        cam_img, explanation = None, {"available": False, "method": None, "text": EXPLANATION_TEXT}
        if self.cam is not None and pred.features is not None:
            cam = gradcam_from_features(pred.features, self.cam.kernel, pred.class_index)
            disp = _display_size(cls_img)  # the explanation is drawn on exactly what the CNN saw
            cam_img = overlay_heatmap(disp, cam)
            explanation = {"available": True, "method": METHOD_NAME, "text": EXPLANATION_TEXT,
                           "explained_class": pred.predicted_class, "classified_region": classified_region}
        timings["explanation_ms"] = (time.perf_counter() - t) * 1000

        result = {
            "timestamp": now.isoformat(timespec="seconds"),
            "source": source,
            "status": "uncertain" if uncertain else "diagnosis",
            "uncertain": uncertain,
            "uncertainty_reason": reason,
            "message": UNCERTAIN_MESSAGE if uncertain else f"{pred.predicted_class} detected" if
            pred.predicted_class.lower() != "healthy" else "Leaf appears healthy",
            "predicted_class": pred.predicted_class,
            "confidence": pred.confidence,
            "confidence_threshold": self.threshold,
            "threshold_calibrated": self.threshold_calibrated,
            "threshold_source": self.threshold_source,
            "top_k": [[c, p] for c, p in pred.top_k],
            "probabilities": pred.probabilities,
            "quality": quality.to_dict(),
            "segmentation": seg.summary(),
            "classified_region": classified_region,
            "severity": sev.to_dict(),
            "explanation": explanation,
            "model_version": self.classifier.model_version,
            "inference_backend": self.classifier.backend,
            "true_label": true_label,
        }

        t = time.perf_counter()
        folder = None
        if self.save_images:
            folder = self.scans_dir / f"{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
            try:
                write_image(folder / "original.jpg", bgr)
                write_image(folder / "segmentation.jpg", seg_overlay(seg, sev.affected_mask))
                if cam_img is not None:
                    write_image(folder / "explanation.jpg", cam_img)
            except Exception as e:  # disk full, permissions ...
                log.exception("Could not save scan images")
                result.setdefault("warnings", []).append(f"Scan images not saved: {e}")
                folder = None
        timings["save_ms"] = (time.perf_counter() - t) * 1000
        timings["total_ms"] = (time.perf_counter() - t_total) * 1000
        result["timings"] = {k: round(v, 2) for k, v in timings.items()}

        result["id"] = None
        if self.db is not None:
            rel = lambda name: _rel(folder / name) if folder and (folder / name).exists() else None  # noqa: E731
            try:
                result["id"] = self.db.insert_scan({
                    "timestamp": result["timestamp"], "source": source,
                    "image_path": rel("original.jpg"), "segmentation_path": rel("segmentation.jpg"),
                    "explanation_path": rel("explanation.jpg"),
                    "predicted_class": pred.predicted_class, "confidence": pred.confidence,
                    "uncertainty": uncertain, "status": result["status"], "uncertainty_reason": reason,
                    "affected_area_percent": sev.affected_area_percent, "severity": sev.grade,
                    "severity_available": sev.available, "severity_note": sev.note,
                    "inference_ms": pred.inference_ms, "total_ms": result["timings"]["total_ms"],
                    "model_version": self.classifier.model_version, "probabilities": pred.probabilities,
                    "quality_warnings": quality.warnings,
                    "details": {"timings": result["timings"], "segmentation": result["segmentation"],
                                "severity": result["severity"], "top_k": result["top_k"],
                                "explanation": explanation, "quality_metrics": quality.metrics,
                                "threshold": self.threshold, "true_label": true_label},
                })
            except DatabaseError as e:
                result.setdefault("warnings", []).append(f"Result not saved to history: {e}")
        if self.notifications is not None and result["id"] is not None:
            result["notification"] = self.notifications.handle({**result, "severity": sev.grade,
                                                                "affected_area_percent": sev.affected_area_percent})
        return result


def _display_size(bgr: np.ndarray, width: int = 480) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = width / w
    return cv2.resize(bgr, (width, max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(config.PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)
