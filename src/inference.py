"""TFLite inference for the Raspberry Pi (and any laptop).

The interpreter is taken from, in order of preference:
  1. ai_edge_litert  (pip install ai-edge-litert)   - recommended on Raspberry Pi OS 64-bit
  2. tflite_runtime  (legacy package)
  3. tensorflow      (full TF, laptop/dev)

The deployed model has two outputs:
  * probabilities  (1, n_classes)
  * features       (1, 7, 7, 1280) - last conv feature maps, used for on-device Grad-CAM

Usage (single image or webcam frame)::

    python -m src.inference --image path/to/leaf.jpg
    python -m src.inference --camera            # grabs one frame from CAMERA_INDEX
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .dataset import DatasetError, load_labels
from .imaging import preprocess_for_model, read_image

log = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """The TFLite model or its label file could not be loaded."""


def _interpreter_class():
    errors = []
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter, "ai_edge_litert"
    except Exception as e:  # ImportError or broken native lib
        errors.append(f"ai_edge_litert: {e}")
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter, "tflite_runtime"
    except Exception as e:
        errors.append(f"tflite_runtime: {e}")
    try:
        import tensorflow as tf
        return tf.lite.Interpreter, "tensorflow"
    except Exception as e:
        errors.append(f"tensorflow: {e}")
    raise ModelLoadError("No TFLite interpreter available. Install 'ai-edge-litert'. Details: " + "; ".join(errors))


def make_interpreter(model_path: str | Path, num_threads: int | None = None):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise ModelLoadError(f"Model file not found: {model_path}. Train/convert the model or copy it to this path.")
    cls, backend = _interpreter_class()
    try:
        interp = cls(model_path=str(model_path), num_threads=num_threads)
        interp.allocate_tensors()
    except Exception as e:
        raise ModelLoadError(f"Model file {model_path.name} could not be loaded ({backend}): {e}") from e
    return interp, backend


@dataclass
class Prediction:
    predicted_class: str
    class_index: int
    confidence: float
    probabilities: dict[str, float]
    top_k: list[tuple[str, float]]
    preprocess_ms: float
    inference_ms: float
    features: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "predicted_class": self.predicted_class,
            "class_index": self.class_index,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "top_k": [[c, p] for c, p in self.top_k],
            "preprocess_ms": self.preprocess_ms,
            "inference_ms": self.inference_ms,
        }


class LeafClassifier:
    def __init__(self, model_path: str | Path | None = None, labels_path: str | Path | None = None,
                 num_threads: int | None = None):
        cfg = config.get_config()
        self.model_path = Path(model_path) if model_path else config.path("tflite_model")
        t0 = time.perf_counter()
        try:
            self.classes = load_labels(labels_path)
        except DatasetError as e:
            raise ModelLoadError(str(e)) from e
        self.interpreter, self.backend = make_interpreter(self.model_path, num_threads or cfg["inference"]["num_threads"])
        inp = self.interpreter.get_input_details()
        if len(inp) != 1:
            raise ModelLoadError(f"Expected one model input, found {len(inp)}")
        self._in = inp[0]
        shape = self._in["shape"]
        if len(shape) != 4 or shape[1] != shape[2] or shape[3] != 3:
            raise ModelLoadError(f"Unexpected model input shape {shape.tolist()}")
        self.image_size = int(shape[1])
        self._probs_idx = self._feat_idx = None
        for d in self.interpreter.get_output_details():
            if len(d["shape"]) == 2:
                self._probs_idx = d["index"]
                n_out = int(d["shape"][1])
            elif len(d["shape"]) == 4:
                self._feat_idx = d["index"]
        if self._probs_idx is None:
            raise ModelLoadError("Model has no (1, n_classes) probability output.")
        if n_out != len(self.classes):
            raise ModelLoadError(f"Model outputs {n_out} classes but the label file lists {len(self.classes)}.")
        self.load_ms = (time.perf_counter() - t0) * 1000
        info_path = config.path("model_info")
        self.model_version = "unknown"
        if info_path.is_file():
            try:
                self.model_version = json.loads(info_path.read_text(encoding="utf-8")).get("model_version", "unknown")
            except json.JSONDecodeError:
                log.warning("model_info.json is malformed")
        log.info("Loaded %s via %s in %.0f ms (%d classes, input %d px)", self.model_path.name, self.backend,
                 self.load_ms, len(self.classes), self.image_size)

    @property
    def has_features(self) -> bool:
        return self._feat_idx is not None

    def _quantize_input(self, x: np.ndarray) -> np.ndarray:
        dtype = self._in["dtype"]
        if dtype == np.float32:
            return x
        scale, zero = self._in["quantization"]
        return np.clip(np.round(x / scale + zero), np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)

    def _output(self, idx: int) -> np.ndarray:
        for d in self.interpreter.get_output_details():
            if d["index"] == idx:
                y = self.interpreter.get_tensor(idx)
                if d["dtype"] != np.float32:
                    scale, zero = d["quantization"]
                    y = (y.astype(np.float32) - zero) * scale
                return y
        raise RuntimeError("output tensor not found")

    def run_preprocessed(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, float]:
        """x: (H, W, 3) float32 RGB 0..255 at model size. Returns probs, features, ms."""
        t = time.perf_counter()
        self.interpreter.set_tensor(self._in["index"], self._quantize_input(x[None].astype(np.float32)))
        self.interpreter.invoke()
        probs = self._output(self._probs_idx)[0].astype(np.float64)
        feats = self._output(self._feat_idx)[0] if self._feat_idx is not None else None
        ms = (time.perf_counter() - t) * 1000
        probs = np.clip(probs, 0, None)
        s = probs.sum()
        if not np.isfinite(s) or s <= 0:
            raise RuntimeError("Model produced invalid probabilities (NaN or all zero).")
        return probs / s, feats, ms

    def predict(self, image, top_k: int = 3) -> Prediction:
        """image: BGR array, path or encoded bytes. Raises ImageReadError for bad input."""
        t = time.perf_counter()
        bgr = read_image(image)
        x = preprocess_for_model(bgr, self.image_size)
        pre_ms = (time.perf_counter() - t) * 1000
        probs, feats, inf_ms = self.run_preprocessed(x)
        order = np.argsort(-probs)
        i = int(order[0])
        return Prediction(
            predicted_class=self.classes[i], class_index=i, confidence=float(probs[i]),
            probabilities={c: float(p) for c, p in zip(self.classes, probs)},
            top_k=[(self.classes[j], float(probs[j])) for j in order[:top_k]],
            preprocess_ms=round(pre_ms, 2), inference_ms=round(inf_ms, 2), features=feats)


def main():
    from .logging_setup import setup_logging
    setup_logging("inference")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--camera", action="store_true")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    clf = LeafClassifier(args.model)
    if args.camera:
        from .camera import Camera
        cam = Camera()
        try:
            cam.start()
            frame = cam.capture()
        finally:
            cam.stop()
        pred = clf.predict(frame)
    else:
        pred = clf.predict(args.image)
    print(json.dumps(pred.to_dict(), indent=2))


if __name__ == "__main__":
    main()
