"""Grad-CAM visual explanation.

Two paths, which give the same map for this architecture:

1. On-device (Raspberry Pi, no TensorFlow needed) - `gradcam_from_features`:
   The deployed TFLite model returns the last conv feature maps A (7x7x1280) alongside the
   probabilities. For a GAP -> Dense head the gradient of the class score y_c w.r.t. A_k is
   the constant w[k,c]/Z, so Grad-CAM = ReLU(sum_k w[k,c] * A_k) (Selvaraju et al. 2017, Sec. 3.1:
   Grad-CAM generalises CAM). The dense weights w come from models/tflite/cam_weights.npz,
   extracted from the same trained Keras model.
   We use the *pre-softmax* score, as in the original paper.

2. Research/verification (Keras + GradientTape) - `keras_gradcam`. Used in the tests to
   confirm that path 1 matches true Grad-CAM.

Highlighted regions indicate image regions that contributed strongly to the CNN's prediction.
They are not proof of biological lesions and are not a lesion segmentation.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import config

EXPLANATION_TEXT = ("Highlighted regions indicate image regions that contributed strongly to the CNN's "
                    "prediction. They are not proof of biological lesions.")
METHOD_NAME = ("Grad-CAM computed on-device from the TFLite model's final convolutional feature maps and "
               "the classifier weights (exactly equivalent to Grad-CAM for this GAP->Dense head)")


class CamWeights:
    def __init__(self, path: str | Path | None = None):
        p = Path(path) if path else config.path("cam_weights")
        if not p.is_file():
            raise FileNotFoundError(f"Grad-CAM weights not found: {p}")
        d = np.load(p)
        self.kernel = d["kernel"].astype(np.float32)  # (channels, n_classes)
        self.bias = d["bias"].astype(np.float32)


def gradcam_from_features(features: np.ndarray, kernel: np.ndarray, class_index: int) -> np.ndarray:
    """features (h, w, k) -> normalised heatmap (h, w) in [0,1]."""
    if features.ndim != 3 or features.shape[-1] != kernel.shape[0]:
        raise ValueError(f"feature shape {features.shape} does not match kernel {kernel.shape}")
    cam = np.tensordot(features.astype(np.float32), kernel[:, class_index], axes=([2], [0]))
    cam = np.maximum(cam, 0)
    mx = cam.max()
    return cam / mx if mx > 1e-8 else np.zeros_like(cam)


def keras_gradcam(model, image_rgb_0_255: np.ndarray, class_index: int) -> np.ndarray:
    """Standard Grad-CAM with GradientTape on the Keras model (pre-softmax score)."""
    import tensorflow as tf
    from .model import CLASSIFIER_LAYER, GAP_LAYER, PREPROCESS_LAYER, get_base
    x = tf.convert_to_tensor(image_rgb_0_255[None].astype(np.float32))
    dense = model.get_layer(CLASSIFIER_LAYER)
    with tf.GradientTape() as tape:
        feats = get_base(model)(model.get_layer(PREPROCESS_LAYER)(x), training=False)
        tape.watch(feats)
        pooled = model.get_layer(GAP_LAYER)(feats)
        logits = tf.matmul(pooled, dense.kernel) + dense.bias
        score = logits[:, class_index]
    grads = tape.gradient(score, feats)[0].numpy()
    alphas = grads.mean(axis=(0, 1))
    cam = np.maximum((feats[0].numpy() * alphas).sum(-1), 0)
    mx = cam.max()
    return cam / mx if mx > 1e-8 else np.zeros_like(cam)


def overlay_heatmap(bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h, w = bgr.shape[:2]
    heat = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0, 1)
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(colored, alpha, bgr, 1 - alpha, 0)
