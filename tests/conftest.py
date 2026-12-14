import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from src import config  # noqa: E402


def synthetic_leaf(lesion_frac: float = 0.0, size=(480, 640), bg=(225, 228, 232), seed=0):
    """Green elliptical 'leaf' on a light background with brown square lesions.

    Returns (bgr, leaf_mask_bool, lesion_mask_bool) so tests know the ground truth.
    """
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bg
    leaf = np.zeros((h, w), np.uint8)
    cv2.ellipse(leaf, (w // 2, h // 2), (int(w * 0.33), int(h * 0.22)), 20, 0, 360, 255, -1)
    leaf_b = leaf > 0
    img[leaf_b] = (40, 130, 60)  # BGR healthy green
    lesion = np.zeros((h, w), bool)
    if lesion_frac > 0:
        ys, xs = np.nonzero(leaf_b)
        target = int(lesion_frac * leaf_b.sum())
        rng = np.random.default_rng(seed)
        while lesion.sum() < target:
            k = rng.integers(len(ys))
            y, x = ys[k], xs[k]
            blob = np.zeros((h, w), np.uint8)
            cv2.circle(blob, (int(x), int(y)), int(rng.integers(6, 14)), 255, -1)
            lesion |= (blob > 0) & leaf_b
        img[lesion] = (30, 60, 110)  # BGR brown
    return img, leaf_b, lesion


@pytest.fixture
def leaf_factory():
    return synthetic_leaf


@pytest.fixture(scope="session")
def model_files():
    tfl, labels = config.path("tflite_model"), config.path("labels_file")
    if not tfl.is_file() or not labels.is_file():
        pytest.skip("Trained TFLite model not present - run training/conversion first")
    return tfl, labels


@pytest.fixture(scope="session")
def classifier(model_files):
    from src.inference import LeafClassifier
    return LeafClassifier(model_files[0], model_files[1])


@pytest.fixture(scope="session")
def sample_image():
    samples = config.path("samples_dir")
    files = sorted(p for p in samples.rglob("*.jpg")) if samples.exists() else []
    if not files:
        pytest.skip("No sample images - run tools/make_samples.py")
    return files[0]


@pytest.fixture
def db(tmp_path):
    from src.database import Database
    return Database(tmp_path / "test.db")
