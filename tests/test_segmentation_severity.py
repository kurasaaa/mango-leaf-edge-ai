import numpy as np
import pytest

from src import config
from src.explainability import gradcam_from_features, overlay_heatmap
from src.pipeline import decide
from src.quality import check_quality
from src.segmentation import SegmentationResult, segment_leaf
from src.severity import estimate, grade_for


def test_segmentation_finds_synthetic_leaf(leaf_factory):
    img, leaf, _ = leaf_factory(0.0)
    seg = segment_leaf(img)
    assert seg.ok, seg.reason
    assert seg.mask.dtype == np.uint8 and set(np.unique(seg.mask)) <= {0, 255}
    true_frac = leaf.mean()
    assert abs(seg.leaf_fraction - true_frac) / true_frac < 0.05
    assert seg.n_significant_components == 1


@pytest.mark.parametrize("img", [
    np.full((240, 320, 3), 230, np.uint8),     # blank background
    np.zeros((240, 320, 3), np.uint8),         # black frame
    np.full((20, 20, 3), 128, np.uint8),       # tiny grey image
])
def test_segmentation_explicit_failure_without_crash(img):
    seg = segment_leaf(img)
    assert seg.ok is False
    assert isinstance(seg.reason, str) and seg.reason


def test_zero_affected_area_gives_zero(leaf_factory):
    img, _, _ = leaf_factory(0.0)
    sev = estimate(segment_leaf(img), "Anthracnose", uncertain=False)
    assert sev.available
    assert sev.affected_area_percent < 0.5
    assert sev.grade == grade_for(sev.affected_area_percent, config.get_config()["severity"]["grades"])


@pytest.mark.parametrize("frac", [0.05, 0.2, 0.4])
def test_affected_area_matches_synthetic_ground_truth(leaf_factory, frac):
    img, leaf, lesion = leaf_factory(frac, seed=3)
    sev = estimate(segment_leaf(img), "Anthracnose", uncertain=False)
    truth = 100 * lesion.sum() / leaf.sum()
    assert sev.available
    # rim erosion removes some edge pixels; allow a few percentage points
    assert abs(sev.affected_area_percent - truth) < 4.0, (sev.affected_area_percent, truth)


def test_invalid_mask_does_not_create_fake_value():
    failed = SegmentationResult(ok=False, reason="No leaf detected", mask=None,
                                work_image=np.zeros((10, 10, 3), np.uint8))
    sev = estimate(failed, "Anthracnose", uncertain=False)
    assert sev.available is False and sev.affected_area_percent is None and sev.grade is None


def test_tiny_leaf_no_division_by_zero():
    img = np.zeros((50, 50, 3), np.uint8)
    mask = np.zeros((50, 50), np.uint8)
    seg = SegmentationResult(ok=True, reason=None, mask=mask, work_image=img, leaf_fraction=0.0)
    sev = estimate(seg, "Anthracnose", uncertain=False)
    assert sev.available is False and sev.affected_area_percent is None


def test_not_supported_class_reports_no_number(leaf_factory):
    img, _, _ = leaf_factory(0.2)
    sev = estimate(segment_leaf(img), "Cutting Weevil", uncertain=False)
    assert sev.available is False and sev.affected_area_percent is None
    assert "not supported" in sev.note


def test_uncertain_prediction_is_not_graded(leaf_factory):
    img, _, _ = leaf_factory(0.2)
    sev = estimate(segment_leaf(img), "Anthracnose", uncertain=True)
    assert sev.available and sev.grade is None


def test_healthy_prediction_grade_none(leaf_factory):
    img, _, _ = leaf_factory(0.0)
    assert estimate(segment_leaf(img), "Healthy", uncertain=False).grade == "None"


def test_grades_are_labelled_unvalidated():
    scfg = config.get_config()["severity"]
    assert scfg["validated"] is False
    assert grade_for(0, scfg["grades"]) == scfg["grades"][0]["name"]
    assert grade_for(100, scfg["grades"]) == scfg["grades"][-1]["name"]


def test_high_confidence_produces_diagnosis():
    q = config.get_config()["quality"]
    assert decide(0.99, 0.9, [], q) == (False, None)


def test_low_confidence_produces_uncertain():
    q = config.get_config()["quality"]
    unc, reason = decide(0.40, 0.9, [], q)
    assert unc and "below threshold" in reason


def test_no_leaf_and_severe_blur_force_uncertain_even_if_confident():
    q = config.get_config()["quality"]
    assert decide(0.999, 0.9, ["no_leaf"], q) == (True, "no leaf detected")
    assert decide(0.999, 0.9, ["severe_blur"], q) == (True, "image severely blurred")
    assert decide(0.999, 0.9, ["blurry", "glare"], q) == (False, None)  # mild issues only warn


def test_severe_blur_detected(leaf_factory):
    import cv2
    img, _, _ = leaf_factory(0.1)
    noisy = np.clip(img + np.random.default_rng(0).normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    assert "severe_blur" not in check_quality(noisy, None).codes()
    assert "severe_blur" in check_quality(cv2.GaussianBlur(noisy, (0, 0), 9), None).codes()


def test_quality_warnings(leaf_factory):
    img, _, _ = leaf_factory(0.0)
    dark = (img * 0.1).astype(np.uint8)
    rep = check_quality(dark, segment_leaf(dark))
    assert "too_dark" in rep.codes()
    two = np.concatenate([img, img], axis=1)
    rep2 = check_quality(two, segment_leaf(two))
    assert "multiple_leaves" in rep2.codes() or "no_leaf" in rep2.codes()
    good = check_quality(img, segment_leaf(img))
    assert "no_leaf" not in good.codes() and "multiple_leaves" not in good.codes()


def test_gradcam_math():
    feats = np.zeros((7, 7, 4), np.float32)
    feats[2, 3, 1] = 5.0
    kernel = np.zeros((4, 2), np.float32)
    kernel[1, 0] = 1.0
    cam = gradcam_from_features(feats, kernel, 0)
    assert cam.max() == 1.0 and np.unravel_index(cam.argmax(), cam.shape) == (2, 3)
    assert gradcam_from_features(feats, kernel, 1).max() == 0  # no positive evidence -> zeros, no NaN
    out = overlay_heatmap(np.zeros((50, 60, 3), np.uint8), cam)
    assert out.shape == (50, 60, 3)
    with pytest.raises(ValueError):
        gradcam_from_features(feats, np.zeros((5, 2), np.float32), 0)


def test_tflite_gradcam_equals_keras_gradcam(classifier, sample_image):
    """The on-device CAM (TFLite features x dense weights) must match GradientTape Grad-CAM."""
    keras = pytest.importorskip("keras")
    from src.explainability import CamWeights, keras_gradcam
    from src.imaging import preprocess_for_model, read_image
    kp = config.path("best_keras_model")
    f32 = config.path("tflite_dir") / "mango_leaf_mobilenetv2_float32.tflite"
    if not kp.is_file() or not f32.is_file():
        pytest.skip("Keras or float32 TFLite model missing")
    from src.inference import LeafClassifier
    clf32 = LeafClassifier(f32)
    x = preprocess_for_model(read_image(sample_image), clf32.image_size)
    probs, feats, _ = clf32.run_preprocessed(x)
    k = int(probs.argmax())
    cam_tfl = gradcam_from_features(feats, CamWeights().kernel, k)
    cam_ker = keras_gradcam(keras.models.load_model(kp, compile=False), x, k)
    corr = np.corrcoef(cam_tfl.ravel(), cam_ker.ravel())[0, 1]
    assert corr > 0.999 and np.abs(cam_tfl - cam_ker).max() < 0.01


def test_bluish_clutter_is_not_taken_as_the_leaf():
    """Real webcam failure (2026-10-01): a large dark-blue panel at the frame edge was chosen instead of the leaf."""
    import cv2
    h, w = 480, 640
    img = np.full((h, w, 3), (215, 220, 225), np.uint8)  # light grey background (BGR)
    leaf = np.zeros((h, w), np.uint8)
    cv2.ellipse(leaf, (180, 240), (50, 150), 0, 0, 360, 255, -1)  # smaller than the panel
    img[leaf > 0] = (60, 120, 70)                                  # green leaf
    img[150:, 380:] = (95, 60, 45)                                 # dark bluish panel in the corner
    res = segment_leaf(img)
    assert res.ok
    assert res.clutter_fraction > 0.2
    m = cv2.resize(res.mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    inter = np.count_nonzero(m & (leaf > 0))
    assert inter / np.count_nonzero(m | (leaf > 0)) > 0.85             # the mask IS the leaf
    assert np.count_nonzero(m[160:, 390:]) == 0                      # and nothing of the panel
    # without the rule the panel wins (this is the bug the rule fixes)
    old = segment_leaf(img, {**config.get_config()["segmentation"], "max_blue_shift": -999.0})
    assert np.count_nonzero(cv2.resize(old.mask, (w, h), interpolation=cv2.INTER_NEAREST)[160:, 390:]) > 0


def test_two_leaves_force_uncertain_and_no_affected_area(leaf_factory):
    """Real webcam case (2026-10-01): healthy + sooty-mould leaf in view gave a confident diagnosis and an
    affected area measured on the healthy leaf. Now: UNCERTAIN, and no number."""
    q = config.get_config()["quality"]
    assert decide(0.999, 0.9, ["multiple_leaves"], q) == (True, "more than one leaf/object in the capture area")
    img, _, _ = leaf_factory(0.2)
    two = np.concatenate([img, img], axis=1)
    seg = segment_leaf(two)
    if seg.ok:  # if segmentation succeeds it must have seen two objects - and must not produce a number
        assert seg.n_significant_components >= 2
        sev = estimate(seg, "Anthracnose", uncertain=True)
        assert not sev.available and sev.affected_area_percent is None
    single = estimate(segment_leaf(img), "Anthracnose", uncertain=False)
    assert single.available and single.affected_area_percent is not None


def test_manual_threshold_is_reported_as_not_calibrated(monkeypatch):
    from src.pipeline import Analyzer
    cfg = config.get_config()
    monkeypatch.setitem(cfg["inference"], "confidence_threshold", 0.9)
    monkeypatch.setitem(cfg["inference"], "confidence_threshold_source", "manual")
    a = Analyzer(save_images=False)
    assert a.threshold == 0.9 and a.threshold_source == "manual" and not a.threshold_calibrated
    monkeypatch.setitem(cfg["inference"], "confidence_threshold_source", "validation")
    assert Analyzer(save_images=False).threshold_calibrated


def test_leaf_crop_is_square_around_the_leaf_and_safe(leaf_factory):
    from src.segmentation import leaf_crop
    img, leaf, _ = leaf_factory(0.0)
    seg = segment_leaf(img)
    crop = leaf_crop(img, seg)
    assert crop is not None and crop.shape[0] == crop.shape[1] and crop.shape[2] == 3
    ys, xs = np.nonzero(leaf)
    assert crop.shape[0] >= max(np.ptp(ys), np.ptp(xs))          # the whole leaf fits
    assert crop.shape[0] < max(img.shape[:2]) * 1.5            # but it is a crop, not the frame plus padding
    edge = img.copy(); edge[:, : img.shape[1] // 3] = img[0, 0]  # leaf near the border -> padded, no crash
    assert leaf_crop(edge, segment_leaf(edge)) is not None
    assert leaf_crop(img, SegmentationResult(False, "x")) is None


def test_camera_captures_are_classified_on_the_leaf_crop(tmp_path, leaf_factory):
    from src.pipeline import Analyzer
    img, _, _ = leaf_factory(0.1)
    a = Analyzer(save_images=False)
    cam = a.analyze(img, source="camera", apply_roi=False)
    up = a.analyze(img, source="upload")
    assert cam["classified_region"] == "square crop around the detected leaf"
    assert up["classified_region"] == "whole image"
