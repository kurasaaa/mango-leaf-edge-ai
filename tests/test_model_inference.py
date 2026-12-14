import json

import numpy as np
import pytest

from src.camera import Camera, CameraUnavailableError
from src.imaging import ImageReadError
from src.inference import LeafClassifier, ModelLoadError


def test_tflite_loads_and_output_shape(classifier):
    x = np.random.default_rng(0).uniform(0, 255, (classifier.image_size, classifier.image_size, 3)).astype(np.float32)
    probs, feats, ms = classifier.run_preprocessed(x)
    assert probs.shape == (len(classifier.classes),)
    assert abs(probs.sum() - 1) < 1e-4 and (probs >= 0).all()
    assert feats is not None and feats.ndim == 3
    assert ms > 0


def test_known_sample_image_is_processed(classifier, sample_image):
    pred = classifier.predict(sample_image)
    assert pred.predicted_class in classifier.classes
    assert 0 <= pred.confidence <= 1
    assert abs(sum(pred.probabilities.values()) - 1) < 1e-4
    assert pred.inference_ms > 0
    assert pred.top_k[0][0] == pred.predicted_class


def test_sample_predictions_are_mostly_correct(classifier, sample_image):
    """Sanity check on the held-out samples (test split) - not a performance claim."""
    root = sample_image.parent.parent
    files = [p for p in root.rglob("*.jpg")]
    correct = sum(classifier.predict(p).predicted_class == p.parent.name for p in files)
    assert correct / len(files) >= 0.75


def test_invalid_image_fails_gracefully(classifier, tmp_path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"\xff\xd8\xff not an image")
    with pytest.raises(ImageReadError):
        classifier.predict(bad)
    with pytest.raises(ImageReadError):
        classifier.predict(b"")


def test_missing_model_gives_readable_error(tmp_path, model_files):
    with pytest.raises(ModelLoadError, match="not found"):
        LeafClassifier(tmp_path / "nope.tflite", model_files[1])


def test_missing_label_file(tmp_path, model_files):
    with pytest.raises(ModelLoadError, match="Label file missing"):
        LeafClassifier(model_files[0], tmp_path / "labels.json")


def test_label_count_mismatch(tmp_path, model_files):
    p = tmp_path / "labels.json"
    p.write_text(json.dumps({"classes": ["a", "b"]}))
    with pytest.raises(ModelLoadError, match="classes"):
        LeafClassifier(model_files[0], p)


def test_corrupt_model_file(tmp_path, model_files):
    p = tmp_path / "corrupt.tflite"
    p.write_bytes(b"not a flatbuffer" * 10)
    with pytest.raises(ModelLoadError):
        LeafClassifier(p, model_files[1])


def test_keras_model_loads_and_matches_tflite(classifier, sample_image):
    keras = pytest.importorskip("keras")
    from src import config
    from src.imaging import preprocess_for_model, read_image
    path = config.path("best_keras_model")
    if not path.is_file():
        pytest.skip("Keras model not present")
    model = keras.models.load_model(path, compile=False)
    x = preprocess_for_model(read_image(sample_image), classifier.image_size)
    pk = model.predict(x[None], verbose=0)[0]
    pt, _, _ = classifier.run_preprocessed(x)
    assert pk.argmax() == pt.argmax()
    assert np.abs(pk - pt).max() < 0.05


def test_camera_unavailable_is_handled():
    cam = Camera(source=97)  # no such device
    with pytest.raises(CameraUnavailableError, match="Camera unavailable"):
        cam.start()
    assert cam.error
    with pytest.raises(CameraUnavailableError):
        cam.latest()
    cam.stop()


def test_invalid_camera_source():
    with pytest.raises(CameraUnavailableError):
        Camera(source="not-a-camera").start()


def test_simulated_camera(sample_image):
    cam = Camera(source=f"sim:{sample_image.parent.parent}")
    cam.start()
    try:
        frame = cam.capture()
        assert frame.ndim == 3 and frame.shape[2] == 3
        assert cam.jpeg_with_guide()[:2] == b"\xff\xd8"
    finally:
        cam.stop()


def test_guide_and_preview_scale_with_frame(sample_image):
    import cv2
    import numpy as np
    from src.camera import draw_guide
    for w, h in ((320, 240), (1280, 720), (1920, 1080)):
        out = draw_guide(np.full((h, w, 3), 255, np.uint8), [0.15, 0.05, 0.70, 0.90])
        assert out.shape == (h, w, 3)
    cam = Camera(source=f"sim:{sample_image.parent.parent}", width=1280, height=720)
    cam.preview_width = 640
    cam.start()
    try:
        assert cam.capture().shape[:2] == (720, 1280)  # analysis keeps full resolution
        preview = cv2.imdecode(np.frombuffer(cam.jpeg_with_guide(), np.uint8), cv2.IMREAD_COLOR)
        assert preview.shape[1] == 640                 # live view is downscaled
    finally:
        cam.stop()


def test_camera_controls_are_ordered_and_never_fatal(monkeypatch):
    import subprocess
    from src import camera as camera_mod
    cam = Camera(source=0)
    cam.controls = {"exposure_time_absolute": 150, "auto_exposure": 1, "bogus_control": 3}
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 1 if "bogus" in cmd[-1] else 0, "", "unknown control")
    monkeypatch.setattr(camera_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(camera_mod.shutil, "which", lambda name: "/usr/bin/v4l2-ctl")
    monkeypatch.setattr(camera_mod.subprocess, "run", fake_run)
    cam._apply_controls()  # a rejected control is logged, not raised
    assert calls[0] == "auto_exposure=1"  # manual mode first, or the exposure value is refused
    assert set(calls) == {"auto_exposure=1", "exposure_time_absolute=150", "bogus_control=3"}
    monkeypatch.setattr(camera_mod.platform, "system", lambda: "Windows")
    calls.clear()
    cam._apply_controls()
    assert calls == []
