import io
import time

import pytest

from src.camera import Camera
from src.database import Database


@pytest.fixture
def app_client(tmp_path, classifier, sample_image):
    from src.app import AppState, create_app
    from src.pipeline import Analyzer
    db = Database(tmp_path / "app.db")
    analyzer = Analyzer(classifier=classifier, db=db, scans_dir=tmp_path / "scans")
    cam = Camera(source=f"sim:{sample_image.parent.parent}")
    state = AppState(analyzer=analyzer, camera=cam, db=db)
    app = create_app(state)
    app.config["TESTING"] = True
    yield app.test_client(), state
    cam.stop()


def test_pages_load(app_client):
    c, _ = app_client
    for url in ("/", "/history", "/summary"):
        r = c.get(url)
        assert r.status_code == 200 and b"Mango Leaf Diagnostics" in r.data
    assert c.get("/static/app.js").status_code == 200
    assert c.get("/scan/12345").status_code == 404


def test_status_structure(app_client):
    c, _ = app_client
    s = c.get("/api/status").get_json()
    assert set(s) >= {"ok", "errors", "camera", "model", "database", "notifications"}
    assert s["camera"]["running"] is True
    assert s["model"]["classes"] and 0 < s["model"]["confidence_threshold"] < 1


def test_capture_retake_analyze_flow(app_client):
    c, _ = app_client
    assert c.post("/api/analyze").status_code == 400  # nothing captured yet
    r = c.post("/api/capture").get_json()
    assert r["ok"]
    assert c.get("/api/capture/preview").data[:2] == b"\xff\xd8"
    assert c.post("/api/retake").get_json()["ok"]
    assert c.get("/api/capture/preview").status_code == 404
    c.post("/api/capture")
    res = c.post("/api/analyze").get_json()
    assert res["ok"], res
    r = res["result"]
    for key in ("predicted_class", "confidence", "status", "severity", "explanation", "timings", "id", "urls", "quality"):
        assert key in r
    assert r["source"] == "camera" and r["id"] == 1
    assert c.get(r["urls"]["original"]).status_code == 200
    assert c.get(r["urls"]["explanation"]).status_code == 200


def test_upload_and_history(app_client, sample_image):
    c, _ = app_client
    data = {"image": (io.BytesIO(sample_image.read_bytes()), "leaf.jpg")}
    res = c.post("/api/analyze", data=data, content_type="multipart/form-data").get_json()
    assert res["ok"] and res["result"]["source"] == "upload"
    sid = res["result"]["id"]
    h = c.get("/api/scans").get_json()
    assert h["ok"] and h["total"] == 1 and h["scans"][0]["id"] == sid
    d = c.get(f"/api/scans/{sid}").get_json()
    assert d["scan"]["predicted_class"] == res["result"]["predicted_class"]
    assert c.get(f"/scan/{sid}").status_code == 200
    s = c.get("/api/summary").get_json()["summary"]
    assert s["total_scans"] == 1
    assert c.get("/api/scans/999").status_code == 404


def test_invalid_upload_is_rejected_cleanly(app_client):
    c, _ = app_client
    data = {"image": (io.BytesIO(b"definitely not an image"), "x.jpg")}
    r = c.post("/api/analyze", data=data, content_type="multipart/form-data")
    assert r.status_code == 400
    assert "decod" in r.get_json()["error"].lower()


def test_camera_unavailable_state(tmp_path, classifier):
    from src.app import AppState, create_app
    from src.pipeline import Analyzer
    db = Database(tmp_path / "x.db")
    state = AppState(analyzer=Analyzer(classifier=classifier, db=db, scans_dir=tmp_path), camera=Camera(source=96), db=db)
    c = create_app(state).test_client()
    s = c.get("/api/status").get_json()
    assert s["ok"] is False and "camera" in s["errors"]
    r = c.post("/api/capture")
    assert r.status_code == 503 and "Camera unavailable" in r.get_json()["error"]
    assert c.get("/video_feed").status_code == 503
    bad = c.post("/api/camera", json={"index": "abc"})
    assert bad.status_code == 400


def test_model_missing_state(tmp_path, monkeypatch):
    from src import app as app_mod
    from src.inference import ModelLoadError

    def boom(*a, **k):
        raise ModelLoadError("Model file not found: x.tflite")
    monkeypatch.setattr("src.pipeline.Analyzer.__init__", boom)
    state = app_mod.AppState(camera=Camera(source=95), db=Database(tmp_path / "m.db"), start_camera=False)
    c = app_mod.create_app(state).test_client()
    assert "model" in c.get("/api/status").get_json()["errors"]
    r = c.post("/api/analyze")
    assert r.status_code == 503 and "not found" in r.get_json()["error"]
    assert c.get("/").status_code == 200  # dashboard still usable
