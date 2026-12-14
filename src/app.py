"""Local web dashboard (Flask). Runs fully offline on the Raspberry Pi.

    python -m src.app                       # USB webcam (CAMERA_INDEX, default 0)
    CAMERA_SOURCE=sim:data/samples python -m src.app   # simulated camera, no hardware

Open http://<pi-hostname>.local:5000 or http://<PI-IP>:5000 from a device on the same network.
"""
from __future__ import annotations

import logging
import socket
import threading
import time
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request, send_file

from . import config
from .camera import Camera, CameraUnavailableError
from .database import Database, DatabaseError
from .explainability import EXPLANATION_TEXT
from .imaging import ImageReadError, encode_jpeg
from .inference import ModelLoadError
from .notifications import NotificationManager

log = logging.getLogger(__name__)
WEB = config.PROJECT_ROOT / "web"
MAX_UPLOAD_MB = 15


class AppState:
    def __init__(self, analyzer=None, camera: Camera | None = None, db: Database | None = None,
                 start_camera: bool = True):
        self.lock = threading.Lock()
        self.errors: dict[str, str] = {}
        self.db = db
        if self.db is None:
            try:
                self.db = Database()
            except DatabaseError as e:
                self.errors["database"] = str(e)
                log.error("%s", e)
        self.notifications = NotificationManager(self.db) if self.db else None
        self.analyzer = analyzer
        if self.analyzer is None:
            try:
                from .pipeline import Analyzer
                self.analyzer = Analyzer(db=self.db, notifications=self.notifications)
            except ModelLoadError as e:
                self.errors["model"] = str(e)
                log.error("Model not loaded: %s", e)
        self.camera = camera or Camera()
        self.pending = None
        self.pending_time = None
        if start_camera:
            self.start_camera()

    def start_camera(self) -> bool:
        try:
            self.camera.start()
            self.errors.pop("camera", None)
            return True
        except CameraUnavailableError as e:
            self.errors["camera"] = str(e)
            return False


def create_app(state: AppState | None = None, **state_kwargs) -> Flask:
    app = Flask(__name__, template_folder=str(WEB / "templates"), static_folder=str(WEB / "static"))
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    st = state or AppState(**state_kwargs)
    app.config["STATE"] = st

    def err(message, code=400, **extra):
        return jsonify({"ok": False, "error": message, **extra}), code

    # ---------------------------------------------------------------- pages
    @app.get("/")
    def index():
        return render_template("index.html", page="scan", explanation_text=EXPLANATION_TEXT)

    @app.get("/history")
    def history_page():
        return render_template("history.html", page="history")

    @app.get("/scan/<int:scan_id>")
    def scan_page(scan_id):
        if st.db is None or st.db.get_scan(scan_id) is None:
            abort(404)
        return render_template("scan.html", page="history", scan_id=scan_id, explanation_text=EXPLANATION_TEXT)

    @app.get("/summary")
    def summary_page():
        return render_template("summary.html", page="summary")

    # ---------------------------------------------------------------- camera
    @app.get("/video_feed")
    def video_feed():
        if not st.camera.running and not st.start_camera():
            return err(st.errors.get("camera", "Camera unavailable."), 503)

        def gen():
            while True:
                try:
                    jpg = st.camera.jpeg_with_guide()
                except CameraUnavailableError:
                    break
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.1)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/snapshot")
    def snapshot():
        try:
            return Response(st.camera.jpeg_with_guide(), mimetype="image/jpeg")
        except CameraUnavailableError as e:
            return err(str(e), 503)

    @app.post("/api/capture")
    def capture():
        if not st.camera.running and not st.start_camera():
            return err(st.errors.get("camera", "Camera unavailable."), 503)
        try:
            frame = st.camera.capture()
        except CameraUnavailableError as e:
            st.errors["camera"] = str(e)
            return err(str(e), 503)
        with st.lock:
            st.pending, st.pending_time = frame, time.time()
        return jsonify({"ok": True, "message": "Leaf captured. Check the preview, then Analyze or Retake."})

    @app.get("/api/capture/preview")
    def capture_preview():
        with st.lock:
            frame = st.pending
        if frame is None:
            return err("No captured image.", 404)
        from .camera import draw_guide
        return Response(encode_jpeg(draw_guide(frame, st.camera.roi)), mimetype="image/jpeg")

    @app.post("/api/retake")
    def retake():
        with st.lock:
            st.pending = None
        return jsonify({"ok": True, "message": "Capture discarded."})

    @app.post("/api/camera")
    def set_camera():
        data = request.get_json(silent=True) or {}
        try:
            index = int(data.get("index"))
        except (TypeError, ValueError):
            return err("Camera index must be a whole number, e.g. 0.")
        st.camera.stop()
        st.camera = Camera(source=index)
        ok = st.start_camera()
        return jsonify({"ok": ok, "camera": st.camera.describe(), "error": st.errors.get("camera")}), (200 if ok else 503)

    # ---------------------------------------------------------------- analysis
    @app.post("/api/analyze")
    def analyze():
        if st.analyzer is None:
            return err(st.errors.get("model", "Model not loaded."), 503)
        source, image = "camera", None
        if "image" in request.files and request.files["image"].filename:
            image, source = request.files["image"].read(), "upload"
        else:
            with st.lock:
                image = st.pending
            if image is None:
                return err("Nothing to analyze. Capture a leaf first (or upload an image).")
        try:
            result = st.analyzer.analyze(image, source=source)
        except ImageReadError as e:
            return err(str(e))
        except Exception:
            log.exception("Analysis failed")
            return err("Analysis failed because of an internal error. Details were written to logs/app.log.", 500)
        if source == "camera":
            with st.lock:
                st.pending = None
        result["urls"] = {}
        if result.get("id") is not None and st.db is not None:
            row = st.db.get_scan(result["id"])
            if row:
                result["urls"] = _add_urls(row)["urls"]
        return jsonify({"ok": True, "result": result})

    # ---------------------------------------------------------------- data
    @app.get("/api/status")
    def status():
        a = st.analyzer
        return jsonify({
            "ok": not st.errors,
            "errors": st.errors,
            "camera": {"source": st.camera.describe(), "running": st.camera.running, "error": st.camera.error
                       or st.errors.get("camera"), "roi": st.camera.roi},
            "model": None if a is None else {
                "version": a.classifier.model_version, "backend": a.classifier.backend,
                "classes": a.classifier.classes, "load_ms": round(a.classifier.load_ms, 1),
                "confidence_threshold": a.threshold, "threshold_calibrated": a.threshold_calibrated,
                "threshold_source": a.threshold_source,
                "explanation_available": a.cam is not None},
            "database": None if st.db is None else str(st.db.path.name),
            "notifications": st.notifications.status() if st.notifications else {"enabled": False},
            "has_capture": st.pending is not None,
        })

    @app.get("/api/scans")
    def scans():
        if st.db is None:
            return err(st.errors.get("database", "Database unavailable."), 503)
        limit = min(max(request.args.get("limit", 50, type=int), 1), 500)
        offset = max(request.args.get("offset", 0, type=int), 0)
        rows = st.db.list_scans(limit, offset)
        for r in rows:
            _add_urls(r)
        return jsonify({"ok": True, "total": st.db.count_scans(), "scans": rows})

    @app.get("/api/scans/<int:scan_id>")
    def scan_detail(scan_id):
        if st.db is None:
            return err(st.errors.get("database", "Database unavailable."), 503)
        r = st.db.get_scan(scan_id)
        if r is None:
            return err("Scan not found.", 404)
        return jsonify({"ok": True, "scan": _add_urls(r)})

    @app.get("/api/summary")
    def summary():
        if st.db is None:
            return err(st.errors.get("database", "Database unavailable."), 503)
        return jsonify({"ok": True, "summary": st.db.summary()})

    @app.get("/scan_image/<int:scan_id>/<kind>")
    def scan_image(scan_id, kind):
        col = {"original": "image_path", "segmentation": "segmentation_path", "explanation": "explanation_path"}.get(kind)
        if col is None or st.db is None:
            abort(404)
        r = st.db.get_scan(scan_id)
        if not r or not r.get(col):
            abort(404)
        p = config.resolve_path(r[col]).resolve()
        roots = [config.path("scan_images_dir").resolve(), config.PROJECT_ROOT.resolve()]
        if st.analyzer is not None:
            roots.append(Path(st.analyzer.scans_dir).resolve())
        if not p.is_file() or not any(p.is_relative_to(root) for root in roots):
            abort(404)
        return send_file(p, mimetype="image/jpeg")

    @app.errorhandler(413)
    def too_large(_):
        return err(f"Image too large (max {MAX_UPLOAD_MB} MB).", 413)

    @app.errorhandler(404)
    def not_found(e):
        if request.path.startswith("/api/"):
            return err("Not found.", 404)
        return render_template("error.html", message="Page not found."), 404

    return app


def _add_urls(r: dict) -> dict:
    """Add image URLs for a DB scan row (only for images that were actually saved)."""
    sid = r.get("id")
    if sid is not None:
        r["urls"] = {k: f"/scan_image/{sid}/{k}" for k, col in
                     (("original", "image_path"), ("segmentation", "segmentation_path"), ("explanation", "explanation_path"))
                     if r.get(col)}
    return r


def lan_addresses() -> list[str]:
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the LAN interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        ips.update(ip for ip in socket.gethostbyname_ex(socket.gethostname())[2] if not ip.startswith("127."))
    except OSError:
        pass
    try:  # every interface (e.g. both eth0 and wlan0 on the Pi); hostname lookup above often gives only 127.0.1.1
        import psutil
        ips.update(a.address for addrs in psutil.net_if_addrs().values() for a in addrs
                   if a.family == socket.AF_INET and not a.address.startswith(("127.", "169.254.")))
    except Exception:
        pass
    return sorted(ips)


def main():
    from .logging_setup import setup_logging
    setup_logging("app")
    cfg = config.get_config()["server"]
    app = create_app()
    st = app.config["STATE"]
    host, port = cfg["host"], int(cfg["port"])
    lines = ["", "=" * 64, " Mango Leaf Edge-AI Diagnostic Dashboard", "=" * 64]
    lines.append(f" Local:    http://127.0.0.1:{port}")
    lines.append(f" Network:  http://{socket.gethostname()}.local:{port}")
    for ip in lan_addresses():
        lines.append(f"           http://{ip}:{port}")
    lines.append(f" Camera:   {st.camera.describe()} - {'OK' if st.camera.running else st.errors.get('camera')}")
    lines.append(f" Model:    {'OK' if st.analyzer else st.errors.get('model')}")
    lines.append(f" Alerts:   {st.notifications.status()['message'] if st.notifications else 'n/a'}")
    lines.append("=" * 64)
    print("\n".join(lines), flush=True)
    try:
        from waitress import serve
        serve(app, host=host, port=port, threads=8)
    except ImportError:
        app.run(host=host, port=port, threaded=True, use_reloader=False)
    finally:
        st.camera.stop()


if __name__ == "__main__":
    main()
