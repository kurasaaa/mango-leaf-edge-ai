"""Raspberry Pi deployment check - run ON THE PI after installation (see README).

    python tools/pi_check.py                     # writes reports/pi_check.json/.md

Records only what is actually observed on this device:
  - device model, OS, Python, TFLite runtime
  - power/throttling flags from `vcgencmd get_throttled` (under-voltage affects benchmark numbers)
  - USB webcam: one real frame captured + classified (or, if the dashboard is running and holds the
    camera, a live snapshot through the dashboard instead - the camera cannot be opened twice)
  - dashboard: main pages and API endpoints over HTTP on localhost, if the server is running
A check that could not run is reported as NOT TESTED, never as PASS.
"""
from __future__ import annotations

import json
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from tools.benchmark import device_model  # noqa: E402

THROTTLE_BITS = {0: "under-voltage now", 1: "ARM frequency capped now", 2: "throttled now",
                 3: "soft temperature limit now", 16: "under-voltage has occurred since boot",
                 17: "ARM frequency capping has occurred", 18: "throttling has occurred",
                 19: "soft temperature limit has occurred"}


def run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def power_status() -> dict:
    raw = run(["vcgencmd", "get_throttled"])
    temp = run(["vcgencmd", "measure_temp"])
    if not raw or "=" not in raw:
        return {"available": False}
    value = int(raw.split("=")[1], 16)
    flags = [msg for bit, msg in THROTTLE_BITS.items() if value & (1 << bit)]
    return {"available": True, "throttled_hex": hex(value), "flags": flags, "ok": value == 0,
            "temperature": temp.split("=")[1] if temp and "=" in temp else None}


def http(url: str, method: str = "GET", timeout: float = 10) -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, method=method, data=b"{}" if method == "POST" else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), b""
    except OSError:
        return 0, "", b""


def check_dashboard(base: str) -> dict:
    status, _, body = http(base + "/api/status")
    if status != 200:
        return {"running": False}
    st = json.loads(body)
    checks = []
    for path, want in [("/", "text/html"), ("/history", "text/html"), ("/summary", "text/html"),
                       ("/api/status", "application/json"), ("/api/scans", "application/json"),
                       ("/api/summary", "application/json"), ("/api/snapshot", "image/jpeg")]:
        code, ctype, data = http(base + path)
        checks.append({"route": path, "http": code, "content_type": ctype, "bytes": len(data),
                       "result": "PASS" if code == 200 and ctype.startswith(want) and data else "FAIL"})
    return {"running": True, "camera": st.get("camera"), "model_ok": bool(st.get("model")), "checks": checks,
            "status": "PASS" if all(c["result"] == "PASS" for c in checks) else "FAIL"}


def check_camera_direct() -> dict:
    from src.camera import Camera, CameraUnavailableError
    from src.inference import LeafClassifier
    cam = Camera()
    try:
        t = time.perf_counter()
        cam.start()
        frame = cam.capture()
        open_ms = (time.perf_counter() - t) * 1000
    except CameraUnavailableError as e:
        return {"status": "FAIL", "source": cam.describe(), "error": str(e)}
    finally:
        cam.stop()
    pred = LeafClassifier().predict(frame)
    return {"status": "PASS", "source": cam.describe(), "frame_shape": list(frame.shape),
            "open_and_capture_ms": round(open_ms, 1), "predicted_class": pred.predicted_class,
            "confidence": round(pred.confidence, 4), "inference_ms": round(pred.inference_ms, 2),
            "note": "Frame content was whatever was in front of the camera; this checks capture, not accuracy."}


def main():
    cfg = config.get_config()
    port = int(cfg["server"]["port"])
    model = device_model()
    try:
        from importlib.metadata import version
        litert = version("ai-edge-litert")
    except Exception:
        litert = None
    res = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": socket.gethostname(), "device": model,
           "is_raspberry_pi": "raspberry" in model.lower(), "platform": platform.platform(),
           "python": platform.python_version(), "ai_edge_litert": litert,
           "video_devices": sorted(str(p) for p in Path("/dev").glob("video*")), "power": power_status()}
    dash = check_dashboard(f"http://127.0.0.1:{port}")
    res["dashboard"] = dash
    if dash.get("running"):
        cam = dash.get("camera") or {}
        snap = next(c for c in dash["checks"] if c["route"] == "/api/snapshot")
        res["camera"] = {"status": "PASS" if cam.get("running") and snap["result"] == "PASS" else "FAIL",
                         "source": cam.get("source"), "error": cam.get("error"),
                         "method": "live snapshot through the running dashboard (camera held by the server)"}
    else:
        res["camera"] = {**check_camera_direct(), "method": "direct capture (dashboard not running)"}

    reports = config.path("reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "pi_check.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    p, cam = res["power"], res["camera"]
    L = [f"# Raspberry Pi deployment check - {res['host']}\n",
         f"{res['timestamp']} - **{res['device']}**; {res['platform']}; Python {res['python']}; "
         f"ai-edge-litert {res['ai_edge_litert']}.\n",
         "| check | result | detail |", "|---|---|---|",
         f"| USB webcam | **{cam['status']}** | {cam.get('source')}; {cam['method']}"
         + (f"; error: {cam['error']}" if cam.get("error") else "")
         + (f"; frame {cam['frame_shape']}, inference {cam['inference_ms']} ms" if "frame_shape" in cam else "") + " |"]
    if dash.get("running"):
        n = sum(c["result"] == "PASS" for c in dash["checks"])
        L.append(f"| Dashboard (HTTP on localhost:{port}) | **{dash['status']}** | {n}/{len(dash['checks'])} routes |")
    else:
        L.append(f"| Dashboard | **NOT TESTED** | server not running on port {port} |")
    if p.get("available"):
        L.append(f"| Power / throttling | **{'OK' if p['ok'] else 'WARNING'}** | {p['throttled_hex']} "
                 f"{', '.join(p['flags']) or 'no flags'}; temperature {p['temperature']} |")
    else:
        L.append("| Power / throttling | **NOT TESTED** | vcgencmd unavailable |")
    if p.get("available") and not p["ok"]:
        L.append("\nUnder-voltage/throttling was recorded: use the official 5 V / 3 A (Pi 4) supply; benchmark "
                 "numbers taken while throttled may be slower than the hardware's real capability.")
    (reports / "pi_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
