"""Start the real dashboard server in a subprocess and exercise it over HTTP.

    python tools/dashboard_check.py

Run 1: simulated camera (CAMERA_SOURCE=sim:data/samples) - pages, live feed, capture, retake,
       analyze, upload, history, scan detail, images, summary, error states.
Run 2: a non-existent camera index - the server must start and report the camera error cleanly.
Uses a temporary database/scan folder. Writes reports/dashboard_check.json/.md.
The physical USB webcam is NOT exercised here (see README for the on-Pi check).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = []
sys.path.insert(0, str(ROOT))


def http(method, url, data=None, headers=None, timeout=60):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def start(env_extra, port):
    env = {**os.environ, **env_extra, "PORT": str(port), "HOST": "127.0.0.1", "TF_CPP_MIN_LOG_LEVEL": "3"}
    log = open(Path(env_extra["SCAN_IMAGES_DIR"]).parent / f"server_{port}.log", "w")
    LOGS.append(log)
    p = subprocess.Popen([sys.executable, "-m", "src.app"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        time.sleep(0.5)
        if p.poll() is not None:
            raise RuntimeError(f"server exited with {p.returncode}")
        try:
            if http("GET", base + "/api/status", timeout=3)[0] == 200:
                return p, base
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            continue
    p.kill()
    raise RuntimeError("server did not start within 60 s")


def multipart(field, filename, payload):
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + payload + f"\r\n--{b}--\r\n".encode()
    return body, {"Content-Type": f"multipart/form-data; boundary={b}"}


def main():
    checks = []

    def check(name, cond, detail=""):
        checks.append({"check": name, "result": "PASS" if cond else "FAIL", "detail": str(detail)[:300]})
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail if not cond else ''}")

    samples = sorted((ROOT / "data" / "samples").rglob("*.jpg"))
    with tempfile.TemporaryDirectory() as td:
        env = {"CAMERA_SOURCE": "sim:data/samples", "DATABASE_PATH": str(Path(td) / "dash.db"),
               "SCAN_IMAGES_DIR": str(Path(td) / "scans"), "NOTIFICATIONS_ENABLED": "false"}
        t0 = time.time()
        p, base = start(env, 5057)
        startup_s = time.time() - t0
        try:
            st = json.loads(http("GET", base + "/api/status")[2])
            check("server starts; /api/status", st["camera"]["running"] and st["model"] is not None, st.get("errors"))
            for page in ("/", "/history", "/summary", "/static/app.js", "/static/style.css"):
                code, ctype, body = http("GET", base + page)
                check(f"GET {page}", code == 200 and len(body) > 100, code)
            # live feed: read the first multipart chunk
            with urllib.request.urlopen(base + "/video_feed", timeout=10) as r:
                chunk = r.read(4096)
            check("live MJPEG feed (/video_feed)", b"--frame" in chunk and b"\xff\xd8" in chunk)
            code, _, snap = http("GET", base + "/api/snapshot")
            check("snapshot JPEG", code == 200 and snap[:2] == b"\xff\xd8")
            code, _, b = http("POST", base + "/api/analyze")
            check("analyze without capture -> 400 with message", code == 400 and b"Capture" in b, b)
            code, _, b = http("POST", base + "/api/capture")
            check("capture", code == 200 and json.loads(b)["ok"], b)
            code, _, b = http("GET", base + "/api/capture/preview")
            check("captured preview", code == 200 and b[:2] == b"\xff\xd8")
            code, _, b = http("POST", base + "/api/retake")
            check("retake", code == 200 and http("GET", base + "/api/capture/preview")[0] == 404)
            http("POST", base + "/api/capture")
            t = time.time()
            code, _, b = http("POST", base + "/api/analyze")
            res = json.loads(b)
            r = res.get("result", {})
            check("analyze captured image", code == 200 and res["ok"] and r.get("id") == 1, b[:200])
            check("result has class/confidence/uncertainty/severity/explanation/timings",
                  all(k in r for k in ("predicted_class", "confidence", "status", "severity", "explanation", "timings")))
            check("Grad-CAM explanation generated", r.get("explanation", {}).get("available") is True)
            for kind, url in r.get("urls", {}).items():
                code, ctype, img = http("GET", base + url)
                check(f"saved {kind} image served", code == 200 and img[:2] == b"\xff\xd8")
            analyze_ms = (time.time() - t) * 1000
            body, hdr = multipart("image", "leaf.jpg", samples[-1].read_bytes())
            code, _, b = http("POST", base + "/api/analyze", body, hdr)
            check("analyze uploaded image", code == 200 and json.loads(b)["result"]["source"] == "upload")
            body, hdr = multipart("image", "bad.jpg", b"not an image at all")
            code, _, b = http("POST", base + "/api/analyze", body, hdr)
            check("corrupt upload -> 400 readable error", code == 400 and b"decod" in b.lower(), b)
            h = json.loads(http("GET", base + "/api/scans")[2])
            check("history lists both scans", h["total"] == 2 and len(h["scans"]) == 2)
            d = json.loads(http("GET", base + "/api/scans/1")[2])
            check("scan detail from database", d["ok"] and d["scan"]["id"] == 1)
            check("scan detail page", http("GET", base + "/scan/1")[0] == 200)
            s = json.loads(http("GET", base + "/api/summary")[2])["summary"]
            check("summary statistics", s["total_scans"] == 2)
            check("unknown scan -> 404", http("GET", base + "/api/scans/999")[0] == 404)
        finally:
            p.terminate()
            p.wait(10)

        env2 = {**env, "CAMERA_SOURCE": "", "CAMERA_INDEX": "9", "DATABASE_PATH": str(Path(td) / "dash2.db")}
        env2.pop("CAMERA_SOURCE")
        p, base = start(env2, 5058)
        try:
            st = json.loads(http("GET", base + "/api/status")[2])
            check("wrong camera index: server still starts, error reported", "camera" in st["errors"], st["errors"])
            code, _, b = http("POST", base + "/api/capture")
            check("wrong camera index: capture -> 503 'Camera unavailable...'", code == 503 and b"Camera unavailable" in b, b)
            check("wrong camera index: page still loads", http("GET", base + "/")[0] == 200)
            body, hdr = multipart("image", "leaf.jpg", samples[0].read_bytes())
            code, _, b = http("POST", base + "/api/analyze", body, hdr)
            check("wrong camera index: upload analysis still works", code == 200)
        finally:
            p.terminate()
            p.wait(10)
            for fh in LOGS:
                fh.close()

    ok = all(c["result"] == "PASS" for c in checks)
    rep = {"status": "PASS" if ok else "FAIL", "server_startup_s": round(startup_s, 1),
           "analyze_request_ms_this_machine": round(analyze_ms, 1), "checks": checks,
           "physical_webcam": "NOT TESTED - Raspberry Pi/webcam unavailable in current environment."}
    out = ROOT / "reports" / "dashboard_check.json"
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    md = [f"# Dashboard check: {rep['status']}\n",
          f"Real server process (`python -m src.app`) exercised over HTTP. Startup {rep['server_startup_s']} s; "
          f"one capture->analyze request {rep['analyze_request_ms_this_machine']} ms on the development machine.\n",
          "| check | result |", "|---|---|"] + [f"| {c['check']} | {c['result']} |" for c in checks]
    md.append(f"\nPhysical USB webcam: **{rep['physical_webcam']}** The camera path was exercised with the "
              "simulated camera source (sample images) and with an invalid camera index.")
    (ROOT / "reports" / "dashboard_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nDASHBOARD CHECK: {rep['status']} ({sum(c['result'] == 'PASS' for c in checks)}/{len(checks)})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
