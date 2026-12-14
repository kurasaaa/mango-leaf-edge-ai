"""USB webcam capture (plus a simulated camera for testing without hardware).

Camera source is configurable:
  * CAMERA_INDEX=0 (env) or inference.camera_index in config.yaml  -> USB webcam /dev/video0
  * CAMERA_SOURCE=sim:<folder>  -> cycles through the images in <folder> (no hardware needed)

A background thread keeps grabbing frames so the dashboard's live view and the capture
button always see the latest frame. Failures are converted into CameraUnavailableError
with a user-readable message; the technical details go to the log.
"""
from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import config
from .imaging import SUPPORTED_EXTENSIONS, encode_jpeg, read_image

log = logging.getLogger(__name__)

UNAVAILABLE_MSG = "Camera unavailable. Check USB connection or select another camera index."


class CameraUnavailableError(RuntimeError):
    pass


def _backend() -> int:
    system = platform.system()
    if system == "Linux":
        return cv2.CAP_V4L2
    if system == "Windows":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def resolve_source() -> str | int:
    src = os.environ.get("CAMERA_SOURCE", "").strip()
    if src:
        return int(src) if src.isdigit() else src
    return int(config.get_config()["inference"]["camera_index"])


class Camera:
    def __init__(self, source: str | int | None = None, width: int | None = None, height: int | None = None):
        icfg = config.get_config()["inference"]
        self.source = resolve_source() if source is None else source
        self.width = width or icfg["camera_width"]
        self.height = height or icfg["camera_height"]
        self.roi = icfg.get("roi")
        self.controls = dict(icfg.get("camera_controls") or {})
        self.preview_width = int(icfg.get("preview_width") or 0)
        self._cap = None
        self._sim_files: list[Path] = []
        self._sim_pos = 0
        self._frame: np.ndarray | None = None
        self._frame_time = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    # ------------------------------------------------------------------ lifecycle
    @property
    def simulated(self) -> bool:
        return isinstance(self.source, str) and self.source.startswith("sim:")

    def describe(self) -> str:
        return f"simulated ({self.source[4:]})" if self.simulated else f"USB webcam index {self.source}"

    def _open(self) -> None:
        if self.simulated:
            folder = config.resolve_path(self.source[4:])
            self._sim_files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
            if not self._sim_files:
                raise CameraUnavailableError(f"Simulated camera: no images found in {folder}")
            self._sim_load()
            return
        if not isinstance(self.source, int):
            raise CameraUnavailableError(f"Invalid camera source {self.source!r}. Use a camera index such as 0.")
        cap = cv2.VideoCapture(self.source, _backend())
        if not cap.isOpened():
            cap.release()
            raise CameraUnavailableError(f"{UNAVAILABLE_MSG} (index {self.source} could not be opened)")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = False, None
        for _ in range(10):  # some webcams deliver a few empty frames at start-up
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        if not ok or frame is None:
            cap.release()
            raise CameraUnavailableError(f"{UNAVAILABLE_MSG} (index {self.source} opened but returned no frames; "
                                         "it may be busy in another program)")
        self._cap = cap
        self._set_frame(frame)
        log.info("Camera %s delivering %dx%d (requested %dx%d)", self.source, frame.shape[1], frame.shape[0],
                 self.width, self.height)
        self._apply_controls()

    def _apply_controls(self) -> None:
        """Apply inference.camera_controls (V4L2 control names from `v4l2-ctl -d /dev/videoN -l`), e.g. a fixed
        exposure so the picture does not change with the scene. Linux only; failures are logged, never fatal."""
        if not self.controls:
            return
        if platform.system() != "Linux" or not shutil.which("v4l2-ctl"):
            log.warning("camera_controls ignored: needs Linux with v4l2-ctl (sudo apt install v4l-utils)")
            return
        # auto_exposure must be switched to manual before exposure_time_absolute is accepted
        order = sorted(self.controls, key=lambda k: k not in ("auto_exposure", "white_balance_automatic"))
        for name in order:
            cmd = ["v4l2-ctl", "-d", f"/dev/video{self.source}", "-c", f"{name}={self.controls[name]}"]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                if r.returncode:
                    log.warning("Camera control %s=%s rejected: %s", name, self.controls[name], r.stderr.strip())
            except (OSError, subprocess.SubprocessError) as e:
                log.warning("Camera control %s could not be set: %s", name, e)

    def start(self) -> "Camera":
        if self._thread and self._thread.is_alive():
            return self
        self.error = None
        try:
            self._open()
        except CameraUnavailableError as e:
            self.error = str(e)
            log.error("Camera start failed: %s", e)
            raise
        except Exception as e:  # unexpected OpenCV failure
            self.error = UNAVAILABLE_MSG
            log.exception("Unexpected camera error")
            raise CameraUnavailableError(UNAVAILABLE_MSG) from e
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        log.info("Camera started: %s", self.describe())
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _set_frame(self, frame):
        with self._lock:
            self._frame = frame
            self._frame_time = time.time()

    def _sim_load(self) -> None:
        f = self._sim_files[self._sim_pos % len(self._sim_files)]
        try:
            img = read_image(f)
            self._set_frame(cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA))
        except Exception:
            log.exception("Simulated camera could not read %s", f)

    def _loop(self):
        failures = 0
        while not self._stop.is_set():
            if self.simulated:
                self._stop.wait(1.5)
                self._sim_load()  # refresh (keeps the "live" feed alive)
                continue
            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if ok and frame is not None:
                failures = 0
                self.error = None
                self._set_frame(frame)
                continue
            failures += 1
            if failures in (5, 50):
                log.warning("Camera read failed %d times in a row", failures)
            if failures >= 50:
                self.error = f"{UNAVAILABLE_MSG} (camera stopped delivering frames - was it unplugged?)"
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                try:  # try to recover (e.g. camera re-plugged)
                    self._open()
                    failures = 0
                    self.error = None
                    log.info("Camera recovered")
                except CameraUnavailableError:
                    self._stop.wait(2.0)
            else:
                self._stop.wait(0.05)

    # ------------------------------------------------------------------ access
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def latest(self, max_age_s: float = 5.0) -> np.ndarray:
        if not self.running:
            raise CameraUnavailableError(self.error or UNAVAILABLE_MSG)
        with self._lock:
            frame, t = self._frame, self._frame_time
        if frame is None or (not self.simulated and time.time() - t > max_age_s):
            raise CameraUnavailableError(self.error or f"{UNAVAILABLE_MSG} (no recent frame)")
        return frame.copy()

    def capture(self) -> np.ndarray:
        """Full-resolution latest frame (the ROI is cropped later by the analysis pipeline)."""
        frame = self.latest()
        if self.simulated:
            self._sim_pos += 1  # the live view moves on to the next sample image
            self._sim_load()
        return frame

    def jpeg_with_guide(self, quality: int = 75) -> bytes:
        """Live-view JPEG (downscaled to preview_width to keep the stream light; analysis uses the full frame)."""
        frame = self.latest()
        h, w = frame.shape[:2]
        if self.preview_width and w > self.preview_width:
            frame = cv2.resize(frame, (self.preview_width, round(h * self.preview_width / w)), interpolation=cv2.INTER_AREA)
        return encode_jpeg(draw_guide(frame, self.roi), quality)


def draw_guide(frame: np.ndarray, roi) -> np.ndarray:
    out = frame.copy()
    if not roi:
        return out
    h, w = out.shape[:2]
    x, y, rw, rh = roi
    p1 = (int(x * w), int(y * h))
    p2 = (int((x + rw) * w), int((y + rh) * h))
    dim = out.copy()
    dim[:] = (dim * 0.45).astype(np.uint8)
    mask = np.zeros(out.shape[:2], np.uint8)
    cv2.rectangle(mask, p1, p2, 255, -1)
    out = np.where(mask[..., None] == 255, out, dim)
    cv2.rectangle(out, p1, p2, (80, 220, 80), 2)
    # label on a solid bar so it stays readable over bright/busy scenes; size follows the frame width
    text, font = "Place ONE leaf inside the frame", cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, w / 1100)
    thick = max(1, round(scale * 2))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    pad = max(4, th // 3)
    x0, y0 = p1[0] + 2, p1[1] + 2
    cv2.rectangle(out, (x0, y0), (min(x0 + tw + 2 * pad, w - 1), y0 + th + base + 2 * pad), (20, 20, 20), -1)
    cv2.putText(out, text, (x0 + pad, y0 + pad + th), font, scale, (80, 220, 80), thick, cv2.LINE_AA)
    return out


def probe_indices(max_index: int = 4) -> list[int]:
    """Return camera indices that open and deliver a frame (used by the dashboard)."""
    found = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i, _backend())
        try:
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    found.append(i)
        finally:
            cap.release()
    return found
