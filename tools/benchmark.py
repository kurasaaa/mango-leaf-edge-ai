"""Edge performance benchmark - run this ON THE RASPBERRY PI for the paper numbers.

    python tools/benchmark.py                      # 50 trials on data/samples
    python tools/benchmark.py --trials 100 --threads 4
    python tools/benchmark.py --model models/tflite/mango_leaf_mobilenetv2_int8.tflite

Measures (mean / median / std / min / max / p95 over repeated trials, after warm-up):
  model load time, preprocessing, TFLite inference, post-processing (Grad-CAM), segmentation,
  severity, quality checks, total analysis time (without saving/DB), process RSS memory, CPU %,
  model file size. Writes reports/benchmark_<hostname>.json/.md. The host is recorded so that
  laptop numbers are never mistaken for Raspberry Pi numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.explainability import CamWeights, gradcam_from_features, overlay_heatmap  # noqa: E402
from src.imaging import SUPPORTED_EXTENSIONS, preprocess_for_model, read_image  # noqa: E402
from src.inference import LeafClassifier  # noqa: E402
from src.quality import check_quality  # noqa: E402
from src.segmentation import segment_leaf  # noqa: E402
from src.severity import estimate  # noqa: E402


def stats(v):
    return {"mean": round(statistics.mean(v), 2), "median": round(statistics.median(v), 2),
            "std": round(statistics.stdev(v), 2) if len(v) > 1 else 0.0, "min": round(min(v), 2),
            "max": round(max(v), 2), "p95": round(float(np.percentile(v, 95)), 2), "n": len(v)}


def device_model() -> str:
    for p in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            return Path(p).read_text(errors="ignore").strip("\x00\n ")
        except OSError:
            pass
    return f"{platform.processor() or platform.machine()} ({platform.system()})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=config.get_config()["paths"]["samples_dir"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    import psutil
    proc = psutil.Process(os.getpid())
    rss0 = proc.memory_info().rss

    folder = config.resolve_path(args.images)
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        raise SystemExit(f"No images in {folder}")
    imgs = [read_image(p) for p in files]

    t = time.perf_counter()
    clf = LeafClassifier(args.model, num_threads=args.threads)
    load_ms = (time.perf_counter() - t) * 1000
    cam = CamWeights()
    rss_loaded = proc.memory_info().rss

    stages = {k: [] for k in ("preprocess", "inference", "postprocess_gradcam", "segmentation", "quality", "severity", "total")}
    proc.cpu_percent(None)
    t_run = time.time()
    for i in range(args.warmup + args.trials):
        img = imgs[i % len(imgs)]
        t0 = time.perf_counter()
        a = time.perf_counter(); x = preprocess_for_model(img, clf.image_size); pre = time.perf_counter() - a
        probs, feats, inf_ms = clf.run_preprocessed(x)
        a = time.perf_counter()
        k = int(np.argmax(probs))
        if feats is not None:
            overlay_heatmap(img, gradcam_from_features(feats, cam.kernel, k))
        post = time.perf_counter() - a
        a = time.perf_counter(); seg = segment_leaf(img); sg = time.perf_counter() - a
        a = time.perf_counter(); check_quality(img, seg); q = time.perf_counter() - a
        a = time.perf_counter(); estimate(seg, clf.classes[k], False); sv = time.perf_counter() - a
        total = time.perf_counter() - t0
        if i >= args.warmup:
            for key, val in (("preprocess", pre * 1000), ("inference", inf_ms), ("postprocess_gradcam", post * 1000),
                             ("segmentation", sg * 1000), ("quality", q * 1000), ("severity", sv * 1000), ("total", total * 1000)):
                stages[key].append(val)
    cpu = proc.cpu_percent(None)
    wall = time.time() - t_run
    host = socket.gethostname()
    is_pi = "raspberry" in device_model().lower()
    res = {
        "host": host, "device": device_model(), "is_raspberry_pi": is_pi, "platform": platform.platform(),
        "python": platform.python_version(), "cpu_count": os.cpu_count(),
        "model": clf.model_path.name, "model_size_mb": round(clf.model_path.stat().st_size / 1e6, 3),
        "interpreter": clf.backend, "threads": args.threads or config.get_config()["inference"]["num_threads"],
        "images": len(files), "trials": args.trials, "warmup": args.warmup,
        "model_load_ms": round(load_ms, 1),
        "stages_ms": {k: stats(v) for k, v in stages.items()},
        "rss_mb_before_model": round(rss0 / 1e6, 1), "rss_mb_after_model": round(rss_loaded / 1e6, 1),
        "rss_mb_end": round(proc.memory_info().rss / 1e6, 1),
        "process_cpu_percent_during_run": round(cpu, 1),
        "note": "process CPU % can exceed 100 on multi-core (sum over cores)",
        "wall_s": round(wall, 1),
    }
    reports = config.path("reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    stem = f"benchmark_{host}"
    (reports / f"{stem}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = [f"# Benchmark - {host}\n",
         f"Device: **{res['device']}** ({'Raspberry Pi' if is_pi else 'NOT a Raspberry Pi - development machine'}); "
         f"{res['platform']}; Python {res['python']}; interpreter `{res['interpreter']}`, {res['threads']} threads.\n",
         f"Model `{res['model']}` ({res['model_size_mb']} MB); load time {res['model_load_ms']} ms. "
         f"{args.trials} trials after {args.warmup} warm-up runs over {len(files)} images.\n",
         "| stage (ms) | mean | median | std | min | max | p95 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, s in res["stages_ms"].items():
        L.append(f"| {k} | {s['mean']} | {s['median']} | {s['std']} | {s['min']} | {s['max']} | {s['p95']} |")
    L.append(f"\nMemory (RSS): {res['rss_mb_before_model']} MB before model, {res['rss_mb_after_model']} MB after load, "
             f"{res['rss_mb_end']} MB at end. Process CPU during run: {res['process_cpu_percent_during_run']}% "
             "(sum over cores).\n\n`total` = preprocessing + inference + Grad-CAM + segmentation + quality + severity "
             "(excludes camera capture, JPEG saving and database write).")
    (reports / f"{stem}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
