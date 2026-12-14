"""Convert the best Keras model to TensorFlow Lite and compare every variant on the TEST split.

    python -m src.convert_tflite

Variants (all with two outputs: probabilities + last conv feature maps for Grad-CAM):
  * float32   - reference
  * float16   - weights stored as fp16 (half size); preferred deployment format
  * int8      - full integer quantisation of weights/activations (float in/out), representative
                data = 200 TRAIN images

Each variant is evaluated against the Keras model on the same test images (accuracy, macro-F1,
prediction agreement, max probability difference, size, latency on THIS machine).
The deployed file (models/tflite/mango_leaf_mobilenetv2.tflite) is float16 unless it loses more
than `max_accuracy_drop` accuracy vs Keras, in which case float32 is deployed.
Writes reports/tflite_comparison.md/.json and models/tflite/cam_weights.npz.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np

from . import config
from .dataset import load_arrays, load_labels, read_manifest

log = logging.getLogger(__name__)
MAX_ACCURACY_DROP = 0.005


def convert(keras_path: Path, out_dir: Path, rep_x: np.ndarray | None = None, variants=("float32", "float16", "int8")) -> dict:
    import keras
    import tensorflow as tf
    from .model import CLASSIFIER_LAYER, export_model

    model = keras.models.load_model(keras_path, compile=False)
    export = export_model(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    dense = model.get_layer(CLASSIFIER_LAYER)
    kernel, bias = [np.asarray(w) for w in dense.get_weights()]
    np.savez(out_dir / "cam_weights.npz", kernel=kernel, bias=bias)
    paths = {}
    for v in variants:
        conv = tf.lite.TFLiteConverter.from_keras_model(export)
        if v == "float16":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        elif v == "int8":
            if rep_x is None:
                continue
            conv.optimizations = [tf.lite.Optimize.DEFAULT]

            def rep():
                for img in rep_x:
                    yield [img[None].astype(np.float32)]
            conv.representative_dataset = rep
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        t = time.time()
        data = conv.convert()
        p = out_dir / f"mango_leaf_mobilenetv2_{v}.tflite"
        p.write_bytes(data)
        log.info("Converted %s (%.1f MB) in %.0fs", v, len(data) / 1e6, time.time() - t)
        paths[v] = p
    return paths


def main():
    from .evaluate import compute_metrics, predict_keras, predict_tflite
    from .logging_setup import setup_logging
    setup_logging("convert")
    cfg = config.get_config()
    classes = load_labels()
    size = cfg["model"]["image_size"]
    keras_path = config.path("best_keras_model")
    tdir = config.path("tflite_dir")
    rep_rows = read_manifest("train")
    rng = np.random.default_rng(cfg["dataset"]["seed"])
    rep_rows = [rep_rows[i] for i in rng.permutation(len(rep_rows))[:200]]
    rep_x, _, _ = load_arrays(rep_rows, size)
    paths = convert(keras_path, tdir, rep_x)

    xt, yt, _ = load_arrays(read_manifest("test"), size)
    pk = predict_keras(keras_path, xt)
    mk = compute_metrics(yt, pk, classes)
    rows = {"keras": {"file": keras_path.name, "size_mb": keras_path.stat().st_size / 1e6, "accuracy": mk["accuracy"],
                      "macro_f1": mk["macro_f1"], "agreement_with_keras": 1.0, "max_abs_prob_diff": 0.0}}
    for v, p in paths.items():
        try:
            probs, lat = predict_tflite(p, xt)
        except Exception as e:
            log.exception("Evaluation of %s failed", v)
            rows[v] = {"file": p.name, "error": str(e)}
            continue
        m = compute_metrics(yt, probs, classes)
        rows[v] = {"file": p.name, "size_mb": p.stat().st_size / 1e6, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                   "agreement_with_keras": float(np.mean(probs.argmax(1) == pk.argmax(1))),
                   "max_abs_prob_diff": float(np.abs(probs - pk).max()),
                   "latency_ms_mean": float(np.mean(lat[5:])), "latency_ms_median": float(np.median(lat[5:])),
                   "latency_ms_p95": float(np.percentile(lat[5:], 95))}

    chosen = "float16"
    if "error" in rows.get("float16", {"error": 1}) or rows["keras"]["accuracy"] - rows["float16"]["accuracy"] > MAX_ACCURACY_DROP:
        chosen = "float32"
    deploy = config.path("tflite_model")
    shutil.copyfile(paths[chosen], deploy)
    import platform
    result = {"deployed_variant": chosen, "deployed_file": deploy.name, "test_images": int(len(yt)),
              "latency_measured_on": f"{platform.processor() or platform.machine()} ({platform.system()}) - NOT a Raspberry Pi",
              "variants": rows}
    reports = config.path("reports_dir")
    (reports / "tflite_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    md = ["# Keras vs TFLite comparison (test split)\n",
          f"Test images: {len(yt)}. Deployed: **{chosen}** -> `models/tflite/{deploy.name}`.\n",
          f"Latency below was measured on the development machine ({result['latency_measured_on']}), single image, "
          "4 threads. Raspberry Pi latency must be measured with `tools/benchmark.py` on the Pi.\n",
          "| variant | size (MB) | accuracy | macro F1 | agreement with Keras | max abs prob. diff | mean latency (ms) | median | p95 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v, r in rows.items():
        if "error" in r:
            md.append(f"| {v} | - | error: {r['error']} | | | | | | |")
            continue
        lat = (f"{r['latency_ms_mean']:.1f} | {r['latency_ms_median']:.1f} | {r['latency_ms_p95']:.1f}"
               if "latency_ms_mean" in r else "- | - | -")
        md.append(f"| {v} | {r['size_mb']:.2f} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
                  f"{r['agreement_with_keras']:.4f} | {r['max_abs_prob_diff']:.4f} | {lat} |")
    md.append("\nThe `.keras` file size includes optimizer-free weights and the graph; it is not a deployment format.")
    (reports / "tflite_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
