"""Model evaluation and confidence-threshold selection.

    python -m src.evaluate                          # Keras best model on the TEST split
    python -m src.evaluate --tflite PATH            # a TFLite model on the TEST split
    python -m src.evaluate --select-threshold       # choose CONFIDENCE_THRESHOLD on VALIDATION data
                                                    # (deployed TFLite model), write it to config.yaml,
                                                    # then report its effect on the test split

Threshold rule (documented in reports/threshold_analysis.md):
    threshold = the (1 - retention) quantile of the confidences of CORRECTLY classified
    validation images, with retention = inference.threshold_retention (default 0.95).
    i.e. the strictest threshold that still accepts 95% of the correct in-distribution
    diagnoses. A strict threshold is preferred because webcam images will be out-of-distribution
    and lower-confidence than the dataset images. The test split is never used for selection.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from . import config
from .dataset import load_arrays, load_labels, read_manifest

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- prediction
def predict_keras(model_path: Path, x: np.ndarray, batch: int = 64) -> np.ndarray:
    import keras
    model = keras.models.load_model(model_path, compile=False)
    return np.asarray(model.predict(x.astype(np.float32), batch_size=batch, verbose=0), dtype=np.float64)


def predict_tflite(model_path: Path, x: np.ndarray, num_threads: int = 4) -> tuple[np.ndarray, list[float]]:
    from .inference import LeafClassifier
    clf = LeafClassifier(model_path, num_threads=num_threads)
    probs, lat = [], []
    for img in x:
        p, _, ms = clf.run_preprocessed(img.astype(np.float32))
        probs.append(p)
        lat.append(ms)
    return np.stack(probs), lat


# --------------------------------------------------------------------------- metrics
def compute_metrics(y: np.ndarray, probs: np.ndarray, classes: list[str]) -> dict:
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                 precision_recall_fscore_support, top_k_accuracy_score)
    pred = probs.argmax(1)
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    conf = probs.max(1)
    correct = pred == y
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "top2_accuracy": float(top_k_accuracy_score(y, probs, k=2, labels=labels)),
        "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "classification_report": classification_report(y, pred, labels=labels, target_names=classes, digits=4,
                                                       zero_division=0),
        "confidence": {
            "correct_mean": float(conf[correct].mean()) if correct.any() else None,
            "incorrect_mean": float(conf[~correct].mean()) if (~correct).any() else None,
            "correct_p05": float(np.percentile(conf[correct], 5)) if correct.any() else None,
            "n_errors": int((~correct).sum()),
        },
    }


def plot_confusion(cm, classes, out: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    norm = cm / cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close(fig)


def save_reports(metrics: dict, classes: list[str], prefix: str, title: str, extra: dict | None = None) -> None:
    reports = config.path("reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    plot_confusion(metrics["confusion_matrix"], classes, reports / f"{prefix}confusion_matrix.png", title)
    (reports / f"{prefix}classification_report.txt").write_text(
        f"{title}\n\n{metrics['classification_report']}\nTop-2 accuracy: {metrics['top2_accuracy']:.4f}\n",
        encoding="utf-8")
    out = {k: v for k, v in metrics.items() if k != "classification_report"}
    out.update(extra or {})
    (reports / f"{prefix}metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def misclassified_sheet(paths, y, probs, classes, out: Path, max_n: int = 24):
    import cv2
    from .imaging import read_image
    pred = probs.argmax(1)
    idx = np.nonzero(pred != y)[0][:max_n]
    if len(idx) == 0:
        return
    tiles = []
    for i in idx:
        im = cv2.resize(read_image(config.resolve_path(paths[i])), (200, 200))
        bar = np.full((40, 200, 3), 255, np.uint8)
        cv2.putText(bar, f"T: {classes[y[i]][:20]}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 120, 0), 1)
        cv2.putText(bar, f"P: {classes[pred[i]][:14]} {probs[i].max():.2f}", (3, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1)
        tiles.append(np.vstack([bar, im]))
    while len(tiles) % 6:
        tiles.append(np.full_like(tiles[0], 255))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]))


# --------------------------------------------------------------------------- threshold
def threshold_table(y, probs, thresholds=None) -> list[dict]:
    thresholds = thresholds if thresholds is not None else [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]
    pred, conf = probs.argmax(1), probs.max(1)
    correct = pred == y
    rows = []
    for t in thresholds:
        acc = conf >= t
        rows.append({
            "threshold": float(t),
            "coverage": float(acc.mean()),
            "selective_accuracy": float(correct[acc].mean()) if acc.any() else None,
            "errors_accepted": int((acc & ~correct).sum()),
            "errors_rejected": int((~acc & ~correct).sum()),
            "correct_rejected": int((~acc & correct).sum()),
        })
    return rows


def select_threshold(y, probs, retention: float) -> float:
    pred, conf = probs.argmax(1), probs.max(1)
    correct_conf = conf[pred == y]
    if len(correct_conf) == 0:
        raise ValueError("No correct validation predictions - cannot select a threshold")
    return float(np.floor(np.quantile(correct_conf, 1 - retention) * 10000) / 10000)


def run_threshold_selection(tflite_path: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = config.get_config()
    classes = load_labels()
    size = cfg["model"]["image_size"]
    retention = cfg["inference"].get("threshold_retention", 0.95)
    xv, yv, _ = load_arrays(read_manifest("val"), size)
    pv, _ = predict_tflite(tflite_path, xv)
    thr = select_threshold(yv, pv, retention)
    val_rows = threshold_table(yv, pv, sorted(set([0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, thr])))
    config.set_confidence_threshold(thr)
    # effect on the (held-out) test split
    xt, yt, _ = load_arrays(read_manifest("test"), size)
    pt, _ = predict_tflite(tflite_path, xt)
    test_row = threshold_table(yt, pt, [thr])[0]

    reports = config.path("reports_dir")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    conf, correct = pv.max(1), pv.argmax(1) == yv
    bins = np.linspace(0, 1, 41)
    axes[0].hist(conf[correct], bins=bins, alpha=0.7, label=f"correct (n={correct.sum()})", color="#4a7c3a")
    axes[0].hist(conf[~correct], bins=bins, alpha=0.8, label=f"incorrect (n={(~correct).sum()})", color="#c0392b")
    axes[0].axvline(thr, color="k", ls="--", label=f"threshold {thr:.3f}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("max softmax confidence")
    axes[0].set_title("Validation confidence distribution")
    axes[0].legend()
    ts = np.linspace(0, 0.999, 200)
    tab = threshold_table(yv, pv, ts)
    axes[1].plot([r["coverage"] for r in tab], [r["selective_accuracy"] or 1 for r in tab])
    axes[1].set_xlabel("coverage (fraction accepted)")
    axes[1].set_ylabel("accuracy of accepted")
    axes[1].set_title("Validation risk-coverage")
    axes[1].axvline(threshold_table(yv, pv, [thr])[0]["coverage"], color="k", ls="--")
    plt.tight_layout()
    plt.savefig(reports / "threshold_analysis.png", dpi=110)
    plt.close(fig)

    md = ["# Confidence threshold analysis\n",
          f"Model: `{tflite_path.name}` (deployed TFLite). Selection data: **validation split** ({len(yv)} images). "
          "The test split was not used for selection.\n",
          f"Rule: threshold = {1 - retention:.0%} quantile of the confidence of correctly classified validation images "
          f"(retain {retention:.0%} of correct in-distribution diagnoses, reject as much else as possible).\n",
          f"**Selected CONFIDENCE_THRESHOLD = {thr:.4f}** (written to config/config.yaml).\n",
          "## Validation\n",
          "| threshold | coverage | accuracy of accepted | errors accepted | errors rejected | correct rejected |",
          "|---:|---:|---:|---:|---:|---:|"]
    for r in val_rows:
        sa = f"{r['selective_accuracy']:.4f}" if r["selective_accuracy"] is not None else "n/a"
        mark = " **(selected)**" if abs(r["threshold"] - thr) < 1e-9 else ""
        md.append(f"| {r['threshold']:.4f}{mark} | {r['coverage']:.3f} | {sa} | {r['errors_accepted']} | "
                  f"{r['errors_rejected']} | {r['correct_rejected']} |")
    sa = f"{test_row['selective_accuracy']:.4f}" if test_row["selective_accuracy"] is not None else "n/a"
    md += ["\n## Effect on the held-out test split\n",
           f"Coverage {test_row['coverage']:.3f}; accuracy of accepted {sa}; errors accepted "
           f"{test_row['errors_accepted']}, errors rejected {test_row['errors_rejected']}, correct rejected "
           f"{test_row['correct_rejected']} (of {len(yt)}).\n",
           "## Caveats\n",
           "- Softmax confidence is not a calibrated probability.",
           "- The dataset images are in-distribution; the few validation errors make the error-side statistics noisy.",
           "- Webcam images from a different camera/lighting will be out-of-distribution. The threshold should be "
           "re-checked with real captures (see README, controlled vs variable capture experiment).",
           "\n![threshold analysis](threshold_analysis.png)\n"]
    (reports / "threshold_analysis.md").write_text("\n".join(md), encoding="utf-8")
    result = {"threshold": thr, "retention": retention, "validation": val_rows, "test_at_threshold": test_row}
    (reports / "threshold_analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- main
def evaluate_model(kind: str, path: Path, split: str = "test", prefix: str = "") -> dict:
    cfg = config.get_config()
    classes = load_labels()
    x, y, paths = load_arrays(read_manifest(split), cfg["model"]["image_size"])
    t = time.time()
    if kind == "keras":
        probs, lat = predict_keras(path, x), None
    else:
        probs, lat = predict_tflite(path, x)
    m = compute_metrics(y, probs, classes)
    extra = {"model": str(path.relative_to(config.PROJECT_ROOT)) if path.is_relative_to(config.PROJECT_ROOT) else str(path),
             "model_kind": kind, "split": split, "seconds": round(time.time() - t, 1)}
    if lat:
        extra["latency_ms_this_machine"] = {"mean": float(np.mean(lat)), "median": float(np.median(lat)),
                                            "p95": float(np.percentile(lat, 95))}
    title = f"{kind} {path.name} - {split} split (n={len(y)})"
    save_reports(m, classes, prefix, title, extra)
    misclassified_sheet(paths, y, probs, classes, config.path("reports_dir") / f"{prefix}misclassified_{split}.jpg")
    np.save(config.path("reports_dir") / f"{prefix}probs_{split}.npy", probs)
    return {**m, **extra, "probs": probs, "y": y}


def main():
    from .logging_setup import setup_logging
    setup_logging("evaluate")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keras", default=None, help="Keras model (default: best model)")
    ap.add_argument("--tflite", default=None)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--select-threshold", action="store_true")
    args = ap.parse_args()
    if args.select_threshold:
        r = run_threshold_selection(Path(args.tflite) if args.tflite else config.path("tflite_model"))
        print(json.dumps({"threshold": r["threshold"], "test_at_threshold": r["test_at_threshold"]}, indent=2))
        return
    if args.tflite:
        r = evaluate_model("tflite", config.resolve_path(args.tflite), args.split, prefix="tflite_")
    else:
        r = evaluate_model("keras", config.resolve_path(args.keras) if args.keras else config.path("best_keras_model"),
                           args.split)
    print(r["classification_report"])
    print(json.dumps({k: r[k] for k in ("accuracy", "macro_f1", "top2_accuracy")}, indent=2))


if __name__ == "__main__":
    main()
