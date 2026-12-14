"""Integration smoke test (fast, catches wiring errors before/after full training).

    python tools/smoke_test.py

Steps: tiny subset -> build MobileNetV2 -> train 1 epoch per phase -> evaluate -> convert to
TFLite (float16) -> one inference through the full pipeline -> segmentation/severity ->
Grad-CAM -> one SQLite record. Writes into models/smoke/ and a temporary database, so the real
model and scan history are untouched. Exit code 0 = PASS.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402

log = setup_logging("smoke")


def main():
    steps = []
    t_all = time.time()

    def step(name, fn):
        t = time.time()
        try:
            out = fn()
            steps.append({"step": name, "status": "PASS", "seconds": round(time.time() - t, 1), "detail": out})
            print(f"[PASS] {name} ({time.time() - t:.1f}s) {out if out is not None else ''}")
            return out
        except Exception as e:
            steps.append({"step": name, "status": "FAIL", "error": repr(e), "trace": traceback.format_exc()})
            print(f"[FAIL] {name}: {e!r}")
            raise

    smoke_dir = config.PROJECT_ROOT / "models" / "smoke"
    ok = True
    try:
        from src.dataset import load_arrays, load_labels, read_manifest
        step("labels + split manifests", lambda: {"classes": len(load_labels()),
                                                   "train": len(read_manifest("train")), "val": len(read_manifest("val"))})

        from src.train import subset_rows, train
        info = step("train tiny subset (1+1 epochs)", lambda: {
            k: v for k, v in train(smoke=True, out_dir=smoke_dir, smoke_per_class=8).items()
            if k in ("model_version", "best_val_loss", "train_images")})

        def evaluate():
            from src.evaluate import compute_metrics, predict_keras
            rows = subset_rows(read_manifest("val"), 3, 0)
            x, y, _ = load_arrays(rows, config.get_config()["model"]["image_size"])
            m = compute_metrics(y, predict_keras(smoke_dir / "best_model.keras", x), load_labels())
            return {"n": m["n"], "accuracy": round(m["accuracy"], 3), "note": "tiny model - accuracy meaningless"}
        step("evaluate", evaluate)

        from src.convert_tflite import convert
        paths = step("convert to TFLite (float16)", lambda: {k: str(v.name) for k, v in
                                                            convert(smoke_dir / "best_model.keras", smoke_dir / "tflite",
                                                                    variants=("float16",)).items()})

        def pipeline():
            from src.database import Database
            from src.inference import LeafClassifier
            from src.pipeline import Analyzer
            with tempfile.TemporaryDirectory() as td:
                db = Database(Path(td) / "smoke.db")
                clf = LeafClassifier(smoke_dir / "tflite" / paths["float16"])
                an = Analyzer(classifier=clf, db=db, scans_dir=Path(td) / "scans",
                              cam_weights_path=smoke_dir / "tflite" / "cam_weights.npz")
                sample = read_manifest("val")[0]
                r = an.analyze(sample["abs_path"], source="smoke", true_label=sample["label"])
                stored = db.get_scan(r["id"])
                assert stored is not None and stored["predicted_class"] == r["predicted_class"], "DB round-trip failed"
                assert abs(sum(r["probabilities"].values()) - 1) < 1e-3, "probabilities do not sum to 1"
                assert r["explanation"]["available"], "Grad-CAM not generated"
                assert r["segmentation"]["ok"] in (True, False)
                return {"predicted": r["predicted_class"], "confidence": round(r["confidence"], 3), "status": r["status"],
                        "severity_available": r["severity"]["available"], "affected_pct": r["severity"]["affected_area_percent"],
                        "db_id": r["id"], "inference_ms": r["timings"]["inference_ms"]}
        step("inference + segmentation + severity + Grad-CAM + database", pipeline)
    except Exception:
        ok = False
    report = {"status": "PASS" if ok else "FAIL", "seconds": round(time.time() - t_all, 1), "steps": steps}
    out = config.path("reports_dir") / "smoke_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSMOKE TEST: {report['status']} ({report['seconds']} s) -> {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
