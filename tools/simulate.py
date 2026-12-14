"""Simulation mode: run the COMPLETE pipeline without a webcam.

    python tools/simulate.py --input data/samples          # folder of images (class = parent folder, if known)
    python tools/simulate.py --split test                   # the held-out test split
    python tools/simulate.py --split test --limit 80

What it exercises
  * TFLite inference, segmentation, quality checks, affected-area estimate, Grad-CAM
  * the uncertainty/rejection logic - adds synthetic hard cases (blank, noise, dark, blurred,
    two leaves) that should be rejected or flagged, unless --no-hard-cases
  * SQLite storage (separate database: data/simulation.db unless --db)
  * notification suppression with a MOCK notifier (no network)
  * error handling (a corrupt file and an unsupported format are fed in on purpose)
Writes reports/simulation_report.md and reports/simulation_report.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.database import Database  # noqa: E402
from src.imaging import SUPPORTED_EXTENSIONS, ImageReadError, read_image  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402
from src.notifications import MockNotifier, NotificationManager  # noqa: E402
from src.pipeline import Analyzer  # noqa: E402

log = setup_logging("simulate")


def collect_inputs(args, classes) -> list[tuple[Path, str | None]]:
    if args.split:
        from src.dataset import read_manifest
        items = [(r["abs_path"], r["label"]) for r in read_manifest(args.split)]
    else:
        root = config.resolve_path(args.input)
        if not root.exists():
            raise SystemExit(f"Input not found: {root}")
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        items = [(p, p.parent.name if p.parent.name in classes else None) for p in files]
    if args.limit and len(items) > args.limit:
        rng = np.random.default_rng(0)
        items = [items[i] for i in sorted(rng.permutation(len(items))[: args.limit])]
    return items


def hard_cases(tmp: Path, sample: Path | None) -> list[tuple[Path, str]]:
    """Synthetic inputs that the system should reject/flag. Returns (path, expected behaviour)."""
    out = []
    rng = np.random.default_rng(1)
    def save(name, img):
        p = tmp / name
        cv2.imwrite(str(p), img)
        return p
    out.append((save("blank_white.jpg", np.full((480, 640, 3), 235, np.uint8)), "no leaf -> uncertain"))
    out.append((save("random_noise.jpg", rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)), "no leaf / uncertain"))
    if sample is not None:
        img = read_image(sample)
        out.append((save("too_dark.jpg", (img * 0.12).astype(np.uint8)), "too dark warning"))
        out.append((save("heavy_blur.jpg", cv2.GaussianBlur(img, (0, 0), 9)), "blur warning"))
        h, w = img.shape[:2]
        two = np.full((h, w * 2, 3), np.median(img[:10].reshape(-1, 3), axis=0), np.uint8)
        two[:, :w] = img
        two[:, w:] = cv2.flip(img, 1)
        out.append((save("two_leaves.jpg", two), "multiple leaves warning"))
    corrupt = tmp / "corrupt.jpg"
    corrupt.write_bytes(b"\xff\xd8\xff\xe0 this is not really a jpeg")
    out.append((corrupt, "error handled (unreadable)"))
    unsupported = tmp / "notes.txt"
    unsupported.write_text("not an image")
    out.append((unsupported, "error handled (unsupported format)"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--input", default=None)
    g.add_argument("--split", choices=["train", "val", "test"], default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--db", default="data/simulation.db")
    ap.add_argument("--fresh", action="store_true", help="delete the simulation database first")
    ap.add_argument("--no-hard-cases", action="store_true")
    args = ap.parse_args()
    if not args.input and not args.split:
        args.input = config.get_config()["paths"]["samples_dir"]

    t_start = time.time()
    db_path = config.resolve_path(args.db)
    if args.fresh and db_path.exists():
        db_path.unlink()
    db = Database(db_path)
    ncfg = {**config.get_config()["notifications"], "enabled": True, "backend": "mock"}
    mock = MockNotifier()
    notifier = NotificationManager(db, mock, ncfg)
    analyzer = Analyzer(db=db, notifications=notifier, scans_dir=config.PROJECT_ROOT / "data" / "simulation_scans")
    classes = analyzer.classifier.classes

    items = collect_inputs(args, classes)
    log.info("Simulating %d images (%s)", len(items), args.split or args.input)
    results, errors = [], []
    for path, label in items:
        try:
            r = analyzer.analyze(path, source="simulation", true_label=label)
            r["file"] = str(path)
            results.append(r)
        except ImageReadError as e:
            errors.append({"file": str(path), "error": str(e), "handled": True})
        except Exception as e:
            errors.append({"file": str(path), "error": repr(e), "handled": False, "trace": traceback.format_exc()})
            log.exception("Unexpected failure on %s", path)

    hard = []
    if not args.no_hard_cases:
        with tempfile.TemporaryDirectory() as td:
            sample = items[0][0] if items else None
            for p, expect in hard_cases(Path(td), sample):
                entry = {"case": p.name, "expected": expect}
                try:
                    r = analyzer.analyze(p, source="simulation-hard-case")
                    entry.update(status=r["status"], predicted=r["predicted_class"], confidence=round(r["confidence"], 4),
                                 reason=r["uncertainty_reason"], warnings=[w["code"] for w in r["quality"]["warnings"]])
                except ImageReadError as e:
                    entry.update(status="error-handled", message=str(e))
                except Exception as e:
                    entry.update(status="UNHANDLED-ERROR", message=repr(e))
                    log.exception("Hard case %s crashed", p.name)
                hard.append(entry)

    # ------------------------------------------------------------------ metrics
    labelled = [r for r in results if r["true_label"]]
    acc_all = np.mean([r["predicted_class"] == r["true_label"] for r in labelled]) if labelled else None
    confident = [r for r in labelled if r["status"] == "diagnosis"]
    acc_conf = np.mean([r["predicted_class"] == r["true_label"] for r in confident]) if confident else None
    per_class = defaultdict(lambda: {"n": 0, "correct": 0, "uncertain": 0, "severity_available": 0, "affected": []})
    for r in labelled:
        c = per_class[r["true_label"]]
        c["n"] += 1
        c["correct"] += r["predicted_class"] == r["true_label"]
        c["uncertain"] += r["status"] != "diagnosis"
        if r["severity"]["available"]:
            c["severity_available"] += 1
            c["affected"].append(r["severity"]["affected_area_percent"])
    timing_keys = ["preprocess_ms", "inference_ms", "segmentation_ms", "quality_ms", "severity_ms", "explanation_ms", "save_ms", "total_ms"]
    timing = {}
    for k in timing_keys:
        vals = [r["timings"][k] for r in results if k in r["timings"]]
        if vals:
            timing[k] = {"mean": round(statistics.mean(vals), 2), "median": round(statistics.median(vals), 2),
                         "min": round(min(vals), 2), "max": round(max(vals), 2)}
    notif = Counter(r.get("notification", {}).get("status") for r in results)
    reasons = Counter(r["notification"].get("reason") for r in results
                      if r.get("notification", {}).get("status") == "suppressed")
    # consistency check between DB and results
    db_count = db.count_scans()
    unhandled = [e for e in errors if not e["handled"]] + [h for h in hard if h.get("status") == "UNHANDLED-ERROR"]
    summary = {
        "input": args.split or args.input,
        "images": len(items),
        "analysed": len(results),
        "input_errors": errors,
        "unhandled_errors": len(unhandled),
        "accuracy_all_labelled": None if acc_all is None else round(float(acc_all), 4),
        "accuracy_confident_only": None if acc_conf is None else round(float(acc_conf), 4),
        "uncertain": sum(r["status"] != "diagnosis" for r in results),
        "uncertain_rate": round(sum(r["status"] != "diagnosis" for r in results) / max(1, len(results)), 4),
        "explanations_generated": sum(r["explanation"]["available"] for r in results),
        "severity_available": sum(r["severity"]["available"] for r in results),
        "per_class": {k: {**{kk: vv for kk, vv in v.items() if kk != "affected"},
                          "median_affected_pct": round(float(np.median(v["affected"])), 1) if v["affected"] else None}
                      for k, v in sorted(per_class.items())},
        "timings_ms_this_machine": timing,
        "notifications": dict(notif),
        "suppression_reasons": dict(reasons),
        "mock_messages_sent": len(mock.sent),
        "database": str(db_path.relative_to(config.PROJECT_ROOT)) if db_path.is_relative_to(config.PROJECT_ROOT) else str(db_path),
        "database_rows_total": db_count,
        "hard_cases": hard,
        "threshold": analyzer.threshold,
        "threshold_calibrated": analyzer.threshold_calibrated,
        "threshold_source": analyzer.threshold_source,
        "model_version": analyzer.classifier.model_version,
        "inference_backend": analyzer.classifier.backend,
        "runtime_s": round(time.time() - t_start, 1),
        "status": "PASS" if (results and not unhandled) else "FAIL",
    }
    reports = config.path("reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "simulation_report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_md(summary, reports / "simulation_report.md")
    print(json.dumps({k: summary[k] for k in ("status", "images", "analysed", "unhandled_errors", "accuracy_all_labelled",
                                              "accuracy_confident_only", "uncertain", "severity_available",
                                              "notifications", "runtime_s")}, indent=2))
    for h in hard:
        print(f"  hard case {h['case']:<18} -> {h.get('status')} {h.get('reason') or h.get('message') or ''} {h.get('warnings', '')}")
    sys.exit(0 if summary["status"] == "PASS" else 1)


def write_md(s, out: Path):
    L = ["# Simulation report\n",
         f"Status: **{s['status']}** - {s['analysed']}/{s['images']} images analysed through the complete pipeline "
         f"(no webcam), unhandled errors: {s['unhandled_errors']}. Runtime {s['runtime_s']} s.\n",
         f"- Input: `{s['input']}`; model `{s['model_version']}` via `{s['inference_backend']}`",
         f"- Confidence threshold: {s['threshold']} ({'selected on validation data' if s['threshold_calibrated'] else 'set MANUALLY, not calibrated' if s.get('threshold_source') == 'manual' else 'NOT calibrated - fallback'})",
         f"- Accuracy (all labelled images, top-1 regardless of uncertainty): {s['accuracy_all_labelled']}",
         f"- Accuracy of confident (accepted) diagnoses: {s['accuracy_confident_only']}",
         f"- Uncertain / rejected: {s['uncertain']} ({s['uncertain_rate']:.1%})",
         f"- Grad-CAM explanations generated: {s['explanations_generated']}",
         f"- Affected-area estimate available: {s['severity_available']}",
         f"- SQLite: `{s['database']}` now holds {s['database_rows_total']} scans",
         f"- Mock notifications: {s['notifications']}; suppression reasons: {s['suppression_reasons']}\n",
         "## Per class (true label)\n",
         "| class | n | correct | uncertain | severity available | median affected % |", "|---|---:|---:|---:|---:|---:|"]
    for c, v in s["per_class"].items():
        L.append(f"| {c} | {v['n']} | {v['correct']} | {v['uncertain']} | {v['severity_available']} | {v['median_affected_pct'] if v['median_affected_pct'] is not None else 'n/a'} |")
    L += ["\n## Timings on this machine (ms) - NOT Raspberry Pi numbers\n", "| stage | mean | median | min | max |", "|---|---:|---:|---:|---:|"]
    for k, v in s["timings_ms_this_machine"].items():
        L.append(f"| {k} | {v['mean']} | {v['median']} | {v['min']} | {v['max']} |")
    L += ["\n## Synthetic hard cases (robustness / error handling)\n", "| case | expected | outcome | detail |", "|---|---|---|---|"]
    for h in s["hard_cases"]:
        detail = h.get("reason") or h.get("message") or ""
        if h.get("warnings"):
            detail += f" warnings={h['warnings']}"
        if h.get("predicted"):
            detail += f" (top class {h['predicted']} {h['confidence']})"
        L.append(f"| {h['case']} | {h['expected']} | {h['status']} | {detail} |")
    if s["input_errors"]:
        L += ["\n## Input errors\n"] + [f"- `{e['file']}`: {e['error']} ({'handled' if e['handled'] else 'UNHANDLED'})" for e in s["input_errors"]]
    L.append("\nAffected-area values are image-processing estimates without ground truth; grades are prototype thresholds (not validated).")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
