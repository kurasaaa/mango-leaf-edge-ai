"""Assemble reports/final_system_check.md from the artifacts actually produced by the tools.

    python -m pytest --junitxml=reports/pytest_junit.xml   (first)
    python tools/generate_report.py

A section whose artifact is missing is reported as NOT RUN / NOT TESTED - never as PASS.
"""
from __future__ import annotations

import json
import platform
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
NOT_TESTED_PI = "NOT TESTED — Raspberry Pi/webcam unavailable in current environment."


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _grades():
    import yaml
    with open(ROOT / "config" / "severity_thresholds.yaml", encoding="utf-8-sig") as fh:
        return yaml.safe_load(fh)["grades"]


def main():
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles may not be UTF-8
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    L = []
    a = L.append
    a("# Final System Check\n")
    a(f"Generated {datetime.now():%Y-%m-%d %H:%M} on `{platform.node()}` ({platform.platform()}, Python "
      f"{platform.python_version()}) by `tools/generate_report.py` from the saved artifacts.\n")
    rows = []

    audit = load(R / "audit" / "audit_summary.json")
    split = load(ROOT / "data" / "splits" / "split_summary.json")
    rows.append(("Dataset audit", audit["status"] if audit else "NOT RUN",
                 f"{audit['total_images']} images, {len(audit['classes'])} classes, {len(audit['corrupt'])} corrupt, "
                 f"{audit['exact_duplicate_groups']} exact-duplicate groups, {audit['grouping']['n_groups']} leakage groups"
                 if audit else ""))
    rows.append(("Leakage check / reproducible split", "PASS" if split and split.get("leaking_groups") == 0 else "NOT RUN",
                 f"train/val/test = {split['totals']['train']}/{split['totals']['val']}/{split['totals']['test']}, seed "
                 f"{split['seed']}, 0 groups shared between splits" if split else ""))
    info = load(ROOT / "models" / "model_info.json")
    rows.append(("Model training (MobileNetV2 transfer learning)", "COMPLETED" if info and not info.get("smoke") else "NOT RUN",
                 f"{info['model_version']}; {info['epochs_phase_a']}+{info['epochs_phase_b']} epochs; "
                 f"{info['train_seconds'] / 60:.0f} min on {info['hardware']}" if info else ""))
    m = load(R / "metrics.json")
    rows.append(("Evaluation (Keras, test split)", "COMPLETED" if m else "NOT RUN",
                 f"accuracy {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}, n={m['n']}" if m else ""))
    tfl = load(R / "tflite_comparison.json")
    if tfl:
        d = tfl["variants"][tfl["deployed_variant"]]
        rows.append(("TFLite conversion + inference", "PASS",
                     f"deployed {tfl['deployed_variant']} ({d['size_mb']:.1f} MB): accuracy {d['accuracy']:.4f}, "
                     f"macro-F1 {d['macro_f1']:.4f}, agreement with Keras {d['agreement_with_keras']:.4f}"))
    else:
        rows.append(("TFLite conversion + inference", "NOT RUN", ""))
    thr = load(R / "threshold_analysis.json")
    rows.append(("Confidence threshold (from validation)", "SELECTED" if thr else "NOT RUN",
                 f"{thr['threshold']:.4f}; test coverage {thr['test_at_threshold']['coverage']:.3f}, accuracy of accepted "
                 f"{thr['test_at_threshold']['selective_accuracy']:.4f}" if thr else ""))
    icfg = config.get_config()["inference"]
    if icfg.get("confidence_threshold_source") == "manual":
        rows.append(("Confidence threshold IN USE", "MANUAL OVERRIDE",
                     f"{icfg['confidence_threshold']} set by the user (not calibrated on webcam data); effect on dataset "
                     "images documented in config/config.yaml"))
    seg = load(R / "segmentation" / "test_stats.json")
    if seg:
        n = sum(v["n"] for v in seg.values())
        f = sum(v["segmentation_failures"] for v in seg.values())
        rows.append(("Leaf segmentation on test images", "WORKS (see limits)",
                     f"{n - f}/{n} returned a leaf mask, {f} explicit failures; mask quality visually spot-checked "
                     f"(`segmentation/test_overlays.jpg`), no pixel ground truth; Healthy baseline median "
                     f"{seg.get('Healthy', {}).get('affected_pct_median')}% affected"))
    else:
        rows.append(("Leaf segmentation on test images", "NOT RUN", ""))
    rows.append(("Severity (affected-area) estimation", "PROTOTYPE" if seg else "NOT RUN",
                 "numeric estimate available; grades are prototype thresholds, NOT validated (no ground truth)"))
    smoke = load(R / "smoke_test.json")
    rows.append(("Smoke test", smoke["status"] if smoke else "NOT RUN", f"{smoke['seconds']} s" if smoke else ""))
    sim = load(R / "simulation_report.json")
    rows.append(("Simulation (full pipeline, no webcam)", sim["status"] if sim else "NOT RUN",
                 f"{sim['analysed']} images, unhandled errors {sim['unhandled_errors']}, uncertain {sim['uncertain']}, "
                 f"notifications {sim['notifications']}" if sim else ""))
    junit = R / "pytest_junit.xml"
    if junit.is_file():
        root = ET.parse(junit).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        t, fl, er, sk = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
        rows.append(("Unit/integration tests (pytest)", "PASS" if fl == er == 0 else "FAIL",
                     f"{t - fl - er - sk} passed, {fl} failed, {er} errors, {sk} skipped"))
    else:
        rows.append(("Unit/integration tests (pytest)", "NOT RUN", ""))
    pij = R / "pytest_junit_pi_requirements_env.xml"
    if pij.is_file():
        root = ET.parse(pij).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        t, fl, er, sk = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
        rows.append(("Tests in a clean env with ONLY requirements-pi.txt (no TensorFlow) — on this laptop",
                     "PASS" if fl == er == 0 else "FAIL",
                     f"{t - fl - er - sk} passed, {sk} skipped (Keras-only verification tests), {fl} failed"))
    dash = load(R / "dashboard_check.json")
    rows.append(("Dashboard (real server over HTTP, simulated camera)", dash["status"] if dash else "NOT RUN",
                 f"{sum(c['result'] == 'PASS' for c in dash['checks'])}/{len(dash['checks'])} checks" if dash else ""))
    # Every saved Pi check (pi_check.json, pi_check_<date>.json); the newest one is the current state of the device.
    pichecks = sorted((d for d in (load(p) for p in R.glob("pi_check*.json"))
                       if d and d.get("is_raspberry_pi") and "timestamp" in d and "power" in d),
                      key=lambda d: d["timestamp"])
    pic = pichecks[-1] if pichecks else None
    if pic:
        c = pic["camera"]
        detail = f"{pic['device']} ({pic['timestamp']}): {c.get('source')}, {c['method']}"
        if c["status"] != "PASS":
            last_pass = next((d for d in reversed(pichecks) if d["camera"]["status"] == "PASS"), None)
            detail += f"; error: {c.get('error', '')}" if c.get("error") else ""
            if last_pass:
                detail += f" (last PASS: {last_pass['timestamp']})"
        rows.append(("Physical USB webcam capture (on the Pi)", c["status"], detail))
        d = pic["dashboard"]
        rows.append(("Dashboard on the Pi (real webcam, HTTP)", d["status"] if d.get("running") else "NOT TESTED",
                     f"{sum(x['result'] == 'PASS' for x in d['checks'])}/{len(d['checks'])} routes" if d.get("running") else "server not running"))
        p = pic["power"]
        if p.get("available"):
            rows.append(("Pi power / throttling", "OK" if p["ok"] else "WARNING",
                         f"{p['throttled_hex']} {', '.join(p['flags']) or 'no flags'}"))
        wo = load(R / "webcam_observations.json")
        if wo:
            rows.append(("Classification of REAL mango leaves through the webcam", "PRELIMINARY OBSERVATION ONLY",
                         f"{wo['n']} captures of {wo['subject']}: predicted {wo['predicted']}, confidence "
                         f"{wo['confidence_min']}-{wo['confidence_max']} (median {wo['confidence_median']}) vs threshold "
                         f"{wo['threshold']} -> {wo['uncertain']}/{wo['n']} UNCERTAIN"
                         + (f" ({wo['pipeline']}; earlier run with {wo['earlier_run']['pipeline']}: "
                            f"{wo['earlier_run']['uncertain']}/{wo['earlier_run']['n']} UNCERTAIN)" if wo.get("earlier_run") else "")
                         + ". Not an accuracy measurement (webcam_observations.json)"))
        else:
            rows.append(("Classification of REAL mango leaves through the webcam", "NOT TESTED",
                         "capture pipeline verified, but no mango leaf was imaged yet; webcam accuracy/domain shift unknown"))
    else:
        rows.append(("Physical USB webcam capture", "NOT TESTED", NOT_TESTED_PI))
    pjx = R / "pytest_junit_pi.xml"
    if pjx.is_file():
        root = ET.parse(pjx).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        t, fl, er, sk = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
        rows.append(("Unit/integration tests ON the Raspberry Pi", "PASS" if fl == er == 0 else "FAIL",
                     f"{t - fl - er - sk} passed, {fl} failed, {er} errors, {sk} skipped (Keras-only/dataset tests)"))
    simpi = load(R / "simulation_report_pi.json")
    if simpi:
        rows.append(("Simulation ON the Raspberry Pi", simpi["status"],
                     f"{simpi['analysed']} images, unhandled errors {simpi['unhandled_errors']}, uncertain {simpi['uncertain']}"))
    # Oldest -> newest by file time (the JSON has no timestamp), so [-1] is the latest run.
    benches = [load(p) for p in sorted(R.glob("benchmark_*.json"), key=lambda p: p.stat().st_mtime)]
    pi = [b for b in benches if b and b.get("is_raspberry_pi")]
    dev = [b for b in benches if b and not b.get("is_raspberry_pi")]
    if pi:
        b = pi[-1]
        rows.append(("Raspberry Pi benchmark", "MEASURED", f"{b['device']}: inference median {b['stages_ms']['inference']['median']} ms, "
                     f"total median {b['stages_ms']['total']['median']} ms"
                     + ("; under-voltage/throttling flags were set on this boot (see pi_check.md)"
                        if pic and not pic.get("power", {}).get("ok", True) else "")))
    else:
        rows.append(("Raspberry Pi deployment/benchmark", "NOT TESTED", NOT_TESTED_PI))
    if dev:
        b = dev[-1]
        rows.append(("Benchmark on development machine", "MEASURED",
                     f"{b['device']}: inference median {b['stages_ms']['inference']['median']} ms, total median "
                     f"{b['stages_ms']['total']['median']} ms (NOT Pi numbers)"))
    rows.append(("Notifications (Telegram)", "OPTIONAL — logic tested with mock; real Telegram NOT TESTED",
                 "no credentials configured; the system runs without them"))

    a("| Component | Status | Evidence |\n|---|---|---|")
    for c, s, e in rows:
        a(f"| {c} | **{s}** | {e} |")

    if m:
        a("\n## Model results (held-out test split)\n")
        a(f"Accuracy **{m['accuracy']:.4f}**, macro precision {m['macro_precision']:.4f}, macro recall {m['macro_recall']:.4f}, "
          f"macro F1 **{m['macro_f1']:.4f}**, top-2 accuracy {m['top2_accuracy']:.4f}, errors {m['confidence']['n_errors']} / {m['n']}.\n")
        a("| class | precision | recall | F1 | support |\n|---|---:|---:|---:|---:|")
        for c, v in m["per_class"].items():
            a(f"| {c} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['support']} |")
        a("\nFigures: `confusion_matrix.png`, `training_curves.png`, `misclassified_test.jpg`, `threshold_analysis.png`.")
    if tfl:
        a("\n## TFLite\n")
        a((R / "tflite_comparison.md").read_text(encoding="utf-8").split("\n", 1)[1])
    if sim:
        a("\n## Simulation hard cases\n")
        a("| case | outcome | detail |\n|---|---|---|")
        for h in sim["hard_cases"]:
            a(f"| {h['case']} | {h['status']} | {h.get('reason') or h.get('message') or ''} {h.get('warnings') or ''} |")

    a("\n## Known issues and limitations\n")
    for s in [
        "The dataset (MangoLeafBD-style, 8 classes x 500) was captured per class in separate sessions/dates with "
        "different backgrounds; the CNN may exploit background/session cues. Test accuracy is therefore an optimistic, "
        "in-distribution estimate; webcam performance is unknown until measured.",
        "Many dataset images are near-duplicates (burst shots, copies). They were grouped so no group spans two splits, "
        "but visually similar different leaves of the same session can still appear in train and test.",
        "Affected-area % is a colour-rule estimate of visible discolouration with no ground truth; its agreement with expert "
        "assessment is unknown. Cast shadows can be included in the leaf mask; pale midribs and yellowing count as affected.",
        "Severity grade bands (" + ", ".join(f"{g['name']} <= {g['max_percent']}%" for g in _grades())
        + ") are prototype operational thresholds, NOT validated.",
        "Cutting Weevil: affected area not reported (damage is tissue removal). Gall Midge: experimental, not graded.",
        "Grad-CAM (computed on-device from TFLite features) shows CNN evidence, not lesions.",
        "Softmax confidence is not calibrated; the rejection threshold was chosen on in-distribution validation data.",
        "No environmental data is used (by design).",
        "Two leaves/objects in the capture area make the result UNCERTAIN and the affected area unavailable; the same "
        "gate also fires on 3/601 single-leaf validation images (curled/fragmented leaves), which then need a recapture.",
        "Quality gates (brightness, glare, blur, leaf detection) are heuristics tuned on dataset images, not validated on webcam captures.",
    ]:
        a(f"- {s}")
    a("\n## Remaining manual steps (require physical hardware)\n")
    for s in [
        *([] if pic and pic.get("is_raspberry_pi") else [
            "Set up the Raspberry Pi (commands in README section 'Raspberry Pi deployment').",
            "Connect the USB webcam; confirm `ls /dev/video*`; run `python -m src.inference --camera` and the dashboard."]),
        *(["Fix the Pi power supply (under-voltage/throttling recorded) and re-run `tools/benchmark.py` on the Pi."]
          if pic and not pic.get("power", {}).get("ok", True) else []),
        "Build the lighting/capture stand; record camera-to-leaf distance, lighting and background.",
        *([] if pi else ["Run `python tools/benchmark.py` on the Pi and `python tools/generate_report.py` to add Pi numbers here."]),
        "Collect LABELLED webcam captures (several leaves per class, one leaf per image, paper covering the whole guide): "
        "the first real healthy leaf was recognised but always below the in-distribution threshold, so the threshold "
        "must be re-selected on webcam data (`python tools/simulate.py --input <folder of class subfolders>`).",
        "Optional: collect manual affected-area measurements to validate the severity estimate.",
        "Optional: create a Telegram bot and put its token/chat id into `.env`.",
    ]:
        a(f"- [ ] {s}")
    out = R / "final_system_check.md"
    R.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:len(rows) + 6]))
    print(f"\n-> {out}")


if __name__ == "__main__":
    sys.exit(main())
