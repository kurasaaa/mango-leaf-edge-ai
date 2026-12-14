# Mango Leaf Edge-AI Diagnostic System

Edge-based CNN mango leaf disease detection with explainable severity assessment, running on a Raspberry Pi with a USB webcam.

```
USB webcam -> capture guide/ROI -> quality checks -> MobileNetV2 (TFLite) -> confidence / uncertainty rejection
          -> OpenCV leaf segmentation -> visible affected-area % -> prototype severity grade
          -> on-device Grad-CAM -> local web dashboard -> SQLite history -> (optional) notification
```

This is an edge-AI diagnostic prototype, not an agronomically validated diagnostic instrument. The CNN classifies; OpenCV estimates visible discolouration; the dashboard presents results. No LLM is used and no treatment advice is generated.

## 1. Project Overview

A photographed mango leaf is classified into one of 8 classes (Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy, Powdery Mildew, Sooty Mould). For non-healthy leaves the system also estimates the share of visibly affected leaf area, maps it to a Low / Moderate / High grade, and shows a Grad-CAM heat-map of the evidence the CNN used. Everything runs on the Pi, offline, through a Flask dashboard. Scans are stored in SQLite.

Results below come from the saved reports (`reports/final_system_check.md`, `reports/metrics.json`, `reports/tflite_comparison.md`, `reports/threshold_analysis.md`, `reports/benchmark_*.md`, `reports/pi_check.md`).

| | Result | Evidence |
|---|---|---|
| Dataset | 4,000 JPGs, 8 balanced classes x 500, 0 corrupt; 21 byte-identical copies; 1,630 images in 585 near-duplicate groups; group-aware split 2,798 / 601 / 601 | `reports/dataset_audit.md` |
| Keras MobileNetV2, test split | accuracy 0.9967, macro-F1 0.9967, 2 errors / 601 | `reports/metrics.json`, `reports/confusion_matrix.png` |
| Deployed TFLite float16 (4.5 MB), test split | accuracy 0.9967, macro-F1 0.9967, 100 % agreement with Keras | `reports/tflite_comparison.md` |
| Validation-selected confidence threshold | 0.9913; on test: 95.2 % accepted, 100 % of accepted correct, both errors rejected | `reports/threshold_analysis.md` |
| Segmentation / affected area | 599/601 test images segmented (2 explicit failures); Healthy baseline median 0.1 %; no ground truth, so unvalidated | `reports/segmentation/` |
| Simulation | 601 test images + 7 synthetic hard cases, 0 unhandled errors | `reports/simulation_report.md` |
| Tests | 66 pytest passed on the laptop; 57 passed + 2 skipped in a TensorFlow-free environment; 63 passed + 3 skipped on the Pi; dashboard 29/29 HTTP checks | `reports/final_system_check.md` |
| Laptop latency (not Pi) | TFLite inference median 5.31 ms, total median 14.65 ms | `reports/benchmark_kurasa.md` |
| Raspberry Pi 4 Model B Rev 1.5 latency | inference median 33.11 ms, total median 66.93 ms (100 trials, 4 threads); RSS 98.0 MB after model load, 113.6 MB at end | `reports/benchmark_kurasa-pi.md` |
| Pi + USB webcam | live capture through the dashboard PASS, 7/7 routes PASS; power check reported 0x0 (final check) and 0x50000 under-voltage on the earlier 2026-10-01 check | `reports/final_system_check.md`, `reports/pi_check.md` |

The accuracy is an in-distribution figure: each class in the dataset was photographed in separate sessions, so expect lower performance on your own webcam images (see Limitations).

## 2. Engineering Background

- The dataset audit found near-duplicates and per-class capture sessions, so splits are group-aware (duplicates never cross train/val/test) and test accuracy is described as optimistic.
- The deployed model must run on a Raspberry Pi without TensorFlow, so inference and Grad-CAM use the TFLite interpreter (`ai-edge-litert`) and NumPy only.
- The dataset has no severity labels, so the affected-area estimate and the Low/Moderate/High bands are explicitly marked as prototype and not validated (`config/severity_thresholds.yaml`).
- The first real webcam captures of a healthy-looking leaf were all "Healthy" but at 0.93-0.98 confidence, so the operating threshold was manually set to 0.90 (the validation-selected value was 0.9913). This is not calibrated on webcam data (`config/config.yaml`).
- Two leaves in view once produced a confident diagnosis, so `multiple_leaves` now forces UNCERTAIN.

## 3. Components and Hardware

| Part | Purpose | Specs |
|---|---|---|
| Raspberry Pi 4 Model B (Rev 1.5; 8 GB unit used for verification) or Raspberry Pi 5 | runs the whole pipeline and dashboard | 64-bit Raspberry Pi OS (Bookworm / Debian 13 "trixie"); Pi 4 verified with Python 3.13.5, `ai-edge-litert` 2.2.0. Pi 5 is listed as supported but a Pi 5 run is not documented. |
| USB webcam (UVC) | leaf image capture | 640x480 is enough; default request 1280x720 (falls back to nearest mode); generic UVC camera at index 0 used |
| Power supply | Pi power | official 5 V / 3 A supply for Pi 4 (under-voltage was recorded once with a weaker supply) |
| microSD | storage | 16 GB+ |
| Lighting / background | consistent capture | diffuse LED, plain light matte background, fixed camera height of about 25-35 cm (see section 12) |

No sensors, no ESP32, no actuators by design.

## 4. Software and Technologies

| Area | Technology |
|---|---|
| Model | MobileNetV2 (ImageNet) + GAP + Dropout 0.3 + Dense, Keras 3.15.1 / TensorFlow 2.21.0 (training only) |
| Edge inference | TFLite float16, `ai-edge-litert` |
| Image processing | OpenCV (Lab / HSV, Otsu, morphology), NumPy |
| Dashboard | Flask (optional `waitress`), vanilla JS, no CDN |
| Storage | SQLite (`scans`, `notifications`) |
| Notifications | optional Telegram or mock |
| Tests | pytest |
| Languages | Python 3.11 (development), Python 3.13 (Pi), HTML/JS/CSS |

## 5. System Architecture

```mermaid
flowchart LR
    CAM[USB webcam] --> CAP[camera.py: capture + ROI]
    UP[Upload] --> Q
    CAP --> Q[quality.py: dark/bright/glare/blur/leaf count]
    Q --> SEG[segmentation.py: Lab + Otsu leaf mask]
    SEG --> CROP[leaf crop for camera captures]
    CROP --> CNN[inference.py: MobileNetV2 TFLite]
    CNN --> DEC{pipeline.decide: confidence and quality}
    CNN --> CAMX[explainability.py: Grad-CAM]
    SEG --> SEV[severity.py: affected area and grade]
    DEC --> DB[(SQLite scans)]
    SEV --> DB
    CAMX --> DB
    DB --> WEB[Flask dashboard]
    DB --> NOTE[notifications.py: Telegram / mock]
```

## 6. Working Principle

1. The dashboard shows the live webcam feed with a guide rectangle (`inference.roi = [0.15, 0.05, 0.70, 0.90]`).
2. The user captures (or uploads) one leaf; the ROI is cropped.
3. Quality gates compute brightness, glare, blur (Laplacian variance) and leaf count.
4. The leaf is segmented (background colour from the border, Lab distance, Otsu, morphology, component scoring).
5. For webcam captures a square crop around the leaf (margin 0.12) is classified; uploads use the whole image.
6. MobileNetV2 (224x224) returns class probabilities and last-conv feature maps (the deployed TFLite has two outputs).
7. A result is UNCERTAIN if confidence is below the threshold, or the quality codes `no_leaf`, `severe_blur` or `multiple_leaves` are present.
8. For confident non-healthy results the affected-area percentage and prototype grade are computed.
9. Grad-CAM is computed from the feature maps and the classifier weights (`models/tflite/cam_weights.npz`).
10. The result is saved to SQLite, shown in the dashboard and optionally sent as a notification (only on a state change).

## 7. Circuit Connections and Pin Configuration

Not applicable. The only hardware interface is the USB webcam, selected by `CAMERA_INDEX` (`/dev/video0` is index 0). No GPIO is used.

## 8. Control Logic and Algorithms

Values are from `config/config.yaml` and `config/severity_thresholds.yaml`.

**Training:** batch 32; phase A frozen backbone, up to 15 epochs, lr 1e-3; phase B fine-tune layers >= 100 at lr 1e-5 (BatchNorm frozen), up to 20 epochs; EarlyStopping patience 5, ReduceLROnPlateau patience 2. Augmentation: flips, rotation 0.05 (about 18 degrees), translation 0.08, zoom 0.10, brightness/contrast 0.10. Class weights only if the max/min class ratio exceeds 1.5. The recorded run was 15 + 18 epochs (32 min, CPU).

**Threshold rule:** 5 % quantile of the confidence of correctly classified validation images (0.9913). Operating value in use: `confidence_threshold: 0.90` (manual). Effect of 0.90 on dataset images: validation coverage 0.975, accuracy of accepted 0.9983; test coverage 0.988, accuracy of accepted 0.9983.

**Quality gates:** brightness 50-235, saturated fraction <= 0.25, blur variance >= 25 (warning) and < 10 (`severe_blur`, forces UNCERTAIN), leaf fraction 0.03-0.95, at most 1 significant component.

**Affected area** (HSV, inside the leaf mask, rim eroded by 3 px, glare excluded):

```yaml
healthy_hue_min: 28   healthy_hue_max: 95
healthy_sat_min: 45   healthy_val_min: 40
glare_val_min: 235    glare_sat_max: 40
# affected_area_percent = affected pixels / leaf pixels x 100
grades: Low <= 10 %, Moderate <= 25 %, High <= 100 %   # prototype, validated: false
```

Applicability per class: supported (Anthracnose, Bacterial Canker, Die Back, Powdery Mildew, Sooty Mould), experimental and not graded (Gall Midge), not supported (Cutting Weevil), baseline (Healthy).

**TFLite variants** (test split): float32 8.93 MB, float16 4.53 MB, int8 2.74 MB, all with accuracy 0.9967. float16 is deployed; int8 shifted probabilities by up to 0.3372 (max abs prob. diff) and was not used.

**Notifications:** sent only when disease or severity changes versus the previous alert; repeats are suppressed; every decision is stored in the `notifications` table.

## 9. Installation and Setup

Development machine (Python 3.11):

```bash
pip install -r requirements.txt
cp .env.example .env
```

Raspberry Pi (no TensorFlow):

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip libgl1 v4l-utils
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements-pi.txt
cp .env.example .env            # set CAMERA_INDEX if needed
python -m src.inference --camera   # one webcam frame -> JSON
python -m src.app                  # dashboard on port 5000
```

Open `http://raspberrypi.local:5000` (or `http://<PI-IP>:5000`) from a phone or laptop on the same network. `CAMERA_SOURCE=sim:data/samples python -m src.app` uses a simulated camera.

Optional systemd autostart (`/etc/systemd/system/mango-leaf.service`):

```ini
[Unit]
Description=Mango Leaf Diagnostics dashboard
After=network-online.target
Wants=network-online.target
[Service]
User=pi
WorkingDirectory=/home/pi/mango-leaf
ExecStart=/home/pi/mango-leaf/.venv/bin/python -m src.app
Restart=always
RestartSec=3
[Install]
WantedBy=multi-user.target
```

Notifications are optional: set `NOTIFICATIONS_ENABLED=true`, `NOTIFICATION_BACKEND=telegram`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` in `.env`. Never commit `.env`.

Webcam notes: most USB webcams are fixed-focus, so keep the leaf at least about 25-30 cm away. Fixed exposure can be set through `inference.camera_controls` (list controls with `v4l2-ctl -d /dev/video0 -l`).

### Dataset, models and retraining

The dataset (`dataset/paho leabes/<class>/*.jpg`, 4,000 images) is not in this repository; set `paths.dataset_dir` in `config/config.yaml` to your copy. The class is the parent folder name. The Keras checkpoints (about 24 MB each) are not committed either. The deployed TFLite models are committed in `models/tflite/` so the dashboard and inference run without retraining.

```bash
python tools/audit_dataset.py            # dataset audit -> reports/dataset_audit.md
python -m src.dataset --make-splits      # data/splits/{train,val,test}.csv (images are not copied)
python -m src.train                      # -> models/keras/*, models/model_info.json
python -m src.evaluate                   # test-split metrics
python -m src.convert_tflite             # float32 / float16 / int8 + comparison
python -m src.evaluate --select-threshold   # overwrites the threshold in config.yaml
```

`data/samples/` (24 held-out test images used by `tools/simulate.py` and the simulated camera) is not committed; create it from your dataset copy with `tools/make_samples.py`.

## 10. Testing and Validation

```bash
python -m pytest -q                  # 66 passed in the last laptop run
python tools/smoke_test.py           # tiny-subset train -> evaluate -> convert -> infer -> severity -> DB (needs the dataset)
python tools/dashboard_check.py      # real server over HTTP
python tools/simulate.py             # full pipeline without a webcam (needs data/samples or --input)
python tools/benchmark.py --trials 100 --threads 4
python tools/pi_check.py             # on the Pi: webcam, dashboard, power/throttling
```

Measured results (laptop and Pi) are listed in section 1. Distinctions kept from `reports/final_system_check.md`:

- Measured on a Raspberry Pi 4: benchmark, pytest (63 passed, 3 skipped), simulation of 24 images (0 unhandled errors), dashboard routes (7/7), webcam capture.
- Real webcam classification is preliminary only: 3 captures of one leaf that looks healthy, all predicted Healthy at confidence 0.9998-0.9999; not expert-confirmed.
- Real Telegram delivery: not tested (logic tested with a mock).
- Severity estimate: no ground truth, so agreement with expert assessment is unknown.

## 11. Limitations and Future Improvements

- Dataset is not field data: classes were photographed in separate sessions, so the CNN may use session cues; webcam accuracy is unknown until measured.
- Confidence is not a calibrated probability; the operating threshold (0.90) was not calibrated on webcam data.
- Affected area counts any non-healthy-green pixel (also pale midribs, yellowing, shadows); grade bands are prototype values.
- Cutting Weevil damage (removed tissue) is not measurable by colour; Gall Midge is experimental.
- Grad-CAM shows model evidence, not lesion location.
- Quality gates are heuristics tuned on dataset images; `multiple_leaves` fires on 3/601 single-leaf validation images.
- Controlled indoor lighting only; no environmental data.

Planned (from `reports/final_system_check.md`): collect labelled webcam captures and re-select the threshold, build and document the lighting stand, validate severity against manual measurements, optionally test real Telegram notifications.

## 12. Repository Structure

```
config/            config.yaml, severity_thresholds.yaml
data/splits/       train/val/test manifests (CSV) + split_summary.json
models/            labels.json, model_info.json, keras/class_mapping.json + training_history.json,
                   tflite/ (mango_leaf_mobilenetv2.tflite deployed, float32, int8, cam_weights.npz)
src/               config, dataset, model, train, evaluate, convert_tflite, inference, camera, imaging, quality,
                   segmentation, severity, explainability, pipeline, database, notifications, logging_setup, app
web/               templates/, static/ (dashboard)
tools/             audit_dataset, make_samples, segmentation_review, smoke_test, simulate, benchmark,
                   dashboard_check, pi_check, generate_report, restart_dashboard.sh
tests/             pytest suite
reports/           generated evidence (audit, metrics, figures, simulation, Pi checks, final_system_check.md)
.env.example, requirements.txt, requirements-pi.txt
```
