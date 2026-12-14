# Final System Check

Generated 2026-10-02 03:45 on `kurasa` (Windows-10-10.0.26200-SP0, Python 3.11.9) by `tools/generate_report.py` from the saved artifacts.

| Component | Status | Evidence |
|---|---|---|
| Dataset audit | **COMPLETED** | 4000 images, 8 classes, 0 corrupt, 21 exact-duplicate groups, 2955 leakage groups |
| Leakage check / reproducible split | **PASS** | train/val/test = 2798/601/601, seed 42, 0 groups shared between splits |
| Model training (MobileNetV2 transfer learning) | **COMPLETED** | mobilenetv2-20260930-4b376703; 15+18 epochs; 32 min on AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD (Windows), CPU only |
| Evaluation (Keras, test split) | **COMPLETED** | accuracy 0.9967, macro-F1 0.9967, n=601 |
| TFLite conversion + inference | **PASS** | deployed float16 (4.5 MB): accuracy 0.9967, macro-F1 0.9967, agreement with Keras 1.0000 |
| Confidence threshold (from validation) | **SELECTED** | 0.9913; test coverage 0.952, accuracy of accepted 1.0000 |
| Confidence threshold IN USE | **MANUAL OVERRIDE** | 0.9 set by the user (not calibrated on webcam data); effect on dataset images documented in config/config.yaml |
| Leaf segmentation on test images | **WORKS (see limits)** | 599/601 returned a leaf mask, 2 explicit failures; mask quality visually spot-checked (`segmentation/test_overlays.jpg`), no pixel ground truth; Healthy baseline median 0.1% affected |
| Severity (affected-area) estimation | **PROTOTYPE** | numeric estimate available; grades are prototype thresholds, NOT validated (no ground truth) |
| Smoke test | **PASS** | 29.2 s |
| Simulation (full pipeline, no webcam) | **PASS** | 601 images, unhandled errors 0, uncertain 41, notifications {'sent': 121, 'suppressed': 480} |
| Unit/integration tests (pytest) | **PASS** | 66 passed, 0 failed, 0 errors, 0 skipped |
| Tests in a clean env with ONLY requirements-pi.txt (no TensorFlow) — on this laptop | **PASS** | 57 passed, 2 skipped (Keras-only verification tests), 0 failed |
| Dashboard (real server over HTTP, simulated camera) | **PASS** | 29/29 checks |
| Physical USB webcam capture (on the Pi) | **PASS** | Raspberry Pi 4 Model B Rev 1.5 (2026-10-02T03:45:01): USB webcam index 0, live snapshot through the running dashboard (camera held by the server) |
| Dashboard on the Pi (real webcam, HTTP) | **PASS** | 7/7 routes |
| Pi power / throttling | **OK** | 0x0 no flags |
| Classification of REAL mango leaves through the webcam | **PRELIMINARY OBSERVATION ONLY** | 3 captures of one mango leaf that LOOKS healthy (green, no visible lesions) on white paper; NOT expert-confirmed: predicted {'Healthy': 3}, confidence 0.9998-0.9999 (median 0.9998) vs threshold 0.9 -> 0/3 UNCERTAIN (threshold 0.90 (manual) + camera captures classified on a square leaf crop; earlier run with threshold 0.9913, whole capture area: 10/10 UNCERTAIN). Not an accuracy measurement (webcam_observations.json) |
| Unit/integration tests ON the Raspberry Pi | **PASS** | 63 passed, 0 failed, 0 errors, 3 skipped (Keras-only/dataset tests) |
| Simulation ON the Raspberry Pi | **PASS** | 24 images, unhandled errors 0, uncertain 0 |
| Raspberry Pi benchmark | **MEASURED** | Raspberry Pi 4 Model B Rev 1.5: inference median 33.11 ms, total median 66.93 ms |
| Benchmark on development machine | **MEASURED** | AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD (Windows): inference median 5.31 ms, total median 14.65 ms (NOT Pi numbers) |
| Notifications (Telegram) | **OPTIONAL — logic tested with mock; real Telegram NOT TESTED** | no credentials configured; the system runs without them |

## Model results (held-out test split)

Accuracy **0.9967**, macro precision 0.9967, macro recall 0.9967, macro F1 **0.9967**, top-2 accuracy 1.0000, errors 2 / 601.

| class | precision | recall | F1 | support |
|---|---:|---:|---:|---:|
| Anthracnose | 0.9868 | 1.0000 | 0.9934 | 75 |
| Bacterial Canker | 1.0000 | 1.0000 | 1.0000 | 75 |
| Cutting Weevil | 1.0000 | 1.0000 | 1.0000 | 76 |
| Die Back | 1.0000 | 1.0000 | 1.0000 | 75 |
| Gall Midge | 0.9867 | 0.9867 | 0.9867 | 75 |
| Healthy | 1.0000 | 1.0000 | 1.0000 | 75 |
| Powdery Mildew | 1.0000 | 1.0000 | 1.0000 | 75 |
| Sooty Mould | 1.0000 | 0.9867 | 0.9933 | 75 |

Figures: `confusion_matrix.png`, `training_curves.png`, `misclassified_test.jpg`, `threshold_analysis.png`.

## TFLite


Test images: 601. Deployed: **float16** -> `models/tflite/mango_leaf_mobilenetv2.tflite`.

Latency below was measured on the development machine (AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD (Windows) - NOT a Raspberry Pi), single image, 4 threads. Raspberry Pi latency must be measured with `tools/benchmark.py` on the Pi.

| variant | size (MB) | accuracy | macro F1 | agreement with Keras | max abs prob. diff | mean latency (ms) | median | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| keras | 24.48 | 0.9967 | 0.9967 | 1.0000 | 0.0000 | - | - | - |
| float32 | 8.93 | 0.9967 | 0.9967 | 1.0000 | 0.0000 | 4.8 | 4.7 | 5.6 |
| float16 | 4.53 | 0.9967 | 0.9967 | 1.0000 | 0.0242 | 4.9 | 4.8 | 5.6 |
| int8 | 2.74 | 0.9967 | 0.9967 | 1.0000 | 0.3372 | 2.7 | 2.6 | 3.4 |

The `.keras` file size includes optimizer-free weights and the graph; it is not a deployment format.


## Simulation hard cases

| case | outcome | detail |
|---|---|---|
| blank_white.jpg | uncertain | no leaf detected ['severe_blur', 'no_leaf'] |
| random_noise.jpg | uncertain | no leaf detected ['no_leaf'] |
| too_dark.jpg | uncertain | no leaf detected ['too_dark', 'severe_blur', 'no_leaf'] |
| heavy_blur.jpg | uncertain | image severely blurred ['severe_blur'] |
| two_leaves.jpg | uncertain | more than one leaf/object in the capture area ['multiple_leaves'] |
| corrupt.jpg | error-handled | Image could not be decoded (corrupt or unsupported): corrupt.jpg  |
| notes.txt | error-handled | Unsupported image format '.txt'. Supported: ['.bmp', '.jpeg', '.jpg', '.png', '.webp']  |

## Known issues and limitations

- The dataset (MangoLeafBD-style, 8 classes x 500) was captured per class in separate sessions/dates with different backgrounds; the CNN may exploit background/session cues. Test accuracy is therefore an optimistic, in-distribution estimate; webcam performance is unknown until measured.
- Many dataset images are near-duplicates (burst shots, copies). They were grouped so no group spans two splits, but visually similar different leaves of the same session can still appear in train and test.
- Affected-area % is a colour-rule estimate of visible discolouration with no ground truth; its agreement with expert assessment is unknown. Cast shadows can be included in the leaf mask; pale midribs and yellowing count as affected.
- Severity grade bands (Low <= 10.0%, Moderate <= 25.0%, High <= 100.0%) are prototype operational thresholds, NOT validated.
- Cutting Weevil: affected area not reported (damage is tissue removal). Gall Midge: experimental, not graded.
- Grad-CAM (computed on-device from TFLite features) shows CNN evidence, not lesions.
- Softmax confidence is not calibrated; the rejection threshold was chosen on in-distribution validation data.
- No environmental data is used (by design).
- Two leaves/objects in the capture area make the result UNCERTAIN and the affected area unavailable; the same gate also fires on 3/601 single-leaf validation images (curled/fragmented leaves), which then need a recapture.
- Quality gates (brightness, glare, blur, leaf detection) are heuristics tuned on dataset images, not validated on webcam captures.

## Remaining manual steps (require physical hardware)

- [ ] Build the lighting/capture stand; record camera-to-leaf distance, lighting and background.
- [ ] Collect LABELLED webcam captures (several leaves per class, one leaf per image, paper covering the whole guide): the first real healthy leaf was recognised but always below the in-distribution threshold, so the threshold must be re-selected on webcam data (`python tools/simulate.py --input <folder of class subfolders>`).
- [ ] Optional: collect manual affected-area measurements to validate the severity estimate.
- [ ] Optional: create a Telegram bot and put its token/chat id into `.env`.
