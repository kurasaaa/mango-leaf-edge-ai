# Simulation report

Status: **PASS** - 24/24 images analysed through the complete pipeline (no webcam), unhandled errors: 0. Runtime 3.5 s.

- Input: `data/samples`; model `mobilenetv2-20260930-4b376703` via `ai_edge_litert`
- Confidence threshold: 0.9 (set MANUALLY, not calibrated)
- Accuracy (all labelled images, top-1 regardless of uncertainty): 1.0
- Accuracy of confident (accepted) diagnoses: 1.0
- Uncertain / rejected: 0 (0.0%)
- Grad-CAM explanations generated: 24
- Affected-area estimate available: 21
- SQLite: `data/simulation.db` now holds 58 scans
- Mock notifications: {'sent': 12, 'suppressed': 12}; suppression reasons: {'unchanged state (Anthracnose, severity High)': 2, 'unchanged state (Cutting Weevil, severity n/a)': 2, 'unchanged state (Die Back, severity High)': 2, 'unchanged state (Gall Midge, severity n/a)': 2, 'healthy result': 3, 'unchanged state (Sooty Mould, severity High)': 1}

## Per class (true label)

| class | n | correct | uncertain | severity available | median affected % |
|---|---:|---:|---:|---:|---:|
| Anthracnose | 3 | 3 | 0 | 3 | 99.8 |
| Bacterial Canker | 3 | 3 | 0 | 3 | 6.3 |
| Cutting Weevil | 3 | 3 | 0 | 0 | n/a |
| Die Back | 3 | 3 | 0 | 3 | 100.0 |
| Gall Midge | 3 | 3 | 0 | 3 | 5.2 |
| Healthy | 3 | 3 | 0 | 3 | 0.0 |
| Powdery Mildew | 3 | 3 | 0 | 3 | 11.0 |
| Sooty Mould | 3 | 3 | 0 | 3 | 45.3 |

## Timings on this machine (ms) - NOT Raspberry Pi numbers

| stage | mean | median | min | max |
|---|---:|---:|---:|---:|
| preprocess_ms | 2.28 | 2.29 | 2.01 | 2.64 |
| inference_ms | 32.53 | 32.46 | 32.32 | 34.05 |
| segmentation_ms | 35.09 | 23.61 | 18.66 | 283.08 |
| quality_ms | 4.22 | 4.16 | 3.85 | 5.22 |
| severity_ms | 2.81 | 3.08 | 0.03 | 3.84 |
| explanation_ms | 6.07 | 5.37 | 4.83 | 8.89 |
| save_ms | 8.56 | 8.52 | 6.72 | 10.52 |
| total_ms | 93.44 | 81.83 | 71.32 | 343.87 |

## Synthetic hard cases (robustness / error handling)

| case | expected | outcome | detail |
|---|---|---|---|
| blank_white.jpg | no leaf -> uncertain | uncertain | no leaf detected warnings=['severe_blur', 'no_leaf'] (top class Cutting Weevil 0.3698) |
| random_noise.jpg | no leaf / uncertain | uncertain | no leaf detected warnings=['no_leaf'] (top class Bacterial Canker 0.4486) |
| too_dark.jpg | too dark warning | uncertain | no leaf detected warnings=['too_dark', 'severe_blur', 'no_leaf'] (top class Anthracnose 0.9595) |
| heavy_blur.jpg | blur warning | uncertain | image severely blurred warnings=['severe_blur'] (top class Anthracnose 0.9854) |
| two_leaves.jpg | multiple leaves warning | uncertain | more than one leaf/object in the capture area warnings=['multiple_leaves'] (top class Anthracnose 1.0) |
| corrupt.jpg | error handled (unreadable) | error-handled | Image could not be decoded (corrupt or unsupported): corrupt.jpg |
| notes.txt | error handled (unsupported format) | error-handled | Unsupported image format '.txt'. Supported: ['.bmp', '.jpeg', '.jpg', '.png', '.webp'] |

Affected-area values are image-processing estimates without ground truth; grades are prototype thresholds (not validated).
