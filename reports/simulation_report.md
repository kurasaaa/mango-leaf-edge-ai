# Simulation report

Status: **PASS** - 601/601 images analysed through the complete pipeline (no webcam), unhandled errors: 0. Runtime 25.8 s.

- Input: `test`; model `mobilenetv2-20260930-4b376703` via `ai_edge_litert`
- Confidence threshold: 0.9913 (selected on validation data)
- Accuracy (all labelled images, top-1 regardless of uncertainty): 0.9967
- Accuracy of confident (accepted) diagnoses: 1.0
- Uncertain / rejected: 41 (6.8%)
- Grad-CAM explanations generated: 601
- Affected-area estimate available: 521
- SQLite: `data\simulation.db` now holds 606 scans
- Mock notifications: {'sent': 121, 'suppressed': 480}; suppression reasons: {'unchanged state (Anthracnose, severity High)': 32, 'unchanged state (Anthracnose, severity Low)': 15, 'uncertain diagnosis': 41, 'unchanged state (Anthracnose, severity Moderate)': 5, 'unchanged state (Bacterial Canker, severity Low)': 8, 'unchanged state (Bacterial Canker, severity Moderate)': 30, 'unchanged state (Bacterial Canker, severity High)': 6, 'unchanged state (Cutting Weevil, severity n/a)': 67, 'unchanged state (Die Back, severity High)': 69, 'unchanged state (Gall Midge, severity n/a)': 67, 'healthy result': 74, 'unchanged state (Powdery Mildew, severity Moderate)': 3, 'unchanged state (Powdery Mildew, severity High)': 18, 'unchanged state (Powdery Mildew, severity Low)': 10, 'unchanged state (Sooty Mould, severity High)': 15, 'unchanged state (Sooty Mould, severity Low)': 3, 'unchanged state (Sooty Mould, severity Moderate)': 17}

## Per class (true label)

| class | n | correct | uncertain | severity available | median affected % |
|---|---:|---:|---:|---:|---:|
| Anthracnose | 75 | 75 | 8 | 74 | 33.6 |
| Bacterial Canker | 75 | 75 | 2 | 73 | 16.9 |
| Cutting Weevil | 76 | 76 | 8 | 4 | 76.1 |
| Die Back | 75 | 75 | 5 | 70 | 100.0 |
| Gall Midge | 75 | 74 | 7 | 75 | 11.9 |
| Healthy | 75 | 75 | 1 | 75 | 0.1 |
| Powdery Mildew | 75 | 75 | 4 | 75 | 15.6 |
| Sooty Mould | 75 | 74 | 6 | 75 | 17.0 |

## Timings on this machine (ms) - NOT Raspberry Pi numbers

| stage | mean | median | min | max |
|---|---:|---:|---:|---:|
| preprocess_ms | 0.65 | 0.64 | 0.15 | 1.39 |
| inference_ms | 6.08 | 6.04 | 4.57 | 9.19 |
| segmentation_ms | 7.77 | 7.26 | 4.91 | 116.25 |
| quality_ms | 1.27 | 1.25 | 0.53 | 2.39 |
| severity_ms | 0.95 | 0.99 | 0.01 | 2.12 |
| explanation_ms | 2.43 | 2.07 | 1.22 | 6.8 |
| save_ms | 6.47 | 6.32 | 4.38 | 64.14 |
| total_ms | 27.37 | 27.04 | 19.77 | 134.29 |

## Synthetic hard cases (robustness / error handling)

| case | expected | outcome | detail |
|---|---|---|---|
| blank_white.jpg | no leaf -> uncertain | uncertain | no leaf detected warnings=['severe_blur', 'no_leaf'] (top class Cutting Weevil 0.3698) |
| random_noise.jpg | no leaf / uncertain | uncertain | no leaf detected warnings=['no_leaf'] (top class Bacterial Canker 0.4491) |
| too_dark.jpg | too dark warning | uncertain | no leaf detected warnings=['too_dark', 'severe_blur', 'no_leaf'] (top class Die Back 0.6318) |
| heavy_blur.jpg | blur warning | uncertain | image severely blurred warnings=['severe_blur'] (top class Anthracnose 0.994) |
| two_leaves.jpg | multiple leaves warning | uncertain | more than one leaf/object in the capture area warnings=['multiple_leaves'] (top class Anthracnose 1.0) |
| corrupt.jpg | error handled (unreadable) | error-handled | Image could not be decoded (corrupt or unsupported): corrupt.jpg |
| notes.txt | error handled (unsupported format) | error-handled | Unsupported image format '.txt'. Supported: ['.bmp', '.jpeg', '.jpg', '.png', '.webp'] |

Affected-area values are image-processing estimates without ground truth; grades are prototype thresholds (not validated).
