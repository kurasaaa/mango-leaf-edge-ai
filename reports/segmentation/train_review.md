# Segmentation / affected-area review - split `train`

Uses the TRUE class label to pick the applicability rule (no CNN involved). Affected % is the image-processing estimate of visible discolouration; there is no ground truth to compare with.

| Class | images | seg. failures | failure rate | severity available | median affected % | IQR |
|---|---:|---:|---:|---:|---:|---|
| Anthracnose | 30 | 0 | 0.0% | 30 | 92.7 | [59.7, 98.3] |
| Bacterial Canker | 30 | 0 | 0.0% | 29 | 16.4 | [9.3, 25.4] |
| Cutting Weevil | 30 | 0 | 0.0% | 0 | n/a | n/a |
| Die Back | 30 | 0 | 0.0% | 30 | 100.0 | [100.0, 100.0] |
| Gall Midge | 30 | 0 | 0.0% | 30 | 24.6 | [14.8, 36.6] |
| Healthy | 30 | 0 | 0.0% | 30 | 0.4 | [0.1, 2.3] |
| Powdery Mildew | 30 | 0 | 0.0% | 30 | 16.4 | [7.4, 33.6] |
| Sooty Mould | 30 | 0 | 0.0% | 30 | 23.1 | [10.0, 34.4] |

Overlay sheet: `train_overlays.jpg` (left: original; right: leaf outline in green, estimated affected pixels in magenta).
