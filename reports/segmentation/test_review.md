# Segmentation / affected-area review - split `test`

Uses the TRUE class label to pick the applicability rule (no CNN involved). Affected % is the image-processing estimate of visible discolouration; there is no ground truth to compare with.

| Class | images | seg. failures | failure rate | severity available | median affected % | IQR |
|---|---:|---:|---:|---:|---:|---|
| Anthracnose | 75 | 0 | 0.0% | 75 | 34.0 | [9.3, 96.4] |
| Bacterial Canker | 75 | 0 | 0.0% | 75 | 16.6 | [10.9, 21.2] |
| Cutting Weevil | 76 | 2 | 2.6% | 0 | n/a | n/a |
| Die Back | 75 | 0 | 0.0% | 75 | 100.0 | [100.0, 100.0] |
| Gall Midge | 75 | 0 | 0.0% | 75 | 11.9 | [7.8, 22.0] |
| Healthy | 75 | 0 | 0.0% | 75 | 0.1 | [0.0, 0.7] |
| Powdery Mildew | 75 | 0 | 0.0% | 75 | 15.6 | [7.9, 44.6] |
| Sooty Mould | 75 | 0 | 0.0% | 75 | 17.0 | [12.2, 33.5] |

Overlay sheet: `test_overlays.jpg` (left: original; right: leaf outline in green, estimated affected pixels in magenta).
