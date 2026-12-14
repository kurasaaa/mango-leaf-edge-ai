# Confidence threshold analysis

Model: `mango_leaf_mobilenetv2.tflite` (deployed TFLite). Selection data: **validation split** (601 images). The test split was not used for selection.

Rule: threshold = 5% quantile of the confidence of correctly classified validation images (retain 95% of correct in-distribution diagnoses, reject as much else as possible).

**Selected CONFIDENCE_THRESHOLD = 0.9913** (written to config/config.yaml).

## Validation

| threshold | coverage | accuracy of accepted | errors accepted | errors rejected | correct rejected |
|---:|---:|---:|---:|---:|---:|
| 0.3000 | 1.000 | 0.9950 | 3 | 0 | 0 |
| 0.5000 | 1.000 | 0.9950 | 3 | 0 | 0 |
| 0.7000 | 0.997 | 0.9967 | 2 | 1 | 1 |
| 0.8000 | 0.990 | 0.9966 | 2 | 1 | 5 |
| 0.9000 | 0.975 | 0.9983 | 1 | 2 | 13 |
| 0.9500 | 0.968 | 1.0000 | 0 | 3 | 16 |
| 0.9900 | 0.947 | 1.0000 | 0 | 3 | 29 |
| 0.9913 **(selected)** | 0.945 | 1.0000 | 0 | 3 | 30 |

## Effect on the held-out test split

Coverage 0.952; accuracy of accepted 1.0000; errors accepted 0, errors rejected 2, correct rejected 27 (of 601).

## Caveats

- Softmax confidence is not a calibrated probability.
- The dataset images are in-distribution; the few validation errors make the error-side statistics noisy.
- Webcam images from a different camera/lighting will be out-of-distribution. The threshold should be re-checked with real captures (see README, controlled vs variable capture experiment).

![threshold analysis](threshold_analysis.png)
