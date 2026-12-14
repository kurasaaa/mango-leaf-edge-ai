# Benchmark - kurasa

Device: **AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD (Windows)** (NOT a Raspberry Pi - development machine); Windows-10-10.0.26200-SP0; Python 3.11.9; interpreter `ai_edge_litert`, 4 threads.

Model `mango_leaf_mobilenetv2.tflite` (4.53 MB); load time 23.7 ms. 100 trials after 5 warm-up runs over 24 images.

| stage (ms) | mean | median | std | min | max | p95 |
|---|---:|---:|---:|---:|---:|---:|
| preprocess | 0.53 | 0.53 | 0.06 | 0.44 | 0.93 | 0.6 |
| inference | 5.31 | 5.31 | 0.56 | 4.53 | 9.02 | 5.95 |
| postprocess_gradcam | 0.93 | 0.9 | 0.18 | 0.74 | 1.97 | 1.24 |
| segmentation | 6.03 | 5.74 | 1.1 | 4.53 | 9.49 | 7.95 |
| quality | 1.11 | 1.07 | 0.12 | 0.99 | 1.88 | 1.3 |
| severity | 0.73 | 0.78 | 0.33 | 0.01 | 1.34 | 1.08 |
| total | 14.7 | 14.65 | 1.49 | 12.44 | 22.59 | 16.59 |

Memory (RSS): 41.4 MB before model, 74.3 MB after load, 90.8 MB at end. Process CPU during run: 451.0% (sum over cores).

`total` = preprocessing + inference + Grad-CAM + segmentation + quality + severity (excludes camera capture, JPEG saving and database write).
