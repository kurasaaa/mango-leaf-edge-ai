# Benchmark - sock

Device: **Raspberry Pi 4 Model B Rev 1.5** (Raspberry Pi); Linux-6.12.75+rpt-rpi-v8-aarch64-with-glibc2.41; Python 3.13.5; interpreter `ai_edge_litert`, 4 threads.

Model `mango_leaf_mobilenetv2.tflite` (4.53 MB); load time 58.8 ms. 100 trials after 5 warm-up runs over 24 images.

| stage (ms) | mean | median | std | min | max | p95 |
|---|---:|---:|---:|---:|---:|---:|
| preprocess | 2.45 | 2.43 | 0.25 | 1.98 | 3.7 | 2.75 |
| inference | 41.34 | 41.68 | 4.52 | 33.16 | 54.19 | 49.16 |
| postprocess_gradcam | 2.48 | 2.42 | 0.23 | 2.1 | 3.14 | 2.96 |
| segmentation | 23.6 | 21.68 | 5.15 | 16.77 | 38.79 | 32.55 |
| quality | 4.66 | 4.66 | 0.4 | 3.93 | 5.88 | 5.42 |
| severity | 3.18 | 3.65 | 1.39 | 0.03 | 4.99 | 4.62 |
| total | 77.86 | 77.62 | 6.24 | 61.84 | 96.92 | 90.69 |

Memory (RSS): 48.6 MB before model, 97.9 MB after load, 115.0 MB at end. Process CPU during run: 229.6% (sum over cores).

`total` = preprocessing + inference + Grad-CAM + segmentation + quality + severity (excludes camera capture, JPEG saving and database write).
