# Benchmark - kurasa

Device: **Raspberry Pi 4 Model B Rev 1.5** (Raspberry Pi); Linux-6.18.50+rpt-rpi-v8-aarch64-with-glibc2.41; Python 3.13.5; interpreter `ai_edge_litert`, 4 threads.

Model `mango_leaf_mobilenetv2.tflite` (4.53 MB); load time 53.6 ms. 100 trials after 5 warm-up runs over 24 images.

| stage (ms) | mean | median | std | min | max | p95 |
|---|---:|---:|---:|---:|---:|---:|
| preprocess | 2.28 | 2.24 | 0.2 | 1.91 | 2.69 | 2.62 |
| inference | 33.2 | 33.11 | 0.35 | 32.72 | 34.83 | 33.8 |
| postprocess_gradcam | 2.32 | 2.35 | 0.13 | 2.09 | 2.75 | 2.51 |
| segmentation | 23.09 | 21.76 | 4.47 | 17.8 | 34.71 | 31.55 |
| quality | 4.1 | 4.07 | 0.2 | 3.81 | 4.78 | 4.47 |
| severity | 2.81 | 3.16 | 1.2 | 0.03 | 3.94 | 3.92 |
| total | 67.93 | 66.93 | 4.43 | 59.99 | 80.33 | 76.75 |

Memory (RSS): 48.7 MB before model, 98.0 MB after load, 113.6 MB at end. Process CPU during run: 274.2% (sum over cores).

`total` = preprocessing + inference + Grad-CAM + segmentation + quality + severity (excludes camera capture, JPEG saving and database write).
